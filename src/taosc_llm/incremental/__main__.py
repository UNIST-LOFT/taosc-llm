"""Operate opt-in GPE evidence, synthesis, and concurrent subject coordination."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import signal
import sqlite3
import time

from binradar.gpe_evaluation import Oracle
from binradar.gpe_generation import _output_lock, load_generation
from binradar.gpe_selection import Decision, preferred_destination

from .evaluation import EpochEvaluator
from .store import EvidencePool
from .warm import WarmRunner, import_functions


def _search_arguments(parser, *, manual=True):
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=manual)
    parser.add_argument('--mode', choices=('manual', 'no-llm', 'llm') if manual else ('no-llm', 'llm'), default='no-llm')
    parser.add_argument('--statement', help='explicit full GPE statement for manual mode')
    parser.add_argument('--weakness', help='host weakness hint for applicable fixed templates')
    parser.add_argument('--max-evaluations', type=int, default=512)
    parser.add_argument('--timeout', type=float, default=10800, help='cumulative search admission seconds')
    parser.add_argument('--max-atoms', type=int, default=1024)
    parser.add_argument('--beam-width', type=int, default=12)
    parser.add_argument('--rounds', type=int, default=4)
    parser.add_argument('--provider-env', type=Path)
    parser.add_argument('--session-feedback', action='store_true')
    parser.add_argument('--fixed-only', action='store_true')
    parser.add_argument('--overwrite', action='store_true')


def _parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--generation', type=Path, required=True)
    common.add_argument('--concrete-run', type=Path, required=True)
    common.add_argument('--pool', type=Path, required=True)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    warm = commands.add_parser('warm', parents=[common], help='consume committed original cases')
    warm.add_argument('--workers', type=int, default=4)
    warm.add_argument('--case-timeout', type=float)
    warm.add_argument('--memory-mb', type=int)
    warm.add_argument('--normal-exit', type=int, default=0,
                      help='explicit native candidate exit oracle; not a repair verdict')
    warm.add_argument('--budget', type=float, help='stop new warm admission after this many seconds')
    warm.add_argument('--follow', action='store_true', help='wait for new committed prefixes until closure/budget')
    warm.add_argument('--overwrite', action='store_true')
    warm.add_argument('--seal', action='store_true', help='seal the drained pool and print its epoch ID')
    functions = commands.add_parser('import-functions', parents=[common], help='join committed retained neutral FUNCTION cases')
    functions.add_argument('--resident-run', type=Path, required=True)
    functions.add_argument('--socket', type=Path, required=True)
    functions.add_argument('--timeout', type=float, default=120)
    seal = commands.add_parser('seal', parents=[common], help='freeze current usable IDs and visible exclusions')
    seal.add_argument('--parent-epoch')
    seal.add_argument('--policy', type=Path, help='JSON comparison-policy metadata to bind into the scope')
    evaluate = commands.add_parser('evaluate', parents=[common], help='evaluate one GPE statement on one sealed epoch')
    evaluate.add_argument('--epoch', required=True)
    evaluate.add_argument('--statement', required=True, help='full if (...) goto error_handling; statement')
    evaluate.add_argument('--cache', type=Path, required=True, help='private candidate execution/report cache')
    evaluate.add_argument('--offline', action='store_true')
    evaluate.add_argument('--cold', action='store_true', help='bypass existing outcome/report cache reads')
    synthesize = commands.add_parser('synthesize', parents=[common], help='fixed-first manual/no-LLM/LLM GPE search')
    synthesize.add_argument('--epoch', required=True)
    _search_arguments(synthesize)
    select = commands.add_parser('select', help='try prepared action generations, then continue synthesis')
    select.add_argument('--trials', type=Path, required=True,
                        help='ordered JSON array of generation/concrete_run/pool/epoch bindings')
    _search_arguments(select, manual=False)
    inspect = commands.add_parser('inspect', parents=[common], help='show a saved scope or current metadata')
    inspect.add_argument('--epoch')
    commands.add_parser('verify', parents=[common], help='explicit full stored evidence audit')
    from .coordinator import add_arguments
    add_arguments(commands)
    add_arguments(commands, 'prepare')
    from .paired import add_paired_arguments
    add_paired_arguments(commands)
    return parser


def _warm(pool, args):
    if args.budget is not None and (not math.isfinite(args.budget) or args.budget <= 0):
        raise ValueError('warm budget must be finite positive seconds')
    deadline = None if args.budget is None else time.monotonic() + args.budget
    pool.resume_pending()
    effective = pool.evaluator.execution_policy['effective']
    timeout = effective['case_timeout'] if args.case_timeout is None else args.case_timeout
    memory_mb = effective['memory_mb'] if args.memory_mb is None else args.memory_mb
    with WarmRunner(pool, args.concrete_run, workers=args.workers, timeout=timeout,
                    memory_mb=memory_mb, oracle=Oracle('normal', args.normal_exit),
                    deadline=deadline) as runner:
        try:
            result = runner.drain(follow=args.follow)
        except KeyboardInterrupt:
            result = runner.drain(cutoff=True)
            result['interrupted'] = True
    if args.seal:
        result['epoch_id'] = pool.seal().epoch_id
    return result


def _search_options(args):
    return {name: getattr(args, name) for name in ('mode', 'weakness', 'statement', 'max_evaluations',
            'timeout', 'max_atoms', 'beam_width', 'rounds', 'provider_env', 'session_feedback', 'fixed_only')}


def _select(args):
    from .publication import _atomic, _json, publish
    from .session import Session, fixed_trials
    if not math.isfinite(args.timeout) or args.timeout <= 0 or args.max_evaluations < 1:
        raise ValueError('invalid cumulative search limits')
    bindings = json.loads(args.trials.read_text())
    if not isinstance(bindings, list) or not bindings:
        raise ValueError('trials requires a nonempty ordered binding array')
    output = args.output.resolve()
    with ExitStack() as owned:
        admitted, gaps, order = [], [], {}
        subject = None
        cache = (args.cache or output / 'cache').resolve()
        for index, item in enumerate(bindings):
            if (not isinstance(item, dict) or set(item) != {'generation', 'concrete_run', 'pool', 'epoch'}
                    or not all(isinstance(value, str) and value for value in item.values())):
                raise ValueError('trial requires generation, concrete_run, pool and epoch')
            paths = {key: (args.trials.parent / item[key]).resolve() for key in ('generation', 'concrete_run', 'pool')}
            if any(output.is_relative_to(path) or path.is_relative_to(output) or cache.is_relative_to(path)
                   for path in paths.values()):
                raise ValueError('selection output or cache overlaps a trial input')
            trial = {'trial_index': index, 'status': 'gap'}
            try:
                generation = load_generation(paths['generation'], paths['concrete_run'])
            except (OSError, ValueError, KeyError) as error:
                gaps.append({**trial, 'reason': 'generation-unavailable', 'detail': str(error)})
                continue
            identity = (generation.manifest['run'], generation.manifest['site']['address'],
                        generation.manifest.get('frozen_inputs'))
            if subject is not None and identity != subject:
                raise ValueError('destination trials require the same original run, instruction and frozen view')
            subject = identity
            trial.update(generation_id=generation.generation_id, destination=generation.destination)
            try:
                pool = owned.enter_context(EvidencePool(paths['pool'], generation, readonly=True,
                                                        concrete_run=paths['concrete_run']))
                pool.epoch(item['epoch'])
            except (OSError, ValueError, sqlite3.Error) as error:
                gaps.append({**trial, 'reason': 'epoch-unavailable', 'detail': str(error)})
                continue
            pool.protect_output(output)
            if pool.generation_id in order:
                raise ValueError('duplicate execution generation in destination trials')
            order[pool.generation_id] = index
            admitted.append((pool, item['epoch']))
        owned.enter_context(_output_lock(output))
        sessions, eligible = [], {}
        for pool, epoch in admitted:
            session = owned.enter_context(Session(pool, epoch_id=epoch,
                output=output / 'generations' / pool.generation_id,
                cache_dir=cache / pool.generation_id, overwrite=args.overwrite))
            sessions.append(session)
            if not session.has_target:
                gaps.append({'trial_index': order[pool.generation_id], 'status': 'gap',
                             'generation_id': pool.generation_id, 'destination': pool.generation.destination,
                             'reason': 'missing-usable-neutral-target'})
                continue
            eligible[order[pool.generation_id]] = session
        if not eligible:
            result = {'status': 'no_candidate', 'candidate': None, 'reason': 'no-eligible-generation',
                      'trials': sorted(gaps, key=lambda row: row['trial_index']),
                      'evaluations': sum(s.archive.evaluations for s in sessions), 'verified': False}
            output.mkdir(parents=True, exist_ok=True)
            _atomic(output / 'selection.json', _json(result))
            return result
        started = time.monotonic()
        # A resumed per-generation archive retains spent admissions and time.
        spent = sum(session.archive.state('spent_seconds', 0.0) for session in sessions)
        deadline = started + max(0, args.timeout - spent)
        available = args.max_evaluations - sum(session.archive.evaluations for session in sessions)
        for session in sessions:
            session._deadline = deadline
            session._evaluation_limit = session.archive.evaluations + max(0, available)
        try:
            winner, report, trials = fixed_trials(eligible.values(), args.weakness, deadline=deadline,
                                                  max_evaluations=max(0, available))
        finally:
            elapsed = time.monotonic() - started
            for session in sessions:
                session._deadline = session._evaluation_limit = None
            # Charge the shared fixed stage once, including interrupted trials.
            sessions[0].archive.set_state('spent_seconds', sessions[0].archive.state('spent_seconds', 0.0) + elapsed)
        if winner is not None:
            result = {'status': 'evaluated', 'reason': 'fixed-qualified', 'candidate': publish(winner, report),
                      'epoch_id': winner.epoch_id, 'verified': False}
        else:
            # Multiple plans may use the same address; never pool their results.
            decisions = [(order[row['generation_id']], Decision(**row['decision']))
                         for row in trials if row['status'] == 'evaluated']
            selected = eligible[preferred_destination(tuple(eligible), decisions)]
            used = sum(session.archive.evaluations for session in sessions)
            total_spent = sum(session.archive.state('spent_seconds', 0.0) for session in sessions)
            options = _search_options(args)
            options['max_evaluations'] = selected.archive.evaluations + max(0, args.max_evaluations - used)
            options['timeout'] = max(1e-9, selected.archive.state('spent_seconds', 0.0) + max(0, args.timeout - total_spent))
            result = selected.search(**options, fixed_first=False)
        if (result.get('candidate') or {}).get('input_mode') == 'frozen':
            from .publication import rebase_publication
            owner = winner.output if winner is not None else selected.output
            result = {**result, 'candidate': rebase_publication(result['candidate'], owner, output)}
        for row in trials:
            row['trial_index'] = order[row['generation_id']]
        result['trials'] = sorted(trials + gaps, key=lambda row: row['trial_index'])
        result['evaluations'] = sum(session.archive.evaluations for session in sessions)
        output.mkdir(parents=True, exist_ok=True)
        _atomic(output / 'selection.json', _json(result))
        return result


def _operate(args):
    if args.command in ('coordinate', 'coordinate-paired', 'prepare'):
        bound = os.environ.pop('BINRADAR_EXPERIMENT_COORDINATOR_DEADLINE', None)
        if bound is not None:
            end = float(bound)
            if not math.isfinite(end):
                raise ValueError('campaign deadline must be finite')
            left = max(0.0, end - time.monotonic())
            args.remaining_timeout = left if args.remaining_timeout is None else min(args.remaining_timeout, left)
    if getattr(args, 'session_feedback', False) and (getattr(args, 'mode', 'llm') != 'llm'
            or getattr(args, 'fixed_only', False)):
        raise ValueError('--session-feedback requires LLM synthesis, not fixed-only diagnostics')
    if args.command in ('coordinate', 'prepare'):
        from .coordinator import run_arguments
        return run_arguments(args, prepare_only=args.command == 'prepare')
    if args.command == 'coordinate-paired':
        from .paired import run_paired_arguments
        return run_paired_arguments(args)
    if args.command == 'select':
        return _select(args)
    generation = load_generation(args.generation, args.concrete_run)
    readonly = args.command in ('evaluate', 'synthesize', 'inspect', 'verify')
    with EvidencePool(args.pool, generation, concrete_run=args.concrete_run,
                      create=args.command == 'warm',
                      overwrite=getattr(args, 'overwrite', False) and args.command == 'warm', readonly=readonly) as pool:
        if args.command == 'warm':
            return _warm(pool, args)
        if args.command == 'import-functions':
            return import_functions(pool, args.resident_run, args.socket, timeout=args.timeout)
        if args.command == 'seal':
            policy = None if args.policy is None else json.loads(args.policy.read_text())
            if policy is not None and not isinstance(policy, dict):
                raise ValueError('epoch policy must be a JSON object')
            return pool.seal(policy=policy, parent_epoch=args.parent_epoch).as_dict()
        if args.command == 'evaluate':
            with EpochEvaluator(pool, args.cache) as evaluator:
                report = evaluator.evaluate(args.epoch, args.statement, execute=not args.offline, cold=args.cold)
                return {'report': report, 'cache': evaluator.last_stats}
        if args.command == 'synthesize':
            from .session import Session
            with Session(pool, epoch_id=args.epoch, output=args.output, cache_dir=args.cache,
                         overwrite=args.overwrite) as session:
                return session.search(**_search_options(args))
        if args.command == 'verify':
            return pool.verify()
        if args.epoch:
            return pool.epoch(args.epoch).as_dict()
        return {'generation_id': pool.generation_id,
                'states': dict(Counter(entry.state for entry in pool.cases())),
                'concrete_watermark': pool.metadata('concrete_boundary'), 'verified': False}


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    def interrupted(*_):
        raise KeyboardInterrupt
    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        result = _operate(args)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        if result.get('interrupted'):
            raise SystemExit(130)
        if (args.command == 'verify' and not result['ok'] or
                args.command == 'prepare' and result['status'] == 'partial' or
                args.command in ('coordinate', 'coordinate-paired', 'prepare') and result['status'] == 'infrastructure_error'):
            raise SystemExit(1)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.error(str(error))
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == '__main__':
    main()
