"""Matched paired GPE execution sharing sealed evidence and one resident parent.

Runs one concurrent concrete/warm/resident/no-LLM phase, then executes the
slot-gated LLM arm on the exact same frozen generation, neutral EvidencePool,
sealed final epoch, and live resident inventory with a private candidate cache.
"""
from __future__ import annotations

from contextlib import ExitStack, closing
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
import resource
import sqlite3
import time

from binradar.gpe_generation import _output_lock

from .coordinator import Coordinator, EpochPolicy
from .journal import Limits, schedule_limits
from .publication import _atomic, _json
from .search_worker import CoordinatedSession as Session

FORMAT = 'gpe-paired-result-v1'
SCHEMA_VERSION = 1


def _dir_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total


def _emit(progress_file: Path | None, phase: str, **extra) -> None:
    if progress_file is None:
        return
    try:
        progress_file.parent.mkdir(parents=True, exist_ok=True)
        _atomic(progress_file, _json({'phase': phase, 'mode': 'paired', 'updated': time.time(), **extra}))
    except OSError:
        pass


def run_paired(
    output: Path,
    *,
    source: Path | None = None,
    generation: Path | None = None,
    concrete_run: Path | None = None,
    resident_run: Path | None = None,
    system_only: bool = False,
    limits: Limits = Limits(),
    policy: EpochPolicy = EpochPolicy(),
    workers: int = 4,
    case_timeout: float | None = None,
    memory_mb: int | None = None,
    normal_exit: int = 0,
    weakness: str | None = None,
    max_atoms: int = 1024,
    beam_width: int = 12,
    rounds: int = 4,
    provider_env: Path | None = None,
    llm_timeout: float = 3600.0,
    llm_mode: str = 'llm',
    llm_statement: str | None = None,
    slice_seconds: float = 30,
    shortlist_size: int = 8,
    destination: int | None = None,
    observation_plan: Path | None = None,
    planner_timeout: float | None = None,
    child_timeout: int | None = None,
    attempts: int = 0,
    entrypoint: int | None = None,
    progress_file: Path | None = None,
    llm_slots: int | None = None,
    llm_slot_dir: Path | None = None,
    overwrite: bool = False,
    execution_policy=None, preparation=None, remaining_timeout=None,
    allow_k0_fallback=False, max_destinations=16, session_feedback=False, fixed_only=False,
    rea=None, extend_budget=False,
) -> dict:
    """Execute matched no-LLM and LLM arms on one sealed final epoch and resident."""
    if not math.isfinite(llm_timeout) or llm_timeout <= 0:
        raise ValueError('llm_timeout must be finite positive seconds')
    if llm_mode not in ('llm', 'manual', 'no-llm'):
        raise ValueError('paired second arm mode must be llm, manual, or no-llm')
    if session_feedback and (llm_mode != 'llm' or fixed_only):
        raise ValueError('--session-feedback requires LLM mode')
    if llm_slots is not None and (type(llm_slots) is not int or llm_slots < 1):
        raise ValueError('llm_slots must be a positive integer')

    out_dir = Path(output).resolve()
    progress = None if progress_file is None else Path(progress_file).resolve()
    slot_dir = None if llm_slot_dir is None else Path(llm_slot_dir).resolve()
    provider = None if provider_env is None else str(Path(provider_env).resolve())

    started = time.monotonic()
    ru_start = resource.getrusage(resource.RUSAGE_CHILDREN)
    no_llm_dir = out_dir / 'arms' / 'no-llm'
    llm_dir = out_dir / 'arms' / 'llm'

    state_path = out_dir / 'paired-state.json'
    paired_configuration = {
        'mode': llm_mode, 'statement': llm_statement, 'provider_env': provider,
        'timeout': llm_timeout, 'slots': llm_slots,
        'slot_dir': None if slot_dir is None else str(slot_dir),
        'max_atoms': max_atoms, 'beam_width': beam_width, 'rounds': rounds,
        'shortlist_size': shortlist_size,
        **({'session_feedback': True} if session_feedback else {}),
        **({'fixed_only': True} if fixed_only else {}),
        **({'rea': str(rea)} if rea is not None else {}),
    }
    paired_state: dict = {}
    feedback_resources = ExitStack()
    pending_feedback = None

    def save_state():
        _atomic(state_path, _json(paired_state))

    def arm_counters(entry):
        """Read charged admissions even if execution never produced a report."""
        archive = Path(entry['output']) / 'search' / 'archive.sqlite3'
        if not archive.is_file():
            return 0, 0.0, False
        with closing(sqlite3.connect(f'{archive.as_uri()}?mode=ro', uri=True)) as db:
            rows = dict(db.execute("SELECT key,value FROM metadata WHERE key IN "
                                   "('search:coordinator_admissions','search:spent_seconds',"
                                   "'search:coordinator_reservation')"))
        return (json.loads(rows.get('search:coordinator_admissions', '0')),
                json.loads(rows.get('search:spent_seconds', '0')),
                json.loads(rows.get('search:coordinator_reservation', 'null')) is not None)

    def withdraw_arm(arm_dir, session=None):
        if session is not None:
            from .publication import withdraw
            withdraw(session)
        else:
            with _output_lock(arm_dir / 'search'):
                for name in ('candidate.json', 'selector.json', 'candidate.brgm'):
                    (arm_dir / 'search' / name).unlink(missing_ok=True)

    def run_second_arm(coord: Coordinator, no_llm_raw: dict) -> bool:
        nonlocal pending_feedback
        final_epoch = coord.journal.get('final_epoch')
        if not final_epoch or coord.pool is None:
            return False
        relative = coord.output.relative_to(no_llm_dir)
        subject = (no_llm_dir / Path(*relative.parts[:2])
                   if relative.parts[:1] == ('runs',) else coord.root)
        subject_id = str(subject)
        if paired_state.get('subject') != subject_id:
            paired_state.update(subject=subject_id, arms={})
        generation_id = coord.generation.generation_id
        key = generation_id + ':' + final_epoch
        entries = paired_state['arms']
        entry = entries.get(key)
        if entry is None:
            epoch = coord.pool.epoch(final_epoch)
            arm_dir = llm_dir / 'runs' / subject.name / generation_id
            resident = coord.pinned_resident or {}
            if not resident and coord.resident_client is not None and coord.resident_client._inventory is not None:
                inv = coord.resident_client._inventory
                resident = {'resident_id': inv.resident_id, 'execution_sha256': inv.execution_sha256}
            entry = {'output': str(arm_dir), 'generation_id': generation_id,
                     'final_epoch': final_epoch, 'scope_digest': epoch.scope_digest,
                     'resident_id': resident.get('resident_id'),
                     'execution_sha256': resident.get('execution_sha256'),
                     'max_evaluations': coord.limits.max_evaluations,
                     'llm_slot_wait_seconds': 0.0, 'result': None}
            entries[key] = entry
            save_state()
        if entry['result'] is not None:
            candidate = entry['result'].get('candidate')
            coord.paired_candidate_eligible = (entry['result'].get('reconciled') is True
                and candidate is not None and not candidate.get('report', {}).get('rejected', True))
            coord.paired_stopped_guards = (entry['result'].get('search_policy') or {}).get('stopped_guards', ())
            if entry['result'].get('candidate') is None:
                withdraw_arm(Path(entry['output']))
            return Coordinator._destination_succeeded(entry['result'])
        arm_dir = Path(entry['output'])
        other_spent = sum(arm_counters(other)[0] for other in entries.values() if other is not entry)
        allowance = min(entry['max_evaluations'], max(0, limits.max_evaluations - other_spent))
        # Both waiting and native/model work share the original subject clock.
        deadline = coord.journal.deadline('end') - coord.limits.cleanup

        def check_deadline():
            if time.monotonic() >= deadline:
                raise TimeoutError('paired-subject-deadline')

        if 'started_elapsed' not in entry:
            entry['started_elapsed'] = coord.journal.elapsed()
            save_state()
        with ExitStack() as resources:
            session = None
            error_type = None
            search_res = {'status': 'partial', 'reason': 'paired-evaluation-budget-exhausted', 'candidate': None}
            try:
                charged, _, pending = arm_counters(entry)
                if (charged < allowance or pending and charged <= allowance
                        or (arm_dir / 'search' / 'archive.sqlite3').is_file()):
                    check_deadline()
                    if 'search_until' not in entry:
                        entry['search_until'] = coord.journal.elapsed() + llm_timeout
                        save_state()
                    remaining = min(deadline - time.monotonic(), entry['search_until'] - coord.journal.elapsed())
                    if remaining <= 0:
                        raise TimeoutError('paired-search-deadline')
                    _emit(progress, 'LLM' if llm_mode == 'llm' else 'NO_LLM', epoch_id=final_epoch)
                    session = resources.enter_context(Session(coord.pool, epoch_id=final_epoch,
                        output=arm_dir / 'search', cache_dir=arm_dir / 'cache', shortlist_size=shortlist_size,
                        workers=workers))
                    spent = session.archive.state('spent_seconds', 0.0)
                    session.configure({'kind': 'search', 'deadline': time.monotonic() + remaining,
                                       'max_evaluations': allowance, 'llm_slots': llm_slots,
                                       'llm_slot_dir': None if slot_dir is None else str(slot_dir),
                                       'static_source': str(coord.preparation.source),
                                       'static_cache_dir': str(coord.static_cache_dir),
                                       'execution_policy': coord.execution_policy,
                                       'rea': None if rea is None else str(rea), 'workers': workers},
                                      lambda *args: None, lambda: False)
                    search_res = session.search(
                        mode=llm_mode, weakness=weakness, statement=llm_statement,
                        max_evaluations=allowance, timeout=spent + remaining,
                        max_atoms=max_atoms, beam_width=beam_width, rounds=rounds, provider_env=provider,
                        stopped_guards=coord.search.get('stopped_guards', ()),
                        trap_vetoes=coord.search.get('trap_vetoes'),
                        session_feedback=session_feedback, llm_slots=llm_slots, llm_slot_dir=slot_dir,
                        fixed_only=fixed_only, publish_result=False,
                    )
                    if search_res.get('candidate') is not None:
                        from .publication import publish
                        search_res['candidate'] = publish(session, session.incumbent)
                    session._refresh_search_policy(search_res)
            except TimeoutError as exc:
                search_res = {'status': 'partial', 'reason': str(exc), 'candidate': None}
            except (OSError, ValueError, RuntimeError) as exc:
                search_res = {'status': 'infrastructure_error', 'reason': str(exc), 'candidate': None}
                error_type = type(exc).__name__
            if session is not None:
                session._refresh_search_policy(search_res)
            charged, spent, _ = arm_counters(entry)
            arm_elapsed = max(0.0, coord.journal.elapsed() - entry['started_elapsed'])
            cand = search_res.get('candidate')
            if cand is None:
                withdraw_arm(arm_dir, session)
            status = search_res.get('status', 'no_candidate')
            reconciled = status in ('evaluated', 'no_candidate')
            coord._refresh_preparation_gaps()
            closure = coord.journal.get('closure', {})
            if coord.gaps:
                closure = {**closure, 'gaps': {**closure.get('gaps', {}), **coord.gaps}}
            coverage = ('partial' if coord.gaps or closure.get('gaps') or closure.get('exclusions')
                        or status in ('partial', 'infrastructure_error')
                        or (cand is not None and cand.get('coverage') == 'partial')
                        else 'complete' if cand is not None else 'unavailable')
            llm_record = {
                'format': 'gpe-subject-result-v1', 'status': status, 'reason': search_res.get('reason'),
                'candidate': cand, 'reconciled': reconciled, 'generation_id': generation_id,
                'epoch_id': final_epoch, 'final_epoch': final_epoch,
                'last_completed_epoch': final_epoch if reconciled else None,
                'concrete_run': str(coord.concrete_run), 'closure': closure,
                'archive': {'evaluations': charged},
                'budget': {'elapsed': arm_elapsed, 'search_seconds': spent, 'reconcile_seconds': 0.0,
                           'evaluations': charged, 'max_evaluations': allowance},
                'cleanup_gaps': {}, 'elapsed_seconds': arm_elapsed, 'coverage': coverage,
                'search_policy': search_res.get('search_policy'),
                'provider_accounting': search_res.get('provider_accounting', {}),
                'verified': False, 'verification': 'not_run', 'binradar_verification': 'not_run',
            }
            if session_feedback:
                llm_record['session_feedback'] = {'status': 'skipped', 'reason': 'original-session-unavailable'}
            if error_type is not None:
                llm_record['error_type'] = error_type
            arm_dir.mkdir(parents=True, exist_ok=True)
            entry['result'] = llm_record
            coord.paired_candidate_eligible = (reconciled and cand is not None
                and not cand.get('report', {}).get('rejected', True))
            coord.paired_stopped_guards = (llm_record.get('search_policy') or {}).get('stopped_guards', ())
            entry['llm_slot_wait_seconds'] = llm_record['provider_accounting'].get('queue_wait_seconds', 0.0)
            _atomic(arm_dir / 'result.json', _json(llm_record))
            save_state()
            repaired = Coordinator._destination_succeeded(llm_record)
            selected = (repaired or Coordinator._destination_succeeded(no_llm_raw)
                        or getattr(coord, 'post_reconcile_hook', None) is run_second_arm)
            if session_feedback and selected and cand is not None and session is not None:
                feedback_resources.enter_context(resources.pop_all())
                pending_feedback = session, entry, deadline
            return repaired

    with _output_lock(out_dir), feedback_resources:
        out_dir.mkdir(parents=True, exist_ok=True)
        if state_path.is_file() and not overwrite:
            paired_state.update(json.loads(state_path.read_bytes()))
            saved_configuration = paired_state.get('configuration')
            if saved_configuration is not None and saved_configuration != paired_configuration:
                raise ValueError('paired second-arm configuration changed on resume; use overwrite for a new run')
        elif overwrite:
            paired_state.update(subject=None, arms={})
        paired_state['configuration'] = paired_configuration
        requested_limits = asdict(limits)
        schedule = paired_state.get('schedule')
        if schedule is None:
            # Old journals bind their original phase limits. Resume them without
            # inventing a new reservation or changing their frozen identity.
            legacy_journal = no_llm_dir / 'coordinator.sqlite3'
            historical = legacy_journal.is_file() and not overwrite
            if historical:
                with closing(sqlite3.connect(f'{legacy_journal.as_uri()}?mode=ro', uri=True)) as db:
                    saved_limits = json.loads(db.execute(
                        "SELECT value FROM metadata WHERE key='limits'").fetchone()[0])
                if saved_limits != requested_limits:
                    raise ValueError('paired budget configuration changed on resume; use overwrite for a new run')
            usable = max(0.0, limits.end - limits.cleanup)
            if usable <= 0:
                raise ValueError('paired limits must leave useful time before cleanup')
            reserve = (0.0 if historical else min(
                llm_timeout + (min(300.0, 0.1 * usable) if llm_slots else 0.0), usable / 2))
            factor = (usable - reserve) / usable
            first_arm_limits = replace(limits, collect=limits.collect * factor, search=limits.search * factor)
            schedule = {
                'requested_limits': requested_limits,
                'first_arm_limits': asdict(first_arm_limits),
                'post_reconcile_reserve': reserve,
                'first_arm_factor': factor,
                'first_arm_work_until': usable - reserve,
                'second_arm_work_until': usable,
            }
            paired_state['schedule'] = schedule
        elif schedule['requested_limits'] != requested_limits:
            previous = schedule['requested_limits']
            if (not extend_budget or limits.end <= previous['end']
                    or limits.max_evaluations < previous['max_evaluations']):
                raise ValueError('paired budget configuration changed on resume; use --extend-budget for an explicit increase')
            usable = max(0., limits.end - limits.cleanup)
            reserve = min(llm_timeout + (min(300., .1 * usable) if llm_slots else 0.), usable / 2)
            factor = (usable - reserve) / usable
            schedule.update(requested_limits=requested_limits,
                first_arm_limits=asdict(replace(limits, collect=limits.collect * factor, search=limits.search * factor)),
                post_reconcile_reserve=reserve, first_arm_factor=factor,
                first_arm_work_until=usable - reserve, second_arm_work_until=usable)
        first_arm_limits = Limits(**schedule['first_arm_limits'])
        save_state()
        no_llm_search = {
            'mode': 'no-llm',
            'statement': None,
            'weakness': weakness,
            'max_atoms': max_atoms,
            'beam_width': beam_width,
            'rounds': rounds,
            'provider_env': None,
            **({'fixed_only': True} if fixed_only else {}),
        }
        coord = Coordinator(
            no_llm_dir,
            source=source,
            generation=generation,
            concrete_run=concrete_run,
            resident_run=resident_run,
            system_only=system_only,
            limits=first_arm_limits,
            policy=policy,
            workers=workers,
            case_timeout=case_timeout,
            memory_mb=memory_mb,
            normal_exit=normal_exit,
            search=no_llm_search,
            slice_seconds=slice_seconds,
            shortlist_size=shortlist_size,
            destination=destination,
            observation_plan=observation_plan,
            planner_timeout=planner_timeout,
            child_timeout=child_timeout,
            attempts=attempts,
            entrypoint=entrypoint,
            overwrite=overwrite,
            progress_file=progress,
            post_reconcile_hook=run_second_arm,
            post_reconcile_reserve=schedule['post_reconcile_reserve'],
            paired_schedule={**schedule, 'llm_timeout': llm_timeout, 'llm_slots': llm_slots},
            execution_policy=execution_policy, preparation=preparation,
            remaining_timeout=remaining_timeout, allow_k0_fallback=allow_k0_fallback,
            max_destinations=max_destinations, extend_budget=extend_budget,
        )
        no_llm_result = coord.run()
        for entry in paired_state.get('arms', {}).values():
            if entry.get('result') is not None and entry['result'].get('candidate') is None:
                withdraw_arm(Path(entry['output']))

        gen_id = no_llm_result.get('generation_id')
        final_epoch = no_llm_result.get('final_epoch')
        selected = paired_state.get('arms', {}).get(f'{gen_id}:{final_epoch}', {})
        llm_result = selected.get('result')
        shared_concrete = no_llm_result.get('concrete_run')
        if shared_concrete is None and concrete_run is not None:
            shared_concrete = str(Path(concrete_run).resolve())
        if llm_result is None:
            llm_result = {
                'format': 'gpe-subject-result-v1',
                'status': 'infrastructure_error' if no_llm_result.get('status') == 'infrastructure_error' else 'partial',
                'reason': f"skipped-after-no-llm:{no_llm_result.get('status')}",
                'candidate': None,
                'reconciled': False,
                'generation_id': gen_id,
                'epoch_id': final_epoch,
                'final_epoch': final_epoch,
                'last_completed_epoch': None,
                'concrete_run': shared_concrete,
                'closure': no_llm_result.get('closure', {}),
                'archive': {},
                'budget': {'elapsed': 0.0, 'search_seconds': 0.0, 'reconcile_seconds': 0.0,
                           'evaluations': 0, 'max_evaluations': limits.max_evaluations},
                'cleanup_gaps': {},
                'elapsed_seconds': 0.0,
                'coverage': 'unavailable',
                'verified': False,
                'verification': 'not_run',
                'binradar_verification': 'not_run',
            }
        if session_feedback:
            llm_result.setdefault('session_feedback', {'status': 'skipped', 'reason': 'original-session-unavailable'})
        if no_llm_result.get('plan_admission') is not None:
            llm_result['plan_admission'] = no_llm_result['plan_admission']
        llm_dir.mkdir(parents=True, exist_ok=True)
        _atomic(llm_dir / 'result.json', _json(llm_result))
        scope_digest = selected.get('scope_digest')
        if scope_digest is None:
            for arm in (no_llm_result, llm_result):
                cand = arm.get('candidate')
                if isinstance(cand, dict) and cand.get('scope_digest'):
                    scope_digest = cand['scope_digest']
                    break

        matched = bool(
            gen_id
            and final_epoch
            and no_llm_result.get('reconciled') is True
            and llm_result.get('reconciled') is True
            and llm_result.get('generation_id') == gen_id
            and llm_result.get('final_epoch') == final_epoch
        )
        ru_end = resource.getrusage(resource.RUSAGE_CHILDREN)
        elapsed = max(0.0, time.monotonic() - started)
        provider_accounting = {}

        def add_accounting(target, source):
            for key, value in source.items():
                if isinstance(value, dict):
                    add_accounting(target.setdefault(key, {}), value)
                elif isinstance(value, (int, float)) and not isinstance(value, bool):
                    target[key] = target.get(key, 0) + value

        add_accounting(provider_accounting, no_llm_result.get('provider_accounting', {}))
        for entry in paired_state.get('arms', {}).values():
            add_accounting(provider_accounting, (entry.get('result') or {}).get('provider_accounting', {}))
        paired_record = {
            'format': FORMAT,
            'provider_accounting': provider_accounting,
            'execution_policy': coord.execution_policy,
            'preparation': None if preparation is None else str(preparation),
            'schema_version': SCHEMA_VERSION,
            'status': (
                'infrastructure_error'
                if 'infrastructure_error' in (no_llm_result.get('status'), llm_result.get('status'))
                else 'evaluated'
                if any(a.get('status') == 'evaluated' for a in (no_llm_result, llm_result))
                else 'no_candidate'
                if matched
                else 'partial'
            ),
            'matched': matched,
            'generation_id': gen_id,
            'final_epoch': final_epoch,
            'scope_digest': scope_digest,
            'concrete_run': shared_concrete,
            'resident_id': selected.get('resident_id'),
            'execution_sha256': selected.get('execution_sha256'),
            'arm_paths': {
                'no-llm': str(no_llm_dir),
                'llm': selected.get('output', str(llm_dir)),
            },
            'arms': {
                'no-llm': no_llm_result,
                'llm': llm_result,
            },
            'destination_arms': list(paired_state.get('arms', {}).values()),
            'budget': {
                'allocation': schedule,
                'llm_evaluations': sum(arm_counters(entry)[0]
                                       for entry in paired_state.get('arms', {}).values()),
                'max_llm_evaluations': limits.max_evaluations,
            },
            'llm_slot_wait_seconds': sum(entry['llm_slot_wait_seconds']
                                         for entry in paired_state.get('arms', {}).values()),
            'elapsed_seconds': elapsed,
            'resource_usage': {
                'wall_seconds': elapsed,
                'child_user_seconds': max(0.0, ru_end.ru_utime - ru_start.ru_utime),
                'child_system_seconds': max(0.0, ru_end.ru_stime - ru_start.ru_stime),
                'child_max_rss_kb': ru_end.ru_maxrss,
                'output_disk_bytes': _dir_bytes(out_dir),
            },
            'verified': False,
            'verification': 'not_run',
            'binradar_verification': 'not_run',
        }
        _atomic(out_dir / 'paired-result.json', _json(paired_record))
        if pending_feedback is not None and pending_feedback[1] is selected:
            session, entry, deadline = pending_feedback
            try:
                session.finish_feedback(llm_result, deadline=deadline)
                session._refresh_search_policy(llm_result)
                entry['llm_slot_wait_seconds'] = llm_result['provider_accounting'].get('queue_wait_seconds', 0.0)
                provider_accounting.clear()
                add_accounting(provider_accounting, no_llm_result.get('provider_accounting', {}))
                for arm in paired_state.get('arms', {}).values():
                    add_accounting(provider_accounting, (arm.get('result') or {}).get('provider_accounting', {}))
                paired_record['llm_slot_wait_seconds'] = sum(
                    arm['llm_slot_wait_seconds'] for arm in paired_state.get('arms', {}).values())
                paired_record['elapsed_seconds'] = max(0., time.monotonic() - started)
            except (OSError, ValueError, RuntimeError, sqlite3.Error, KeyboardInterrupt):
                llm_result['session_feedback'] = {'status': 'failed', 'reason': 'feedback-persistence-error'}
            try:
                _atomic(Path(entry['output']) / 'result.json', _json(llm_result))
                _atomic(llm_dir / 'result.json', _json(llm_result))
                save_state()
                _atomic(out_dir / 'paired-result.json', _json(paired_record))
            except OSError:
                pass  # The frozen base outcome was persisted before review.
        _emit(progress, 'DONE', status=paired_record['status'], matched=matched, run_directory=str(out_dir))
        return paired_record


def add_paired_arguments(commands) -> None:
    parser = commands.add_parser(
        'coordinate-paired',
        help='run matched no-LLM and slot-gated LLM GPE search on one sealed epoch and resident',
    )
    from .preparation import add_policy_arguments
    add_policy_arguments(parser)
    parser.add_argument('--source', type=Path, help='immutable taosc-init workdir for fresh producers')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--generation', type=Path, help='reuse this frozen generation with --concrete-run')
    parser.add_argument('--concrete-run', type=Path, help='reuse a committed original producer; never start a duplicate')
    parser.add_argument('--resident-run', type=Path, help='borrow the exact existing resident; never stop it')
    parser.add_argument('--system-only', action='store_true')
    parser.add_argument('--subject-timeout', type=float, default=7200)
    parser.add_argument('--collect-until', type=float)
    parser.add_argument('--search-until', type=float)
    parser.add_argument('--drain-timeout', type=float)
    parser.add_argument('--cleanup-reserve', type=float)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--case-timeout', type=float)
    parser.add_argument('--memory-mb', type=int)
    parser.add_argument('--normal-exit', type=int, default=0)
    parser.add_argument('--first-cases', type=int, default=32)
    parser.add_argument('--first-wait', type=float, default=120)
    parser.add_argument('--drained-wait', type=float, default=30)
    parser.add_argument('--epoch-cases', type=int, default=64)
    parser.add_argument('--epoch-interval', type=float, default=300)
    parser.add_argument('--priority-cooldown', type=float, default=60)
    parser.add_argument('--search-slice', type=float, default=30)
    parser.add_argument('--llm-timeout', type=float, default=3600)
    parser.add_argument('--shortlist-size', type=int, default=8)
    parser.add_argument('--weakness')
    parser.add_argument('--max-evaluations', type=int, default=512)
    parser.add_argument('--max-atoms', type=int, default=1024)
    parser.add_argument('--beam-width', type=int, default=12)
    parser.add_argument('--rounds', type=int, default=4)
    parser.add_argument('--provider-env', type=Path)
    parser.add_argument('--destination', type=lambda value: int(value, 16))
    parser.add_argument('--observation-plan', type=Path)
    parser.add_argument('--planner-timeout', type=float)
    parser.add_argument('--child-timeout', type=int)
    parser.add_argument('--attempts', type=int, default=0)
    parser.add_argument('--entrypoint', type=lambda value: int(value, 16))
    parser.add_argument('--progress-file', type=Path)
    parser.add_argument('--llm-slots', type=int)
    parser.add_argument('--llm-slot-dir', type=Path)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--extend-budget', action='store_true')
    parser.add_argument('--rea', type=Path)


def run_paired_arguments(args) -> dict:
    from .preparation import argument_policy
    limits = schedule_limits(
        args.subject_timeout,
        collect=args.collect_until,
        search=args.search_until,
        drain=args.drain_timeout,
        cleanup=args.cleanup_reserve,
        max_evaluations=args.max_evaluations,
    )
    policy = EpochPolicy(
        first_cases=args.first_cases,
        first_wait=args.first_wait,
        drained_wait=args.drained_wait,
        growth_cases=args.epoch_cases,
        interval=args.epoch_interval,
        priority_cooldown=args.priority_cooldown,
    )
    return run_paired(
        args.output,
        source=args.source,
        generation=args.generation,
        concrete_run=args.concrete_run,
        resident_run=args.resident_run,
        system_only=args.system_only,
        limits=limits,
        policy=policy,
        workers=args.workers,
        case_timeout=args.case_timeout,
        memory_mb=args.memory_mb,
        normal_exit=args.normal_exit,
        weakness=args.weakness,
        max_atoms=args.max_atoms,
        beam_width=args.beam_width,
        rounds=args.rounds,
        provider_env=args.provider_env,
        llm_timeout=args.llm_timeout,
        slice_seconds=args.search_slice,
        shortlist_size=args.shortlist_size,
        destination=args.destination,
        observation_plan=args.observation_plan,
        planner_timeout=args.planner_timeout,
        child_timeout=args.child_timeout,
        attempts=args.attempts,
        entrypoint=args.entrypoint,
        progress_file=args.progress_file,
        llm_slots=args.llm_slots,
        llm_slot_dir=args.llm_slot_dir,
        overwrite=args.overwrite, execution_policy=argument_policy(args),
        preparation=args.preparation, remaining_timeout=args.remaining_timeout,
        allow_k0_fallback=args.allow_k0_fallback, max_destinations=args.max_destinations,
        session_feedback=args.session_feedback, fixed_only=args.fixed_only,
        rea=None if args.rea is None else args.rea.resolve(), extend_budget=args.extend_budget,
    )
