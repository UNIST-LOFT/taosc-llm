"""One original-stream owner with early, immutable, lazily built consumer inputs."""
from __future__ import annotations

from contextlib import contextmanager
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

from binradar.gpe_generation import load_generation
from binradar.gpe_policy import load_execution_policy, resolve_execution_policy

from .journal import Journal, _host_binding
from .producers import OwnedProcess, Preparation, ProcessOwnershipError, _identity, _publish

_POLICY_FIELDS = ('case_timeout', 'memory_mb', 'planner_timeout', 'warm_timeout',
    'concrete_child_timeout', 'mount_namespace', 'capture_max_bytes', 'lifetime_source',
    'child_timeout', 'replay_child_timeout', 'replay_no_observation_limit', 'qemu_rand_seed', 'e9patch')


def add_policy_arguments(parser):
    parser.add_argument('--execution-policy', type=Path, help='frozen full execution-policy receipt')
    parser.add_argument('--warm-timeout', type=float)
    parser.add_argument('--concrete-child-timeout', type=int)
    parser.add_argument('--replay-child-timeout', type=int)
    parser.add_argument('--replay-no-observation-limit', type=int)
    parser.add_argument('--qemu-rand-seed')
    parser.add_argument('--e9patch')
    parser.add_argument('--mount-namespace', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--capture-max-bytes', type=int)
    parser.add_argument('--lifetime-source', choices=('plt', 'qasan'))
    parser.add_argument('--preparation', type=Path, help='named shared preparation.json; never discover siblings')
    parser.add_argument('--remaining-timeout', type=float, help='tighten hard bounds without changing requested schedule')
    parser.add_argument('--allow-k0-fallback', action='store_true')
    parser.add_argument('--max-destinations', default=16,
        type=lambda value: 'all' if value == 'all' else int(value), help='positive action cap or all (default 16)')
    parser.add_argument('--session-feedback', action='store_true', help='one optional tool-free LLM review')
    parser.add_argument('--fixed-only', action='store_true', help='host fixed-guard diagnostic only; not FINAL')


def _journal_identity(output, *, paired=False):
    import sqlite3
    path = Path(output) / ('arms/no-llm/coordinator.sqlite3' if paired else 'coordinator.sqlite3')
    if not path.is_file():
        return None
    with sqlite3.connect(f'{path.resolve().as_uri()}?mode=ro', uri=True) as db:
        row = db.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()
    return None if row is None else json.loads(row[0])


def resume_policy(output, options, *, paired=False):
    """Named journal resume ignores ambient drift, but never contradictory options."""
    identity = _journal_identity(output, paired=paired)
    if identity is None:
        return None
    saved = identity.get('execution_policy')
    from binradar.gpe_policy import validate_execution_policy
    if saved is None:
        saved = resolve_execution_policy(None, options={key: identity[key] for key in
            ('case_timeout', 'memory_mb', 'planner_timeout') if key in identity}, environ={})
    else:
        saved = validate_execution_policy(saved)
    if any(value is not None for value in options.values()):
        supplied = resolve_execution_policy(None, options=options, environ={})
        if any(supplied['effective'][key] != saved['effective'][key]
               for key, value in options.items() if value is not None):
            raise ValueError('explicit execution policy contradicts named resume')
    return saved


def _prepared_policy(saved, options):
    overrides = {key: value for key, value in options.items() if value is not None}
    if not overrides:
        return saved
    from binradar.gpe_policy import execution_identity
    supplied = resolve_execution_policy(None, options=overrides, environ={})
    policy = {**saved, **{section: {**saved[section],
        **{key: supplied[section][key] for key in overrides}}
        for section in ('requested', 'effective', 'origins')}}
    if execution_identity(policy) != execution_identity(saved):
        raise ValueError('prepared execution policy differs from requested policy')
    return policy


def argument_policy(args):
    options = {name: getattr(args, name, None) for name in _POLICY_FIELDS}
    if args.execution_policy is not None:
        if any(value is not None for value in options.values()):
            raise ValueError('--execution-policy cannot be combined with policy overrides')
        return load_execution_policy(args.execution_policy)
    if not args.overwrite:
        saved = resume_policy(args.output, options, paired=args.command == 'coordinate-paired')
        if saved is not None:
            return saved
    if args.preparation is not None:
        saved = SharedPreparation(args.preparation).load()['execution_policy']
        return _prepared_policy(saved, options)
    frozen = getattr(args, 'frozen_view', None)
    if frozen is not None:
        from binradar.frozen_corpus import load_view
        from binradar.gpe_policy import resolve_frozen_policy
        return resolve_frozen_policy(load_view(frozen, verify_inputs=False).source, options)
    return resolve_execution_policy(args.source, options=options)


def admit_plan(preparation, *, allow_k0=False):
    from binradar.concrete_stream import ConcreteReader
    from binradar.binradar_verifier import concrete_fault_addr_from_row
    from ..generated_plan import admit_generated_plan
    from binradar.gpe_generation import _run_binding
    from binradar.native_exec import cached_sha256
    view = getattr(preparation, 'frozen_view', None)
    if view is None:
        binding, boundary = _run_binding(preparation.concrete)
    else:
        view.validate(verify_inputs=False)
        binding, boundary = view.run_binding, view.boundary
    identity = binding['identity']
    plan = json.loads(preparation.plan.read_bytes())
    if view is not None:
        from binradar.gpe_generation import validate_frozen_plan
        validate_frozen_plan(plan, view, base=preparation.plan.parent)
    snapshot = plan.get('concrete_snapshot')
    if snapshot is not None and (snapshot.get('identity') != identity or
            snapshot.get('boundary', {}).get('run_id') != boundary.get('run_id')):
        raise ValueError('planner snapshot differs from authenticated original source')
    original_target = False
    if allow_k0 and plan.get('analysis_status') not in ('ok', 'no_additional_separating_slot'):
        # The planner already authenticated ordinary inputs. Diagnostic fallback
        # additionally needs an actual original target, not another corpus audit.
        if view is not None:
            rows = view.rows
        else:
            reader = ConcreteReader(preparation.concrete)
            rows = reader._poll(check_inputs=False)
        original_target = any(row['sha256'] == identity['poc']['sha256']
            and concrete_fault_addr_from_row(row['original'])
            and cached_sha256(row['path']) == row['sha256'] for row in rows)
    return admit_generated_plan(preparation.plan,
        preparation.plan.with_name('admitted-observation-plan.json'), allow_k0=allow_k0,
        original_target=original_target, original_sha256=identity['original_sha256'],
        patch_location=int(identity['patch_location'], 16),
        **({'frozen_view': view} if view is not None else {}))


@contextmanager
def _lock(path, deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError('shared preparation lock deadline')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('shared preparation lock deadline')
                time.sleep(min(.02, remaining))
        yield


class SharedPreparation:
    def __init__(self, manifest):
        self.manifest = Path(manifest).resolve(strict=True)
        self.root = self.manifest.parent

    def path(self, key, value):
        return (self.root / value[key]).resolve(strict=True)

    def _state(self):
        value = json.loads(self.manifest.read_bytes())
        if value.get('format') != 'gpe-shared-preparation-v2' or value.get('status') not in ('ready', 'closed', 'partial'):
            raise ValueError('shared preparation is not admitted')
        if not isinstance(value.get('owner'), dict):
            raise ProcessOwnershipError('shared preparation has unknown owner; refusing another writer')
        return value

    def load(self):
        value = self._state()
        from binradar.gpe_policy import validate_execution_policy
        value['execution_policy'] = validate_execution_policy(value['execution_policy'])
        for key in ('workdir', 'concrete_run', 'plan'):
            self.path(key, value)
        plan = self.path('plan', value)
        from binradar.native_exec import cached_sha256
        if cached_sha256(plan) != value['plan_sha256']:
            raise ValueError('prepared observation plan changed')
        if 'actions' in value:
            from binradar.patch_selection import _destinations
            if _destinations(self.path('workdir', value) / 'destinations') != value['actions']:
                raise ValueError('prepared action order changed')
        from binradar.gpe_generation import _run_binding
        binding, _ = _run_binding(self.path('concrete_run', value))
        if binding != value['run']:
            raise ValueError('prepared original parent changed; old mutation identities cannot attach')
        return value

    def owner_lost(self, value=None):
        value = self._state() if value is None else value
        owner = value['owner']
        if (value['status'] != 'ready' or value.get('boundary', {}).get('terminal_reason')
                or type(owner.get('pid')) is int and _identity(owner['pid']) == owner):
            return False
        from binradar.gpe_generation import _run_binding
        binding, boundary = _run_binding(self.path('concrete_run', value))
        return binding != value['run'] or boundary.get('terminal_reason') not in ('done', 'wall-time-reached')

    def warm_deadline(self, timeout, *, clock):
        if timeout == 0:
            return None
        path = Path(clock)
        if not path.is_absolute():
            raise ValueError('attempt warm clock must be an absolute path')
        now = time.monotonic()
        with _lock(path.with_suffix('.lock'), now + 1):
            if not path.exists():
                _publish(path, {'host': _host_binding(), 'monotonic': now, 'wall': time.time(), 'timeout': timeout})
            saved = json.loads(path.read_bytes())
        if saved['timeout'] != timeout:
            raise ValueError('prepared warm timeout changed')
        if saved['host'] == _host_binding() and saved['host']['boot'] is not None:
            elapsed = now - saved['monotonic']
        else:
            elapsed = time.time() - saved['wall']
        if elapsed < 0:
            raise ValueError('warm clock regression prevents safe resume')
        return now + max(0., timeout - elapsed)

    def generation(self, destination, *, weakness=None, deadline):
        if time.monotonic() >= deadline:
            raise TimeoutError('shared generation admission deadline')
        value = self.load()
        from binradar.patch_selection import _destinations
        if destination not in _destinations(self.path('workdir', value) / 'destinations'):
            raise ValueError('action absent from frozen preparation')
        from binradar.gpe_policy import execution_identity
        key = hashlib.sha256(json.dumps([destination, weakness, execution_identity(value['execution_policy'])],
            sort_keys=True).encode()).hexdigest()
        root = self.root / 'generations' / key
        with _lock(root / 'build.lock', deadline):
            receipt = root / 'generation.json'
            if receipt.exists():
                saved = json.loads(receipt.read_bytes())
                artifact = root / saved.get('artifact', 'artifact')
                generation = load_generation(artifact, self.path('concrete_run', value))
                if generation.generation_id != saved['generation_id'] or generation.destination != destination:
                    raise ValueError('shared generation changed')
                if 'plan_sha256' in saved:
                    if saved['plan_sha256'] != value['plan_sha256']:
                        raise ValueError('shared generation observation plan changed')
                else:
                    # Historical receipts predate the explicit plan checksum.
                    # Authenticate their existing plan binding, never rebuild or
                    # silently attach the artifact to a different admitted plan.
                    from binradar.observation_plan import load_observation_plan
                    _, observation = load_observation_plan(self.path('plan', value),
                        original_sha256=value['run']['identity']['original_sha256'],
                        patch_location=int(value['run']['identity']['patch_location'], 16))
                    if generation.manifest['observation'] != observation:
                        raise ValueError('shared generation observation plan changed')
                return artifact
            intent = root / 'intent.json'
            if intent.exists():
                previous = json.loads(intent.read_bytes())
                owner_file = root / previous.get('owner_file', 'logs/build.log.owner.json')
                record = json.loads(owner_file.read_bytes()) if owner_file.is_file() else None
                if ((record is not None and OwnedProcess.writer_active(record))
                        or previous.get('status') != 'failed' and
                        (record is None or _identity(previous['owner']['pid']) == previous['owner'])):
                    raise ProcessOwnershipError('interrupted shared generation build; refusing duplicate writer')
            if time.monotonic() >= deadline:
                raise TimeoutError('shared generation admission deadline')
            import uuid
            attempt = root / 'attempts' / uuid.uuid4().hex
            preparation = Preparation(self.path('workdir', value), attempt,
                execution_policy=value['execution_policy'])
            preparation.workdir = self.path('workdir', value)
            preparation.concrete = self.path('concrete_run', value)
            preparation.generation = attempt / 'artifact'
            attempt.mkdir(parents=True)
            _publish(attempt / 'execution-policy.json', value['execution_policy'])
            state = {'owner': _identity(os.getpid()), 'destination': destination, 'status': 'building',
                     'plan_sha256': value['plan_sha256'],
                     'owner_file': str((preparation.logs / 'build.log.owner.json').relative_to(root))}
            def save_intent():
                _publish(attempt / 'intent.json', state)
                _publish(intent, state)
            save_intent()
            process = None
            primary = None
            try:
                process = preparation.start('build', preparation.generation_argv(destination,
                    observation_plan=self.path('plan', value), **preparation.generation_inputs(weakness)))
                while process.poll() is None and time.monotonic() < deadline:
                    time.sleep(min(.02, max(0., deadline - time.monotonic())))
                if process.poll() is None:
                    raise TimeoutError('shared generation build deadline')
                if process.poll() != 0:
                    raise ValueError(f'shared generation build exited {process.poll()}')
                generation = load_generation(preparation.generation, preparation.concrete)
                if generation.destination != destination:
                    raise ValueError('shared generation action differs from request')
                fallback = preparation.generation_fallback_argv(generation,
                    observation_plan=self.path('plan', value))
                if fallback is not None:
                    if time.monotonic() >= deadline:
                        raise TimeoutError('shared generation fallback admission deadline')
                    state['allocator_fallback'] = json.loads(
                        (attempt / 'generation-fallback.json').read_bytes())
                    state['owner_file'] = str((preparation.logs / 'build-fallback.log.owner.json').relative_to(root))
                    save_intent()
                    process = preparation.start('build-fallback', fallback)
                    while process.poll() is None and time.monotonic() < deadline:
                        time.sleep(min(.02, max(0., deadline - time.monotonic())))
                    if process.poll() is None:
                        raise TimeoutError('shared generation fallback build deadline')
                    if process.poll() != 0:
                        raise ValueError(f'shared generation fallback build exited {process.poll()}')
                    generation = load_generation(preparation.generation, preparation.concrete)
                    if generation.destination != destination:
                        raise ValueError('shared generation fallback action differs from request')
                _publish(receipt, {'generation_id': generation.generation_id, 'destination': destination,
                    'plan_sha256': value['plan_sha256'],
                    'artifact': str(preparation.generation.relative_to(root))})
                state['status'] = 'complete'
                return preparation.generation
            except BaseException as error:
                primary = error
                state.update(status='failed', reason=str(error))
                raise
            finally:
                try:
                    if process is not None:
                        status_error = None
                        try:
                            pending = process.poll() is None
                        except BaseException as error:
                            pending = True
                            status_error = error
                        if pending:
                            now = time.monotonic()
                            try:
                                process.stop(max(deadline, now + 2.), cooperative=now < deadline)
                            except BaseException as error:
                                original = primary or status_error
                                if original is None:
                                    raise
                                from .producers import _add_note
                                if error is not original:
                                    _add_note(original, f'build cleanup failed: {error}')
                        if primary is None and status_error is not None:
                            raise status_error
                finally:
                    save_intent()


def run_preparation(coord):
    """Keep ownership in this process while consumers independently use live commits."""
    if coord.shared_preparation is not None or coord.generation_path is not None:
        raise ValueError('prepare requires a fresh named source, not another preparation/generation')
    root = coord.output
    manifest = root / 'preparation.json'
    with Journal(root, {**coord._identity(), 'role': 'shared-original-owner'}, coord.limits,
            protected_paths=(coord.source,), extend_budget=coord.extend_budget) as coord.journal:
        coord.limits = coord.journal.tighten_remaining(coord.remaining_timeout)
        if coord.journal.completed:
            return coord.journal.final_result
        coord.root = root
        coord.preparation = Preparation(coord.source, root, execution_policy=coord.execution_policy)
        coord.control = root / 'control'
        coord._restore_processes()
        value = None
        try:
            coord.preparation.stage_source()
            if not coord._stage('setup', coord.preparation.setup_argv(), coord.journal.remaining('collect')):
                raise ValueError(str(coord.gaps))
            coord.concrete_run = coord.preparation.concrete
            if not coord._owns('concrete'):
                coord._launch('concrete', coord.preparation.concrete_argv(coord.journal.remaining('collect'),
                    child_timeout=coord.concrete_child_timeout))
            from binradar.concrete_stream import WATERMARK
            while not (coord.concrete_run / WATERMARK).is_file():
                if coord._concrete_finished() or coord.journal.remaining('collect') <= 0:
                    raise ValueError('shared original has no committed identity')
                time.sleep(coord.poll_interval)
            if manifest.exists():
                value = SharedPreparation(manifest).load()
                if 'concrete' in coord.lost_producers:
                    coord.gaps['concrete'] = 'shared-original-owner-lost'
                if value['status'] == 'ready':
                    value['owner'] = _identity(os.getpid())
                    _publish(manifest, value)
            else:
                coord._stage_output('plan')
                if not coord._stage('plan', coord.preparation.plan_argv(coord.planner_timeout,
                        subject_timeout=coord.journal.remaining('collect'),
                        max_wait=coord.journal.remaining('collect')), coord.journal.remaining('collect')):
                    raise ValueError(str(coord.gaps))
                admission = admit_plan(coord.preparation, allow_k0=coord.allow_k0_fallback)
                coord.journal.set('plan_admission', admission)
                coord._prepare_plan(admission['path'])
                from binradar.gpe_generation import _run_binding
                from binradar.patch_selection import _destinations
                binding, boundary = _run_binding(coord.concrete_run)
                plan = Path(admission['path'])
                value = {'format': 'gpe-shared-preparation-v2', 'status': 'ready',
                    'owner': _identity(os.getpid()), 'source': str(coord.source),
                    'workdir': 'workdir', 'concrete_run': 'concrete',
                    'run': binding, 'boundary': boundary, 'plan': str(plan.relative_to(root)),
                    'plan_sha256': hashlib.sha256(plan.read_bytes()).hexdigest(),
                    'admission': admission, 'execution_policy': coord.execution_policy,
                    'actions': _destinations(coord.preparation.input_source / 'destinations'),
                    'schedule': {'requested': coord.limits.__dict__ if hasattr(coord.limits, '__dict__') else
                        {key: getattr(coord.limits, key) for key in coord.limits.__slots__},
                        'deadlines': coord.journal.deadlines}}
                _publish(manifest, value)
            # Readiness is not collection closure. Only this owner drains the writer.
            while not coord._concrete_finished() and coord.journal.remaining('collect') > 0:
                time.sleep(min(coord.poll_interval, coord.journal.remaining('collect')))
        except KeyboardInterrupt:
            coord.gaps['owner'] = 'interrupted'
        except (OSError, ValueError, RuntimeError) as error:
            coord.gaps['owner'] = str(error)
        finally:
            process = coord.processes.get('concrete')
            try:
                if process is not None:
                    from binradar.concrete_stream import WATERMARK
                    watermark = coord.preparation.concrete / WATERMARK
                    boundary = json.loads(watermark.read_bytes()) if watermark.is_file() else {}
                    if boundary.get('terminal_reason') is None:
                        coord.journal.set('concrete_stop_requested', True)
                    process.stop(min(coord.journal.deadline('end'),
                        time.monotonic() + coord.limits.drain))
            except (OSError, ValueError, RuntimeError) as error:
                coord.cleanup_gaps['concrete'] = str(error)
            try:
                coord._stop_all()
            except (OSError, ValueError, RuntimeError) as error:
                coord.cleanup_gaps['owner'] = str(error)
        if value is not None:
            from binradar.gpe_generation import _run_binding
            try:
                binding, boundary = _run_binding(coord.concrete_run)
                if binding != value['run']:
                    raise ValueError('shared original identity changed during closure')
                requested = coord.journal.get('concrete_stop_requested', False)
                reason = boundary.get('terminal_reason')
                status = coord.completed_processes.get('concrete') if process is None else process.poll()
                if reason is None:
                    coord.gaps.setdefault('concrete', 'producer-closed-without-terminal')
                elif reason == 'failed' or reason == 'cancelled' and not requested:
                    coord.gaps['concrete'] = 'producer-' + reason
                if status not in (None, 0) and not (requested and reason == 'cancelled'):
                    coord.gaps.setdefault('concrete', f'producer-exit:{status}')
                value['boundary'] = boundary
            except (OSError, ValueError, RuntimeError) as error:
                coord.gaps['concrete'] = str(error)
            value.update(status='partial' if coord.gaps or coord.cleanup_gaps else 'closed',
                owner=_identity(os.getpid()), gaps=coord.gaps, cleanup_gaps=coord.cleanup_gaps)
            _publish(manifest, value)
        failed = bool(coord.gaps or coord.cleanup_gaps)
        result = {'status': ('infrastructure_error' if value is None else 'partial') if failed else 'prepared',
            'preparation': str(manifest) if value is not None else None,
            'reason': coord.gaps, 'cleanup_gaps': coord.cleanup_gaps, 'verified': False}
        return coord.journal.complete(result)
