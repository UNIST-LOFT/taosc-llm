"""Opt-in, subject-wide ownership of evidence collection and GPE search."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time
import uuid

from binradar.gpe_evaluation import Oracle
from binradar.gpe_generation import load_generation
from binradar.gpe_replay import GPEReplayClient, ResidentInventory

from .journal import Journal, Limits, schedule_limits
from .producers import OwnedProcess, Preparation, ProcessOwnershipError, _add_note, stop_generation
from .publication import _atomic, _json
from .store import EvidencePool
from .warm import WarmRunner, _function_batches


@dataclass(frozen=True)
class EpochPolicy:
    first_cases: int = 32
    first_wait: float = 120
    drained_wait: float = 30
    growth_cases: int = 64
    growth_fraction: float = .25
    growth_minimum: int = 16
    interval: float = 300
    priority_cooldown: float = 60

    def __post_init__(self):
        if any(not math.isfinite(value) or value < 0 for value in asdict(self).values()):
            raise ValueError('epoch thresholds must be finite and nonnegative')
        if self.first_cases < 1 or self.growth_cases < 1 or self.growth_minimum < 1:
            raise ValueError('epoch count thresholds must be positive')

    def first(self, counts, *, elapsed, drained, closed, frozen=False):
        if frozen:
            # Finite membership is known before workers execute it. Neither its
            # receipt nor the wait trigger may turn one fast target into the
            # entire first scope while the offered backlog is still warming.
            return counts['targets'] > 0 and (counts['system'] >= self.first_cases or drained and closed)
        return (counts['targets'] > 0 and
                (counts['system'] >= self.first_cases or elapsed >= self.first_wait
                 or drained and elapsed >= self.drained_wait or closed))

    def due(self, before, after, *, elapsed, closed=False):
        # closed is a pending one-shot event, not the producer's sticky state.
        if closed:
            return True
        if all(before[domain] == after[domain] for domain in ('system', 'function')):
            return False
        changes = [after[domain] - before[domain] for domain in ('system', 'function')]
        growth = any(delta >= self.growth_cases or
                     delta >= self.growth_minimum and delta >= before[domain] * self.growth_fraction
                     for domain, delta in zip(('system', 'function'), changes))
        priority = ((before['normals'] == 0 < after['normals']) or
                    (before['function'] == 0 < after['function']))
        return (growth or elapsed >= self.interval or
                priority and elapsed >= self.priority_cooldown)


class Coordinator:
    def __init__(self, output, *, source=None, generation=None, concrete_run=None,
                 resident_run=None, system_only=False, limits=Limits(), policy=EpochPolicy(),
                 workers=4, case_timeout=None, memory_mb=None, normal_exit=0,
                 search=None, slice_seconds=30, poll_interval=.1, shortlist_size=8,
                 destination=None, observation_plan=None, planner_timeout=None,
                 child_timeout=None, attempts=0, entrypoint=None, overwrite=False,
                 progress_file=None, llm_slots=None, llm_slot_dir=None,
                 post_reconcile_hook=None, post_reconcile_reserve=0.0,
                 yield_unrepaired=False, execution_policy=None, preparation=None,
                 concrete_child_timeout=None, warm_timeout=None, mount_namespace=None,
                 capture_max_bytes=None, lifetime_source=None, remaining_timeout=None,
                 allow_k0_fallback=False, max_destinations=16, warm_remaining=None,
                 paired_schedule=None, allocated_schedule=False, extend_budget=False,
                 static_cache_dir=None, frozen_view=None):
        from binradar.gpe_policy import resolve_execution_policy, validate_execution_policy
        from .preparation import _journal_identity
        self._saved_identity = None if overwrite else _journal_identity(output)
        saved_view = (self._saved_identity or {}).get('frozen_view')
        self.frozen_view = None
        if frozen_view is not None or saved_view is not None:
            from .store import _load_frozen_view
            self.frozen_view = _load_frozen_view(
                saved_view if frozen_view is None else frozen_view, Path(output).resolve())
            view = self.frozen_view
            if saved_view is not None and view.reference(Path(output).resolve()) != saved_view:
                raise ValueError('frozen view changed on resume')
            if preparation is not None:
                raise ValueError('frozen view cannot be combined with live preparation')
            if source is not None and Path(source).resolve() != view.source:
                raise ValueError('frozen view differs from requested init source')
            if concrete_run is not None and Path(concrete_run).resolve() != view.run:
                raise ValueError('frozen view differs from requested concrete source')
            if paired_schedule is not None or post_reconcile_reserve:
                raise ValueError('frozen views require independent consumers, not paired execution')
            source, concrete_run = view.source, view.run
        if execution_policy is None and not overwrite:
            from .preparation import resume_policy
            execution_policy = resume_policy(output, {'case_timeout': case_timeout,
                'memory_mb': memory_mb, 'planner_timeout': planner_timeout, 'child_timeout': child_timeout, 'warm_timeout': warm_timeout,
                'concrete_child_timeout': concrete_child_timeout, 'mount_namespace': mount_namespace,
                'capture_max_bytes': capture_max_bytes, 'lifetime_source': lifetime_source})
        self.shared_preparation = None
        if preparation is not None:
            from .preparation import SharedPreparation, _prepared_policy
            self.shared_preparation = SharedPreparation(preparation)
            shared = self.shared_preparation.load()
            if any(value is not None for value in (source, generation, concrete_run, observation_plan)):
                raise ValueError('preparation cannot be combined with source/generation/concrete/plan')
            source = self.shared_preparation.path('workdir', shared)
            concrete_run = self.shared_preparation.path('concrete_run', shared)
            observation_plan = self.shared_preparation.path('plan', shared)
            from binradar.gpe_policy import execution_identity
            if (execution_policy is not None and
                    execution_identity(execution_policy) != execution_identity(shared['execution_policy'])):
                raise ValueError('prepared execution policy differs from requested policy')
            if execution_policy is None:
                options = {key: value for key, value in {
                    'case_timeout': case_timeout, 'memory_mb': memory_mb, 'planner_timeout': planner_timeout, 'child_timeout': child_timeout,
                    'warm_timeout': warm_timeout, 'concrete_child_timeout': concrete_child_timeout,
                    'mount_namespace': mount_namespace, 'capture_max_bytes': capture_max_bytes,
                    'lifetime_source': lifetime_source}.items() if value is not None}
                execution_policy = _prepared_policy(shared['execution_policy'], options)
            if shared.get('admission', {}).get('k0_fallback'):
                if resident_run is not None:
                    raise ValueError('K=0 fallback cannot borrow FUNCTION inventory')
                system_only = True
        if execution_policy is None:
            from binradar.gpe_policy import resolve_frozen_policy
            resolve = resolve_frozen_policy if self.frozen_view is not None else resolve_execution_policy
            self.execution_policy = resolve(source, options={
                'case_timeout': case_timeout, 'memory_mb': memory_mb, 'planner_timeout': planner_timeout,
                'child_timeout': child_timeout, 'concrete_child_timeout': concrete_child_timeout,
                'warm_timeout': warm_timeout, 'mount_namespace': mount_namespace,
                'capture_max_bytes': capture_max_bytes, 'lifetime_source': lifetime_source})
        else:
            self.execution_policy = validate_execution_policy(execution_policy)
        effective = self.execution_policy['effective']
        child_timeout = effective.get('child_timeout', 60) if child_timeout is None else child_timeout
        options = {'case_timeout': case_timeout, 'memory_mb': memory_mb,
            'planner_timeout': planner_timeout, 'child_timeout': child_timeout, 'warm_timeout': warm_timeout,
            'concrete_child_timeout': concrete_child_timeout, 'mount_namespace': mount_namespace,
            'capture_max_bytes': capture_max_bytes, 'lifetime_source': lifetime_source}
        if any(value is not None for value in options.values()):
            supplied = resolve_execution_policy(None, options=options, environ={})
            if any(effective[key] != supplied['effective'][key]
                   for key, value in options.items() if value is not None):
                raise ValueError('explicit execution policy contradicts consumer options')
        case_timeout, memory_mb, planner_timeout = (effective[key] for key in
            ('case_timeout', 'memory_mb', 'planner_timeout'))
        self.warm_timeout = effective['warm_timeout']
        self.concrete_child_timeout = effective['concrete_child_timeout']
        self.remaining_timeout, self.warm_remaining = remaining_timeout, warm_remaining
        self.allow_k0_fallback = allow_k0_fallback
        if max_destinations != 'all' and (type(max_destinations) is not int or max_destinations < 1):
            raise ValueError('max_destinations must be positive or all')
        self.max_destinations = max_destinations
        self.output = Path(output).resolve()
        self.static_cache_dir = (self.output / 'static-analysis-cache' if static_cache_dir is None
                                 else Path(static_cache_dir).resolve())
        self.source = None if source is None else Path(source).resolve(strict=True)
        self._supplied_generation = generation is not None
        self.generation_path = None if generation is None else Path(generation).resolve(strict=True)
        self.concrete_run = None if concrete_run is None else Path(concrete_run).resolve(strict=True)
        self.resident_run = None if resident_run is None else Path(resident_run).resolve(strict=True)
        if self.shared_preparation is None and self.frozen_view is None and (self.generation_path is None) != (self.concrete_run is None):
            raise ValueError('existing generation and concrete run must be supplied together')
        if self.generation_path is None and self.source is None:
            raise ValueError('a fresh subject requires an immutable init source')
        if not system_only and self.resident_run is None and self.source is None:
            raise ValueError('resident generation requires source, resident-run, or explicit system-only')
        if system_only and resident_run is not None:
            raise ValueError('system-only cannot import a resident')
        for value in (case_timeout, slice_seconds, poll_interval, planner_timeout):
            if not math.isfinite(value) or value <= 0:
                raise ValueError('worker and operation time limits must be finite and positive')
        if workers < 1 or workers > 32 or shortlist_size < 1 or child_timeout < 1 or attempts < 0:
            raise ValueError('invalid worker, shortlist, or resident limits')
        if limits.drain <= 0 or limits.cleanup <= 0:
            raise ValueError('coordinator needs positive drain and cleanup reserves')
        if llm_slots is not None and (type(llm_slots) is not int or llm_slots < 1):
            raise ValueError('llm_slots must be a positive integer')
        self.limits, self.policy = limits, policy
        self.workers, self.memory_mb, self.normal_exit = workers, memory_mb, normal_exit
        # Drain limits execution, not the admitted case/oracle identity.
        self.case_timeout = case_timeout
        self.search = dict(search or {'mode': 'no-llm'})
        operation_timeout = self.search.get('operation_timeout', 3600)
        if not math.isfinite(operation_timeout) or not 0 < operation_timeout <= 3600:
            raise ValueError('model operation timeout must be positive and at most 3600 seconds')
        self.slice_seconds, self.poll_interval, self.shortlist_size = slice_seconds, poll_interval, shortlist_size
        self.system_only, self.destination = system_only, destination
        self.observation_plan = None if observation_plan is None else Path(observation_plan).resolve(strict=True)
        self.planner_timeout, self.child_timeout = planner_timeout, child_timeout
        self.attempts, self.entrypoint, self.overwrite = attempts, entrypoint, overwrite
        self.progress_file = None if progress_file is None else Path(progress_file).resolve()
        self.llm_slots = llm_slots
        self.llm_slot_dir = None if llm_slot_dir is None else Path(llm_slot_dir).resolve()
        if (not math.isfinite(post_reconcile_reserve) or post_reconcile_reserve < 0
                or post_reconcile_reserve and post_reconcile_reserve >= limits.end - limits.cleanup):
            raise ValueError('post-reconcile reserve must leave time before subject cleanup')
        self.post_reconcile_hook = post_reconcile_hook
        self.paired_candidate_eligible = False
        self.paired_stopped_guards = ()
        self.post_reconcile_reserve = post_reconcile_reserve
        self.paired_schedule = paired_schedule
        self.allocated_schedule = allocated_schedule
        self.extend_budget = extend_budget
        self._next_preparation_poll = 0.0
        self._destination_reader = None
        self._plan_metadata = {}
        self.yield_unrepaired = yield_unrepaired
        self._last_progress_phase = None
        self._llm_slot_wait = 0.0
        self._rusage_start = None
        self.processes = {}
        self.owned_names = set()
        self.lost_producers = set()
        self.completed_processes = {}
        self.gaps = {}
        self.cleanup_gaps = {}
        self._cleanup_deadline = None
        self._cleanup_attempted = False
        self._cleanup_failures = []
        self.generation = self.pool = self.warm = self.worker = None
        self.request = None
        self.collection_cutoff = False
        self.collection_frozen = False
        self.imported = False
        self.function_prefix_complete = False
        self.pinned_resident = None
        self.function_batches = None
        self.function_import_failed = False
        self.concrete_closure_consumed = False
        self.last_counts = None
        self.last_status_version = None
        self.status = {}
        self.response = None
        self.paused = False
        self.search_phase = 'search'
        self.next_resident_poll = self.next_concrete_poll = 0.
        self.resident_client = None
        self.cancel_sent = False
        self.result = None

    def _emit_progress(self, phase: str, **extra) -> None:
        if self.progress_file is None or (phase == self._last_progress_phase and not extra):
            return
        self._last_progress_phase = phase
        payload = {
            'phase': phase,
            'mode': self.search.get('mode', 'no-llm'),
            'updated': time.time(),
            **extra,
        }
        try:
            self.progress_file.parent.mkdir(parents=True, exist_ok=True)
            _atomic(self.progress_file, _json(payload))
        except OSError:
            pass

    def _identity(self):
        identity = {'format': 'gpe-subject-v2',
                'paths': {key: None if value is None else str(value) for key, value in (
                    ('source', self.source), ('generation', self.generation_path),
                    ('concrete_run', self.concrete_run), ('resident_run', self.resident_run),
                    ('observation_plan', self.observation_plan))},
                'system_only': self.system_only, 'policy': asdict(self.policy),
                'execution_policy': self.execution_policy,
                'preparation': None if self.shared_preparation is None else str(self.shared_preparation.manifest),
                'allow_k0_fallback': self.allow_k0_fallback, 'max_destinations': self.max_destinations,
                'workers': self.workers, 'case_timeout': self.case_timeout,
                'memory_mb': self.memory_mb, 'normal_exit': self.normal_exit,
                'search': self.search, 'shortlist_size': self.shortlist_size,
                'destination': self.destination, 'planner_timeout': self.planner_timeout,
                'child_timeout': self.child_timeout, 'attempts': self.attempts,
                'entrypoint': self.entrypoint, 'slice_seconds': self.slice_seconds,
                **({'post_reconcile_reserve': self.post_reconcile_reserve}
                   if self.post_reconcile_reserve else {})}
        if self.frozen_view is not None:
            identity['frozen_view'] = self.frozen_view.reference(self.output)
            identity['frozen_inputs'] = self.frozen_view.binding
        defaults = {'mode': 'no-llm', 'statement': None, 'weakness': None,
                    'provider_env': None, 'max_atoms': 1024, 'beam_width': 12, 'rounds': 4,
                    'operation_timeout': 3600, 'fixed_first': True,
                    'session_feedback': False, 'fixed_only': False}
        def search_identity(search):
            return {key: value for key, value in search.items()
                    if key not in defaults or value != defaults[key]}
        identity['search'] = search_identity(self.search)
        saved = self._saved_identity
        if saved is not None:
            if search_identity(saved.get('search', {})) == identity['search']:
                identity['search'] = saved.get('search', {})
            for key, default in (('preparation', None), ('allow_k0_fallback', False),
                                 ('max_destinations', 16)):
                if key not in saved and identity[key] == default:
                    identity.pop(key)
            if 'execution_policy' not in saved:
                from binradar.gpe_policy import resolve_execution_policy
                historical = resolve_execution_policy(None, options={key: saved[key] for key in
                    ('case_timeout', 'memory_mb', 'planner_timeout') if key in saved}, environ={})
                if self.execution_policy['effective'] == historical['effective']:
                    identity.pop('execution_policy')
        return identity

    def _launch(self, name, argv):
        sequence = self.journal.get('process_sequence', 0) + 1
        process_name = f'{name}-{sequence}'
        self.journal.checkpoint({'process_sequence': sequence, 'launching': {
            'name': name, 'owner': str(self.preparation.logs / (process_name + '.log.owner.json'))}},
            event='process-launching')
        process = self.preparation.start(process_name, argv)
        self.processes[name] = process
        self.owned_names.add(name)
        records = self.journal.get('processes', {})
        records[name] = process.record()
        self.journal.checkpoint({'processes': records, 'launching': None},
            event='process-started', detail={'name': name, 'pid': process.pid})
        return process

    def _restore_processes(self):
        launching = self.journal.get('launching')
        if launching is not None:
            owner = Path(launching['owner'])
            if not owner.is_file():
                raise ProcessOwnershipError('interrupted launch has no ownership record; cannot duplicate it')
            records = self.journal.get('processes', {})
            records[launching['name']] = json.loads(owner.read_bytes())
            self.journal.checkpoint({'processes': records, 'launching': None}, event='launch-recovered')
        records = self.journal.get('processes', {})
        self.owned_names.update(records)
        for name, record in records.items():
            status = OwnedProcess.completed_status(record)
            if status is not None:
                self.completed_processes[name] = status
                continue
            try:
                process = OwnedProcess.attach(record)
            except ProcessOwnershipError:
                if OwnedProcess.writer_active(record):
                    raise ProcessOwnershipError(f'{name}: active writer cannot be safely reattached')
                if name in ('concrete', 'resident'):
                    # A missing owner receipt cannot authorize a fresh writer.
                    self.lost_producers.add(name)
                continue
            self.processes[name] = process
        if 'search' in self.processes:
            # Recover every other owner before a stale publisher's stop can
            # fail. Finalization must still reach those trees after that error.
            deadline = min(self.journal.deadline('end'), time.monotonic() + self.limits.cleanup)
            # This recovery attempt is not the final owner sweep. If it expires,
            # finalization still gets its single bounded emergency reap window.
            self._stop_process('search', deadline=deadline, required=True)
        pending = self.journal.get('pending_operation')
        self.resume_reconcile = (pending['epoch_id'] if pending and pending['kind'] == 'reconcile' else None)
        response = self.control / 'response.json'
        self.recovered_operation = None
        if pending and response.is_file():
            value = json.loads(response.read_bytes())
            if value.get('id') == pending['id'] and 'result' in value:
                self.recovered_operation = (pending, value)
        # A terminal child acknowledgement settles actual use. Unknown or
        # interrupted work retains its reservation, including elapsed downtime.
        for work in self.journal.pending():
            recovered = self.recovered_operation if pending and work['id'] == pending['id'] else None
            value = recovered[1] if recovered is not None else None
            seconds = (value.get('elapsed_seconds') if value is not None else
                       max(0, self.journal.elapsed() - work['started']))
            self.journal.finish(work['id'], {'reason': value['result']['reason'] if value else 'interrupted-on-resume'},
                                search_seconds=seconds, interrupted=value is None)
        self.journal.set('pending_operation', None)
        self.status = self.journal.get('archive_checkpoint', {})

    def _owns(self, name):
        return name in self.owned_names or name in self.processes

    def _stage_output(self, name):
        paths = self.journal.get('stage_outputs', {})
        current = Path(paths.get(name, self.preparation.plan.parent if name == 'plan' else self.preparation.generation))
        settled = self.journal.get('stages', {}).get(name) == 'complete' or self.completed_processes.get(name) == 0
        if name not in self.processes and not settled and current.exists():
            # Previous writer is settled/inactive. Retain its partial evidence;
            # a fresh attempt never overwrites or deletes that directory.
            current = self.root / (('planning-' if name == 'plan' else 'generation-') + uuid.uuid4().hex)
        paths[name] = str(current)
        self.journal.set('stage_outputs', paths)
        if name == 'plan':
            self.preparation.plan = current / 'observation-plan.json'
        else:
            self.preparation.generation = current

    def _stage(self, name, argv, timeout):
        saved = self.journal.get('stages', {})
        if saved.get(name) == 'complete':
            return True
        if self.completed_processes.get(name) == 0:
            saved[name] = 'complete'
            self.journal.set('stages', saved)
            return True
        if timeout <= 0 or self.journal.remaining('collect') <= 0:
            self.gaps[name] = 'stage-deadline'
            return False
        process = self.processes.get(name)
        if process is None:
            process = self._launch(name, argv)
        end = min(self.journal.deadline('collect'), time.monotonic() + timeout)
        while process.poll() is None and time.monotonic() < end:
            time.sleep(min(self.poll_interval, max(0, end - time.monotonic())))
        if process.poll() is None:
            self._stop_process(name)
            self.gaps[name] = 'stage-deadline'
            return False
        if process.poll() != 0:
            self.gaps[name] = f'stage-exit:{process.poll()}'
            return False
        saved[name] = 'complete'
        self.journal.set('stages', saved)
        return True

    def _load_generation(self, path, run):
        if self.frozen_view is None:
            generation = load_generation(path, run)
            if generation.manifest.get('frozen_view') is not None:
                raise ValueError('frozen generation consumption requires --frozen-view')
            return generation
        return load_generation(path, run, frozen_view=self.frozen_view)

    def _destination_sample(self, generation):
        from itertools import chain
        from binradar.concrete_stream import ConcreteReader
        from binradar.binradar_verifier import concrete_fault_addr_from_row

        if self.frozen_view is not None:
            self.frozen_view.validate(verify_inputs=False)
            rows, identity = self.frozen_view.rows, self.frozen_view.identity
            if (self.frozen_view.run_binding != generation.manifest['run']
                    or self.frozen_view.binding != generation.manifest.get('frozen_inputs')):
                raise ValueError('destination preflight differs from selected frozen view')
        else:
            if self._destination_reader is None:
                self._destination_reader = ConcreteReader(self.concrete_run)
            reader = self._destination_reader
            reader.poll(check_inputs=False)
            rows = reader._admission.by_id.values() if reader._admission is not None else ()
            boundary, identity = reader.boundary, reader.identity
            if boundary is None or {'run_id': boundary['run_id'], 'identity': identity,
                    'execution': boundary.get('execution')} != generation.manifest['run']:
                raise ValueError('destination preflight differs from the committed original run')
        representative_id = (None if self.frozen_view is None else self.frozen_view.representative_id)
        representative = next((row for row in rows
            if (row['id'] == representative_id if representative_id is not None else
                row['sha256'] == identity['poc']['sha256'])), None)
        fault = None if representative is None else concrete_fault_addr_from_row(representative['original'])
        if not fault:
            # An explicit plan can precede the first committed reproduction.
            # Full action warming may still admit it later; no preflight repair
            # or guard-wide rejection can be inferred from an absent target.
            return []
        # Pin only already committed cases. Never wait for future normal controls
        # or make the first full warm depend on a growing producer inventory.
        sample, counts = [], {'target': 0, 'normal': 0}
        ordered = chain((representative,), (row for row in rows if row is not representative))
        for row in ordered:
            original = row['original']
            scope = ('normal' if original['exit'] == 'ok' else
                     'target' if concrete_fault_addr_from_row(original) == fault else None)
            if scope is not None and counts[scope] < 2:
                if self.frozen_view is not None:
                    self.frozen_view.validate_row(row)
                else:
                    from binradar.native_exec import cached_sha256
                    if cached_sha256(row['path']) != row['sha256']:
                        raise ValueError('destination preflight input identity changed')
                sample.append({'id': row['id'], 'path': str(row['path']), 'sha256': row['sha256'],
                               'scope': scope, 'fault': fault})
                counts[scope] += 1
            if counts['target'] == counts['normal'] == 2:
                break
        return sample

    def _destination_observation(self, engine, case, selection, result, scope, fault):
        from binradar.gpe_evaluation import NEUTRAL
        from binradar.gpe_selection import Observation

        record = result.recording
        hits, fired, trapped = None, False, False
        if record is not None:
            engine._bound(case, record)
            log = record.branch_log
            if record.actual == selection and log is not None and log.selection == selection:
                # Prefix activity survives gaps. A decision-only result carries
                # an exact-selector QASAN outcome, never a reusable scalar vector.
                fired, trapped = 1 in log.branches, 2 in log.branches
                if log.complete and record.completed:
                    if (result.source == 'executed' and result.verdict in ('pass', 'fail')
                            and record.gap is None):
                        hits = len(log.branches)
                    else:
                        try:
                            engine._authenticate(record, retain=False)
                        except ValueError:
                            pass
                        else:
                            hits = len(log.branches)
            elif (result.verdict in ('pass', 'fail') and record.actual.descriptor == NEUTRAL
                    and log is not None and log.complete):
                # Evaluator proved equality with the entire neutral vector.
                hits = len(log.branches)
        outcome = None
        if result.verdict in ('pass', 'fail') and result.outcome is not None:
            observed = result.outcome
            if observed.kind in ('normal', 'qasan-normal'):
                outcome = 'normal'
            elif observed.kind == 'qasan-crash':
                outcome = 'target' if observed.value == fault else 'other-crash'
            elif observed.kind == 'signal':
                outcome = 'target' if observed.value == self._destination_signal else 'other-crash'
        return Observation(scope, outcome, hits, fired or result.prefix_fired,
                           trapped or result.verdict == 'rejected')

    def _destination_trial(self, generation, statement, sample, deadline):
        from binradar.gpe_evaluation import Evaluator

        engine = Evaluator(generation, cache_bytes=0, execution_deadline=deadline,
                           execution_policy=self.execution_policy)
        try:
            return self._destination_trial_with_engine(engine, generation, statement, sample, deadline)
        finally:
            engine.close()

    def _destination_trial_with_engine(self, engine, generation, statement, sample, deadline):
        from binradar.gpe_evaluation import NEUTRAL, Selection, system_oracle
        from binradar.gpe_selection import Observation, decide

        oracle = system_oracle(generation, Oracle('normal', self.normal_exit))
        selection = engine.selection(statement)
        observations = []
        self._destination_signal = None
        for row in sample:
            if time.monotonic() >= deadline:
                observations.append(Observation(row['scope'], None, None))
                continue
            try:
                case = engine.system_case(Path(row['path']), oracle=oracle, timeout=self.case_timeout,
                    memory_mb=self.memory_mb, admitted_sha256=row['sha256'])
                neutral = engine.evaluate(case, Selection(NEUTRAL, id=0))
                record = neutral.recording
                observed = neutral.outcome
                expected = 'qasan-normal' if oracle.kind == 'qasan-normal' else 'normal'
                aligned = (neutral.verdict in ('pass', 'fail') and record is not None
                    and record.completed and record.gap is None and observed is not None)
                if aligned:
                    # Direct pass/fail authenticates the independent branch and
                    # outcome channels; truncated scalar capture is never reused.
                    aligned = bool(record.branch_log.branches)
                    if row['scope'] == 'normal':
                        aligned &= (observed.kind == expected
                                    and (oracle.kind == 'qasan-normal' or observed.value == self.normal_exit))
                    elif oracle.kind == 'qasan-normal':
                        aligned &= observed.kind == 'qasan-crash' and observed.value == row['fault']
                    else:
                        aligned &= observed.kind == 'signal'
                        if aligned:
                            self._destination_signal = observed.value
                if not aligned:
                    observations.append(Observation(row['scope'], None, None))
                    continue
                result = (engine.evaluate(case, selection, evidence=record, capture=False)
                          if oracle.kind == 'qasan-normal' and selection.descriptor != NEUTRAL else
                          engine.evaluate(case, selection, evidence=record))
                if result.verdict == 'rejected' and result.reason == 'authenticated-semantic-trap':
                    # Preserve the generation-wide veto even when a later full
                    # search uses another pool or the host stops mid-preflight.
                    state = self.journal.get('destination_trials')
                    vetoes = state.setdefault('trap_vetoes', {}).setdefault(generation.generation_id, {})
                    vetoes[selection.descriptor.hex()] = {
                        'case_id': str(row['id']), 'case_identity': case.identity,
                        'reason': result.reason, 'first_divergence': result.first_divergence,
                        'recording_fingerprint': (result.recording.fingerprint
                                                  if result.recording is not None else None)}
                    self.journal.set('destination_trials', state)
                observations.append(self._destination_observation(
                    engine, case, selection, result, row['scope'], row['fault']))
            except (OSError, ValueError, RuntimeError):
                observations.append(Observation(row['scope'], None, None))
            if decide(observations).stop_guard:
                break
        return decide(observations)

    def _destination_count(self, destinations):
        return len(destinations) if self.max_destinations == 'all' else min(self.max_destinations, len(destinations))

    def _prepare_actions(self, destinations):
        saved = self.journal.get('prepared_actions')
        if saved is not None and saved != destinations:
            raise ValueError('frozen preparation action order changed')
        if saved is None:
            self.journal.set('prepared_actions', destinations)
        return destinations

    def _prepare_plan(self, plan):
        from binradar.native_exec import cached_sha256
        path = Path(plan).resolve(strict=True)
        binding = {'path': str(path), 'sha256': cached_sha256(path)}
        saved = self.journal.get('plan_binding')
        if saved is not None and saved != binding:
            raise ValueError('frozen observation plan changed on resume')
        if saved is None:
            self.journal.set('plan_binding', binding)
        key = (binding['path'], binding['sha256'])
        if key not in self._plan_metadata:
            self._plan_metadata[key] = json.loads(path.read_bytes())
        if self.frozen_view is not None:
            from binradar.gpe_generation import validate_frozen_plan
            validate_frozen_plan(self._plan_metadata[key], self.frozen_view, base=path.parent)
        if self._plan_metadata[key].get('k0_fallback'):
            if self.resident_run is not None:
                raise ValueError('K=0 fallback cannot borrow FUNCTION inventory')
            self.system_only = True
        self.preparation.plan = path
        return path

    def _prepare_destinations(self, plan, destinations, *, start_index=None):
        destinations = self._prepare_actions(destinations)
        plan = self._prepare_plan(plan)
        from binradar.general_patch import compile_patch
        from binradar.gpe_selection import (
            Decision, fixed_templates, pre_action_key, preferred_destination,
        )

        state = self.journal.get('destination_trials')
        if state is None:
            state = {'destinations': destinations, 'trials': [], 'sample': None,
                     'stopped_guards': [], 'until': None, 'selected': None}
            self.journal.set('destination_trials', state)
        if state['destinations'] != destinations:
            raise ValueError('frozen destination order changed on resume')
        if state['selected'] is not None and start_index is None:
            self.generation_path = Path(state['selected'])
            selected = next(item for item in state['trials'] if item['path'] == state['selected'])
            if self._load_generation(self.generation_path, self.concrete_run).generation_id != selected['generation_id']:
                raise ValueError('selected destination generation changed on resume')
            return True
        # Keep one admission for the chosen action's ordinary search. Small
        # subject allowances should still permit more than the first action.
        children = self.journal.get('destination_search', {}).get('trials', ())
        spent = sum(trial['result']['budget']['evaluations'] for trial in children
                    if trial.get('result') is not None)
        allowance = min(16, max(0, self.limits.max_evaluations - spent - 1))
        if start_index is not None and not any(
                trial['index'] == start_index and trial['status'] != 'building' for trial in state['trials']):
            state['until'] = None
        inputs = self.preparation.generation_inputs(self.search.get('weakness'))
        built, decisions = [], []
        indices = range(self._destination_count(destinations)) if start_index is None else (start_index,)
        for index in indices:
            destination = destinations[index]
            trial = next((item for item in state['trials'] if item['index'] == index), None)
            if trial is None:
                if index and start_index is None and (state['until'] is None or self.journal.elapsed() >= state['until']
                        or self.journal.budget()['evaluations'] >= allowance):
                    break
                if index == 0:
                    self._stage_output('build')
                    path = self.preparation.generation
                else:
                    path = self.root / 'destination-trials' / str(index) / 'generation'
                trial = {'index': index, 'destination': destination, 'path': str(path),
                         'status': 'building', 'evaluations': []}
                state['trials'].append(trial)
                self.journal.set('destination_trials', state)
            path = Path(trial['path'])
            stage = 'build' if index == 0 else f'destination-build-{index}'
            if trial['status'] == 'building':
                settled = (self.journal.get('stages', {}).get(stage) == 'complete'
                           or self.completed_processes.get(stage) == 0)
                if stage not in self.processes and not settled and path.exists():
                    # The old writer is inactive, but may have left private
                    # partial artifacts. Keep those bytes; never overwrite them.
                    path = path.with_name('generation-' + uuid.uuid4().hex)
                    trial['path'] = str(path)
                    self.journal.set('destination_trials', state)
                self.preparation.generation = path
                remaining = self.journal.remaining('collect')
                timeout = min(self.planner_timeout, remaining)
                if state['until'] is not None:
                    timeout = min(timeout, state['until'] - self.journal.elapsed())
                if self.shared_preparation is not None:
                    try:
                        path = self.shared_preparation.generation(destination,
                            weakness=self.search.get('weakness'), deadline=min(
                                self.journal.deadline('collect'), time.monotonic() + max(0., timeout)))
                        trial.update(path=str(path), status='built')
                    except TimeoutError as error:
                        trial.update(status='partial', reason=str(error))
                    except (OSError, ValueError, RuntimeError) as error:
                        trial.update(status='gap', reason=str(error))
                elif not self._stage(stage, self.preparation.generation_argv(
                        destination=destination, observation_plan=plan, **inputs), timeout):
                    trial.update(status='gap', reason=self.gaps.pop(stage, 'destination-build-failed'))
                else:
                    trial['status'] = 'built'
                if state['until'] is None:
                    state['until'] = self.journal.elapsed() + min(60., .1 * self.journal.remaining('collect'),
                        max(0., self.limits.search - self.journal.budget()['search_seconds']))
                self.journal.set('destination_trials', state)
            if trial['status'] in ('gap', 'partial'):
                continue
            try:
                generation = self._load_generation(path, self.concrete_run)
                fallback = (None if self.shared_preparation is not None else
                    self.preparation.generation_fallback_argv(generation, observation_plan=plan))
                if fallback is not None:
                    if not self._stage(f'destination-fallback-{index}', fallback,
                                       min(self.planner_timeout, self.journal.remaining('collect'))):
                        raise RuntimeError('allocator fallback build did not complete')
                    path = self.preparation.generation
                    trial['path'] = str(path)
                    generation = self._load_generation(path, self.concrete_run)
                if generation.destination != destination:
                    raise ValueError('built destination differs from its pinned trial')
                if trial.get('generation_id', generation.generation_id) != generation.generation_id:
                    raise ValueError('destination generation changed on resume')
                trial['generation_id'] = generation.generation_id
                templates = (fixed_templates(self.search.get('weakness'), generation)
                             if self.search.get('fixed_first', True) else ())
            except (OSError, ValueError, RuntimeError) as error:
                trial.update(status='gap', reason=str(error))
                self.journal.set('destination_trials', state)
                continue
            built.append((destination, path))
            if (templates and state['sample'] is None and self.journal.elapsed() < state['until']
                    and self.journal.budget()['evaluations'] < allowance):
                state['sample'] = self._destination_sample(generation)
                self.journal.set('destination_trials', state)
            accepted = False
            for statement in templates:
                guard = json.dumps([pre_action_key(generation), compile_patch(statement, generation.plan).hex()],
                                   sort_keys=True)
                evaluation = next((item for item in trial['evaluations'] if item['guard'] == guard), None)
                if evaluation is None:
                    from .evaluation import _digest
                    if (not state['sample'] or guard in state['stopped_guards']
                            or _digest(json.loads(guard)) in state.get('search_stopped_guards', ())
                            or self.journal.elapsed() >= state['until']
                            or self.journal.budget()['evaluations'] >= allowance):
                        continue
                    work_id = f'destination:{index}:{len(trial["evaluations"])}'
                    # The reservation precedes neutral and candidate execution.
                    # Interrupted admissions remain charged and become trial gaps,
                    # never implicit permission to rerun an unrecorded execution.
                    evaluation = {'guard': guard, 'statement': statement, 'status': 'pending'}
                    trial['evaluations'].append(evaluation)
                    self.journal.set('destination_trials', state)
                    if not self.journal.reserve(work_id, kind='destination-trial', evaluations=1):
                        evaluation.update(status='gap', reason='destination-admission-limit')
                        self.journal.set('destination_trials', state)
                        continue
                    started = time.monotonic()
                    deadline = min(self.journal.deadline('collect'), self.journal.deadline('search'),
                        self._reconcile_deadline(),
                        started + max(0., state['until'] - self.journal.elapsed()),
                        started + max(0., self.limits.search - self.journal.budget()['search_seconds']))
                    try:
                        decision = self._destination_trial(generation, statement, state['sample'], deadline)
                    except (OSError, ValueError, RuntimeError) as error:
                        evaluation.update(status='gap', reason=str(error))
                    else:
                        evaluation.update(status='complete', decision=asdict(decision))
                        if decision.stop_guard:
                            state['stopped_guards'].append(guard)
                    state['trap_vetoes'] = self.journal.get('destination_trials').get('trap_vetoes', {})
                    self.journal.set('destination_trials', state)
                    self.journal.finish(work_id, {'reason': evaluation.get('reason',
                        evaluation.get('decision', {}).get('reason'))},
                        search_seconds=max(0., time.monotonic() - started))
                elif evaluation['status'] == 'pending':
                    evaluation.update(status='gap', reason='interrupted-destination-trial')
                    self.journal.set('destination_trials', state)
                if evaluation['status'] == 'complete':
                    decision = Decision(**evaluation['decision'])
                    decisions.append((destination, decision))
                    accepted |= decision.accepted
            trial['status'] = 'complete'
            self.journal.set('destination_trials', state)
            if start_index is not None or accepted or not templates or all(json.dumps([pre_action_key(generation),
                    compile_patch(statement, generation.plan).hex()], sort_keys=True)
                    in state['stopped_guards'] for statement in templates):
                break
        if not built:
            self.gaps['build'] = ('stage-deadline' if self.journal.remaining('collect') <= 0
                                  or any(trial['status'] == 'partial' for trial in state['trials'])
                                  else 'no-usable-destination-generation')
            return False
        if start_index is not None:
            return True
        selected = next((destination for destination, decision in decisions if decision.accepted),
                        preferred_destination([destination for destination, _ in built], decisions))
        self.generation_path = next(path for destination, path in built if destination == selected)
        state['selected'] = str(self.generation_path)
        self.journal.set('destination_trials', state)
        return True

    def _prepare(self):
        saved_workdir = self.journal.get('workdir')
        if saved_workdir is not None:
            self.preparation.workdir = Path(saved_workdir).resolve(strict=True)
        admission = self.journal.get('plan_admission')
        if self.shared_preparation is not None:
            shared = self.shared_preparation.load()
            shared_admission = shared.get('admission')
            if admission is not None and shared_admission is not None and admission != shared_admission:
                raise ValueError('frozen shared plan admission changed')
            admission = shared_admission or admission
            if admission is not None:
                self.journal.set('plan_admission', admission)
            self._refresh_preparation_gaps(shared)
            self.preparation.workdir = self.shared_preparation.path('workdir', shared)
            self.concrete_run = self.shared_preparation.path('concrete_run', shared)
            self.preparation.concrete = self.concrete_run
            self._prepare_plan(self.shared_preparation.path('plan', shared))
        binding = self.journal.get('plan_binding')
        if binding is not None:
            self._prepare_plan(binding['path'])
        elif admission is not None:
            self._prepare_plan(admission['path'])
        if admission is not None and admission.get('k0_fallback'):
            if self.resident_run is not None:
                raise ValueError('K=0 fallback cannot borrow FUNCTION inventory')
            self.system_only = True
        self.system_only = self.system_only or self.journal.get('effective_system_only', False)
        if self.shared_preparation is not None and self.generation_path is None:
            from binradar.patch_selection import _destinations
            destinations = self._prepare_actions(_destinations(self.preparation.input_source / 'destinations'))
            if self.destination is None and len(destinations) > 1 and self.search.get('mode') != 'manual':
                if not self._prepare_destinations(self.preparation.plan, destinations):
                    return False
            else:
                destination = destinations[0] if self.destination is None else self.destination
                try:
                    self.generation_path = self.shared_preparation.generation(destination,
                        weakness=self.search.get('weakness'), deadline=self.journal.deadline('collect'))
                except TimeoutError:
                    self.gaps['build'] = 'stage-deadline'
                    return False
        if self.generation_path is None:
            self.preparation.stage_source()
            self.concrete_run = self.preparation.concrete
            if self.frozen_view is None:
                if not self._stage('setup', self.preparation.setup_argv(),
                                   min(1800, self.journal.remaining('collect'))):
                    return False
                if not self._owns('concrete'):
                    if self.journal.remaining('collect') <= 0:
                        self.gaps['concrete'] = 'collection-admission-deadline'
                        return False
                    self._launch('concrete', self.preparation.concrete_argv(
                        self.journal.remaining('collect'), child_timeout=self.concrete_child_timeout))
                from binradar.concrete_stream import WATERMARK
                while not (self.concrete_run / WATERMARK).is_file():
                    producer = self.processes.get('concrete')
                    if (producer is None or producer.poll() is not None
                            or self.journal.remaining('collect') <= 0):
                        self.gaps['concrete'] = 'missing-committed-producer-identity'
                        return False
                    time.sleep(self.poll_interval)
            else:
                self.frozen_view.validate(verify_inputs=False)
            plan = (self.preparation.plan if self.journal.get('plan_binding') is not None
                    else self.observation_plan)
            if plan is None:
                remaining = self.journal.remaining('collect')
                if remaining <= 0:
                    self.gaps['plan'] = 'stage-deadline'
                    return False
                self._stage_output('plan')
                # The planner starts at concrete elapsed=300s independently of
                # this ceiling. Keep waiting for a late prerequisite target.
                if not self._stage('plan', self.preparation.plan_argv(
                        self.planner_timeout, subject_timeout=max(0., self._reconcile_deadline() - time.monotonic()),
                        max_wait=remaining), remaining):
                    return False
                from .preparation import admit_plan
                receipt = admit_plan(self.preparation, allow_k0=self.allow_k0_fallback)
                self.journal.set('plan_admission', receipt)
                plan = Path(receipt['path'])
                if receipt['k0_fallback']:
                    self.system_only = True
            plan = self._prepare_plan(plan)
            remaining = self.journal.remaining('collect')
            if remaining <= 0:
                self.gaps['build'] = 'stage-deadline'
                return False
            from binradar.patch_selection import _destinations
            destinations = self._prepare_actions(_destinations(self.preparation.input_source / 'destinations'))
            automatic = (self.destination is None and len(destinations) > 1
                         and self.search.get('mode') != 'manual')
            if automatic:
                if not self._prepare_destinations(plan, destinations):
                    return False
            else:
                self._stage_output('build')
                if not self._stage('build', self.preparation.generation_argv(
                        destination=self.destination, observation_plan=plan,
                        **self.preparation.generation_inputs(self.search.get('weakness'))),
                        min(self.planner_timeout, remaining)):
                    return False
                self.generation_path = self.preparation.generation
        actions = self.journal.get('prepared_actions')
        if actions is None:
            actions = (self.journal.get('destination_trials') or {}).get('destinations')
        if actions is not None:
            from binradar.patch_selection import _destinations
            self._prepare_actions(actions)
            self._prepare_actions(_destinations(self.preparation.input_source / 'destinations'))
        self.generation = self._load_generation(self.generation_path, self.concrete_run)
        if (not self._supplied_generation and self.shared_preparation is None
                and self.journal.get('destination_trials') is None):
            fallback = self.preparation.generation_fallback_argv(
                self.generation, observation_plan=self.preparation.plan)
            if fallback is not None:
                if not self._stage('generation-fallback', fallback,
                                   min(self.planner_timeout, self.journal.remaining('collect'))):
                    return False
                self.generation_path = self.preparation.generation
                self.generation = self._load_generation(self.generation_path, self.concrete_run)
        # A supplied generation has already authenticated these exact plan
        # bytes. Its admitted diagnostic scope is mandatory, not a launch hint.
        if 'observation-plan.json' in self.generation.manifest['files']:
            plan = json.loads((self.generation.artifact.parent / 'observation-plan.json').read_bytes())
            if plan.get('k0_fallback'):
                if self.resident_run is not None:
                    raise ValueError('K=0 fallback cannot borrow FUNCTION inventory')
                self.system_only = True
        from binradar.gpe_policy import execution_identity
        binding = self.generation.manifest.get('execution_policy')
        if binding is not None and binding != execution_identity(self.execution_policy):
            raise ValueError('supplied generation execution policy differs from consumer policy')
        if (self.execution_policy['effective']['lifetime_source'] == 'qasan'
                and (self.generation.plan.freed_mask or self.generation.plan.ranges)
                and self.generation.manifest['providers'].get('lifetime') != 'qasan-heap-freed-shadow-v1'):
            raise ValueError('supplied generation contradicts requested qasan lifetime')
        saved = self.journal.get('generation_id')
        if saved is not None and saved != self.generation.generation_id:
            raise ValueError('coordinator generation changed on resume')
        self.journal.set('generation_id', self.generation.generation_id)
        if (not self.system_only and self.resident_run is None
                and self.journal.get('destination_trials') is None):
            self.resident_run = self.preparation.resident
            if not self._owns('resident'):
                timeout = min(self.journal.remaining('collect') + self.limits.drain,
                              self._reconcile_deadline() - time.monotonic())
                if self.journal.remaining('collect') <= 0 or timeout <= 0:
                    self.gaps['resident'] = 'resident-not-started-at-collection-cutoff'
                else:
                    self._launch('resident', self.preparation.resident_argv(
                        timeout, child_timeout=self.child_timeout,
                        attempts=self.attempts, entrypoint=self.entrypoint,
                        generation=self.generation_path, concrete_run=self.concrete_run))
        self.journal.checkpoint({'generation_path': str(self.generation_path),
                                'effective_system_only': self.system_only,
                                'workdir': str(self.preparation.workdir) if self.preparation.workdir.is_dir() else None,
                                'concrete_run': str(self.concrete_run),
                                'resident_run': None if self.resident_run is None else str(self.resident_run)},
                                event='generation-bound')
        return True

    @staticmethod
    def _destination_succeeded(result):
        candidate = result.get('candidate')
        report = candidate.get('report', {}) if candidate else {}
        qualification = report.get('qualification', {})
        return (result.get('reconciled') is True and not report.get('rejected', True)
                and qualification.get('accepted') is True and qualification.get('repairs', 0) > 0)

    def _coordinate_destinations(self):
        """Keep action-local evidence/lineage behind one original producer owner."""
        from .evaluation import _digest

        prepared = self.journal.get('destination_trials')
        state = self.journal.get('destination_search')
        planning = self.journal.get('stage_outputs', {}).get('plan', str(self.preparation.plan.parent))
        plan = Path(self.journal.get('plan_binding', {}).get('path') or
                    self.journal.get('plan_admission', {}).get('path') or
                    self.observation_plan or Path(planning) / 'observation-plan.json')
        if state is None:
            selected = next(trial['index'] for trial in prepared['trials']
                            if trial['path'] == prepared['selected'])
            # Freeze order, not speculative artifacts or equal time slices.
            order = list(range(self._destination_count(prepared['destinations'])))
            order.remove(selected)
            state = {'order': [selected, *order],
                     'limited': len(order) + 1 < len(prepared['destinations']),
                     'trials': [], 'selected': None}
            self.journal.set('destination_search', state)
        # Frozen arms first run the bounded ordered fixed preflight above, then
        # spend their synthesis allowance on one priority action. Starting a
        # fresh warm/resident/model search for every failed action just repeats
        # the expensive arm without adding shared evidence. Keep the full order
        # in the journal (including on resume), but make the synthesis cap and
        # the unsearched actions explicit.
        search_order = state['order']
        if self.frozen_view is not None:
            search_order = search_order[:1]
            state['synthesis_limit'] = 1
            self.journal.set('destination_search', state)
        prepared_by_index = {trial['index']: trial for trial in prepared['trials']}
        pending_pair = self.journal.get('paired_active')
        if pending_pair is not None:
            self.journal.checkpoint({'paired_seconds': self.journal.get('paired_seconds', 0.)
                + max(0., self.journal.elapsed() - pending_pair['elapsed']), 'paired_active': None},
                event='paired-time-recovered')
        for index in search_order:
            if state.get('fixed_exhausted'):
                break
            trial = next((item for item in state['trials'] if item['index'] == index), None)
            if trial is not None and trial.get('result') is not None:
                if state['selected'] == index:
                    break
                continue
            if state['selected'] is not None and state['selected'] != index:
                break
            if trial is None:
                completed = [item['result']['budget'] for item in state['trials']
                             if item.get('result') is not None]
                spent = self.journal.budget()
                evaluations = (self.limits.max_evaluations - spent['evaluations']
                               - sum(item['evaluations'] for item in completed))
                if (evaluations <= 0 or self.journal.remaining('collect') <= 0
                        or self.journal.remaining('search') <= 0
                        or self._reconcile_deadline() <= time.monotonic()):
                    state['limited'] = True
                    break
                if index not in prepared_by_index:
                    self._prepare_destinations(plan, prepared['destinations'], start_index=index)
                    prepared = self.journal.get('destination_trials')
                    prepared_by_index = {item['index']: item for item in prepared['trials']}
                    # A failed action build is isolated; later actions can still run.
                    self.gaps.pop('build', None)
                generation_trial = prepared_by_index.get(index)
                if generation_trial is None or generation_trial['status'] == 'gap':
                    continue
                # Preparation spends the same allowance; never reset it at the
                # child boundary. Give the current priority action all that remains.
                spent = self.journal.budget()
                evaluations = (self.limits.max_evaluations - spent['evaluations']
                               - sum(item['evaluations'] for item in completed))
                end = self.journal.remaining('end')
                search = min(self.journal.remaining('search'), self.limits.search - spent['search_seconds']
                             - sum(item['search_seconds'] for item in completed),
                             end - self.limits.cleanup - self._paired_reserve_remaining())
                collect = min(self.journal.remaining('collect'), search)
                if evaluations <= 0 or min(collect, search) <= 0:
                    state['limited'] = True
                    break
                limits = Limits(end=end, collect=collect, search=search,
                    drain=self.limits.drain, cleanup=self.limits.cleanup, max_evaluations=evaluations)
                trial = {'index': index, 'destination': generation_trial['destination'],
                         'generation_id': generation_trial['generation_id'],
                         'output': str(self.root / 'destination-search' / str(index)),
                         'limits': asdict(limits), 'allocated_elapsed': self.journal.elapsed(),
                         'post_reconcile_reserve': self._paired_reserve_remaining(), 'result': None}
                state['trials'].append(trial)
                self.journal.set('destination_search', state)
            generation_trial = prepared_by_index[index]
            generation = self._load_generation(Path(generation_trial['path']), self.concrete_run)
            if generation.generation_id != generation_trial['generation_id']:
                raise ValueError('destination search generation changed on resume')
            if not (Path(trial['output']) / 'coordinator.sqlite3').exists():
                # A stop between the parent's durable intent and the child's
                # clock anchor must not grant that child fresh time on resume.
                elapsed = self.journal.elapsed()
                delay = elapsed - trial['allocated_elapsed']
                saved = trial['limits']
                if delay >= min(saved['collect'], saved['search'],
                                saved['end'] - saved['cleanup'] - trial.get('post_reconcile_reserve', 0.)):
                    continue
                trial['limits'] = {**saved, **{key: saved[key] - delay
                                              for key in ('end', 'collect', 'search')}}
                trial['allocated_elapsed'] = elapsed
                self.journal.set('destination_search', state)
            child_search = dict(self.search)
            child_search['stopped_guards'] = sorted(set(prepared.get('search_stopped_guards', ()))
                | {_digest(json.loads(guard)) for guard in prepared['stopped_guards']})
            child_search['trap_vetoes'] = prepared.get('trap_vetoes', {}).get(generation.generation_id, {})

            def choose(child, result):
                # Every reconciled action gets its paired arm before this
                # resident is released, even if no next action fits the budget.
                paired_repaired = False
                if self.post_reconcile_hook is not None:
                    if self.post_reconcile_reserve or self.paired_schedule is not None:
                        self.journal.set('paired_active', {'index': index, 'elapsed': self.journal.elapsed()})
                        try:
                            paired_repaired = self.post_reconcile_hook(child, result)
                        finally:
                            active = self.journal.get('paired_active')
                            self.journal.checkpoint({'paired_seconds': self.journal.get('paired_seconds', 0.)
                                + max(0., self.journal.elapsed() - active['elapsed']), 'paired_active': None},
                                event='paired-time-charged')
                    else:
                        paired_repaired = self.post_reconcile_hook(child, result)
                    trial['paired_eligible'] = child.paired_candidate_eligible
                if self._destination_succeeded(result) or paired_repaired:
                    state['selected'] = index
                    self.journal.set('destination_search', state)
                return state['selected'] == index

            child = Coordinator(trial['output'], source=(self.source if self.frozen_view is not None
                                                       else self.preparation.workdir),
                frozen_view=self.frozen_view,
                generation=generation_trial['path'], concrete_run=self.concrete_run,
                resident_run=self.resident_run, system_only=self.system_only,
                limits=Limits(**trial['limits']), policy=self.policy, workers=self.workers,
                case_timeout=self.case_timeout, memory_mb=self.memory_mb, normal_exit=self.normal_exit,
                search=child_search, slice_seconds=self.slice_seconds, poll_interval=self.poll_interval,
                shortlist_size=self.shortlist_size, child_timeout=self.child_timeout,
                attempts=self.attempts, entrypoint=self.entrypoint, progress_file=self.progress_file,
                llm_slots=self.llm_slots, llm_slot_dir=self.llm_slot_dir, post_reconcile_hook=choose,
                post_reconcile_reserve=trial.get('post_reconcile_reserve', self.post_reconcile_reserve),
                execution_policy=self.execution_policy, max_destinations=self.max_destinations,
                remaining_timeout=self.journal.remaining('end'), allocated_schedule=True,
                warm_remaining=self._warm_remaining(), static_cache_dir=self.static_cache_dir,
                yield_unrepaired=any(other != index
                    and not any(item['index'] == other and item.get('result') is not None
                                for item in state['trials'])
                    and prepared_by_index.get(other, {}).get('status') != 'gap'
                    for other in search_order))
            result = child.run()
            if result.get('interrupted'):
                return result
            stops = set(prepared.get('search_stopped_guards', ()))
            stops.update((result.get('search_policy') or {}).get('stopped_guards', ()))
            stops.update(child.paired_stopped_guards)
            prepared['search_stopped_guards'] = sorted(stops)
            self.journal.set('destination_trials', prepared)
            if self.search.get('fixed_only'):
                from binradar.gpe_selection import fixed_templates, pre_action_key
                from binradar.general_patch import compile_patch
                templates = fixed_templates(self.search.get('weakness'), generation)
                stops.update(_digest(json.loads(guard)) for guard in prepared['stopped_guards'])
                state['fixed_exhausted'] = not templates or all(
                    _digest([pre_action_key(generation), compile_patch(text, generation.plan).hex()]) in stops
                    for text in templates)
            trial['result'] = {key: result[key] for key in (
                'status', 'reason', 'budget', 'reconciled', 'resource_usage')}
            trial['result'].update({key: result[key] for key in (
                'search_policy', 'provider_accounting', 'session_feedback') if key in result})
            trial['result']['repaired'] = self._destination_succeeded(result)
            if result.get('candidate') is not None and not trial['result']['repaired']:
                publication = result['candidate']
                checkpoint = (Path(trial['output']) / publication['candidate_manifest']['path']).with_name('candidate.json')
                trial['result']['checkpoint'] = (os.path.relpath(checkpoint, self.output)
                    if self.frozen_view is not None else str(checkpoint))
                trial['result']['qualification'] = publication['report']['qualification']
            if trial['result']['repaired']:
                state['selected'] = index
            self.journal.set('destination_search', state)
            if state['selected'] is not None:
                break
        tried = {trial['index'] for trial in state['trials']}
        state['not_tried'] = [{'index': index, 'destination': destination,
            'reason': ('action-cap' if index >= self._destination_count(prepared['destinations']) else
                       'earlier-action-recovered' if state['selected'] is not None else
                       'fixed-guards-exhausted' if state.get('fixed_exhausted') else
                       'build-gap' if prepared_by_index.get(index, {}).get('status') == 'gap' else
                       'frozen-synthesis-priority' if self.frozen_view is not None and index not in search_order else
                       'subject-budget-exhausted')}
            for index, destination in enumerate(prepared['destinations']) if index not in tried]
        self.journal.set('destination_search', state)
        completed = [trial for trial in state['trials'] if trial.get('result') is not None]
        if not completed:
            return self._finish({'status': 'partial', 'candidate': None,
                'reason': 'destination-search-budget-exhausted', 'reconciled': False})
        selected = next((trial for trial in completed if trial['index'] == state['selected']), None)
        if selected is not None:
            action = json.loads((Path(selected['output']) / 'result.json').read_bytes())
        else:
            # Unlike action scopes cannot be ranked by aggregate score. Retain
            # the latest eligible completed publication instead of letting a
            # later timeout/empty result erase earlier evaluated evidence.
            selected = completed[-1]
            action = json.loads((Path(selected['output']) / 'result.json').read_bytes())
            for trial in reversed(completed):
                previous = (action if trial is selected else
                            json.loads((Path(trial['output']) / 'result.json').read_bytes()))
                candidate = previous.get('candidate')
                if (trial.get('paired_eligible') or previous.get('reconciled') is True
                        and candidate is not None and not candidate.get('report', {}).get('rejected', True)):
                    selected, action = trial, previous
                    break
        state['result_index'] = selected['index']
        self.generation = self._load_generation(Path(prepared_by_index[selected['index']]['path']), self.concrete_run)
        self.generation_path = self.generation.artifact.parent
        if state['selected'] is None:
            action = {**action, 'reason': ('destination-search-budget-exhausted' if state['limited']
                                          else 'destination-actions-exhausted')}
            if action.get('candidate') is None and state['limited']:
                action['status'] = 'partial'
        # Evaluation, observed repair and coverage are separate. Keep an
        # eligible reconciled candidate with its failures/gaps, never label it
        # repaired or verified merely because there is no remaining action.
        self.journal.set('destination_search', state)
        if self.frozen_view is not None and action.get('candidate') is not None:
            from .publication import rebase_publication
            action = {**action, 'candidate': rebase_publication(
                action['candidate'], Path(selected['output']), self.output)}
        return self._finish(action, action_result=action)

    def _restore_epochs(self):
        # Pool seals and subject transitions live in separate databases. Recover
        # a committed seal whose journal handoff was interrupted, without
        # rescanning cases or treating it as a completed search checkpoint.
        row = self.pool._connection.execute(
            'SELECT epoch_id FROM epochs ORDER BY sequence DESC LIMIT 1').fetchone()
        epoch_id = None if row is None else row[0]
        missing = []
        while epoch_id != self.journal.current_epoch:
            if epoch_id is None:
                raise ValueError('coordinator epoch is outside the saved evidence lineage')
            epoch = self.pool.epoch(epoch_id)
            missing.append(epoch)
            epoch_id = epoch.as_dict()['parent_epoch']
        for epoch in reversed(missing):
            self.journal.transition_epoch(epoch.epoch_id, parent=epoch.as_dict()['parent_epoch'],
                                          detail={'recovered_seal': True})
        self.concrete_closure_consumed = self.journal.get('concrete_closure_consumed', False)
        if self.journal.current_epoch is None:
            return
        epoch = self.pool.epoch(self.journal.current_epoch)
        saved = self.journal.get('seal_counts')
        if saved is None or saved.get('epoch_id') != epoch.epoch_id:
            intent = self.journal.get('seal_intent')
            if intent is not None and intent['parent_epoch'] == epoch.as_dict()['parent_epoch']:
                counts, elapsed = intent['counts'], intent['elapsed']
            else:
                # Older journals did not record the pre-seal handoff. Recover
                # scope counts once; use the existing clock, never a fresh wait.
                counts = self.pool.epoch_counts(epoch.epoch_id)
                elapsed = self.journal.get('warm_started', 0) if saved is None else saved['elapsed']
            saved = {'epoch_id': epoch.epoch_id, 'counts': counts, 'elapsed': elapsed}
        self.last_counts, self.last_seal = saved['counts'], saved['elapsed']
        boundary = epoch.as_dict()['concrete_watermark'] or {}
        intent = self.journal.get('seal_intent') or {}
        self.concrete_closure_consumed |= (bool(intent.get('closure_consumed')) or
            self.frozen_view is None and boundary.get('terminal_reason') is not None)
        self.journal.checkpoint({'seal_counts': saved, 'seal_intent': None,
            'concrete_closure_consumed': self.concrete_closure_consumed}, event='seal-checkpoint-restored')

    def _counts_now(self):
        return self.pool.counts()

    def _reserve_reconciliation(self, counts):
        estimate = self.status.get('reconciliation_cost')
        if not estimate or not estimate['cached_counts']:
            return
        # Each shortlisted guard pays only for its uncached population delta.
        # These are bounded counters, not per-tick corpus/cache scans.
        delta = sum(max(0, counts[domain] - cached[domain])
                    for cached in estimate['cached_counts'] for domain in ('system', 'function'))
        seconds = estimate['seconds_per_case'] * delta
        end = self.journal._boundary('end') - self.post_reconcile_reserve
        current_search = self.journal._boundary('search')
        baseline = max(self.limits.cleanup, end - current_search)
        maximum = max(baseline, min(1800., .25 * end))
        reserve = min(maximum, max(baseline, self.limits.cleanup + seconds))
        search = max(0., end - reserve)
        if search >= current_search:
            return
        collect = min(self.journal._boundary('collect'), max(0., search - self.limits.drain))
        self.journal.set('reconciliation_reserve', {
            'search': search, 'collect': collect, 'uncached_cases': delta,
            'seconds_per_case': estimate['seconds_per_case'], 'estimated_seconds': seconds})
        if self.warm is not None and not self.collection_cutoff:
            self.warm.deadline = self.journal.deadline('collect')
            self.warm.execution_deadline = self._drain_deadline()

    @staticmethod
    def _resumable(reason):
        return reason in ('search admission deadline reached', 'coordinator-operation-boundary',
                          'proposal-preparation-paused',
                          'model-operation-deadline', 'interrupted-on-resume')

    def _search_state(self, *, reason=None):
        population = None if self.last_counts is None else [self.last_counts['system'], self.last_counts['function']]
        return {'epoch_id': self.journal.current_epoch, 'population': population,
                'paused': self.paused, 'phase': self.search_phase, 'reason': reason}

    def _pause(self, paused, *, phase=None, reason=None):
        self.paused = paused
        if phase is not None:
            self.search_phase = phase
        self.journal.set('search_state', self._search_state(reason=reason))

    def _restore_search_state(self):
        saved = self.journal.get('search_state')
        reason = None
        population = None if self.last_counts is None else [self.last_counts['system'], self.last_counts['function']]
        if saved and (saved['epoch_id'] == self.journal.current_epoch or
                      saved.get('population') is not None and saved['population'] == population):
            self.paused, self.search_phase = saved['paused'], saved['phase']
            reason = saved.get('reason')
        elif self.journal.current_epoch is not None:
            # Historical journals already recorded terminal operation reasons.
            row = self.journal._db.execute('''SELECT result FROM work
                WHERE kind='search' AND finished IS NOT NULL AND json_extract(payload,'$.epoch_id')=?
                ORDER BY rowid DESC LIMIT 1''', (self.journal.current_epoch,)).fetchone()
            if row is not None:
                reason = json.loads(row[0])['reason']
                self.paused = not self._resumable(reason)
        recovered = getattr(self, 'recovered_operation', None)
        if recovered is not None and recovered[0]['epoch_id'] == self.journal.current_epoch:
            operation, value = recovered
            if operation['kind'] == 'search':
                reason = value['result']['reason']
                self.paused = not self._resumable(reason)
            elif value['result'].get('reconciled'):
                self.journal.complete_epoch(operation['epoch_id'], archive=self.status)
                self.journal.set('reconcile_result', value['result'])
        if getattr(self, 'resume_reconcile', None) == self.journal.current_epoch and self.journal.current_epoch is not None:
            self.paused, self.search_phase = True, 'reconcile'
        self.journal.set('search_state', self._search_state(reason=reason))

    def _yield_unrepaired_action(self):
        if (not self.yield_unrepaired or not self.paused or self.request is not None
                or self.search_phase != 'search' or self.journal.current_epoch is None
                or self.status.get('epoch_id') != self.journal.current_epoch
                or self.status.get('pending') or (self.status.get('recheck') or {}).get('candidates')):
            return False
        reason = self.journal.get('search_state', {}).get('reason')
        if reason not in ('exhausted', 'abstained', 'cumulative evaluation limit reached',
                           'observed-epoch-optimum', 'fixed-only-diagnostic',
                           'invalid-proposal', 'repeated-proposal', 'guard-independent-rejection',
                           'model-operation-error'):
            return False
        qualification = self.status.get('incumbent_qualification')
        if self.status.get('incumbent') is not None:
            if qualification is None:
                # Older checkpoints can prove the incumbent from their last
                # assessment, but a different candidate's failure cannot do so.
                last = self.status.get('last_evaluation') or {}
                if last.get('candidate') != self.status['incumbent']:
                    return False
                qualification = last.get('qualification', {})
            if qualification.get('accepted') and qualification.get('repairs', 0) > 0:
                return False
        return True

    @staticmethod
    def _warm_drained(summary):
        return not summary['in_flight'] and not summary['states'].get('pending', 0)

    def _closure_ready(self, summary):
        return (summary.get('input_supply_closed', summary['collection_closed']) and
                (self.frozen_view is None or self._warm_drained(summary)))

    def _frozen_fixed_settled(self, summary):
        # The search owns guard admission and persistent vetoes. Its explicit
        # reason certifies fixed qualification, not a gap-free optimum. Wait
        # for every offered SYSTEM worker, but not for resident exhaustion.
        qualification = self.status.get('incumbent_qualification') or {}
        return (self.frozen_view is not None and self._closure_ready(summary)
                and self.paused and self.search_phase == 'search' and self.request is None
                and self.status.get('epoch_id') == self.journal.current_epoch
                and self.status.get('incumbent') is not None
                and not self.status.get('pending')
                and not (self.status.get('recheck') or {}).get('candidates')
                and self.journal.get('search_state', {}).get('reason') == 'fixed-qualified'
                and qualification.get('accepted') is True and qualification.get('repairs', 0) > 0)

    def _paired_reserve_remaining(self):
        return max(0., self.post_reconcile_reserve - self.journal.get('paired_seconds', 0.0))

    def _reconcile_deadline(self):
        return self.journal.deadline('end') - self.limits.cleanup - self._paired_reserve_remaining()

    def _drain_deadline(self):
        collection = self.cutoff_at if self.collection_cutoff else self.journal.deadline('collect')
        return min(collection + self.limits.drain, self._reconcile_deadline())

    def _warm_deadline(self):
        if self.warm_timeout == 0:
            return None
        if self.shared_preparation is not None:
            clock = self.journal.get('warm_clock')
            if clock is None:
                legacy = self.shared_preparation.root / 'warm-clock.json'
                if (self._saved_identity is not None and self.journal.get('warm_started') is not None
                        and legacy.is_file()):
                    clock = str(legacy)
                else:
                    clock = os.environ.get('BINRADAR_EXPERIMENT_WARM_CLOCK')
                    if clock is None:
                        clock = str(self.root / 'warm-clock.json')
                if not Path(clock).is_absolute():
                    raise ValueError('attempt warm clock must be an absolute path')
                self.journal.set('warm_clock', clock)
            return self.shared_preparation.warm_deadline(self.warm_timeout, clock=clock)
        until = self.journal.get('warm_soft_until')
        if until is None:
            remaining = self.warm_timeout if self.warm_remaining is None else self.warm_remaining
            until = self.journal.elapsed() + remaining
            self.journal.set('warm_soft_until', until)
        return time.monotonic() + until - self.journal.elapsed()

    def _warm_remaining(self):
        deadline = self._warm_deadline()
        return None if deadline is None else max(0., deadline - time.monotonic())

    def _pump_warm(self):
        now = time.monotonic()
        ingest = ((not self.warm._frozen_admitted if self.frozen_view is not None else
                   not self.collection_cutoff or not self.external_cutoff)
                  and now >= self.next_concrete_poll)
        if ingest:
            self.next_concrete_poll = now + .25
        return self.warm.pump(ingest=ingest)

    def _resident(self):
        if self.system_only or self.imported or self.collection_frozen or self.function_import_failed:
            return
        owned = 'resident' in self.processes
        borrowed_cutoff = not owned and (self.collection_cutoff or self.journal.remaining('collect') <= 0)
        if borrowed_cutoff and self.pinned_resident is None:
            self.gaps['resident'] = 'resident-unavailable-at-collection-cutoff'
            return
        deadline = self._drain_deadline()
        if time.monotonic() >= deadline:
            self.gaps.setdefault('resident', 'function-import-admission-deadline')
            return
        endpoint = self.resident_run / 'replay.sock'
        try:
            if self.function_batches is None:
                terminal = (self.pinned_resident is not None and
                            self.pinned_resident['state'] in ('ready', 'evaluating'))
                if (self.pinned_resident is None or self.function_prefix_complete
                        and not terminal and not borrowed_cutoff):
                    now = time.monotonic()
                    if now < self.next_resident_poll:
                        return
                    self.next_resident_poll = now + 1.
                    if not endpoint.exists():
                        if owned and self.processes['resident'].poll() is not None:
                            self.gaps['resident'] = 'resident-exited-before-closure'
                        return
                    timeout = min(1, self.limits.drain, max(.001, deadline - time.monotonic()))
                    new_client = self.resident_client is None
                    if new_client:
                        self.resident_client = GPEReplayClient(endpoint, self.generation, timeout=timeout,
                                                             deadline_monotonic=deadline)
                    self.resident_client.timeout = timeout
                    self.resident_client.deadline_monotonic = deadline
                    status = self.resident_client.status(compact=True)
                    previous = self.journal.get('resident_identity')
                    if previous is not None and previous != status['resident_id']:
                        raise ValueError('resident snapshot changed on resume')
                    if previous is None:
                        self.journal.set('resident_identity', status['resident_id'])
                    # A borrowed parent's later reply cannot enlarge the cutoff
                    # population, even if its request began before the deadline.
                    if not owned and self.journal.remaining('collect') <= 0:
                        borrowed_cutoff = True
                        if self.pinned_resident is None:
                            self.gaps['resident'] = 'resident-unavailable-at-collection-cutoff'
                            return
                    elif status['state'] in ('ready', 'evaluating') or status.get('replay_available'):
                        inventory = self.resident_client.inventory()
                        previous = self.pinned_resident
                        if previous is not None and (
                                previous['execution_sha256'] != inventory.execution_sha256
                                or previous['model_sha256'] != status.get('model_sha256')
                                or new_client and tuple(previous['mutation_ids']) !=
                                   inventory.mutation_ids[:len(previous['mutation_ids'])]):
                            raise ValueError('resident execution/model/prefix changed on resume')
                        changed = (previous is None or len(previous['mutation_ids']) != inventory.inventory_revision
                                   or previous['state'] != status['state'])
                        if changed:
                            self.pinned_resident = {**status, 'mutation_ids': list(inventory.mutation_ids)}
                            self.function_prefix_complete = False
                            self.journal.checkpoint({'resident_inventory': self.pinned_resident,
                                'function_prefix_import': None}, event='function-prefix-pinned')
                        self.resident_status = self.pinned_resident
                    else:
                        self.resident_status = status
                        return
                if self.function_prefix_complete:
                    if borrowed_cutoff or self.pinned_resident['state'] in ('ready', 'evaluating'):
                        self.imported = True
                        self.gaps.pop('resident', None)
                        self.journal.checkpoint({'function_import': self.journal.get('function_prefix_import')},
                                                event='function-evidence-admitted')
                    return
                status = self.pinned_resident
                ids = tuple(status['mutation_ids'])
                inventory = ResidentInventory(status['resident_id'], status['execution_sha256'], ids, frozenset(ids))
                self.function_batches = _function_batches(self.pool, self.resident_run, endpoint,
                    timeout=self.case_timeout, deadline=deadline, ready=(status, inventory), live=True,
                    batch_seconds=min(.02, self.poll_interval))
            next(self.function_batches)
        except StopIteration as done:
            self.function_batches = None
            self.function_prefix_complete = True
            self.imported = (self.pinned_resident['state'] in ('ready', 'evaluating') or
                             not owned and (self.collection_cutoff or self.journal.remaining('collect') <= 0))
            self.gaps.pop('resident', None)
            changes = {'function_prefix_import': done.value}
            if self.imported:
                changes['function_import'] = done.value
            self.journal.checkpoint(changes, event='function-evidence-admitted' if self.imported
                                    else 'function-prefix-admitted')
        except (OSError, ValueError, RuntimeError) as error:
            joining = self.function_batches is not None
            if joining:
                self.function_batches.close()
                self.function_batches = None
            self.function_import_failed = joining or not isinstance(error, OSError)
            self.gaps['resident'] = 'function-evidence-unavailable: ' + str(error)

    def _seal(self, counts, *, final=False):
        gaps = ()
        if final:
            resident = getattr(self, 'resident_status', {})
            missing = None
            if 'resident' in self.gaps and isinstance(resident.get('mutation_ids'), list):
                admitted = {row[0] for row in self.pool._connection.execute(
                    "SELECT json_extract(case_json,'$.mutation_id') FROM cases WHERE domain='FUNCTION'")}
                missing = [value for value in resident['mutation_ids'] if value not in admitted]
            gaps = tuple({'case_id': 'producer:' + name,
                'domain': 'FUNCTION' if name == 'resident' else 'SYSTEM',
                'state': 'unavailable', 'reason': reason,
                'count': (len(missing) if missing is not None else resident.get('retained_mutations'))
                         if name == 'resident' else None,
                **({'resident_id': resident.get('resident_id'), 'mutation_ids': missing}
                   if name == 'resident' else {})} for name, reason in sorted(self.gaps.items()))
        elapsed = self.journal.elapsed()
        boundary = self.pool.metadata('concrete_boundary') or {}
        closure_consumed = self.concrete_closure_consumed or (
            final or self.warm is not None and self._closure_ready(self.warm.summary())
            if self.frozen_view is not None else boundary.get('terminal_reason') is not None)
        self.journal.set('seal_intent', {'parent_epoch': self.journal.current_epoch,
            'counts': counts, 'elapsed': elapsed, 'closure_consumed': closure_consumed})
        epoch = self.pool.seal(unavailable_domains=gaps)
        if epoch.epoch_id != self.journal.current_epoch:
            self.journal.transition_epoch(epoch.epoch_id, parent=epoch.as_dict()['parent_epoch'],
                detail={'system': len(epoch.system_ids), 'function': len(epoch.function_ids),
                        'final': final, 'exclusions': len(epoch.exclusions)})
        changed = self.last_counts is None or any(counts[domain] != self.last_counts[domain]
                                                  for domain in ('system', 'function'))
        if changed:
            self.paused, self.search_phase = False, 'search'
        self.last_counts, self.last_seal = dict(counts), elapsed
        self.concrete_closure_consumed = closure_consumed
        self.journal.checkpoint({'seal_counts': {'epoch_id': epoch.epoch_id,
            'counts': self.last_counts, 'elapsed': elapsed}, 'seal_intent': None,
            'search_state': self._search_state(), 'reconcile_result': None,
            'concrete_closure_consumed': self.concrete_closure_consumed}, event='seal-checkpoint')
        return epoch

    def _start_worker(self):
        if self.worker is not None:
            if self.worker.poll() is not None:
                raise RuntimeError('search worker exited unexpectedly')
            return
        self.control.mkdir(parents=True, exist_ok=True)
        # A previous owner is stopped before restart. Do not replay its request
        # during the new worker's startup handshake.
        for name in ('request.json', 'response.json', 'state.json'):
            (self.control / name).unlink(missing_ok=True)
        self.last_status_version = None
        _atomic(self.control / 'binding.json', _json({'generation': str(self.generation_path),
            'concrete_run': str(self.concrete_run), 'pool': str(self.pool.root),
            'output': str(self.root / 'search'), 'cache': str(self.root / 'cache'),
            'shortlist_size': self.shortlist_size, 'workers': self.workers,
            'execution_policy': self.execution_policy,
            **({'frozen_view': self.frozen_view.reference(self.control),
                'frozen_inputs': self.frozen_view.binding} if self.frozen_view is not None else {}),
            'static_source': str(self.preparation.input_source if self.frozen_view is not None else self.preparation.source), 'static_cache_dir': str(self.static_cache_dir)}))
        self.worker = self._launch('search', [sys.executable, '-m',
            'taosc_llm.incremental.search_worker', '--control', str(self.control)])

    def _request(self, kind):
        now = time.monotonic()
        window = (self.search.get('operation_timeout', 3600) if self.search.get('mode') == 'llm'
                  else self.slice_seconds)
        end = (self._reconcile_deadline() if kind == 'reconcile'
               else min(self.journal.deadline('search'), self._reconcile_deadline(), now + window,
                        now + max(0, self.limits.search - self.journal.budget()['search_seconds'])))
        if end <= now:
            self._pause(True, reason='search-time-budget-exhausted')
            return False
        number = self.journal.get('operation_sequence', 0) + 1
        self.journal.set('operation_sequence', number)
        identity = f'operation:{number}'
        if not self.journal.reserve(identity, kind=kind,
                search_seconds=min(self.slice_seconds, end - now) if kind == 'search' else 0,
                payload={'epoch_id': self.journal.current_epoch}):
            self._pause(True, reason='search-time-budget-exhausted')
            return False
        if kind == 'reconcile':
            self.paused, self.search_phase = True, 'reconcile'
            self._emit_progress('RECONCILE')
        else:
            self._emit_progress('LLM' if self.search.get('mode') == 'llm' else 'NO_LLM')
        self.journal.checkpoint({'pending_operation': {'id': identity, 'epoch_id': self.journal.current_epoch,
            'kind': kind, 'deadline': end}, 'search_state': self._search_state()}, event='operation-admitted')
        self._start_worker()
        # Final checks share the cumulative evaluation cap; reserve some report
        # admissions for reconciliation rather than spending all on proposals.
        remaining = max(0, self.limits.max_evaluations - self.journal.budget()['evaluations'])
        reserve = min(self.shortlist_size, remaining // 4)
        maximum = remaining - (reserve if kind == 'search' else 0)
        self.request = {'id': identity, 'kind': kind, 'epoch_id': self.journal.current_epoch,
                        'started': now, 'deadline': end, 'max_evaluations': maximum, 'search': self.search}
        self.request.update(llm_slots=self.llm_slots,
            llm_slot_dir=None if self.llm_slot_dir is None else str(self.llm_slot_dir),
            static_source=str(self.preparation.input_source if self.frozen_view is not None else self.preparation.source), static_cache_dir=str(self.static_cache_dir),
            rea=self.search.get('rea'), workers=self.workers)
        self.request['search'] = {**self.search, 'llm_slots': self.llm_slots,
            'llm_slot_dir': None if self.llm_slot_dir is None else str(self.llm_slot_dir)}
        self.response = None
        self.cancel_sent = False
        (self.control / 'response.json').unlink(missing_ok=True)
        _atomic(self.control / 'request.json', _json(self.request))
        return True

    def _search_progress(self):
        if self.worker is None:
            return
        if self.worker.poll() is not None:
            raise RuntimeError(f'search worker exited: {self.worker.poll()}')
        path = self.control / 'state.json'
        if path.exists():
            version = (path.stat().st_mtime_ns, path.stat().st_size)
            if version != self.last_status_version:
                self.last_status_version = version
                state = json.loads(path.read_bytes())
                self.status = state
                self.journal.set('archive_checkpoint', state)
                if state.get('last_evaluation') and self.journal.get('first_evaluation') is None:
                    self.journal.set('first_evaluation', {'elapsed': self.journal.elapsed(),
                        'concrete_running': self._concrete_running(),
                        'resident_ready': (self.pinned_resident is not None and
                            self.pinned_resident['state'] in ('ready', 'evaluating')), **state['last_evaluation']})
        if self.request is None:
            return
        response = self.control / 'response.json'
        if response.exists():
            value = json.loads(response.read_bytes())
            if value['id'] == self.request['id']:
                if 'error' in value:
                    raise RuntimeError(f"search {value['error_type']}: {value['error']}")
                self.response = value['result']
                self.journal.finish(self.request['id'], {'reason': self.response['reason'],
                    'epoch_id': self.request['epoch_id'], 'archive': self.status},
                    search_seconds=value.get('elapsed_seconds', max(0, time.monotonic() - self.request['started'])))
                changes = {'pending_operation': None}
                assessed = (self.status.get('last_evaluation') or {}).get('epoch_id') == self.request['epoch_id']
                if (not self.status.get('pending') and not (self.status.get('recheck') or {}).get('candidates')
                        and (assessed or self.response.get('reconciled') is True)):
                    self.journal.complete_epoch(self.request['epoch_id'], archive=self.status)
                if self.request['epoch_id'] == self.journal.current_epoch:
                    if self.request['kind'] == 'search':
                        self.paused = not self._resumable(self.response['reason'])
                        changes['search_state'] = self._search_state(reason=self.response['reason'])
                    elif self.response.get('reconciled') is True:
                        changes['reconcile_result'] = self.response
                self.journal.checkpoint(changes, event='operation-acknowledged')
                self.request = None
                response.unlink(missing_ok=True)

    def _concrete_running(self):
        if self.frozen_view is not None:
            return False
        process = self.processes.get('concrete')
        if process is not None:
            return process.poll() is None
        return not self._owns('concrete') and not (self.pool.metadata('concrete_boundary') or {}).get('terminal_reason')

    def _refresh_preparation_gaps(self, shared=None, *, force=False):
        if self.shared_preparation is None:
            return
        now = time.monotonic()
        if shared is None:
            if not force and now < self._next_preparation_poll:
                return
            shared = self.shared_preparation._state()
        self._next_preparation_poll = now + 1.0
        if shared['status'] == 'partial':
            self.gaps['preparation'] = 'shared-preparation-partial'
            for prefix, gaps in (('preparation:', shared.get('gaps', {})),
                                 ('preparation-cleanup:', shared.get('cleanup_gaps', {}))):
                for name, reason in gaps.items():
                    self.gaps[prefix + name] = reason
        if self.shared_preparation.owner_lost(shared):
            self.gaps['concrete'] = 'shared-original-owner-lost'
        elif (shared['status'] == 'closed' or shared.get('boundary', {}).get('terminal_reason')):
            if self.gaps.get('concrete') == 'shared-original-owner-lost':
                self.gaps.pop('concrete')

    def _record_concrete_gap(self, summary):
        self._refresh_preparation_gaps()
        reason = summary['closure_reason']
        if self.frozen_view is not None:
            if not self.frozen_view.complete:
                self.gaps['concrete'] = 'frozen-parent-partial:' + (reason or 'interrupted')
            return
        requested = self.journal.get('concrete_stop_requested', False)
        if reason == 'failed' or reason == 'cancelled' and not requested:
            self.gaps['concrete'] = 'producer-' + reason
        process = self.processes.get('concrete')
        status = self.completed_processes.get('concrete') if process is None else process.poll()
        if status is not None and status != 0 and not requested:
            self.gaps.setdefault('concrete', f'producer-exit:{status}')
        if not summary['collection_closed'] and self._concrete_finished():
            self.gaps.setdefault('concrete', 'producer-closed-without-terminal')
        elif reason in ('done', 'wall-time-reached') and self.gaps.get('concrete') == 'owned-producer-lost-on-resume':
            self.gaps.pop('concrete')

    def _concrete_finished(self):
        process = self.processes.get('concrete')
        return (process is not None and process.poll() is not None or
                'concrete' in self.completed_processes or 'concrete' in self.lost_producers)

    def _stop_collection(self):
        if not self.collection_cutoff:
            self.collection_cutoff = True
            self.cutoff_at = time.monotonic()
            if self.journal.remaining('collect') <= 0 or self.journal.get('action_stop_reason'):
                self.warm.deadline = self.cutoff_at
            self.warm.execution_deadline = self._drain_deadline()
            changes = {'collection_cutoff': True, 'cutoff_elapsed': self.journal.elapsed()}
            concrete = self.processes.get('concrete')
            if concrete is not None and concrete.poll() is None:
                # A terminal published before our signal is not a cooperative
                # cutoff, even if the warm reader has not consumed it yet.
                from binradar.concrete_stream import WATERMARK
                path = self.concrete_run / WATERMARK
                boundary = json.loads(path.read_bytes()) if path.exists() else {}
                if boundary.get('terminal_reason') is None:
                    changes['concrete_stop_requested'] = True
            self.journal.checkpoint(changes, event='collection-cutoff')
            if changes.get('concrete_stop_requested'):
                concrete.request_stop(self._drain_deadline())
            # Borrowed producers are never signalled; freeze the last committed
            # concrete and resident prefixes acknowledged before cutoff.
            self.external_cutoff = not self._owns('concrete')
            if not self.system_only and 'resident' not in self.processes and self.pinned_resident is None:
                self.gaps['resident'] = 'resident-unavailable-at-collection-cutoff'
        resident = self.processes.get('resident')
        if (resident is not None and resident.poll() is None and not self.imported
                and not self.journal.get('resident_stop_accepted', False)):
            endpoint = self.resident_run / 'replay.sock'
            remaining = self._drain_deadline() - time.monotonic()
            if endpoint.exists() and remaining > 0:
                try:
                    stop_generation(endpoint, timeout=min(1, remaining))
                except (OSError, ValueError, RuntimeError) as error:
                    self.gaps['resident'] = 'stop-generation-unavailable: ' + str(error)
                else:
                    self.journal.set('resident_stop_accepted', True)

    def _stop_process(self, name, *, cooperative=True, deadline=None, required=False):
        process = self.processes.get(name)
        if process is None:
            return True
        if deadline is None:
            deadline = min(self.journal.deadline('end'), time.monotonic() + self.limits.cleanup)
        try:
            try:
                status = process.poll()
            except (OSError, ValueError, RuntimeError, KeyboardInterrupt) as error:
                # A failed status channel does not cancel ownership. Request
                # forced descendant cleanup even when status cannot be read,
                # and retain the first failure if stopping also fails.
                try:
                    process.stop(deadline, cooperative=False)
                except (OSError, ValueError, RuntimeError, KeyboardInterrupt) as stop_error:
                    if stop_error is not error:
                        _add_note(error, f'{name} stop failed: {type(stop_error).__name__}: {stop_error}')
                raise
            if status is None:
                status = process.stop(deadline, cooperative=cooperative)
        except (OSError, ValueError, RuntimeError, KeyboardInterrupt) as error:
            self.cleanup_gaps[name] = str(error) or 'interrupted-during-cleanup'
            if not isinstance(error, TimeoutError) or required:
                raise
            return False
        self.completed_processes[name] = status
        self.cleanup_gaps.pop(name, None)
        return True

    def _close_warm(self, *, abort=False):
        if self.warm is None or self.warm._closed:
            return
        if abort:
            now = time.monotonic()
            self.warm.deadline = now
            previous = self.warm.execution_deadline
            self.warm.execution_deadline = now if previous is None else min(previous, now)
        try:
            self.warm.close()
        except (OSError, ValueError) as error:
            # close joins native workers before committing observations. A
            # poisoned/failed pool may refuse those writes, not their cleanup.
            self.cleanup_gaps['warm'] = str(error)
            if not abort:
                raise

    def _cleanup_end(self):
        if self._cleanup_deadline is None:
            now = time.monotonic()
            self._cleanup_deadline = min(self.journal.deadline('end'), now + self.limits.cleanup)
            if self._cleanup_deadline <= now:
                # A single emergency kill/reap window, never renewed by finally
                # or another finalization attempt after the subject deadline.
                self._cleanup_deadline = now + min(self.limits.cleanup, 2.0)
        return self._cleanup_deadline

    def _stop_all(self):
        end = self._cleanup_end()
        self._cleanup_attempted = True
        cooperative = time.monotonic() < min(end, self.journal.deadline('end'))
        self._cleanup_failures = []
        names = ('search', 'concrete', 'plan', 'build', 'setup', 'resident')
        for name in (*names, *(name for name in self.processes if name not in names)):
            try:
                self._stop_process(name, cooperative=cooperative, deadline=end, required=name == 'search')
            except (OSError, ValueError, RuntimeError, KeyboardInterrupt) as error:
                if self._cleanup_failures and error is not self._cleanup_failures[0]:
                    _add_note(self._cleanup_failures[0], f'{name}: {type(error).__name__}: {error}')
                self._cleanup_failures.append(error)
        if self._cleanup_failures:
            raise self._cleanup_failures[0]

    def _freeze(self):
        if self.collection_frozen:
            return
        concrete = self.processes.get('concrete')
        if not self._stop_process('concrete', cooperative=False):
            self.gaps.setdefault('concrete', 'producer-cleanup-incomplete')
        if not self.system_only and not self.imported:
            self._resident()
            if not self.imported:
                self.gaps.setdefault('resident', 'function-import-incomplete-at-cutoff'
                                    if self.pinned_resident is not None else 'resident-unavailable-at-collection-cutoff')
                if (self.pinned_resident is None or self.pinned_resident['state'] not in ('ready', 'evaluating')):
                    if not self._stop_process('resident'):
                        self.gaps.setdefault('resident', 'producer-cleanup-incomplete')
        if self.function_batches is not None:
            self.function_batches.close()
            self.function_batches = None
        # A final owned prefix is an obligation, including unstarted warm work.
        self.warm.pump(ingest=(not self.warm._frozen_admitted if self.frozen_view is not None
                               else not self.external_cutoff))
        self._close_warm()
        summary = self.warm.summary(details=True)
        if self.frozen_view is not None:
            started = self.journal.get('warm_started')
            if started is not None:
                summary['clock_elapsed_seconds'] = max(0., self.journal.elapsed() - started)
            if self._resumed_warm:
                # No complete interval measurement spans a process interruption.
                summary.pop('active_seconds', None)
        self._record_concrete_gap(summary)
        if concrete is not None and not summary['collection_closed']:
            self.gaps.setdefault('concrete', 'producer-closed-without-terminal')
        self.collection_frozen = True
        epoch = self._seal(self._counts_now(), final=True)
        action_stop = self.journal.get('action_stop_reason')
        if action_stop:
            self._pause(True, phase='reconcile', reason='action-fallback')
        self.journal.checkpoint({'collection_frozen': True, 'final_epoch': epoch.epoch_id,
                                'closure': {'warm': summary, 'gaps': dict(self.gaps),
                                            'action_stop_reason': action_stop,
                                            'collection_stop_reason': self.journal.get('collection_stop_reason'),
                                            'exclusions': len(epoch.exclusions)}},
                                event='final-pool-sealed')

    def _cancel_search(self):
        # The acknowledgement is emitted only after signal handlers are installed.
        # Before it arrives the old request cannot authorize cancellation of a
        # different operation, and an early SIGUSR1 could kill the new worker.
        if (self.request is not None and not self.cancel_sent
                and self.status.get('id') == self.request['id']
                and self.status.get('state') in ('running', 'evaluated')):
            self.worker.send_signal(signal.SIGUSR1)
            self.cancel_sent = True

    def _finish(self, result, *, action_result=None):
        if self.journal.completed:
            # Post-result diagnostics never authorize another journal mutation.
            return self.result if self.result is not None else self.journal.final_result
        # Settle the sole publisher before recording a terminal outcome. A timed
        # out worker must not publish after the host has declared a partial run.
        self._refresh_preparation_gaps(force=True)
        closure = self.journal.get('closure')
        if closure is not None:
            self.journal.set('closure', {**closure, 'gaps': dict(self.gaps)})
        self._close_warm(abort=not result.get('reconciled'))
        if self.function_batches is not None:
            self.function_batches.close()
            self.function_batches = None
        # An idle, acknowledged publisher may retain the original Pi session.
        # An unfinished publisher must settle before a durable result is read.
        if self.request is not None or not result.get('reconciled'):
            self._stop_process('search', cooperative=True, deadline=self._cleanup_end(), required=True)
            saved = self.root / 'search' / 'search.json'
            if saved.is_file():
                reconciled = json.loads(saved.read_bytes())
                if (reconciled.get('reconciled') is True
                        and reconciled.get('epoch_id') == self.journal.get('final_epoch')):
                    result = reconciled
        selected_for_feedback = self.post_reconcile_hook is None
        if (self.post_reconcile_hook is not None and self.pool is not None
                and result.get('reconciled') is True):
            selected_for_feedback = self.post_reconcile_hook(self, result) is True
        if not result.get('reconciled') or result.get('candidate') is None:
            for name in ('candidate.json', 'selector.json', 'candidate.brgm'):
                (self.root / 'search' / name).unlink(missing_ok=True)
        for work in self.journal.pending():
            self.journal.finish(work['id'], {'reason': result['reason']},
                                search_seconds=max(0, self.journal.elapsed() - work['started']), interrupted=True)
        self.journal.set('pending_operation', None)
        budget = self.journal.budget()
        # The archive charges before execution; polled progress can lag a killed
        # admission. Read this one durable counter, not the report corpus.
        archive = self.root / 'search' / 'archive.sqlite3'
        provider_accounting = {}
        search_policy = result.get('search_policy')
        if archive.is_file():
            import sqlite3
            from contextlib import closing
            with closing(sqlite3.connect(f'{archive.as_uri()}?mode=ro', uri=True)) as db:
                saved = {key: json.loads(value) for key, value in db.execute(
                    "SELECT key,value FROM metadata WHERE key IN "
                    "('search:coordinator_admissions','search:provider_accounting','search:search_policy')")}
            budget['evaluations'] += saved.get('search:coordinator_admissions', 0)
            provider_accounting = saved.get('search:provider_accounting', {})
            search_policy = saved.get('search:search_policy', search_policy)

        def add_accounting(target, source):
            for key, value in source.items():
                if isinstance(value, dict):
                    add_accounting(target.setdefault(key, {}), value)
                elif isinstance(value, (int, float)) and not isinstance(value, bool):
                    target[key] = target.get(key, 0) + value

        destination_search = self.journal.get('destination_search')
        for trial in (destination_search or {}).get('trials', ()):
            if trial.get('result') is not None:
                for key in ('evaluations', 'search_seconds', 'reconcile_seconds'):
                    budget[key] += trial['result']['budget'].get(key, 0)
                add_accounting(provider_accounting, trial['result'].get('provider_accounting', {}))
        self._refresh_preparation_gaps()
        closure = (action_result['closure'] if action_result is not None
                   else self.journal.get('closure', {}))
        if self.gaps:
            closure = {**closure, 'gaps': {**closure.get('gaps', {}), **self.gaps}}
        warm = closure.get('warm') if self.frozen_view is not None else None
        if warm is not None:
            warm = {key: value for key, value in warm.items() if key != 'unstarted'}
        elif self.warm is not None:
            warm = self.warm.summary()
        ru_end = resource.getrusage(resource.RUSAGE_CHILDREN)
        ru_start = self._rusage_start
        resource_usage = {
            'wall_seconds': self.journal.elapsed(),
            'child_user_seconds': max(0.0, ru_end.ru_utime - (ru_start.ru_utime if ru_start else 0.0)),
            'child_system_seconds': max(0.0, ru_end.ru_stime - (ru_start.ru_stime if ru_start else 0.0)),
            'child_max_rss_kb': ru_end.ru_maxrss,
            'llm_slot_wait_seconds': provider_accounting.get('queue_wait_seconds'),
        }
        if (self.frozen_view is not None and action_result is None
                and result.get('candidate') is not None):
            from .publication import rebase_publication
            result = {**result, 'candidate': rebase_publication(
                result['candidate'], self.root / 'search', self.output)}
        record = {**result, 'format': 'gpe-subject-result-v1',
                  'generation_id': None if self.generation is None else self.generation.generation_id,
                  'final_epoch': (action_result['final_epoch'] if action_result is not None
                                  else self.journal.get('final_epoch')),
                  'last_completed_epoch': (action_result['last_completed_epoch'] if action_result is not None
                                           else self.journal.last_completed_epoch),
                  'closure': closure,
                  'archive': action_result['archive'] if action_result is not None else self.status,
                  'budget': budget, 'concrete_run': str(self.concrete_run),
                  'execution_policy': self.execution_policy,
                  'schedule': {'requested': asdict(self.limits), 'deadlines': self.journal.deadlines,
                               'hard_end': self.journal.get('hard_end', self.limits.end)},
                  'plan_admission': self.journal.get('plan_admission'),
                  'preparation': None if self.shared_preparation is None else str(self.shared_preparation.manifest),
                  'warm': warm,
                  'reconciliation_reserve': (action_result.get('reconciliation_reserve')
                      if action_result is not None else self.journal.get('reconciliation_reserve')),
                  'destination_trials': self.journal.get('destination_trials'),
                  'destination_search': destination_search,
                  'cleanup_gaps': {**(action_result.get('cleanup_gaps', {}) if action_result else {}),
                                   **self.cleanup_gaps},
                  'resource_usage': resource_usage,
                  'search_policy': search_policy, 'provider_accounting': provider_accounting,
                  'elapsed_seconds': self.journal.elapsed(), 'verified': False,
                  'verification': 'not_run', 'binradar_verification': 'not_run'}
        if self.frozen_view is not None:
            concrete_reference = os.path.relpath(self.concrete_run, self.output)
            record['concrete_run'] = concrete_reference
            record.update(input_mode='frozen', budget_scope='frozen-consumer',
                frozen_view=self.frozen_view.reference(self.output),
                frozen_inputs={**self.frozen_view.summary,
                    'source': os.path.relpath(self.frozen_view.source, self.output),
                    'concrete_run': concrete_reference},
                input_supply={'closed': True, 'offered_count': self.frozen_view.summary['offered_count'],
                              'label_counts': self.frozen_view.summary['label_counts']})
            if action_result is not None:
                record['input_scope'] = action_result.get('input_scope')
            else:
                record['input_scope'] = {'system': {
                    'states': warm['states'] if warm is not None else {'pending': self.frozen_view.summary['offered_count']},
                    'in_flight': warm['in_flight'] if warm is not None else 0,
                    'admitted': warm['admitted'] if warm is not None else 0},
                    'function': {'usable': self.pool.counts()['function'] if self.pool is not None else 0}}
            record['timing'] = {'consumer_elapsed_seconds': self.journal.elapsed(),
                'provider_slot_wait_seconds': resource_usage['llm_slot_wait_seconds']}
            if warm is not None:
                record['timing']['warm_clock_elapsed_seconds'] = warm.get('clock_elapsed_seconds')
                record['timing']['warm_active_seconds'] = warm.get('active_seconds')
        candidate = record.get('candidate')
        excluded = bool(closure.get('exclusions'))
        record['coverage'] = ('partial' if self.gaps or closure.get('gaps') or excluded
                              or action_result is not None and action_result.get('coverage') == 'partial'
                              or record.get('status') in ('partial', 'infrastructure_error')
                              or candidate is not None and candidate['coverage'] == 'partial'
                              else 'complete' if candidate is not None else 'unavailable')
        feedback_enabled = self.search.get('session_feedback', False)
        if feedback_enabled and 'session_feedback' not in record:
            record['session_feedback'] = {'status': 'skipped', 'reason': 'original-session-unavailable'}
        # The verdict is durable before any optional provider request or wait.
        feedback_run_id = self.journal.get('feedback_run_id') or uuid.uuid4().hex
        self.journal.set('feedback_run_id', feedback_run_id)
        self.result = self.journal.complete(record)
        _atomic(self.output / 'result.json', _json(self.result))
        if (feedback_enabled and selected_for_feedback and action_result is None
                and result.get('reconciled') is True and result.get('candidate') is not None
                and self.worker is not None and self.worker.poll() is None):
            deadline = min(self.journal.deadline('end') - self.limits.cleanup,
                           time.monotonic() + self.search.get('operation_timeout', 3600))
            if time.monotonic() < deadline:
                identity = 'feedback:' + uuid.uuid4().hex
                request = {'id': identity, 'kind': 'feedback', 'epoch_id': result['epoch_id'],
                           'started': time.monotonic(), 'deadline': deadline, 'result': result,
                           'max_evaluations': 0, 'execution_policy': self.execution_policy,
                           'llm_slots': self.llm_slots,
                           'llm_slot_dir': None if self.llm_slot_dir is None else str(self.llm_slot_dir)}
                try:
                    _atomic(self.control / 'request.json', _json(request))
                    feedback_path = self.control / 'feedback.json'
                    while self.worker.poll() is None and time.monotonic() < deadline:
                        if feedback_path.is_file():
                            value = json.loads(feedback_path.read_bytes())
                            if value['id'] == identity:
                                self.result.update({key: value[key] for key in (
                                    'session_feedback', 'search_policy', 'provider_accounting')})
                                break
                        time.sleep(min(.05, max(0., deadline - time.monotonic())))
                    else:
                        self.result['session_feedback'] = {'status': 'skipped', 'reason': 'review-deadline-or-unavailable'}
                except (OSError, ValueError, RuntimeError, KeyboardInterrupt) as error:
                    self.result['session_feedback'] = {'status': 'failed', 'reason': (
                        'cancelled' if isinstance(error, KeyboardInterrupt) else 'feedback-transport-error')}
        cleanup_failure = None
        try:
            self._stop_all()
        except TimeoutError as error:
            # A timeout alone remains a diagnostic, but must not conceal an
            # ownership failure from a later owner in the same cleanup pass.
            if any(not isinstance(failure, TimeoutError) for failure in self._cleanup_failures):
                cleanup_failure = error
        except (OSError, ValueError, RuntimeError, KeyboardInterrupt) as error:
            # Persist diagnostics alongside, never over, the immutable verdict.
            # Ownership uncertainty still fails the caller after publication.
            cleanup_failure = error
            if isinstance(error, KeyboardInterrupt):
                self.cleanup_gaps['coordinator'] = 'interrupted-during-cleanup'
        self.result['cleanup_gaps'].update(self.cleanup_gaps)
        self.result['elapsed_seconds'] = self.journal.elapsed()
        if feedback_enabled and action_result is None and archive.is_file():
            try:
                with closing(sqlite3.connect(f'{archive.as_uri()}?mode=ro', uri=True)) as db:
                    saved = {key: json.loads(value) for key, value in db.execute(
                        "SELECT key,value FROM metadata WHERE key IN "
                        "('search:provider_accounting','search:search_policy','search:session_feedback')")}
                for key in ('provider_accounting', 'search_policy', 'session_feedback'):
                    if 'search:' + key in saved:
                        self.result[key] = saved['search:' + key]
                if self.result.get('search_policy'):
                    self.result['search_policy']['provider'] = self.result['provider_accounting']
            except (OSError, ValueError, sqlite3.Error):
                self.result['session_feedback'] = {'status': 'failed', 'reason': 'feedback-persistence-error'}
        wait = self.result['provider_accounting'].get('queue_wait_seconds')
        self.result['resource_usage']['llm_slot_wait_seconds'] = wait
        if self.frozen_view is not None:
            self.result['timing'].update(provider_slot_wait_seconds=wait,
                consumer_elapsed_seconds=self.result['elapsed_seconds'])
        binding = {'run_id': feedback_run_id, 'generation_id': self.result.get('generation_id'),
                   'final_epoch': self.result.get('final_epoch'),
                   'candidate_id': ((self.result.get('candidate') or {}).get('candidate') or {}).get('id')}
        try:
            _atomic(self.output / 'post-result.json', _json({'binding': binding,
                'diagnostics': {key: self.result[key] for key in (
                    'session_feedback', 'search_policy', 'provider_accounting', 'resource_usage',
                    'cleanup_gaps', 'elapsed_seconds', 'timing') if key in self.result}}))
            _atomic(self.output / 'result.json', _json(self.result))
        except OSError:
            if feedback_enabled:
                self.result['session_feedback'] = {'status': 'failed', 'reason': 'feedback-persistence-error'}
        self._emit_progress('DONE', status=self.result['status'], run_directory=str(self.output))
        if cleanup_failure is not None:
            raise cleanup_failure
        return self.result

    def run(self):
        self._rusage_start = resource.getrusage(resource.RUSAGE_CHILDREN)
        self._emit_progress('PREPARE')
        protected = tuple(path for path in (self.source, self.generation_path, self.concrete_run,
            self.resident_run, self.observation_plan,
            None if self.frozen_view is None else self.frozen_view.path,
            None if self.frozen_view is None else self.frozen_view.inventory_path) if path is not None)
        with Journal(self.output, self._identity(), self.limits, overwrite=self.overwrite,
                     protected_paths=protected, extend_budget=self.extend_budget) as self.journal:
            self.limits = self.journal.tighten_remaining(
                self.remaining_timeout, rescale=not self.allocated_schedule)
            if (not self.journal.completed and self.paired_schedule is not None
                    and self.limits.end < self.journal.limits.end):
                # Root paired limits already encode the full-window reservation.
                # Rebuild from the original ceilings, not those scaled offsets.
                requested = self.paired_schedule['requested_limits']
                usable = max(0., self.limits.end - self.limits.cleanup)
                reserve = self.paired_schedule['post_reconcile_reserve']
                if reserve:
                    reserve = self.paired_schedule['llm_timeout']
                    if self.paired_schedule['llm_slots']:
                        reserve += min(300., .1 * usable)
                self.post_reconcile_reserve = min(reserve, usable / 2)
                factor = (usable - self.post_reconcile_reserve) / usable if usable else 1.
                defaults = schedule_limits(self.limits.end) if self.limits.end else self.limits
                effective = asdict(self.limits)
                for name in ('collect', 'search'):
                    effective[name] = min(effective[name], requested[name] * factor,
                                          getattr(defaults, name) * factor)
                self.limits = Limits(**effective)
                self.journal.checkpoint({'effective_limits': effective}, event='paired-window-tightened')
            if self.journal.completed:
                # Recover the JSON projection if the process stopped after the
                # SQLite terminal commit but before its atomic file publication.
                result = self.journal.final_result
                diagnostics = self.output / 'post-result.json'
                if diagnostics.is_file():
                    saved = json.loads(diagnostics.read_bytes())
                    binding = {'run_id': self.journal.get('feedback_run_id'),
                               'generation_id': result.get('generation_id'),
                               'final_epoch': result.get('final_epoch'),
                               'candidate_id': ((result.get('candidate') or {}).get('candidate') or {}).get('id')}
                    if binding['run_id'] is not None and saved.get('binding') == binding:
                        result.update(saved['diagnostics'])
                _atomic(self.output / 'result.json', _json(result))
                return result
            self.root = self.output / self.journal.get('layout', 'runs/' + uuid.uuid4().hex)
            self.journal.set('layout', str(self.root.relative_to(self.output)))
            self.root.mkdir(parents=True, exist_ok=True)
            self.control = self.root / 'control'
            self.preparation = Preparation(self.source or self.generation_path, self.root,
                execution_policy=self.execution_policy, **({'frozen_view': self.frozen_view}
                    if self.frozen_view is not None else {}))
            policy_file = self.root / 'execution-policy.json'
            if not policy_file.exists():
                _atomic(policy_file, _json(self.execution_policy))
            with ExitStack() as owned:
                try:
                    self._restore_processes()
                    if self.journal.get('generation_path') is not None:
                        self.generation_path = Path(self.journal.get('generation_path'))
                        self.concrete_run = Path(self.journal.get('concrete_run'))
                        saved_resident = self.journal.get('resident_run')
                        self.resident_run = None if saved_resident is None else Path(saved_resident)
                    self.collection_frozen = self.journal.get('collection_frozen', False)
                    self.collection_cutoff = self.journal.get('collection_cutoff', False)
                    self.external_cutoff = not self._owns('concrete')
                    cutoff = self.journal.get('cutoff_elapsed', self.limits.collect)
                    self.cutoff_at = (time.monotonic() - max(0, self.journal.elapsed() - cutoff)
                                      if self.collection_cutoff else None)
                    self.gaps.update(self.journal.get('closure', {}).get('gaps', {}))
                    if not self._prepare():
                        timed_out = any(reason in ('stage-deadline', 'collection-admission-deadline')
                                        for reason in self.gaps.values())
                        return self._finish({'status': 'partial' if timed_out else 'infrastructure_error',
                                             'candidate': None, 'reason': dict(self.gaps), 'reconciled': False})
                    if self.journal.get('destination_trials') is not None:
                        return self._coordinate_destinations()
                    self.pool = owned.enter_context(EvidencePool(self.root / 'pool', self.generation,
                        concrete_run=self.concrete_run, create=True, execution_policy=self.execution_policy,
                        **({'frozen_view': self.frozen_view} if self.frozen_view is not None else {})))
                    self._restore_epochs()
                    self._restore_search_state()
                    reconciled = self.journal.get('reconcile_result')
                    if (self.collection_frozen and reconciled is not None
                            and reconciled['epoch_id'] == self.journal.current_epoch):
                        return self._finish(reconciled)
                    if not self.collection_cutoff:
                        self.pool.resume_pending()
                    warm_started = self.journal.get('warm_started')
                    self._resumed_warm = warm_started is not None
                    if warm_started is None:
                        warm_started = self.journal.elapsed()
                        self.journal.set('warm_started', warm_started)
                    self.warm = owned.enter_context(WarmRunner(self.pool, self.concrete_run,
                        workers=self.workers, timeout=self.case_timeout, memory_mb=self.memory_mb,
                        oracle=Oracle('normal', self.normal_exit), deadline=self.journal.deadline('collect'),
                        execution_deadline=self._drain_deadline(),
                        soft_deadline=self._warm_deadline(), execution_policy=self.execution_policy))
                    if self.collection_cutoff:
                        self.warm.deadline = time.monotonic()
                    if self.frozen_view is not None:
                        # Known finite supply is already offered, including on
                        # expired resume. Native admission still obeys cutoff.
                        self.warm.ingest()
                        if self.collection_cutoff or self.journal.remaining('collect') <= 0:
                            self.warm.pump(ingest=False)
                    self.pinned_resident = self.journal.get('resident_inventory')
                    if self.pinned_resident is not None:
                        self.resident_status = self.pinned_resident
                    self.imported = self.journal.get('function_import') is not None
                    self.function_prefix_complete = self.journal.get('function_prefix_import') is not None
                    summary = self.warm.summary()
                    if self.collection_frozen:
                        self._record_concrete_gap(summary)
                    final_requested = False
                    while time.monotonic() < self._reconcile_deadline():
                        self._refresh_preparation_gaps()
                        self._search_progress()
                        if not self.collection_cutoff and (self.journal.get('action_stop_reason')
                                or self._yield_unrepaired_action()):
                            self.journal.set('action_stop_reason', 'search-settled-without-repair')
                            self._pause(True, phase='reconcile', reason='action-fallback')
                            # An action child borrows the original producer.
                            # Freeze its acknowledged prefix, not that producer.
                            self._stop_collection()
                        if not self.collection_frozen:
                            if self.journal.remaining('collect') <= 0:
                                self._stop_collection()
                            summary = self._pump_warm()
                            self._record_concrete_gap(summary)
                            self._resident()
                            if not self.collection_cutoff and self._frozen_fixed_settled(summary):
                                self.journal.set('collection_stop_reason', 'fixed-qualified')
                                self._pause(True, phase='reconcile', reason='fixed-qualified')
                                self._stop_collection()
                            resident = self.processes.get('resident')
                            resident_done = (self.system_only or self.imported or self.function_import_failed or
                                resident is not None and resident.poll() is not None or
                                'resident' in self.completed_processes or 'resident' in self.lost_producers or
                                self.collection_cutoff and resident is None and self.pinned_resident is None)
                            naturally_closed = ((summary.get('input_supply_closed', summary['collection_closed']) or self._concrete_finished()) and resident_done
                                and not summary['in_flight'] and not summary['states'].get('pending', 0))
                            if (self.collection_cutoff or naturally_closed
                                    or self.journal.remaining('collect') <= 0):
                                self._stop_collection()
                            if self.collection_cutoff:
                                producer = self.processes.get('concrete')
                                concrete_done = producer is None or producer.poll() is not None
                                # A naturally drained corpus may close before
                                # the very first proposal. Finish search on that
                                # stable scope before freezing; frozen pools
                                # admit reconciliation only, never new proposals.
                                searching_closed_scope = (naturally_closed and not self.paused
                                    and self.journal.remaining('search') > 0 and self._counts_now()['targets'] > 0)
                                if not searching_closed_scope and (
                                        concrete_done and resident_done and not summary['in_flight'] or
                                        time.monotonic() >= self._drain_deadline()):
                                    self._freeze()
                        counts = self._counts_now()
                        self._reserve_reconciliation(counts)
                        eligible = counts['targets'] > 0
                        closure_ready = self._closure_ready(summary)
                        if self.journal.current_epoch is None:
                            if self.policy.first(counts, elapsed=self.journal.elapsed() - warm_started,
                                    drained=self._warm_drained(summary),
                                    closed=summary.get('input_supply_closed', summary['collection_closed']),
                                    frozen=self.frozen_view is not None):
                                self._seal(counts)
                        elif not self.collection_frozen and self.last_counts is not None:
                            unchanged = all(counts[domain] == self.last_counts[domain]
                                            for domain in ('system', 'function'))
                            if unchanged and closure_ready and not self.concrete_closure_consumed:
                                self.concrete_closure_consumed = True
                                self.journal.set('concrete_closure_consumed', True)
                            # Ordinary growth coalesces while an operation owns
                            # its epoch. Only the hard search/cutoff boundaries
                            # below can cancel it; warm completions cannot starve
                            # a provider turn by repeatedly invalidating handles.
                            if self.request is None and self.policy.due(self.last_counts, counts,
                                    elapsed=self.journal.elapsed() - self.last_seal,
                                    closed=closure_ready and not self.concrete_closure_consumed):
                                self._seal(counts)
                        if self.collection_frozen:
                            if self.request is not None and self.request['epoch_id'] != self.journal.current_epoch:
                                self._cancel_search()
                            if final_requested and self.request is None:
                                return self._finish(self.response)
                            if self.request is None:
                                if not eligible:
                                    return self._finish({'status': 'no_candidate', 'candidate': None,
                                        'reason': 'missing-usable-neutral-target', 'reconciled': True})
                                final_requested = self._request('reconcile')
                        if self.journal.remaining('search') <= 0:
                            if self.request is not None and self.request['kind'] == 'search':
                                self._cancel_search()
                        elif (not self.collection_frozen and self.request is None and not final_requested and not self.paused
                              and self.search_phase == 'search' and self.journal.current_epoch is not None and eligible):
                            self._request('search')
                        if self.function_batches is None:
                            time.sleep(self.poll_interval)
                    if not self.collection_frozen:
                        self._stop_collection()
                        self._freeze()
                    self._cancel_search()
                    return self._finish({'status': 'partial', 'candidate': None,
                        'reason': 'final-reconciliation-deadline', 'reconciled': False,
                        'checkpoint': str(self.control / 'checkpoint.json') if
                        (self.control / 'checkpoint.json').exists() else None})
                except KeyboardInterrupt:
                    if self.journal.completed:
                        raise
                    self._close_warm(abort=True)
                    self.journal.checkpoint({'interrupted': True}, event='interrupted')
                    return {'status': 'partial', 'reason': 'interrupted', 'candidate': None,
                            'interrupted': True, 'verified': False}
                except (OSError, ValueError, RuntimeError) as error:
                    if self.journal.completed:
                        raise  # A late cleanup failure cannot replace the durable outcome.
                    try:
                        return self._finish({'status': 'infrastructure_error', 'candidate': None,
                            'reason': str(error), 'error_type': type(error).__name__, 'reconciled': False})
                    except (OSError, ValueError, RuntimeError) as cleanup_error:
                        if cleanup_error is error:
                            raise
                        _add_note(error, f'coordinator finalization failed: {type(cleanup_error).__name__}: {cleanup_error}')
                        raise error from cleanup_error
                finally:
                    primary = sys.exc_info()[1]
                    cleanup_failure = None
                    if self.function_batches is not None:
                        try:
                            self.function_batches.close()
                        except (OSError, ValueError, RuntimeError, KeyboardInterrupt) as error:
                            cleanup_failure = error
                        self.function_batches = None
                    try:
                        self._close_warm(abort=True)
                    except (OSError, ValueError, RuntimeError, KeyboardInterrupt) as error:
                        if cleanup_failure is None:
                            cleanup_failure = error
                        else:
                            _add_note(cleanup_failure, f'warm cleanup failed: {error}')
                    # Finalization already owns one bounded cleanup pass. Never
                    # renew that window or overwrite its error from finally.
                    if not self._cleanup_attempted:
                        try:
                            self._stop_all()
                        except (OSError, ValueError, RuntimeError, KeyboardInterrupt) as error:
                            if cleanup_failure is None:
                                cleanup_failure = error
                            else:
                                _add_note(cleanup_failure, f'process cleanup failed: {error}')
                    if cleanup_failure is not None:
                        if primary is None:
                            raise cleanup_failure
                        _add_note(primary, f'coordinator cleanup failed: {type(cleanup_failure).__name__}: {cleanup_failure}')


def add_arguments(commands, name='coordinate'):
    parser = commands.add_parser(name, help='run concurrent subject evidence producers and GPE search')
    from .preparation import add_policy_arguments
    add_policy_arguments(parser)
    parser.add_argument('--source', type=Path, help='immutable taosc-init workdir for fresh producers')
    if name == 'coordinate':
        parser.add_argument('--frozen-view', type=Path, help='exact read-only selected SYSTEM view; no concrete producer')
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
    parser.add_argument('--llm-operation-timeout', type=float, default=3600)
    parser.add_argument('--shortlist-size', type=int, default=8)
    parser.add_argument('--mode', choices=('manual', 'no-llm', 'llm'), default='no-llm')
    parser.add_argument('--statement')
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
    parser.add_argument('--progress-file', type=Path, help='optional diagnostic phase sidecar')
    parser.add_argument('--llm-slots', type=int, help='shared local LLM slot pool capacity')
    parser.add_argument('--llm-slot-dir', type=Path, help='shared local LLM slot pool directory')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--extend-budget', action='store_true', help='explicitly increase an active saved subject allowance without resetting spent work')
    parser.add_argument('--rea', type=Path, help='resolved static-analysis executable for LLM context')


def run_arguments(args, *, prepare_only=False):
    from .preparation import argument_policy, run_preparation
    if getattr(args, 'frozen_view', None) is not None:
        if prepare_only or args.preparation is not None:
            raise ValueError('frozen view consumption cannot create or reuse live shared preparation')
    if args.session_feedback and args.mode != 'llm':
        raise ValueError('--session-feedback requires LLM mode')
    limits = schedule_limits(args.subject_timeout, collect=args.collect_until,
                    search=args.search_until, drain=args.drain_timeout, cleanup=args.cleanup_reserve,
                    max_evaluations=args.max_evaluations)
    policy = EpochPolicy(first_cases=args.first_cases, first_wait=args.first_wait,
                         drained_wait=args.drained_wait, growth_cases=args.epoch_cases,
                         interval=args.epoch_interval, priority_cooldown=args.priority_cooldown)
    search = {key: getattr(args, key) for key in ('mode', 'statement', 'weakness', 'max_atoms',
                                                 'beam_width', 'rounds')}
    search['provider_env'] = None if args.provider_env is None else str(args.provider_env.resolve())
    if args.rea is not None:
        search['rea'] = str(args.rea.resolve())
    if args.llm_operation_timeout != 3600:
        search['operation_timeout'] = args.llm_operation_timeout
    if args.session_feedback:
        search['session_feedback'] = True
    if args.fixed_only:
        search['fixed_only'] = True
    coord = Coordinator(args.output, source=args.source, generation=args.generation,
        concrete_run=args.concrete_run, resident_run=args.resident_run, system_only=args.system_only,
        limits=limits, policy=policy, workers=args.workers, case_timeout=args.case_timeout,
        memory_mb=args.memory_mb, normal_exit=args.normal_exit, search=search,
        slice_seconds=args.search_slice, shortlist_size=args.shortlist_size,
        destination=args.destination, observation_plan=args.observation_plan,
        planner_timeout=args.planner_timeout, child_timeout=args.child_timeout,
        attempts=args.attempts, entrypoint=args.entrypoint, overwrite=args.overwrite,
        progress_file=args.progress_file, llm_slots=args.llm_slots,
        llm_slot_dir=args.llm_slot_dir, execution_policy=argument_policy(args),
        preparation=args.preparation, remaining_timeout=args.remaining_timeout,
        allow_k0_fallback=args.allow_k0_fallback, max_destinations=args.max_destinations,
        extend_budget=args.extend_budget, frozen_view=getattr(args, 'frozen_view', None))
    return run_preparation(coord) if prepare_only else coord.run()
