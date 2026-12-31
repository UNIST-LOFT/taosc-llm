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

from ..llm_slots import LlmSlots, default_slot_dir
from .journal import Journal, Limits
from .producers import OwnedProcess, Preparation, ProcessOwnershipError, stop_generation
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

    def first(self, counts, *, elapsed, drained, closed):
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
                 workers=4, case_timeout=60, memory_mb=6144, normal_exit=0,
                 search=None, slice_seconds=30, poll_interval=.1, shortlist_size=8,
                 destination=None, observation_plan=None, planner_timeout=1800,
                 child_timeout=60, attempts=0, entrypoint=None, overwrite=False,
                 progress_file=None, llm_slots=None, llm_slot_dir=None,
                 post_reconcile_hook=None, post_reconcile_reserve=0.0,
                 yield_unrepaired=False):
        self.output = Path(output).resolve()
        self.source = None if source is None else Path(source).resolve(strict=True)
        self.generation_path = None if generation is None else Path(generation).resolve(strict=True)
        self.concrete_run = None if concrete_run is None else Path(concrete_run).resolve(strict=True)
        self.resident_run = None if resident_run is None else Path(resident_run).resolve(strict=True)
        if (self.generation_path is None) != (self.concrete_run is None):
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
        self.post_reconcile_reserve = post_reconcile_reserve
        self.yield_unrepaired = yield_unrepaired
        self._last_progress_phase = None
        self._llm_slot_stack = None
        self._llm_slot_wait = 0.0
        self._rusage_start = None
        self.processes = {}
        self.owned_names = set()
        self.lost_producers = set()
        self.completed_processes = {}
        self.gaps = {}
        self.cleanup_gaps = {}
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

    def _ensure_llm_slot(self) -> bool:
        if self.search.get('mode') != 'llm' or self.llm_slots is None or self._llm_slot_stack is not None:
            return True
        pool = LlmSlots(self.llm_slot_dir or default_slot_dir(), self.llm_slots)
        self._emit_progress('WAIT_LLM')
        wait_start = time.monotonic()
        deadline = self._reconcile_deadline()

        def check():
            if time.monotonic() >= deadline:
                raise TimeoutError('subject deadline reached while waiting for LLM slot')

        stack = ExitStack()
        try:
            stack.enter_context(pool.acquire(check))
        except TimeoutError:
            stack.close()
            self._llm_slot_wait += max(0.0, time.monotonic() - wait_start)
            return False
        self._llm_slot_wait += max(0.0, time.monotonic() - wait_start)
        self._llm_slot_stack = stack
        self._emit_progress('LLM')
        return True

    def _release_llm_slot(self) -> None:
        if self._llm_slot_stack is not None:
            try:
                self._llm_slot_stack.close()
            finally:
                self._llm_slot_stack = None

    def _identity(self):
        return {'format': 'gpe-subject-v1',
                'paths': {key: None if value is None else str(value) for key, value in (
                    ('source', self.source), ('generation', self.generation_path),
                    ('concrete_run', self.concrete_run), ('resident_run', self.resident_run),
                    ('observation_plan', self.observation_plan))},
                'system_only': self.system_only, 'policy': asdict(self.policy),
                'workers': self.workers, 'case_timeout': self.case_timeout,
                'memory_mb': self.memory_mb, 'normal_exit': self.normal_exit,
                'search': self.search, 'shortlist_size': self.shortlist_size,
                'destination': self.destination, 'planner_timeout': self.planner_timeout,
                'child_timeout': self.child_timeout, 'attempts': self.attempts,
                'entrypoint': self.entrypoint, 'slice_seconds': self.slice_seconds,
                **({'post_reconcile_reserve': self.post_reconcile_reserve}
                   if self.post_reconcile_reserve else {})}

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
                    # A dead owned writer is not necessarily lost evidence.
                    # Decide after admitting its terminal or sealed inventory.
                    self.lost_producers.add(name)
                continue
            if name == 'search':
                process.stop(time.monotonic() + self.limits.cleanup)
            else:
                self.processes[name] = process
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

    def _destination_sample(self, generation):
        from itertools import chain
        from binradar.concrete_stream import ConcreteReader
        from binradar.binradar_verifier import concrete_fault_addr_from_row

        reader = ConcreteReader(self.concrete_run)
        rows = reader.poll()
        boundary = reader.boundary
        if boundary is None or {'run_id': boundary['run_id'], 'identity': reader.identity,
                'execution': boundary.get('execution')} != generation.manifest['run']:
            raise ValueError('destination preflight differs from the committed original run')
        representative = next((row for row in rows
            if row['sha256'] == reader.identity['poc']['sha256']), None)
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
                    if (record.capture is None and case.oracle.kind == 'qasan-normal'
                            and result.source == 'executed' and result.verdict in ('pass', 'fail')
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
        from binradar.gpe_evaluation import Evaluator, NEUTRAL, Selection, system_oracle
        from binradar.gpe_selection import Observation, decide

        engine = Evaluator(generation, cache_bytes=0, execution_deadline=deadline)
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
                    # A completed pass/fail already authenticated this entire
                    # recording in Evaluator.evaluate, including the vector.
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

    def _prepare_destinations(self, plan, destinations, *, start_index=None):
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
            if load_generation(self.generation_path, self.concrete_run).generation_id != selected['generation_id']:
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
        indices = range(min(16, len(destinations))) if start_index is None else (start_index,)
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
                timeout = min(self.planner_timeout, .25 * remaining)
                if state['until'] is not None:
                    timeout = min(timeout, state['until'] - self.journal.elapsed())
                if not self._stage(stage, self.preparation.generation_argv(
                        destination=destination, observation_plan=plan, **inputs), timeout):
                    trial.update(status='gap', reason=self.gaps.pop(stage, 'destination-build-failed'))
                else:
                    trial['status'] = 'built'
                if state['until'] is None:
                    state['until'] = self.journal.elapsed() + min(60., .1 * self.journal.remaining('collect'),
                        max(0., self.limits.search - self.journal.budget()['search_seconds']))
                self.journal.set('destination_trials', state)
            if trial['status'] == 'gap':
                continue
            try:
                generation = load_generation(path, self.concrete_run)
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
                    if (not state['sample'] or guard in state['stopped_guards']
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
        if self.generation_path is None:
            self.preparation.stage_source()
            if not self._stage('setup', self.preparation.setup_argv(),
                               min(1800, self.journal.remaining('collect'))):
                return False
            self.concrete_run = self.preparation.concrete
            if not self._owns('concrete'):
                if self.journal.remaining('collect') <= 0:
                    self.gaps['concrete'] = 'collection-admission-deadline'
                    return False
                self._launch('concrete', self.preparation.concrete_argv(
                    self.journal.remaining('collect'), child_timeout=self.child_timeout))
            from binradar.concrete_stream import WATERMARK
            while not (self.concrete_run / WATERMARK).is_file():
                producer = self.processes.get('concrete')
                if (producer is None or producer.poll() is not None
                        or self.journal.remaining('collect') <= 0):
                    self.gaps['concrete'] = 'missing-committed-producer-identity'
                    return False
                time.sleep(self.poll_interval)
            plan = self.observation_plan
            if plan is None:
                remaining = self.journal.remaining('collect')
                if remaining <= 0:
                    self.gaps['plan'] = 'stage-deadline'
                    return False
                self._stage_output('plan')
                # The planner starts at concrete elapsed=300s independently of
                # this ceiling. Keep waiting for a late prerequisite target.
                if not self._stage('plan', self.preparation.plan_argv(
                        self.planner_timeout, subject_timeout=remaining, max_wait=remaining), remaining):
                    return False
                plan = self.preparation.plan
            remaining = self.journal.remaining('collect')
            if remaining <= 0:
                self.gaps['build'] = 'stage-deadline'
                return False
            from binradar.patch_selection import _destinations
            destinations = _destinations(self.preparation.workdir / 'destinations')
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
                        min(self.planner_timeout, .25 * remaining)):
                    return False
                self.generation_path = self.preparation.generation
        self.generation = load_generation(self.generation_path, self.concrete_run)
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
        plan = self.observation_plan or Path(planning) / 'observation-plan.json'
        if state is None:
            selected = next(trial['index'] for trial in prepared['trials']
                            if trial['path'] == prepared['selected'])
            # Freeze order, not speculative artifacts or equal time slices.
            order = list(range(min(16, len(prepared['destinations']))))
            order.remove(selected)
            state = {'order': [selected, *order],
                     'limited': len(order) + 1 < len(prepared['destinations']),
                     'trials': [], 'selected': None}
            self.journal.set('destination_search', state)
        prepared_by_index = {trial['index']: trial for trial in prepared['trials']}
        for index in state['order']:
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
                             end - self.limits.cleanup - self.post_reconcile_reserve)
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
                         'result': None}
                state['trials'].append(trial)
                self.journal.set('destination_search', state)
            generation_trial = prepared_by_index[index]
            generation = load_generation(Path(generation_trial['path']), self.concrete_run)
            if generation.generation_id != generation_trial['generation_id']:
                raise ValueError('destination search generation changed on resume')
            if not (Path(trial['output']) / 'coordinator.sqlite3').exists():
                # A stop between the parent's durable intent and the child's
                # clock anchor must not grant that child fresh time on resume.
                elapsed = self.journal.elapsed()
                delay = elapsed - trial['allocated_elapsed']
                saved = trial['limits']
                if delay >= min(saved['collect'], saved['search'],
                                saved['end'] - saved['cleanup'] - self.post_reconcile_reserve):
                    continue
                trial['limits'] = {**saved, **{key: saved[key] - delay
                                              for key in ('end', 'collect', 'search')}}
                trial['allocated_elapsed'] = elapsed
                self.journal.set('destination_search', state)
            child_search = dict(self.search)
            child_search['stopped_guards'] = [_digest(json.loads(guard))
                                              for guard in prepared['stopped_guards']]
            child_search['trap_vetoes'] = prepared.get('trap_vetoes', {}).get(generation.generation_id, {})

            def choose(child, result):
                # Every reconciled action gets its paired arm before this
                # resident is released, even if no next action fits the budget.
                paired_repaired = (self.post_reconcile_hook(child, result)
                                   if self.post_reconcile_hook is not None else False)
                if self._destination_succeeded(result) or paired_repaired:
                    state['selected'] = index
                    self.journal.set('destination_search', state)

            child = Coordinator(trial['output'], source=self.preparation.workdir,
                generation=generation_trial['path'], concrete_run=self.concrete_run,
                resident_run=self.resident_run, system_only=self.system_only,
                limits=Limits(**trial['limits']), policy=self.policy, workers=self.workers,
                case_timeout=self.case_timeout, memory_mb=self.memory_mb, normal_exit=self.normal_exit,
                search=child_search, slice_seconds=self.slice_seconds, poll_interval=self.poll_interval,
                shortlist_size=self.shortlist_size, child_timeout=self.child_timeout,
                attempts=self.attempts, entrypoint=self.entrypoint, progress_file=self.progress_file,
                llm_slots=self.llm_slots, llm_slot_dir=self.llm_slot_dir, post_reconcile_hook=choose,
                post_reconcile_reserve=self.post_reconcile_reserve,
                yield_unrepaired=any(other != index
                    and not any(item['index'] == other and item.get('result') is not None
                                for item in state['trials'])
                    and prepared_by_index.get(other, {}).get('status') != 'gap'
                    for other in state['order']))
            result = child.run()
            if result.get('interrupted'):
                return result
            trial['result'] = {key: result[key] for key in (
                'status', 'reason', 'budget', 'reconciled', 'resource_usage')}
            trial['result']['repaired'] = self._destination_succeeded(result)
            if result.get('candidate') is not None and not trial['result']['repaired']:
                publication = result['candidate']
                trial['result']['checkpoint'] = str(
                    Path(publication['candidate_manifest']['path']).with_name('candidate.json'))
                trial['result']['qualification'] = publication['report']['qualification']
            if trial['result']['repaired']:
                state['selected'] = index
            self.journal.set('destination_search', state)
            if state['selected'] is not None:
                break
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
                if (previous.get('reconciled') is True and candidate is not None
                        and not candidate.get('report', {}).get('rejected', True)):
                    selected, action = trial, previous
                    break
        state['result_index'] = selected['index']
        self.generation = load_generation(Path(prepared_by_index[selected['index']]['path']), self.concrete_run)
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
        self.concrete_closure_consumed |= boundary.get('terminal_reason') is not None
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
        end = self.limits.end - self.post_reconcile_reserve
        baseline = end - self.limits.search
        maximum = max(baseline, min(1800., .25 * end))
        reserve = min(maximum, max(baseline, self.limits.cleanup + seconds))
        search = end - reserve
        previous = self.journal.get('reconciliation_reserve', {})
        if search >= previous.get('search', self.limits.search):
            return
        collect = min(self.limits.collect, max(0., search - self.limits.drain))
        self.journal.set('reconciliation_reserve', {
            'search': search, 'collect': collect, 'uncached_cases': delta,
            'seconds_per_case': estimate['seconds_per_case'], 'estimated_seconds': seconds})
        if self.warm is not None and not self.collection_cutoff:
            self.warm.deadline = self.journal.deadline('collect')
            self.warm.execution_deadline = self._drain_deadline()

    @staticmethod
    def _resumable(reason):
        return reason in ('search admission deadline reached', 'coordinator-operation-boundary',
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
                           'observed-epoch-optimum'):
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

    def _reconcile_deadline(self):
        return self.journal.deadline('end') - self.limits.cleanup - self.post_reconcile_reserve

    def _drain_deadline(self):
        collection = self.cutoff_at if self.collection_cutoff else self.journal.deadline('collect')
        return min(collection + self.limits.drain, self._reconcile_deadline())

    def _pump_warm(self):
        now = time.monotonic()
        ingest = (not self.collection_cutoff or not self.external_cutoff) and now >= self.next_concrete_poll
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
                        self.resident_client = GPEReplayClient(endpoint, self.generation, timeout=timeout)
                    self.resident_client.timeout = timeout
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
        self.journal.set('seal_intent', {'parent_epoch': self.journal.current_epoch,
                                        'counts': counts, 'elapsed': elapsed})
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
        boundary = self.pool.metadata('concrete_boundary') or {}
        self.concrete_closure_consumed |= boundary.get('terminal_reason') is not None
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
            'shortlist_size': self.shortlist_size}))
        self.worker = self._launch('search', [sys.executable, '-m',
            'taosc_llm.incremental.search_worker', '--control', str(self.control)])

    def _request(self, kind):
        if kind == 'search' and not self._ensure_llm_slot():
            self._pause(True, reason='llm-slot-deadline')
            return False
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
        process = self.processes.get('concrete')
        if process is not None:
            return process.poll() is None
        return not self._owns('concrete') and not (self.pool.metadata('concrete_boundary') or {}).get('terminal_reason')

    def _record_concrete_gap(self, summary):
        reason = summary['closure_reason']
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
                concrete.send_signal(signal.SIGINT)
            # Borrowed producers are never signalled; freeze the last committed
            # concrete and resident prefixes acknowledged before cutoff.
            self.external_cutoff = not self._owns('concrete')
            if not self.system_only and 'resident' not in self.processes and self.pinned_resident is None:
                self.gaps['resident'] = 'resident-unavailable-at-collection-cutoff'
        resident = self.processes.get('resident')
        if (resident is not None and resident.poll() is None and not self.imported
                and not self.journal.get('resident_stop_accepted', False)):
            endpoint = self.resident_run / 'replay.sock'
            if endpoint.exists():
                try:
                    stop_generation(endpoint, timeout=min(1, self.limits.drain))
                except (OSError, ValueError, RuntimeError) as error:
                    self.gaps['resident'] = 'stop-generation-unavailable: ' + str(error)
                else:
                    self.journal.set('resident_stop_accepted', True)

    def _stop_process(self, name, *, cooperative=True, deadline=None, required=False):
        process = self.processes.get(name)
        if process is None or process.poll() is not None:
            return True
        if deadline is None:
            deadline = min(self.journal.deadline('end'), time.monotonic() + self.limits.cleanup)
        try:
            status = process.stop(deadline, cooperative=cooperative)
        except TimeoutError as error:
            self.cleanup_gaps[name] = str(error)
            if required:
                raise
            return False
        self.completed_processes[name] = status
        self.cleanup_gaps.pop(name, None)
        return True

    def _close_warm(self, *, abort=False):
        if self.warm is None:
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

    def _stop_all(self):
        now = time.monotonic()
        end = min(self.journal.deadline('end'), now + self.limits.cleanup)
        cooperative = True
        if end <= now:
            # Already past T_end: allow a short forced-kill reap window rather
            # than failing immediately at 0s and leaving owned children alive.
            end = now + min(self.limits.cleanup, 2.0)
            cooperative = False
        failure = None
        names = ('search', 'concrete', 'plan', 'build', 'setup', 'resident')
        for name in (*names, *(name for name in self.processes if name not in names)):
            try:
                self._stop_process(name, cooperative=cooperative, deadline=end, required=name == 'search')
            except TimeoutError as error:
                failure = error
        if failure is not None:
            raise failure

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
        self.warm.pump(ingest=not self.external_cutoff)
        self._close_warm()
        summary = self.warm.summary()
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
        # Settle the sole publisher before recording a terminal outcome. A timed
        # out worker must not publish after the host has declared a partial run.
        self._close_warm(abort=True)
        if self.function_batches is not None:
            self.function_batches.close()
            self.function_batches = None
        # Stop search worker before running any paired post-reconcile hook so
        # the shared resident remains alive for a matched second arm.
        self._stop_process('search', cooperative=True, required=True)
        if (self.post_reconcile_hook is not None and self.pool is not None
                and result.get('reconciled') is True):
            self.post_reconcile_hook(self, result)
        self._stop_all()
        self._release_llm_slot()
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
        if archive.is_file():
            import sqlite3
            from contextlib import closing
            with closing(sqlite3.connect(f'{archive.as_uri()}?mode=ro', uri=True)) as db:
                row = db.execute("SELECT value FROM metadata WHERE key='search:coordinator_admissions'").fetchone()
            budget['evaluations'] += 0 if row is None else json.loads(row[0])
        destination_search = self.journal.get('destination_search')
        for trial in (destination_search or {}).get('trials', ()):
            if trial.get('result') is not None:
                for key in ('evaluations', 'search_seconds', 'reconcile_seconds'):
                    budget[key] += trial['result']['budget'].get(key, 0)
        closure = (action_result['closure'] if action_result is not None
                   else self.journal.get('closure', {}))
        ru_end = resource.getrusage(resource.RUSAGE_CHILDREN)
        ru_start = self._rusage_start
        resource_usage = {
            'wall_seconds': self.journal.elapsed(),
            'child_user_seconds': max(0.0, ru_end.ru_utime - (ru_start.ru_utime if ru_start else 0.0)),
            'child_system_seconds': max(0.0, ru_end.ru_stime - (ru_start.ru_stime if ru_start else 0.0)),
            'child_max_rss_kb': ru_end.ru_maxrss,
            'llm_slot_wait_seconds': self._llm_slot_wait + sum(
                trial['result']['resource_usage']['llm_slot_wait_seconds']
                for trial in (destination_search or {}).get('trials', ())
                if trial.get('result') is not None),
        }
        record = {**result, 'format': 'gpe-subject-result-v1',
                  'generation_id': None if self.generation is None else self.generation.generation_id,
                  'final_epoch': (action_result['final_epoch'] if action_result is not None
                                  else self.journal.get('final_epoch')),
                  'last_completed_epoch': (action_result['last_completed_epoch'] if action_result is not None
                                           else self.journal.last_completed_epoch),
                  'closure': closure,
                  'archive': action_result['archive'] if action_result is not None else self.status,
                  'budget': budget, 'concrete_run': str(self.concrete_run),
                  'reconciliation_reserve': (action_result.get('reconciliation_reserve')
                      if action_result is not None else self.journal.get('reconciliation_reserve')),
                  'destination_trials': self.journal.get('destination_trials'),
                  'destination_search': destination_search,
                  'cleanup_gaps': {**(action_result.get('cleanup_gaps', {}) if action_result else {}),
                                   **self.cleanup_gaps},
                  'resource_usage': resource_usage,
                  'elapsed_seconds': self.journal.elapsed(), 'verified': False,
                  'verification': 'not_run', 'binradar_verification': 'not_run'}
        candidate = record.get('candidate')
        excluded = bool(closure.get('exclusions'))
        record['coverage'] = ('partial' if self.gaps or closure.get('gaps') or excluded
                              or action_result is not None and action_result.get('coverage') == 'partial'
                              or record.get('status') in ('partial', 'infrastructure_error')
                              or candidate is not None and candidate['coverage'] == 'partial'
                              else 'complete' if candidate is not None else 'unavailable')
        self.result = self.journal.complete(record)
        _atomic(self.output / 'result.json', _json(self.result))
        self._emit_progress('DONE', status=self.result['status'], run_directory=str(self.output))
        return self.result

    def run(self):
        self._rusage_start = resource.getrusage(resource.RUSAGE_CHILDREN)
        self._emit_progress('PREPARE')
        protected = tuple(path for path in (self.source, self.generation_path, self.concrete_run,
                                            self.resident_run, self.observation_plan) if path is not None)
        with Journal(self.output, self._identity(), self.limits, overwrite=self.overwrite,
                     protected_paths=protected) as self.journal:
            if self.journal.completed:
                # Recover the JSON projection if the process stopped after the
                # SQLite terminal commit but before its atomic file publication.
                result = self.journal.final_result
                _atomic(self.output / 'result.json', _json(result))
                return result
            self.root = self.output / self.journal.get('layout', 'runs/' + uuid.uuid4().hex)
            self.journal.set('layout', str(self.root.relative_to(self.output)))
            self.root.mkdir(parents=True, exist_ok=True)
            self.control = self.root / 'control'
            self.preparation = Preparation(self.source or self.generation_path, self.root)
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
                        concrete_run=self.concrete_run, create=True))
                    self._restore_epochs()
                    self._restore_search_state()
                    reconciled = self.journal.get('reconcile_result')
                    if (self.collection_frozen and reconciled is not None
                            and reconciled['epoch_id'] == self.journal.current_epoch):
                        return self._finish(reconciled)
                    if not self.collection_cutoff:
                        self.pool.resume_pending()
                    warm_started = self.journal.get('warm_started', self.journal.elapsed())
                    self.journal.set('warm_started', warm_started)
                    self.warm = owned.enter_context(WarmRunner(self.pool, self.concrete_run,
                        workers=self.workers, timeout=self.case_timeout, memory_mb=self.memory_mb,
                        oracle=Oracle('normal', self.normal_exit), deadline=self.journal.deadline('collect'),
                        execution_deadline=self._drain_deadline()))
                    if self.collection_cutoff:
                        self.warm.deadline = time.monotonic()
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
                            resident = self.processes.get('resident')
                            resident_done = (self.system_only or self.imported or self.function_import_failed or
                                resident is not None and resident.poll() is not None or
                                'resident' in self.completed_processes or 'resident' in self.lost_producers or
                                self.collection_cutoff and resident is None and self.pinned_resident is None)
                            naturally_closed = ((summary['collection_closed'] or self._concrete_finished()) and resident_done
                                and not summary['in_flight'] and not summary['states'].get('pending', 0))
                            if (self.collection_cutoff or naturally_closed
                                    or self.journal.remaining('collect') <= 0):
                                self._stop_collection()
                            if self.collection_cutoff:
                                producer = self.processes.get('concrete')
                                concrete_done = producer is None or producer.poll() is not None
                                if ((concrete_done and resident_done and not summary['in_flight']) or
                                        time.monotonic() >= self._drain_deadline()):
                                    self._freeze()
                        counts = self._counts_now()
                        self._reserve_reconciliation(counts)
                        eligible = counts['targets'] > 0
                        if self.journal.current_epoch is None:
                            drained = not summary['in_flight'] and not summary['states'].get('pending', 0)
                            if self.policy.first(counts, elapsed=self.journal.elapsed() - warm_started,
                                                 drained=drained, closed=summary['collection_closed']):
                                self._seal(counts)
                        elif not self.collection_frozen and self.last_counts is not None:
                            if self.policy.due(self.last_counts, counts,
                                    elapsed=self.journal.elapsed() - self.last_seal,
                                    closed=summary['collection_closed'] and not self.concrete_closure_consumed):
                                if self.request is None:
                                    self._seal(counts)
                                else:
                                    self._cancel_search()
                        if self.collection_frozen:
                            if self.request is not None and self.request['epoch_id'] != self.journal.current_epoch:
                                self._cancel_search()
                            if final_requested and self.request is None:
                                return self._finish(self.response)
                            if self.request is None and (self.search_phase == 'reconcile' or self.paused
                                    or self.journal.remaining('search') <= 0 or not eligible):
                                if not eligible:
                                    return self._finish({'status': 'no_candidate', 'candidate': None,
                                        'reason': 'missing-usable-neutral-target', 'reconciled': True})
                                final_requested = self._request('reconcile')
                        if self.journal.remaining('search') <= 0:
                            if self.request is not None and self.request['kind'] == 'search':
                                self._cancel_search()
                        elif (self.request is None and not final_requested and not self.paused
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
                    self._close_warm(abort=True)
                    self.journal.checkpoint({'interrupted': True}, event='interrupted')
                    return {'status': 'partial', 'reason': 'interrupted', 'candidate': None,
                            'interrupted': True, 'verified': False}
                except (OSError, ValueError, RuntimeError) as error:
                    return self._finish({'status': 'infrastructure_error', 'candidate': None,
                        'reason': str(error), 'error_type': type(error).__name__, 'reconciled': False})
                finally:
                    if self.function_batches is not None:
                        self.function_batches.close()
                        self.function_batches = None
                    self._close_warm(abort=True)
                    # Only attached owned processes are present; borrowed
                    # producers are never signalled, including on error.
                    self._stop_all()
                    self._release_llm_slot()


def add_arguments(commands):
    parser = commands.add_parser('coordinate', help='run concurrent subject evidence producers and GPE search')
    parser.add_argument('--source', type=Path, help='immutable taosc-init workdir for fresh producers')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--generation', type=Path, help='reuse this frozen generation with --concrete-run')
    parser.add_argument('--concrete-run', type=Path, help='reuse a committed original producer; never start a duplicate')
    parser.add_argument('--resident-run', type=Path, help='borrow the exact existing resident; never stop it')
    parser.add_argument('--system-only', action='store_true')
    parser.add_argument('--subject-timeout', type=float, default=7200)
    parser.add_argument('--collect-until', type=float)
    parser.add_argument('--search-until', type=float)
    parser.add_argument('--drain-timeout', type=float, default=60)
    parser.add_argument('--cleanup-reserve', type=float, default=60)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--case-timeout', type=float, default=60)
    parser.add_argument('--memory-mb', type=int, default=6144)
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
    parser.add_argument('--planner-timeout', type=float, default=1800)
    parser.add_argument('--child-timeout', type=int, default=60)
    parser.add_argument('--attempts', type=int, default=0)
    parser.add_argument('--entrypoint', type=lambda value: int(value, 16))
    parser.add_argument('--progress-file', type=Path, help='optional diagnostic phase sidecar')
    parser.add_argument('--llm-slots', type=int, help='shared local LLM slot pool capacity')
    parser.add_argument('--llm-slot-dir', type=Path, help='shared local LLM slot pool directory')
    parser.add_argument('--overwrite', action='store_true')


def run_arguments(args):
    end = args.subject_timeout
    limits = Limits(end=end, collect=end - 900 if args.collect_until is None else args.collect_until,
                    search=end - 300 if args.search_until is None else args.search_until,
                    drain=args.drain_timeout, cleanup=args.cleanup_reserve,
                    max_evaluations=args.max_evaluations)
    policy = EpochPolicy(first_cases=args.first_cases, first_wait=args.first_wait,
                         drained_wait=args.drained_wait, growth_cases=args.epoch_cases,
                         interval=args.epoch_interval, priority_cooldown=args.priority_cooldown)
    search = {key: getattr(args, key) for key in ('mode', 'statement', 'weakness', 'max_atoms',
                                                 'beam_width', 'rounds')}
    search['provider_env'] = None if args.provider_env is None else str(args.provider_env.resolve())
    if args.llm_operation_timeout != 3600:
        search['operation_timeout'] = args.llm_operation_timeout
    return Coordinator(args.output, source=args.source, generation=args.generation,
        concrete_run=args.concrete_run, resident_run=args.resident_run, system_only=args.system_only,
        limits=limits, policy=policy, workers=args.workers, case_timeout=args.case_timeout,
        memory_mb=args.memory_mb, normal_exit=args.normal_exit, search=search,
        slice_seconds=args.search_slice, shortlist_size=args.shortlist_size,
        destination=args.destination, observation_plan=args.observation_plan,
        planner_timeout=args.planner_timeout, child_timeout=args.child_timeout,
        attempts=args.attempts, entrypoint=args.entrypoint, overwrite=args.overwrite,
        progress_file=args.progress_file, llm_slots=args.llm_slots,
        llm_slot_dir=args.llm_slot_dir).run()
