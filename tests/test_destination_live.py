"""Live action fallback over benign native guards, without models or vulnerabilities."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import select
import shutil
import subprocess
import time

import pytest

from binradar.gpe_capture import encode_binding, encode_manifest
from binradar.gpe_evaluation import Oracle
from binradar.gpe_generation import _digest, load_generation
from taosc_llm.incremental.coordinator import Coordinator
from taosc_llm.incremental.journal import Journal, Limits
from taosc_llm.incremental.search_worker import CoordinatedSession
from taosc_llm.incremental.store import EvidencePool
from taosc_llm.incremental.warm import WarmRunner

from test_incremental_cli import ROOT, native_world  # noqa: F401
from test_subject_coordinator import POLICY, live_original, state, wait_for


LIMITS = Limits(end=10, collect=6, search=8, drain=.4, cleanup=.4,
                max_evaluations=16)
UNREPAIRED = 'if (false) goto error_handling;'
REPAIRED = 'if (rax == 0) goto error_handling;'
STOP_REASON = 'search-settled-without-repair'


def controlled_proposals(monkeypatch, statement):
    """Change only the host proposal seam inside the otherwise real worker."""
    launch = Coordinator._launch
    launches = []
    code = f'''import taosc_llm.no_llm.gpe as enumeration
from taosc_llm.incremental.search_worker import main
enumeration.proposals = lambda *args, **kwargs: iter(({statement!r},))
try:
    main()
except KeyboardInterrupt:
    raise SystemExit(130)
'''

    def start(coordinator, name, argv):
        launches.append((name, coordinator.output))
        if name == 'search':
            # Retain the normal process supervisor, control protocol, archive,
            # admission charging, native evaluator and publication owner.
            argv = [argv[0], '-c', code, *argv[3:]]
        return launch(coordinator, name, argv)

    monkeypatch.setattr(Coordinator, '_launch', start)
    return launches


def normal_committed(producer, send):
    send('normal')
    assert select.select([producer.stdout], [], [], 2)[0]
    assert producer.stdout.readline().strip() == 'normal'


def clone_native_action(generation, run, output):
    """Rebind the inert second edge; the supplied false guard never jumps to it."""
    shutil.copytree(generation, output)
    original = load_generation(generation, run)
    binding = replace(original.binding, destination=1)
    source = output / 'benign.c'
    source.write_text(source.read_text().replace('#define TAOSC_DEST 0', '#define TAOSC_DEST 1'))
    artifact = output / original.artifact.name
    built = subprocess.run(['cc', '-std=gnu11', '-O2', '-DGPE_BRGC', '-DGPE_SELECTABLE',
        '-I' + str(output), '-I' + str(ROOT / 'resources/patches'),
        '-I' + str(ROOT / 'utils/e9patch/examples'), str(source), '-o', str(artifact)],
        capture_output=True, timeout=20)
    assert built.returncode == 0, built.stderr
    manifest = dict(original.manifest)
    manifest.pop('generation_id')
    manifest.update(destination=1, brgc_binding=encode_binding(binding).hex())
    runtime = output / manifest['runtime_manifest']
    runtime.write_bytes(encode_manifest(binding))
    manifest['files'] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in (artifact, runtime)}
    manifest['generation_id'] = _digest(manifest)
    (output / 'generation.json').write_text(json.dumps(manifest))
    return output


@contextmanager
def live_actions(native_world, tmp_path, monkeypatch):
    with live_original(native_world, tmp_path) as (generation, run, producer, send):
        second = clone_native_action(generation, run, tmp_path / 'second-native-action')
        source = tmp_path / 'init-actions'
        source.mkdir()
        plan = tmp_path / 'frozen-observation-plan.json'
        plan.write_text('{}')
        output = tmp_path / 'automatic-live'
        coordinator = Coordinator(output, source=source, observation_plan=plan,
            system_only=True, limits=LIMITS, policy=POLICY, workers=1,
            normal_exit=17, case_timeout=.5, slice_seconds=.5, poll_interval=.01,
            search={'mode': 'no-llm', 'fixed_first': False})
        prepare, stage = Coordinator._prepare, Coordinator._stage
        builds = []

        def prepare_original(subject):
            if subject is coordinator and subject.generation_path is None:
                # The independent, already-running fixture owns the original.
                # Only init setup/build are substituted, not child scheduling.
                subject.concrete_run = run
                subject.preparation.workdir.mkdir(parents=True)
                (subject.preparation.workdir / 'destinations').write_text('0\n1\n')
                (subject.preparation.workdir / 'stack-size').write_text('0\n')
                assert subject._prepare_destinations(plan, [0, 1])
            return prepare(subject)

        def build(subject, name, argv, timeout):
            if subject is not coordinator or not (name == 'build' or name.startswith('destination-build-')):
                return stage(subject, name, argv, timeout)
            destination = int(argv[argv.index('--destination') + 1], 16)
            target = Path(argv[argv.index('--output') + 1])
            shutil.copytree((generation, second)[destination], target)
            builds.append((destination, target))
            return True

        monkeypatch.setattr(Coordinator, '_prepare', prepare_original)
        monkeypatch.setattr(Coordinator, '_stage', build)
        launches = controlled_proposals(monkeypatch, UNREPAIRED)
        yield coordinator, run, producer, send, builds, launches


def test_live_unrepaired_action_yields_before_subject_cutoff_without_stopping_original(
        native_world, tmp_path, monkeypatch):
    with live_actions(native_world, tmp_path, monkeypatch) as setup:
        coordinator, run, producer, send, builds, launches = setup
        original_pid = producer.pid
        with ThreadPoolExecutor(max_workers=1) as executor:
            running = executor.submit(coordinator.run)
            try:
                def second_started():
                    search = state(coordinator.output, 'destination_search') or {}
                    return next((trial for trial in search.get('trials', ()) if trial['index'] == 1), None)
                second = wait_for(second_started)
                first = state(coordinator.output, 'destination_search')['trials'][0]
                first_result = json.loads((Path(first['output']) / 'result.json').read_bytes())
                assert first_result['reconciled'] and first_result['status'] == 'evaluated', first_result
                assert first_result['closure']['action_stop_reason'] == STOP_REASON
                assert not first_result['candidate']['report']['qualification']['accepted']
                assert first_result['candidate']['report']['qualification']['target_failures'] == 1
                assert state(Path(first['output']), 'collection_frozen') is True
                assert state(Path(first['output']), 'concrete_stop_requested') is not True
                assert producer.pid == original_pid and producer.poll() is None
                evaluation = wait_for(lambda: state(Path(second['output']), 'first_evaluation'))
                assert evaluation['concrete_running']
                assert second['allocated_elapsed'] + evaluation['elapsed'] < LIMITS.collect
                assert not running.done(), 'last action must keep collecting the live original'
                # A new committed control proves the original is still the same
                # usable producer, not merely an unsignalled stale process record.
                normal_committed(producer, send)
                send('close')
                result = running.result(timeout=8)
            finally:
                if producer.poll() is None:
                    send('close')
        assert result['reconciled'] and result['status'] == 'evaluated', result
        trials = result['destination_search']['trials']
        assert [trial['index'] for trial in trials] == [0, 1]
        publications = []
        for trial, (_, directory) in zip(trials, builds):
            child = json.loads((Path(trial['output']) / 'result.json').read_bytes())
            publication = child['candidate']
            generation = load_generation(directory, run)
            assert child['generation_id'] == publication['generation_id'] == generation.generation_id
            assert publication['epoch_id'] == child['final_epoch'] == child['last_completed_epoch']
            child_root = Path(trial['output']) / state(Path(trial['output']), 'layout')
            with EvidencePool(child_root / 'pool', generation, readonly=True) as pool:
                epoch = pool.epoch(child['final_epoch'])
                assert epoch.system_ids == (('system:0',) if trial['index'] == 0
                                             else ('system:0', 'system:1'))
            assert child['concrete_run'] == publication['concrete_run'] == str(run)
            assert not child['verified']
            publications.append(publication)
        assert publications[0]['generation_id'] != publications[1]['generation_id']
        assert publications[0]['epoch_id'] != publications[1]['epoch_id']
        assert result['candidate'] == publications[1]
        assert result['final_epoch'] == publications[1]['epoch_id']
        assert [name for name, _ in launches] == ['search', 'search']
        assert result['budget']['evaluations'] == sum(trial['result']['budget']['evaluations']
                                                     for trial in trials)
        assert result['verified'] is False


def test_repaired_live_incumbent_keeps_collecting_until_original_closes(
        native_world, tmp_path, monkeypatch):
    from threading import Event

    checked = Event()
    decisions = []
    original_yield = Coordinator._yield_unrepaired_action

    def observe(coordinator):
        decision = original_yield(coordinator)
        qualification = coordinator.status.get('incumbent_qualification') or {}
        if coordinator.paused and qualification.get('accepted') and qualification.get('repairs', 0) > 0:
            decisions.append(decision)
            checked.set()
        return decision

    monkeypatch.setattr(Coordinator, '_yield_unrepaired_action', observe)
    launches = controlled_proposals(monkeypatch, REPAIRED)
    with live_original(native_world, tmp_path) as (generation, run, producer, send):
        output = tmp_path / 'repaired-live'
        coordinator = Coordinator(output, generation=generation, concrete_run=run,
            system_only=True, limits=LIMITS, policy=POLICY, workers=1, normal_exit=17,
            case_timeout=.5, slice_seconds=.5, poll_interval=.01, yield_unrepaired=True,
            search={'mode': 'no-llm', 'fixed_first': False})
        with ThreadPoolExecutor(max_workers=1) as executor:
            running = executor.submit(coordinator.run)
            try:
                assert checked.wait(5), 'a settled, repaired native incumbent was not observed'
                assert decisions and not any(decisions)
                assert not state(output, 'collection_cutoff') and not running.done()
                assert producer.poll() is None
                normal_committed(producer, send)
                send('close')
                result = running.result(timeout=8)
            finally:
                if producer.poll() is None:
                    send('close')
        assert result['reconciled'] and result['status'] == 'evaluated', result
        publication = result['candidate']
        assert publication['report']['qualification']['accepted']
        assert publication['report']['qualification']['repairs'] == 1
        assert [(row['scope'], row['outcome'], row['fired'])
                for row in publication['report']['rows']] == [('target', 'normal', True),
                                                              ('normal', 'normal', False)]
        assert publication['epoch_id'] == result['final_epoch']
        assert not result['closure'].get('action_stop_reason')
        assert [name for name, _ in launches] == ['search']
        assert result['verified'] is False


@pytest.mark.parametrize('condition,expected', [
    ('settled', True), ('abstained', True), ('evaluation-limit', True),
    ('unrepaired-optimum', True), ('repaired', False), ('pending', False),
    ('recheck', False), ('request', False), ('stale-epoch', False),
    ('model-deadline', False), ('operation-boundary', False),
    ('not-paused', False), ('reconciling', False), ('disabled', False),
])
def test_action_yield_requires_current_settled_nonrepair_scope(tmp_path, condition, expected):
    coordinator = Coordinator(tmp_path / 'predicate', source=tmp_path, system_only=True,
        limits=LIMITS, yield_unrepaired=condition != 'disabled')
    with Journal(coordinator.output, coordinator._identity(), LIMITS) as journal:
        coordinator.journal = journal
        journal.transition_epoch('current')
        coordinator.paused = condition != 'not-paused'
        coordinator.search_phase = 'reconcile' if condition == 'reconciling' else 'search'
        coordinator.status = {'epoch_id': 'old' if condition == 'stale-epoch' else 'current',
            'pending': {'candidate': 'unfinished'} if condition == 'pending' else None,
            'recheck': {'candidates': ['unfinished']} if condition == 'recheck' else None,
            'incumbent': 'incumbent',
            'incumbent_qualification': {'accepted': condition == 'repaired',
                                      'repairs': int(condition == 'repaired')}}
        if condition == 'request':
            coordinator.request = {'kind': 'search', 'epoch_id': 'current'}
        reason = {'abstained': 'abstained', 'evaluation-limit': 'cumulative evaluation limit reached',
                  'unrepaired-optimum': 'observed-epoch-optimum',
                  'model-deadline': 'model-operation-deadline',
                  'operation-boundary': 'coordinator-operation-boundary'}.get(condition, 'exhausted')
        journal.set('search_state', {'epoch_id': 'current', 'paused': coordinator.paused,
                                   'phase': coordinator.search_phase, 'reason': reason})
        assert coordinator._yield_unrepaired_action() is expected


@pytest.mark.parametrize('checkpoint', ['search-state', 'finished-work', 'recovered-response'])
def test_restored_exhausted_pause_remains_eligible_to_yield(tmp_path, checkpoint):
    coordinator = Coordinator(tmp_path / 'restored-predicate', source=tmp_path,
        system_only=True, limits=LIMITS, yield_unrepaired=True)
    with Journal(coordinator.output, coordinator._identity(), LIMITS) as journal:
        coordinator.journal = journal
        journal.transition_epoch('current')
        coordinator.last_counts = {'system': 1, 'function': 0}
        coordinator.status = {'epoch_id': 'current', 'incumbent': 'failed-incumbent',
            'pending': None, 'recheck': None,
            'incumbent_qualification': {'accepted': False, 'repairs': 0}}
        if checkpoint == 'search-state':
            journal.set('search_state', {'epoch_id': 'current', 'population': [1, 0],
                'paused': True, 'phase': 'search', 'reason': 'exhausted'})
        elif checkpoint == 'finished-work':
            assert journal.reserve('finished-search', kind='search', search_seconds=.1,
                                   payload={'epoch_id': 'current'})
            journal.finish('finished-search', {'epoch_id': 'current', 'reason': 'exhausted'},
                           search_seconds=.01)
        else:
            coordinator.recovered_operation = ({'epoch_id': 'current', 'kind': 'search'},
                                               {'result': {'reason': 'exhausted'}})
        coordinator._restore_search_state()
        assert coordinator.paused
        assert journal.get('search_state')['reason'] == 'exhausted'
        assert coordinator._yield_unrepaired_action()


def test_resume_action_stop_intent_reconciles_without_proposals_and_keeps_unwarmed_obligation(
        native_world, tmp_path, monkeypatch):
    with live_original(native_world, tmp_path) as (directory, run, producer, send):
        output = tmp_path / 'yield-resume'
        options = dict(generation=directory, concrete_run=run, system_only=True,
            limits=LIMITS, policy=POLICY, workers=1, normal_exit=17, case_timeout=.5,
            slice_seconds=.5, poll_interval=.01, yield_unrepaired=True,
            search={'mode': 'no-llm', 'fixed_first': False})
        coordinator = Coordinator(output, **options)
        generation = load_generation(directory, run)
        root = output / 'runs' / 'saved-yield'
        with Journal(output, coordinator._identity(), LIMITS) as journal:
            journal.checkpoint({'layout': 'runs/saved-yield', 'generation_path': str(directory),
                'concrete_run': str(run), 'resident_run': None, 'warm_started': journal.elapsed()})
            with EvidencePool(root / 'pool', generation, concrete_run=run, create=True,
                              execution_policy=coordinator.execution_policy) as pool:
                with WarmRunner(pool, run, workers=1, timeout=.5, oracle=Oracle('normal', 17)) as runner:
                    runner.drain()
                epoch = pool.seal()
                journal.transition_epoch(epoch.epoch_id)
                journal.checkpoint({'seal_counts': {'epoch_id': epoch.epoch_id,
                    'counts': pool.counts(), 'elapsed': journal.elapsed()},
                    'search_state': {'epoch_id': epoch.epoch_id, 'population': [1, 0],
                                     'paused': True, 'phase': 'search', 'reason': 'exhausted'},
                    'action_stop_reason': STOP_REASON})
                with CoordinatedSession(pool, epoch_id=epoch.epoch_id, output=root / 'search',
                        cache_dir=root / 'cache') as session:
                    session.configure({'deadline': time.monotonic() + 3, 'max_evaluations': 16},
                                      lambda *_: None, lambda: False)
                    session.evaluate(UNREPAIRED, origin='no-llm')
                    session.archive.set_state('last_result', {'epoch_id': epoch.epoch_id,
                        'status': 'evaluated', 'reason': 'exhausted'})
                normal_committed(producer, send)
                # This admitted case could not be warmed before the local stop.
                # It must remain an exclusion in the exact reconciled epoch.
                with WarmRunner(pool, run, workers=1, timeout=.5, oracle=Oracle('normal', 17),
                                deadline=time.monotonic() - 1) as runner:
                    runner.pump()
        request = Coordinator._request
        requested = []

        def reconcile_only(subject, kind):
            requested.append(kind)
            assert kind == 'reconcile', 'resumed action stop intent restarted proposal search'
            return request(subject, kind)

        monkeypatch.setattr(Coordinator, '_request', reconcile_only)
        result = Coordinator(output, **options).run()
        assert producer.poll() is None
        assert requested == ['reconcile']
        assert result['reconciled'] and result['status'] == 'evaluated', result
        assert result['closure']['action_stop_reason'] == STOP_REASON
        assert result['candidate']['epoch_id'] == result['final_epoch']
        exclusions = result['candidate']['report']['exclusions']
        assert any(row['case_id'] == 'system:1' and row['state'] == 'unstarted-at-cutoff'
                   for row in exclusions)
        assert result['coverage'] == 'partial'
        assert result['verified'] is False
