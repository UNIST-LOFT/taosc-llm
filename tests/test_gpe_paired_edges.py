"""Controlled host-only paired orchestration; no target or provider execution."""
from __future__ import annotations

from dataclasses import asdict, replace
import fcntl
import json
import os
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import pytest

from taosc_llm.incremental import paired
from taosc_llm.incremental.coordinator import Coordinator
from taosc_llm.incremental.journal import Limits
from test_coordinator_scheduling import schedule_window  # noqa: F401


def publication(name, *, repaired=False, gaps=0):
    return {'coverage': 'partial' if gaps else 'complete', 'name': name,
            'report': {'rejected': False, 'qualification': {
                'accepted': repaired, 'repairs': int(repaired), 'required_gaps': gaps}}}


def response(name, *, repaired=False, gaps=0):
    return {'status': 'evaluated', 'candidate': publication(name, repaired=repaired, gaps=gaps)}


@pytest.fixture
def host_pair(monkeypatch, tmp_path):
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(paired.time, 'monotonic', lambda: clock.now)
    monkeypatch.setattr(paired.time, 'sleep', lambda seconds: setattr(clock, 'now', clock.now + seconds))
    real_success = Coordinator._destination_succeeded
    harness = SimpleNamespace(actions=[], calls=[], hook_results=[], reviews=[], cutoff=None,
                              coordinator_options=[], selected_index=None,
                              subject_deadline=200.0, clock=clock, layout=0,
                              concrete=tmp_path / 'original-concrete', output=tmp_path / 'paired')

    class Journal:
        def __init__(self, epoch):
            self.epoch = epoch

        def get(self, key, default=None):
            return {'final_epoch': self.epoch, 'closure': {}}.get(key, default)

        def deadline(self, boundary):
            assert boundary == 'end'
            return harness.subject_deadline

        def elapsed(self):
            return clock.now - 100.0

    class HostCoordinator:
        _destination_succeeded = staticmethod(real_success)

        def __init__(self, output, **kwargs):
            self.output, self.options = Path(output), kwargs
            self.execution_policy = kwargs.get('execution_policy')
            self.preparation = SimpleNamespace(source=tmp_path / 'source')
            harness.coordinator_options.append(kwargs)

        def run(self):
            saved = self.output / 'result.json'
            if saved.is_file() and not self.options['overwrite']:
                return json.loads(saved.read_text())
            if self.options['overwrite']:
                harness.layout += 1
            selected = None
            publications = []
            self.root = self.output / 'runs' / f'subject-{harness.layout}'
            for index, action in enumerate(harness.actions):
                if harness.cutoff is not None and index >= harness.cutoff:
                    break
                if action.get('reconcile_boundary'):
                    clock.now = max(clock.now, harness.subject_deadline - self.options['limits'].cleanup
                                    - self.options['post_reconcile_reserve'])
                clock.now += action.get('prepare_seconds', 0)
                gen_id, epoch = f'generation-{index}', f'epoch-{index}'
                child = SimpleNamespace(
                    output=self.root / 'destination-search' / str(index),
                    root=self.root / 'destination-search' / str(index) / 'runs' / 'child',
                    journal=Journal(epoch), concrete_run=harness.concrete,
                    limits=replace(self.options['limits'], max_evaluations=action['allowance']),
                    pool=SimpleNamespace(epoch=lambda name: SimpleNamespace(scope_digest=f'scope-{name}'),
                                         generation_id=gen_id),
                    generation=SimpleNamespace(generation_id=gen_id), gaps={},
                    _refresh_preparation_gaps=lambda: None,
                    preparation=SimpleNamespace(source=tmp_path / 'source'),
                    static_cache_dir=self.output / 'static-analysis-cache',
                    execution_policy=self.options.get('execution_policy'),
                    pinned_resident={'resident_id': f'resident-{index}', 'execution_sha256': f'exec-{index}'},
                    resident_client=None, search=action.get('search', {}),
                )
                selected = {'status': 'evaluated', 'reconciled': True,
                            'generation_id': gen_id, 'final_epoch': epoch,
                            'candidate': publication(f'no-llm-{index}'),
                            'concrete_run': str(harness.concrete), 'closure': {}}
                publications.append(selected)
                stop = self.options['post_reconcile_hook'](child, selected)
                harness.hook_results.append(stop)
                if stop or real_success(selected):
                    break
            if harness.selected_index is not None:
                selected = publications[harness.selected_index]
            if selected is None:
                selected = {'status': 'partial', 'candidate': None, 'reconciled': False,
                            'concrete_run': str(harness.concrete)}
            self.output.mkdir(parents=True, exist_ok=True)
            saved.write_text(json.dumps(selected))
            return selected

    class HostSession:
        def __init__(self, pool, *, output, **kwargs):
            assert not kwargs.get('overwrite', False)
            self.generation_id = pool.generation_id
            self.output = output
            output.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(output / 'archive.sqlite3')
            self.db.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT)')
            self.archive = SimpleNamespace(state=self.state)
            self.incumbent = None
            index = int(self.generation_id.rsplit('-', 1)[1])
            self.provider_accounting = dict(harness.actions[index].get('provider_accounting', {}))

        def _refresh_search_policy(self, result):
            index = int(self.generation_id.rsplit('-', 1)[1])
            result['search_policy'] = harness.actions[index].get('search_policy', {})
            result['provider_accounting'] = dict(self.provider_accounting)

        def finish_feedback(self, result, *, deadline):
            persisted = json.loads((self.output.parent / 'result.json').read_text())
            assert persisted['candidate'] == result['candidate']
            terminal = json.loads((harness.output / 'paired-result.json').read_text())
            assert terminal['arms']['llm']['candidate'] == result['candidate']
            state = json.loads((harness.output / 'paired-state.json').read_text())
            assert any(arm['result']['candidate'] == result['candidate'] for arm in state['arms'].values())
            harness.reviews.append(self.generation_id)
            result['session_feedback'] = {'status': 'complete', 'usage': {'input': 3}, 'request_count': 1}
            self.provider_accounting['review_requests'] = 1

        def state(self, key, default=None):
            row = self.db.execute('SELECT value FROM metadata WHERE key=?', ('search:' + key,)).fetchone()
            return default if row is None else json.loads(row[0])

        def put(self, key, value):
            with self.db:
                self.db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)',
                                ('search:' + key, json.dumps(value)))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.db.close()

        def configure(self, request, emit, stopped):
            self.request = request

        def search(self, **kwargs):
            index = int(self.generation_id.rsplit('-', 1)[1])
            action = harness.actions[index]
            harness.calls.append({'generation_id': self.generation_id, 'output': self.output,
                                  'request': self.request, **kwargs})
            charged = self.state('coordinator_admissions', 0)
            if not self.state('coordinator_reservation'):
                charged += min(action.get('spend', 1), kwargs['max_evaluations'] - charged)
                self.put('coordinator_admissions', charged)
            if action.pop('interrupt', False):
                self.put('coordinator_reservation', {'id': 'pending'})
                raise KeyboardInterrupt
            if action.get('error'):
                raise ValueError(action['error'])
            self.put('coordinator_reservation', None)
            seconds = action.get('seconds', 0.1)
            if action.get('run_until_deadline'):
                seconds = self.request['deadline'] - clock.now
            spent = self.state('spent_seconds', 0.0) + seconds
            self.put('spent_seconds', spent)
            clock.now += seconds
            if action.get('run_until_deadline'):
                raise TimeoutError('paired-subject-deadline')
            if (action.get('guard') in kwargs['stopped_guards']
                    or action.get('descriptor') in (kwargs['trap_vetoes'] or {})):
                return {'status': 'no_candidate', 'candidate': None, 'reason': 'known-veto'}
            result = action.get('response', response(f'llm-{index}'))
            self.incumbent = result.get('candidate')
            return result

    monkeypatch.setattr('taosc_llm.incremental.publication.publish', lambda session, report: report)
    monkeypatch.setattr(paired, 'Coordinator', HostCoordinator)
    monkeypatch.setattr(paired, 'Session', HostSession)
    harness.run = lambda **kwargs: paired.run_paired(
        harness.output, concrete_run=harness.concrete, llm_mode=kwargs.pop('llm_mode', 'no-llm'),
        limits=kwargs.pop('limits', Limits(end=100, collect=50, search=90, cleanup=10,
                                          max_evaluations=kwargs.pop('max_evaluations', 10))), **kwargs)
    return harness


def test_middle_action_cutoff_keeps_matched_failed_publications(host_pair):
    host_pair.actions = [{'allowance': 4}, {'allowance': 4}, {'allowance': 4}]
    host_pair.cutoff = 2
    record = host_pair.run()
    assert record['matched'] is True
    assert record['generation_id'] == 'generation-1'
    assert record['arms']['no-llm']['candidate']['name'] == 'no-llm-1'
    assert record['arms']['llm']['candidate']['name'] == 'llm-1'
    assert record['final_epoch'] == record['arms']['llm']['final_epoch'] == 'epoch-1'
    assert record['scope_digest'] == 'scope-epoch-1'
    assert record['resident_id'] == 'resident-1'
    assert len(record['destination_arms']) == 2
    first, last = record['destination_arms']
    assert first['output'] != last['output']
    assert json.loads((Path(first['output']) / 'result.json').read_text())['candidate']['name'] == 'llm-0'
    assert json.loads((Path(last['output']) / 'result.json').read_text())['candidate']['name'] == 'llm-1'


def test_repaired_second_arm_stops_same_destination_even_with_scope_gaps(host_pair):
    host_pair.actions = [{'allowance': 3}, {'allowance': 3,
                         'response': response('repaired-middle', repaired=True, gaps=1)},
                         {'allowance': 3}]
    record = host_pair.run()
    assert host_pair.hook_results == [False, True]
    assert record['generation_id'] == 'generation-1'
    assert record['arms']['llm']['candidate']['name'] == 'repaired-middle'
    assert record['arms']['no-llm']['candidate']['name'] == 'no-llm-1'
    assert record['matched'] is True
    assert record['arms']['llm']['coverage'] == 'partial'


@pytest.mark.parametrize('allowance', [2, 4])
def test_second_arm_receives_selected_child_allowance(host_pair, allowance):
    host_pair.actions = [{'allowance': allowance}]
    record = host_pair.run(max_evaluations=10)
    assert record['arms']['llm']['budget']['max_evaluations'] == allowance
    assert host_pair.calls[0]['max_evaluations'] == allowance


def test_equal_child_allowances_and_cumulative_second_arm_cap(host_pair):
    host_pair.actions = [{'allowance': 4, 'spend': 4}, {'allowance': 6, 'spend': 6},
                         {'allowance': 6, 'spend': 6}]
    record = host_pair.run(max_evaluations=7)
    assert [call['max_evaluations'] for call in host_pair.calls] == [4, 3]
    assert record['budget']['llm_evaluations'] == 7
    assert record['arms']['llm']['status'] == 'partial'
    assert record['arms']['llm']['reason'] == 'paired-evaluation-budget-exhausted'
    assert record['arms']['llm']['budget']['max_evaluations'] == 0
    assert record['generation_id'] == 'generation-2'


def test_stopped_guards_and_exact_generation_vetoes_reach_second_arm(host_pair):
    witness = {'case_id': 'neutral-control', 'kind': 'trap'}
    host_pair.actions = [
        {'allowance': 3, 'guard': 'guard-a',
         'search': {'stopped_guards': ['guard-a'], 'trap_vetoes': {'aa': witness}}},
        {'allowance': 3, 'descriptor': 'bb',
         'search': {'stopped_guards': ['guard-a'], 'trap_vetoes': {'bb': witness}}},
    ]
    record = host_pair.run()
    assert record['matched'] is True
    assert all(entry['result']['candidate'] is None for entry in record['destination_arms'])
    assert record['arms']['llm']['status'] == 'no_candidate'
    assert record['arms']['llm']['reason'] == 'known-veto'


@pytest.mark.parametrize('outcome', ['evaluated', 'error', 'skipped', 'budget'])
def test_concrete_provenance_on_every_result_path(host_pair, outcome):
    if outcome != 'skipped':
        host_pair.actions = [{'allowance': 0 if outcome == 'budget' else 3}]
    if outcome == 'error':
        host_pair.actions[0]['error'] = 'controlled-host-error'
    record = host_pair.run()
    assert record['concrete_run'] == str(host_pair.concrete)
    assert record['arms']['llm']['concrete_run'] == str(host_pair.concrete)
    assert json.loads((host_pair.output / 'arms/llm/result.json').read_text())['concrete_run'] == str(host_pair.concrete)


def test_held_provider_slot_does_not_block_no_llm_second_arm(host_pair, tmp_path):
    host_pair.actions = [{'allowance': 3}]
    host_pair.subject_deadline = host_pair.clock.now + 10.25
    slot_dir = tmp_path / 'slots'
    slot_dir.mkdir()
    descriptor = os.open(slot_dir / 'slot-0', os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        record = host_pair.run(llm_slots=1, llm_slot_dir=slot_dir)
    finally:
        os.close(descriptor)
    assert record['arms']['llm']['status'] == 'evaluated'
    assert record['budget']['llm_evaluations'] == 1
    assert host_pair.calls[0]['request']['llm_slots'] == 1
    assert host_pair.calls[0]['request']['llm_slot_dir'] == str(slot_dir)
    assert host_pair.clock.now < host_pair.subject_deadline


def test_second_arm_search_window_uses_remaining_subject_time(host_pair):
    host_pair.actions = [{'allowance': 3}]
    host_pair.subject_deadline = host_pair.clock.now + 12.0
    host_pair.run(llm_timeout=1000)
    assert host_pair.calls[0]['timeout'] == 2.0
    assert host_pair.calls[0]['request']['deadline'] == 102.0


def test_completed_resume_preserves_saved_arms_and_admission_total(host_pair):
    host_pair.actions = [{'allowance': 3, 'spend': 2}, {'allowance': 3, 'spend': 2}]
    first = host_pair.run()
    second = host_pair.run()
    assert len(host_pair.calls) == 2
    assert second['matched'] is True
    assert second['arms'] == first['arms']
    assert second['destination_arms'] == first['destination_arms']
    assert second['budget']['llm_evaluations'] == first['budget']['llm_evaluations'] == 4


def test_interrupted_resume_continues_charged_admission_at_cap(host_pair):
    host_pair.actions = [{'allowance': 2, 'spend': 2, 'interrupt': True},
                         {'allowance': 2, 'spend': 2}]
    with pytest.raises(KeyboardInterrupt):
        host_pair.run(max_evaluations=3)
    host_pair.clock.now += 1
    record = host_pair.run(max_evaluations=3)
    assert [call['max_evaluations'] for call in host_pair.calls] == [2, 2, 1]
    assert host_pair.calls[0]['output'] == host_pair.calls[1]['output']
    assert record['destination_arms'][0]['result']['budget']['evaluations'] == 2
    assert record['destination_arms'][1]['result']['budget']['evaluations'] == 1
    assert record['budget']['llm_evaluations'] == 3
    assert record['matched'] is True


@pytest.mark.parametrize('changed', [
    {'llm_mode': 'manual'},
    {'llm_statement': 'if (rax == 7) goto error_handling;'},
    {'provider_env': Path('changed-provider.env')},
    {'llm_timeout': 1.0},
])
def test_resume_rejects_changed_second_arm_configuration(host_pair, changed):
    host_pair.actions = [{'allowance': 2}]
    first = host_pair.run()
    with pytest.raises(ValueError, match='second-arm configuration changed on resume'):
        host_pair.run(**changed)
    assert len(host_pair.calls) == 1
    assert json.loads((host_pair.output / 'paired-result.json').read_text())['arms'] == first['arms']


@pytest.mark.parametrize('missing', ['configuration', 'state'])
def test_historical_pair_without_configuration_remains_readable(host_pair, missing):
    host_pair.actions = [{'allowance': 2}]
    host_pair.run()
    state_path = host_pair.output / 'paired-state.json'
    if missing == 'state':
        state_path.unlink()
    else:
        state = json.loads(state_path.read_text())
        del state['configuration']
        state_path.write_text(json.dumps(state))
    record = host_pair.run()
    assert len(host_pair.calls) == 1
    assert record['concrete_run'] == str(host_pair.concrete)
    assert json.loads(state_path.read_text())['configuration']['mode'] == 'no-llm'


def test_overwrite_accepts_new_configuration_in_new_layout(host_pair):
    host_pair.actions = [{'allowance': 2}]
    first = host_pair.run()
    second = host_pair.run(llm_timeout=1.0, overwrite=True)
    assert len(host_pair.calls) == 2
    assert first['arm_paths']['llm'] != second['arm_paths']['llm']
    assert (Path(first['arm_paths']['llm']) / 'result.json').is_file()
    assert second['budget']['llm_evaluations'] == 1
    assert json.loads((host_pair.output / 'paired-state.json').read_text())['configuration']['timeout'] == 1.0


def test_interrupted_resume_does_not_reset_search_window(host_pair):
    host_pair.actions = [{'allowance': 2, 'interrupt': True}]
    with pytest.raises(KeyboardInterrupt):
        host_pair.run(llm_timeout=2)
    host_pair.clock.now += 3
    record = host_pair.run(llm_timeout=2)
    assert len(host_pair.calls) == 1
    assert record['arms']['llm']['status'] == 'partial'
    assert record['arms']['llm']['reason'] == 'paired-search-deadline'
    assert record['budget']['llm_evaluations'] == 1
    assert record['arms']['llm']['budget']['elapsed'] == 3


@pytest.mark.parametrize('expired', [False, True])
def test_resumed_second_arm_without_candidate_withdraws_stale_publication(host_pair, expired):
    host_pair.actions = [{'allowance': 2, 'interrupt': True}]
    with pytest.raises(KeyboardInterrupt):
        host_pair.run(llm_timeout=2)
    output = host_pair.calls[0]['output']
    files = [output / name for name in ('candidate.json', 'selector.json', 'candidate.brgm')]
    for path in files:
        path.write_text('stale prior publication')
    if expired:
        host_pair.clock.now += 3
    else:
        host_pair.actions[0]['response'] = {'status': 'no_candidate', 'candidate': None,
                                          'reason': 'no-eligible-candidate'}
    record = host_pair.run(llm_timeout=2)
    assert record['arms']['llm']['candidate'] is None
    assert record['arms']['llm']['status'] == ('partial' if expired else 'no_candidate')
    assert all(not path.exists() for path in files)
    for path in files:
        path.write_text('legacy stale publication beside terminal no-candidate result')
    resumed = host_pair.run(llm_timeout=2)
    assert resumed['arms']['llm']['candidate'] is None
    assert all(not path.exists() for path in files)


def test_only_irrevocably_selected_paired_destination_gets_original_review(host_pair):
    host_pair.actions = [
        {'allowance': 3, 'provider_accounting': {'queue_wait_seconds': 2, 'requests': 1}},
        {'allowance': 3, 'response': response('selected', repaired=True),
         'provider_accounting': {'queue_wait_seconds': 4, 'requests': 2},
         'search_policy': {'algorithm': 'pi-gpe-v1', 'epoch_id': 'epoch-1'}},
    ]
    record = host_pair.run(llm_mode='llm', session_feedback=True)
    assert host_pair.reviews == ['generation-1']
    assert record['arms']['llm']['session_feedback']['status'] == 'complete'
    assert record['arms']['llm']['search_policy']['epoch_id'] == 'epoch-1'
    assert record['arms']['llm']['provider_accounting']['review_requests'] == 1
    assert record['llm_slot_wait_seconds'] == 6
    assert record['provider_accounting']['requests'] == 3
    assert record['provider_accounting']['review_requests'] == 1
    assert record['destination_arms'][0]['result']['session_feedback']['reason'] == 'original-session-unavailable'
    assert json.loads((host_pair.output / 'arms/llm/result.json').read_text()) == record['arms']['llm']
    assert json.loads((host_pair.output / 'arms/no-llm/result.json').read_text()) == record['arms']['no-llm']
    assert json.loads((host_pair.output / 'paired-result.json').read_text())['arms'] == record['arms']


def test_paired_fallback_never_reconstructs_retired_original_session(host_pair):
    host_pair.actions = [{'allowance': 3}, {'allowance': 3}]
    host_pair.selected_index = 0
    record = host_pair.run(llm_mode='llm', session_feedback=True)
    assert host_pair.reviews == []
    assert record['arms']['llm']['candidate']['name'] == 'llm-0'
    assert record['arms']['llm']['session_feedback'] == {
        'status': 'skipped', 'reason': 'original-session-unavailable'}


@pytest.mark.parametrize(('timeout', 'slot_wait', 'reserve'), [
    (3600, None, 3570), (3600, 300.0, 3570), (1000, None, 1000), (1000, 300.0, 1300),
])
def test_default_latest_reconciliation_preserves_second_arm_budget(host_pair, monkeypatch, timeout, slot_wait, reserve):
    host_pair.actions = [{'allowance': 512, 'reconcile_boundary': True}]
    host_pair.subject_deadline = 100.0 + 7200.0

    record = host_pair.run(limits=Limits(), llm_timeout=timeout,
                           llm_slots=None if slot_wait is None else 1)
    options = host_pair.coordinator_options[0]
    first = options['limits']
    factor = (7140 - reserve) / 7140
    assert first == replace(Limits(), collect=6300 * factor, search=6900 * factor)
    assert options['post_reconcile_reserve'] == reserve
    call = host_pair.calls[0]
    assert call['timeout'] == min(timeout, reserve)
    assert call['request']['deadline'] == min(7240, 7240 - reserve + timeout)
    assert record['llm_slot_wait_seconds'] == 0
    assert record['matched'] is True
    schedule = record['budget']['allocation']
    assert schedule['first_arm_work_until'] == 7140 - reserve
    assert schedule['second_arm_work_until'] == 7140
    assert schedule['requested_limits'] == asdict(Limits())
    assert schedule['first_arm_limits'] == asdict(first)
    assert json.loads((host_pair.output / 'paired-state.json').read_text())['schedule'] == schedule


@pytest.mark.parametrize(('timeout', 'slots', 'reserve'), [(2, None, 2), (2, 1, 3), (3600, None, 5)])
def test_short_config_preserves_proportional_phase_ceilings(host_pair, tmp_path, timeout, slots, reserve):
    limits = Limits(end=12, collect=3, search=9, drain=2, cleanup=2, max_evaluations=7)
    host_pair.actions = [{'allowance': 7, 'reconcile_boundary': True}]
    host_pair.subject_deadline = 112.0
    record = host_pair.run(limits=limits, llm_timeout=timeout, llm_slots=slots,
                           llm_slot_dir=tmp_path / 'slots')
    first = host_pair.coordinator_options[0]['limits']
    factor = (10 - reserve) / 10
    assert first.collect == pytest.approx(3 * factor)
    assert first.search == pytest.approx(9 * factor)
    assert (first.end, first.drain, first.cleanup, first.max_evaluations) == (12, 2, 2, 7)
    assert record['budget']['allocation']['post_reconcile_reserve'] == reserve
    assert record['budget']['allocation']['first_arm_factor'] == factor
    assert host_pair.calls[0]['timeout'] == pytest.approx(min(timeout, reserve))
    assert host_pair.calls[0]['request']['deadline'] <= 110
    assert record['matched'] is True


@pytest.mark.parametrize('cleanup', [10, 11])
def test_pair_rejects_configuration_without_useful_subject_time(host_pair, cleanup):
    with pytest.raises(ValueError, match='leave useful time before cleanup'):
        host_pair.run(limits=Limits(end=10, collect=3, search=9, cleanup=cleanup))
    assert host_pair.coordinator_options == []
    assert host_pair.calls == []


def test_resume_preserves_reserve_original_deadline_and_elapsed(host_pair):
    host_pair.actions = [{'allowance': 512, 'reconcile_boundary': True, 'interrupt': True}]
    host_pair.subject_deadline = 7300.0
    with pytest.raises(KeyboardInterrupt):
        host_pair.run(limits=Limits())
    state_path = host_pair.output / 'paired-state.json'
    before = json.loads(state_path.read_text())
    host_pair.clock.now += 2000
    record = host_pair.run(limits=Limits())
    after = json.loads(state_path.read_text())
    assert after['schedule'] == before['schedule'] == record['budget']['allocation']
    assert [options['post_reconcile_reserve'] for options in host_pair.coordinator_options] == [3570, 3570]
    assert [call['request']['deadline'] for call in host_pair.calls] == [7240, 7240]
    assert [call['timeout'] for call in host_pair.calls] == [3570, 1570]
    assert record['arms']['llm']['budget']['elapsed'] == pytest.approx(2000.1)
    assert record['budget']['llm_evaluations'] == 1
    assert record['matched'] is True


@pytest.mark.parametrize('remaining,timeout,slots,reserve', [
    (600., 3600., None, 297.5), (600., 1000., None, 297.5),
    (600., 100., None, 100.), (600., 2., 1, 61.5),
    (.06, 3600., None, .02975),
])
def test_dispatcher_window_applies_paired_reservation_once(
        schedule_window, remaining, timeout, slots, reserve):
    snapshot = schedule_window.paired_run(
        remaining_timeout=remaining, llm_timeout=timeout, llm_slots=slots)
    limits = snapshot['limits']
    usable = remaining - remaining / 120
    factor = (usable - reserve) / usable
    assert limits.end == remaining
    assert limits.collect == pytest.approx(remaining * 7 / 8 * factor)
    assert limits.search == pytest.approx(remaining * 23 / 24 * factor)
    assert limits.drain == limits.cleanup == pytest.approx(remaining / 120)
    assert snapshot['reserve'] == pytest.approx(reserve)
    assert snapshot['reconcile'] == pytest.approx(usable - reserve)
    schedule_window.clock.now = remaining / 3
    resumed = schedule_window.paired_run(
        remaining_timeout=7200, llm_timeout=timeout, llm_slots=slots)
    assert resumed['drain'] == pytest.approx(snapshot['drain'])
    assert {key: value for key, value in resumed.items() if key != 'drain'} == {
        key: value for key, value in snapshot.items() if key != 'drain'}


def test_paired_short_window_preserves_custom_ceilings_before_single_reservation(schedule_window):
    requested = Limits(collect=100, search=200, drain=2, cleanup=1)
    snapshot = schedule_window.paired_run(
        limits=requested, remaining_timeout=600, llm_timeout=1000)
    assert snapshot['limits'] == Limits(
        end=600, collect=50, search=100, drain=2, cleanup=1)
    assert snapshot['reserve'] == 299.5
    assert snapshot['reconcile'] == 299.5


def test_resume_rejects_changed_requested_phase_ceilings(host_pair):
    host_pair.actions = [{'allowance': 2}]
    first = host_pair.run()
    with pytest.raises(ValueError, match='budget configuration changed on resume'):
        host_pair.run(limits=Limits(end=100, collect=40, search=90, cleanup=10, max_evaluations=10))
    assert len(host_pair.calls) == 1
    assert json.loads((host_pair.output / 'paired-result.json').read_text())['arms'] == first['arms']


@pytest.mark.parametrize('interrupted', [False, True])
def test_historical_journal_without_schedule_keeps_original_limits(host_pair, interrupted):
    limits = Limits(end=100, collect=50, search=90, cleanup=10, max_evaluations=10)
    journal = host_pair.output / 'arms/no-llm/coordinator.sqlite3'
    journal.parent.mkdir(parents=True)
    with sqlite3.connect(journal) as db:
        db.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)')
        db.execute('INSERT INTO metadata VALUES (?, ?)', ('limits', json.dumps(asdict(limits))))
    host_pair.actions = [{'allowance': 2, 'interrupt': interrupted}]
    if interrupted:
        with pytest.raises(KeyboardInterrupt):
            host_pair.run()
    else:
        host_pair.run()
    state_path = host_pair.output / 'paired-state.json'
    state = json.loads(state_path.read_text())
    del state['schedule']
    state_path.write_text(json.dumps(state))
    host_pair.clock.now += 5
    record = host_pair.run()
    assert all(options['limits'] == limits for options in host_pair.coordinator_options)
    assert all(options['post_reconcile_reserve'] == 0 for options in host_pair.coordinator_options)
    assert record['budget']['allocation']['first_arm_factor'] == 1
    assert record['budget']['allocation']['post_reconcile_reserve'] == 0
    assert record['budget']['llm_evaluations'] == 1
    assert record['matched'] is True
    assert len(host_pair.calls) == (2 if interrupted else 1)


def test_many_actions_share_one_reserve_and_obey_original_hard_deadline(host_pair):
    host_pair.actions = [{'allowance': 32, 'seconds': 250} for _ in range(16)]
    host_pair.actions[0]['reconcile_boundary'] = True
    host_pair.actions[14]['run_until_deadline'] = True
    host_pair.subject_deadline = 7300.0
    record = host_pair.run(limits=Limits())
    assert len(host_pair.calls) == 15
    assert all(call['request']['deadline'] == 7240 for call in host_pair.calls)
    assert host_pair.calls[0]['timeout'] == 3570
    assert host_pair.calls[-1]['timeout'] == 70
    assert host_pair.clock.now == 7240
    assert record['destination_arms'][-1]['result']['reason'] == 'paired-subject-deadline'
    assert record['budget']['llm_evaluations'] == 15
    assert record['budget']['allocation']['post_reconcile_reserve'] == 3570


def test_earlier_root_selection_uses_its_exact_generation_epoch_pair(host_pair):
    host_pair.actions = [{'allowance': 3}, {'allowance': 3,
                         'response': {'status': 'partial', 'candidate': None}}]
    host_pair.selected_index = 0
    record = host_pair.run()
    assert len(record['destination_arms']) == 2
    assert record['generation_id'] == 'generation-0'
    assert record['final_epoch'] == 'epoch-0'
    assert record['arms']['llm']['candidate']['name'] == 'llm-0'
    assert record['scope_digest'] == 'scope-epoch-0'
    assert record['resident_id'] == 'resident-0'
    assert record['matched'] is True


@pytest.mark.parametrize(('field', 'value'), [('generation_id', 'other-generation'), ('final_epoch', 'other-epoch')])
def test_mismatched_saved_arm_never_claims_matched_scope(host_pair, field, value):
    host_pair.actions = [{'allowance': 3}]
    host_pair.run()
    state_path = host_pair.output / 'paired-state.json'
    state = json.loads(state_path.read_text())
    state['arms']['generation-0:epoch-0']['result'][field] = value
    state_path.write_text(json.dumps(state))
    record = host_pair.run()
    assert record['matched'] is False
    assert len(host_pair.calls) == 1
