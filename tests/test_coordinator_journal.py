"""Subject accounting and recovery using only SQLite and controlled clocks."""
from dataclasses import replace
import json
import sqlite3

import pytest

from taosc_llm.incremental import journal as module
from taosc_llm.incremental.journal import Journal, JournalError, Limits, schedule_limits


IDENTITY = {'generation_id': 'generation-a', 'subject': 'inert', 'policy': 1}
LIMITS = Limits(end=100, collect=60, search=80, max_evaluations=2)


class Clock:
    def __init__(self):
        self.monotonic = 1000.0
        self.wall = 10000.0

    def advance(self, seconds):
        self.monotonic += seconds
        self.wall += seconds

    def open(self, root, identity=IDENTITY, limits=LIMITS, **kwargs):
        return Journal(root, identity, limits, clock=lambda: self.monotonic,
                       wall_clock=lambda: self.wall, **kwargs)


@pytest.fixture
def clock(monkeypatch):
    monkeypatch.setattr(module, '_host_binding', lambda: {'host': 'test-host', 'boot': 'boot-a'})
    return Clock()


def test_resume_changes_scheduling_without_rebinding_execution(tmp_path, clock):
    from binradar.gpe_policy import resolve_execution_policy
    policy = resolve_execution_policy(None, environ={})
    identity = {'format': 'gpe-subject-v2', 'generation_id': 'same',
                'workers': 1, 'slice_seconds': 30, 'policy': {'first_cases': 32},
                'execution_policy': policy}
    root = tmp_path / 'subject'
    with clock.open(root, identity) as journal:
        journal.set('cursor', {'sequence': 7})
        assert journal.reserve('pending', kind='search', evaluations=1)
    changed = json.loads(json.dumps(identity))
    changed.update(workers=8, slice_seconds=60, policy={'first_cases': 8})
    changed['execution_policy']['origins']['case_timeout'] = 'option'
    with clock.open(root, changed) as resumed:
        assert resumed.get('cursor') == {'sequence': 7}
        assert resumed.budget()['evaluations'] == 1
        assert resumed.get('resume_configuration')['workers'] == 8
    changed['execution_policy'] = resolve_execution_policy(None, options={'case_timeout': 180}, environ={})
    with pytest.raises(JournalError, match='identity/generation'):
        clock.open(root, changed)


@pytest.mark.parametrize('shortened', [False, True])
def test_explicit_budget_extension_preserves_spent_and_downtime(tmp_path, clock, shortened):
    root = tmp_path / 'subject'
    with clock.open(root) as journal:
        if shortened:
            journal.tighten_remaining(40)
        assert journal.reserve('pending', kind='search', evaluations=1, search_seconds=5)
        clock.advance(20)
    clock.advance(90)
    extended = replace(LIMITS, end=200, collect=160, search=180)
    with clock.open(root, limits=extended, extend_budget=True) as resumed:
        assert resumed.elapsed() == 110
        assert resumed.budget()['evaluations'] == 1
        assert resumed.budget()['search_seconds'] == 5
        assert resumed.deadline('end') == (1140 if shortened else 1200)
        assert len([event for event in resumed.events() if event['event'] == 'budget-extended']) == 1
    with clock.open(root, limits=extended) as resumed:
        assert resumed.elapsed() == 110 and resumed.pending()[0]['id'] == 'pending'
    with clock.open(root, limits=extended) as resumed:
        resumed.complete({'status': 'partial', 'verified': False})
    with pytest.raises(JournalError, match='limits/configuration'):
        clock.open(root, limits=replace(extended, end=300), extend_budget=True)


def test_cached_journal_values_remain_detached_and_rollback_safe(tmp_path, clock):
    with clock.open(tmp_path / 'subject') as journal:
        journal.set('payload', {'ids': [1]})
        journal.budget()
        journal.deadlines
        statements = []
        journal._db.set_trace_callback(statements.append)
        for _ in range(20):
            journal.get('payload')['ids'].append(2)
            journal.budget()
            journal.deadlines
        assert journal.get('payload') == {'ids': [1]}
        assert not any(sql.startswith('SELECT') for sql in statements)
        with pytest.raises(RuntimeError, match='rollback'):
            with journal._transaction('failed'):
                journal._put('state', 'payload', {'ids': [9]})
                raise RuntimeError('rollback')
        assert journal.get('payload') == {'ids': [1]}


def test_paired_time_preserves_first_arm_allowance_not_subject_deadline(tmp_path, clock):
    with clock.open(tmp_path / 'subject') as journal:
        hard_end = journal.deadline('end')
        clock.advance(50)
        journal.set('paired_seconds', 40)
        assert journal.remaining('collect') == 50
        assert journal.remaining('search') == 50
        assert journal.deadline('end') == hard_end
        clock.advance(50)
        assert journal.remaining('end') == 0
        assert not journal.reserve('late', kind='search')


def test_restart_retains_interrupted_reservations_and_downtime(tmp_path, clock):
    root = tmp_path / 'subject'
    with pytest.raises(InterruptedError):
        with clock.open(root) as journal:
            assert journal.reserve('search-1', kind='search', evaluations=1,
                                   search_seconds=25, payload={'epoch': 'epoch-1'})
            clock.advance(10)
            raise InterruptedError('simulated interruption before work completion')
    clock.advance(30)
    with clock.open(root) as resumed:
        assert resumed.elapsed() == 40
        assert resumed.remaining('collect') == 20
        assert resumed.remaining('search') == 40
        assert resumed.deadlines == {'collect': 1060, 'search': 1080, 'end': 1100}
        assert resumed.deadline() == 1100
        assert resumed.budget()['evaluations'] == 1
        assert resumed.budget()['search_seconds'] == 25
        assert resumed.pending() == [{'id': 'search-1', 'kind': 'search', 'evaluations': 1,
                                      'search_seconds': 25, 'started': 0,
                                      'payload': {'epoch': 'epoch-1'}}]
        with pytest.raises(JournalError, match='already reserved'):
            resumed.reserve('search-1', kind='search', evaluations=1)
        resumed.finish('search-1', {'status': 'interrupted'}, search_seconds=10, interrupted=True)
        assert resumed.budget()['search_seconds'] == 25
        assert resumed.reserve('search-2', kind='search', evaluations=1, search_seconds=15)
        resumed.finish('search-2', {'status': 'done'}, search_seconds=20)
        assert resumed.budget()['search_seconds'] == 45
        assert resumed.budget()['evaluations'] == 2
        assert not resumed.reserve('search-3', kind='evaluation', evaluations=1)
        assert resumed.pending() == []
    clock.advance(1)
    with clock.open(root) as resumed:
        assert resumed.elapsed() == 41
        assert resumed.budget()['search_seconds'] == 45
        assert resumed.budget()['evaluations'] == 2
        with pytest.raises(JournalError, match='already reserved'):
            resumed.reserve('search-2', kind='search')


@pytest.mark.parametrize('interrupted,seconds,expected', [
    (False, 3, 3), (False, 0, 0), (True, 3, 20), (True, 25, 25),
    (False, None, 20), (True, None, 20),
])
def test_settlement_refunds_only_measured_completed_work(tmp_path, clock, interrupted, seconds, expected):
    root = tmp_path / 'subject'
    with clock.open(root) as journal:
        assert journal.reserve('operation', kind='search', evaluations=1, search_seconds=20)
    with clock.open(root) as resumed:
        assert resumed.budget()['search_seconds'] == 20
        resumed.finish('operation', search_seconds=seconds, interrupted=interrupted)
        assert resumed.budget()['search_seconds'] == expected
        assert resumed.budget()['evaluations'] == 1
    with clock.open(root) as resumed:
        assert resumed.budget()['search_seconds'] == expected
        assert resumed.budget()['evaluations'] == 1
        assert resumed.pending() == []


def test_search_reservation_is_distinct_from_evaluation_admissions(tmp_path, clock):
    with clock.open(tmp_path / 'subject') as journal:
        assert journal.reserve('operation-1', kind='search', search_seconds=50)
        assert journal.budget()['evaluations'] == 0
        assert not journal.reserve('operation-2', kind='search', search_seconds=31)
        assert len(journal.pending()) == 1
        journal.finish('operation-1', search_seconds=55)
        assert journal.budget()['search_seconds'] == 55
        with pytest.raises(JournalError, match='already finished'):
            journal.finish('operation-1')
        assert journal.reserve('operation-2', kind='search', search_seconds=25)
        journal.finish('operation-2', search_seconds=0)
        assert journal.reserve('operation-3', kind='search', search_seconds=25)
        assert journal.budget()['search_seconds'] == 80


@pytest.mark.parametrize('identity,limits,message', [
    ({**IDENTITY, 'generation_id': 'generation-b'}, LIMITS, 'identity/generation'),
    ({**IDENTITY, 'policy': 2}, LIMITS, 'identity/generation'),
    (IDENTITY, replace(LIMITS, max_evaluations=3), 'limits/configuration'),
    (IDENTITY, replace(LIMITS, collect=50), 'limits/configuration'),
])
def test_resume_rejects_incompatible_identity_or_configuration(tmp_path, clock, identity, limits, message):
    root = tmp_path / 'subject'
    with clock.open(root) as journal:
        journal.set('cursor', {'committed': 2})
    with pytest.raises(JournalError, match=message):
        clock.open(root, identity, limits)
    with clock.open(root) as journal:
        assert journal.get('cursor') == {'committed': 2}


def test_completed_resume_returns_frozen_detached_final_result(tmp_path, clock):
    root = tmp_path / 'subject'
    result = {'status': 'partial', 'epoch': 'epoch-1', 'cases': ['case-1'],
              'verified': False, 'independent_verification': 'not_run'}
    with clock.open(root) as journal:
        journal.transition_epoch('epoch-1', detail={'cases': ['case-1']})
        journal.complete_epoch('epoch-1', archive={'checkpoint': 'report-1'})
        clock.advance(11)
        assert journal.complete(result) == result
    clock.advance(1000)
    with clock.open(root) as resumed:
        assert resumed.completed
        assert resumed.elapsed() == 11
        assert resumed.final_result == result
        detached = resumed.final_result
        detached['cases'].append('late-case')
        assert resumed.final_result == result
        events = resumed.events()
        assert resumed.complete(result) == result
        assert resumed.tighten_remaining(0) == LIMITS
        for mutate in (lambda: resumed.set('cursor', {'committed': 9}),
                       lambda: resumed.append('late-cleanup'),
                       lambda: resumed.transition_epoch('epoch-2'),
                       lambda: resumed.complete_epoch('epoch-1'),
                       lambda: resumed.reserve('new', kind='search'),
                       lambda: resumed.finish('absent'),
                       lambda: resumed.record_process('resident', {'pid': 2}),
                       lambda: resumed.update_process('resident', {'status': 'stopped'}),
                       lambda: resumed.complete({**result, 'cases': ['case-1', 'late-case']})):
            with pytest.raises(JournalError, match='immutable'):
                mutate()
        assert resumed.events() == events and resumed.final_result == result
    with clock.open(root) as resumed:
        assert resumed.events() == events and resumed.final_result == result
    with pytest.raises(JournalError, match='identity/generation'):
        clock.open(root, {**IDENTITY, 'corpus': 'larger-corpus'})


@pytest.mark.parametrize('changes', [
    {'collect': 81}, {'search': 100}, {'end': 0}, {'collect': -1},
    {'search': float('inf')}, {'drain': float('nan')}, {'cleanup': -1},
    {'max_evaluations': -1}, {'max_evaluations': True}, {'end': True},
])
def test_invalid_deadline_layout_or_limits(changes):
    with pytest.raises(ValueError):
        replace(LIMITS, **changes)


def test_collection_search_and_end_boundaries_do_not_reset(tmp_path, clock):
    root = tmp_path / 'subject'
    # Drain may overlap the search period; it need not fit in the final tail.
    assert LIMITS.drain + LIMITS.cleanup > LIMITS.end - LIMITS.search
    with clock.open(root) as journal:
        clock.advance(60)
        assert not journal.reserve('producer', kind='producer')
        assert journal.reserve('evaluation', kind='evaluation', evaluations=1)
        clock.advance(20)
        assert not journal.reserve('late-evaluation', kind='evaluation', evaluations=1)
        assert journal.remaining('search') == 0
        assert journal.remaining() == 20
    clock.advance(21)
    with clock.open(root) as journal:
        assert journal.elapsed() == 101
        assert journal.remaining() == 0
        assert journal.deadline('end') == 1100


def test_active_writer_blocks_open_and_overwrite_without_deleting_files(tmp_path, clock):
    root = tmp_path / 'subject'
    with clock.open(root) as journal:
        journal.set('retained', True)
        for overwrite in (False, True):
            with pytest.raises(JournalError, match='active writer'):
                clock.open(root, overwrite=overwrite)
        assert journal.get('retained') is True
        journal.set('still-writable', True)
    with clock.open(root) as resumed:
        assert resumed.get('still-writable') is True


def test_overwrite_replaces_only_owned_database(tmp_path, clock):
    root = tmp_path / 'subject'
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'input').write_text('original')
    with clock.open(root, protected_paths=(source,)) as journal:
        journal.reserve('old-work', kind='search', evaluations=1)
        journal.complete({'status': 'old'})
    unrelated = root / 'unrelated'
    unrelated.mkdir()
    (unrelated / 'keep').write_text('keep')
    (root / 'archive.sqlite3').write_bytes(b'unrelated archive')
    clock.advance(10)
    with clock.open(root, {**IDENTITY, 'generation_id': 'generation-b'}, overwrite=True,
                    protected_paths=(source,)) as fresh:
        assert fresh.elapsed() == 0
        assert fresh.pending() == []
        assert fresh.budget()['evaluations'] == 0
        assert not fresh.completed
    assert (unrelated / 'keep').read_text() == 'keep'
    assert (root / 'archive.sqlite3').read_bytes() == b'unrelated archive'
    assert (source / 'input').read_text() == 'original'


@pytest.mark.parametrize('relation', ['same', 'source-parent', 'source-child'])
@pytest.mark.parametrize('overwrite', [False, True])
def test_source_overlap_rejected_before_creating_or_erasing_anything(tmp_path, clock, relation, overwrite):
    source = tmp_path / 'inputs'
    source.mkdir()
    marker = source / 'original'
    marker.write_text('untouched')
    root = {'same': source, 'source-parent': source / 'output', 'source-child': tmp_path}[relation]
    with pytest.raises(JournalError, match='overlaps'):
        clock.open(root, overwrite=overwrite, protected_paths=(source,))
    assert marker.read_text() == 'untouched'
    assert not (root / 'coordinator.sqlite3').exists()
    assert not (root / 'coordinator.lock').exists()


def test_atomic_checkpoint_rolls_back_state_event_and_clock(tmp_path, clock):
    root = tmp_path / 'subject'
    with clock.open(root) as journal:
        journal.checkpoint({'cursor': {'seq': 1}, 'archive': {'report': 'old'}},
                           event='scope-checkpoint', detail={'epoch': 'epoch-1'})
        before = journal.events()
        clock.advance(2)
        with pytest.raises(ValueError):
            journal.checkpoint({'cursor': {'seq': 2}, 'archive': {'score': float('nan')}},
                               event='scope-checkpoint')
        assert journal.get('cursor') == {'seq': 1}
        assert journal.get('archive') == {'report': 'old'}
        assert journal.events() == before
        journal.checkpoint({'cursor': {'seq': 2}, 'archive': {'report': 'new'}},
                           event='scope-checkpoint', detail={'epoch': 'epoch-2'})
    with clock.open(root) as resumed:
        assert resumed.get('cursor') == {'seq': 2}
        assert resumed.get('archive') == {'report': 'new'}
        events = [entry for entry in resumed.events() if entry['event'] == 'scope-checkpoint']
        assert [entry['detail']['epoch'] for entry in events] == ['epoch-1', 'epoch-2']


def test_epoch_completion_and_archive_pointer_are_atomic(tmp_path, clock, monkeypatch):
    root = tmp_path / 'subject'
    with clock.open(root) as journal:
        journal.transition_epoch('epoch-1', archive={'checkpoint': 'draft-1'},
                                 detail={'ordered_ids': ['a', 'b'], 'watermark': 2})
        with monkeypatch.context() as patch:
            def fail_event(*args):
                raise OSError('simulated checkpoint storage failure')
            patch.setattr(journal, '_event', fail_event)
            with pytest.raises(OSError):
                journal.complete_epoch('epoch-1', archive={'checkpoint': 'complete-1'})
        assert journal.last_completed_epoch is None
        journal.complete_epoch('epoch-1', archive={'checkpoint': 'complete-1'})
        journal.transition_epoch('epoch-2', detail={'ordered_ids': ['a', 'b', 'c'], 'watermark': 3})
        assert journal.current_epoch == 'epoch-2'
        assert journal.last_completed_epoch == 'epoch-1'
        journal.complete_epoch('epoch-1')
        assert journal.last_completed_epoch == 'epoch-1'
        with pytest.raises(JournalError, match='admitted epoch'):
            journal.complete_epoch('never-admitted')
    with clock.open(root) as resumed:
        assert resumed.current_epoch == 'epoch-2'
        assert resumed.last_completed_epoch == 'epoch-1'
    with sqlite3.connect(root / 'coordinator.sqlite3') as db:
        rows = db.execute('SELECT id,parent,archive,detail FROM epochs ORDER BY rowid').fetchall()
        assert rows[1][1] == 'epoch-1'
        assert json.loads(rows[0][2]) == {'checkpoint': 'complete-1'}
        assert json.loads(rows[0][3])['ordered_ids'] == ['a', 'b']
        assert db.execute('PRAGMA journal_mode').fetchone()[0] == 'wal'


@pytest.mark.parametrize('completion_order', [('epoch-1', 'epoch-2'), ('epoch-2', 'epoch-1')])
def test_historical_epoch_completion_never_regresses_latest_checkpoint(tmp_path, clock, completion_order):
    root = tmp_path / 'subject'
    with clock.open(root) as journal:
        journal.transition_epoch('epoch-1', detail={'ordered_ids': ['a']})
        journal.transition_epoch('epoch-2', detail={'ordered_ids': ['a', 'b']})
        journal.complete_epoch(completion_order[0], archive={'checkpoint': completion_order[0]})
        assert journal.current_epoch == 'epoch-2'
        assert journal.last_completed_epoch == completion_order[0]
        clock.advance(1)
        journal.complete_epoch(completion_order[1], archive={'checkpoint': completion_order[1]})
        assert journal.current_epoch == 'epoch-2'
        assert journal.last_completed_epoch == 'epoch-2'
        before = journal.events()
        journal.complete_epoch('epoch-1', archive={'checkpoint': 'must-not-replace-completed'})
        assert journal.events() == before
        assert journal.last_completed_epoch == 'epoch-2'
    with clock.open(root) as resumed:
        resumed.complete_epoch('epoch-1')
        assert resumed.current_epoch == 'epoch-2'
        assert resumed.last_completed_epoch == 'epoch-2'
    with sqlite3.connect(root / 'coordinator.sqlite3') as db:
        rows = db.execute('SELECT id,archive FROM epochs ORDER BY rowid').fetchall()
        assert [(epoch_id, json.loads(archive)) for epoch_id, archive in rows] == [
            ('epoch-1', {'checkpoint': 'epoch-1'}), ('epoch-2', {'checkpoint': 'epoch-2'})]


def test_reconciliation_after_search_uses_subject_end_and_separate_seconds(tmp_path, clock):
    root = tmp_path / 'subject'
    with clock.open(root) as journal:
        assert journal.reserve('search', kind='search', evaluations=2, search_seconds=80)
        journal.finish('search')
        clock.advance(80)
        assert not journal.reserve('late-search', kind='search')
        assert journal.reserve('final-1', kind='reconcile', evaluations=0, search_seconds=0)
        clock.advance(5)
        journal.finish('final-1', {'status': 'partial'}, search_seconds=5)
        assert journal.budget()['search_seconds'] == 80
        assert journal.budget()['reconcile_seconds'] == 5
        assert journal.budget()['evaluations'] == 2
        assert journal.reserve('final-2', kind='reconcile', search_seconds=2)
    clock.advance(1)
    with clock.open(root) as resumed:
        assert resumed.elapsed() == 86
        assert resumed.budget()['reconcile_seconds'] == 7
        assert resumed.pending()[0]['id'] == 'final-2'
        resumed.finish('final-2', search_seconds=3)
        assert resumed.budget()['reconcile_seconds'] == 8
        assert resumed.budget()['search_seconds'] == 80
        clock.advance(14)
        assert resumed.remaining('end') == 0
        assert not resumed.reserve('too-late', kind='reconcile')


def test_owned_process_binding_cannot_rebind_resident_after_resume(tmp_path, clock):
    root = tmp_path / 'subject'
    binding = {'pid': 123, 'start_time': 45, 'resident_id': 'resident-a', 'owned': True}
    with clock.open(root) as journal:
        journal.record_process('resident-a', binding)
        journal.update_process('resident-a', {'status': 'running'})
    with clock.open(root) as resumed:
        resumed.record_process('resident-a', binding)
        with pytest.raises(JournalError, match='new ownership binding'):
            resumed.record_process('resident-a', {**binding, 'pid': 124})
        assert resumed.processes() == [{'id': 'resident-a', 'binding': binding,
                                       'state': {'status': 'running'}}]
        resumed.update_process('resident-a', {'status': 'lost'})
        with pytest.raises(JournalError, match='no owned binding'):
            resumed.update_process('unowned', {'status': 'stopped'})


@pytest.mark.parametrize('host', [
    {'host': 'test-host', 'boot': 'boot-b'},
    {'host': 'test-host', 'boot': None},
    {'host': 'other-host', 'boot': 'boot-a'},
])
def test_reboot_uses_elapsed_checkpoint_plus_wall_downtime(tmp_path, clock, monkeypatch, host):
    root = tmp_path / 'subject'
    with clock.open(root) as journal:
        journal.transition_epoch('epoch-1')
        assert journal.reserve('interrupted', kind='search', evaluations=1, search_seconds=25,
                               payload={'epoch': 'epoch-1'})
        clock.advance(10)
    clock.advance(30)
    clock.monotonic = 2
    monkeypatch.setattr(module, '_host_binding', lambda: host)
    with clock.open(root) as resumed:
        assert resumed.elapsed() == 40
        assert resumed.remaining() == 60
        assert resumed.deadline() == 62
        assert resumed.current_epoch == 'epoch-1'
        assert resumed.last_completed_epoch is None
        assert resumed.budget()['evaluations'] == 1
        assert resumed.budget()['search_seconds'] == 25
        assert resumed.pending()[0]['id'] == 'interrupted'
        resumed.finish('interrupted', {'status': 'interrupted'}, search_seconds=5, interrupted=True)
        assert resumed.pending() == []
        assert resumed.last_completed_epoch is None
        assert resumed.budget()['search_seconds'] == 25
        with pytest.raises(JournalError, match='already reserved'):
            resumed.reserve('interrupted', kind='search')


@pytest.mark.parametrize('wall_delta', [-100, 100])
def test_same_boot_resume_uses_monotonic_despite_wall_adjustments(tmp_path, clock, wall_delta):
    root = tmp_path / 'subject'
    with clock.open(root) as journal:
        journal.reserve('pending', kind='search', evaluations=1, search_seconds=20)
        clock.advance(5)
    clock.monotonic += 10
    clock.wall += wall_delta
    with clock.open(root) as resumed:
        assert resumed.elapsed() == 15
        assert resumed.deadlines == {'collect': 1060, 'search': 1080, 'end': 1100}
        assert resumed.budget()['search_seconds'] == 20
        assert resumed.budget()['evaluations'] == 1


def test_resume_rejects_monotonic_regression(tmp_path, clock):
    root = tmp_path / 'subject'
    with clock.open(root):
        clock.advance(5)
    clock.monotonic -= 1
    with pytest.raises(JournalError, match='monotonic clock regression'):
        clock.open(root)


@pytest.mark.parametrize('wall_delta', [-100, 100])
def test_in_process_wall_adjustment_preserves_deadlines_and_budgets(tmp_path, clock, wall_delta):
    with clock.open(tmp_path / 'subject') as journal:
        clock.advance(10)
        clock.wall += wall_delta
        assert journal.reserve('adjusted-time', kind='search', evaluations=1, search_seconds=20)
        assert journal.elapsed() == 10
        assert journal.deadline() == 1100
        clock.advance(3)
        clock.wall -= 2 * wall_delta
        journal.finish('adjusted-time', search_seconds=3)
        assert journal.budget()['elapsed'] == 13
        assert journal.budget()['search_seconds'] == 3
        assert journal.budget()['evaluations'] == 1


@pytest.mark.parametrize('boot', ['boot-b', None])
def test_different_boot_rejects_negative_wall_downtime(tmp_path, clock, monkeypatch, boot):
    root = tmp_path / 'subject'
    with clock.open(root):
        clock.advance(5)
    clock.wall -= 1
    monkeypatch.setattr(module, '_host_binding', lambda: {'host': 'test-host', 'boot': boot})
    with pytest.raises(JournalError, match='wall clock moved backwards'):
        clock.open(root)


@pytest.mark.parametrize('monotonic_delta,wall_delta', [(-1, -1), (-1, 1)])
@pytest.mark.parametrize('operation', ['reserve', 'finish', 'complete', 'observe'])
def test_observed_clock_regression_cannot_refund_or_complete_work(
        tmp_path, clock, monotonic_delta, wall_delta, operation):
    root = tmp_path / 'subject'
    with clock.open(root) as journal:
        clock.advance(20)
        assert journal.reserve('pending', kind='search', evaluations=1, search_seconds=5)
        # An observation need not write a checkpoint to establish progression.
        clock.advance(2)
        assert journal.elapsed() == 22
        clock.monotonic += monotonic_delta
        clock.wall += wall_delta
        with pytest.raises(JournalError, match='monotonic clock regression'):
            if operation == 'reserve':
                journal.reserve('later', kind='evaluation', evaluations=1)
            elif operation == 'finish':
                journal.finish('pending', search_seconds=10)
            elif operation == 'complete':
                journal.complete({'status': 'partial'})
            else:
                journal.elapsed()
        clock.monotonic -= monotonic_delta
        clock.wall -= wall_delta
        assert not journal.completed
        assert [work['id'] for work in journal.pending()] == ['pending']
        assert journal.budget()['evaluations'] == 1
        assert journal.budget()['search_seconds'] == 5
    with clock.open(root) as resumed:
        assert resumed.elapsed() == 22
        assert resumed.budget()['evaluations'] == 1


@pytest.mark.parametrize('settled_seconds', [3, 15])
def test_failed_reservation_and_finish_do_not_spend_or_retire_work(tmp_path, clock, monkeypatch,
                                                                  settled_seconds):
    root = tmp_path / 'subject'
    with clock.open(root) as journal:
        before = journal.events()
        with monkeypatch.context() as patch:
            def fail_event(*args):
                raise OSError('simulated accounting storage failure')
            patch.setattr(journal, '_event', fail_event)
            with pytest.raises(OSError):
                journal.reserve('retry', kind='search', evaluations=1, search_seconds=10)
        assert journal.pending() == []
        assert journal.budget()['evaluations'] == 0
        assert journal.budget()['search_seconds'] == 0
        assert journal.events() == before
        assert journal.reserve('retry', kind='search', evaluations=1, search_seconds=10)
        before = journal.events()
        with monkeypatch.context() as patch:
            patch.setattr(journal, '_event', fail_event)
            with pytest.raises(OSError):
                journal.finish('retry', {'status': 'done'}, search_seconds=settled_seconds)
        assert journal.events() == before
        assert journal.budget()['search_seconds'] == 10
    with clock.open(root) as resumed:
        assert [work['id'] for work in resumed.pending()] == ['retry']
        resumed.finish('retry', {'status': 'done'}, search_seconds=settled_seconds)
        assert resumed.pending() == []
        assert resumed.budget()['evaluations'] == 1
        assert resumed.budget()['search_seconds'] == settled_seconds


def test_missing_epoch_parent_is_recoverable_without_partial_transition(tmp_path, clock):
    with clock.open(tmp_path / 'subject') as journal:
        journal.transition_epoch('epoch-1')
        before = journal.events()
        with pytest.raises(JournalError, match='parent epoch'):
            journal.transition_epoch('epoch-2', parent='not-admitted')
        assert journal.current_epoch == 'epoch-1'
        assert journal.last_completed_epoch is None
        assert journal.events() == before
        journal.transition_epoch('epoch-2', parent='epoch-1')
        assert journal.current_epoch == 'epoch-2'


@pytest.mark.parametrize('end,collect,search,reserve', [
    (600, 525, 575, 5), (7200, 6300, 6900, 60), (60, 52.5, 57.5, .5),
])
def test_scaled_schedule_leaves_collection_search_and_cleanup_time(end, collect, search, reserve):
    limits = schedule_limits(end)
    assert limits.collect == collect and limits.search == search
    assert limits.drain == limits.cleanup == reserve
    assert limits.search + limits.cleanup < limits.end


@pytest.mark.parametrize('options', [
    {'end': 0}, {'end': float('inf')}, {'end': 600, 'cleanup': 600},
    {'end': 600, 'search': 599, 'cleanup': 5}, {'end': 600, 'collect': 580, 'search': 575},
    {'end': 600, 'drain': 0}, {'end': 600, 'cleanup': 0},
])
def test_explicit_schedule_must_leave_real_cleanup(options):
    with pytest.raises(ValueError):
        schedule_limits(**options)


def test_remaining_budget_tightens_without_changing_requested_schedule(tmp_path, clock):
    root = tmp_path / 'subject'
    with clock.open(root) as journal:
        clock.advance(10)
        journal.tighten_remaining(30)
        assert journal.deadline('end') == 1040
        assert journal.limits == LIMITS
        assert journal.reserve('already-admitted', kind='search', evaluations=1, search_seconds=5)
    clock.advance(10)
    with clock.open(root) as resumed:
        assert resumed.elapsed() == 20
        resumed.tighten_remaining(80)
        assert resumed.deadline('end') == 1040
        assert resumed.remaining('end') == 20
        assert resumed.limits == LIMITS
        assert resumed.budget()['evaluations'] == 1
        clock.advance(21)
        assert resumed.remaining('end') == 0
        assert not resumed.reserve('late-final', kind='reconcile')


def test_expired_remaining_budget_never_admits_an_unrun_check(tmp_path, clock):
    with clock.open(tmp_path / 'subject') as journal:
        journal.tighten_remaining(0)
        assert journal.remaining('end') == 0
        assert not journal.reserve('late-search', kind='search')
        assert not journal.reserve('late-final', kind='reconcile')
        assert journal.budget()['evaluations'] == 0


@pytest.mark.parametrize('remaining', [600., 60., .06])
def test_dispatcher_window_scales_all_default_phases_and_survives_resume(tmp_path, clock, remaining):
    root = tmp_path / 'short-window'
    requested = Limits()
    expected = schedule_limits(remaining)
    with clock.open(root, limits=requested) as journal:
        assert journal.tighten_remaining(remaining) == expected
        assert journal.limits == requested
        assert journal.remaining('collect') == expected.collect
        assert journal.remaining('search') == expected.search
        assert journal.deadline('end') == 1000 + remaining
        assert not journal.reserve('oversized', kind='search', search_seconds=expected.search + 1)
        assert journal.reserve('within-window', kind='search', search_seconds=expected.search)
    clock.advance(remaining / 2)
    with clock.open(root, limits=requested) as resumed:
        assert resumed.tighten_remaining(7200) == expected
        assert resumed.tighten_remaining(None) == expected
        assert resumed.deadline('end') == 1000 + remaining
        assert resumed.remaining('end') == pytest.approx(remaining / 2)
        assert resumed.remaining('search') == pytest.approx(expected.search - remaining / 2)


def test_shorter_window_treats_custom_phase_arguments_as_ceilings(tmp_path, clock):
    requested = Limits(collect=100, search=200, drain=2, cleanup=1)
    with clock.open(tmp_path / 'ceilings', limits=requested) as journal:
        assert journal.tighten_remaining(600) == replace(requested, end=600)
        assert journal.limits == requested


def test_full_window_preserves_explicit_phase_configuration(tmp_path, clock):
    with clock.open(tmp_path / 'full-window', limits=LIMITS) as journal:
        assert journal.tighten_remaining(None) == LIMITS
        assert journal.tighten_remaining(100) == LIMITS
        assert journal.get('effective_limits') is None


def test_allocated_child_tightens_absolute_offsets_without_reapplying_phase_gaps(tmp_path, clock):
    requested = Limits(end=600, collect=125, search=175, drain=5, cleanup=5)
    root = tmp_path / 'allocated-child'
    with clock.open(root, limits=requested) as journal:
        effective = journal.tighten_remaining(500, rescale=False)
        assert effective == replace(requested, end=500)
        assert journal.remaining('collect') == 125
        assert journal.remaining('search') == 175
    clock.advance(100)
    with clock.open(root, limits=requested) as resumed:
        assert resumed.tighten_remaining(400, rescale=False) == effective
        assert resumed.remaining('collect') == 25
        assert resumed.remaining('search') == 75
        assert resumed.remaining('end') == 400
