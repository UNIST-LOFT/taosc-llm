"""Compact, synthetic archive facts; no native execution or capture fixtures."""
from dataclasses import replace
import hashlib
import json

import pytest

from taosc_llm.incremental.archive import Archive
from taosc_llm.incremental.model import Candidate, Report, Row


def candidate(name, origin='manual', statement=None):
    descriptor = name.encode()
    identity = hashlib.sha256(json.dumps(['context', descriptor.hex()]).encode()).hexdigest()
    return Candidate(identity, statement or f'if ({name}) goto error_handling;', descriptor, origin)


def row(identity, outcome='normal', *, domain='system', scope='target', hits=1,
        fired=True, regression=None, trapped=False, reason=None):
    return Row(identity, domain, scope, outcome, hits, fired, trapped, regression,
               reason, f'identity:{domain}:{identity}', f'evidence:{domain}:{identity}')


def report(name, rows, *, origin='manual', epoch='epoch-1', mode='host',
           evaluation_id=None, accepted=False, exclusions=(), statement=None):
    value = candidate(name, origin, statement)
    return Report(value, 'generation', 'context', epoch, f'scope:{epoch}',
                  evaluation_id or f'{epoch}:{mode}:{name}', mode, tuple(rows), tuple(exclusions),
                  False, None, {'accepted': accepted, 'stop_guard': False, 'repairs': int(accepted),
                               'normal_controls': 0, 'gaps': 0, 'rejections': 0},
                  {'system': 'native-proxy-not-exact-fault-equivalence'})


@pytest.fixture
def archive(tmp_path):
    with Archive(tmp_path / 'archive', 'generation', 'context') as value:
        value.begin_epoch('epoch-1', 'scope:epoch-1')
        yield value


def test_disjoint_outcomes_cannot_improve(archive):
    first = report('first', [row('a', 'target')])
    archive.record(first)
    archive.record(report('unrelated', [row('b')]))
    assert archive.incumbent.candidate.id == first.candidate.id


def test_missing_outcomes_cannot_manufacture_improvement(archive):
    first = report('first', [row('a'), row('b', 'target')])
    archive.record(first)
    archive.record(report('lost-b', [row('a', 'target'), row('b', None, hits=None, fired=False)]))
    assert archive.incumbent.candidate.id == first.candidate.id


def test_partial_shared_support_can_demonstrate_improvement(archive):
    archive.record(report('first', [row('a', 'target'), row('b', 'target')]))
    improved = report('improved', [row('a'), row('b', None, hits=None, fired=False),
                                   row('c', None, hits=None, fired=False)])
    archive.record(improved)
    assert archive.incumbent.candidate.id == improved.candidate.id
    assert archive.incumbent.rows == improved.rows


def test_target_rejection_precedes_comparable_branch_regression(archive):
    archive.record(report('first', [row('target', 'target'),
                                    row('control', scope='normal', fired=False, regression=False)]))
    improved = report('improved', [row('target', 'other-crash'),
                                   row('control', scope='normal', regression=True)])
    archive.record(improved)
    assert archive.incumbent.candidate.id == improved.candidate.id
    assert archive.fixed_rejected(improved.candidate.id)
    assert not archive.rejected(improved.candidate.id)


def test_regressions_compare_only_shared_non_none_support(archive):
    first = report('first', [row('target'), row('a', regression=True),
                             row('b', regression=False)])
    archive.record(first)
    # Losing comparable support for a does not remove its incumbent regression.
    archive.record(report('missing', [row('target'), row('a', regression=None),
                                      row('b', regression=False)]))
    assert archive.incumbent.candidate.id == first.candidate.id
    improved = report('improved', [row('target'), row('a', regression=False),
                                   row('b', regression=None)])
    archive.record(improved)
    assert archive.incumbent.candidate.id == improved.candidate.id


def test_ties_keep_incumbent_without_expression_cost_tiebreak(archive):
    first = report('long', [row('target')], statement='if (rax == 0 || rbx == 0) goto error_handling;')
    shorter = report('short', [row('target')], statement='if (true) goto error_handling;')
    archive.record(first)
    archive.record(shorter)
    assert archive.incumbent.statement == first.statement
    assert {item.id for item in archive.shortlist()} == {first.candidate.id, shorter.candidate.id}


def test_domains_do_not_create_false_shared_support(archive):
    first = report('first', [row('same-id', 'target', domain='system')])
    archive.record(first)
    archive.record(report('function-only', [row('same-id', domain='function')]))
    assert archive.incumbent.candidate.id == first.candidate.id
    improved = report('both', [row('same-id', domain='system'),
                               row('same-id', 'target', domain='function')])
    archive.record(improved)
    assert archive.incumbent.candidate.id == improved.candidate.id
    assert len(archive.incumbent.rows) == 2


def test_offline_and_all_unavailable_reports_cannot_promote(archive):
    archive.record(report('offline-positive', [row('target')], mode='offline'))
    archive.record(report('empty', []))
    archive.record(report('gap', [row('target', None, hits=None, fired=False)]))
    assert archive.incumbent is None
    assert archive.evaluations == 2
    observed = report('observed-activity', [row('target', None, hits=0, fired=False)])
    archive.record(observed)
    assert archive.incumbent is None
    assert {candidate.id for candidate in archive.shortlist()} == {
        candidate(name).id for name in ('empty', 'gap', 'observed-activity')}


def test_offline_checks_remain_diagnostics_not_host_origins(archive):
    draft = report('draft', [row('x')], mode='offline', origin='llm')
    archive.record(draft)
    assert archive.shortlist() == () and archive.origins(draft.candidate.id) == ()
    host = report('draft', [row('x')], origin='manual')
    archive.record(host)
    archive.record(draft)
    assert archive.shortlist() == (host.candidate,)
    assert archive.host_origins(host.candidate.id, host.evaluation_id) == ('manual',)
    assert archive.host_origins(host.candidate.id, draft.evaluation_id) == ()
    assert archive.incumbent.candidate.origin == 'manual'


@pytest.mark.parametrize('outcome', ['normal', 'target'])
def test_same_candidate_refreshes_unknown_before_comparing_contenders(archive, outcome):
    partial = report('first', [row('a'), row('b', None, hits=None, fired=False)])
    archive.record(partial)
    contender = report('second', [row('a'), row('b')])
    archive.record(contender)
    assert archive.incumbent.evaluation_id == partial.evaluation_id
    resolved = report('first', [row('a'), row('b', outcome)], evaluation_id='resolved')
    archive.record(resolved)
    expected = resolved if outcome == 'normal' else contender
    assert archive.incumbent.evaluation_id == expected.evaluation_id
    assert archive.incumbent.rows == expected.rows
    archive.record(replace(partial, evaluation_id='later-gap'))
    assert archive.incumbent.evaluation_id == expected.evaluation_id
    assert len(archive.reports()) == 4


def test_new_known_rejection_survives_later_missing_case(archive):
    rows = [row('a'), row('b', None, hits=None, fired=False)]
    archive.record(report('same', rows))
    resolved = report('same', [row('a'), row('b', 'target')], evaluation_id='with-rejection')
    archive.record(resolved)
    archive.record(report('same', rows, evaluation_id='unavailable-again'))
    assert archive.incumbent.evaluation_id == 'with-rejection'
    assert archive.incumbent.rows[1].outcome == 'target'
    assert 'b' in archive.counterexamples


def test_epoch_transition_requires_rechecks_not_stale_scores(archive):
    old = report('old-best', [row('a')])
    archive.record(old)
    archive.begin_epoch('epoch-2', 'scope:epoch-2')
    assert archive.incumbent is None
    assert old.candidate.id in {item.id for item in archive.shortlist()}
    expanded = report('expanded-first', [row('a', 'target'), row('b', 'target')], epoch='epoch-2')
    archive.record(expanded)
    # Old positive aggregates, including newly delivered old reports, cannot win.
    archive.record(report('late-old', [row('a')]))
    assert archive.incumbent.evaluation_id == expanded.evaluation_id
    rechecked = report('old-best', [row('a'), row('b', None, hits=None, fired=False)], epoch='epoch-2')
    archive.record(rechecked)
    assert archive.incumbent.evaluation_id == rechecked.evaluation_id
    assert archive.evaluations == 4
    with pytest.raises(ValueError, match='scope'):
        archive.begin_epoch('epoch-2', 'different-scope')
    with pytest.raises(ValueError, match='scope'):
        archive.record(replace(rechecked, scope_digest='wrong-scope'))


@pytest.mark.parametrize('late_row', [
    row('normal', None, scope='normal', fired=True, hits=1),
    row('required', 'target'),
    row('required', 'other-crash'),
    row('required', 'normal', fired=False),
])
def test_late_fixed_rejection_survives_gaps_epochs_and_reopen(tmp_path, late_row):
    root = tmp_path / 'archive'
    accepted = report('fixed', [row('target')], origin='fixed', accepted=True)
    with Archive(root, 'generation', 'context') as value:
        value.begin_epoch('epoch-1', 'scope:epoch-1')
        value.record(accepted)
        assert value.incumbent.candidate.origin == 'fixed'
        value.record(report('fixed', [late_row], origin='fixed', mode='offline'))
        assert value.incumbent is None
        assert value.fixed_rejected(accepted.candidate.id)
        assert not value.rejected(accepted.candidate.id)
        assert not value.shortlist()
        value.begin_epoch('epoch-2', 'scope:epoch-2')
        value.record(report('fixed', [row('target', None, hits=None, fired=False)],
                            origin='fixed', epoch='epoch-2', evaluation_id='initial-gap'))
        value.record(report('fixed', [row('target')], origin='fixed', epoch='epoch-2',
                            accepted=True, evaluation_id='later-clean'))
        assert value.incumbent is None
    with Archive(root, 'generation', 'context') as value:
        assert value.fixed_rejected(accepted.candidate.id)
        assert value.incumbent is None
        assert all(not item.qualification['accepted'] for item in value.reports())
        # Failure of a fixed guard policy is not a synthesis/manual trap veto.
        manual = report('fixed', [row('target')], origin='manual', epoch='epoch-2',
                        evaluation_id='later-clean')
        value.record(manual)
        assert value.incumbent.candidate.origin == 'manual'
        assert not value.rejected(manual.candidate.id)


def test_unavailable_fixed_draft_does_not_erase_unrefuted_recheck(archive):
    accepted = report('fixed', [row('target')], origin='fixed', accepted=True)
    archive.record(accepted)
    archive.begin_epoch('epoch-2', 'scope:epoch-2')
    archive.record(report('fixed', [row('gap', None, hits=None, fired=False)],
                          origin='fixed', epoch='epoch-2'))
    assert archive.incumbent is None
    assert not archive.fixed_rejected(accepted.candidate.id)
    assert archive.shortlist() == (accepted.candidate,)


def test_unrefuted_fixed_without_known_repair_still_supplies_recheck_work(archive):
    draft = report('fixed-gap', [row('target', None, hits=None, fired=False)], origin='fixed')
    archive.record(draft)
    assert archive.incumbent is None
    assert not archive.fixed_rejected(draft.candidate.id)
    assert archive.shortlist() == (draft.candidate,)


def test_origin_union_and_duplicate_report_preserve_budget_and_manual_lane(archive):
    fixed = report('shared', [row('target', 'target')], origin='fixed')
    archive.record(fixed)
    assert archive.incumbent is None
    manual = replace(fixed, candidate=replace(fixed.candidate, origin='manual'))
    archive.record(manual)
    archive.record(manual)
    assert archive.evaluations == 1
    assert archive.origins(fixed.candidate.id) == ('fixed', 'manual')
    assert archive.incumbent.candidate.origin == 'manual'
    assert len(archive.reports()) == 1


def test_shortlist_is_bounded_incumbent_first_and_origin_diverse(tmp_path):
    with Archive(tmp_path / 'archive', 'generation', 'context', shortlist_size=4) as value:
        value.begin_epoch('epoch-1', 'scope:epoch-1')
        first = report('manual-0', [row('target')])
        value.record(first)
        for index in range(1, 10):
            value.record(report(f'manual-{index}', [row('target')]))
        for origin in ('fixed', 'no-llm', 'llm'):
            value.record(report(origin, [row('target')], origin=origin, accepted=origin == 'fixed'))
        shortlist = value.shortlist()
        assert len(shortlist) == 4
        assert shortlist[0].id == first.candidate.id
        assert {item.origin for item in shortlist} == {'fixed', 'manual', 'no-llm', 'llm'}


def test_shortlist_keeps_distinct_behavior_before_redundant_drafts(tmp_path):
    with Archive(tmp_path / 'archive', 'generation', 'context', shortlist_size=3) as value:
        value.begin_epoch('epoch-1', 'scope:epoch-1')
        first = report('first', [row('a', 'target')])
        second = report('different-support', [row('b')])
        redundant = report('redundant', [row('a', 'target')])
        fourth = report('regressing', [row('a', 'target', regression=True)])
        for item in (first, second, redundant, fourth):
            value.record(item)
        assert tuple(item.id for item in value.shortlist()) == (
            first.candidate.id, second.candidate.id, fourth.candidate.id)
        assert {item.candidate.id for item in value.reports()} == {
            first.candidate.id, second.candidate.id, redundant.candidate.id, fourth.candidate.id}


def test_origin_best_survives_a_later_unavailable_draft(tmp_path):
    with Archive(tmp_path / 'archive', 'generation', 'context', shortlist_size=2) as value:
        value.begin_epoch('epoch-1', 'scope:epoch-1')
        incumbent = report('manual', [row('a'), row('b')])
        competitor = report('llm-competitor', [row('a', 'target'), row('b', 'target')], origin='llm')
        best = report('llm-best', [row('a'), row('b', 'target')], origin='llm')
        draft = report('llm-best', [row('a', None, hits=None, fired=False), row('b', 'target')],
                       origin='llm', evaluation_id='later-draft')
        for item in (incumbent, competitor, best, draft):
            value.record(item)
        assert tuple(item.id for item in value.shortlist()) == (incumbent.candidate.id, best.candidate.id)
        assert value.reports()[-1].rows == draft.rows
        assert value.incumbent.evaluation_id == incumbent.evaluation_id


@pytest.mark.parametrize('population', [8, 96])
def test_shortlist_and_refresh_use_bounded_queries_without_report_hydration(tmp_path, monkeypatch, population):
    with Archive(tmp_path / 'archive', 'generation', 'context', shortlist_size=2) as value:
        value.begin_epoch('epoch-1', 'scope:epoch-1')
        common = [row(f'known-{index}') for index in range(128)]
        incumbent = report('manual', [*common, row('target'), row('gap', None, hits=None, fired=False)])
        value.record(incumbent)
        for index in range(population):
            value.record(report(f'llm-{index}', [*common, row('target', 'target'), row('gap', 'target')],
                                origin='llm'))
        champion = report('late-champion', [*common, row('target'), row('gap')], origin='llm')
        value.record(champion)
        restore = value._restore

        def forbid_hydration(payload):
            pytest.fail('selection must use compact facts, not hydrate report rows')

        monkeypatch.setattr(value, '_restore', forbid_hydration)
        statements = []
        value._db.set_trace_callback(statements.append)
        try:
            assert tuple(item.id for item in value.shortlist()) == (incumbent.candidate.id, champion.candidate.id)
            reads = [sql for sql in statements if sql.lstrip().upper().startswith(('SELECT', 'WITH'))]
            assert len(reads) == 1
            statements.clear()
            # Resolving the incumbent gap refreshes its report before the
            # origin champion is reranked against it, in one joined cursor.
            resolved = report('manual', [*common, row('target'), row('gap', 'target')],
                              evaluation_id='resolved')
            value.record(resolved)
            reads = [sql for sql in statements if sql.lstrip().upper().startswith(('SELECT', 'WITH'))]
            assert len(reads) <= 12
        finally:
            value._db.set_trace_callback(None)
            monkeypatch.setattr(value, '_restore', restore)
        assert value.incumbent.evaluation_id == champion.evaluation_id


def test_shortlist_behavior_digest_is_independent_of_row_order(tmp_path):
    with Archive(tmp_path / 'archive', 'generation', 'context', shortlist_size=2) as value:
        value.begin_epoch('epoch-1', 'scope:epoch-1')
        first = report('first', [row('a', 'target'), row('b', 'target')])
        reordered = report('reordered', [row('b', 'target'), row('a', 'target')])
        different = report('different', [row('c')])
        for item in (first, reordered, different):
            value.record(item)
        assert tuple(item.id for item in value.shortlist()) == (first.candidate.id, different.candidate.id)


def test_shortlist_origin_champion_prefers_current_scope_over_stale_quality(tmp_path):
    with Archive(tmp_path / 'archive', 'generation', 'context', shortlist_size=2) as value:
        value.begin_epoch('epoch-1', 'scope:epoch-1')
        value.record(report('stale-llm', [row('target')], origin='llm'))
        value.begin_epoch('epoch-2', 'scope:epoch-2')
        incumbent = report('manual', [row('target')], epoch='epoch-2')
        current = report('current-llm', [row('target', 'target')], origin='llm', epoch='epoch-2')
        value.record(incumbent)
        value.record(current)
        assert tuple(item.id for item in value.shortlist()) == (incumbent.candidate.id, current.candidate.id)


def test_counterexamples_survive_shortlist_eviction_and_reopen(tmp_path):
    root = tmp_path / 'archive'
    with Archive(root, 'generation', 'context', shortlist_size=1) as value:
        value.begin_epoch('epoch-1', 'scope:epoch-1')
        best = report('best', [row('target')])
        value.record(best)
        value.record(report('bad', [row('crash', 'target'),
                                    row('normal-fire', scope='normal'),
                                    row('branch', regression=True)]))
        value.record(report('bad-again', [row('crash', 'target')]))
        assert value.shortlist() == (best.candidate,)
        assert value.counterexamples == ('crash', 'normal-fire', 'branch')
        value.begin_epoch('epoch-2', 'scope:epoch-2')
    with Archive(root, 'generation', 'context') as value:
        assert value.counterexamples == ('crash', 'normal-fire', 'branch')
        assert value.evaluations == 3
        assert value.epoch_id == 'epoch-2'


def test_trap_veto_is_generation_wide_even_after_offline_clean_and_reopen(tmp_path):
    root = tmp_path / 'archive'
    first = report('first', [row('target')])
    fallback = report('fallback', [row('target')])
    with Archive(root, 'generation', 'context') as value:
        value.begin_epoch('epoch-1', 'scope:epoch-1')
        value.record(first)
        value.record(fallback)
        value.begin_epoch('epoch-2', 'scope:epoch-2')
        value.record(report('first', [row('trap', None, hits=None, fired=False, trapped=True)],
                            epoch='epoch-2', mode='offline'))
        assert value.rejected(first.candidate.id)
        value.record(report('first', [row('target')], epoch='epoch-2', mode='offline',
                            evaluation_id='clean-offline'))
        value.record(report('first', [row('target')], epoch='epoch-2'))
        assert value.incumbent is None
        value.begin_epoch('epoch-1', 'scope:epoch-1')
        assert value.incumbent.candidate.id == fallback.candidate.id
        assert value.counterexamples == ('trap',)
    with Archive(root, 'generation', 'context') as value:
        assert value.rejected(first.candidate.id)
        assert all(item.id != first.candidate.id for item in value.shortlist())
        assert all(item.rejected for item in value.reports() if item.candidate.id == first.candidate.id)
        assert value.incumbent.candidate.id == fallback.candidate.id
        assert value.evaluations == 3


def test_duplicate_report_can_reveal_trap_without_new_admission(archive):
    first = report('first', [row('target')])
    archive.record(first)
    archive.record(replace(first, rejected=True, trap_witness={'case_id': 'late-trap'}))
    archive.record(first)
    assert archive.evaluations == 1
    assert archive.rejected(first.candidate.id)
    assert archive.incumbent is None
    assert archive.reports()[0].trap_witness == {'case_id': 'late-trap'}
    assert archive.counterexamples == ('late-trap',)


def test_scope_rows_exclusions_and_loaded_reports_are_detached(archive):
    source = report('partial', [row('target'), row('gap', None, hits=None, fired=False, reason='timeout')],
                    exclusions=({'id': 'excluded', 'domain': 'function', 'reason': 'not-ready'},))
    archive.record(source)
    restored = archive.reports()[0]
    assert restored.rows == source.rows
    assert restored.exclusions == source.exclusions
    restored.exclusions[0]['reason'] = 'changed'
    restored.qualification['accepted'] = True
    assert archive.reports()[0].exclusions[0]['reason'] == 'not-ready'
    assert not archive.reports()[0].qualification['accepted']


def test_resume_rejects_incompatible_identity_and_releases_failed_lock(tmp_path):
    root = tmp_path / 'archive'
    with Archive(root, 'generation', 'context') as value:
        value.begin_epoch('epoch-1', 'scope:epoch-1')
        value.record(report('first', [row('target')]))
    for generation, context in (('different', 'context'), ('generation', 'different')):
        with pytest.raises(ValueError, match='incompatible'):
            Archive(root, generation, context)
    with Archive(root, 'generation', 'context') as value:
        assert value.evaluations == 1
        assert value.incumbent is not None


def test_active_writer_exclusion_and_idempotent_close(tmp_path):
    root = tmp_path / 'archive'
    owner = Archive(root, 'generation', 'context')
    try:
        with pytest.raises(ValueError, match='active writer'):
            Archive(root, 'generation', 'context')
        owner.begin_epoch('epoch-1', 'scope:epoch-1')
        owner.record(report('first', [row('target')]))
    finally:
        owner.close()
        owner.close()
    with Archive(root, 'generation', 'context') as value:
        assert value.incumbent is not None


def test_report_identity_mismatch_does_not_spend_an_admission(archive):
    first = report('first', [row('target')])
    archive.record(first)
    with pytest.raises(ValueError, match='identity'):
        archive.record(report('second', [row('target')], evaluation_id=first.evaluation_id))
    with pytest.raises(ValueError, match='generation/context'):
        archive.record(replace(first, context='foreign'))
    assert archive.evaluations == 1


@pytest.mark.parametrize('shrinks_support', [False, True])
def test_distinct_nonfixed_retry_keeps_exact_host_origin_and_support(tmp_path, shrinks_support):
    root = tmp_path / 'archive'
    fixed = report('shared-retry', [row('failed', 'target'),
                   row('gap', None, hits=None, fired=False, reason='reason-A')], origin='fixed')
    retry_rows = [row('failed', 'target'),
                  row('gap', None, hits=None, fired=False, reason='reason-B')]
    if shrinks_support:
        retry_rows = [row('failed', None, hits=None, fired=False), row('new-known')]
    retry = report('shared-retry', retry_rows, origin='no-llm', evaluation_id='distinct-host-retry')
    with Archive(root, 'generation', 'context') as value:
        value.begin_epoch('epoch-1', 'scope:epoch-1')
        value.record(fixed)
        assert value.incumbent is None
        value.record(retry)
        assert value.host_origins(fixed.candidate.id, fixed.evaluation_id) == ('fixed',)
        assert value.host_origins(retry.candidate.id, retry.evaluation_id) == ('no-llm',)
        if shrinks_support:
            assert value.incumbent is None
        else:
            assert value.incumbent == retry
            value.record(replace(fixed, evaluation_id='later-fixed-gap',
                                 rows=(row('failed', None, hits=None, fired=False),)))
            assert value.incumbent == retry
    with Archive(root, 'generation', 'context') as value:
        assert value.evaluations == (2 if shrinks_support else 3)
        if shrinks_support:
            assert value.incumbent is None
        else:
            assert value.incumbent == retry
            assert value.reports()[0].candidate.origin == 'fixed'
            assert value.reports()[1].rows[1].reason == 'reason-B'


def test_late_normal_activation_overrides_fixed_crash_reason_and_survives_reopen(tmp_path):
    root = tmp_path / 'archive'
    fixed = report('fixed-stop', [row('target', 'target')], origin='fixed')
    late = report('fixed-stop', [row('normal', None, scope='normal', fired=True)],
                  origin='fixed', mode='offline', evaluation_id='late-normal')
    with Archive(root, 'generation', 'context') as value:
        value.begin_epoch('epoch-1', 'scope:epoch-1')
        value.record(fixed)
        assert value.fixed_reason(fixed.candidate.id) == 'target_crash'
        value.record(late)
        value.record(replace(fixed, evaluation_id='later-crash'))
        assert value.fixed_reason(fixed.candidate.id) == 'normal_repair_fired'
        assert all(item.qualification['stop_guard'] for item in value.reports())
        assert all(item.qualification['reason'] == 'normal_repair_fired' for item in value.reports())
        assert value.counterexamples == ('target',)
    with Archive(root, 'generation', 'context') as value:
        assert value.fixed_reason(fixed.candidate.id) == 'normal_repair_fired'
        assert value.reports()[0].qualification['stop_guard']
        assert value.incumbent is None


@pytest.mark.parametrize('with_active_support', [False, True])
def test_returning_epoch_orders_active_support_before_fresh_historical_work(tmp_path, with_active_support):
    with Archive(tmp_path / 'archive', 'generation', 'context', shortlist_size=2) as value:
        value.begin_epoch('epoch-1', 'scope:epoch-1')
        incumbent = report('manual', [row('target')])
        value.record(incumbent)
        active = None
        if with_active_support:
            active = report('active-llm', [row('target', 'target')], origin='llm')
            value.record(active)
        value.begin_epoch('epoch-2', 'scope:epoch-2')
        # Historical B quality must not compete against A, nor hide the
        # newest B-only recheck work behind an older, cleaner contender.
        value.record(report('stale-llm', [row('target')], origin='llm', epoch='epoch-2'))
        if active is not None:
            value.record(report('active-llm', [row('target')], origin='llm', epoch='epoch-2'))
        older = report('older-historical', [row('target')], origin='llm', epoch='epoch-2')
        newer = report('newest-historical', [row('target', 'target')], origin='llm', epoch='epoch-2')
        value.record(older)
        value.record(newer)
        value.begin_epoch('epoch-1', 'scope:epoch-1')
        expected = active if active is not None else newer
        assert tuple(item.id for item in value.shortlist()) == (incumbent.candidate.id, expected.candidate.id)
        value.begin_epoch('epoch-3', 'scope:epoch-3')
        assert value.shortlist()[0].id == newer.candidate.id


def test_active_support_precedes_historical_origin_lanes(tmp_path):
    with Archive(tmp_path / 'archive', 'generation', 'context', shortlist_size=1) as value:
        value.begin_epoch('epoch-1', 'scope:epoch-1')
        value.record(report('old-fixed', [row('target')], origin='fixed', accepted=True))
        value.begin_epoch('epoch-2', 'scope:epoch-2')
        active = report('active-gap', [row('target', None, hits=None, fired=False)], origin='llm', epoch='epoch-2')
        value.record(active)
        assert value.incumbent is None
        assert value.shortlist() == (active.candidate,)


def test_assessments_are_compressed_deduplicated_detached_and_standalone(tmp_path):
    root = tmp_path / 'archive'
    rows = [row(f'case-{index}', domain='system' if index % 2 else 'function') for index in range(128)]
    rows.append(row('unavailable', None, hits=None, fired=False, reason='host-timeout-disclosure'))
    exclusions = ({'id': 'excluded', 'domain': 'function', 'reason': 'host-not-ready'},)
    first = report('first', rows, exclusions=exclusions)
    other = report('other', rows, origin='no-llm', exclusions=exclusions)
    exploratory = report('offline-only', [row('diagnostic-target', 'target'),
        row('diagnostic-normal', scope='normal'), row('diagnostic-regression', regression=True),
        row('confirmed-trap', None, trapped=True, fired=False, hits=None)], origin='llm', mode='offline')
    with Archive(root, 'generation', 'context') as value:
        value.begin_epoch('epoch-1', 'scope:epoch-1')
        for item in (first, other, exploratory):
            value.record(item)
        assert value.reports() == (first, other)
        assert value.incumbent == first
        assert value.counterexamples == ('confirmed-trap',)
        assert value.origins(exploratory.candidate.id) == ()
        assert value.host_origins(exploratory.candidate.id, exploratory.evaluation_id) == ()
        assert value.rejected(exploratory.candidate.id)
        assert value._db.execute('SELECT COUNT(*) FROM assessment_payloads').fetchone()[0] == 1
        assert value._db.execute("SELECT length(value) FROM reports WHERE mode='offline'").fetchone()[0] == 0
        stored = value._db.execute('SELECT SUM(length(value)) FROM reports').fetchone()[0]
        stored += value._db.execute('SELECT SUM(length(value)) FROM assessment_payloads').fetchone()[0]
        original = sum(len(json.dumps(item.to_dict())) for item in (first, other))
        assert stored < original // 3
        loaded = value.reports()[0]
        loaded.exclusions[0]['reason'] = 'mutated'
        loaded.qualification['gaps'] = 99
        assert value.reports()[0] == first
    # There is deliberately no D cache, evidence pool, or external report loader.
    with Archive(root, 'generation', 'context') as value:
        assert value.reports() == (first, other)
        assert value.incumbent == first
        assert value.rejected(exploratory.candidate.id)
        assert value.counterexamples == ('confirmed-trap',)


def test_legacy_json_migrates_once_with_only_recorded_host_origins(tmp_path, monkeypatch):
    import sqlite3

    root = tmp_path / 'archive'
    fixed = report('shared', [row('target', 'target'),
                   row('gap', None, hits=None, fired=False, reason='A')], origin='fixed')
    retry = report('shared', [row('target', 'target'),
                   row('gap', None, hits=None, fired=False, reason='B')],
                   origin='no-llm', evaluation_id='host-retry')
    offline = report('shared', [row('offline-normal', None, scope='normal')], origin='llm', mode='offline')
    trap = report('trap', [row('confirmed', None, trapped=True)], origin='llm', mode='offline')
    originals = (fixed, retry, offline, trap)
    with Archive(root, 'generation', 'context') as value:
        value.begin_epoch('epoch-1', 'scope:epoch-1')
        for item in originals:
            value.record(item)
    # Downgrade the fixture to the old JSON layout and mixed offline inventory.
    # The old archive also ignored the equally-supported no-LLM retry.
    with sqlite3.connect(root / 'archive.sqlite3') as db:
        db.executemany('UPDATE reports SET value=? WHERE id=?',
                       ((json.dumps(item.to_dict()), item.evaluation_id) for item in originals))
        db.execute("DELETE FROM metadata WHERE key IN ('archive_storage','host_admissions')")
        db.execute('DELETE FROM host_admissions')
        db.execute('DROP TABLE report_facts')
        db.execute('DROP TABLE assessment_payloads')
        db.execute('DROP TABLE scope_cases')
        db.execute('UPDATE candidates SET latest_report=? WHERE id=?', (offline.evaluation_id, fixed.candidate.id))
        db.execute('UPDATE candidate_scopes SET best_report=? WHERE candidate_id=?',
                   (offline.evaluation_id, fixed.candidate.id))
        db.execute('UPDATE epochs SET incumbent=NULL,selected_origin=NULL')
        db.execute('UPDATE fixed_rejections SET reason=? WHERE candidate_id=?', ('target_crash', fixed.candidate.id))
        db.execute("INSERT INTO counterexamples VALUES ('offline-diagnostic')")
    with Archive(root, 'generation', 'context') as value:
        assert value._db.execute("SELECT value FROM metadata WHERE key='archive_storage'").fetchone() == ('2',)
        assert value.incumbent.evaluation_id == retry.evaluation_id
        assert value.incumbent.candidate.origin == 'no-llm'
        assert value.incumbent.rows == retry.rows
        assert value.incumbent.qualification['stop_guard']
        assert value.fixed_reason(fixed.candidate.id) == 'normal_repair_fired'
        assert value.origins(fixed.candidate.id) == ('fixed', 'no-llm')
        assert value.origins(trap.candidate.id) == ()
        assert value.host_origins(fixed.candidate.id, offline.evaluation_id) == ()
        assert value.host_origins(fixed.candidate.id, fixed.evaluation_id) == ('fixed',)
        assert value.host_origins(fixed.candidate.id, retry.evaluation_id) == ('no-llm',)
        assert tuple(item.evaluation_id for item in value.reports()) == (fixed.evaluation_id, retry.evaluation_id)
        assert value.counterexamples == ('target', 'confirmed')
        assert value.evaluations == 2

    def forbid_migration(self):
        pytest.fail('compatible reopen must not rescan historical reports')

    monkeypatch.setattr(Archive, '_migrate', forbid_migration)
    with Archive(root, 'generation', 'context') as value:
        assert value.incumbent.evaluation_id == retry.evaluation_id
        assert value.incumbent.qualification['stop_guard']
        assert value.rejected(trap.candidate.id)
