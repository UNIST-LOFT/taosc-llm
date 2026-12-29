"""Web evidence must belong to the clicked campaign and, for deltas, the same pair."""
import importlib
import json
from pathlib import Path

import pytest
from test_collect_results import case, no_llm, provider, save, selected_single


@pytest.fixture
def reader(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / 'benchmarks/scripts'))
    return importlib.import_module('experiment_patch_data').read_stage


def runner(root, **values):
    path = root / 'run.json'
    record = json.loads(path.read_text()) if path.exists() else {}
    record.update(engine='taosc-llm-run', run_directory=str(root), **values)
    save(path, record)
    return record


def test_independent_uses_retained_runner_not_latest_or_different_attempt(tmp_path, reader):
    campaign = tmp_path / 'campaign'
    stage = 'post-patch-llm'
    saved = provider(tmp_path / (stage + '-00000'), cases=[case(outcome='other_crash'), case(1)])
    provider(tmp_path / (stage + '-00001'), cases=[case(outcome='target_crash')])
    record = runner(saved, created_at=42)
    stdout = save(campaign / stage / 'arvo_project_a', record)
    key = (campaign, 'arvo/project/a', stage)
    value, files = reader(*key, '')
    selected = value['arms']['llm']
    assert selected['target_fixed'] == 2 and selected['target_normal'] == 1
    assert selected['case_rows'] == [] and stdout in files and saved / 'run.json' in files
    cases = reader(*key, 'llm')[0]['arms']['llm']['case_rows']
    assert [c['outcome'] for c in cases] == ['other_crash', 'normal']
    runner(saved, created_at=84)
    assert 'identity' in reader(*key, '')[0]['error']
    stdout.unlink()
    assert 'error' in reader(*key, '')[0]
    save(campaign / 'progress' / stage / 'arvo_project_a.json',
         {'run_directory': str(saved), 'mode': 'llm', 'status': 'failed'})
    assert reader(*key, '')[0]['arms']['llm']['target_normal'] == 1


@pytest.mark.parametrize('problem', ['none', 'mismatch', 'missing', 'failed', 'wrong_pair', 'other_arm'])
def test_paired_evidence_is_not_inferred_from_two_successes(tmp_path, reader, problem):
    root = tmp_path / 'pair'
    no_llm(root / 'no-llm' / 'result', runner=True)
    provider(root / 'llm')
    evidence = {'sha256': 'a' * 64, 'cases_sha256': 'b' * 64, 'retained_mutations': 1}
    finished = {'status': 'finished', 'exit_code': 0}
    slots = {}
    for mode in ('no-llm', 'llm'):
        child = root / mode
        runner(child, pair_directory=str(root), paired_evidence=evidence)
        slots[mode] = {'run_directory': str(child), **finished}
    record = runner(root, mode='paired', arms=slots, paired_evidence=evidence, **finished)
    if problem == 'mismatch':
        runner(root / 'llm', paired_evidence=dict(evidence, sha256='f' * 64))
    elif problem == 'missing':
        runner(root / 'llm', paired_evidence=None)
    elif problem == 'failed':
        record = runner(root, status='failed', exit_code=1)
    elif problem == 'wrong_pair':
        runner(root / 'llm', pair_directory=str(tmp_path / 'other'))
    elif problem == 'other_arm':
        record['arms']['llm']['run_directory'] = str(tmp_path / 'another' / 'llm')
    stage = 'post-patch-paired'
    save(tmp_path / 'campaign' / stage / 'project_a', record)
    result, _ = reader(tmp_path / 'campaign', 'project/a', stage, '')
    assert result['matched'] == (problem == 'none')
    assert result['arms']['no-llm']['target_normal'] == 1
    if problem in ('other_arm', 'wrong_pair'):
        assert result['arms']['llm']['collection_error']
    else:
        assert result['arms']['llm']['target_normal'] == 1


def test_overview_shows_escaped_predicate_and_separate_unpublished_checkpoint(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / 'benchmarks/scripts'))
    view = importlib.import_module('experiment_patch_view')
    left = {'stage': 'ok', 'predicate': 'r0 < 42 && r1 > 0', 'publication_status': 'published',
            'target_status': 'target_present', 'final_admission': 'eligible',
            'target_baselines': 10, 'target_unobserved': 2, 'target_fixed': 8, 'target_normal': 6,
            'candidate_known': 3, 'candidate_total': 4, 'candidate_unknown': 1}
    right = {'stage': 'failed', 'target_status': 'no_candidate', 'checkpoint_predicate': '<script>saved</script>'}
    result = view._Result('project/a', {'no-llm': left, 'llm': right}, False, False)
    html = view._overview([result], {'run': 'old'}, '')
    assert 'r0 &lt; 42 &amp;&amp; r1 &gt; 0' in html and '75.0%' in html and '3/4' in html
    assert '100.0%' in html and '8/8' in html and '6/8' in html
    assert 'Checkpoint only' in html and '&lt;script&gt;saved&lt;/script&gt;' in html
    assert '<script>' not in html
    # All-unobserved target baselines yield N/A instead of 0% or 100%.
    all_unknown = dict(left, target_baselines=3, target_unobserved=3, target_fixed=0, target_normal=0)
    assert view._measure(all_unknown, '', 'target_fixed') == (None, 'N/A')
    assert view._measure(all_unknown, '', 'target_normal') == (None, 'N/A')
    right.update(collection_error='stale report')
    assert 'saved' not in view._overview([result], {'run': 'old'}, '')


def test_single_selection_checks_saved_trials_and_keeps_native_outcomes_separate(tmp_path, reader):
    root = tmp_path / 'selected'
    marker = selected_single(root, observations=[{'id': 3, 'scope': 'normal', 'status': 'preserved',
                                                 'candidate': {'outcome': 'normal'}}])
    marker['trials'] = [{'status': 'accepted', 'evaluation': {'sha256': 'c' * 64}}]
    save(root / 'patch-selection.json', marker)
    stage = 'binradar-select-patch'
    save(tmp_path / 'campaign' / stage / 'a', dict(marker, output=str(root)))
    key = (tmp_path / 'campaign', 'a', stage, 'single')
    arm = reader(*key)[0]['arms']['single']
    assert arm['case_rows'][0]['activation'] == 'preserved'
    assert arm['target_normal'] is None and arm['branch_comparable'] is None
    marker['trials'][0]['evaluation']['sha256'] = 'f' * 64
    save(root / 'patch-selection.json', marker)
    assert 'no longer matches' in reader(*key)[0]['error']


def test_single_mutation_uses_pinned_attempt_and_keeps_native_cases(tmp_path, reader):
    view = importlib.import_module('experiment_patch_view')
    patch = tmp_path / 'patch'
    marker = selected_single(patch, observations=[{'id': 1, 'scope': 'target', 'status': 'repaired',
                              'original': {'outcome': 'crash'}, 'candidate': {'outcome': 'normal'}}])
    root = patch / 'out/post-patch-single-00000'
    record = runner(root, mode='single', selection_workdir=str(patch), patch_selection=marker,
                    status='finished', exit_code=0, verified=False, binradar_verification='rejected',
                    verification=dict(kind='mutation', status='rejected', final_observed=False, reason='same-crash',
                                      iteration=2, coverage={'binradar-coverage': 'partial', 'observed': 1,
                                                             'mutation-committed': 3, 'stop-reason': 'wall-time-reached',
                                                             'normal-branch-differences': 0}))
    campaign = tmp_path / 'campaign'
    save(campaign / 'post-patch-single/a', record)
    key = (campaign, 'a', 'post-patch-single', 'single')
    arm = reader(*key)[0]['arms']['single']
    assert arm['native_counts']['target_normal'] == 1 and arm['case_rows'][0]['activation'] == 'repaired'
    assert arm['verified'] is False and arm['mutation_iteration'] == 2
    result = view._Result('a', {'single': dict(arm, stage='ok')}, False, False)
    for html in (view._overview([result], {'selection': 'single'}, ''),
                 view._overview([result], {'selection': 'all'}, ''),
                 view._card('single', result.arms['single'], {})):
        assert 'post-patch-single' in html and 'data-field="Mutation result">rejected<' in html
        assert 'same-crash' in html and 'partial' in html and 'wall-time-reached' in html
        assert 'data-field="Observed mutations">1<' in html and 'data-field="Committed mutations">3<' in html
        assert 'data-field="Normal branch differences">0<' in html and 'data-field="Iteration">2<' in html
        assert 'Target → normal' in html and '1/1' in html
    runner(root, status='running')
    assert 'changed since this campaign' in reader(*key)[0]['error']


def test_single_concrete_rates_distinguish_nonactivation_from_vector_equality(tmp_path, reader):
    view = importlib.import_module('experiment_patch_view')
    def normal(i, before, after):
        return {'id': i, 'scope': 'normal', 'status': 'preserved',
                'original': {'outcome': 'normal', 'patch_hits': 1, 'branches': before},
                'candidate': {'outcome': 'normal', 'patch_hits': 1, 'branches': after}}
    observations = [
        {'id': 1, 'scope': 'target', 'status': 'repaired', 'original': {'outcome': 'crash'},
         'candidate': {'outcome': 'normal', 'patch_hits': 1, 'branches': [1]}},
        {'id': 2, 'scope': 'other-crash', 'status': 'diagnostic', 'original': {'outcome': 'crash'},
         'candidate': {'outcome': 'crash'}},
        {'id': 3, 'scope': 'target', 'status': 'unavailable', 'original': {'outcome': 'crash'},
         'candidate': None, 'reason': 'timeout'},
        dict(normal(4, None, [0]), original={'outcome': 'normal', 'patch_hits': 2}),
        normal(5, [0], [0]), normal(6, [0], [1]),
        normal(7, [0], [False]), normal(8, [0], []), normal(9, [0], None),
    ]
    root = tmp_path / 'selected'
    marker = selected_single(root, schema_version=4, observations=observations)
    marker['trials'] = [{'status': 'accepted', 'evaluation': marker['evaluation']}]
    save(root / 'patch-selection.json', marker)
    stage = 'binradar-select-patch'
    save(tmp_path / 'campaign' / stage / 'a', dict(marker, output=str(root)))
    key = (tmp_path / 'campaign', 'a', stage)
    arm = reader(*key, '')[0]['arms']['single']
    assert arm['case_rows'] == [] and arm['native_counts']['gaps'] == 1
    for metric, support in [('crash_normal', '1/2'), ('target_normal', '1/1'), ('normal_normal', '6/6'),
                            ('branch_zero', '2/3'), ('zero_same_hits', '1/3'), ('branch_match', '1/2')]:
        assert support in view._measure(arm, 'system_', metric)[1]
        assert view._measure(arm, 'function_', metric) == (None, 'N/A')
    detail = reader(*key, 'single')[0]['arms']['single']
    assert [(case['branch'], case['repair']) for case in detail['case_rows'][3:]] == [
        ('unavailable', 'not fired'), ('equal', 'not fired'), ('different', 'fired'),
        ('unavailable', 'unavailable'), ('unavailable', 'unavailable'), ('unavailable', 'unavailable')]
    result = view._Result('a', {'single': dict(detail, stage='ok')}, False, False)
    assert view._matches(result, 'evaluated', '') and not view._matches(result, 'evaluated', 'function_')
    assert view._matches(result, 'branch_regressions', '')
    html = view._cases(result, {'cases': 'single', 'outcome': 'different'}, 0)
    assert '<th>6</th>' in html and '<th>4</th>' not in html


def test_skipped_single_needs_unique_matching_earlier_selector(tmp_path, reader):
    data = importlib.import_module('experiment_patch_data')
    selection = tmp_path / 'a' / 'patch'
    marker = selected_single(selection, observations=[{'id': 1, 'scope': 'target', 'status': 'repaired',
                              'original': {'outcome': 'crash'}, 'candidate': {'outcome': 'normal'}}])
    marker['trials'] = [{'status': 'accepted', 'evaluation': marker['evaluation']}]
    save(selection / 'patch-selection.json', marker)
    base = tmp_path / 'logs' / 'experiment-taosc-llm'
    rerun = base / 'retry'
    manifest = dict(workdir='work', patchdir='patch', subjects=['a'])
    save(rerun / 'manifest.json', dict(manifest, created=20))
    key = (rerun, 'a', data.REUSED_SINGLE, '')
    def prior(name, created):
        save(base / name / 'manifest.json', dict(manifest, created=created))
        job = dict(status='ok', selection='single', finished=created + 1)
        save(base / name / 'state.json', {'subjects': {'a': {data.SELECT: job}}})
        return save(base / name / data.SELECT / 'a', dict(marker, output=str(selection)))
    prior('later', 21)
    assert 'error' in reader(*key)[0]
    stdout = prior('earlier', 10)
    value, files = reader(*key)
    arm = value['arms']['single']
    assert stdout in files and arm['selector_run'] == 'earlier'
    assert arm['native_counts']['target_normal'] == 1
    assert importlib.import_module('experiment_patch_view')._measure(arm, '', 'branch_match') == (None, 'N/A')
    prior('ambiguous', 5)
    assert 'error' in reader(*key)[0]
