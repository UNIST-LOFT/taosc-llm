"""Frozen diagnostic admission over inert original bytes; no guest execution."""
import hashlib
import json
from pathlib import Path

import pytest

from binradar import binradar_setup as setup, concrete_stream as concrete
from binradar.frozen_corpus import create_view
from taosc_llm.generated_plan import admit_generated_plan
from test_incremental_warm import POC, _row


def _sha(payload):
    return hashlib.sha256(payload).hexdigest()


@pytest.fixture
def frozen_diagnostic(tmp_path):
    source = tmp_path / 'source'
    run = source / 'out/br-gen-con'
    (run / 'minimized').mkdir(parents=True)
    (source / 'fixture.orig').write_bytes(b'original')
    (source / 'poc').write_bytes(POC)
    (source / 'patch-location').write_text('0x401a82\n')
    (source / 'destinations').write_text('0\n')
    setup.save_env({'BINARY': 'fixture', 'PATCH_LOC': '0x401a82',
                    'TEST_CMD': '@@', 'POC_INPUT': 'poc'}, source / 'generate-concrete.env')
    identity = {'schema_version': 1, 'kind': 'original-only-minimizer', 'binary': 'fixture',
                'original_sha256': _sha(b'original'), 'invocation': ['@@'],
                'patch_location': '0x401a82', 'poc': {'path': 'poc', 'sha256': _sha(POC)}}
    (run / 'original-identity.json').write_text(json.dumps(identity))
    (run / 'minimizer.sbsv').write_bytes(concrete.HEADER)
    writer = concrete.ConcreteWriter(run, identity, started_at=1)
    for index, (payload, timestamp) in enumerate(((POC, 125), (b'distinct normal', 1201))):
        (run / 'minimized' / f'{index}_input').write_bytes(payload)
        raw = _row(index, payload, normal=index != 0).replace(b'[time 1]', f'[time {timestamp}]'.encode())
        with (run / 'minimizer.sbsv').open('ab') as stream:
            stream.write(raw)
        writer.append(raw)
        writer.commit(_sha(payload))
    terminal = b'[minimizer] [done]\n'
    with (run / 'minimizer.sbsv').open('ab') as stream:
        stream.write(terminal)
    writer.append(terminal)
    writer.close('done')
    view = create_view(source, tmp_path / 'consumer/frozen-view.json', cutoff_ms=125)
    inventory = {'available_ids': ['corpus:0'], 'sampled_ids': ['corpus:0'], 'usable_ids': []}
    path = tmp_path / 'analysis/observation-plan.json'
    path.parent.mkdir()
    plan = {'schema_version': 1, 'artifact_orig_sha256': identity['original_sha256'],
            'patch_location': identity['patch_location'], 'analysis_status': 'native_reference_unavailable',
            'slots': [], 'collection': {'status': 'native_reference_unavailable',
                'representative_probe': {'status': 'unavailable', 'reason': 'fault_reference_unavailable'},
                'cases': [{'case_id': 'corpus:0', 'status': 'excluded',
                           'reason': 'native_reference_unavailable', 'attempts': []}]},
            'frozen_view': view.reference(path.parent), 'frozen_inputs': view.binding,
            'concrete_source': {'kind': 'frozen-view', **view.binding},
            'concrete_snapshot': {'identity': view.identity, 'boundary': view.boundary,
                                  'frozen_view': view.binding, **inventory},
            'corpus_inventory': inventory}
    path.write_text(json.dumps(plan))
    return source, run, view, path, plan


@pytest.mark.parametrize('reason', [
    'initialization-shadow-capacity', 'window_overflow', 'event-capacity',
    'object-capacity', 'object-metadata-capacity', 'shadow-capacity', 'trace-byte-capacity',
])
@pytest.mark.parametrize('probe_only', [False, True])
def test_completed_capacity_diagnosis_preserves_nested_receipt(frozen_diagnostic, tmp_path, reason, probe_only):
    _, _, view, path, plan = frozen_diagnostic
    attempt = {'status': 'unavailable', 'reason': reason.replace('-', '_'),
               'capture_status': reason, 'returncode': 139,
               'telemetry': {'status': 'complete', 'records': [
                   {'kind': 'finish', 'status': reason}, {'kind': 'published', 'status': reason}]}}
    plan['analysis_status'] = reason
    plan['collection'].update(status='native_reference_unavailable' if probe_only else 'complete',
        representative_probe=attempt if probe_only else {'status': 'complete'},
        cases=[{'case_id': 'corpus:0', 'status': 'pending', 'attempts': []} if probe_only else
               {'case_id': 'corpus:0', 'status': 'excluded', 'reason': attempt['reason'], 'attempts': [attempt]}])
    path.write_text(json.dumps(plan))
    output = tmp_path / 'admitted/plan.json'
    receipt = admit_generated_plan(path, output, allow_k0=True, original_target=True, frozen_view=view)
    assert receipt['scope'] == 'SYSTEM' and receipt['reason'] == reason
    assert json.loads(output.read_bytes())['collection'] == plan['collection']
    assert json.loads(path.read_bytes()) == plan


@pytest.mark.parametrize('defect', ['mixed-timeout', 'partial-telemetry', 'missing-returncode',
    'unavailable-attempt', 'paired-seed-timeout', 'fallback-budget', 'alignment-budget',
    'unstarted-case', 'missing-cases', 'probe-timeout', 'missing-probe-execution'])
def test_capacity_summary_never_hides_failed_or_unfinished_execution(frozen_diagnostic, tmp_path, defect):
    _, _, view, path, plan = frozen_diagnostic
    reason = 'initialization_shadow_capacity'
    attempt = {'status': 'unavailable', 'reason': reason, 'capture_status': 'initialization-shadow-capacity',
               'returncode': 139, 'telemetry': {'status': 'complete', 'records': []}}
    case = {'case_id': 'corpus:0', 'status': 'excluded', 'reason': reason, 'attempts': [attempt]}
    plan['analysis_status'] = 'initialization-shadow-capacity'
    plan['collection'].update(status='complete', representative_probe={'status': 'complete'}, cases=[case])
    timeout = {'status': 'timeout', 'reason': 'timeout', 'telemetry': {'status': 'partial',
        'records': [{'kind': 'refusal', 'reason': 'window_overflow'}]}}
    if defect == 'mixed-timeout':
        plan['collection']['cases'].append({'case_id': 'corpus:1', 'status': 'excluded',
                                            'reason': 'timeout', 'attempts': [timeout]})
    elif defect == 'partial-telemetry':
        attempt['telemetry']['status'] = 'partial'
    elif defect == 'missing-returncode':
        attempt.pop('returncode')
    elif defect == 'missing-probe-execution':
        plan['collection'].update(status='native_reference_unavailable',
            representative_probe={'status': 'unavailable', 'reason': reason})
        case.update(status='pending', attempts=[])
    elif defect == 'unavailable-attempt':
        case['status'] = 'unavailable'
        case['attempts'].append(timeout)
    elif defect == 'paired-seed-timeout':
        case.update(status='complete', attempts=[{'status': 'complete', 'perturb': 85},
                                               {**timeout, 'perturb': 170}])
    elif defect in ('fallback-budget', 'alignment-budget'):
        field = 'stability_fallback' if defect == 'fallback-budget' else 'stability_alignment'
        case[field] = {'status': 'unavailable' if defect == 'fallback-budget' else 'partial',
                       'reason': 'budget_exhausted'}
    elif defect == 'unstarted-case':
        case.update(status='pending', attempts=[])
    elif defect == 'missing-cases':
        plan['collection']['cases'] = []
    else:
        plan['collection'].update(status='native_reference_unavailable', representative_probe=timeout)
        case.update(status='pending', attempts=[])
    path.write_text(json.dumps(plan))
    output = tmp_path / 'admitted/plan.json'
    with pytest.raises(ValueError, match='diagnostic-only'):
        admit_generated_plan(path, output, allow_k0=True, original_target=True, frozen_view=view)
    assert not output.exists()
    assert json.loads(path.read_bytes()) == plan


@pytest.mark.parametrize('suffix_state', ['changed', 'missing'])
def test_frozen_k0_preserves_selected_scope_without_suffix_payload_access(
        frozen_diagnostic, tmp_path, monkeypatch, suffix_state):
    source, run, view, path, plan = frozen_diagnostic
    suffix = run / 'minimized/1_input'
    if suffix_state == 'changed':
        suffix.write_bytes(b'changed excluded bytes')
    else:
        suffix.unlink()
    opened, stated = Path.open, Path.stat

    def selected_open(path, *args, **kwargs):
        assert path != suffix, 'fallback opened excluded payload'
        return opened(path, *args, **kwargs)

    def selected_stat(path, *args, **kwargs):
        assert path != suffix, 'fallback inspected excluded payload'
        return stated(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', selected_open)
    monkeypatch.setattr(Path, 'stat', selected_stat)
    output = tmp_path / 'admitted/plan.json'
    receipt = admit_generated_plan(path, output, allow_k0=True, original_target=True,
                                   frozen_view=view)
    saved = json.loads(output.read_bytes())
    assert receipt['scope'] == 'SYSTEM' and receipt['k0_fallback']
    assert receipt['frozen_inputs'] == saved['frozen_inputs'] == view.binding
    assert saved['corpus_inventory'] == plan['corpus_inventory']
    assert saved['frozen_view'] == view.reference(output.parent)
    assert json.loads(path.read_bytes()) == plan
    assert admit_generated_plan(path, output, allow_k0=True, original_target=True,
                                frozen_view=view) == receipt


@pytest.mark.parametrize('defect', ['later-cut', 'same-members-different-cut', 'foreign',
                                     'missing-reference', 'checksum', 'inventory', 'no-view'])
def test_frozen_k0_refuses_different_or_unbound_evidence(frozen_diagnostic, tmp_path, defect):
    source, run, view, path, plan = frozen_diagnostic
    requested = view
    if defect in ('later-cut', 'same-members-different-cut'):
        requested = create_view(source, tmp_path / 'different/frozen-view.json',
                                cutoff_ms=1201 if defect == 'later-cut' else 900)
    elif defect == 'foreign':
        plan['concrete_snapshot']['identity'] = {**view.identity, 'binary': 'foreign'}
    elif defect == 'missing-reference':
        del plan['frozen_view']
    elif defect == 'checksum':
        plan['frozen_view']['sha256'] = 'f' * 64
    elif defect == 'inventory':
        plan['corpus_inventory'] = {**plan['corpus_inventory'], 'available_ids': ['corpus:0', 'corpus:1']}
    elif defect == 'no-view':
        requested = None
    path.write_text(json.dumps(plan))
    output = tmp_path / 'admitted/plan.json'
    with pytest.raises(ValueError, match='frozen'):
        admit_generated_plan(path, output, allow_k0=True, original_target=True,
                             frozen_view=requested)
    assert not output.exists()
