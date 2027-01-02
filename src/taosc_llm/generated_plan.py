"""Host-only admission of completed generated diagnostics, never imported evidence."""
from __future__ import annotations

import json
from pathlib import Path

from binradar.observation_plan import _read_json, _validate_plan

# These are diagnoses from a completed planner, not execution failures or clocks.
_K0_REASONS = frozenset({'trace_capacity_exhausted', 'trace-byte-capacity',
    'initialization-shadow-capacity', 'window_overflow',
    'event-capacity', 'object-capacity', 'object-metadata-capacity', 'shadow-capacity', 'native_reference_unavailable',
    'patch-not-reached', 'patch_not_reached', 'missing_target_crash'})


_K0_DIAGNOSES = frozenset(reason.replace('-', '_') for reason in _K0_REASONS)
_DIAGNOSTIC_REASONS = _K0_DIAGNOSES | {
    'fault_reference_unavailable', 'fault_reference_mismatch', 'non_target_signal',
    'normal_target_fault',
}


def _terminal_diagnostic(record):
    if not isinstance(record, dict):
        return False
    status = record.get('status')
    if status == 'complete':
        return True
    reason = record.get('reason')
    if status == 'partial':
        # The planner retained an exact finding, not just timeout telemetry.
        return reason in ('post_finding_timeout', 'stopped_at_finding')
    if (status not in ('excluded', 'unavailable') or not isinstance(reason, str)
            or reason.replace('-', '_') not in _DIAGNOSTIC_REASONS):
        return False
    # A refusal in partial telemetry is not a completed tracer diagnosis. In
    # particular it cannot turn a timed-out worker into a capacity result.
    telemetry = record.get('telemetry')
    if status == 'unavailable' and ('capture_status' in record or 'telemetry' in record):
        if type(record.get('returncode')) is not int:
            return False
    return telemetry is None or isinstance(telemetry, dict) and telemetry.get('status') == 'complete'


def _completed_diagnostic(collection):
    if (not isinstance(collection, dict) or collection.get('status') not in
            ('complete', 'native_reference_unavailable', 'trace_capacity_exhausted')):
        return False
    probe = collection.get('representative_probe')
    if 'representative_probe' in collection and not _terminal_diagnostic(probe):
        return False
    # A completed probe refusal ends planning before case workers start. Preserve
    # those unexecuted rows as diagnostics, never as successful observations.
    probe_refused = (collection['status'] == 'native_reference_unavailable'
                     and isinstance(probe, dict) and probe.get('status') == 'unavailable'
                     and type(probe.get('returncode')) is int)
    cases = collection.get('cases')
    if not isinstance(cases, list) or not cases:
        return False
    for case in cases:
        if (probe_refused and isinstance(case, dict) and case.get('status') == 'pending'
                and case.get('attempts') == []):
            continue
        if not _terminal_diagnostic(case):
            return False
        attempts = case.get('attempts', [])
        if not isinstance(attempts, list):
            return False
        if case['status'] in ('excluded', 'unavailable'):
            # Summary reasons can prefer capacity/site diagnoses over a failed
            # seed. Do not conceal any unfinished required attempt.
            if not all(map(_terminal_diagnostic, attempts)):
                return False
        elif attempts:
            # A successful retry supersedes only its own seed. Legacy summaries
            # without seed identities retain their completed-result convention.
            latest = {}
            for attempt in attempts:
                if not isinstance(attempt, dict):
                    return False
                latest[attempt.get('perturb')] = attempt
            if not all(map(_terminal_diagnostic, latest.values())):
                return False
        for field, completed in (('stability_fallback', 'complete'), ('stability_alignment', 'aligned')):
            if field in case and (not isinstance(case[field], dict)
                                  or case[field].get('status') != completed):
                return False
    return True


def admit_generated_plan(source: Path, output: Path, *, allow_k0=False,
                         original_target=False, original_sha256=None, patch_location=None,
                         frozen_view=None):
    """Preserve the diagnostic; publish a distinct admitted plan and receipt."""
    plan = _read_json(source)
    view = None
    if frozen_view is not None:
        from binradar.gpe_generation import validate_frozen_plan
        view = validate_frozen_plan(plan, frozen_view, base=source.parent)
        plan = {**plan, 'frozen_view': view.reference(output.parent)}
    elif 'frozen_view' in plan or 'frozen_inputs' in plan:
        raise ValueError('frozen observation plan requires its frozen view')
    status = plan.get('analysis_status')
    fallback = status not in ('ok', 'no_additional_separating_slot')
    if fallback:
        if (not allow_k0 or not original_target or not isinstance(status, str)
                or status.replace('-', '_') not in _K0_DIAGNOSES
                or plan.get('slots') != [] or not _completed_diagnostic(plan.get('collection'))):
            raise ValueError(f'generated observation plan is diagnostic-only and not eligible for K=0: {status!r}')
        plan = {**plan, 'k0_fallback': True}
    _validate_plan(plan)
    if ((original_sha256 is not None and plan['artifact_orig_sha256'] != original_sha256)
            or patch_location is not None and int(str(plan['patch_location']), 16) != patch_location):
        raise ValueError('generated observation original/site binding mismatch')
    output.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(plan, sort_keys=True, allow_nan=False) + '\n'
    if output.exists():
        if output.read_text() != data:
            raise ValueError('admitted observation plan changed')
    else:
        temporary = output.with_suffix(output.suffix + '.tmp')
        temporary.write_text(data)
        temporary.replace(output)
    return {'source': str(source), 'path': str(output), 'analysis_status': status,
            'k0_fallback': fallback, 'scope': 'SYSTEM' if fallback else 'SYSTEM+FUNCTION',
            'reason': status if fallback else None, 'slots': len(plan['slots']),
            'concrete_snapshot': plan.get('concrete_snapshot'),
            'corpus_inventory': plan.get('corpus_inventory'),
            **({'frozen_view': plan['frozen_view'], 'frozen_inputs': view.binding}
               if view is not None else {})}
