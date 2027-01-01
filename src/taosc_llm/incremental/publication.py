"""Publish an evaluated direct GPE selector, never a rebuilt or verified patch.

The session owns the output writer lock. ``candidate.json`` is the commit record:
its two activation sidecars are replaced first, and it is removed first on veto.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile

from binradar.general_patch import compile_patch
from binradar.gpe_capture import encode_binding, encode_manifest, encode_plan
from binradar.gpe_evaluation import SEMANTICS
from binradar.gpe_generation import _capture_binding, _plan_fields
from binradar.native_exec import cached_sha256

from .evaluation import _digest
from .model import Report

_FORMAT = 'gpe-synthesis-publication-v1'
_FILES = ('candidate.json', 'selector.json', 'candidate.brgm')


def _json(value) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def withdraw(session) -> None:
    """Withdraw only this publisher's known files, under the caller's lock."""
    for name in _FILES:
        (session.output / name).unlink(missing_ok=True)


def _atomic(path: Path, data: bytes) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.',
                                         delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def rebase_publication(record: dict, source: Path, target: Path) -> dict:
    """Rebase file locators when embedding a publication; never edit its owner."""
    result = dict(record)
    for name in ('artifact', 'generation_manifest', 'candidate_manifest', 'frozen_view'):
        if name in result:
            reference = dict(result[name])
            reference['path'] = os.path.relpath((source / reference['path']).resolve(), target)
            result[name] = reference
    if result.get('concrete_run') is not None:
        result['concrete_run'] = os.path.relpath((source / result['concrete_run']).resolve(), target)
    if result.get('frozen_inputs') is not None:
        summary = dict(result['frozen_inputs'])
        for name in ('source', 'concrete_run'):
            if summary.get(name) is not None:
                summary[name] = os.path.relpath((source / summary[name]).resolve(), target)
        result['frozen_inputs'] = summary
    return result


def _generation(session) -> dict:
    generation = session.generation
    manifest = generation.manifest
    binding = generation.binding
    if (not isinstance(manifest, dict) or binding is None
            or generation.generation_id != session.pool.generation_id
            or generation != session.pool.generation
            or manifest != session.pool.generation.manifest
            or manifest.get('generation_id') != generation.generation_id
            or _digest({key: value for key, value in manifest.items()
                        if key != 'generation_id'}) != generation.generation_id
            or manifest.get('schema_version') != 1 or manifest.get('gpe_version') != 1
            or manifest.get('brgc_version') != 1 or manifest.get('selector_version') != 1
            or manifest.get('verified') is not False):
        raise ValueError('publication generation identity mismatch')
    artifact = generation.artifact.resolve(strict=True)
    if (artifact.suffix != '.brgpatched' or manifest['artifact'] != artifact.name
            or manifest['plan'] != json.loads(json.dumps(_plan_fields(generation.plan)))
            or manifest['destination'] != generation.destination
            or manifest['brgc_binding'] != encode_binding(binding).hex()
            or binding != _capture_binding(generation.plan, manifest['site']['address'],
                                          generation.destination, manifest['observation'],
                                          manifest['providers'], manifest['execution_sha256'])):
        raise ValueError('publication plan/action/provider binding mismatch')
    for name, expected in manifest['files'].items():
        if Path(name).name != name or cached_sha256(artifact.parent / name) != expected:
            raise ValueError('publication generation artifact changed')
    runtime = manifest['runtime_manifest']
    neutral = encode_manifest(binding)
    if (runtime not in manifest['files']
            or manifest['files'][runtime] != hashlib.sha256(neutral).hexdigest()):
        raise ValueError('publication neutral manifest mismatch')
    identity = manifest['run']['identity']
    context = _digest([SEMANTICS, generation.generation_id, manifest['files'][artifact.name],
                       encode_binding(binding).hex(), encode_plan(generation.plan).hex(),
                       manifest['policy'], tuple(identity['invocation'])])
    if manifest.get('execution_policy') or session.pool.execution_policy is not None:
        from binradar.gpe_policy import execution_identity
        context = _digest([context, execution_identity(session.evaluator._evaluator.execution_policy)])
    if context != session.pool.context:
        raise ValueError('publication execution context mismatch')
    source_manifest = artifact.parent / 'generation.json'
    if json.loads(source_manifest.read_bytes()) != manifest:
        raise ValueError('publication generation manifest changed')
    return {'path': str(source_manifest), 'sha256': cached_sha256(source_manifest)}


def _case_details(session, report):
    rows = []
    for row in report.rows:
        entry = session._cases[row.id].entry
        detail = {'id': row.id, 'domain': row.domain, 'scope': row.scope,
                  'case_identity': row.case_identity, 'evidence_id': row.evidence_id,
                  'original': {key: entry.original[key] for key in ('classification', 'fault', 'oracle', 'attempt')
                               if key in entry.original},
                  'neutral': {key: entry.neutral[key] for key in
                              ('alignment', 'outcome', 'branch_count', 'cross_engine_fault_identity')
                              if key in (entry.neutral or {})}}
        for name in ('original', 'neutral'):
            if len(_json(detail[name])) > 8192:
                detail[name] = {'availability': 'unavailable', 'reason': 'saved-detail-limit'}
        rows.append(detail)
    return {'format': 'gpe-case-details-v1', 'rows': rows}


def _record(session, report: Report, *, origins=None, include_details=True) -> tuple[dict, bytes, dict]:
    epoch = session.pool.epoch(session.epoch_id)
    if (report.generation_id != session.generation.generation_id
            or report.context != session.pool.context
            or epoch.generation_id != report.generation_id or epoch.context != report.context
            or report.epoch_id != session.epoch_id or report.scope_digest != session.scope_digest
            or epoch.scope_digest != report.scope_digest):
        raise ValueError('publication requires the current generation/epoch/scope')
    candidate = report.candidate
    if (compile_patch(candidate.statement, session.generation.plan) != candidate.descriptor
            or candidate.id != _digest([report.context, candidate.descriptor.hex()])):
        raise ValueError('publication statement/descriptor identity mismatch')
    evaluation = session.evaluator.report(report.evaluation_id)
    if (evaluation['report_id'] != report.evaluation_id
            or evaluation['generation_id'] != report.generation_id
            or evaluation['epoch_id'] != report.epoch_id
            or evaluation['scope_digest'] != report.scope_digest
            or evaluation['descriptor'] != candidate.descriptor.hex()
            or evaluation['candidate_id'] != candidate.id
            or evaluation['iteration'] != 0
            or evaluation['evaluation_mode'] != 'host' or report.mode != 'host'
            or evaluation['verified'] is not False):
        raise ValueError('publication evaluation identity/mode mismatch')
    if (report.rejected or report.trap_witness is not None
            or any(row.trapped for row in report.rows)
            or evaluation['candidate_admission']['rejected']
            or evaluation['candidate_admission']['trap_witness'] is not None
            or session.evaluator.trap(candidate.descriptor) is not None
            or session.archive.rejected(candidate.id)):
        raise ValueError('publication rejected: sticky predicate trap')
    # Reconstruct compact observed facts and qualification from the authenticated
    # D report, not from proposer-supplied summaries or a local candidate alias.
    if session.assess(candidate, evaluation).to_dict() != report.to_dict():
        raise ValueError('publication assessment differs from stored evaluation')
    payload = epoch.as_dict()
    members = {item['case_id']: item['evidence_id'] for item in payload['members']}
    rows = evaluation['cases']
    if (not members or len(rows) != len(members)
            or {row['case_id']: row['evidence_id'] for row in rows} != members
            or len(report.rows) != len(members)
            or {row.id: row.evidence_id for row in report.rows} != members
            or evaluation['exclusions'] != payload['exclusions']
            or list(report.exclusions) != payload['exclusions']):
        raise ValueError('publication requires exact sealed membership accounting')
    if not any(row.outcome is not None for row in report.rows):
        raise ValueError('publication requires known host observations')
    if candidate.origin == 'fixed' and (report.qualification.get('accepted') is not True
                                       or report.qualification.get('repairs', 0) <= 0
                                       or session.archive.fixed_rejected(candidate.id)):
        raise ValueError('publication requires observed fixed qualification')
    available = set(session.archive.host_origins(candidate.id, report.evaluation_id))
    if origins is None:
        origins = sorted(available)
    if (not isinstance(origins, list) or origins != sorted(set(origins))
            or candidate.origin not in origins or not set(origins) <= available):
        raise ValueError('publication origin provenance mismatch')
    generation_manifest = _generation(session)
    activation = {'PATCH_ID': '1', 'TAOSC_PRED': candidate.descriptor.hex()}
    selector = {'mode': 'direct', 'id': 1, 'iteration': 0,
                'descriptor': candidate.descriptor.hex(), 'activation': activation,
                'verified': False}
    manifest = encode_manifest(session.generation.binding, {1: candidate.descriptor})
    frozen = deepcopy(session.generation.manifest)
    record = {
        'format': _FORMAT, 'kind': 'gpe-direct-candidate', 'status': 'published',
        'generation_id': report.generation_id, 'context': report.context,
        'epoch_id': report.epoch_id, 'scope_digest': report.scope_digest,
        'candidate': candidate.to_dict(), 'origins': origins,
        'descriptor': candidate.descriptor.hex(), 'activation': activation,
        'selector': selector,
        'artifact': {'path': str(session.generation.artifact.resolve()),
                     'sha256': frozen['files'][session.generation.artifact.name]},
        'generation_manifest': generation_manifest,
        'binding': frozen['brgc_binding'],
        'source': frozen['run'], 'plan': frozen['plan'],
        'site': frozen['site'], 'destination': frozen['destination'],
        'observation': frozen['observation'], 'providers': frozen['providers'],
        'execution_sha256': frozen['execution_sha256'], 'policy': frozen['policy'],
        'candidate_manifest': {'path': str((session.output / 'candidate.brgm').resolve()),
                               'sha256': hashlib.sha256(manifest).hexdigest()},
        'evaluation_id': report.evaluation_id, 'evaluation_sha256': _digest(evaluation),
        'evaluation_status': evaluation['status'],
        'coverage': ('partial' if report.exclusions or any(row.outcome is None or row.hits is None for row in report.rows)
                     else evaluation['coverage']),
        'report': report.to_dict(), 'summary': report.summary(),
        'verified': False, 'verification': 'not_run', 'binradar_verification': 'not_run',
    }
    if include_details:
        record['case_details'] = _case_details(session, report)
    # Paired arms write to different search directories but consume one producer.
    concrete_run = session.pool.metadata('concrete_run')
    if concrete_run is not None:
        record['concrete_run'] = concrete_run
    view = session.pool.frozen_view
    if view is not None:
        view.validate(verify_inputs=False)
        if (view.binding != frozen.get('frozen_inputs')
                or view.reference(session.generation.artifact.parent) != frozen.get('frozen_view')):
            raise ValueError('publication frozen view differs from generation')
        record.update(input_mode='frozen', budget_scope='frozen-consumer',
            frozen_view=view.reference(session.output), frozen_inputs=view.summary)
        record = rebase_publication(record, session.output, session.output)
    return record, manifest, selector


def _validate(session, record: dict, *, committed=None) -> None:
    if (not isinstance(record, dict)
            or record.get('format') != _FORMAT or record.get('verified') is not False):
        raise ValueError('incompatible GPE publication')
    report = Report.from_dict(record['report'])
    expected, _, selector = _record(session, report, origins=record['origins'],
                                    include_details='case_details' in record)
    if committed is None:
        committed = json.loads((session.output / 'candidate.json').read_bytes())
    if (record != expected
            or committed != record
            or json.loads((session.output / 'selector.json').read_bytes()) != selector
            or cached_sha256(session.output / 'candidate.brgm')
            != record['candidate_manifest']['sha256']):
        raise ValueError('published GPE candidate identity mismatch')


def _withdraw_invalid(session) -> None:
    # A stale caller does not own a newer committed publication. Authenticate
    # that publication independently before deciding whether it needs cleanup.
    try:
        record = json.loads((session.output / 'candidate.json').read_bytes())
        _validate(session, record, committed=record)
    except (ValueError, KeyError, TypeError, OSError):
        withdraw(session)


def publish(session, report: Report) -> dict:
    """Atomically bind the exact evaluated artifact and direct descriptor selector."""
    replacing = False
    try:
        record, manifest, selector = _record(session, report)
        session.output.mkdir(parents=True, exist_ok=True)
        replacing = True
        _atomic(session.output / 'candidate.brgm', manifest)
        _atomic(session.output / 'selector.json', _json(selector))
        _atomic(session.output / 'candidate.json', _json(record))
        return record
    except (ValueError, KeyError, TypeError, OSError):
        if replacing:
            # A failed replacement may have mixed old and new sidecars.
            withdraw(session)
        else:
            _withdraw_invalid(session)
        raise


def validate_publication(session, record: dict) -> None:
    """Reject stale callers, withdrawing only invalid committed publication files."""
    try:
        _validate(session, record)
    except (ValueError, KeyError, TypeError, OSError):
        _withdraw_invalid(session)
        raise
