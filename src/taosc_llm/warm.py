"""Run-local synthesis population. Warming never edits a prepared dataset."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_OUTCOMES = ('normal', 'target_crash', 'other_crash', 'unknown')


@dataclass(frozen=True)
class WarmScope:
    excluded: frozenset[str]
    poc_case_id: str | None
    summary: dict


def scope_fields(dataset) -> dict:
    """Detach the scope summary, never expose host paths or the excluded inputs."""
    scope = getattr(dataset, '_warm_scope', None)
    if scope is None:
        return {}
    from .dataset import _copy_json
    return {'synthesis_scope': _copy_json(scope.summary)}


def warm_population(result: dict) -> dict:
    """Retain only identifiers and original labels, not warm capture payloads."""
    budget = result.get('warm_budget')
    rows = result.get('cases')
    if not isinstance(budget, dict) or not isinstance(rows, list):
        raise ValueError('missing warm budget or case inventory')
    ids = []
    skipped = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('invalid warm case')
        case_id = row.get('case_id')
        if row.get('domain') != 'system' or not isinstance(case_id, str) or not case_id.startswith('system:'):
            raise ValueError('invalid warm system case')
        ids.append(case_id)
        if row.get('reason') == 'warm-timeout':
            if (row.get('status') != 'unavailable' or row.get('source') != 'unavailable'
                    or any(row.get(key) is not None for key in ('capture', 'outcome', 'branches'))):
                raise ValueError('warm-timeout cannot carry execution evidence')
            report = row.get('report')
            original = report.get('original_baseline') if isinstance(report, dict) else None
            if not isinstance(original, dict) or original.get('outcome') not in _OUTCOMES:
                raise ValueError('invalid warm-timeout baseline')
            skipped[case_id] = original['outcome']
    poc = budget.get('poc_case_id')
    functions = budget.get('function_cases')
    if (len(set(ids)) != len(ids) or (poc is not None and poc not in ids)
            or type(functions) is not int or functions < 0
            or budget.get('completed_cases') != len(ids) - len(skipped)
            or budget.get('unstarted_cases') != len(skipped)
            or budget.get('timed_out') is not bool(skipped)
            or budget.get('unstarted_by_outcome') != dict(Counter(skipped.values()))):
        raise ValueError('warm budget disagrees with case inventory')
    # The original PoC is a mandatory synthesis obligation even when the
    # budget elapsed before the first worker could start.
    skipped.pop(poc, None)
    return {'system_ids': ids, 'poc_case_id': poc, 'function_cases': functions, 'excluded': skipped}


def _inventory(view):
    from .dataset import _case_rows
    from .poc import poc_case

    poc = poc_case(view)
    poc_id = poc['id'] if poc is not None else None
    system = [case['id'] for case in _case_rows(view, 'system')]
    if poc_id is not None and poc_id not in system:
        system.append(poc_id)
    return system, poc_id, len(_case_rows(view, 'function'))


def bind_population(dataset, population: dict, warm_input_sha256: str) -> dict:
    """Only mutation rows and analysis may differ after a concrete-only warm."""
    from .dataset import _case_rows
    from .evaluation import _concrete_digest, _execution_context, _warm_input_digest

    with dataset.read_validation() as view:
        system, poc_id, functions = _inventory(view)
        context = _concrete_digest(view, _execution_context(view))
        if (system != population['system_ids'] or poc_id != population['poc_case_id']
                or _warm_input_digest(context, _case_rows(view, 'system')) != warm_input_sha256):
            raise ValueError('warm inputs disagree with the frozen concrete inventory or execution context')
    return {**population, 'function_cases': functions}


def bind_epoch(pool, epoch_id: str, *, expected_scope: str | None = None) -> WarmScope:
    """Bind a GPE consumer to a sealed epoch, never the growing pool inventory.

    This is a separate contract from bind_population's strict legacy dataset
    equality. Existing handles may require their exact prior scope digest.
    """
    epoch = pool.epoch(epoch_id)
    if expected_scope is not None and epoch.scope_digest != expected_scope:
        raise ValueError('epoch scope differs from the pinned consumer handle')
    exclusions = epoch.exclusions
    excluded = frozenset(item['case_id'] for item in exclusions)
    system_excluded = sum(item['domain'] == 'SYSTEM' for item in exclusions)
    function_excluded = sum(item['domain'] == 'FUNCTION' for item in exclusions)
    system, functions = len(epoch.system_ids), len(epoch.function_ids)
    return WarmScope(excluded, epoch.poc_case_id, {
        'scope_id': epoch.scope_digest, 'epoch_id': epoch.epoch_id,
        'generation_id': epoch.generation_id, 'reason': 'incremental-epoch',
        'total_cases': system + functions + len(excluded),
        'selected_cases': system + functions, 'function_cases': functions,
        'system_total': system + system_excluded, 'system_selected': system,
        'function_total': functions + function_excluded,
        'excluded_cases': len(excluded),
        'excluded_by_state': dict(Counter(item['state'] for item in exclusions)),
    })


def select_population(population: dict) -> dict:
    """Keep all function rows and the original PoC even after a cutoff."""
    return {**population, 'system_ids': [key for key in population['system_ids'] if key not in population['excluded']],
            'reason': 'warm-timeout', 'schema_version': 1}


def scope_summary(selection: dict) -> dict:
    from .dataset import canonical
    skipped = selection['excluded']
    included = len(selection['system_ids'])
    functions = selection['function_cases']
    counts = Counter(skipped.values())
    return {'scope_id': hashlib.sha256(canonical(selection)).hexdigest(),
            'total_cases': included + len(skipped) + functions,
            'selected_cases': included + functions, 'function_cases': functions,
            'system_total': included + len(skipped), 'system_selected': included,
            'excluded_cases': len(skipped), 'excluded_by_outcome': {name: counts[name] for name in _OUTCOMES},
            'reason': 'warm-timeout' if skipped else None}


def scoped_dataset(path: Path, scope_path: str, digest: str):
    """Bind one runner handoff to the original, untouched case inventory."""
    from .dataset import load_dataset

    raw = Path(scope_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('warm scope digest mismatch')
    payload = json.loads(raw)
    dataset = load_dataset(path)
    if not isinstance(payload, dict) or payload.get('dataset_id') != dataset.dataset_id:
        raise ValueError('warm scope identity mismatch')
    selection = payload.get('selection')
    if (not isinstance(selection, dict) or selection.get('schema_version') != 1
            or selection.get('reason') != 'warm-timeout' or not isinstance(selection.get('excluded'), dict)
            or any(label not in _OUTCOMES for label in selection['excluded'].values())):
        raise ValueError('invalid warm scope')
    excluded = frozenset(selection['excluded'])
    with dataset.read_validation() as view:
        system, poc_id, functions = _inventory(view)
        if (poc_id != selection.get('poc_case_id') or poc_id in excluded or not excluded.issubset(system)
                or selection.get('function_cases') != functions
                or selection.get('system_ids') != [key for key in system if key not in excluded]):
            raise ValueError('warm scope disagrees with the frozen population or PoC')
    object.__setattr__(dataset, '_warm_scope', WarmScope(excluded, poc_id, scope_summary(selection)))
    return dataset
