"""Small model-facing examples over the full, private evidence reports.

The host reports remain authoritative. Omission here is not normal termination,
zero predicate activity, or a repair verdict.
"""
from __future__ import annotations

from binradar.binradar_taosc_predicates import REGISTER_TO_VAR, wrap64

from .cases import case_order, case_records, relevant_registers
from .collection_metrics import candidate_admission, selection_case_sets, selection_objective
from .evidence import classify_quality, project_case, summarize_quality


_VISIBLE = frozenset(('target_crash', 'normal'))
_DEFAULT_REGISTERS = 'rax rdi rsi rdx rcx'


def _outcome(observation):
    if observation.get('applicable', True) and observation.get('outcome') in _VISIBLE:
        return observation['outcome']
    return None


def _mutation(report):
    mutation = report.get('mutation', {})
    if mutation.get('status') != 'available' or not mutation.get('writes'):
        return None
    writes = []
    for write in mutation['writes'][:3]:
        item = {key: write[key] for key in ('kind', 'size', 'target_extent') if key in write}
        value = write.get('value')
        if isinstance(value, str):
            if len(value) <= 128:
                item['value'] = value
            else:
                item['value_prefix'] = value[:128]
        elif isinstance(write.get('value_prefix'), str):
            item['value_prefix'] = write['value_prefix'][:128]
        writes.append(item)
    result = {'basis': 'ordered_input_writes_not_full_state', 'writes': writes}
    total = mutation.get('total_writes', len(mutation['writes']))
    if total > len(writes):
        result['total_writes'] = total
    return result


def compact_case(dataset, report, *, predicate=None):
    """Explicit case detail without private identities or outcome placeholders.

    State retrieval belongs to the caller: a report alone cannot authenticate a
    candidate capture, and must never substitute prepared registers for it.
    """
    result = {'case_id': report['case_id']}
    for role in ('original_baseline', 'neutral_baseline', 'candidate'):
        observation = report.get(role, {})
        outcome = observation.get('outcome') if observation.get('applicable', True) else None
        if outcome in ('target_crash', 'normal', 'other_crash'):
            result[role] = outcome
    quality = report.get('quality') or classify_quality(report)
    result['quality'] = {key: quality[key] for key in ('category', 'reasons', 'branch_difference') if key in quality}
    activation = report.get('activation', {})
    if activation.get('status') in ('fired', 'not_fired', 'zero_hits', 'trapped'):
        result['activation'] = {key: activation[key] for key in
                                ('status', 'original_hits', 'repair_hits', 'trap_hits')
                                if activation.get(key) is not None}
    mutation = _mutation(report)
    if mutation is not None:
        result['mutation'] = mutation
    return result


def _registers(dataset, record, predicate):
    # Preserve actual numeric values; these are machine registers, not inferred
    # pointers, lengths or source-language types. Bound even a large predicate.
    import re
    names = [name for name in REGISTER_TO_VAR
             if re.search(r'\b' + name + r'\b', predicate or _DEFAULT_REGISTERS)][:6]
    if not names:
        return None
    if record['evaluated'] is None and not record['report'].get('neutral_baseline', {}).get('compatible_control'):
        return None
    registers = relevant_registers(dataset, record, ' '.join(names))
    if registers is None or not registers['hits']:
        return None
    result = {'basis': 'candidate_capture' if record['evaluated'] is not None else 'neutral_capture',
              'hits': registers['hits']}
    if registers['truncated']:
        result['total_hits'] = registers['total_hits']
    return result


def _observations(dataset, record, predicate):
    """Project only captured scalar slots; never follow captured pointers."""
    import re
    from .cases import _states
    states = _states(dataset, record)
    if not states or not states[0].observation_status:
        return None
    requested = {int(slot) for slot in re.findall(r"\bo([0-9]+)\b", predicate or "")}
    slots = sorted(requested)[:6] if requested else list(range(min(6, len(states[0].observation_status))))
    hits = [{"hit_index": index, "slots": {f"o{slot}": {
        "status": state.observation_status[slot],
        "valid": state.observation_status[slot] == 0,
        "value": str(wrap64(state.observation_values[slot]))
            if state.observation_status[slot] == 0 else None}
        for slot in slots}} for index, state in enumerate(states[:2])]
    return {"basis": "candidate_capture" if record["evaluated"] is not None else "neutral_capture",
            "hits": hits, "total_hits": len(states)}


def _basis(record):
    report = record['report']
    if record['evaluated'] is not None:
        # An evaluated unknown/other fault is never an old-baseline success.
        return 'candidate', _outcome(report.get('candidate', {}))
    neutral = report.get('neutral_baseline', {})
    if neutral.get('outcome') != 'unknown':
        return 'neutral_baseline', _outcome(neutral)
    return 'original_baseline', _outcome(report.get('original_baseline', {}))


def _features(record):
    report = record['report']
    writes = report.get('mutation', {}).get('writes', [])
    shape = tuple(tuple(write.get(key) for key in ('kind', 'size', 'value', 'value_prefix', 'target_extent'))
                  for write in writes)
    return (report.get('domain'), shape, report.get('activation', {}).get('status'))


def _representatives(records):
    """Deterministic diversity across domains, mutation shapes and activity."""
    remaining = sorted(records, key=lambda record: case_order(record['report']['case_id']))
    selected, seen = [], [set(), set(), set()]
    while remaining and len(selected) < 3:
        def novelty(record):
            return sum(weight for weight, feature, known in zip((4, 2, 1), _features(record), seen)
                       if feature not in known)
        index = max(range(len(remaining)), key=lambda index: novelty(remaining[index]))
        record = remaining.pop(index)
        selected.append(record)
        for feature, known in zip(_features(record), seen):
            known.add(feature)
    return selected


def _example(dataset, record, predicate):
    report = record['report']
    basis, outcome = _basis(record)
    result = {'case_id': report['case_id'], 'basis': basis, 'outcome': outcome}
    if basis == 'candidate':
        neutral = report.get('neutral_baseline', {})
        if neutral.get('compatible_control') is True and _outcome(neutral) is not None:
            result['neutral_baseline'] = neutral['outcome']
        activation = report.get('activation', {}).get('status')
        if activation in ('fired', 'not_fired', 'zero_hits', 'trapped'):
            result['activation'] = activation
    registers = _registers(dataset, record, predicate)
    if registers is not None:
        result['registers'] = registers
    observations = _observations(dataset, record, predicate)
    if observations is not None:
        result['observations'] = observations
    mutation = _mutation(report)
    if mutation is not None:
        result['mutation'] = mutation
    return result


def sample_cases(dataset, records, *, predicate=None):
    """At most three target-crash and three actual normal examples, never pages."""
    groups = {'crash': [], 'non_crash': []}
    for record in records:
        _, outcome = _basis(record)
        if outcome in _VISIBLE:
            groups['crash' if outcome == 'target_crash' else 'non_crash'].append(record)
    return {key: [_example(dataset, record, predicate) for record in _representatives(group)]
            for key, group in groups.items()}


def _counterexample(dataset, record, predicate, *, diagnostic=False, branch=False):
    report = record['report']
    result = _example(dataset, record, predicate)
    # Other faults and unknown outcomes stay visible without fault PCs.
    result.update(basis='candidate', outcome=report.get('candidate', {}).get('outcome', 'unknown'))
    neutral = report.get('neutral_baseline', {})
    if neutral.get('compatible_control') is True:
        result['neutral_baseline'] = neutral.get('outcome', 'unknown')
    if diagnostic:
        quality = report.get('quality') or classify_quality(report)
        result['category'] = quality['category']
        if quality['reasons']:
            result['reasons'] = quality['reasons']
    if branch:
        comparison = report['branch_comparison']
        result['branch_difference'] = {key: comparison[key] for key in
            ('basis', 'first_difference', 'neutral_branch', 'candidate_branch', 'neutral_hits', 'candidate_hits')
            if key in comparison}
    return result


def feedback(dataset, evaluation):
    """Observed target/branch objective, separate from strict-quality diagnostics.

    Target failures use actual candidate outcomes; branch failures require the
    shared authenticated comparison. Every example group is bounded to three.
    Raw reports, capture identities and observed fault addresses remain private.
    """
    records = case_records(dataset, evaluation)
    case_sets = selection_case_sets(evaluation)
    groups = {key: [] for key in ('crash_regressions', 'other_crashes', 'same_branch_other_crashes',
                                  'unavailable', 'baseline_gaps', 'unproven')}
    for record in records:
        quality = record['report'].get('quality') or classify_quality(record['report'])
        for facet in quality['facets']:
            if facet in groups:
                groups[facet].append(record)
    predicate = evaluation.get('predicate')
    def examples(group, **options):
        return [_counterexample(dataset, record, predicate, **options)
                for record in _representatives(group)]
    quality = summarize_quality(record['report'] for record in records)
    diagnostics = {
        'quality': quality,
        'examples': {key: examples(group, diagnostic=True) for key, group in groups.items() if group},
    }
    if quality['status'] in ('incomplete', 'unproven') or any(
            groups[key] for key in ('unavailable', 'baseline_gaps', 'unproven')):
        diagnostics['warning'] = (
            'Limited evidence: missing candidate observations, unmatched controls or unproven repair. '
            'These are diagnostic limitations, not selection penalties; missing data is not success.')
    admission = candidate_admission(evaluation)
    result = {'objective': selection_objective(evaluation), 'diagnostics': diagnostics,
              'admission': {key: admission[key] for key in ('status', 'predicate_traps')}}
    for public, private in (('missed_target_crashes', 'target_crashes'),
                            ('branch_regressions', 'branch_regressions'),
                            ('predicate_traps', 'predicate_traps')):
        group = [record for record in records if record['report']['case_id'] in case_sets[private]]
        result[public] = {'count': len(case_sets[private]),
                          'examples': examples(group, branch=private == 'branch_regressions')}
    return result


def poc_example(dataset, private_observation):
    """The real original POC and its separately labeled neutral captured state."""
    original = private_observation.get('original', {}).get('outcome')
    case = {**private_observation['case'],
            'observation': original if isinstance(original, dict) else {}}
    neutral = private_observation.get('neutral') or {}
    evaluated = {**neutral, 'descriptor': 'p0', 'neutral_baseline': neutral}
    report = project_case(dataset, case, evaluated, descriptor='p0')
    result = {'case_id': case['id'], 'subject': {key: private_observation['subject'][key]
                          for key in ('program', 'args', 'input_bytes')
                          if key in private_observation.get('subject', {})}}
    if type(neutral.get('total_hits')) is int:
        result['patch_hits'] = neutral['total_hits']
    for role in ('original_baseline', 'neutral_baseline'):
        outcome = _outcome(report.get(role, {}))
        if outcome is not None:
            result[role] = outcome
    registers = _registers(dataset, {'case': case, 'evaluated': evaluated, 'report': report}, None)
    if registers is not None:
        registers['basis'] = 'neutral_capture'
        result['registers'] = registers
    observations = _observations(dataset, {'case': case, 'evaluated': evaluated, 'report': report}, None)
    if observations is not None:
        observations['basis'] = 'neutral_capture'
        result['observations'] = observations
    note = private_observation.get('note')
    if note:
        # The collector owns concise, sanitized material limitations.
        result['warning'] = note
    elif original is None:
        result['warning'] = 'Original POC observation is missing; shown registers are neutral, not original state.'
    elif any(report.get(role, {}).get('outcome') in ('normal', 'other_crash')
             for role in ('original_baseline', 'neutral_baseline')):
        result['warning'] = ('POC executions do not consistently reproduce the configured target; '
                             'site values alone do not prove repair.')
    return result
