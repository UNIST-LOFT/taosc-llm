"""Small model-facing examples over the full, private evidence reports.

The host reports remain authoritative. Omission here is not normal termination,
zero predicate activity, or a repair verdict.
"""
from __future__ import annotations

from binradar.binradar_taosc_predicates import REGISTER_TO_VAR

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


def observation_inventory(dataset, records):
    """Allowlisted structural provenance, never private addresses or annotations."""
    import re
    from .cases import _observation_states
    slots = dataset.observation_plan()['slots']
    if not slots:
        return []
    captured = False
    non_ok = [False] * len(slots)
    for record in records:
        for state in _observation_states(dataset, record) or ():
            captured = True
            for slot, status in enumerate(state.observation_status):
                non_ok[slot] |= status != 0
    inventory = []
    hints = {'semantic_kind': {'scalar', 'size_or_index', 'pointer', 'enum_or_flags', 'scalar_signed'},
             'slice_role': {'direct_fault', 'control_dep', 'addr_dep', 'none'},
             'meta_op': {'obj_size', 'obj_remaining', 'is_live', 'obj_offset'}}
    for slot in slots:
        item = {key: slot[key] for key in ('id', 'kind', 'width', 'signed')}
        root = slot.get('root', {}) if slot['kind'] != 'global' else {'kind': 'global'}
        kind = root.get('kind')
        if kind in ('reg', 'stack', 'global', 'alloc_site'):
            anchor = {'kind': kind}
            if kind == 'reg' and root.get('reg') in REGISTER_TO_VAR:
                anchor['reg'] = root['reg']
            elif kind == 'stack' and type(root.get('offset')) is int:
                anchor['offset'] = root['offset']
            elif kind == 'alloc_site' and root.get('selection') == 'last':
                anchor['selection'] = 'last'
                site = root.get('site_pc')
                if type(site) is int and 0 <= site < 1 << 64:
                    anchor['site_pc'] = hex(site)
                elif isinstance(site, str) and re.fullmatch(r'0x[0-9a-fA-F]{1,16}', site):
                    anchor['site_pc'] = hex(int(site, 16))
            item['anchor'] = anchor
        item['deref_offsets'] = slot.get('offsets', [])
        label = slot.get('label')
        if (isinstance(label, str) and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,47}', label)
                and not re.search(r'(?:[0-9a-fA-F]{12}|[0-9]{8}|0[xX][0-9a-fA-F]+)', label)):
            item['label'] = label
        for key, allowed in hints.items():
            if isinstance(slot.get(key), str) and slot[key] in allowed:
                item[key] = slot[key]
        if type(slot.get('nullable_observed')) is bool:
            item['nullable_observed'] = slot['nullable_observed']
        item['capture_non_ok_observed'] = non_ok[slot['id']] if captured else None
        inventory.append(item)
    return inventory


def _observations(dataset, record, predicate):
    """Project captured scalar slots; absent/non-OK payloads are never zeros."""
    from .cases import _observation_states, _prepare_observations, _preview_hits, _project_observations
    states = _observation_states(dataset, record)
    if not states or not states[0].observation_status:
        return None
    if '_obs_slots' not in record:
        _prepare_observations(dataset, [record], predicate)
    contrast = record.get('_obs_contrast')
    indices = _preview_hits(record, states)
    result = {'basis': 'candidate_capture' if record['evaluated'] is not None else 'neutral_capture',
              'hits': [{'hit_index': index, 'slots': _project_observations(states[index], record['_obs_slots'])}
                       for index in indices],
              'total_hits': len(states), 'total_slots': len(states[0].observation_status)}
    if contrast:
        result['same_register_contrast'] = contrast
    return result


def _basis(record):
    report = record['report']
    if record['evaluated'] is not None:
        # An evaluated unknown/other fault is never an old-baseline success.
        candidate = report.get('candidate', {})
        if candidate.get('applicable', True) and candidate.get('outcome') == 'other_crash':
            return 'candidate', 'other_crash'
        return 'candidate', _outcome(candidate)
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
    registers = relevant_registers(dataset, record, predicate or _DEFAULT_REGISTERS)
    if registers is not None:
        result['registers'] = registers
    observations = _observations(dataset, record, predicate)
    if observations is not None:
        result['observations'] = observations
    mutation = _mutation(report)
    if mutation is not None:
        result['mutation'] = mutation
    return result


def sample_cases(dataset, records, *, predicate=None, check=None, population=None, include_other_crashes=False):
    """Up to three examples per outcome; other crashes are a separate diagnostic."""
    from .cases import _prepare_observations
    _prepare_observations(dataset, records if population is None else population, predicate, check=check)
    groups = {'crash': [], 'non_crash': []}
    if include_other_crashes:
        groups['other_crashes'] = []
    for record in records:
        _, outcome = _basis(record)
        if outcome in _VISIBLE:
            groups['crash' if outcome == 'target_crash' else 'non_crash'].append(record)
        elif include_other_crashes and outcome == 'other_crash':
            groups['other_crashes'].append(record)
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


def feedback(dataset, evaluation, *, check=None, verify_witnesses=False):
    """Count the whole host result, but open captures only for selected examples.

    Target failures use actual candidate outcomes; branch failures require the
    shared authenticated comparison. Every example group is bounded to three.
    Raw reports, capture identities and observed fault addresses remain private.
    """
    from .cases import _prepare_observations
    from .evaluation import _snapshots
    case_sets = selection_case_sets(evaluation)
    records = evaluation['cases']
    groups = {key: [] for key in ('crash_regressions', 'other_crashes', 'same_branch_other_crashes',
                                  'unavailable', 'baseline_gaps', 'unproven')}
    for record in records:
        if check is not None:
            check()
        quality = record['report'].get('quality') or classify_quality(record['report'])
        for facet in quality['facets']:
            if facet in groups:
                groups[facet].append(record)
    objectives = {'missed_target_crashes': 'target_crashes', 'branch_regressions': 'branch_regressions',
                  'predicate_traps': 'predicate_traps'}
    selected = {key: _representatives(group) for key, group in groups.items() if group}
    for public, private in objectives.items():
        selected[public] = _representatives(row for row in records if row['case_id'] in case_sets[private])
    witnesses = {item['case_id']: item for group in selected.values() for item in group}
    # Preserve opposite-outcome contrast without reading every successful case.
    if case_sets['target_crashes'] and dataset.observation_binding()['count']:
        for row in _representatives(row for row in records if row['report']['candidate']['outcome'] == 'normal'):
            witnesses[row['case_id']] = row
    hydrated = case_records(dataset, {**evaluation, 'cases': witnesses.values()}, check=check)
    if verify_witnesses:
        # Retained outcomes are historical, not a fresh evaluation. Recheck
        # every complete capture behind selected activity/comparison claims.
        for item in witnesses.values():
            for observation in (item, item.get('neutral_baseline') or {}):
                for key in ('capture', 'offline_reference'):
                    capture = observation.get(key)
                    if capture is not None and capture.get('complete') is True:
                        if check is not None:
                            check()
                        _snapshots(dataset, capture)
    predicate = evaluation.get('predicate')
    _prepare_observations(dataset, hydrated, predicate, check=check)
    by_id = {record['report']['case_id']: record for record in hydrated}
    def examples(key, **options):
        return [_counterexample(dataset, by_id[item['case_id']], predicate, **options) for item in selected[key]]
    quality = summarize_quality(record['report'] for record in records)
    diagnostics = {
        'quality': quality,
        'examples': {key: examples(key, diagnostic=True) for key in groups if key in selected},
    }
    if quality['status'] in ('incomplete', 'unproven') or any(
            groups[key] for key in ('unavailable', 'baseline_gaps', 'unproven')):
        diagnostics['warning'] = (
            'Limited evidence: missing candidate observations, unmatched controls or unproven repair. '
            'These are diagnostic limitations, not selection penalties; missing data is not success.')
    admission = candidate_admission(evaluation)
    result = {'objective': selection_objective(evaluation), 'diagnostics': diagnostics,
              'admission': {key: admission[key] for key in ('status', 'predicate_traps')}}
    for public, private in objectives.items():
        result[public] = {'count': len(case_sets[private]),
                          'examples': examples(public, branch=private == 'branch_regressions')}
    return result


def poc_example(dataset, private_observation, *, records=()):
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
    from .cases import _prepare_observations
    record = {'case': case, 'evaluated': evaluated, 'report': report}
    _prepare_observations(dataset, [*records, record])
    registers = relevant_registers(dataset, record, _DEFAULT_REGISTERS)
    if registers is not None:
        registers['basis'] = 'neutral_capture'
        result['registers'] = registers
    observations = _observations(dataset, record, None)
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
