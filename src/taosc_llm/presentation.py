"""Small model-facing examples over the full, private evidence reports.

The host reports remain authoritative. Omission here is not normal termination,
zero predicate activity, or a repair verdict.
"""
from __future__ import annotations

from pathlib import Path

from binradar.binradar_taosc_predicates import REGISTER_TO_VAR, wrap64

from .cases import _observation_states, case_order, case_records, relevant_registers
from .collection_metrics import _admission, _objective, selection_case_sets
from .evidence import classify_quality, project_case, summarize_quality


_VISIBLE = frozenset(('target_crash', 'normal'))
_DEFAULT_REGISTERS = 'rax rdi rsi rdx rcx'


def _outcome(observation):
    if observation.get('applicable', True) and observation.get('outcome') in _VISIBLE:
        return observation['outcome']
    return None


def _project_finding_stops(result, report, roles):
    for role in roles:
        if report.get(role, {}).get('finding_stopped') is True:
            result.setdefault('finding_stops', {})[role] = {'process_outcome': 'unknown'}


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
    _project_finding_stops(result, report, ('original_baseline', 'neutral_baseline', 'candidate'))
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


def _strided_cases(dataset, limit):
    # Stratify by (domain, lightweight baseline hint) so rare normals or rare
    # crashes are not drowned out by 99:1 class imbalance in large corpora.
    strata = {('system', 'crash'): [], ('system', 'normal'): [],
              ('function', 'crash'): [], ('function', 'normal'): []}
    for row in dataset._case_rows():
        domain = row['domain']
        if domain == 'function':
            capture = row.get('capture') or {}
            bucket = 'crash' if capture.get('same_crash') is True else 'normal'
        else:
            obs = row.get('observation') or {}
            bucket = 'normal' if obs.get('exit') == 'ok' else 'crash'
        strata[(domain, bucket)].append(row)
    nonempty = [rows for rows in strata.values() if rows]
    if not nonempty or limit <= 0:
        return []
    for rows in nonempty:
        rows.sort(key=lambda row: case_order(row['id']))
    # Water-filling quota allocation: small strata take all their rows, larger
    # strata split the remaining budget evenly.
    quotas = [0] * len(nonempty)
    remaining = limit
    active = list(range(len(nonempty)))
    while active and remaining > 0:
        share = max(1, remaining // len(active))
        next_active = []
        for idx in active:
            if remaining <= 0:
                break
            room = len(nonempty[idx]) - quotas[idx]
            take = min(room, share, remaining)
            quotas[idx] += take
            remaining -= take
            if quotas[idx] < len(nonempty[idx]):
                next_active.append(idx)
        active = next_active
    sampled = []
    for rows, quota in zip(nonempty, quotas):
        if not quota:
            continue
        if quota >= len(rows):
            sampled.extend(rows)
        elif quota == 1:
            sampled.append(rows[len(rows) // 2])
        else:
            # Include both ends, even when only a late case distinguishes a slot.
            sampled.extend(rows[round(i * (len(rows) - 1) / (quota - 1))] for i in range(quota))
    return sampled


def _threshold_gap(targets, normals, nt, nn, *, higher):
    # Sweep tied cutoffs together, in units of 1/(nt*nn). Any hit crossing the
    # tail triggers repair in both generic guards and CWE-805 safe inequalities.
    endpoint = int(higher)
    changes = {}
    for ranges, weight in ((targets, nn), (normals, -nt)):
        for bounds in ranges:
            value = bounds[endpoint]
            changes[value] = changes.get(value, 0) + weight
    gap = best = 0
    for value in sorted(changes, reverse=higher):
        gap += changes[value]
        best = max(best, gap)
    return best


def _separation_hint(name, targets, normals, invalid, nt, nn):
    # With mixed hits, any-valid and all-valid are distinct case-level tests.
    validity = len(targets) * nn - len(normals) * nt
    all_valid = invalid[1] * nt - invalid[0] * nn
    if abs(all_valid) > abs(validity):
        validity = all_valid
    higher = _threshold_gap(targets, normals, nt, nn, higher=True)
    lower = _threshold_gap(targets, normals, nt, nn, higher=False)
    best = max(abs(validity), higher, lower)
    score = round(best / (nt * nn), 4)
    if not score:
        return None
    if best == abs(validity):
        direction = 'more_valid_on_targets' if validity > 0 else 'more_invalid_on_targets'
    elif higher == lower:
        direction = 'mixed'
    else:
        direction = 'higher_on_targets' if higher > lower else 'lower_on_targets'
    hint = {'operand': name, 'kind': 'slot' if name.startswith('o') else 'register',
            'separation_score': score, 'direction_hint': direction}
    for group, ranges in (('target', targets), ('normal', normals)):
        hint[group + '_valid_cases'] = len(ranges)
        hint[group + '_min'] = str(min(lo for lo, _ in ranges)) if ranges else None
        hint[group + '_max'] = str(max(hi for _, hi in ranges)) if ranges else None
    return hint


def corpus_separation_hints(dataset, *, cache_dir=None, address_like=(), max_samples=256, max_hints=12,
                            initial_records=()):
    """Rank scalar contrasts, never treating original-only outcomes as neutral evidence."""
    from .model_policy import _address_literal

    sampled = _strided_cases(dataset, max_samples)
    # Reuse the inline examples' authenticated records within this validation scope.
    if initial_records:
        known = {record['case']['id']: record for record in initial_records}
        records = [known[row['id']] for row in sampled if row['id'] in known]
        missing = [row for row in sampled if row['id'] not in known]
        # In a cold context without a concrete producer, original-only rows
        # cannot supply neutral hits. They still count toward the sample size.
        if missing and (cache_dir is None or (not dataset.manifest['sources'].get('concrete_run')
                                             and not Path(cache_dir).is_dir())):
            missing = [row for row in missing if row.get('capture')]
        if missing:
            records.extend(case_records(dataset, cases=missing, cache_dir=cache_dir))
    else:
        records = case_records(dataset, cases=sampled, cache_dir=cache_dir)
    captures = []
    nt = nn = 0
    for record in records:
        neutral = record['report']['neutral_baseline']
        if neutral.get('compatible_control') is not True or neutral['capture']['status'] != 'complete':
            continue
        states = _observation_states(dataset, record)
        if not states:
            continue
        outcome = _outcome(neutral)
        nt += outcome == 'target_crash'
        nn += outcome == 'normal'
        captures.append((outcome, states))
    result = {'basis': 'sampled_neutral_captures_not_oracle', 'sampled_cases': len(sampled),
              'sampled_targets': nt, 'sampled_normals': nn, 'operands': []}
    if not nt or not nn:
        return result

    cwe = dataset.patch_format == 'ERM CWE-805'
    excluded = {'rsp', 'rbp', *address_like}
    operands = [(name, index, False) for name, index in REGISTER_TO_VAR.items() if name not in excluded]
    for slot in dataset.observation_plan()['slots']:
        name = f"o{slot['id']}"
        if name not in excluded and slot.get('semantic_kind') != 'pointer':
            operands.append((name, slot['id'], True))
    columns = {name: ([], [], [0, 0]) for name, _, _ in operands}
    for outcome, states in captures:
        ranges = {}
        invalid = set()
        for state in states:
            # Most scalars are below every allocation. Avoid rescanning the
            # full clamp vector for each of those registers and slots.
            if cwe:
                lowest = min((a for a, b in state.clamps if a < b), default=1 << 64)
            for name, index, slot in operands:
                if name not in columns:
                    continue
                if slot and state.observation_status[index]:
                    invalid.add(name)
                    continue
                raw = state.observation_values[index] if slot else state.registers[index]
                value = raw & ((1 << 64) - 1) if cwe else wrap64(raw)
                if _address_literal(value) or (cwe and value >= lowest and
                                               any(a <= value < b for a, b in state.clamps)):
                    # Even an unclassified capture can disqualify an entire column.
                    del columns[name]
                    continue
                if outcome is None:
                    continue
                bounds = ranges.get(name)
                if bounds is None:
                    ranges[name] = [value, value]
                elif value < bounds[0]:
                    bounds[0] = value
                elif value > bounds[1]:
                    bounds[1] = value
        # A partially unavailable slot contributes only its valid hits, once per case.
        if outcome is not None:
            group = int(outcome == 'normal')
            for name, bounds in ranges.items():
                if name in columns:
                    columns[name][group].append(bounds)
            for name in invalid:
                if name in columns:
                    columns[name][2][group] += 1
    hints = result['operands']
    for name, (targets, normals, invalid) in columns.items():
        hint = _separation_hint(name, targets, normals, invalid, nt, nn)
        if hint:
            hints.append(hint)
    hints.sort(key=lambda hint: (-hint['separation_score'], hint['operand']))
    del hints[max_hints:]
    return result


def _observations(dataset, record, predicate):
    """Project captured scalar slots; absent/non-OK payloads are never zeros."""
    from .cases import _prepare_observations, _preview_hits, _project_observations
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
    _project_finding_stops(result, report, (basis, 'neutral_baseline') if basis == 'candidate' else (basis,))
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
    admission = _admission(case_sets)
    result = {'objective': _objective(evaluation, case_sets), 'diagnostics': diagnostics,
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
    _project_finding_stops(result, report, ('original_baseline', 'neutral_baseline'))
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
