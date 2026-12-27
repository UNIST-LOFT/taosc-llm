"""Deterministic, read-only discovery within a host-selected case population."""
from __future__ import annotations

import operator
import re

from binradar.binradar_taosc_predicates import REGISTER_TO_VAR, wrap64

from .evidence import project_case

COMPARISONS = {"eq": operator.eq, "ne": operator.ne, "lt": operator.lt,
               "le": operator.le, "gt": operator.gt, "ge": operator.ge}
SIMILAR_FEATURES = ("mutation_shape", "branch_pattern", "oracle", "candidate_outcome", "domain")
DISCOVERY_LIMIT = 64
CONTRAST_LIMIT = 6


def case_order(case_id):
    domain, _, number = case_id.partition(":")
    return domain, int(number) if number.isdecimal() else -1, case_id


def resolve_case(dataset, case_id):
    """Resolve prepared cases and the one sanctioned frozen-POC input."""
    from .dataset import _UnknownCase
    try:
        return dataset.case(case_id)
    except _UnknownCase:
        from .poc import poc_case
        case = poc_case(dataset)
        if case is not None and case['id'] == case_id:
            return case
        raise _UnknownCase('unknown scoped case id') from None


def _original_case(dataset, case, cache_dir):
    if case.get('source', {}).get('kind') == 'frozen-poc' and cache_dir is not None:
        from .poc import _cached_original
        original = _cached_original(dataset, case, cache_dir=cache_dir, execute=False)
        return {**case, 'observation': original['outcome']}
    return case


def _neutral_record(dataset, case, cache_dir=None, *, check=None):
    """Read the evaluator's authenticated p0 pool without executing or inventing states."""
    neutral = None
    if case['domain'] == 'system' and cache_dir is not None:
        from pathlib import Path
        from . import evaluation

        def resources():
            identity = evaluation._execution_context(dataset)
            root, seed = evaluation._concrete_cache(dataset, Path(cache_dir), identity)
            return root, seed, identity, evaluation._capture_metadata(dataset)

        root, seed, identity, metadata = evaluation._memo(dataset, 'discovery-cache', str(cache_dir), resources)
        producer = (evaluation._producer_metadata(dataset, identity['runtime'])
                    if type(case.get('source', {}).get('case_id')) is int else None)
        neutral = evaluation._case_result(dataset, case, None, 'p0', False, root,
                                          identity, metadata, producer, operation_check=check, seed=seed)
    case = _original_case(dataset, case, cache_dir)
    report = project_case(dataset, case, {'neutral_baseline': neutral} if neutral is not None else None)
    return {'case': case, 'evaluated': None, 'dataset': dataset, 'neutral': neutral, 'report': report}


def case_records(dataset, evaluation=None, *, cache_dir=None, check=None, cases=None, refresh=False):
    """A result admits only prepared cases or the authenticated frozen POC.

    Explicit cases constrain hydration, not authentication: the caller still owns
    a fresh dataset validation scope and every consumed capture is checked.
    """
    records = []
    if evaluation is None:
        items = ((case, None) for case in (dataset.cases() if cases is None else cases))
    else:
        selected = None if cases is None else {case['id'] for case in cases}
        items = ((resolve_case(dataset, item["case_id"]), item) for item in evaluation.get("cases", [])
                 if selected is None or item['case_id'] in selected)
    for case, evaluated in items:
        if check is not None:
            check()
        if evaluation is None:
            records.append(_neutral_record(dataset, case, cache_dir, check=check))
            continue
        case = _original_case(dataset, case, cache_dir)
        report = evaluated.get("report") if evaluated and not refresh else None
        records.append({"case": case, "evaluated": evaluated, "dataset": dataset,
                        "report": report if report is not None else project_case(dataset, case, evaluated,
                            descriptor=(evaluation or {}).get("descriptor"), predicate=(evaluation or {}).get("predicate"))})
    return records


def _capture(record):
    evaluated = record["evaluated"]
    return (evaluated if evaluated is not None else record.get('neutral') or record["case"]).get("capture")


def _states(dataset, record):
    if "states" not in record:
        from .evaluation import _snapshots
        capture = _capture(record)
        # Candidate states are evidence only after requested-vector authentication;
        # a valid representative capture alone does not establish equivalence.
        if ((record["evaluated"] is not None and record["report"]["activation"]["status"] == "unknown")
                or (record['evaluated'] is None and not record['report']['neutral_baseline']['compatible_control'])):
            record["states"] = None
            return None
        try:
            record["states"] = _snapshots(dataset, capture) if capture is not None else None
        except (ValueError, OSError, KeyError, TypeError):
            record["states"] = None
    return record["states"]


def _mutation(record):
    if "mutation" not in record:
        mutation = record["report"].get("mutation", {})
        if mutation.get("truncated") or any(write.get("value_truncated") for write in mutation.get("writes", [])):
            from .evidence import mutation_provenance
            mutation = mutation_provenance(record["dataset"], record["case"])
        record["mutation"] = mutation
    return record["mutation"]


def _feature(dataset, record, name):
    report = record["report"]
    if name == "mutation_shape":
        mutation = _mutation(record)
        writes = mutation.get("writes")
        if not isinstance(writes, list) or mutation.get("status") != "available":
            return None
        return tuple(tuple(write.get(k) for k in ("kind", "size", "value", "target_extent"))
                     for write in writes)
    if name == "branch_pattern":
        states = _states(dataset, record)
        return tuple(state.branch for state in states) if states is not None else None
    if name == "oracle":
        oracle = report.get("oracle", {})
        target = oracle.get("target")
        if target is None:
            return None
        return (oracle.get("oracle_id"), oracle.get("artifact_sha256"),
                tuple(target.get(k) for k in ("address", "source", "image", "offset")))
    if name == "candidate_outcome":
        outcome = report.get("candidate", {}).get("outcome", "unknown")
        return outcome if outcome != "unknown" else None
    if name == "domain":
        return report["domain"]
    raise ValueError("unknown similarity feature")


def _register_matches(dataset, record, request, integer):
    hit = request["hit"]
    if hit == "first_divergence":
        evaluated = record["evaluated"] or {}
        index, reference = evaluated.get("first_divergence"), evaluated.get("offline_reference")
        if index is None or reference is None:
            return False
        from .evaluation import _snapshots
        try:
            states = _snapshots(dataset, reference)[index:index + 1]
        except (ValueError, OSError, KeyError, TypeError):
            return False
    else:
        states = _states(dataset, record)
        if states is not None and hit == "first":
            states = states[:1]
    if not states:
        return False
    compare = COMPARISONS[request["op"]]
    slot = REGISTER_TO_VAR[request["register"]]
    matches = (compare(wrap64(state.registers[slot]), integer) for state in states)
    if hit == 'first_divergence':
        # This hit belongs to the reference, not the candidate preview.
        return next(matches)
    if hit == 'all':
        if not all(matches):
            return False
        index = 0
    else:
        index = next((i for i, matched in enumerate(matches) if matched), None)
        if index is None:
            return False
    record['_register_match'] = {'register': request['register'], 'hit_index': index}
    return True


def select_cases(dataset, records, domain="all", filters=None, same_as=None):
    """No arbitrary expression language or execution side effects in retrieval."""
    filters = filters or {}
    register = filters.get("register")
    # Validate even an empty population: invalid searches never succeed vacuously.
    if register:
        value = register["value"]
        integer = int(value) if re.fullmatch(r"-?(?:0|[1-9][0-9]*)", value) else None
        if integer is None or not -(1 << 63) <= integer < (1 << 63):
            raise ValueError("register comparison requires a signed 64-bit decimal integer")
    reference = None
    features = {}
    if same_as:
        reference = next((r for r in records if r["report"]["case_id"] == same_as["case_id"]), None)
        if reference is None:
            raise KeyError("similarity case is outside this result")
        features = {name: _feature(dataset, reference, name) for name in same_as["features"]}
        missing = [name for name, value in features.items() if value is None]
        if missing:
            raise ValueError("similarity reference has no evidence for: " + ", ".join(missing))
    selected = []
    for record in records:
        report = record["report"]
        if domain != "all" and report["domain"] != domain:
            continue
        candidate = report.get("candidate", {})
        neutral = report.get("neutral_baseline", {})
        pairs = (("candidate_outcome", candidate.get("outcome", "unknown")),
                 ("baseline_outcome", neutral.get("outcome", "unknown")),
                 ("activation", report.get("activation", {}).get("status", "unknown")))
        if any(name in filters and filters[name] != actual for name, actual in pairs):
            continue
        record.pop('_register_match', None)
        if register and not _register_matches(dataset, record, register, integer):
            continue
        mutation_filter = filters.get("mutation")
        if mutation_filter:
            writes = _mutation(record).get("writes", [])
            if not any(all(write.get(k) == value for k, value in mutation_filter.items()) for write in writes):
                continue
        if reference is not None:
            if record is reference or any(_feature(dataset, record, name) != value for name, value in features.items()):
                continue
        selected.append(record)
    return selected


def _observation_states(dataset, record):
    # Original-only outcomes cannot authenticate neutral slot values.
    if record['evaluated'] is None and not record['report'].get('neutral_baseline', {}).get('compatible_control'):
        return None
    return _states(dataset, record)


def _observation_value(state, slot):
    status = state.observation_status[slot]
    return status, state.observation_values[slot] if status == 0 else None


def _prepare_observations(dataset, records, predicate=None, *, check=None):
    """Revision-local display ranking; captures, not plan hints, ground contrasts.

    Linear in captured slots/hits. Retain only one opposite-outcome representative
    per full-register/hit key, never enumerate pairs or infer absent memory.
    """
    count = dataset.observation_binding()['count']
    if not count:
        return
    slots = dataset.observation_plan()['slots']
    requested = {int(slot) for slot in re.findall(r'\bo([0-9]+)\b', predicate or '')}
    first, varied, separated = [None] * count, [False] * count, [0] * count
    envelopes = {outcome: [[None, None, 0] for _ in range(count)]
                 for outcome in ('target_crash', 'normal')}
    comparable = {}
    contrasts = []
    for record in sorted(records, key=lambda item: case_order(item['report']['case_id'])):
        if check is not None:
            check()
        record.pop('_obs_contrast', None)
        states = _observation_states(dataset, record)
        if not states:
            continue
        report = record['report']
        outcome = report.get('candidate' if record['evaluated'] is not None else 'neutral_baseline', {}).get('outcome')
        for index, state in enumerate(states):
            if check is not None and index % 256 == 0:
                check()
            for slot in range(count):
                value = _observation_value(state, slot)
                if first[slot] is None:
                    first[slot] = value
                elif first[slot] != value:
                    varied[slot] = True
                if outcome in envelopes:
                    envelope = envelopes[outcome][slot]
                    envelope[2] |= 1 << value[0]
                    if value[0] == 0:
                        signed = wrap64(value[1])
                        envelope[0] = signed if envelope[0] is None else min(envelope[0], signed)
                        envelope[1] = signed if envelope[1] is None else max(envelope[1], signed)
            if outcome not in ('target_crash', 'normal'):
                continue
            key = (report['domain'], record['evaluated'] is not None, index, tuple(state.registers))
            population = comparable.setdefault(key, {})
            opposite = population.get('normal' if outcome == 'target_crash' else 'target_crash')
            if opposite is not None:
                other, other_state = opposite
                different = [slot for slot in range(count)
                             if _observation_value(state, slot) != _observation_value(other_state, slot)]
                if different:
                    for slot in different:
                        separated[slot] += 1
                    # Only the first comparable contrast per case is displayed.
                    if '_obs_contrast' not in record or '_obs_contrast' not in other:
                        contrasts.append((record, state, other, other_state, index, different))
                        record.setdefault('_obs_contrast', None)
                        other.setdefault('_obs_contrast', None)
            population.setdefault(outcome, (record, state))
    def distinguishes(slot):
        target, normal = envelopes['target_crash'][slot], envelopes['normal'][slot]
        if not target[2] or not normal[2]:
            return False
        return (not target[2] & normal[2] or
                target[2] == normal[2] == 1 and
                (target[1] < normal[0] or normal[1] < target[0]))

    roles = {'direct_fault': 0, 'control_dep': 1, 'addr_dep': 2}
    ranked = sorted(range(count), key=lambda slot: (
        slot not in requested, -separated[slot], not distinguishes(slot), not varied[slot],
        roles.get(slots[slot].get('slice_role'), 3)
            if isinstance(slots[slot].get('slice_role'), str) else 3, slot))[:16]
    selected = tuple(sorted(ranked))
    for record in records:
        record['_obs_slots'] = selected
    for record, state, other, other_state, index, different in contrasts:
        for target, counterpart, captured in ((record, other, other_state), (other, record, state)):
            if target.get('_obs_contrast') is None:
                target['_obs_contrast'] = {
                    'basis': 'actual_same_register_capture',
                    'case_id': counterpart['report']['case_id'], 'hit_index': index,
                    'differing_slots': [f'o{slot}' for slot in different[:16]],
                    'slots': _project_observations(captured, different[:16])}


def _project_observations(state, slots, *, include_all=False):
    """At most 16 selected values plus non-OK statuses; full retrieval is explicit."""
    selected = set(slots)
    return {f'o{slot}': {'status': status, 'valid': status == 0,
                        'value': str(wrap64(state.observation_values[slot])) if status == 0 else None}
            for slot, status in enumerate(state.observation_status)
            if include_all or slot in selected or status != 0}


def _preview_hits(record, states):
    """Keep register and slot previews aligned, with a query witness first."""
    first = record.get('_register_match', {}).get('hit_index', 0)
    if len(states) == 1:
        return (first,)
    contrast = record.get('_obs_contrast')
    second = contrast['hit_index'] if contrast else 0
    if second == first:
        second = 0 if first else 1
    return first, second


def relevant_registers(dataset, record, predicate):
    """Bounded examples from actual captures, never guessed register semantics."""
    match = record.get('_register_match')
    names = [match['register']] if match else []
    for name in REGISTER_TO_VAR:
        if name not in names and re.search(r"\b" + name + r"\b", predicate or ""):
            names.append(name)
            if len(names) == 6:
                break
    if not names:
        return None
    states = _observation_states(dataset, record)
    if not states:
        return None
    result = {'basis': 'candidate_capture' if record['evaluated'] is not None else 'neutral_capture',
              'hits': [{'hit_index': index, 'registers': {
                  name: str(wrap64(states[index].registers[REGISTER_TO_VAR[name]])) for name in names}}
                       for index in _preview_hits(record, states)]}
    if match:
        result['match'] = match
    if len(states) > 2:
        result['total_hits'] = len(states)
    return result
