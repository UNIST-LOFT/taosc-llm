"""Captured-state behavior, not runtime execution, exercises the ranked pool."""
from itertools import product

import pytest
from binradar import binradar_taosc_predicates as predicates

from taosc_llm.family import parse_candidate
from taosc_llm.no_llm.model import SearchLimits
from taosc_llm.no_llm.observation_atoms import cwe_comparisons, rank_atoms
from taosc_llm.no_llm.space import Space


def slots(count, **overrides):
    result = [dict(id=index, kind="global", rva=index * 8, width=8,
                   signed=True, semantic_kind="scalar") for index in range(count)]
    for key, value in overrides.items():
        result[int(key)].update(value)
    return tuple(result)


def state(values, *, status=None):
    return predicates.CachedSnapshot(
        0, 0, (0,) * 16,
        observation_values=tuple(value & ((1 << 64) - 1) for value in values),
        observation_status=tuple(status if status is not None else (0,) * len(values)),
        observation_plan_crc32=123,
    )


def sparse_state(count, values, *, unavailable=()):
    payload, status = [0] * count, [0] * count
    for index, value in values.items():
        payload[index] = value
    for index, reason in unavailable:
        payload[index] = 0
        status[index] = reason
    return state(payload, status=status)


class Captures:
    def __init__(self, rows, bound_slots, targets, normals):
        self.states = tuple(rows)
        self.slots = bound_slots
        self.targets = targets
        self.normals = normals
        self.screened = []

    def branches(self, expression, rows=None):
        candidate = parse_candidate("ERM generic", expression, observation_count=len(self.slots))
        return tuple(predicates.evaluate_cached_branch(candidate.parsed, row)
                     for row in (self.states if rows is None else rows))

    def signature(self, expression):
        ones = bytearray((len(self.states) + 7) // 8)
        traps = bytearray(len(ones))
        for index, branch in enumerate(self.branches(expression)):
            if branch == 1:
                ones[index // 8] |= 1 << (index % 8)
            elif branch == 2:
                traps[index // 8] |= 1 << (index % 8)
        return bytes(ones), bytes(traps)

    def predict(self, expression):
        self.screened.append(expression)
        return self.signature(expression)

    def rank(self, **kwargs):
        arguments = dict(slots=self.slots, groups=(), states=self.states,
                         targets=self.targets, normals=self.normals,
                         limit=32, predict=self.predict)
        arguments.update(kwargs)
        return rank_atoms(**arguments)


def _cwe_state(values, *, request=0, status=None, clamps=((0, 0),) * 256):
    registers = [0] * 16
    registers[predicates.REGISTER_TO_VAR["rdx"]] = request
    return predicates.CachedSnapshot(
        0, 0, tuple(registers), clamps=clamps, observation_values=values,
        observation_status=status if status is not None else (0,) * len(values),
        observation_plan_crc32=123,
    )


def _cwe_predictions(bound, rows, targets, normals):
    result = {}
    for atom in cwe_comparisons(slots=bound, states=rows, targets=targets, normals=normals):
        parsed = parse_candidate("ERM CWE-805", atom, observation_count=len(bound)).parsed
        branches = tuple(predicates.evaluate_cached_branch(parsed, row) for row in rows)
        assert 2 not in branches
        result[parsed] = branches
    return result


def test_cwe_high_slot_preserves_exact_fit_without_tracked_allocations():
    # Neither the observation nor the request alone separates these rows.
    bound = slots(64, **{"63": {"semantic_kind": "size_or_index"}})
    rows = [_cwe_state((7,) * 63 + (size,), request=request)
            for size, request in ((9, 8), (8, 9), (8, 8), (9, 9), (1 << 63, 9))]
    rows.append(_cwe_state((7,) * 63 + (0,), request=8, status=(0,) * 63 + (1,)))
    targets = {f"case-{i}": (0,) * 100 + (1,) for i in range(100)}
    predictions = _cwe_predictions(bound, rows, targets, {"normal": (2, 3, 4)})
    expected = parse_candidate("ERM CWE-805", "valid(o63) && o63 >= s->rdx", observation_count=64)
    assert expected.parsed in tuple(predictions)[:3]
    assert predictions[expected.parsed] == (0, 1, 0, 0, 0, 1)


@pytest.mark.parametrize("boundary, other, op", [
    (724, 723, ">="), (724, 725, "<="), ((1 << 64) - 1, 7, ">="), (7, 1 << 63, "<="),
])
def test_cwe_unsigned_normal_boundaries_skip_unavailable_payloads(boundary, other, op):
    rows = [_cwe_state((other,)), _cwe_state((boundary,)), _cwe_state((0,), status=(2,))]
    predictions = _cwe_predictions(slots(1), rows, {"target": (0,)}, {"normal": (1,)})
    expected = parse_candidate("ERM CWE-805", f"valid(o0) && o0 {op} {boundary}", observation_count=1)
    assert predictions[expected.parsed] == (1, 0, 1)


@pytest.mark.parametrize("decoys", [0, 63])
def test_cwe_overlapping_tail_keeps_high_coverage_cuts_under_pressure(decoys):
    # Two zero-regression cuts per decoy would exhaust a regression-only queue.
    rows = [_cwe_state((level,) * decoys + (value,))
            for level, value in ((1, 34), (2, 476), (2, 34), (2, 724))]
    targets = {"low": (0,), **{f"middle-{i}": (1,) for i in range(63)}}
    normals = {"low": (2,), **{f"middle-{i}": (1,) for i in range(4)}, "high": (3,)}
    bound = slots(decoys + 1)
    predictions = _cwe_predictions(bound, rows, targets, normals)
    name = f"o{decoys}"
    for cut in (">= 724", "> 476"):
        expected = parse_candidate("ERM CWE-805", f"valid({name}) && {name} {cut}",
                                   observation_count=len(bound))
        assert predictions[expected.parsed] == (1, 1, 1, 0)
    if not decoys:
        # The narrower, less regressive alternative still matters.
        assert (1, 0, 1, 0) in predictions.values()


def test_cwe_unsampled_cases_keep_optimal_separator_in_space_under_queue_pressure():
    # Sampling 64 out of 127 nonempty cases by even ordinal would miss
    # both the last target size and the normal bound.
    rows = [_cwe_state((level,) * 63 + (value,))
            for level, value in ((1, 34), (2, 476), (2, 601), (2, 724), (2, 1088))]
    targets = {f"t{i:03}": (1,) for i in range(127)}
    normals = {f"n{i:03}": (4,) for i in range(127)}
    targets.update(t000=(0,), t001=(2,))
    normals.update(n000=(1,), n001=(3,))
    bound = slots(64)
    args = dict(slots=bound, states=rows, targets=targets, normals=normals)
    proposals = tuple(cwe_comparisons(**args))
    assert len(proposals) <= 160
    assert proposals == tuple(cwe_comparisons(slots=bound, states=rows,
                                               targets=dict(reversed(targets.items())),
                                               normals=dict(reversed(normals.items()))))
    # Each decoy has two zero-regression cuts but misses most targets. The
    # last slot can cover them all with just the one unavoidable collision.
    traces = {case: [rows[i] for i in hits] for case, hits in (targets | normals).items()}
    space = Space("ERM CWE-805", traces, SearchLimits(max_atoms=16, search_policy="stratified-v2"),
                  slots=bound, crashes=frozenset(targets), normals=frozenset(normals))
    expected = {case: (int(case in targets or case == "n000"),) for case in traces}
    assert any(space.predict(((atom,),)) == expected for atom in space.atoms)


def test_cwe_interior_case_extrema_and_mixed_status_refit_each_guard():
    rows = [_cwe_state((value,)) for value in (476, 550, 601, 724, 1088)]
    rows.append(_cwe_state((0,), status=(2,)))
    targets = {f"t{i}": (0,) for i in range(64)}
    normals = {f"n{i}": (4,) for i in range(64)}
    # Endpoint witnesses miss the entire interior, including unavailability.
    targets["t0"] = (4, 5, 2, 4)
    normals["n0"] = (4, 3, 4)
    normals["n1"] = (1,) * 1000
    normals["n2"] = (5,)
    predictions = _cwe_predictions(slots(1), rows, targets, normals)
    positive = parse_candidate("ERM CWE-805", "valid(o0) && o0 >= 550", observation_count=1)
    negative = parse_candidate("ERM CWE-805", "!valid(o0) || o0 >= 724", observation_count=1)
    assert predictions[positive.parsed] == (1, 0, 0, 0, 0, 1)
    assert predictions[negative.parsed] == (1, 1, 1, 0, 0, 0)
    # Repeating one overlapping normal cannot demote the broader cut.
    normals["n1"] = (1,)
    assert tuple(predictions) == tuple(_cwe_predictions(slots(1), rows, targets, normals))


@pytest.mark.parametrize("normal, target, op", [(1, 3, ">"), (3, 1, "<")])
def test_cwe_all_sample_cut_does_not_displace_usable_strict_bound(normal, target, op):
    rows = [_cwe_state((value,)) for value in (normal, 2, target)]
    predictions = _cwe_predictions(slots(1), rows, {"first": (1,), "second": (2,)}, {"normal": (0,)})
    expected = parse_candidate("ERM CWE-805", f"valid(o0) && o0 {op} 2", observation_count=1)
    assert predictions[expected.parsed] == (1, 1, 0)


@pytest.mark.parametrize("op, normal_pairs", [(">", ((10, 9), (11, 10))), ("<", ((10, 11), (9, 10)))])
@pytest.mark.parametrize("paired", [False, True])
def test_cwe_equality_only_target_requires_strict_order(op, normal_pairs, paired):
    # Both operands independently collide with a normal. Only their ordering
    # distinguishes these captures, and the inclusive safe test misses equality.
    rows = [_cwe_state((a, b) if paired else (a,), request=0 if paired else b)
            for a, b in ((10, 10), *normal_pairs)]
    bound = slots(2 if paired else 1)
    prefix = "valid(o0) && valid(o1)" if paired else "valid(o0)"
    rhs = "o1" if paired else "s->rdx"
    inclusive = parse_candidate("ERM CWE-805", f"{prefix} && (o0 {op}= {rhs})", observation_count=len(bound))
    assert tuple(predicates.evaluate_cached_branch(inclusive.parsed, row) for row in rows) == (0, 0, 0)
    predictions = _cwe_predictions(bound, rows, {"target": (0,)}, {"normal": (1, 2)})
    strict = parse_candidate("ERM CWE-805", f"{prefix} && (o0 {op} {rhs})", observation_count=len(bound))
    assert predictions[strict.parsed] == (1, 0, 0)


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("interior", [False, True])
@pytest.mark.parametrize("op, other", [(">", 9), (">=", 10)])
def test_cwe_relations_use_late_cases_and_interior_hits_with_nullable_operands(paired, interior, op, other):
    def hit(a, b, status=(0, 0)):
        if paired:
            return _cwe_state((a, b), status=status)
        return _cwe_state((a,), request=b, status=status[:1])

    rows = [hit(10, other), hit(9, other), hit(0, other, (2, 0))]
    if paired:
        rows.append(hit(10, 0, (0, 3)))
    # A 64-case endpoint sample skips ordinal 125 and misses the one
    # distinguishing interior hit in ordinal 126. Both normals and targets
    # can mix available and missing visits.
    targets = {f"t{i:03}": (0,) for i in range(127)}
    if interior:
        targets["t126"] = (0,) * 130 + (2, 1) + (0,) * 130
    else:
        targets["t125"] = (1,)
    normals = {"fit": (0,), "missing": (0, len(rows) - 1, 0)}
    bound = slots(2 if paired else 1)
    predictions = _cwe_predictions(bound, rows, targets, normals)
    rhs = "o1" if paired else "s->rdx"
    positive = "valid(o0) && valid(o1)" if paired else "valid(o0)"
    negative = "!valid(o0) || !valid(o1)" if paired else "!valid(o0)"
    yes = parse_candidate("ERM CWE-805", f"{positive} && o0 {op} {rhs}", observation_count=len(bound))
    no = parse_candidate("ERM CWE-805", f"{negative} || o0 {op} {rhs}", observation_count=len(bound))
    assert predictions[yes.parsed] == (0, 1) + (1,) * len(bound)
    assert predictions[no.parsed] == (0, 1) + (0,) * len(bound)
    assert tuple(predictions).index(no.parsed) < tuple(predictions).index(yes.parsed)


def test_cwe_relation_ranking_carries_one_vote_per_multihit_case():
    rows = [_cwe_state(pair, request=10) for pair in ((10, 10), (10, 11), (11, 10))]
    normals = {"heavy": (1,) * 1000, "light-a": (2,), "light-b": (2,)}
    predictions = _cwe_predictions(slots(2), rows, {"target": (0,)}, normals)
    cheaper, costlier = (parse_candidate("ERM CWE-805", f"valid(o{i}) && o{i} > s->rdx",
                                        observation_count=2).parsed for i in range(2))
    assert predictions[cheaper] == (1, 1, 0)
    assert predictions[costlier] == (1, 0, 1)
    assert tuple(predictions).index(cheaper) < tuple(predictions).index(costlier)
    normals["heavy"] = (1,)
    assert tuple(predictions) == tuple(_cwe_predictions(slots(2), rows, {"target": (0,)}, normals))


def test_cwe_nullable_relationship_preserves_unavailable_normals_without_losing_targets():
    rows = [_cwe_state((8,), request=9), _cwe_state((9,), request=9),
            _cwe_state((0,), request=9, status=(2,)), _cwe_state((10,), request=11)]
    predictions = _cwe_predictions(slots(1), rows, {"target": (0,)}, {"fit": (1,), "missing": (2,)})
    for rhs, last in (("s->rdx", 1), ("9", 0)):
        positive = parse_candidate("ERM CWE-805", f"valid(o0) && o0 >= {rhs}", observation_count=1)
        negative = parse_candidate("ERM CWE-805", f"!valid(o0) || o0 >= {rhs}", observation_count=1)
        assert predictions[positive.parsed] == (1, 0, 1, last)
        assert predictions[negative.parsed] == (1, 0, 0, last)
        assert tuple(predictions).index(negative.parsed) < tuple(predictions).index(positive.parsed)


def test_cwe_nullable_relation_can_preserve_the_only_normal():
    rows = [_cwe_state((8,), request=9), _cwe_state((0,), request=9, status=(2,))]
    predictions = _cwe_predictions(slots(1), rows, {"target": (0,)}, {"missing": (1,)})
    expected = parse_candidate("ERM CWE-805", "!valid(o0) || o0 >= s->rdx", observation_count=1)
    assert predictions[expected.parsed] == (1, 0)


def test_cwe_nullable_cuts_refit_mixed_available_and_missing_target_hits():
    rows = [_cwe_state((value,)) for value in (1, 2, 3)]
    rows.append(_cwe_state((0,), status=(1,)))
    # The positive guard already covers the second target at its missing hit.
    # The OR policy needs the wider cut to reach that target at its valid hit.
    predictions = _cwe_predictions(slots(1), rows, {"low": (0,), "mixed": (3, 1)},
                                   {"overlap": (1,), "high": (2,)})
    positive = parse_candidate("ERM CWE-805", "valid(o0) && o0 >= 2", observation_count=1)
    negative = parse_candidate("ERM CWE-805", "!valid(o0) || o0 >= 3", observation_count=1)
    assert predictions[positive.parsed] == (1, 0, 0, 1)
    assert predictions[negative.parsed] == (1, 1, 0, 0)


def test_cwe_pair_guards_each_unavailable_slot_even_outside_ranking():
    rows = [_cwe_state(pair) for pair in ((8, 9), (8, 8), (9, 9), (9, 8))]
    rows.extend((_cwe_state((0, 8), status=(2, 0)), _cwe_state((9, 0), status=(0, 3))))
    predictions = _cwe_predictions(slots(2), rows, {"target": (0,)}, {"normal": (1, 2, 3)})
    positive = parse_candidate("ERM CWE-805", "valid(o0) && valid(o1) && o0 >= o1", observation_count=2)
    negative = parse_candidate("ERM CWE-805", "!valid(o0) || !valid(o1) || o0 >= o1", observation_count=2)
    assert predictions[positive.parsed] == (1, 0, 0, 0, 1, 1)
    assert predictions[negative.parsed] == (1, 0, 0, 0, 0, 0)


def test_cwe_address_policy_uses_full_revision_not_just_witnesses():
    bound = slots(5, **{"1": {"semantic_kind": "pointer"}, "2": {"semantic_kind": "size_or_index"}})
    live = ((4096, 8192),) + ((0, 0),) * 255
    rows = [_cwe_state((7, 7, 2 << 32, 4096, 7), clamps=live),
            _cwe_state((8, 8, (2 << 32) + 1, 4097, 8), clamps=live),
            _cwe_state((9, 9, 9, 9, 1 << 44))]
    predictions = _cwe_predictions(bound, rows, {"target": (0,)}, {"normal": (1,)})
    assert (1, 0, 0) in predictions.values()
    for parsed in predictions:
        # Only slot zero is portable; the others cannot even be operands.
        predicates.validate_predicate_observations(parsed, 1)


def test_cwe_comparison_budget_order_and_cancellation():
    rows = [_cwe_state(tuple((i + offset) % 64 for i in range(64)), request=32)
            for offset in range(8)]
    args = dict(slots=slots(64), states=rows, targets={"first": (0,), "second": (3,)},
                normals={"normal": (1, 2, 4, 5, 6, 7)})
    proposals = tuple(cwe_comparisons(**args))
    assert 0 < len(proposals) <= 160
    args["targets"] = {"second": (3,), "first": (0,)}
    assert proposals == tuple(cwe_comparisons(**args))

    def cancel():
        raise InterruptedError("cancelled")

    with pytest.raises(InterruptedError, match="cancelled"):
        next(cwe_comparisons(**args, check=cancel))


def test_case_weighting_ignores_repeated_hits_not_normal_cases():
    bound = slots(2, **{"0": {"semantic_kind": "size_or_index"},
                        "1": {"semantic_kind": "enum_or_flags"}})
    rows = [state((-1, -1)), state((-1, 0)), state((0, -1))]
    short = Captures(rows, bound, {"target": (0,)},
                     {"heavy": (1,), "light-a": (2,), "light-b": (2,)})
    long = Captures(rows, bound, {"target": (0,) * 100},
                    {"heavy": (1,) * 1000, "light-a": (2,), "light-b": (2,)})
    pool = short.rank()
    assert pool == long.rank()
    # One regressed case beats two, despite the first case's 1000 visits.
    assert short.branches(pool[0]) == (1, 1, 0)


def test_disjoint_cuts_keep_ordered_hits_and_guard_non_ok_outside_subset():
    bound = slots(64, **{"63": {"semantic_kind": "size_or_index", "slice_role": "direct_fault"}})
    rows = [sparse_state(64, {63: value}) for value in (-1, 5000, 0, 100)]
    rows.append(sparse_state(64, {}, unavailable=((63, 1),)))
    captures = Captures(rows, bound, {"two-hit-target": (0, 1)}, {"normal": (2, 3)})
    pool = captures.rank()
    outcomes = {captures.branches(atom) for atom in pool}
    # Both atoms fire on the same case, but at different ordered witnesses.
    assert (1, 0, 0, 0, 0) in outcomes
    assert (0, 1, 0, 0, 0) in outcomes
    assert all(2 not in vector for vector in outcomes)
    # Availability on an omitted hit must still guard every generated value read.
    assert captures.branches("o63 < 0")[-1] == 2
    assert len(captures.screened) <= 8 * 32


def _sum_captures():
    bound = slots(64, **{str(index): {"semantic_kind": "size_or_index", "slice_role": "direct_fault"}
                        for index in (0, 2, 63)})
    triples = list(product((1, 2, 3), repeat=3))
    triples.extend((((1 << 63) - 1, 1, 0), (-(1 << 63), -1, 0)))
    rows = [sparse_state(64, dict(zip((0, 2, 63), triple))) for triple in triples]
    expected = parse_candidate("ERM generic", "o0 + o2 > o63", observation_count=64)
    branches = [predicates.evaluate_cached_branch(expected.parsed, row) for row in rows]
    targets = {f"target:{index}": (index,) for index, branch in enumerate(branches) if branch == 1}
    normals = {f"normal:{index}": (index,) for index, branch in enumerate(branches) if branch == 0}
    for index, reason in ((0, 1), (2, 2), (63, 3)):
        rows.append(sparse_state(64, {0: 100, 2: 100, 63: 0}, unavailable=((index, reason),)))
    return Captures(rows, bound, targets, normals), tuple(branches) + (0, 0, 0)


def test_group_sum_wrap_and_all_nullable_guards_match_space_contract():
    captures, expected = _sum_captures()
    pool = captures.rank(groups=((0, 2, 63),), limit=64)
    assert expected in {captures.branches(atom) for atom in pool}
    space = Space("ERM generic", {"all": list(captures.states)},
                  SearchLimits(max_atoms=1), slots=captures.slots, groups=((0, 2, 63),))
    for atom in pool:
        assert space.predict(((atom,),))["all"] == captures.branches(atom)
    # Operand depth one cannot introduce sums, masks, or scaled operands.
    shallow = captures.rank(groups=((0, 2, 63),), operand_depth=1, limit=64)
    assert expected not in {captures.branches(atom) for atom in shallow}


def test_scaled_relation_uses_signed_wrap_and_operand_depth_budget():
    bound = slots(2, **{str(index): {"semantic_kind": "size_or_index"} for index in range(2)})
    rows = [state(pair) for pair in product((1, 2, 3, (1 << 63) - 1), (2, 4, 8))]
    captures = Captures(rows, bound, {}, {})
    expected = captures.branches("o0 * 4 > o1")
    captures.targets = {f"target:{index}": (index,) for index, branch in enumerate(expected) if branch}
    captures.normals = {f"normal:{index}": (index,) for index, branch in enumerate(expected) if not branch}
    assert expected[-3:] == (0, 0, 0)  # Signed wrapping, not positive host multiplication.
    pool = captures.rank()
    assert expected in {captures.branches(atom) for atom in pool}
    shallow = captures.rank(operand_depth=1, fallback=("o0 * 4 > o1",))
    assert expected not in {captures.branches(atom) for atom in shallow}


def test_pointer_hints_and_mixed_types_do_not_fit_absolute_addresses():
    base = 1 << 44
    bound = slots(4, **{"0": {"semantic_kind": "pointer", "slice_role": "direct_fault"},
                        "1": {"semantic_kind": "pointer", "slice_role": "direct_fault"},
                        "2": {"semantic_kind": "size_or_index"},
                        "3": {"semantic_kind": "enum_or_flags"}})
    rows = [state((base, base, 4, 1)), state((base + 256, base + 256, 8, 2)),
            state((base + 512, base + 1024, 6, 1)), state((base + 2048, base + 4096, 6, 2))]
    captures = Captures(rows, bound, {"a": (0,), "b": (1,)}, {"c": (2,), "d": (3,)})
    pool = captures.rank(groups=((0, 1, 2, 3),), fallback=(
        f"o0 == {base}", f"o0 < {base + 1024}", "o0 / 4 > o2", "o2 > o3", "o3 * 4 > o2"))
    assert (1, 1, 0, 0) in {captures.branches(atom) for atom in pool}
    # Preserve only pointer equality/NULL relationships, reversing unrelated
    # ordering and relocating each address. An absolute cut or pointer/size
    # comparison would change behavior despite unchanged permitted facts.
    relocated = [state((base * 2, base * 2, 4, 1)),
                 state((base * 2 + 256, base * 2 + 256, 8, 2)),
                 state((base * 3, base * 2, 6, 1)),
                 state((base * 4, base * 3, 6, 2))]
    for atom in pool:
        assert captures.branches(atom, relocated) == captures.branches(atom)


def test_late_address_like_value_restricts_revision_local_type():
    base = 1 << 44
    rows = [state((value,)) for value in range(18)] + [state((base,)), state((base + 4096,))]
    captures = Captures(rows, slots(1), {"target": (18,)}, {"normal": tuple(range(18)) + (19,)})
    pool = captures.rank(fallback=(f"o0 == {base}", f"o0 < {base + 1}"))
    assert pool
    relocated = [*rows[:18], state((base * 2,)), state((base * 2 + 4096,))]
    for atom in pool:
        assert captures.branches(atom, relocated) == captures.branches(atom)


def test_compression_exclusion_and_new_evidence_split_high_slot_classes():
    bound = slots(64)
    rows = [sparse_state(64, {62: 7, 63: 7}), sparse_state(64, {62: 2, 63: 2})]
    before = Captures(rows, bound, {"a": (0,)}, {"normal": (1,)})
    initial = before.rank(fallback=("o62 > 2", "o63 > 2", "o62 > 2"))
    assert len({before.signature(atom) for atom in initial}) == len(initial)
    assert initial == before.rank(fallback=("o62 > 2", "o63 > 2", "o62 > 2"))
    after = Captures([*rows, sparse_state(64, {62: 2, 63: 9})], bound,
                     {"a": (0,), "new": (2,)}, {"normal": (1,)})
    revised = after.rank()
    signatures = {after.signature(atom) for atom in revised}
    assert after.signature("o62 > 2") in signatures
    assert after.signature("o63 > 2") in signatures
    assert after.signature("o62 > 2") != after.signature("o63 > 2")
    assert revised == after.rank()
    excluded = after.signature(revised[0])
    residual = after.rank(exclude=(excluded,))
    assert excluded not in {after.signature(atom) for atom in residual}
    # Ranking on a new residual subset uses the same full-state signature space.
    residual = after.rank(targets={"new": (2,)}, exclude=(excluded,))
    assert all(after.branches(atom)[2] == 1 for atom in residual)


def test_full_state_compression_includes_traps_not_only_ones_or_case_sets():
    bound = slots(2, **{"0": {"semantic_kind": "size_or_index"},
                        "1": {"semantic_kind": "size_or_index"}})
    captures = Captures([state((4, 2)), state((0, 0)), state((0, 1))], bound,
                        {"target": (0,)}, {"normal": (2,)})
    safe = "o0 / (o1 + 1) > 0"
    trapping = "o0 / o1 > 0"
    assert captures.signature(safe)[0] == captures.signature(trapping)[0]
    assert captures.signature(safe)[1] != captures.signature(trapping)[1]
    pool = captures.rank(fallback=(safe, trapping), operand_depth=3)
    signatures = {captures.signature(atom) for atom in pool}
    assert captures.signature(safe) in signatures
    assert captures.signature(trapping) in signatures


def test_invariant_filter_is_revision_local_and_empty_targets_have_no_atoms():
    bound = slots(1)
    unchanged = Captures([state((7,)), state((7,))], bound,
                         {"target": (0,)}, {"normal": (1,)})
    assert unchanged.rank(fallback=("o0 > 0",)) == ()
    changed = Captures([state((7,)), state((2,))], bound,
                       {"target": (0,)}, {"normal": (1,)})
    assert any(changed.branches(atom) == (1, 0) for atom in changed.rank())
    assert changed.rank(targets={"empty": ()}) == ()
    assert changed.rank(targets={}) == ()
    # An observed status change is variation even with identical zero payloads.
    unavailable = Captures([state((0,), status=(1,)), state((0,))], bound,
                           {"target": (0,)}, {"normal": (1,)})
    assert any(unavailable.branches(atom) == (1, 0) for atom in unavailable.rank())


def test_malformed_fallback_and_hostile_groups_have_bounded_screen_cost():
    bound = slots(64, **{"63": {"semantic_kind": "size_or_index"}})
    captures = Captures([sparse_state(64, {63: 9}), sparse_state(64, {63: 2})], bound,
                        {"target": (0,)}, {"normal": (1,)})
    groups_seen = 0

    def groups():
        nonlocal groups_seen
        while True:
            groups_seen += 1
            yield [63, True, -1, "63", 64, *range(64)] * 100

    fallback_seen = 0

    def fallback():
        nonlocal fallback_seen
        while True:
            fallback_seen += 1
            yield "o64 > 0" if fallback_seen % 2 else "o63 > 0 trailing"

    pool = captures.rank(limit=3, groups=groups(), fallback=fallback())
    assert pool
    assert len(pool) <= 3
    assert len(captures.screened) <= 24
    assert groups_seen <= 128
    assert fallback_seen <= 24
    assert all(1 in captures.branches(atom) for atom in pool)
    with pytest.raises(ValueError, match="64"):
        captures.rank(slots=slots(65))


def test_cancellation_propagates_instead_of_returning_partial_pool():
    captures = Captures([state((9,)), state((2,))], slots(1),
                        {"target": (0,)}, {"normal": (1,)})
    calls = 0

    def check():
        nonlocal calls
        calls += 1
        if calls == 12:
            raise InterruptedError("cancelled")

    with pytest.raises(InterruptedError, match="cancelled"):
        captures.rank(check=check)
