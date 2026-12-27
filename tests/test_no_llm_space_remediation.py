"""Prediction optimizations preserve observed order, traps and portability policy."""
from dataclasses import replace
from itertools import product
import json

import pytest
from binradar import binradar_taosc_predicates as predicates

from taosc_llm.family import parse_candidate
from taosc_llm.no_llm.cwe import ClampIndex
from taosc_llm.no_llm.model import SearchLimits
from taosc_llm.no_llm.space import Space, atoms


GENERIC = "ERM generic"
CWE = "ERM CWE-805"
SLOTS = ({"id": 0, "kind": "global", "width": 8, "signed": True,
          "semantic_kind": "scalar", "rva": 4096},)


def row(value=0, *, observed=None, status=0, **registers):
    values = [0] * 16
    values[0] = value & ((1 << 64) - 1)
    for name, number in registers.items():
        values[predicates.REGISTER_TO_VAR[name]] = number & ((1 << 64) - 1)
    return predicates.CachedSnapshot(
        0, 0, tuple(values), observation_values=() if observed is None else (observed,),
        observation_status=() if observed is None else (status,),
        observation_plan_crc32=0 if observed is None else 123)


def test_alternating_one_hit_multihit_captures_never_erase_neutral_prediction_states():
    first, later = row(0), row(2)
    space = Space(GENERIC, {"case": [first, later, first]}, SearchLimits(max_atoms=16))
    program = (("rax == 2",),)
    signature = space.prediction_signature(program)
    membership = space.branch_membership(program)
    revision, pool = space.revision, space.atoms
    for capture in ([first], [later], [first, later, first], [later, first]):
        space.update({"case": capture})
        assert space.revision == revision
        assert space.atoms is pool
        assert space.prediction_signature(program) == signature
        assert space.branch_membership(program) is membership
        assert space.predict(program)["case"] == tuple(int(state.registers[0] == 2) for state in capture)
    assert membership.fired == space.case_mask({"case"})


def test_joining_existing_state_changes_case_membership_but_not_state_evaluations(monkeypatch):
    first = row(1)
    space = Space(GENERIC, {"a": [first]}, SearchLimits(max_atoms=16))
    program = (("rax == 1",),)
    space.predict(program)
    revision = space.revision
    calls = []
    original = predicates.evaluate_cached_branch

    def evaluate(parsed, state, environment=None):
        calls.append(state.registers[0])
        return original(parsed, state, environment)

    monkeypatch.setattr(predicates, "evaluate_cached_branch", evaluate)
    space.update({"b": [replace(first, patch_id=9)]})
    assert space.revision == revision + 1
    assert space.predict(program) == {"a": (1,), "b": (1,)}
    assert not calls
    space.update({"a": [row(2)]})
    assert space.predict(program) == {"a": (0,), "b": (1,)}
    assert calls == [2]


@pytest.mark.parametrize("left,right", product(("rax != 0", "1 / rax", "0", "1"), repeat=2))
def test_generic_bitset_short_circuit_preserves_traps_and_order(left, right):
    rows = [row(value) for value in (0, 1, 2, (1 << 63))]
    space = Space(GENERIC, {"case": rows}, SearchLimits(max_atoms=8))
    for program in (((left, right),), ((left,), (right,)), ((left, right), ())):
        candidate = parse_candidate(GENERIC, space.expression(program))
        expected = tuple(predicates.evaluate_cached_branch(candidate.parsed, state) for state in rows)
        assert space.predict(program)["case"] == expected


def test_same_clamp_cwe_never_composes_independent_jump_bitsets():
    captured = replace(row(110, rbx=310), clamps=((100, 200), (300, 400)))
    space = Space(CWE, {"case": [captured]}, SearchLimits(max_atoms=8))
    a = "s->rax >= i->begin && s->rax < i->end"
    b = "s->rbx >= i->begin && s->rbx < i->end"
    assert space.predict(((a,),))["case"] == space.predict(((b,),))["case"] == (0,)
    assert space.predict(((a,), (b,)))["case"] == (1,)
    assert space.predict(((a, b),))["case"] == (0,)


def test_cwe_lane_composition_matches_full_ordered_captures_across_revisions():
    empty, small, large = (0, 0), (100, 102), (300, 310)
    orders = ((empty,), (small, empty), (empty, small), (small, large, small),
              (large, empty, small, empty), (small, empty, large, small))
    rows = [replace(row(101, rbx=305, rdx=request, observed=0 if status else 2, status=status),
                    stack=bytes([request & 255]) + bytes(24287),
                    clamps=(empty,) * (256 - len(order)) + order)
            for order, request, status in product(orders, (2, 3, (1 << 64) - 1), (0, 1))]
    factors = ('s->rax >= i->begin && s->rax < i->end',
               's->rbx >= i->begin && s->rbx < i->end',
               '1 * s->rdx <= i->end - i->begin', '8 * s->rdx < i->end - i->begin',
               '1 * ((uint8_t *)s->rsp)[0] <= i->end - i->begin',
               'valid(o0) && o0 >= s->rdx', '!valid(o0) || o0 >= s->rdx', 'o0 < 3')
    # Start off a byte boundary; later batches add both new states and wider
    # clamp scans. Repeated hits and cases sharing a state must survive both.
    initial = {'first': rows[:7], 'empty': []}
    extra = {'later': rows[7:] + rows[:1], 'alias': [rows[2], rows[5], rows[2]]}
    limits = SearchLimits(max_atoms=16)
    space = Space(CWE, initial, limits)
    for factor in factors:
        space.predict(((factor,),))
    space.update(extra)
    for left, right in product(factors, repeat=2):
        for program in (((left, right),), ((left,), (right,)),
                        ((left, right), (factors[1], factors[3]))):
            parsed = parse_candidate(CWE, space.expression(program), observation_count=1).parsed
            expected = {case: tuple(predicates.evaluate_cached_predicate(parsed, trace))
                        for case, trace in (initial | extra).items()}
            assert space.predict(program) == expected
            membership = space.branch_membership(program)
            assert membership.trapped == space.case_mask(k for k, v in expected.items() if 2 in v)
            assert membership.fired == space.case_mask(k for k, v in expected.items() if 1 in v and 2 not in v)


def test_cwe_cold_screening_reuses_operands_without_merging_traps_or_clamp_order():
    empty, low, high = (0, 0), (100, 110), (120, 129)
    visits = ((low, empty), (empty, low), (empty,), (high, empty, low))
    rows = []
    for i in range(192):
        size = (1, 257, 65537)[i // 4 % 3]
        pointer = (104, 123)[i // 12 % 2]
        rows.append(replace(row(i, rbx=pointer, rdx=2 if i % 3 else (1 << 64) - 1),
                            clamps=visits[i % 4],
                            stack=size.to_bytes(8, 'little') + pointer.to_bytes(8, 'little') + bytes([i]),
                            observation_values=(4, 3 if i % 3 else 7),
                            observation_status=(i // 24 % 2, i // 48 % 2)))
    index = ClampIndex(rows, [1] * len(rows), 2, 32, None)
    pointer = '((uint64_t *)s->rsp)[1]'
    inside = f'{pointer} >= i->begin && {pointer} < i->end'
    overflow = '8 * s->rdx < i->end - i->begin'
    for expression in (
        '1 * ((uint8_t *)s->rsp)[0] <= i->end - i->begin',
        '1 * ((uint16_t *)s->rsp)[0] <= i->end - i->begin',
        '1 * ((uint32_t *)s->rsp)[0] <= i->end - i->begin',
        '1 * ((uint8_t *)s->rsp)[1] < i->end - i->begin',
        inside, overflow, f'({inside}) || ({overflow})', f'({overflow}) || ({inside})',
        'valid(o0) && (o0 >= s->rdx)', '!valid(o0) || (o0 >= o1)',
        'valid(o1) && (o0 >= o1)', 'o0 >= o1', '!valid(o1)',
        f'valid(o0) && ((o0 >= o1) || ({inside}))',
    ):
        tree = parse_candidate(CWE, expression, observation_count=2).parsed
        assert index.factor(expression) == predicates.evaluate_CWE805_clamp_masks(tree, rows)


@pytest.mark.parametrize('diverse_sizes', [False, True])
def test_cwe_packed_columns_preserve_high_cardinality_bounds_and_overflow(diverse_sizes):
    rows = []
    maximum = (1 << 64) - 1
    values = (0, 1, 2, 7, 8, 255, 256, 65536, maximum // 8, maximum // 8 + 1, maximum)
    for i in range(521):
        begin = 0x10000 + i * 0x1000
        length = i + 1 if diverse_sizes else (8 if i % 2 else 16)
        value = values[i % len(values)]
        spans = ((0, 0), (begin, begin + length))
        if i % 3 == 0:
            spans = tuple(reversed(spans))
        if i % 17 == 0:
            spans += ((200, 100),)  # Legacy strict subtraction is unsigned.
        rows.append(replace(row(i, rbx=begin + value, rdx=value), clamps=spans,
                            stack=value.to_bytes(8, 'little') + begin.to_bytes(8, 'little'),
                            observation_values=(value, length), observation_status=(i % 5, 0)))
    index = ClampIndex(rows, [1] * len(rows), 2, 16, None)
    pointer = 's->rbx >= i->begin && s->rbx < i->end'
    expressions = [pointer, 'valid(o0)', '!valid(o0)',
                   '((uint64_t *)s->rsp)[1] >= i->begin && ((uint64_t *)s->rsp)[1] < i->end']
    expressions += [f'o0 {op} {rhs}' for op, rhs in product(('==', '!=', '<', '<=', '>', '>='), ('o1', 's->rdx', str(maximum)))]
    expressions += [f'{scale} * {cell} {op} i->end - i->begin'
                    for scale, cell, op in product((1, 2, 4, 8),
                        ('s->rdx', 'o0', '((uint8_t *)s->rsp)[0]', '((uint16_t *)s->rsp)[0]', '((uint32_t *)s->rsp)[0]'), ('<', '<='))]
    expressions += [f'({pointer}) || (8 * s->rdx <= i->end - i->begin)',
                    f'(8 * s->rdx <= i->end - i->begin) || ({pointer})']
    for expression in expressions:
        parsed = parse_candidate(CWE, expression, observation_count=2).parsed
        assert index.factor(expression) == predicates.evaluate_CWE805_clamp_masks(parsed, rows)


def test_cwe_packed_column_eviction_and_zero_prefix_preserve_results(monkeypatch):
    monkeypatch.setattr('taosc_llm.no_llm.cwe._COLUMN_BUDGET', 2048)
    rows = [replace(row(i, observed=i % 3), clamps=((i * 17, i * 17 + 8),)) for i in range(259)]
    index = ClampIndex(rows, [1] * len(rows), 1, 1, None)
    for expression in ('o0 < 2', '!valid(o0)', '8 * s->rax < i->end - i->begin', 'o0 < 2'):
        tree = parse_candidate(CWE, expression, observation_count=1).parsed
        assert index.factor(expression) == predicates.evaluate_CWE805_clamp_masks(tree, rows)
    empty = ClampIndex([], [], 1, 1, None)
    assert empty.factor('valid(o0)') == ()
    grown = ClampIndex(rows, [1] * len(rows), 1, 1, None, prior=empty)
    tree = parse_candidate(CWE, 'o0 < 2', observation_count=1).parsed
    assert grown.factor('o0 < 2') == predicates.evaluate_CWE805_clamp_masks(tree, rows)


@pytest.mark.parametrize('bad,expression,reason', [
    ({'stack': b'abc'}, 'valid(o0) || (1 * ((uint16_t *)s->rsp)[1] < i->end - i->begin)',
     'insufficient captured stack'),
    ({'observation_values': (1,), 'observation_status': (0,)}, 'valid(o0) || o1 > 0',
     'observation index exceeds bound plan'),
    ({'observation_status': (0,)}, 'valid(o0) || o1 > 0', 'value/status counts differ'),
])
def test_cwe_projection_admits_even_skipped_operands_on_every_row(bad, expression, reason):
    good = replace(row(), clamps=((0, 0),), stack=b'abcd',
                   observation_values=(1, 2), observation_status=(0, 0))
    rows = [good] * 9 + [replace(good, **bad)]
    index = ClampIndex(rows, [1] * len(rows), 2, 1, None)
    with pytest.raises(ValueError, match=reason):
        index.factor(expression)


def test_cwe_unique_inputs_eviction_and_unaligned_append_preserve_lane_bits():
    rows = [replace(row(i, observed=i % 7), clamps=((100, 220),),
                    stack=bytes((i + j) % 256 for j in range(40))) for i in range(513)]
    index = ClampIndex(rows, [1] * len(rows), 1, 1, None)
    stack = [f'1 * ((uint8_t *)s->rsp)[{i}] < i->end - i->begin' for i in range(40)]
    unique = 'o0 >= s->rax'
    # More than a factor cache of distinct high-cardinality typed columns.
    for expression in [unique, *stack, stack[0], unique]:
        tree = parse_candidate(CWE, expression, observation_count=1).parsed
        assert index.factor(expression) == predicates.evaluate_CWE805_clamp_masks(tree, rows)
    extended = rows + [replace(r, clamps=((0, 0), (1, 9)), observation_status=(1,))
                       for r in rows[:17]]
    updated = ClampIndex(extended, [1] * len(extended), 1, 1, None, prior=index)
    for expression in (stack[-1], stack[2], unique, '!valid(o0)'):
        tree = parse_candidate(CWE, expression, observation_count=1).parsed
        assert updated.factor(expression) == predicates.evaluate_CWE805_clamp_masks(tree, extended)


def test_cwe_interrupted_partition_never_publishes_partial_masks():
    rows = [replace(row(i, observed=i % 3), clamps=((0, 0),)) for i in range(521)]
    remaining = None

    def check():
        nonlocal remaining
        if remaining is not None:
            remaining -= 1
            if not remaining:
                raise InterruptedError

    index = ClampIndex(rows, [1] * len(rows), 1, 1, check)
    remaining = 2
    with pytest.raises(InterruptedError):
        index.factor('o0 < 2')
    remaining = None
    tree = parse_candidate(CWE, 'o0 < 2', observation_count=1).parsed
    assert index.factor('o0 < 2') == predicates.evaluate_CWE805_clamp_masks(tree, rows)


def test_cwe_compaction_retains_first_empty_visit_and_only_visible_stack_bytes():
    empty, live = (0, 0), (100, 102)
    first = replace(row(101, rdx=(1 << 64) - 1), stack=b'\x02' + bytes(24287),
                    clamps=(empty,) * 255 + (live,))
    duplicate = replace(first, stack=first.stack[:-1] + b'\x01', clamps=(live, empty) * 127 + (empty, live))
    empty_first = replace(first, clamps=(live,) + (empty,) * 255)
    longer = replace(first, stack=b'\x03' + first.stack[1:])
    space = Space(CWE, {'case': [first]}, SearchLimits(max_atoms=16))
    guarded = (('s->rax >= i->begin && s->rax < i->end', '8 * s->rdx <= i->end - i->begin'),)
    size = (('1 * ((uint8_t *)s->rsp)[0] <= i->end - i->begin',),)
    assert space.predict(guarded)['case'] == (0,)
    revision = space.revision
    space.update({'case': [duplicate, first]})
    assert space.revision == revision and space.predict(guarded)['case'] == (0, 0)
    space.update({'case': [first, empty_first, longer, duplicate]})
    assert space.predict(guarded)['case'] == (0, 2, 0, 0)
    assert space.predict(size)['case'] == (0, 0, 1, 0)


def test_shared_trace_updates_preserve_different_case_histories():
    shared = (row(1), row(2), row(1))
    space = Space(GENERIC, {'a': (row(3),), 'b': (row(4),)}, SearchLimits(max_atoms=8))
    space.update({'a': shared, 'b': shared, 'c': shared})
    program = (('rax == 3',),)
    assert space.predict(program) == dict.fromkeys(('a', 'b', 'c'), (0, 0, 0))
    assert space.branch_membership(program).fired == space.case_mask({'a'})
    space.update({'b': (row(3),)})
    assert space.branch_membership(program).fired == space.case_mask({'a', 'b'})
    assert space.predict(program)['a'] == (0, 0, 0)


def test_run_bounds_and_stripe_tails_across_unaligned_append():
    layouts = (((0, 0),), ((5, 90), (0, 0)), ((99, 12), (1, 10)))
    rows = [replace(row(i), clamps=layouts[i // 200], stack=bytes([i % 256]) * 21)
            for i in range(545)]
    prior = ClampIndex(rows[:267], [1] * 267, 0, 32, None)
    expressions = ('2 * ((uint16_t *)s->rsp)[8] < i->end - i->begin',
                   '4 * ((uint32_t *)s->rsp)[4] <= i->end - i->begin',
                   '1 * ((uint8_t *)s->rsp)[20] <= i->end - i->begin',
                   's->rax >= i->begin && s->rax < i->end')
    for text in expressions:
        prior.factor(text)
    expanded = ClampIndex(rows, [1] * len(rows), 0, 32, None, prior=prior)
    for text in expressions:
        parsed = parse_candidate(CWE, text).parsed
        assert expanded.factor(text) == predicates.evaluate_CWE805_clamp_masks(parsed, rows)


def test_shared_checkpoint_traces_preserve_order_and_case_membership():
    first, second = row(1), row(2)
    initial = {f'case:{i}': [first, second] for i in range(24)}
    initial['single'] = [first]
    live = Space(GENERIC, initial, SearchLimits(max_atoms=8))
    latest = {case: [first, second, first] * 64 for case in initial if case != 'single'}
    latest['case:0'] = [second, first, first] * 64
    live.update(latest)
    order = json.loads(json.dumps(live.capture_order()))
    assert len(order['traces']) == 3
    restored = Space(GENERIC, initial, SearchLimits(max_atoms=8))
    restored.restore_capture_order(order)
    actual = restored.predict((('rax == 2',),))
    assert actual['case:0'] == (1, 0, 0) * 64
    assert actual['case:1'] == actual['case:23'] == (0, 1, 0) * 64
    assert actual['single'] == (0,)
    order['cases']['single'] = order['cases']['case:1']
    with pytest.raises(ValueError, match='capture membership'):
        restored.restore_capture_order(order)
    assert restored.predict((('rax == 2',),)) == actual


def test_cwe_stratified_empty_clamps_preserve_exact_fit_after_sparse_history_restore():
    def hit(available, request):
        return replace(row(observed=available, rdx=request), clamps=((0, 0),) * 256)

    initial = {'target': [hit(474, 8), hit(8033, 8033), hit(8033, 8034)],
               'normal': [hit(474, 8), hit(8033, 8033)]}
    history = [{'normal': [hit(8034, 8034)]}, {'target': [hit(474, 475)]}]
    kwargs = dict(slots=SLOTS, crashes=frozenset({'target'}), normals=frozenset({'normal'}))
    limits = SearchLimits(max_atoms=32, search_policy='stratified-v2')
    live = Space(CWE, initial, limits, **kwargs)
    for batch in history:
        live.update(batch)
    live.update(initial)
    restored = Space(CWE, initial, limits, **kwargs)
    restored.update_history(history, require_revision=True)
    restored.restore_capture_order(json.loads(json.dumps(live.capture_order())))
    assert live.atoms == restored.atoms
    expected = {'target': (0, 0, 1), 'normal': (0, 0)}
    assert any(restored.predict(((atom,),)) == expected for atom in restored.atoms)
    for atom in live.atoms:
        program = ((atom,),)
        assert live.predict(program) == restored.predict(program)
        assert live.prediction_signature(program) == restored.prediction_signature(program)
        assert live.branch_membership(program) == restored.branch_membership(program)


def test_cwe_representative_tiebreak_prefers_relation_over_literal_threshold():
    # On these captures, valid(o0) && (o0 >= s->rdx) and valid(o0) && (o0 >= 10)
    # have identical lane bitmaps; prefer the relational register comparison.
    rows = {
        'target': [replace(row(observed=8, rdx=12), clamps=((0, 0),) * 256)],
        'normal': [replace(row(observed=10, rdx=10), clamps=((0, 0),) * 256)],
    }
    space = Space(CWE, rows, SearchLimits(max_atoms=32, search_policy='stratified-v2'),
                  slots=SLOTS, crashes=frozenset({'target'}), normals=frozenset({'normal'}))
    assert 'valid(o0) && (o0 >= s->rdx)' in space.atoms
    assert 'valid(o0) && (o0 >= 10)' not in space.atoms


def test_residual_cache_shares_global_screening_and_repeated_subsets(monkeypatch):
    rows = {"target": [row(observed=9)], "other": [row(observed=5)],
            "normal": [row(observed=2)]}
    space = Space(GENERIC, rows, SearchLimits(search_policy="stratified-v2", max_atoms=16),
                  slots=SLOTS, crashes=frozenset({"target"}), normals=frozenset({"normal"}))
    evaluated = []
    original = predicates.evaluate_cached_branch

    def evaluate(parsed, captured, environment=None):
        evaluated.append((repr(parsed), captured.observation_values))
        return original(parsed, captured, environment)

    monkeypatch.setattr(predicates, "evaluate_cached_branch", evaluate)
    local = space.residual_atoms(targets={"other": (0,)}, normals={"normal": None}, captures=rows)
    assert local
    # Even a different subset can reuse every unchanged screened expression.
    evaluated.clear()
    assert local == space.residual_atoms(targets={"other": (0,)}, normals={"normal": None}, captures=rows)
    assert not evaluated
    for atom in space.atoms:
        space.predict(((atom,),))
    assert not evaluated
    # Cached subset results never bypass the ordered proof-input check.
    space.update({"other": [row(observed=9)]})
    assert space.residual_atoms(targets={"other": (0,)}, normals={"normal": None}, captures=rows) == ()


@pytest.mark.parametrize("scalar", [(1 << 32) + 123, (1 << 38) - 1, 1 << 39, (1 << 40) - 1])
def test_portable_large_scalar_constants_are_not_all_treated_as_guest_addresses(scalar):
    pool = atoms(GENERIC, [row(scalar), row(scalar + 10)], SearchLimits(max_atoms=128))
    assert any(str(scalar) in atom for atom in pool)


@pytest.mark.parametrize("raw", [0x20EA00000, 1 << 38, 0x4000840F70, 0x40008000F5, (1 << 39) - 17])
def test_raw_guest_address_register_literals_are_not_proposed(raw):
    pool = atoms(GENERIC, [row(raw), row(raw + 16)], SearchLimits(max_atoms=128))
    assert not any(str(value) in atom for atom in pool for value in (raw - 1, raw, raw + 1, raw + 15, raw + 16, raw + 17))
    assert any("rax" in atom and "rbx" in atom for atom in pool)


@pytest.mark.parametrize("scalar,excluded", [
    ((2 << 32) - 1, 2 << 32), (3 << 32, (3 << 32) - 1),
    ((1 << 38) - 1, 1 << 38), (1 << 39, (1 << 39) - 1),
    ((1 << 40) - 1, 1 << 40), (1 << 47, (1 << 47) - 1),
])
def test_scalar_neighbor_proposals_cannot_reintroduce_guest_addresses(scalar, excluded):
    pool = atoms(GENERIC, [row(scalar)], SearchLimits(max_atoms=128))
    assert any(str(scalar) in atom for atom in pool)
    assert not any(str(excluded) in atom for atom in pool)


@pytest.mark.parametrize("base", [0x20EA00000, 0x4000840F70, 0x40008000F5])
@pytest.mark.parametrize("semantic_kind", ["size_or_index", "enum_or_flags"])
def test_raw_guest_address_slots_keep_portable_pointer_relations_and_explicit_sizes(base, semantic_kind):
    rows = {"target": [row(observed=base)], "normal": [row(observed=base + 16)]}
    space = Space(GENERIC, rows, SearchLimits(search_policy="stratified-v2", max_atoms=32),
                  slots=SLOTS, crashes=frozenset({"target"}), normals=frozenset({"normal"}))
    assert all(str(base) not in atom and str(base + 16) not in atom for atom in space.atoms)
    size_slots = (dict(SLOTS[0], semantic_kind=semantic_kind),)
    sizes = Space(GENERIC, rows, SearchLimits(search_policy="stratified-v2", max_atoms=32),
                  slots=size_slots, crashes=frozenset({"target"}), normals=frozenset({"normal"}))
    assert any(sizes.predict(((atom,),)) == {"target": (1,), "normal": (0,)} for atom in sizes.atoms)


@pytest.mark.parametrize("base", [0x20EA00000, 0x4000840F70])
def test_portable_slot_equality_survives_guest_address_relocation(base):
    slots = tuple(dict(SLOTS[0], id=index, rva=4096 + 8 * index, semantic_kind="pointer")
                  for index in range(2))
    target = replace(row(observed=base), observation_values=(base, base), observation_status=(0, 0))
    normal = replace(target, observation_values=(base + 16, base + 32))
    space = Space(GENERIC, {"target": [target], "normal": [normal]},
                  SearchLimits(search_policy="stratified-v2", max_atoms=32), slots=slots,
                  crashes=frozenset({"target"}), normals=frozenset({"normal"}))
    separating = [atom for atom in space.atoms
                  if space.predict(((atom,),)) == {"target": (1,), "normal": (0,)}]
    assert separating
    relocated = [replace(target, observation_values=(base * 2, base * 2)),
                 replace(normal, observation_values=(base * 3, base * 4))]
    for atom in separating:
        candidate = parse_candidate(GENERIC, atom, observation_count=2)
        assert tuple(predicates.evaluate_cached_branch(candidate.parsed, captured)
                     for captured in relocated) == (1, 0)


def test_batched_history_restoration_matches_sequential_union_predictions():
    initial = {"target": [row(observed=9)], "normal": [row(observed=2)]}
    history = [{"target": [row(observed=value)]} for value in (5, 9, 7, 5)]
    kwargs = dict(slots=SLOTS, crashes=frozenset({"target"}), normals=frozenset({"normal"}))
    limits = SearchLimits(search_policy="stratified-v2", max_atoms=16)
    sequential = Space(GENERIC, initial, limits, **kwargs)
    batched = Space(GENERIC, initial, limits, **kwargs)
    for capture in history:
        sequential.update(capture)
    batched.update_history(iter(history))
    assert batched.atoms == sequential.atoms
    for atom in sequential.atoms:
        program = ((atom,),)
        assert batched.prediction_signature(program) == sequential.prediction_signature(program)
        assert batched.predict(program) == sequential.predict(program)
        assert batched.branch_membership(program) == sequential.branch_membership(program)


def test_unknown_prediction_cases_do_not_offer_full_signature():
    space = Space(GENERIC, {"case": [row(1)]}, SearchLimits(max_atoms=8),
                  crashes=frozenset({"case", "missing"}))
    program = (("rax == 1",),)
    assert space.prediction_signature(program) is None
    space.update({"missing": [], "excluded": []})
    assert space.prediction_signature(program) is None
    space.update({"missing": [row(1)]})
    assert space.prediction_signature(program) == (b"\x01", b"\x00")
    # A later empty trace changes the order view, not the observed union.
    space.update({"case": []})
    assert space.predict(program)["case"] == ()
    assert space.prediction_signature(program) == (b"\x01", b"\x00")
