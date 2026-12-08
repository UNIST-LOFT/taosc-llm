"""Prediction optimizations preserve observed order, traps and portability policy."""
from dataclasses import replace
from itertools import product

import pytest
from binradar import binradar_taosc_predicates as predicates

from taosc_llm.family import parse_candidate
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
    assert space.prediction_signature((("rax == 1",),)) is None
