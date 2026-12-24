"""Search proposals preserve canonical family semantics and capture revisions."""
from dataclasses import replace

import pytest
from binradar import binradar_taosc_predicates as predicates

from taosc_llm.family import parse_candidate
from taosc_llm.no_llm.model import SearchLimits, SearchStopped
from taosc_llm.no_llm.space import Space, atoms, compose

GENERIC = "ERM generic"
CWE = "ERM CWE-805"
POINTER_A = "s->rax >= i->begin && s->rax < i->end"
POINTER_B = "s->rbx >= i->begin && s->rbx < i->end"


def snapshot(*, clamps=(), stack=b"", **registers):
    values = [0] * 16
    for name, value in registers.items():
        values[predicates.REGISTER_TO_VAR[name]] = value & ((1 << 64) - 1)
    return predicates.CachedSnapshot(0, 0, tuple(values), tuple(clamps), stack)


def test_generic_multiclause_discriminates_disjoint_repairs():
    space = Space(GENERIC, {
        "left-target": [snapshot(rax=-1, rbx=1)],
        "right-target": [snapshot(rax=11, rcx=2)],
        "normal": [snapshot(rax=-1, rbx=0), snapshot(rax=11, rcx=0), snapshot(rax=5)],
    }, SearchLimits())
    left = ("rax < 0", "rbx == 1")
    right = ("rax > 10", "rcx == 2")
    assert space.predict((left,))["right-target"] == (0,)
    assert space.predict((right,))["left-target"] == (0,)
    assert space.predict((left, right)) == {
        "left-target": (1,), "normal": (0, 0, 0), "right-target": (1,),
    }
    expression = compose(GENERIC, (left, right))
    assert expression.index("rax < 0") < expression.index("rbx == 1") < expression.index("rax > 10")


def test_neutral_program_and_internal_true_draft_are_distinct():
    generic = Space(GENERIC, {"case": [snapshot()]}, SearchLimits())
    cwe = Space(CWE, {"case": [snapshot(clamps=((100, 200),))]}, SearchLimits())
    assert compose(GENERIC, ()) == "0"
    assert parse_candidate(GENERIC, compose(GENERIC, ((),))).expression == "(1)"
    assert compose(CWE, ()) is None
    assert compose(CWE, ((),)) is None
    assert compose(CWE, ((POINTER_A,), ())) is None
    assert generic.predict(()) == cwe.predict(()) == {"case": (0,)}
    assert generic.predict(((),)) == cwe.predict(((),)) == {"case": (1,)}


def test_generic_signed_boundaries_and_trap_order():
    space = Space(GENERIC, {"case": [snapshot(rax=1 << 63), snapshot(rax=(1 << 63) - 1)]}, SearchLimits())
    assert space.predict((("rax < 0",),)) == {"case": (1, 0)}
    assert space.predict((("(rax + 1) < 0",),)) == {"case": (1, 1)}
    assert space.predict((("rax / -1",),)) == {"case": (2, 1)}
    assert space.predict((("rax % -1",),)) == {"case": (2, 0)}
    assert space.predict((("0", "rax / -1"),)) == {"case": (0, 0)}
    assert space.predict((("rax / -1", "0"),)) == {"case": (2, 0)}
    assert space.predict(((), ("rax / -1",))) == {"case": (1, 1)}
    # Do not algebraically collapse the late empty/true conjunction: the
    # earlier clause can trap before the true clause is visited.
    assert space.predict((("rax / -1",), ())) == {"case": (2, 1)}


def test_generic_bitwise_shift_predictions_use_signed_canonical_rules():
    row = snapshot(rax=-2, rbx=65)
    space = Space(GENERIC, {"case": [row]}, SearchLimits())
    for expression in ("(rax >> rbx) < 0", "(rax << 1) == -4", "(~rax & 1) != 0", "(rax ^ rbx) < 0"):
        parsed = parse_candidate(GENERIC, expression)
        assert space.predict(((expression,),))["case"] == (
            predicates.evaluate_cached_branch(parsed.parsed, row),)


def test_cwe_distinct_allocations_must_share_one_clamp_for_composition():
    row = snapshot(rax=110, rbx=310, clamps=((100, 200), (300, 400)))
    space = Space(CWE, {"case": [row]}, SearchLimits())
    assert space.predict(((POINTER_A,),)) == {"case": (0,)}
    assert space.predict(((POINTER_B,),)) == {"case": (0,)}
    # Each safe leaf matches a different allocation.  AND of the safe blocks
    # matches neither; OR-ing the independent jump results would be WRONG.
    assert space.predict(((POINTER_A,), (POINTER_B,))) == {"case": (1,)}
    assert not space.branch_membership(((POINTER_A,),)).fired
    assert not space.branch_membership(((POINTER_B,),)).fired
    assert space.branch_membership(((POINTER_A,), (POINTER_B,))).fired == space.case_mask({"case"})
    # Two factors refine a single unsafe conjunction; dual safe OR stays safe.
    assert space.predict(((POINTER_A, POINTER_B),)) == {"case": (0,)}


def test_cwe_preserves_visited_overflow_order_and_clamp_scan_order():
    overflow = "8 * s->rbx < i->end - i->begin"
    row = snapshot(rax=110, rbx=(1 << 64) - 1, clamps=((100, 200),))
    space = Space(CWE, {"case": [row]}, SearchLimits())
    assert space.predict(((POINTER_A, overflow),)) == {"case": (0,)}
    assert space.predict(((overflow, POINTER_A),)) == {"case": (2,)}
    # AND short circuits on the current clamp before visiting later clamps.
    assert space.predict(((POINTER_A,), (overflow,))) == {"case": (2,)}
    space.update({"case": [replace(row, clamps=((100, 200), (300, 400)))]})
    assert space.predict(((POINTER_A, overflow),)) == {"case": (2,)}


def test_cwe_stack_atoms_use_complete_cells_in_every_capture():
    rows = [snapshot(clamps=((100, 200),), stack=bytes(32)),
            snapshot(clamps=((100, 200),), stack=bytes(7))]
    pool = atoms(CWE, rows, SearchLimits(max_atoms=512))
    for width in (8, 16, 32):
        assert any(f"((uint{width}_t *)s->rsp)[0]" in atom for atom in pool)
    assert not any("uint64_t" in atom for atom in pool)
    assert all(parse_candidate(CWE, atom).required_stack_bytes <= 7 for atom in pool)
    assert all(f"{scale} * s->rax" in " ".join(pool) for scale in (1, 2, 4, 8))
    assert not any("uint" in atom for atom in atoms(CWE, [], SearchLimits()))
    complete = atoms(CWE, [rows[0]], SearchLimits())
    assert any("((uint64_t *)s->rsp)[3]" in atom for atom in complete)


def test_stack_extent_is_checked_even_in_skipped_leaf():
    space = Space(CWE, {"case": [snapshot(rax=110, clamps=((100, 200),), stack=bytes(4))]}, SearchLimits())
    missing = "1 * ((uint32_t *)s->rsp)[1] < i->end - i->begin"
    with pytest.raises(ValueError, match="insufficient captured stack"):
        space.predict(((POINTER_A, missing),))


def test_atoms_are_deterministic_bounded_diverse_and_not_only_thresholds():
    rows = [snapshot(rax=-(1 << 63), rbx=73, rcx=12345), snapshot(rax=(1 << 63) - 1, rbx=74)]
    limits = SearchLimits(max_atoms=512)
    pool = atoms(GENERIC, rows, limits)
    assert pool == atoms(GENERIC, rows, limits)
    assert len(pool) == limits.max_atoms
    descriptors = [parse_candidate(GENERIC, atom).descriptor for atom in pool]
    assert len(set(descriptors)) == len(pool)
    for register in predicates.REGISTER_TO_VAR.keys() - {"rsp", "rbp"}:
        assert any(register in atom.split() for atom in pool)
    for operation in ("+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>"):
        assert any(f" {operation} " in atom for atom in pool)
    assert any("rax" in atom and "rbx" in atom for atom in pool)
    assert any("-9223372036854775808" in atom for atom in pool)
    assert any("min64" in atom or "max64" in atom for atom in pool)
    assert all(len(atom.encode()) <= predicates.MAX_SOURCE_BYTES for atom in pool)
    assert len(atoms(GENERIC, rows, SearchLimits(max_atoms=7))) == 7


@pytest.mark.parametrize("policy", ["balanced", "stratified-v2"])
@pytest.mark.parametrize("depth", [1, 2, 3])
def test_generic_zero_slot_atoms_exclude_stack_registers_without_shifting_values(policy, depth):
    rows = [snapshot(rsp=123, rbp=456, r8=789, r15=987), snapshot(rsp=124, rbp=457, r8=790, r15=988)]
    limits = SearchLimits(search_policy=policy, operand_depth=depth, max_atoms=512)
    pool = atoms(GENERIC, rows, limits)
    assert all("rsp" not in atom and "rbp" not in atom for atom in pool)
    assert "r8 == 789" in pool and "r15 == 987" in pool


def test_operand_depth_bounds_expansion_and_allows_nested_operands():
    leaf = atoms(GENERIC, [], SearchLimits(max_atoms=256, operand_depth=1))
    assert not any(f" {operation} " in atom for atom in leaf for operation in _ARITHMETIC)
    nested = atoms(GENERIC, [], SearchLimits(max_atoms=512, operand_depth=3))
    assert any(atom.startswith("((") and any(f" {op} " in atom for op in _ARITHMETIC) for atom in nested)


_ARITHMETIC = ("+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>")


def test_prediction_cache_invalidates_on_replacement_and_new_captures():
    space = Space(GENERIC, {"a": [snapshot(rax=1, rbx=1)]}, SearchLimits())
    rax, rbx = (("rax == 1",),), (("rbx == 1",),)
    assert space.predict(rax) == space.predict(rbx) == {"a": (1,)}
    assert space.predict(rax) == {"a": (1,)}
    space.update({"a": [snapshot(rax=0, rbx=1)], "b": [snapshot(rax=1, rbx=0)]})
    assert space.predict(rax) == {"a": (0,), "b": (1,)}
    assert space.predict(rbx) == {"a": (1,), "b": (0,)}
    assert any("rax" in atom for atom in space.atoms)
    assert any("rbx" in atom for atom in space.atoms)


def test_equal_predictive_states_retain_atoms_and_prediction_cache(monkeypatch):
    rows = [snapshot(rax=0), snapshot(rax=2)]
    space = Space(GENERIC, {"case": rows}, SearchLimits())
    program = (("1 / rax",),)
    expected = space.predict(program)
    membership = space.branch_membership(program)
    atoms_before, revision = space.atoms, space.revision

    def unexpected(*args, **kwargs):
        raise AssertionError("identical predictive evidence must not be recomputed")

    monkeypatch.setattr("taosc_llm.no_llm.space.atoms", unexpected)
    monkeypatch.setattr(predicates, "evaluate_cached_branch", unexpected)
    # Complete separately allocated captures may differ in observed descriptor
    # branch/id while retaining identical inputs to candidate prediction.
    copied = [predicates.CachedSnapshot(9, 1, row.registers, row.clamps, row.stack) for row in rows]
    space.update({"case": copied})
    assert space.revision == revision
    assert space.atoms is atoms_before
    assert space.predict(program) == expected
    assert space.branch_membership(program) is membership


@pytest.mark.parametrize("family,clamps,expression,after", [
    (GENERIC, (), "rax < 0", 0),
    (CWE, ((100, 110),), "1 * ((uint8_t *)s->rsp)[0] < i->end - i->begin", 1),
])
def test_only_cwe_stack_changes_affect_predictive_revision(family, clamps, expression, after):
    row = snapshot(clamps=clamps, stack=b"\x09")
    space = Space(family, {"case": [row]}, SearchLimits())
    program = ((expression,),)
    assert space.predict(program) == {"case": (0,)}
    revision = space.revision
    space.update({"case": [replace(row, stack=b"\x0a")]})
    assert space.revision == revision + (family == CWE)
    assert space.predict(program) == {"case": (after,)}


def test_branch_membership_matches_vector_sets_through_revision():
    zero, one, two = (snapshot(rax=value) for value in range(3))
    mixed = (zero, one, two, zero)
    rows = {"mixed": mixed, "alias": mixed, "fired": (one,), "empty": ()}
    labels = {"crashes": frozenset({"missing"})}
    limits = SearchLimits(max_atoms=16)
    space = Space(GENERIC, rows, limits, **labels)
    programs = ((), ((),), (("1 / rax",),), (("rax != 0", "1 / rax"),), (("rax == 1",),))

    def compare():
        membership, signatures = [], []
        for program in programs:
            prediction = space.branch_membership(program)
            vectors = space.predict(program)
            fired = space.case_mask(case for case, vector in vectors.items() if 1 in vector and 2 not in vector)
            trapped = space.case_mask(case for case, vector in vectors.items() if 2 in vector)
            assert prediction.fired == fired
            assert prediction.trapped == trapped
            membership.append(prediction.signature)
            signatures.append({(case, branch) for case, vector in vectors.items() for branch in vector})
        for i, signature in enumerate(signatures):
            assert all(case not in {"empty", "missing"} for case, _ in signature)
            for j, other in enumerate(signatures):
                assert (membership[i] ^ membership[j]).bit_count() == len(signature ^ other)

    compare()
    danger = programs[2]
    assert space.branch_membership(danger).fired == space.case_mask({"fired"})
    assert space.branch_membership(danger).trapped == space.case_mask({"mixed", "alias"})
    prior_revision = space.revision
    updated = {"a-first": (one,), "mixed": (two,)}
    space.update(updated)
    assert space.revision == prior_revision + 1
    # Membership ranks the union of neutral and later candidate states, while
    # predict retains the latest actual ordered trace rather than a fake union.
    assert space.predict(danger)["mixed"] == (0,)
    assert space.branch_membership(danger).trapped == space.case_mask({"mixed", "alias"})
    rebuilt = Space(GENERIC, rows, limits, **labels)
    rebuilt.update(updated)
    assert space.branch_membership(danger) == rebuilt.branch_membership(danger)


def test_capture_update_rebuilds_atom_boundaries_and_removes_invalid_stack_cells():
    limits = SearchLimits(max_atoms=512)
    generic = Space(GENERIC, {"case": [snapshot(rax=71)]}, limits)
    assert any("71" in atom for atom in generic.atoms)
    generic.update({"case": [snapshot(rax=83)]})
    assert any("83" in atom for atom in generic.atoms)
    cwe = Space(CWE, {"case": [snapshot(clamps=((1, 2),), stack=bytes(32))]}, limits)
    assert any(parse_candidate(CWE, atom).required_stack_bytes == 32 for atom in cwe.atoms)
    cwe.update({"shorter": [snapshot(clamps=((1, 2),), stack=bytes(3))]})
    assert all(parse_candidate(CWE, atom).required_stack_bytes <= 3 for atom in cwe.atoms)


def test_shared_capture_predictions_retain_order_length_and_traps():
    zero, two = snapshot(rax=0), snapshot(rax=2)
    rows = (zero, two, zero)
    space = Space(GENERIC, {"first": rows, "same": rows, "reverse": (two, zero),
                            "empty": ()}, SearchLimits())
    clauses = (("1 / rax",),)
    assert space.predict(clauses) == {"first": (2, 0, 2), "same": (2, 0, 2),
                                      "reverse": (0, 2), "empty": ()}
    space.update({"same": (two,)})
    assert space.predict(clauses) == {"first": (2, 0, 2), "same": (0,),
                                      "reverse": (0, 2), "empty": ()}


def test_cancelled_preprocessing_keeps_prior_capture_revision():
    polls = {"remaining": None}

    def check():
        if polls["remaining"] is not None:
            polls["remaining"] -= 1
            if polls["remaining"] == 0:
                raise SearchStopped("interrupted")

    space = Space(GENERIC, {"case": [snapshot(rax=1)]}, SearchLimits(), check=check)
    prior_atoms = space.atoms
    polls["remaining"] = 4
    with pytest.raises(SearchStopped, match="interrupted"):
        space.update({"case": [snapshot(rax=index) for index in range(600)]})
    polls["remaining"] = None
    assert space.atoms == prior_atoms
    assert space.predict((("rax == 1",),)) == {"case": (1,)}


@pytest.mark.parametrize("prediction_api", ["predict", "branch_membership"])
def test_cancelled_prediction_never_caches_a_partial_vector(prediction_api):
    polls = {"remaining": None}

    def check():
        if polls["remaining"] is not None:
            polls["remaining"] -= 1
            if polls["remaining"] == 0:
                raise SearchStopped("wall-time-reached")

    rows = [snapshot(rax=index % 3) for index in range(600)]
    space = Space(GENERIC, {"case": rows}, SearchLimits(), check=check)
    clauses = (("1 / rax",),)
    polls["remaining"] = 3
    predict = getattr(space, prediction_api)
    with pytest.raises(SearchStopped, match="wall-time"):
        predict(clauses)
    polls["remaining"] = None
    expected = tuple(predicates.evaluate_cached_predicate(parse_candidate(GENERIC, "1 / rax").parsed, rows))
    assert space.predict(clauses) == {"case": expected}
    assert len(expected) == 600 and set(expected) == {0, 1, 2}


def test_case_envelopes_admit_late_boundary_missing_the_observed_prefix():
    rows = {
        "a-normal": [snapshot(rax=value) for value in range(3000, 3032)],
        "z-target": [snapshot(rax=2000), snapshot(rax=4000)],
    }
    limits = SearchLimits(max_atoms=128, search_policy="boundaries")
    labels = {"crashes": frozenset({"z-target"}), "normals": frozenset({"a-normal"})}
    ordinary = Space(GENERIC, rows, replace(limits, search_policy="baseline"), **labels)
    guided = Space(GENERIC, rows, limits, **labels)
    assert "rax <= 2000" not in ordinary.atoms
    assert "rax <= 2000" in guided.atoms
    assert guided.predict((("rax <= 2000",),)) == {
        "a-normal": (0,) * 32, "z-target": (1, 0),
    }
    assert len(set(ordinary.atoms) & set(guided.atoms)) >= limits.max_atoms - 32


def test_case_envelopes_use_signed_per_case_extrema_and_keep_ordered_hits():
    rows = {
        "a": [snapshot(rax=-40), snapshot(rax=-5), snapshot(rax=100)],
        "b": [snapshot(rax=(1 << 64) - 10), snapshot(rax=9)],
        "normal": [snapshot(rax=0)],
        "unlabelled": [snapshot(rax=-999), snapshot(rax=999)],
        "empty": [],
    }
    space = Space(GENERIC, rows, SearchLimits(max_atoms=64),
                  crashes=frozenset({"a", "b", "empty", "missing"}),
                  normals=frozenset({"normal", "missing-normal"}))
    assert {"rax <= -10", "rax >= 9"} <= set(space.atoms)
    upper = space.predict((("rax <= -10",),))
    lower = space.predict((("rax >= 9",),))
    assert upper["a"] == (1, 0, 0) and upper["b"] == (1, 0)
    assert lower["a"] == (0, 0, 1) and lower["b"] == (0, 1)
    assert upper["normal"] == lower["normal"] == (0,)
    assert upper["empty"] == lower["empty"] == ()
    assert "missing" not in upper and "missing-normal" not in lower


def _case_weighted_rows():
    return {
        "target": [snapshot(rax=101, rbx=201)],
        "heavy": [snapshot(rax=100, rbx=300)] * 100,
        "light-a": [snapshot(rax=300, rbx=100)],
        "light-b": [snapshot(rax=300, rbx=100)],
    }


def test_boundary_budget_ranks_normal_cases_not_number_of_hits():
    rows = _case_weighted_rows()
    space = Space(GENERIC, rows, SearchLimits(max_atoms=2),
                  crashes=frozenset({"target"}),
                  normals=frozenset({"heavy", "light-a", "light-b"}))
    # This boundary activates one normal case with 100 hits. Its competitor
    # activates two normal cases with one hit each: fewer hits is NOT better.
    normals = ("heavy", "light-a", "light-b")
    predictions = [space.predict(((atom,),)) for atom in space.atoms]
    preferred = [vector for vector in predictions if vector["target"] == (1,)
                 and sum(any(vector[case]) for case in normals) == 1]
    assert len(preferred) == 1
    competitor = space.predict((("rbx <= 201",),))
    assert sum(any(competitor[case]) for case in normals) == 2
    assert sum(sum(preferred[0][case]) for case in normals) == 100
    assert sum(sum(competitor[case]) for case in normals) == 2


def test_boundary_slots_prefer_distinct_discriminating_outcomes():
    space = Space(GENERIC, _case_weighted_rows(), SearchLimits(max_atoms=4),
                  crashes=frozenset({"target"}),
                  normals=frozenset({"heavy", "light-a", "light-b"}))
    # Equivalent register spellings must not consume both proposal slots, nor
    # may the many constant-register always-firing envelopes crowd them out.
    normals = ("heavy", "light-a", "light-b")
    predictions = [space.predict(((atom,),)) for atom in space.atoms]
    activated = {frozenset(case for case in normals if any(vector[case]))
                 for vector in predictions if vector["target"] == (1,)}
    assert frozenset({"heavy"}) in activated
    assert frozenset({"light-a", "light-b"}) in activated


@pytest.mark.parametrize("cap", (1, 2, 3, 7, 64))
def test_guided_atoms_share_the_existing_cap_and_leave_ordinary_slots(cap):
    rows = _case_weighted_rows()
    limits = SearchLimits(max_atoms=cap)
    ordinary = Space(GENERIC, rows, replace(limits, search_policy="baseline"))
    guided = Space(GENERIC, rows, limits, crashes=frozenset({"target"}),
                   normals=frozenset({"heavy", "light-a", "light-b"}))
    assert len(guided.atoms) == cap
    assert len(set(guided.atoms) & set(ordinary.atoms)) >= cap - min(32, cap // 2)
    descriptors = [parse_candidate(GENERIC, atom).descriptor for atom in guided.atoms]
    assert len(set(descriptors)) == cap


def test_boundary_revision_retains_union_evidence_and_reconstructs_for_resume():
    limits = SearchLimits(max_atoms=64)
    labels = {"crashes": frozenset({"z-target"}), "normals": frozenset({"a-normal"})}
    rows = {"a-normal": [snapshot(rax=value) for value in range(3000, 3032)],
            "z-target": [snapshot(rax=2000)]}
    space = Space(GENERIC, rows, limits, **labels)
    assert "rax <= 2000" in space.atoms
    replacement = [snapshot(rax=1900)]
    space.update({"z-target": replacement})
    assert "rax <= 1900" in space.atoms
    rebuilt = Space(GENERIC, rows, limits, **labels)
    rebuilt.update({"z-target": replacement})
    assert space.atoms == rebuilt.atoms
    assert space.predict((("rax <= 1900",),)) == rebuilt.predict((("rax <= 1900",),))


@pytest.mark.parametrize("policy", ("baseline", "refine", "boundaries", "balanced", "composed", "adaptive"))
def test_search_policy_only_enables_boundaries_for_guided_atom_modes(policy):
    rows = {"a-normal": [snapshot(rax=value) for value in range(3000, 3032)],
            "z-target": [snapshot(rax=2000)]}
    limits = SearchLimits(max_atoms=64, search_policy=policy)
    space = Space(GENERIC, rows, limits, crashes=frozenset({"z-target"}),
                  normals=frozenset({"a-normal"}))
    assert ("rax <= 2000" in space.atoms) == (policy not in ("baseline", "refine"))
    unlabelled = Space(GENERIC, rows, limits)
    assert "rax <= 2000" not in unlabelled.atoms
    no_captures = Space(GENERIC, {"empty": []}, limits,
                        crashes=frozenset({"empty", "missing"}))
    assert no_captures.atoms == atoms(GENERIC, [], limits)


def test_limits_and_family_mismatches_are_rejected():
    space = Space(GENERIC, {}, SearchLimits(max_clauses=1, max_factors=1))
    with pytest.raises(ValueError, match="max_clauses"):
        space.predict((("1",), ("0",)))
    with pytest.raises(ValueError, match="max_factors"):
        space.predict((("1", "0"),))
    with pytest.raises(ValueError, match="family"):
        atoms(CWE, [snapshot()], SearchLimits())
    with pytest.raises(ValueError, match="family"):
        atoms(GENERIC, [snapshot(clamps=((1, 2),))], SearchLimits())
    with pytest.raises(ValueError, match="unsupported"):
        compose("ERM CWE-823", ())


def observation_slots(count=1):
    return tuple({"id": index, "kind": "global", "width": 8, "signed": True,
                  "semantic_kind": "scalar", "rva": hex(4096 + index * 8)}
                 for index in range(count))


def observation_snapshot(*values, status=None, clamps=()):
    return replace(snapshot(clamps=clamps), observation_values=tuple(values),
                   observation_status=tuple(status if status is not None else (0,) * len(values)),
                   observation_plan_crc32=123)


def test_stratified_observations_separate_colliding_registers_with_nullable_guards():
    rows = {"target": [observation_snapshot(9)], "normal": [observation_snapshot(2)],
            "missing": [observation_snapshot(0, status=(1,))]}
    space = Space(GENERIC, rows, SearchLimits(search_policy="stratified-v2", max_atoms=16),
                  slots=observation_slots(), crashes=frozenset({"target"}),
                  normals=frozenset({"normal", "missing"}))
    separating = [atom for atom in space.atoms if space.predict(((atom,),)) ==
                  {"target": (1,), "normal": (0,), "missing": (0,)}]
    assert separating
    assert all("o0" in atom and "valid(o0)" in atom for atom in separating)
    assert len(space.atoms) <= 16
    assert space.predict((("o0 > 2",),))["missing"] == (2,)


def test_stratified_new_observations_split_behavior_classes_and_rebuild_resume_order():
    limits = SearchLimits(search_policy="stratified-v2", max_atoms=32, operand_depth=1)
    rows = {"target": [observation_snapshot(9, 9)], "normal": [observation_snapshot(2, 2)]}
    labels = {"slots": observation_slots(2), "crashes": frozenset({"target"}),
              "normals": frozenset({"normal", "new-normal"})}
    space = Space(GENERIC, rows, limits, **labels)
    prior = space.revision
    added = {"new-normal": [observation_snapshot(2, 9)]}
    space.update(added)
    assert space.revision == prior + 1
    rebuilt = Space(GENERIC, added | rows, limits, **labels)
    assert space.atoms == rebuilt.atoms
    vectors = {tuple(space.predict(((atom,),))[case][0] for case in ("target", "normal", "new-normal"))
               for atom in space.atoms}
    assert (1, 0, 0) in vectors and (1, 0, 1) in vectors
    assert len(vectors) == len(space.atoms)


def test_residual_pool_excludes_global_behaviors_and_cannot_borrow_changed_owner_hits():
    rows = {"a": [observation_snapshot(-5)], "b": [observation_snapshot(5)],
            "normal": [observation_snapshot(0)]}
    space = Space(GENERIC, rows, SearchLimits(search_policy="stratified-v2", max_atoms=1,
                                            operand_depth=1),
                  slots=observation_slots(), crashes=frozenset({"a"}),
                  normals=frozenset({"normal"}))
    local = space.residual_atoms(targets={"b": (0,)}, normals={"normal": None}, captures=rows)
    assert local and len(local) <= 1
    assert local == space.residual_atoms(targets={"b": (0,)}, normals={"normal": None}, captures=rows)
    global_vectors = {tuple(sorted(space.predict(((atom,),)).items())) for atom in space.atoms}
    for atom in local:
        predicted = space.predict(((atom,),))
        assert predicted["b"] == (1,) and predicted["normal"] == (0,)
        assert tuple(sorted(predicted.items())) not in global_vectors
    space.update({"b": [observation_snapshot(-5)]})
    assert space.residual_atoms(targets={"b": (0,)}, normals={"normal": None}, captures=rows) == ()


@pytest.mark.parametrize("decoys_cover_low", [False, True])
def test_stratified_cwe_atom_cap_keeps_broad_cut_and_composition_factors(decoys_cover_low):
    # Each of the 72 distinct scaled sizes fits the largest clamp. In the
    # second variant those same factors all divert just the low target, so
    # moving no-fire factors to the end of a regression-only sort won't do.
    decoys = tuple(range(11, 46, 2))
    sizes = {value * scale for value in decoys for scale in (1, 2, 4, 8)}
    clamps = tuple((4096, 4096 + size) for size in sorted(sizes | {512}))

    def hit(value):
        operands = (600,) * len(decoys) if decoys_cover_low and value == 3 else decoys
        return observation_snapshot(*operands, value, 1 << 63, clamps=clamps)

    rows = {"low": [hit(3)], "high": [hit(4)], "collision": [hit(4)], "fit": [hit(5)]}
    limits = SearchLimits(search_policy="stratified-v2", max_atoms=64)
    labels = dict(slots=observation_slots(len(decoys) + 2), crashes=frozenset({"low", "high"}),
                  normals=frozenset({"collision", "fit"}))
    space = Space(CWE, rows, limits, **labels)
    assert len(space.atoms) == limits.max_atoms
    vectors = [space.predict(((atom,),)) for atom in space.atoms]
    # The broad cut incurs one unavoidable regression; the narrower one
    # reaches only the low target. Both must survive the final cap.
    assert {"low": (1,), "high": (1,), "collision": (1,), "fit": (0,)} in vectors
    assert {"low": (1,), "high": (0,), "collision": (0,), "fit": (0,)} in vectors
    assert any(vector["low"] == (2,) for vector in vectors)
    assert any(all(value == (0,) for value in vector.values()) for vector in vectors)
    assert space.atoms == Space(CWE, dict(reversed(rows.items())), limits, **labels).atoms


def test_stratified_cwe_no_fire_factors_survive_for_same_clamp_composition():
    clamps = ((100, 200), (300, 400))
    rows = {"target": [observation_snapshot(110, 310, clamps=clamps)],
            "normal": [observation_snapshot(110, 120, clamps=clamps)]}
    space = Space(CWE, rows, SearchLimits(search_policy="stratified-v2", max_atoms=8),
                  slots=observation_slots(2), crashes=frozenset({"target"}), normals=frozenset({"normal"}))
    no_fire = [atom for atom in space.atoms if space.predict(((atom,),)) == {"target": (0,), "normal": (0,)}]
    assert any(space.predict(((a,), (b,))) == {"target": (1,), "normal": (0,)}
               for a in no_fire for b in no_fire)


def test_stratified_cwe_observation_leaves_use_guarded_canonical_same_clamp_trees():
    rows = {"target": [observation_snapshot(250, 350, clamps=((100, 200), (300, 400)))],
            "normal": [observation_snapshot(150, 350, clamps=((100, 200), (300, 400)))],
            "missing": [observation_snapshot(0, 0, status=(1, 1), clamps=((100, 200),))]}
    space = Space(CWE, rows, SearchLimits(search_policy="stratified-v2", max_atoms=16),
                  slots=observation_slots(2), crashes=frozenset({"target"}),
                  normals=frozenset({"normal"}))
    leaves = [atom for atom in space.atoms if "o0 >= i->begin" in atom]
    assert leaves
    assert all("valid(o0)" in atom for atom in leaves)
    first = "valid(o0) && (o0 >= i->begin && o0 < i->end)"
    second = "valid(o1) && (o1 >= i->begin && o1 < i->end)"
    assert space.predict(((first,),))["target"] == (1,)
    assert space.predict(((first,),))["normal"] == (0,)
    assert space.predict(((first,),))["missing"] == (1,)
    # The second safe alternative may match another clamp. It must be reduced
    # inside the whole safe block, not ORed as an independently scored jump.
    assert space.predict(((first, second),))["target"] == (0,)
    assert space.predict(((first,), (second,)))["normal"] == (1,)


@pytest.mark.parametrize("family,clamps", [(GENERIC, ()), (CWE, ((100, 200),))])
@pytest.mark.parametrize("cap", [1, 7, 64])
def test_stratified_zero_slots_exactly_preserves_balanced_pool(family, clamps, cap):
    rows = {"target": [snapshot(rax=-3, clamps=clamps)],
            "normal": [snapshot(rax=2, clamps=clamps)]}
    labels = {"crashes": frozenset({"target"}), "normals": frozenset({"normal"})}
    balanced = Space(family, rows, SearchLimits(max_atoms=cap), **labels)
    stratified = Space(family, rows, SearchLimits(max_atoms=cap, search_policy="stratified-v2"), **labels)
    assert stratified.atoms == balanced.atoms
    assert stratified.residual_atoms(targets={"target": None}, normals={"normal": None}) == ()


@pytest.mark.parametrize("policy", ["baseline", "boundaries", "refine", "balanced", "composed", "adaptive"])
def test_legacy_policy_keeps_full_ordinary_vocabulary_with_bound_slots(policy):
    rows = {"target": [observation_snapshot(9)], "normal": [observation_snapshot(2)]}
    limits = SearchLimits(max_atoms=64, search_policy=policy)
    labels = {"crashes": frozenset({"target"}), "normals": frozenset({"normal"})}
    with_metadata = Space(GENERIC, rows, limits, slots=observation_slots(), **labels)
    assert with_metadata.atoms == Space(GENERIC, rows, limits, **labels).atoms
    assert any(" / " in atom or " % " in atom for atom in with_metadata.atoms)


def test_cancelled_stratified_preprocessing_does_not_publish_partial_revision():
    armed = False
    calls = 0

    def check():
        nonlocal calls
        if armed:
            calls += 1
            if calls == 20:
                raise SearchStopped("interrupted")

    rows = {"target": [observation_snapshot(9)], "normal": [observation_snapshot(2)]}
    space = Space(GENERIC, rows, SearchLimits(search_policy="stratified-v2", max_atoms=16),
                  slots=observation_slots(), crashes=frozenset({"target"}),
                  normals=frozenset({"normal"}), check=check)
    before = space.atoms, space.revision, space.predict((("o0 > 2",),))
    armed = True
    with pytest.raises(SearchStopped, match="interrupted"):
        space.update({"target": [observation_snapshot(11)]})
    armed = False
    assert (space.atoms, space.revision, space.predict((("o0 > 2",),))) == before
