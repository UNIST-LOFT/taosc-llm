"""Family parsing preserves the authoritative offline/native descriptor semantics."""

import pytest
from binradar import binradar_taosc_predicates as predicates
from taosc_llm.family import parse_candidate, grammar_contract


def test_generic_polarity_and_traps():
    candidate = parse_candidate("ERM generic", "  rax <= 0\n")
    assert candidate.expression == "rax <= 0"
    assert candidate.source_predicate == "(rax <= 0) == 0"
    assert candidate.required_stack_bytes == 0
    for value, branch in ((-1, 1), (0, 1), (1, 0)):
        assert predicates.eval_patch_str(candidate.descriptor, [value] + [0] * 15) == branch
    trapped = parse_candidate("ERM generic", "1 / rax")
    with pytest.raises(predicates.PredicateTrap):
        predicates.eval_patch_str(trapped.descriptor, [0] * 16)


@pytest.mark.parametrize("expression,descriptor,stack_bytes", [
    ("s->rax >= i->begin && s->rax < i->end", "c1p0", 0),
    ("((uint64_t *)s->rsp)[2] >= i->begin && ((uint64_t *)s->rsp)[2] < i->end", "c1s64i2", 24),
    ("4 * ((uint16_t *)s->rsp)[3] < i->end - i->begin", "c2s16i3q4", 8),
    ("8 * s->rdx < i->end - i->begin", "c2p3q8", 0),
    ("2 * ((uint32_t *)s->rsp)[3] <= i->end - i->begin", "c4s32i3q2", 16),
    ("valid(o1) && o1 >= s->rdx", "c3AV1c5o1Gp3", 0),
    ("!valid(o1)", "c3I1", 0),
    ("!valid(o1) || (o1 >= s->rdx)", "c3OI1c5o1Gp3", 0),
    ("valid(o0) && o0 >= 724", "c3AV0c5o0Gu724", 0),
    ("o1 != o0 || 1 * o1 <= i->end - i->begin", "c3Oc5o1!o0c4o1q1", 0),
])
def test_typed_candidate_roundtrip(expression, descriptor, stack_bytes):
    candidate = parse_candidate("ERM CWE-805", expression)
    assert candidate.source_predicate == expression
    assert candidate.descriptor == descriptor
    assert candidate.required_stack_bytes == stack_bytes
    assert predicates.parse_predicate_descriptor(descriptor) == candidate.parsed


def test_cwe805_pointer_clamps_and_size_overflow():
    pointer = parse_candidate("ERM CWE-805", "s->rax >= i->begin && s->rax < i->end")
    for value, branch in ((99, 1), (100, 0), (131, 0), (132, 1)):
        assert predicates.CWE805_branch_taken(pointer.parsed, [value] + [0] * 15, b"", [(100, 132)]) == branch
    size = parse_candidate("ERM CWE-805", "8 * s->rax < i->end - i->begin")
    assert predicates.CWE805_branch_taken(size.parsed, [(1 << 64) - 1] + [0] * 15, b"", [(100, 132)]) == 2
    stack = parse_candidate("ERM CWE-805", "1 * ((uint32_t *)s->rsp)[1] < i->end - i->begin")
    assert stack.required_stack_bytes == 8
    assert predicates.CWE805_branch_taken(stack.parsed, [0] * 16,
                                         b"\0" * 4 + (31).to_bytes(4, "little"), [(100, 132)]) == 0
    assert predicates.CWE805_branch_taken(stack.parsed, [0] * 16,
                                         b"\0" * 4 + (32).to_bytes(4, "little"), [(100, 132)]) == 1


@pytest.mark.parametrize("expression", [
    "rax != 0", "s->rax >= i->begin && s->rbx < i->end",
    "3 * s->rax < i->end - i->begin",
    "1 * ((uint64_t *)s->rsp)[0] < i->end - i->begin",
    "1 * ((uint32_t *)s->rsp)[65536] < i->end - i->begin",
    "s->rax >= i->begin && s->rax < i->end; return 1",
    "o0 >= -1", "o0 >= +1", "o0 >= 0xff", "o0 >= 18446744073709551616",
    "o0 = 1", "o0 >= s->rip", "o0 >= rax", "o0 > ((uint64_t *)s->rsp)[0]",
    "o0 > 1 + 2", "s->rdx <= o0", "valid(o0) == 1", "o0 < o64", "o64 < o0",
    "!valid(o64)", "!!valid(o0)", "!(valid(o0))", "!(o0 >= s->rdx)",
    "1 * s->rdx <= i->end - i->begin + 1",
])
def test_cwe805_rejects_noncanonical_or_unrepresentable_predicates(expression):
    with pytest.raises(ValueError):
        parse_candidate("ERM CWE-805", expression)


@pytest.mark.parametrize("expression,branch", [
    ("2 && 4", 1), ("2 || 4", 1), ("2 & 4", 0),
    ("0 && (1 / 0)", 0), ("1 || (1 / 0)", 1),
    ("1 || 0 && 0", 1), ("(1 || 0) && 0", 0),
    ("(0 && (1 / 0)) + 7", 1),
    ("((1 || (1 / 0)) == 1) && rax", 1),
])
def test_generic_logical_safe_lowering(expression, branch):
    candidate = parse_candidate("ERM generic", expression)
    assert predicates.eval_patch_str(candidate.descriptor, [2] + [0] * 15) == branch
    assert candidate.source_predicate == f"({expression}) == 0"


@pytest.mark.parametrize("expression", [
    "1 && (1 / 0)", "0 || (1 / 0)",
    "(1 / 0) || 1", "(1 / 0) && 0",
])
def test_generic_visited_logical_traps(expression):
    candidate = parse_candidate("ERM generic", expression)
    with pytest.raises(predicates.PredicateTrap):
        predicates.eval_patch_str(candidate.descriptor, [0] * 16)


@pytest.mark.parametrize("operator,branch", [("&&", 1), ("||", 0)])
def test_cwe805_logical_tree_uses_one_clamp(operator, branch):
    expression = ("(s->rax >= i->begin && s->rax < i->end) " + operator
                  + " (s->rbx >= i->begin && s->rbx < i->end)")
    candidate = parse_candidate("ERM CWE-805", expression)
    assert isinstance(candidate.parsed, predicates.CWE805LogicalPredicate)
    assert predicates.parse_predicate_descriptor(candidate.descriptor) == candidate.parsed
    assert predicates.CWE805_branch_taken(candidate.parsed, [110, 310] + [0] * 14,
                                         b"", [(100, 200), (300, 400)]) == branch


def test_cwe805_short_circuit_and_whole_tree_stack_extent():
    pointer = "(s->rax >= i->begin && s->rax < i->end)"
    overflow = "(8 * s->rbx < i->end - i->begin)"
    registers = [110, (1 << 64) - 1] + [0] * 14
    skipped = parse_candidate("ERM CWE-805", f"{pointer} || {overflow}")
    visited = parse_candidate("ERM CWE-805", f"{overflow} || {pointer}")
    assert predicates.CWE805_branch_taken(skipped.parsed, registers, b"", [(100, 200)]) == 0
    assert predicates.CWE805_branch_taken(visited.parsed, registers, b"", [(100, 200)]) == 2
    stack = parse_candidate("ERM CWE-805", f"{pointer} || (1 * ((uint32_t *)s->rsp)[3] < i->end - i->begin)")
    assert stack.required_stack_bytes == 16


def test_candidate_source_bound_applies_before_whitespace_normalization():
    with pytest.raises(ValueError, match="UTF-8"):
        parse_candidate("ERM generic", " " * predicates.MAX_SOURCE_BYTES + "0")


@pytest.mark.parametrize("patch_format", ["", "Single CWE-805", "ERM CWE-823"])
def test_formats_are_explicit(patch_format):
    with pytest.raises(ValueError):
        parse_candidate(patch_format, "0")
    with pytest.raises(ValueError):
        grammar_contract(patch_format)


@pytest.mark.parametrize("expression,values,status,branch", [
    ("o0 > 3", (7,), (0,), 1),
    ("o0 > 3", (2,), (0,), 0),
    ("valid(o0) && o0 > 3", (0,), (1,), 0),
    ("valid(o0) || rax == 0", (0,), (4,), 1),
    ("valid(o0)", (7,), (0,), 1),
])
def test_observation_family_uses_recorded_scalars_and_validity(expression, values, status, branch):
    candidate = parse_candidate("ERM generic", expression, observation_count=1)
    assert predicates.parse_predicate_descriptor(candidate.descriptor) == candidate.parsed
    assert predicates.eval_patch_str(candidate.descriptor, [0] * 16,
        observation_values=values, observation_status=status) == branch


@pytest.mark.parametrize("status", [1, 2, 3, 4])
def test_unguarded_unavailable_observation_strictly_traps(status):
    candidate = parse_candidate("ERM generic", "o0 == 0", observation_count=1)
    with pytest.raises(predicates.PredicateTrap):
        predicates.eval_patch_str(candidate.descriptor, [0] * 16,
            observation_values=(0,), observation_status=(status,))


@pytest.mark.parametrize("expression", ["1 || o1", "0 && valid(o1)", "o1 + 3"])
def test_observation_slot_bounds_cover_skipped_operands(expression):
    with pytest.raises(ValueError):
        parse_candidate("ERM generic", expression, observation_count=1)


@pytest.mark.parametrize("expression,branch", [
    ("valid(o1) && o1 >= s->rdx", 0), ("valid(o0) && o0 >= 724", 1),
    ("o1 == 18446744073709551615", 0), ("o1 != s->r15", 1),
    ("o0 < o1", 0), ("o1 < o0", 1), ("o1 <= s->r15", 0),
    ("o1 > o0", 0), ("o1 > s->r15", 1), ("o0 >= o1", 1),
    ("valid(o2) && o2 < o0", 1), ("valid(o2) && o0 < o2", 1),
    ("!valid(o2) || o2 >= s->rdx", 0), ("o2 >= s->rdx || !valid(o2)", 2),
    ("!valid(o0) || o0 >= 724", 1), ("!valid(o0) || !valid(o2) || o0 < o2", 0),
    ("o1 > 724 || o0 == o2", 0), ("o2 == o0 || o1 > 724", 2),
    ("o0 == o2 || o1 > 724", 2), ("o0 < o1 || 2 * o1 <= i->end - i->begin", 0),
    ("2 * o1 <= i->end - i->begin || o0 < o1", 2),
])
def test_cwe805_unsigned_observations_with_only_empty_clamps(expression, branch):
    candidate = parse_candidate("ERM CWE-805", expression, observation_count=3)
    parsed = predicates.parse_predicate_descriptor(candidate.descriptor)
    assert candidate.parsed == parsed
    maximum = (1 << 64) - 1
    registers = (0, 0, 0, 8) + (0,) * 11 + (maximum,)
    state = predicates.CachedSnapshot(0, 0, registers, ((0, 0),) * 256,
        observation_values=(723, maximum, 0), observation_status=(0, 0, 3))
    assert predicates.evaluate_cached_branch(parsed, state) == branch


@pytest.mark.parametrize("expression", ["valid(o0) || o1 >= 0", "valid(o0) || o0 >= o1",
                                         "valid(o0) || !valid(o1)"])
def test_cwe805_comparison_bounds_apply_to_both_skipped_operands(expression):
    with pytest.raises(ValueError, match="bound plan"):
        parse_candidate("ERM CWE-805", expression, observation_count=1)


def test_cwe805_inclusive_size_requires_nonempty_extent_and_same_clamp():
    size = "1 * s->rdx <= i->end - i->begin"
    pointer = "s->rdi >= i->begin && s->rdi < i->end"
    inclusive = parse_candidate("ERM CWE-805", size)
    combined = parse_candidate("ERM CWE-805", f"{pointer} && {size}")
    regs = [0] * 16
    evaluate = predicates.CWE805_branch_taken
    assert evaluate(inclusive.parsed, regs, b"", [(0, 0), (100, 100), (100, 99)]) == 1
    assert evaluate(inclusive.parsed, regs, b"", [(100, 102)]) == 0
    regs[3], regs[5] = 2, 100
    assert evaluate(combined.parsed, regs, b"", [(100, 102)]) == 0
    assert evaluate(combined.parsed, regs, b"", [(100, 101), (200, 202)]) == 1
    regs[3] = 3
    assert evaluate(inclusive.parsed, regs, b"", [(100, 102)]) == 1


def test_observation_slot_bounds_cover_cwe805_tree():
    expression = "(s->rax >= i->begin && s->rax < i->end) || (valid(o1) && 1 * o1 < i->end - i->begin)"
    with pytest.raises(ValueError):
        parse_candidate("ERM CWE-805", expression, observation_count=1)
    candidate = parse_candidate("ERM CWE-805", expression, observation_count=2)
    assert predicates.parse_predicate_descriptor(candidate.descriptor) == candidate.parsed


@pytest.mark.parametrize("guarded,status,values,expected", [
    (True, (0, 0), (110, 310), 1),
    (True, (1, 0), (0, 310), 1),
    (False, (1, 0), (0, 310), 2),
    (True, (0, 0), (110, 120), 0),
])
def test_cached_cwe805_observations_preserve_same_clamp_and_strict_trap(guarded, status, values, expected):
    import struct
    atom0 = '(o0 >= i->begin && o0 < i->end)'
    atom1 = '(o1 >= i->begin && o1 < i->end)'
    expression = (f'(valid(o0) && {atom0}) && (valid(o1) && {atom1})'
                  if guarded else f'{atom0} && {atom1}')
    candidate = parse_candidate('ERM CWE-805', expression, observation_count=2)
    clamps = [(100, 200), (300, 400)] + [(0, 0)] * 254
    raw = (predicates.CACHED_SNAPSHOT_HEADER.pack(predicates.CACHED_SNAPSHOT_MAGIC, 3,
               0, 0, 0, 2 | 8, 2, 17)
           + predicates.CACHED_SNAPSHOT_CLAMPS.pack(*(value for clamp in clamps for value in clamp))
           + predicates.CACHED_SNAPSHOT_REGS.pack(*([0] * 16))
           + bytes(status) + bytes(6) + struct.pack('<QQ', *values))
    states, error = predicates.parse_cached_snapshots(raw,
        expected_observation_count=2, expected_observation_plan_crc32=17)
    assert error is None
    assert predicates.evaluate_cached_predicate(candidate.parsed, states) == [expected]
