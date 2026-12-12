"""Revision-local generic and CWE proposals ranked from captured evidence.

Metadata restricts vocabulary; it never supplies a value, an outcome, or proof of
repair. Only ``predict`` evaluates a proposed expression. Space may share bounded
prediction caches and append-only value columns across ranking calls.
"""
from __future__ import annotations

from array import array
from dataclasses import dataclass
from itertools import combinations, islice
import re

from binradar import binradar_taosc_predicates as predicates

_REGISTERS = tuple(predicates.REGISTER_TO_VAR)
_MASK64 = (1 << 64) - 1
_ROLES = {"direct_fault": 0, "control_dep": 1, "addr_dep": 2}
_WEIGHTS = (5, 35, 10, 25, 15, 10)
_LEAVES = ("const", "var", "obs", "valid")
_ARITHMETIC = ("+", "-", "*", "/", "%", "<<", ">>", "&", "|", "^", "u+", "u-", "u~")


@dataclass
class _Variable:
    name: str
    ordinal: int
    slot: int | None
    role: int
    kind: str
    invariant: bool
    nullable: bool
    best: tuple[int, int]
    stability: int


class _Pool:
    """Bound the cheap screening queue as well as expensive predictions."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.items = {}

    def add(self, expression, rank, role):
        item = (rank, expression, role)
        prior = self.items.get(expression)
        if prior is None or item < prior:
            self.items[expression] = item
        if len(self.items) >= 2 * self.capacity:
            self.items = {item[1]: item for item in sorted(self.items.values())[:self.capacity]}

    def ordered(self):
        return sorted(self.items.values())[:self.capacity]


class _ComparisonPool:
    """Keep both ranking objectives through pruning, not just cut selection."""

    def __init__(self, capacity):
        self.regression = _Pool(capacity)
        self.coverage = _Pool(capacity)

    def add(self, expression, rank, role=None):
        self.regression.add(expression, rank, role)
        self.coverage.add(expression, (rank[1], rank[0], *rank[2:]), role)

    def ordered(self):
        # Each queue holds up to the full budget so agreement costs no slots.
        result = {}
        for choices in zip(self.regression.ordered(), self.coverage.ordered()):
            for _, expression, _ in choices:
                result[expression] = None
                if len(result) == self.regression.capacity:
                    return tuple(result)
        return tuple(result)


def _poll(check, turn=0):
    if check is not None and turn % 256 == 0:
        check()


def _populations(states, targets, normals, check):
    """A case gets one vote even when its selected trace repeats a state."""
    result = []
    for population in (targets, normals):
        masks = [0] * len(states)
        for ordinal, case in enumerate(sorted(population)):
            _poll(check)
            bit = 1 << ordinal
            for turn, index in enumerate(population[case]):
                _poll(check, turn)
                masks[index] |= bit
        result.append(masks)
    return result


def _address_literal(value):
    """Search policy, not pointer typing: QEMU arena or high user addresses.

    The 8–12 GiB arena and QEMU's 256–512 GiB mmap/stack/DSO arena cover
    observed guest literals. Do not classify every >32-bit scalar as a pointer.
    Explicit size/enum metadata wins in typed slot search; relational pointer
    operands never need these literals.
    """
    return ((2 << 32) <= value < (3 << 32)
            or (1 << 38) <= value < (1 << 39)
            or (1 << 40) <= value < (1 << 47))


def _type(name, slot, distinct, address_like):
    hint = str(slot.get("semantic_kind", "")).lower().removeprefix("kind_") if slot else ""
    if hint in ("pointer", "ptr", "address") or name in ("rsp", "rbp"):
        return "pointer"
    if hint == "size_or_index" or (slot and slot.get("kind") == "heap_meta"
                                   and slot.get("meta_op") != "is_live"):
        return "size"
    if hint in ("enum_or_flags", "enum", "flags"):
        return "enum"
    if address_like:
        return "pointer"
    return "enum" if distinct is not None and len(distinct) <= 16 else "scalar"


def _column(states, ordinal, slot_id, check, prior=None):
    """Immutable append-only value/type evidence, shared by residual pools."""
    if prior is None:
        values, statuses, distinct = array("q"), bytearray(), set()
        first, invariant, nullable, address_like = None, True, False, False
    else:
        old_values, old_statuses, distinct, invariant, nullable, address_like = prior
        values, statuses, distinct = array("q", old_values), bytearray(old_statuses), set(distinct)
        first = (statuses[0], values[0]) if values else None
    for position in range(len(values), len(states)):
        _poll(check, position)
        state = states[position]
        status = state.observation_status[slot_id] if slot_id is not None else 0
        value = predicates.wrap64(state.observation_values[slot_id] if slot_id is not None
                                  else state.registers[ordinal])
        observed = status, value
        if position == 0:
            first = observed
        elif observed != first:
            invariant = False
        values.append(value)
        statuses.append(status)
        nullable |= bool(status)
        if not status:
            if len(distinct) <= 16:
                distinct.add(value)
            address_like |= _address_literal(value) or any(begin <= value < end for begin, end in state.clamps)
    return values, bytes(statuses), frozenset(distinct), invariant, nullable, address_like


def _guard(expression, variables):
    nullable = sorted({var.slot for var in variables if var.slot is not None and var.nullable})
    if nullable:
        return " && ".join([*(f"valid(o{index})" for index in nullable), f"({expression})"])
    return expression


def _compatible(left, right):
    if left.kind == "pointer" or right.kind == "pointer":
        return left.kind == right.kind
    if left.kind == "enum" or right.kind == "enum":
        return left.kind == right.kind
    return True


def _numeric(var):
    return var.kind in ("scalar", "size")


def _cuts(entries, check):
    """Signed generic stumps plus target-enriched equalities."""
    best = {}
    for reverse, strict, inclusive in ((False, "<", "<="), (True, ">", ">=")):
        targets = normals = 0
        sequence = reversed(entries) if reverse else entries
        for turn, (value, target, normal) in enumerate(sequence):
            _poll(check, turn)
            for operator, t, n in ((strict, targets, normals),
                                    (inclusive, targets | target, normals | normal)):
                if not t:
                    continue
                rank = (n.bit_count(), -t.bit_count(), value)
                if operator not in best or rank < best[operator][0]:
                    best[operator] = (rank, operator, value)
            targets |= target
            normals |= normal
    result = list(best.values())
    equalities = []
    for turn, (value, target, normal) in enumerate(entries):
        _poll(check, turn)
        if target:
            equalities.append(((normal.bit_count(), -target.bit_count(), value), "==", value))
            if len(equalities) >= 32:
                equalities = sorted(equalities)[:4]
    equalities = sorted(equalities)[:4]
    result.extend(equalities)
    # Only four inequality scans, not one scan per distinct value.
    for _, _, value in equalities:
        targets = normals = 0
        for turn, (other, target, normal) in enumerate(entries):
            _poll(check, turn)
            if other != value:
                targets |= target
                normals |= normal
        if targets:
            result.append(((normals.bit_count(), -targets.bit_count(), value), "!=", value))
    return result


def _cwe_splits(sequence, votes, missing, preserve, check):
    """Sweep adjacent available values, keeping both case-ranking objectives."""
    targets, normals = (0, 0) if preserve else missing
    best = broad = None
    current = next(sequence)
    for turn, adjacent in enumerate(sequence):
        _poll(check, turn)
        t, n, mixed_t, mixed_n = votes.get(current, (0, 0, 0, 0))
        targets += t + (mixed_t if preserve else 0)
        normals += n + (mixed_n if preserve else 0)
        if targets:
            regression = (normals, -targets, current, adjacent)
            coverage = (-targets, normals, current, adjacent)
            if best is None or regression < best:
                best = regression
            if broad is None or coverage < broad:
                broad = coverage
        current = adjacent
    if best is not None:
        yield best
        if broad[2] != best[2]:
            yield broad[1], broad[0], broad[2], broad[3]


def _cwe_cuts(states, index, targets, normals, nullable, check):
    """Every available hit supplies a boundary; each case votes once per tail."""
    values = set()
    lows, highs = {}, {}
    missing = [0, 0]
    for side, population in enumerate((targets, normals)):
        for turn, trace in enumerate(population.values()):
            _poll(check, turn)
            low = high = None
            absent = False
            for hit, position in enumerate(trace):
                if hit and hit % 256 == 0:
                    _poll(check)
                state = states[position]
                if state.observation_status[index]:
                    absent = True
                    continue
                value = state.observation_values[index] & _MASK64
                values.add(value)
                if low is None or value < low:
                    low = value
                if high is None or value > high:
                    high = value
            if absent:
                missing[side] += 1
            if low is None:
                continue
            # Min/max decide any-hit diversion. Mixed cases already divert on
            # absence for valid &&, but need their extrema for !valid ||.
            for votes, value in ((lows, low), (highs, high)):
                if value not in votes:
                    votes[value] = [0, 0, 0, 0]
                votes[value][side + 2 * absent] += 1
    if len(values) < 2:
        return
    ordered = sorted(values)
    for preserve in ((False, True) if nullable else (False,)):
        # For a low firing tail ending at x before y, both > x and >= y
        # preserve safe flow. Mirror the split for the high tail.
        for sequence, votes, strict, inclusive in ((iter(ordered), lows, ">", ">="),
                                                    (reversed(ordered), highs, "<", "<=")):
            for n, t, current, adjacent in _cwe_splits(sequence, votes, missing, preserve, check):
                yield n, t, preserve, strict, current
                yield n, t, preserve, inclusive, adjacent


def _cwe_trace_ends(population, hits, check):
    """Group all hits of a case together and mark its last byte for voting."""
    start = len(hits)
    ends = bytearray()
    for turn, trace in enumerate(population.values()):
        _poll(check, turn)
        for hit, position in enumerate(trace):
            if hit and hit % 256 == 0:
                _poll(check)
            hits.append(position)
            ends.append(0)
        if trace:
            ends[-1] = 0x80
    return int.from_bytes(ends, "little") << (8 * start)


def _cwe_columns(slots, states, hits, high, check):
    """Pack unsigned within-state order classes; screen the whole revision."""
    cells = [(name, index, False) for name, index in predicates.REGISTER_TO_VAR.items()
             if name not in ("rsp", "rbp")]
    for index, slot in enumerate(slots):
        name = f"o{index}"
        if _type(name, slot, None, False) in ("scalar", "size"):
            cells.append((name, index, True))
    columns = {name: bytearray(len(states)) for name, _, _ in cells}
    nullable = set()
    for position, state in enumerate(states):
        _poll(check, position)
        lowest = min((begin for begin, end in state.clamps if begin < end), default=1 << 64)
        present = []
        for name, index, observed in cells:
            column = columns.get(name)
            if column is None:
                continue
            if observed and state.observation_status[index]:
                nullable.add(name)
                continue
            value = (state.observation_values if observed else state.registers)[index] & _MASK64
            if _address_literal(value) or (value >= lowest and any(begin <= value < end
                                                                    for begin, end in state.clamps)):
                del columns[name]
            else:
                present.append((column, value))
        # <= 64 slots + 14 registers. Zero denotes missing, equal values get
        # the same rank, and bit 7 stays free for borrow-free comparisons.
        order = {v: i for i, v in enumerate(sorted({v for _, v in present}), 1)}
        for column, value in present:
            column[position] = order[value]

    packed = {}
    bias = high - (high >> 7)  # 0x7f per byte: nonzero ranks set the high bit.
    for name, column in columns.items():
        _poll(check)
        ranks = int.from_bytes(map(column.__getitem__, hits), "little")
        packed[name] = ranks, (ranks + bias) & high
    return packed, nullable


def cwe_comparisons(*, slots, states, targets, normals, check=None):
    """Rank guarded safe comparisons by every participating case and hit.

    Space evaluates complete safe trees and owns behavior compression.
    """
    if len(slots) > 64:
        raise ValueError("observation slot count exceeds 64")
    if not slots or not states:
        return
    _poll(check)
    hits = []
    target = _cwe_trace_ends(targets, hits, check)
    if not target:
        return
    normal = _cwe_trace_ends(normals, hits, check)
    high = int.from_bytes(b"\x80" * len(hits), "little")
    fill = ((1 << (8 * len(hits))) - 1) ^ (target | normal)
    columns, nullable = _cwe_columns(slots, states, hits, high, check)

    def votes(fired):
        # Each trace is an independent integer with its top bit reserved.
        # Adding any nonzero hit pattern to all lower bits set raises that
        # bit exactly once, without carrying into the next case.
        covered = fill + (fired >> 1)
        return (covered & normal).bit_count(), -(covered & target).bit_count()

    registers, thresholds, pairs = _ComparisonPool(64), _ComparisonPool(64), _ComparisonPool(32)
    for index, slot in enumerate(slots):
        name = f"o{index}"
        if name not in columns:
            continue
        left, left_ok = columns[name]
        role = _ROLES.get(slot.get("slice_role"), 3)
        guard = f"valid({name})"
        cuts = _cwe_cuts(states, index, targets, normals, name in nullable, check)
        for n, neg_t, preserve, op, value in cuts:
            prefix = f"!{guard} ||" if preserve else f"{guard} &&"
            expression = f"{prefix} ({name} {op} {value})"
            thresholds.add(expression, (n, neg_t, op in ("<", ">"), role, index, preserve), role)

        for other, (right, right_ok) in columns.items():
            _poll(check)
            paired = other.startswith("o")
            if paired and int(other[1:]) <= index:
                continue
            # A byte's high bit survives subtraction iff the minuend's
            # rank is >= the other rank. Strict order excludes equal hits.
            available = left_ok & right_ok
            ge = (high + left - right) & available
            le = (high + right - left) & available
            equal = bool(ge & le)
            prefix = f"{guard} && valid({other})" if paired else guard
            rhs = other if paired else f"s->{other}"
            pool = pairs if paired else registers
            can_preserve = name in nullable or other in nullable
            for op, safe in ((">=", ge), ("<=", le), (">", available ^ le), ("<", available ^ ge)):
                # Missing hits divert only for valid &&. Require a possible
                # safe hit, which may be absence alone for !valid ||.
                preference = (role, not equal, len(op) == 1, op.startswith("<"), index)
                if safe and safe != high:
                    n, neg_t = votes(high ^ safe)
                    if neg_t:
                        pool.add(f"{prefix} && ({name} {op} {rhs})", (n, neg_t, *preference, False), role)
                if can_preserve and safe != available and (safe or available != high):
                    n, neg_t = votes(available ^ safe)
                    if neg_t:
                        absent = f"!{guard} || !valid({other})" if paired else f"!{guard}"
                        pool.add(f"{absent} || ({name} {op} {rhs})", (n, neg_t, *preference, True), role)

    # Preserve an early opportunity for each stream even under a tiny budget.
    streams = [pool.ordered() for pool in (registers, thresholds, pairs)]
    for turn in range(max(map(len, streams))):
        for stream in streams:
            if turn < len(stream):
                _poll(check)
                yield stream[turn]


def _fallback(expression, variables, operand_depth):
    """Use the canonical lexer/parser for fallback dependency/type screening."""
    if not isinstance(expression, str) or len(expression.encode()) > predicates.MAX_SOURCE_BYTES:
        return None
    try:
        root = predicates.Parser(predicates.tokenize_generic(expression)).parse()
    except ValueError:
        return None
    used, values, nodes = set(), set(), 0
    pending = [(root, 0)]
    while pending:
        node, depth = pending.pop()
        nodes += 1
        kind = node[0]
        if kind in ("var", "obs", "valid"):
            index = node[1] if kind == "var" else len(_REGISTERS) + node[1]
            if index >= len(variables):
                return None
            used.add(index)
            if kind != "valid":
                values.add(index)
        elif kind not in _LEAVES:
            depth = depth + 1 if kind in _ARITHMETIC else 0
            if depth >= operand_depth:
                return None
            pending.extend((child, depth) for child in node[1:])
    selected = [variables[index] for index in sorted(used)]
    # Fallback must not reintroduce pointer fitting or enum arithmetic suppressed
    # by typed streams. Relations involving pointers have their own safe stream.
    if not selected or all(var.invariant for var in selected) or any(var.kind == "pointer" for var in selected):
        return None
    if any(not _compatible(left, right) for left, right in combinations(selected, 2)):
        return None
    if any(var.kind == "enum" for var in selected):
        pending = [root]
        while pending:
            node = pending.pop()
            if node[0] in ("*", "/", "%", "<<", ">>"):
                return None
            if node[0] not in _LEAVES:
                pending.extend(node[1:])
    expression = re.sub(r"\bV([0-9]+)\b", r"valid(o\1)", expression)
    return _guard(expression, [variables[index] for index in sorted(values)]), selected, nodes


def rank_atoms(*, slots, groups, states, targets, normals, limit, predict,
               fallback=(), exclude=(), operand_depth=2, check=None, columns=None) -> tuple[str, ...]:
    """Return at most ``limit`` distinct full-state behaviors for generic ERM.

    ``predict`` must parse/validate the *whole* source with the bound slot count,
    then return packed little-bit-order ``(ones, traps)`` over all ``states``.
    Invalid/oversized proposals may raise ValueError; cancellation propagates.
    Subsets affect ranking only: guards and equivalence always use full states.
    Optional ``columns`` belongs to one Space's append-only state index; it
    caches compact value/status arrays and global type/availability evidence.
    Do not share it between independent or reordered state populations.

    Screening uses six soft quotas (5/35/10/25/15/10 percent), at most 8*limit
    canonical predictions, top-16 compatible fallback pairs, 256 group edges and
    32 group triples. At most 128 groups and 64 entries/group are inspected;
    each admits its best eight bound slots. Groups never authorize pointer
    ordering, subtraction, or arithmetic. Fallback consumes at most 8*limit
    input expressions. No discarded alternative is cached across revisions.
    """
    if len(slots) > 64:
        raise ValueError("observation slot count exceeds 64")
    if limit <= 0 or not states or not any(targets.values()):
        return ()
    _poll(check)
    capacity = 8 * limit
    pools = [_Pool(capacity) for _ in _WEIGHTS]
    target_masks, normal_masks = _populations(states, targets, normals, check)
    relevant = [index for index, (target, normal) in enumerate(zip(target_masks, normal_masks)) if target or normal]
    columns = {} if columns is None else columns
    variables = []

    def propose(tier, expression, used, score=(0, 0), preference=0):
        _poll(check)
        expression = _guard(expression, used)
        if len(expression.encode()) <= predicates.MAX_SOURCE_BYTES:
            role = min((var.role for var in used), default=3)
            pools[tier].add(expression, (*score, preference, role, len(expression), expression), role)

    for ordinal, name in enumerate((*_REGISTERS, *(f"o{index}" for index in range(len(slots))))):
        _poll(check)
        slot_id = ordinal - len(_REGISTERS) if ordinal >= len(_REGISTERS) else None
        slot = slots[slot_id] if slot_id is not None else None
        role = _ROLES.get(slot.get("slice_role"), 3) if slot else 3
        prior = columns.get(ordinal)
        if prior is None or len(prior[0]) != len(states):
            columns[ordinal] = _column(states, ordinal, slot_id, check, prior)
        values, statuses, distinct, invariant, nullable, address_like = columns[ordinal]
        buckets = {}
        ok_target = ok_normal = bad_target = bad_normal = 0
        c_and = n_and = _MASK64
        c_or = n_or = 0
        has_target = has_normal = False
        for turn, position in enumerate(relevant):
            _poll(check, turn)
            status, value = statuses[position], values[position]
            target, normal = target_masks[position], normal_masks[position]
            if status:
                bad_target |= target
                bad_normal |= normal
                continue
            ok_target |= target
            ok_normal |= normal
            previous = buckets.get(value, (0, 0))
            buckets[value] = (previous[0] | target, previous[1] | normal)
            raw = value & _MASK64
            if target:
                has_target = True
                c_and &= raw
                c_or |= raw
            if normal:
                has_normal = True
                n_and &= raw
                n_or |= raw
        var = _Variable(name, ordinal, slot_id, role, _type(name, slot, distinct, address_like),
                        invariant, nullable, (len(normals), 0),
                        (ok_target & bad_target).bit_count() + (ok_normal & bad_normal).bit_count())
        variables.append(var)
        if invariant:
            continue
        if slot_id is not None:
            # Availability is not a value read and must not guard itself.
            for operator, target, normal in (("==", bad_target, bad_normal), ("!=", ok_target, ok_normal)):
                if target:
                    score = (normal.bit_count(), -target.bit_count())
                    var.best = min(var.best, score)
                    expression = f"valid({name}) {operator} 0"
                    pools[0].add(expression, (*score, 0, role, len(expression), expression), role)
        if var.kind == "pointer":
            for expression in (f"{name} == 0", f"{name} != 0", f"{name} >= 0 && {name} < 4096"):
                propose(0, expression, [var])
            continue
        entries = sorted((value, *masks) for value, masks in buckets.items())
        cuts = _cuts(entries, check)
        for rank, operator, value in cuts:
            score = rank[:2]
            var.best = min(var.best, score)
            propose(1, f"{name} {operator} {value}", [var], score,
                    # Prefer range generalization over fitting a singleton.
                    int(operator in ("==", "!=")))
        # Explicit low-regression disjoint cuts are retained independently of
        # the best global stump. Interior target-only values enter equalities.
        normal_low = next((value for value, _, normal in entries if normal), None)
        if normal_low is not None:
            normal_high = next(value for value, _, normal in reversed(entries) if normal)
            for operator, value in (("<", normal_low), (">", normal_high)):
                propose(1, f"{name} {operator} {value}", [var], (0, var.best[1]))
        if has_target and has_normal and operand_depth >= 2:
            for mask, expected in ((c_and & ~n_or & _MASK64, True),
                                   (~c_or & n_and & _MASK64, False)):
                bits = [1 << index for index in range(64) if mask & (1 << index)]
                # One aggregate and bounded 1/2/3/4-bit prefixes, not 2**64 masks.
                masks = dict.fromkeys([mask, *bits[:4], *(sum(bits[:width]) for width in (2, 3, 4))])
                for chosen in masks:
                    if chosen:
                        value = predicates.wrap64(chosen)
                        expected_value = value if expected else 0
                        propose(2, f"({name} & {value}) == {expected_value}", [var], var.best)
        for operator in ("<", ">="):
            propose(2, f"{name} {operator} 0", [var], var.best)

    def variable_rank(var):
        return (*var.best, var.role, var.stability, var.invariant, var.ordinal)

    ranked = sorted(variables, key=variable_rank)
    top = ranked[:16]
    edges, triples = {}, {}
    for group in islice(groups, 128):
        _poll(check)
        if not isinstance(group, (tuple, list)):
            continue
        admitted = set()
        for index in islice(group, 64):
            _poll(check)
            if type(index) is int and 0 <= index < len(slots):
                admitted.add(index + len(_REGISTERS))
        selected = sorted((variables[index] for index in admitted), key=variable_rank)[:8]
        for left, right in combinations(selected, 2):
            key = tuple(sorted((left.ordinal, right.ordinal)))
            if len(edges) < 256:
                edges.setdefault(key, (left, right))
        for selected_triple in combinations(selected, 3):
            key = tuple(sorted(var.ordinal for var in selected_triple))
            if len(triples) < 32:
                triples.setdefault(key, selected_triple)
    paired = [(0, pair) for pair in edges.values()]
    seen = set(edges)
    for left, right in combinations(top, 2):
        _poll(check)
        key = tuple(sorted((left.ordinal, right.ordinal)))
        if key not in seen:
            paired.append((1, (left, right)))
    for preference, (left, right) in paired:
        _poll(check)
        if (left.invariant and right.invariant) or not _compatible(left, right):
            continue
        score = min(left.best, right.best)
        operators = ("==", "!=") if left.kind in ("pointer", "enum") else ("<", ">", "<=", ">=", "==", "!=")
        for operator in operators:
            propose(3, f"{left.name} {operator} {right.name}", [left, right], score, preference)
        if operand_depth >= 2 and _numeric(left) and _numeric(right):
            for a, b in ((left, right), (right, left)):
                for scale in (1, 2, 4, 8):
                    for operator in ("<", ">"):
                        propose(4, f"({a.name} * {scale}) {operator} {b.name}", [a, b], score, preference)
                for operation in ("+", "-"):
                    for operator in ("<", ">"):
                        # Explicit signed wrapping comparisons, evaluated only
                        # by the canonical engine, not unsigned overflow tests.
                        propose(4, f"({a.name} {operation} {b.name}) {operator} {a.name}", [a, b], score, preference)
    for triple in triples.values():
        _poll(check)
        if operand_depth < 2 or not all(_numeric(var) for var in triple):
            continue
        if all(var.invariant for var in triple):
            continue
        score = min(var.best for var in triple)
        for c in triple:
            a, b = (var for var in triple if var is not c)
            for left, right in ((a, b), (b, a)):
                for operation in ("+", "-"):
                    for operator in ("<", ">", "<=", ">="):
                        propose(4, f"({left.name} {operation} {right.name}) {operator} {c.name}", triple, score)
                if operand_depth >= 3:
                    for scale in (2, 4, 8):
                        for operator in ("<", ">"):
                            propose(4, f"({left.name} + ({right.name} * {scale})) {operator} {c.name}", triple, score)
    for expression in islice(fallback, capacity):
        _poll(check)
        screened = _fallback(expression, variables, operand_depth)
        if screened is not None:
            expression, used, nodes = screened
            role = min(var.role for var in used)
            score = min(var.best for var in used)
            pools[5].add(expression, (*score, nodes, role, len(expression), expression), role)

    ordered = [pool.ordered() for pool in pools]
    quotas = [capacity * weight // 100 for weight in _WEIGHTS]
    remainder = capacity - sum(quotas)
    for tier in sorted(range(6), key=lambda tier: (-(capacity * _WEIGHTS[tier] % 100), tier))[:remainder]:
        quotas[tier] += 1
    # Even a one-atom result screens eight proposals: rounding must not erase
    # availability (or fallback diversity) from that small screening budget.
    for tier in range(6):
        if not quotas[tier]:
            donor = max(range(6), key=lambda index: quotas[index])
            quotas[donor] -= 1
            quotas[tier] = 1
    selected, seen = [], set()
    for tier, items in enumerate(ordered):
        for item in items[:quotas[tier]]:
            if item[1] not in seen:
                selected.append((tier, item))
                seen.add(item[1])
    # Unused quotas spill into a deterministic cross-tier round robin.
    positions = list(quotas)
    while len(selected) < capacity:
        changed = False
        for tier, items in enumerate(ordered):
            while positions[tier] < len(items):
                item = items[positions[tier]]
                positions[tier] += 1
                if item[1] not in seen:
                    selected.append((tier, item))
                    seen.add(item[1])
                    changed = True
                    break
            if len(selected) == capacity:
                break
        if not changed:
            break

    excluded = set(exclude)
    representatives = {}
    for tier, (_, expression, role) in selected:
        _poll(check)
        try:
            ones, traps = predict(expression)
        except ValueError:
            # Whole-expression parser/descriptor/depth/slot limits win over
            # heuristic generation, including accumulated validity guards.
            continue
        signature = (ones, traps)
        if signature in excluded:
            continue
        fired_targets = fired_normals = 0
        for turn, index in enumerate(relevant):
            _poll(check, turn)
            if ones[index // 8] & (1 << (index % 8)):
                fired_targets |= target_masks[index]
                fired_normals |= normal_masks[index]
        if not fired_targets:
            continue
        # Exact signatures retain every ordered outcome and trap, even outside
        # the residual subset. Canonical token count is AST node count here
        # (parentheses and validity's source sugar are not AST nodes).
        tokens = predicates.tokenize_generic(expression)
        nodes = sum(token not in ("(", ")") for token in tokens)
        representative_rank = (role, nodes, len(expression.encode()), expression)
        rank = (bool(any(traps)), fired_normals.bit_count(), -fired_targets.bit_count(),
                *representative_rank)
        prior = representatives.get(signature)
        if prior is None or representative_rank < prior[1]:
            representatives[signature] = (rank, representative_rank, expression)
        if len(representatives) >= 2 * limit:
            # Class rank can only improve as better spellings arrive. Keeping
            # the best prefix classes is exact; a later improved spelling can
            # re-enter. Do not retain 8*limit long full-state signature pairs.
            representatives = dict(sorted(representatives.items(), key=lambda item: item[1])[:limit])
    return tuple(item[2] for item in sorted(representatives.values())[:limit])
