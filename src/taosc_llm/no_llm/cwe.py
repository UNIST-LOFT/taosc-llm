"""Prediction-only CWE-805 safe trees. A lane is a clamp visit, not a hit."""
from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
from itertools import zip_longest

from binradar import binradar_taosc_predicates as predicates

from ..family import parse_candidate


_SET_BITS = tuple(tuple(i for i in range(8) if byte & (1 << i)) for byte in range(256))


def _case_projection(state_cases, check):
    """Share case unions across equivalent reductions, including mixed traces."""
    size = (len(state_cases) + 7) // 8
    blocks = []
    for start in range(0, len(state_cases), 8):
        if check is not None and start % 256 == 0:
            check()
        mask = 0
        for i in range(start, min(start + 8, len(state_cases))):
            mask |= state_cases[i]
        blocks.append(mask)
    case_bytes = (max(map(int.bit_length, blocks), default=0) + 7) // 8

    @lru_cache(maxsize=min(4096, max(1, (16 << 20) // (size + case_bytes + 128))))
    def project(bits):
        result = 0
        for block, byte in enumerate(bits.to_bytes((bits.bit_length() + 7) // 8, 'little')):
            if check is not None and block % 256 == 0:
                check()
            if byte == 255:
                result |= blocks[block]
            elif byte:
                for offset in _SET_BITS[byte]:
                    result |= state_cases[8 * block + offset]
        return result

    return project


def _dependencies(tree):
    """Only equality of inputs is needed; leave evaluation to the canonical tree."""
    cells = {}
    clamps = False
    pending = [tree]
    while pending:
        node = pending.pop()
        if isinstance(node, predicates.CWE805LogicalPredicate):
            pending.extend((node.right, node.left))
        elif isinstance(node, (predicates.CWE805ValidPredicate, predicates.CWE805ComparisonPredicate)):
            cells[predicates.ObservationCell(node.index)] = None
            if isinstance(node, predicates.CWE805ComparisonPredicate) and not isinstance(node.right, int):
                cells[node.right] = None
        else:
            cells[node.cell] = None
            clamps = True
    return tuple(cells), clamps


def _operand(cell):
    if isinstance(cell, predicates.RegisterCell):
        index = cell.register_index
        return lambda row: row.registers[index]
    if isinstance(cell, predicates.ObservationCell):
        index = cell.index
        return lambda row: (row.observation_status[index], row.observation_values[index])
    width = cell.width_bits // 8
    span = slice(cell.index * width, (cell.index + 1) * width)
    return lambda row: row.stack[span]


def _partition(states, start, cells, clamps, limit, check):
    """Group suffix positions, abandoning high-cardinality projections early."""
    readers = tuple(map(_operand, cells))
    if len(readers) == 1:
        key = readers[0]
    elif len(readers) == 2:
        left, right = readers
        key = lambda row: (left(row), right(row))
    else:
        key = lambda row: tuple(read(row) for read in readers)
    if clamps is not None:
        operands = key
        key = lambda row: (operands(row), clamps(row))

    size = (len(states) - start + 7) // 8
    groups, examples = {}, []
    for position in range(start, len(states)):
        i = position - start
        if check is not None and i % 256 == 0:
            check()
        row = states[position]
        value = key(row)
        mask = groups.get(value)
        if mask is None:
            if len(groups) >= limit:
                return None
            examples.append(row)
            mask = groups[value] = bytearray(size)
        mask[i // 8] |= 1 << (i % 8)
    return examples, tuple(int.from_bytes(group, 'little') for group in groups.values())


def _expand(lanes, masks, check):
    def scatter(bits):
        result = 0
        while bits:
            bit = bits & -bits
            result |= masks[bit.bit_length() - 1]
            bits ^= bit
        return result

    for safe, trap in lanes:
        if check is not None:
            check()
        yield scatter(safe), scatter(trap)


class ClampIndex:
    """One safe/trap bitmap per factor and ordered distinct clamp position.

    Positions within a bitmap are the append-only Space state indices. An
    absent lane is false and nontrapping for every factor (including leaf
    ``!valid(oN)``). Without subtree negation, padding never decides a state,
    unlike a real ``(0, 0)``.
    """

    def __init__(self, states, state_cases, observation_count, limit, check, prior=None):
        self.states = states
        self.universe = (1 << len(states)) - 1
        self.project = _case_projection(state_cases, check)
        self.check = check
        self.observation_count = observation_count
        self.cache = OrderedDict(prior.cache) if prior is not None else OrderedDict()
        # Shape checks must cover even unvisited subtrees and nonrepresentatives.
        # Nonuniform observation layouts and malformed records stay on the full
        # evaluator, which owns admission errors. Clamp-free trees only need the
        # lane count; equal counts never imply equal clamps for pointers/sizes.
        self.width = prior.width if prior else 0
        self._aligned = prior._aligned if prior else True
        self._same_width = prior._same_width if prior else True
        self._same_clamps = prior._same_clamps if prior else True
        self._extent = prior._extent if prior else predicates.CACHED_SNAPSHOT_MAX_STACK_SIZE
        for i in range(prior.universe.bit_length() if prior else 0, len(states)):
            if check is not None and i % 256 == 0:
                check()
            row = states[i]
            self.width = max(self.width, len(row.clamps))
            self._extent = min(self._extent, len(row.stack))
            self._same_width &= len(row.clamps) == len(states[0].clamps)
            self._same_clamps = self._same_clamps and row.clamps == states[0].clamps
            self._aligned = (self._aligned and row.is_CWE805 and len(row.registers) == 16
                             and len(row.observation_values) == len(row.observation_status)
                             == len(states[0].observation_values))
        self._partitions = OrderedDict()
        self._partition_capacity = min(8192, (16 << 20) // (512 + (len(states) + 7) // 8))
        self._available = self._partition_capacity
        # Cache immutable prefixes, not every compound in the beam cross product.
        per_entry = 256 + self.width * (128 + 2 * ((len(states) + 7) // 8))
        self.capacity = min(max(32, 8 * limit), max(1, (64 << 20) // per_entry))
        while len(self.cache) > self.capacity:
            self.cache.popitem(last=False)

    def _projection(self, candidate, start):
        count = len(self.states) - start
        if count < 8 or not self._aligned or candidate.required_stack_bytes > self._extent:
            return None
        slots = len(self.states[0].observation_values)
        if slots != self.observation_count:
            predicates.validate_predicate_observations(candidate.parsed, slots)
        cells, needs_clamps = _dependencies(candidate.parsed)
        key = start, cells, needs_clamps
        if key in self._partitions:
            self._partitions.move_to_end(key)
            return self._partitions[key][0]

        clamps = None
        if needs_clamps and not self._same_clamps:
            clamps = lambda row: row.clamps
        elif not self._same_width:
            clamps = lambda row: len(row.clamps)
        # Charge one bitmap slot per group plus key overhead. A failed
        # partition is worth remembering across scales/operators too.
        limit = min(256, count // 2, self._partition_capacity - len(cells) - 1)
        if limit < 1:
            return None
        result = _partition(self.states, start, cells, clamps, limit, self.check)
        cost = len(cells) + 1 + (len(result[1]) if result else 0)
        while self._available < cost:
            self._available += self._partitions.popitem(last=False)[1][1]
        self._available -= cost
        self._partitions[key] = result, cost
        return result

    def factor(self, expression):
        start, previous = self.cache.get(expression, (0, ()))
        if start == len(self.states) and previous:
            self.cache.move_to_end(expression)
            return previous
        candidate = parse_candidate('ERM CWE-805', expression, observation_count=self.observation_count)
        projection = self._projection(candidate, start)
        if projection is None:
            lanes = predicates.evaluate_CWE805_clamp_masks(candidate.parsed, self.states,
                                                           start=start, check=self.check)
        else:
            examples, masks = projection
            compact = predicates.evaluate_CWE805_clamp_masks(candidate.parsed, examples, check=self.check)
            lanes = tuple(_expand(compact, masks, self.check))
        if start:
            lanes = tuple((safe | (more_safe << start), trap | (more_trap << start))
                          for (safe, trap), (more_safe, more_trap) in
                          zip_longest(previous, lanes, fillvalue=(0, 0)))
        self.cache[expression] = len(self.states), lanes
        self.cache.move_to_end(expression)
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return lanes

    def reduce(self, lanes):
        """The first safe or trapping clamp wins independently for each hit."""
        pending, traps = self.universe, 0
        for safe, trap in lanes:
            traps |= pending & trap
            pending &= ~(safe | trap)
            if not pending:
                break
        return pending, traps

    def branches(self, clauses):
        if len(clauses) == len(clauses[0]) == 1:
            return self.reduce(self.factor(clauses[0][0]))
        factors = [[self.factor(text) for text in clause] for clause in clauses]

        def compose():
            for lane in range(self.width):
                if self.check is not None:
                    self.check()
                # The safe CNF visits each OR block only where all preceding
                # blocks were safe. Inside a block, stop on true OR trap.
                active, trapped = self.universe, 0
                for block in factors:
                    safe = 0
                    for factor in block:
                        right, trap = factor[lane]
                        safe |= active & right
                        trapped |= active & trap
                        active &= ~(right | trap)
                        if not active:
                            break
                    active = safe
                    if not active:
                        break
                yield active, trapped

        return self.reduce(compose())
