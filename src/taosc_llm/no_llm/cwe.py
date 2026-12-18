"""Prediction-only CWE-805 safe trees. A lane is a clamp visit, not a hit."""
from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
from itertools import zip_longest
from struct import Struct, pack_into

from binradar import binradar_taosc_predicates as predicates

from ..family import parse_candidate


_SET_BITS = tuple(tuple(i for i in range(8) if byte & (1 << i)) for byte in range(256))
_NONZERO = bytes(int(i != 0) for i in range(256))
_U64 = Struct('<Q')
_MASK64 = (1 << 64) - 1
_COLUMN_BUDGET = 64 << 20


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


def _bits(flags):
    """Pack one Boolean byte per state using eight native byte slices."""
    result = 0
    for bit in range(8):
        result |= int.from_bytes(flags[bit::8], 'little') << bit
    return result


class ClampIndex:
    """Exact safe/trap bitmaps, using packed unsigned columns for cold leaves.

    Each integer column has one 72-bit digit per state: 64 value bits and eight
    guard bits. A scale at most eight occupies at most 67 bits; subtraction with
    bit 71 set cannot borrow across digits. The high bit therefore implements
    an independent unsigned comparison for every state, without a Python loop
    per predicate/state pair. Column construction alone visits the snapshots.

    Scalar canonical evaluation remains the admission/error and differential
    oracle. Missing lanes have neither safe nor trap bits, unlike real (0,0)
    visits. Whole-tree masks compose before ordered clamp reduction.
    """

    def __init__(self, states, state_cases, observation_count, limit, check, prior=None):
        self.states = states
        self.universe = (1 << len(states)) - 1
        self.project = _case_projection(state_cases, check)
        self.check = check
        self.observation_count = observation_count
        self.cache = OrderedDict(prior.cache) if prior is not None else OrderedDict()
        self.width = prior.width if prior else 0
        self._aligned = prior._aligned if prior else True
        self._extent = prior._extent if prior else predicates.CACHED_SNAPSHOT_MAX_STACK_SIZE
        # Consecutive hits often have one allocator layout. Retain run starts
        # only for compressible inputs, never a second per-state layout table.
        runs = [] if prior is None else (prior._runs.copy() if prior._runs is not None else None)
        for i in range(prior.universe.bit_length() if prior else 0, len(states)):
            self._poll(i)
            row = states[i]
            if runs is not None and (not runs or row.clamps != states[runs[-1]].clamps):
                runs.append(i)
                if len(runs) > min(65536, 1 + len(states) // 8):
                    runs = None
            self.width = max(self.width, len(row.clamps))
            self._extent = min(self._extent, len(row.stack))
            self._aligned = (self._aligned and row.is_CWE805 and len(row.registers) == 16
                             and len(row.observation_values) == len(row.observation_status)
                             == len(states[0].observation_values))
        self._runs = runs
        # Columns/subtrees are revision-local and memory-bounded, not bounded by
        # the number of distinct addresses, sizes or operand combinations.
        self._data = OrderedDict()
        self._data_bytes = 0
        per_entry = 256 + self.width * (128 + 2 * ((len(states) + 7) // 8))
        self.capacity = min(max(32, 8 * limit), max(1, (64 << 20) // per_entry))
        while len(self.cache) > self.capacity:
            self.cache.popitem(last=False)

    def _poll(self, turn=0):
        if self.check is not None and turn % 256 == 0:
            self.check()

    def _get(self, key):
        entry = self._data.get(key)
        if entry is not None:
            self._data.move_to_end(key)
            return entry[0]
        return None

    def _put(self, key, value):
        # Integer payload sizes include their actual significant digits. A zero
        # stack column need not be charged as a full-width allocation.
        cost = 256 + sum(item.__sizeof__() for item in value)
        if cost <= _COLUMN_BUDGET:
            while self._data and self._data_bytes + cost > _COLUMN_BUDGET:
                self._data_bytes -= self._data.popitem(last=False)[1][1]
            self._data[key] = value, cost
            self._data_bytes += cost
        return value

    def _layout(self, start):
        key = start, 'layout'
        result = self._get(key)
        if result is None:
            count = len(self.states) - start
            ones = int.from_bytes(b'\x01\0\0\0\0\0\0\0\0' * count, 'little')
            result = self._put(key, (ones, ones << 71, (1 << count) - 1))
        return result

    def _available(self, index, start):
        key = start, 'available', index
        result = self._get(key)
        if result is None:
            flags = bytearray(len(self.states) - start)
            for i in range(start, len(self.states)):
                self._poll(i - start)
                flags[i - start] = self.states[i].observation_status[index] == 0
            result = self._put(key, (_bits(flags),))
        return result[0]

    def _stack_column(self, cell, start, data):
        # Stack atoms probe adjacent cells at several widths. Read a small
        # stripe once, then transpose bytes into packed little-endian digits.
        width = cell.width_bits // 8
        offset = cell.index * width
        base = offset & ~15
        stop = min(base + 16, self._extent)
        key = start, 'stack', base
        cached = self._get(key)
        if cached is None:
            stripe = bytearray()
            for i in range(start, len(self.states), 256):
                self._poll()
                stripe.extend(b''.join([row.stack[base:stop] for row in self.states[i:i + 256]]))
            cached = self._put(key, (stripe,))
        stripe, = cached
        for byte in range(width):
            data[byte::9] = stripe[offset - base + byte::stop - base]

    def _column(self, cell, start):
        key = start, 'column', cell
        result = self._get(key)
        if result is not None:
            return result
        ones, _, universe = self._layout(start)
        if isinstance(cell, int):
            return self._put(key, (ones * cell, universe))
        data = bytearray(9 * (len(self.states) - start))
        available = universe
        if isinstance(cell, predicates.StackCell):
            self._stack_column(cell, start, data)
        else:
            register = isinstance(cell, predicates.RegisterCell)
            index = cell.register_index if register else cell.index
            if not register:
                available = self._available(index, start)
            for i in range(start, len(self.states), 256):
                self._poll()
                rows = self.states[i:i + 256]
                values = ([row.registers[index] & _MASK64 for row in rows] if register else
                          [row.observation_values[index] & _MASK64 for row in rows])
                pack_into('<' + 'Qx' * len(rows), data, 9 * (i - start), *values)
        return self._put(key, (int.from_bytes(data, 'little'), available))

    def _bounds(self, lane, start):
        key = start, 'bounds', lane
        result = self._get(key)
        if result is not None:
            return result
        count = len(self.states) - start
        begins, ends, spans = (bytearray(9 * count) for _ in range(3))
        present, nonempty = bytearray(count), bytearray(count)
        pack = _U64.pack_into
        if self._runs is not None:
            stop = len(self.states)
            for turn, first in enumerate(reversed(self._runs)):
                self._poll(turn)
                at = max(first, start)
                clamps = self.states[first].clamps
                if lane < len(clamps):
                    begin, end = clamps[-1 - lane]
                    length = stop - at
                    flags = slice(at - start, stop - start)
                    present[flags] = b'\1' * length
                    if begin < end:
                        nonempty[flags] = b'\1' * length
                    if begin or end:
                        digits = slice(9 * (at - start), 9 * (stop - start))
                        begins[digits] = begin.to_bytes(9, 'little') * length
                        ends[digits] = end.to_bytes(9, 'little') * length
                        spans[digits] = ((end - begin) & _MASK64).to_bytes(9, 'little') * length
                if first <= start:
                    break
                stop = first
        else:
            for i in range(start, len(self.states)):
                at = i - start
                self._poll(at)
                clamps = self.states[i].clamps
                if lane < len(clamps):
                    begin, end = clamps[-1 - lane]
                    pack(begins, 9 * at, begin)
                    pack(ends, 9 * at, end)
                    pack(spans, 9 * at, (end - begin) & _MASK64)
                    present[at] = 1
                    nonempty[at] = begin < end
        result = (int.from_bytes(begins, 'little'), int.from_bytes(ends, 'little'),
                  int.from_bytes(spans, 'little'), _bits(present), _bits(nonempty))
        return self._put(key, result)

    def _ge(self, left, right, start):
        _, guard, _ = self._layout(start)
        flags = (((left | guard) - right) & guard).to_bytes(
            9 * (len(self.states) - start), 'little')[8::9]
        return _bits(flags.translate(_NONZERO))

    def _node(self, node, start):
        self._poll()
        key = start, 'node', node
        stored = self._get(key)
        if stored is not None:
            return tuple(zip(stored[::2], stored[1::2]))
        ones, _, universe = self._layout(start)
        if isinstance(node, predicates.CWE805LogicalPredicate):
            left, right = self._node(node.left, start), self._node(node.right, start)
            if node.op == '&&':
                lanes = tuple((a & b, x | (a & y)) for (a, x), (b, y) in zip(left, right))
            else:
                lanes = tuple((a | (b & ~(a | x)), x | (y & ~(a | x)))
                              for (a, x), (b, y) in zip(left, right))
        else:
            safe = trap = None
            if isinstance(node, predicates.CWE805ValidPredicate):
                safe = self._available(node.index, start)
                if node.negated:
                    safe ^= universe
                trap = 0
            elif isinstance(node, predicates.CWE805ComparisonPredicate):
                left, available = self._column(predicates.ObservationCell(node.index), start)
                right, other_available = self._column(node.right, start)
                trap = universe ^ (available & other_available)
                if node.op in ('>=', '<'):
                    safe = self._ge(left, right, start)
                    if node.op == '<':
                        safe ^= universe
                elif node.op in ('<=', '>'):
                    safe = self._ge(right, left, start)
                    if node.op == '>':
                        safe ^= universe
                else:
                    safe = self._ge(left, right, start) & self._ge(right, left, start)
                    if node.op == '!=':
                        safe ^= universe
                safe &= ~trap
            if safe is not None:
                lanes = tuple((safe & self._bounds(lane, start)[3],
                               trap & self._bounds(lane, start)[3]) for lane in range(self.width))
            else:
                value, available = self._column(node.cell, start)
                trap = universe ^ available
                if isinstance(node, predicates.CWE805SizePredicate):
                    scaled = value << (node.scale.bit_length() - 1)
                    if node.scale != 1:
                        high = scaled.to_bytes(9 * (len(self.states) - start), 'little')[8::9]
                        trap |= _bits(high.translate(_NONZERO))
                lanes = []
                for lane in range(self.width):
                    self._poll()
                    begin, end, span, present, nonempty = self._bounds(lane, start)
                    if not span:
                        # An empty bound cannot fit a pointer or size, but this
                        # lane's unavailable/overflow trap must still be visited.
                        safe = 0
                    elif isinstance(node, predicates.CWE805PointerPredicate):
                        safe = self._ge(value, begin, start) & (universe ^ self._ge(value, end, start))
                    elif node.inclusive:
                        safe = self._ge(span, scaled, start) & nonempty
                    else:
                        safe = self._ge(span, scaled + ones, start)
                    lanes.append((safe & present & ~trap, trap & present))
                lanes = tuple(lanes)
        self._put(key, tuple(bitset for pair in lanes for bitset in pair))
        return lanes

    def factor(self, expression):
        self._poll()
        start, previous = self.cache.get(expression, (0, ()))
        if start == len(self.states) and previous:
            self.cache.move_to_end(expression)
            return previous
        candidate = parse_candidate('ERM CWE-805', expression, observation_count=self.observation_count)
        if not self._aligned or candidate.required_stack_bytes > self._extent:
            # Admission errors must still cover all states and skipped operands.
            lanes = predicates.evaluate_CWE805_clamp_masks(candidate.parsed, self.states,
                                                           start=start, check=self.check)
        else:
            if self.states:
                predicates.validate_predicate_observations(candidate.parsed, len(self.states[0].observation_values))
            lanes = self._node(candidate.parsed, start)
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
