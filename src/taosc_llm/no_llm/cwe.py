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
        self.width = max((len(state.clamps) for state in states), default=0)
        # Cache immutable prefixes, not every compound in the beam cross product.
        per_entry = 256 + self.width * (128 + 2 * ((len(states) + 7) // 8))
        self.capacity = min(max(32, 8 * limit), max(1, (64 << 20) // per_entry))
        while len(self.cache) > self.capacity:
            self.cache.popitem(last=False)

    def factor(self, expression):
        start, previous = self.cache.get(expression, (0, ()))
        if start == len(self.states) and previous:
            self.cache.move_to_end(expression)
            return previous
        candidate = parse_candidate('ERM CWE-805', expression, observation_count=self.observation_count)
        lanes = predicates.evaluate_CWE805_clamp_masks(candidate.parsed, self.states,
                                                       start=start, check=self.check)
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
