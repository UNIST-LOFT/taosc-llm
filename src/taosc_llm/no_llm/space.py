"""Bounded predicate proposals and capture-only (never outcome) predictions.

Factor/clause order is semantic.  In particular CWE factors are SAFE leaves;
repair DNF is represented by its ordered safe CNF and evaluated at one clamp.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Iterator
from itertools import islice
import re
from typing import NamedTuple

from binradar import binradar_taosc_predicates as predicates

from ..family import parse_candidate
from .cwe import ClampIndex
from .model import SearchLimits
from .observation_atoms import _ComparisonPool, _address_literal, cwe_comparisons, rank_atoms

Clause = tuple[str, ...]
_FORMATS = ("ERM generic", "ERM CWE-805")
_CWE_LITERAL_THRESHOLD = re.compile(r" (?:==|!=|<=?|>=?) [0-9]+\)$")
_REGISTERS = tuple(predicates.REGISTER_TO_VAR)
_GENERIC_REGISTERS = tuple(reg for reg in _REGISTERS if reg not in ("rsp", "rbp"))
_GENERIC_INDICES = tuple(predicates.REGISTER_TO_VAR[reg] for reg in _GENERIC_REGISTERS)
_COMPARISONS = ("==", "!=", "<", ">=", ">", "<=")
_BINARY = ("+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>")
_MIN64 = -(1 << 63)
_MAX64 = (1 << 63) - 1


def _family(patch_format: str) -> None:
    if patch_format not in _FORMATS:
        raise ValueError(f"unsupported patch-format: {patch_format!r}")


def compose(patch_format: str, clauses: tuple[Clause, ...]) -> str | None:
    """Render ordered generic jump DNF or CWE safe CNF, without rewriting.

    Empty generic programs are neutral 0; an empty conjunction is true 1.
    CWE has neither Boolean constant in its closed source grammar: None is an
    internal-only seed, not a source string and not an executable candidate.
    """
    _family(patch_format)
    if patch_format == "ERM CWE-805":
        if not clauses or any(not clause for clause in clauses):
            return None
        inner, outer = " || ", " && "
    else:
        if not clauses:
            return "0"
        inner, outer = " && ", " || "
    blocks = []
    for clause in clauses:
        block = inner.join(f"({factor})" for factor in clause) if clause else "1"
        blocks.append(f"({block})")
    return outer.join(blocks)


def _round_robin(streams: list[Iterator[str]]) -> Iterator[str]:
    while streams:
        remaining = []
        for stream in streams:
            try:
                yield next(stream)
            except StopIteration:
                continue
            remaining.append(stream)
        streams = remaining


def _constants(observed: dict[int, None]) -> tuple[str, ...]:
    # The boundary pool is bounded independently of capture count. New captures
    # rebuild it; no full-state-equivalent predicate is permanently discarded.
    portable = tuple(value for value in observed if not _address_literal(value))
    boundaries = ([min(portable), max(portable), *portable] if portable else [])
    neighbors = [neighbor for value in boundaries for neighbor in (value - 1, value + 1)
                 if _MIN64 <= neighbor <= _MAX64 and not _address_literal(neighbor)]
    fixed = ("0", "1", "-1", "min64", "max64", *predicates.CONSTANTS)
    evidence = iter(str(value) for value in dict.fromkeys([*boundaries, *neighbors]))
    return tuple(dict.fromkeys(_round_robin([evidence, iter(fixed)])))


def _thresholds(constants: tuple[tuple[str, ...], ...], indices: tuple[int, ...]) -> Iterator[str]:
    # Cover every comparison at an observed boundary before advancing it.
    for turn in range(max(map(len, constants))):
        for operator in _COMPARISONS:
            for index in indices:
                if turn < len(constants[index]):
                    yield f"{_GENERIC_REGISTERS[index]} {operator} {constants[index][turn]}"


def _relations() -> Iterator[str]:
    for distance in range(1, len(_GENERIC_REGISTERS)):
        for operator in _COMPARISONS:
            for index, register in enumerate(_GENERIC_REGISTERS):
                other = _GENERIC_REGISTERS[(index + distance) % len(_GENERIC_REGISTERS)]
                yield f"{register} {operator} {other}"


def _unary_operands() -> Iterator[str]:
    for turn in range(len(_COMPARISONS)):
        for operation in ("~", "-", "+"):
            for index, register in enumerate(_GENERIC_REGISTERS):
                operator = _COMPARISONS[(index + turn) % len(_COMPARISONS)]
                yield f"({operation}{register}) {operator} 0"


def _binary_operands(constants: tuple[tuple[str, ...], ...], depth: int) -> Iterator[str]:
    # Each turn covers all registers; rotate the operator by register so even
    # small budgets contain arithmetic, division/remainder traps, bitwise and
    # shifts.  Both register-register and register-constant forms participate.
    for turn in range(6 * len(_BINARY)):
        for index, register in enumerate(_GENERIC_REGISTERS):
            operation = _BINARY[(index + turn) % len(_BINARY)]
            other = _GENERIC_REGISTERS[(index + 1 + turn // 2) % len(_GENERIC_REGISTERS)]
            constant = constants[index][turn % len(constants[index])]
            right = other if turn % 2 == 0 else constant
            operand = f"({register} {operation} {right})"
            for level in range(2, depth):
                nested_op = _BINARY[(index + turn + level) % len(_BINARY)]
                operand = f"({operand} {nested_op} {constants[index][level % len(constants[index])]})"
            comparison = _COMPARISONS[(index + turn) % len(_COMPARISONS)]
            # Comparing against another register is useful for wrapping sums,
            # masks and differences, not just one-register zero thresholds.
            target = other if turn % 3 == 2 else "0"
            yield f"{operand} {comparison} {target}"


def _generic_atoms(snapshots: list[predicates.CachedSnapshot], depth: int, check=None) -> Iterator[str]:
    observed: list[dict[int, None]] = [{} for _ in _GENERIC_REGISTERS]
    varying_set = set()
    for turn, state in enumerate(snapshots):
        if check is not None and turn % 256 == 0:
            check()
        for index, position in enumerate(_GENERIC_INDICES):
            value = state.registers[position]
            if len(observed[index]) < 24:
                observed[index].setdefault(predicates.wrap64(value), None)
            if value != snapshots[0].registers[position]:
                varying_set.add(index)
        if len(varying_set) == len(_GENERIC_REGISTERS) and all(len(pool) == 24 for pool in observed):
            break
    constants = tuple(_constants(pool) for pool in observed)
    varying = tuple(index for index in range(len(_GENERIC_REGISTERS)) if index in varying_set)
    fixed = tuple(index for index in range(len(_GENERIC_REGISTERS)) if index not in varying_set)
    streams = [_thresholds(constants, varying), _thresholds(constants, fixed), _relations()]
    if depth >= 2:
        streams.extend([_unary_operands(), _binary_operands(constants, 2)])
    for level in range(3, depth + 1):
        streams.append(_binary_operands(constants, level))
    return _round_robin(streams)


def _pointer(cell: str) -> str:
    return f"{cell} >= i->begin && {cell} < i->end"


def _sizes(cell: str, scale: int) -> Iterator[str]:
    for op in ("<=", "<"):
        yield f"{scale} * {cell} {op} i->end - i->begin"


def _register_pointers() -> Iterator[str]:
    for register in _REGISTERS:
        yield _pointer(f"s->{register}")


def _register_sizes() -> Iterator[str]:
    for scale in (1, 2, 4, 8):
        for register in _REGISTERS:
            yield from _sizes(f"s->{register}", scale)


def _stack_pointers(extent: int) -> Iterator[str]:
    for index in range(min(extent // 8, 65536)):
        yield _pointer(f"((uint64_t *)s->rsp)[{index}]")


def _stack_sizes(extent: int, width: int) -> Iterator[str]:
    for index in range(min(extent // (width // 8), 65536)):
        for scale in (1, 2, 4, 8):
            yield from _sizes(f"((uint{width}_t *)s->rsp)[{index}]", scale)


def _cwe_pool(extent, limit, check):
    # These streams have disjoint typed operands and produce no duplicates.
    # The largest referenced cell, not the recorder's stack capacity, bounds
    # the bytes visible to this search (including atoms not yet shortlisted).
    pool, required = [], 0
    for expression in _round_robin([_register_pointers(), _register_sizes(),
                                    _stack_pointers(extent),
                                    *(_stack_sizes(extent, width) for width in (8, 16, 32))]):
        if check is not None:
            check()
        candidate = parse_candidate("ERM CWE-805", expression)
        required = max(required, candidate.required_stack_bytes)
        pool.append(candidate.expression)
        if len(pool) == limit:
            break
    return tuple(pool), required


def atoms(patch_format: str, snapshots: list[predicates.CachedSnapshot],
          limits: SearchLimits, *, check=None) -> tuple[str, ...]:
    """Generate at most max_atoms valid, deterministic, syntactically distinct atoms.

    Generic operand_depth counts leaf operands as 1 (comparison is outside that
    budget).  CWE only emits closed typed leaves whose complete stack extent is
    present in EVERY supplied capture.  With no captures no stack is invented.
    """
    _family(patch_format)
    cwe = patch_format == "ERM CWE-805"
    extent = None
    for index, snapshot in enumerate(snapshots):
        if check is not None and index % 256 == 0:
            check()
        if snapshot.is_CWE805 != cwe:
            raise ValueError("snapshot family does not match patch-format")
        if cwe:
            extent = len(snapshot.stack) if extent is None else min(extent, len(snapshot.stack))
    if cwe:
        return _cwe_pool(extent or 0, limits.max_atoms, check)[0]
    stream = _generic_atoms(snapshots, limits.operand_depth, check)
    result = []
    seen: set[str] = set()
    for expression in stream:
        if check is not None:
            check()
        # The parser also enforces runtime source/descriptor/depth bounds.
        candidate = parse_candidate(patch_format, expression)
        if candidate.descriptor in seen:
            continue
        seen.add(candidate.descriptor)
        result.append(candidate.expression)
        if len(result) >= limits.max_atoms:
            break
    return tuple(result)


def _case_boundaries(snapshots_by_case, crashes, normals, limit, flattened,
                     indices, environments, check=None) -> tuple[str, ...]:
    """Rank at most two signed envelopes per register using whole cases.

    Each envelope fires at least once in every captured target trace. Missing
    and empty traces supply neither an extremum nor a successful observation.
    Equivalent full outcome vectors share one revision-local proposal slot;
    ordinary enumeration still retains other spellings and operators.
    """
    if not limit:
        return ()
    lower, upper = None, None
    for case in sorted(crashes):
        if check is not None:
            check()
        rows = snapshots_by_case.get(case, ())
        if not rows:
            continue
        minima, maxima = [_MAX64] * len(_REGISTERS), [_MIN64] * len(_REGISTERS)
        for turn, row in enumerate(rows):
            if check is not None and turn % 256 == 0:
                check()
            for index, value in enumerate(row.registers):
                value = predicates.wrap64(value)
                minima[index] = min(minima[index], value)
                maxima[index] = max(maxima[index], value)
        if lower is None:
            lower, upper = maxima, minima
        else:
            lower = [min(left, right) for left, right in zip(lower, maxima)]
            upper = [max(left, right) for left, right in zip(upper, minima)]
    if lower is None:
        return ()

    # Preserve ordered hit outcomes for diversity, not only an any-hit bit. Two
    # atoms can activate identical case sets but refine differently at each hit.
    relevant = set()
    for case in sorted(crashes | normals):
        if check is not None:
            check()
        for turn, index in enumerate(indices.get(case, ())):
            if check is not None and turn % 256 == 0:
                check()
            relevant.add(index)
    relevant = sorted(relevant)
    ranked = []
    for index, register in enumerate(_REGISTERS):
        for operator, cutoff in (("<=", upper[index]), (">=", lower[index])):
            if register in ("rsp", "rbp") or _address_literal(cutoff):
                continue
            candidate = parse_candidate("ERM generic", f"{register} {operator} {cutoff}")
            outcomes = {}
            for turn, position in enumerate(relevant):
                if check is not None and turn % 256 == 0:
                    check()
                outcomes[position] = predicates.evaluate_cached_branch(
                    candidate.parsed, flattened[position], environments[position])
            activated_normals = 0
            for case in sorted(normals):
                if check is not None:
                    check()
                for turn, position in enumerate(indices.get(case, ())):
                    if check is not None and turn % 256 == 0:
                        check()
                    if outcomes[position] == 1:
                        activated_normals += 1
                        break
            rank = (activated_normals, len(candidate.expression.encode("utf-8")), candidate.expression)
            # The fixed case-to-state index vectors reconstruct every ordered
            # hit from these bytes, without duplicating shared capture traces.
            ranked.append((rank, bytes(outcomes.values()), candidate.expression))
    seen, result = set(), []
    for _, signature, expression in sorted(ranked):
        if signature not in seen:
            seen.add(signature)
            result.append(expression)
            if len(result) == limit:
                break
    return tuple(result)


class _CaseBranches(NamedTuple):
    fired: int
    trapped: int
    # One distinct bit per (case, branch 0/1/2) pair, including mixed traces.
    signature: int


class _Prediction(NamedTuple):
    ones: bytes
    traps: bytes
    cases: _CaseBranches


class Space:
    """Canonical capture evaluator with bounded revision-local bitset caches.

    Predictions, whether ordered vectors or case membership, establish no repair
    or ownership. For CWE the whole safe expression is evaluated jointly, never
    an OR of independently reduced per-allocation jump decisions.
    """

    def __init__(self, patch_format: str,
                 snapshots_by_case: dict[str, list[predicates.CachedSnapshot]],
                 limits: SearchLimits, *, crashes: frozenset[str] = frozenset(),
                 normals: frozenset[str] = frozenset(), slots=(), groups=(), check=None):
        _family(patch_format)
        self.patch_format = patch_format
        self.limits = limits
        self._crashes = crashes
        self._normals = normals
        # Only the authenticated prepared plan supplies this vocabulary. K=0
        # deliberately keeps balanced's pool and schedule, not a new baseline.
        self._slots = tuple(slots)
        self._groups = tuple(groups)
        self.observation_policy = limits.search_policy == "stratified-v2" and bool(slots)
        self._global_signatures = ()
        self._guided = (patch_format == "ERM generic" and bool(crashes)
                        and limits.search_policy in ("boundaries", "balanced", "composed", "adaptive", "stratified-v2"))
        self._check = check
        self._clamps = None
        if patch_format == "ERM CWE-805":
            self._fallback, self._stack_limit = _cwe_pool(
                predicates.CACHED_SNAPSHOT_MAX_STACK_SIZE, limits.max_atoms, check)
        self._snapshots: dict[str, tuple[predicates.CachedSnapshot, ...]] = {}
        self._cache: OrderedDict[tuple[Clause, ...], _Prediction] = OrderedDict()
        self._cache_limit = max(32, min(4096, limits.max_atoms + limits.beam_width * limits.max_clauses))
        self.atoms: tuple[str, ...] = ()
        self.revision = 0
        self.capture_revision = 0
        self.update(snapshots_by_case)

    def update(self, snapshots_by_case: dict[str, list[predicates.CachedSnapshot]]) -> None:
        """Add prediction inputs and replace only the latest ordered capture."""
        self.update_history((snapshots_by_case,))

    def update_history(self, history: Iterable[dict[str, list[predicates.CachedSnapshot]]],
                       *, require_revision: bool = False) -> None:
        """Union authenticated history with one rebuild; optionally require sparse batches.

        Candidate captures can stop at their first jump. They never replace the
        neutral/multihit union used for scheduling. Neither union membership nor
        an ordered prediction authenticates an execution or an ownership proof.
        """
        cwe = self.patch_format == "ERM CWE-805"
        updated = dict(self._snapshots)
        flattened = getattr(self, "_flat", [])
        distinct = getattr(self, "_positions", {})
        own_states = False
        indices = dict(getattr(self, "_indices", {}))
        unions = dict(getattr(self, "_union_indices", {}))
        union_members = dict(getattr(self, "_union_members", {}))
        changed = order_changed = False
        for batch in history:
            batch_changed = False
            # The batch owns each input until all its cases have been indexed.
            # Equal traces share order, not prior membership or case identity.
            traces = {}
            for case, supplied in sorted(batch.items()):
                if self._check is not None:
                    self._check()
                trace = traces.get(id(supplied))
                if trace is None:
                    positions = []
                    previous_clamps = compact = None
                    for turn, state in enumerate(supplied):
                        if self._check is not None and turn % 256 == 0:
                            self._check()
                        if cwe and state.clamps is not previous_clamps:
                            previous_clamps = state.clamps
                            compact = predicates.compact_CWE805_clamps(previous_clamps)
                        key = self._state_key(state, compact)
                        position = distinct.get(key)
                        if position is None:
                            if not own_states:
                                flattened, distinct = list(flattened), dict(distinct)
                                own_states = True
                            position = distinct[key] = len(flattened)
                            if cwe:
                                registers, clamps, values, status, crc, stack = key
                                state = predicates.CachedSnapshot(state.patch_id, state.branch, registers,
                                                                  clamps, stack, values, status, crc)
                            flattened.append(state)
                        positions.append(position)
                    selected = tuple(positions)
                    rows = tuple(flattened[i] for i in selected) if cwe else tuple(supplied)
                    unique = tuple(dict.fromkeys(selected))
                    trace = traces[id(supplied)] = selected, rows, unique, frozenset(unique)
                selected, rows, unique, members = trace
                if case not in unions:
                    unions[case], union_members[case] = unique, members
                    changed = batch_changed = True
                elif not members <= union_members[case]:
                    prior = union_members[case]
                    unions[case] += tuple(i for i in unique if i not in prior)
                    union_members[case] = prior | members
                    changed = batch_changed = True
                order_changed |= indices.get(case) != selected
                updated[case], indices[case] = rows, selected
            if require_revision and not batch_changed:
                raise ValueError("checkpoint prediction history did not advance revision")
        if self.revision and not changed:
            # Ordered traces can change residual/witness scheduling without new
            # union members. Invalidate only trace-dependent local pool caches.
            self._snapshots, self._indices = updated, indices
            self.capture_revision += int(order_changed)
            return
        # Keep an ordinal even for a known case without captures. Missing or
        # empty traces contribute no branch bits and cannot satisfy an owner.
        cases = sorted(updated.keys() | self._crashes | self._normals)
        case_bits = {}
        nonempty_cases = 0
        signature_ready = bool(flattened)
        state_cases = [0] * len(flattened)
        trace_masks = {}
        for ordinal, case in enumerate(cases):
            if self._check is not None:
                self._check()
            bit = 1 << ordinal
            case_bits[case] = bit
            trace = unions.get(case, ())
            if trace:
                nonempty_cases |= bit
                key = id(trace)
                mask = trace_masks[key][1] if key in trace_masks else 0
                trace_masks[key] = trace, mask | bit
            elif case in self._crashes or case in self._normals:
                signature_ready = False
        for trace, mask in trace_masks.values():
            for turn, position in enumerate(trace):
                if self._check is not None and turn % 256 == 0:
                    self._check()
                state_cases[position] |= mask
        environments = list(getattr(self, "_environments", ()) or ()) if not cwe else None
        if environments is not None:
            for start in range(len(environments), len(flattened), 256):
                if self._check is not None:
                    self._check()
                environments.extend(predicates.prepare_generic_environments(flattened[start:start + 256]))
        # Local copies keep cancellation atomic. Cached prefixes remain valid
        # because state positions are append-only, never replaced or reordered.
        signatures = OrderedDict(getattr(self, "_signature_cache", ()))
        columns = dict(getattr(self, "_columns", {}))
        predict = lambda expression: self._signature(expression, flattened, environments, signatures)
        clamps = None
        if cwe:
            clamps = ClampIndex(flattened, state_cases,
                                len(self._slots) if self.observation_policy else None,
                                self.limits.max_atoms, self._check, self._clamps)
            extent = min((len(row.stack) for row in flattened), default=0)
            generated = (self._fallback if extent == self._stack_limit else
                         _cwe_pool(extent, self.limits.max_atoms, self._check)[0])
        else:
            generated = atoms(self.patch_format, flattened, self.limits, check=self._check)
        global_signatures = ()
        if self.observation_policy:
            targets = {case: unions.get(case, ()) for case in sorted(self._crashes)}
            normals = {case: unions.get(case, ()) for case in sorted(self._normals)}
            if cwe:
                generated = self._cwe_atoms(generated, targets, normals, clamps, case_bits)
            else:
                generated = rank_atoms(slots=self._slots, groups=self._groups, states=flattened,
                                       targets=targets, normals=normals, limit=self.limits.max_atoms,
                                       predict=predict, fallback=generated, columns=columns,
                                       operand_depth=self.limits.operand_depth, check=self._check)
                global_signatures = tuple(predict(atom) for atom in generated)
            retained = ()
        elif self._guided:
            union_rows = {case: tuple(flattened[index] for index in trace) for case, trace in unions.items()}
            proposals = _case_boundaries(union_rows, self._crashes, self._normals,
                                         min(32, self.limits.max_atoms // 2),
                                         flattened, unions, environments, self._check)
            selected, seen = [], set()
            for atom in (*proposals, *generated):
                if self._check is not None:
                    self._check()
                descriptor = parse_candidate(self.patch_format, atom).descriptor
                if descriptor not in seen:
                    seen.add(descriptor)
                    selected.append(atom)
                    if len(selected) == self.limits.max_atoms:
                        break
            generated = tuple(selected)
            retained = ()
        else:
            available = set(generated)
            retained = tuple(atom for atom in self.atoms if atom in available)
        retained_set = set(retained)
        if self._check is not None:
            self._check()
        self.atoms = retained + tuple(atom for atom in generated if atom not in retained_set)
        self._snapshots = updated
        self._indices = indices
        self._union_indices = unions
        self._signature_ready = signature_ready
        self._union_members = union_members
        self._positions = distinct
        self._case_bits = case_bits
        self._case_count = len(cases)
        self._state_cases = state_cases
        self._neutral_cases = self._pack_cases(nonempty_cases, 0, 0)
        self._true_cases = self._pack_cases(0, nonempty_cases, 0)
        self._flat = flattened
        self._clamps = clamps
        self._environments = tuple(environments) if environments is not None else None
        self._cache.clear()
        self._signature_cache = signatures
        self._columns = columns
        self._residual_cache = OrderedDict()
        self._global_signatures = global_signatures
        self._global_predictions = dict(zip(self.atoms, global_signatures))
        self.capture_revision += int(order_changed)
        self.revision += 1

    def capture_order(self):
        """Store equal ordered traces once, never merge the cases they describe."""
        traces, by_identity, cases = {}, {}, {}
        for case in sorted(self._indices):
            trace = self._indices[case]
            key = id(trace)
            if key not in by_identity:
                by_identity[key] = traces.setdefault(trace, len(traces))
            cases[case] = by_identity[key]
        return {"cases": cases, "traces": list(traces)}

    def restore_capture_order(self, order):
        """Restore latest prediction traces, never actual vectors or witnesses.

        Sparse history authenticates the state union and per-case membership;
        the journal authenticates this compact scheduling state. Generic states
        may share an index despite different non-predicate bytes or branch IDs.
        """
        if (not isinstance(order, dict) or set(order) != {"cases", "traces"}
                or not isinstance(order["cases"], dict) or not isinstance(order["traces"], list)
                or order["cases"].keys() != self._union_indices.keys()
                or len(order["traces"]) > len(order["cases"])):
            raise ValueError("checkpoint prediction capture cases mismatch")
        traces = []
        for supplied in order["traces"]:
            if not isinstance(supplied, list):
                raise ValueError("invalid checkpoint prediction capture order")
            for turn, position in enumerate(supplied):
                if self._check is not None and turn % 256 == 0:
                    self._check()
                if type(position) is not int or not 0 <= position < len(self._flat):
                    raise ValueError("invalid checkpoint prediction capture index")
            traces.append((tuple(supplied), tuple(self._flat[i] for i in supplied), frozenset(supplied)))
        indices, snapshots = {}, {}
        for case, index in order["cases"].items():
            if self._check is not None:
                self._check()
            if type(index) is not int or not 0 <= index < len(traces):
                raise ValueError("invalid checkpoint prediction trace reference")
            positions, rows, members = traces[index]
            if not members <= self._union_members[case]:
                raise ValueError("invalid checkpoint prediction capture membership")
            indices[case], snapshots[case] = positions, rows
        if (len(set(order["cases"].values())) != len(traces)
                or len({positions for positions, _, _ in traces}) != len(traces)):
            raise ValueError("unused or duplicate checkpoint prediction trace")
        self.capture_revision += int(indices != self._indices)
        self._indices, self._snapshots = indices, snapshots

    def _state_key(self, state, compact=None):
        clamps, stack = state.clamps, b""
        if self.patch_format == "ERM CWE-805":
            if not clamps:
                raise ValueError("snapshot family does not match patch-format")
            clamps = compact if compact is not None else predicates.compact_CWE805_clamps(clamps)
            stack = state.stack[:self._stack_limit]
        return (state.registers, clamps, state.observation_values,
                state.observation_status, state.observation_plan_crc32, stack)

    def _signature(self, expression, states, environments, cache=None):
        if cache is None:
            selected = self._global_predictions.get(expression)
            if selected is not None:
                return selected
            cache = self._signature_cache
        prior = cache.get(expression)
        if prior is None:
            selected = getattr(self, "_global_predictions", {}).get(expression)
            if selected is not None:
                prior = (len(self._flat), *selected)
        if prior is not None and prior[0] == len(states):
            if expression in cache:
                cache.move_to_end(expression)
            return prior[1:]
        candidate = parse_candidate(self.patch_format, expression,
                                    observation_count=len(self._slots) if self.observation_policy else None)
        size = (len(states) + 7) // 8
        start = prior[0] if prior is not None else 0
        ones = bytearray(prior[1] if prior is not None else b"")
        traps = bytearray(prior[2] if prior is not None else b"")
        ones.extend(bytes(size - len(ones)))
        traps.extend(bytes(size - len(traps)))
        for index in range(start, len(states)):
            if self._check is not None and index % 256 == 0:
                self._check()
            environment = environments[index] if environments is not None else None
            branch = predicates.evaluate_cached_branch(candidate.parsed, states[index], environment)
            if branch == 1:
                ones[index // 8] |= 1 << (index % 8)
            elif branch == 2:
                traps[index // 8] |= 1 << (index % 8)
        result = bytes(ones), bytes(traps)
        cache[expression] = (len(states), *result)
        cache.move_to_end(expression)
        # Bound both entry count and retained bitset/source storage (16 MiB).
        # Old prefixes have no larger bitsets than the current state index.
        capacity = min(32768, max(32, 8 * self.limits.max_atoms),
                       max(1, (16 << 20) // max(1, 2 * size + predicates.MAX_SOURCE_BYTES + 128)))
        while len(cache) > capacity:
            cache.popitem(last=False)
        return result

    def _cwe_atoms(self, fallback, targets, normals, clamps, case_bits):
        def proposals():
            for slot in self._slots:
                cell = f"o{slot['id']}"
                yield f"valid({cell}) && ({_pointer(cell)})"
                yield f"valid({cell})"
                for scale in (1, 2, 4, 8):
                    for leaf in _sizes(cell, scale):
                        yield f"valid({cell}) && ({leaf})"

        comparisons = cwe_comparisons(slots=self._slots, states=clamps.states, targets=targets,
                                      normals=normals, check=self._check)
        target_mask = sum(case_bits[case] for case in targets)
        normal_mask = sum(case_bits[case] for case in normals)
        # Equal jump bits do NOT imply interchangeable factors. Two pointers
        # can be safe on disjoint allocations. Check exact lane equality within
        # hash buckets, without retaining every screened bitmap outside the LRU.
        representatives = {}
        stream = _round_robin([proposals(), iter(comparisons), iter(fallback)])
        for turn, expression in enumerate(stream):
            if turn >= 8 * self.limits.max_atoms:
                break
            if self._check is not None:
                self._check()
            lanes = clamps.factor(expression)
            bucket = representatives.setdefault(hash(lanes), [])
            cost = ("*)s->rsp" in expression, bool(_CWE_LITERAL_THRESHOLD.search(expression)),
                    " < i->end -" in expression, len(expression), expression)
            for index, (rank, prior_cost) in enumerate(bucket):
                if lanes == clamps.factor(prior_cost[-1]):
                    if cost < prior_cost:
                        bucket[index] = rank, cost
                    break
            else:
                ones, traps = clamps.reduce(lanes)
                fired = clamps.project(ones) & ~clamps.project(traps)
                rank = (bool(traps), (fired & normal_mask).bit_count(), -(fired & target_mask).bit_count())
                bucket.append((rank, cost))
        # Interleave low regression and broad coverage *after* exact lane
        # compression. A factor that never fires alone can still exclude the
        # prefix's last safe clamp, and earlier leaves may mask a later trap.
        limit = self.limits.max_atoms
        useful, trapping = _ComparisonPool(limit), _ComparisonPool(limit)
        continuations = []
        for bucket in representatives.values():
            for (traps, n, neg_t), cost in bucket:
                if traps or neg_t:
                    pool = trapping if traps else useful
                    pool.add(cost[-1], (n, neg_t, cost))
                else:
                    continuations.append((n, cost))
        standalone = iter(useful.ordered())
        factors = _round_robin([(cost[-1] for _, cost in sorted(continuations)), iter(trapping.ordered())])
        # Two standalone turns, then one composition turn. Empty streams
        # yield their remaining budget to the others, even at very small caps.
        return tuple(islice(_round_robin([standalone, standalone, factors]), limit))

    def residual_atoms(self, *, targets, normals, captures=None):
        """Rank bounded generic factors on hit subsets; predictions never prove owners.

        Subsets use ordered hit positions, not state indices. Owner hit positions
        are usable only on the complete predictive trace authenticated by their
        proof; a later capture with different inputs cannot lend them its hits.
        """
        if not self.observation_policy or self.patch_format != "ERM generic":
            return ()

        def subset(cases, proof=None):
            result = {}
            for case, hits in sorted(cases.items()):
                if self._check is not None:
                    self._check()
                trace = self._indices.get(case, ())
                if proof is not None:
                    old, current = proof.get(case, ()), self._snapshots.get(case, ())
                    if len(old) != len(current):
                        continue
                    matches = True
                    for index, (left, right) in enumerate(zip(old, current)):
                        if self._check is not None and index % 256 == 0:
                            self._check()
                        if self._state_key(left) != self._state_key(right):
                            matches = False
                            break
                    if not matches:
                        continue
                result[case] = trace if hits is None else tuple(trace[hit] for hit in hits)
            return result

        selected_targets = subset(targets, captures)
        if not any(selected_targets.values()):
            return ()
        selected_normals = subset(normals)
        key = (tuple(selected_targets.items()), tuple(selected_normals.items()))
        if key in self._residual_cache:
            self._residual_cache.move_to_end(key)
            return self._residual_cache[key]
        result = rank_atoms(slots=self._slots, groups=self._groups, states=self._flat,
                            targets=selected_targets, normals=selected_normals,
                            limit=min(128, self.limits.max_atoms), columns=self._columns,
                            predict=lambda expression: self._signature(expression, self._flat, self._environments),
                            exclude=self._global_signatures,
                            operand_depth=self.limits.operand_depth, check=self._check)
        # Cache only small subset keys. A large ordered hit vector remains valid
        # input, but must not multiply retained trace storage across requests.
        if sum(len(trace) for population in key for _, trace in population) <= 4096:
            self._residual_cache[key] = result
            if len(self._residual_cache) > 32:
                self._residual_cache.popitem(last=False)
        return result

    def expression(self, clauses: tuple[Clause, ...]) -> str | None:
        if len(clauses) > self.limits.max_clauses:
            raise ValueError("candidate exceeds max_clauses")
        if any(len(clause) > self.limits.max_factors for clause in clauses):
            raise ValueError("candidate exceeds max_factors")
        return compose(self.patch_format, clauses)

    def case_mask(self, cases: Iterable[str]) -> int:
        """Map case IDs to the same revision-local bits used by predictions."""
        mask = 0
        for index, case in enumerate(cases):
            if self._check is not None and index % 256 == 0:
                self._check()
            mask |= self._case_bits.get(case, 0)
        return mask

    def _pack_cases(self, zero: int, one: int, trap: int) -> _CaseBranches:
        signature = zero | (one << self._case_count) | (trap << (2 * self._case_count))
        return _CaseBranches(one & ~trap, trap, signature)

    def _prediction(self, clauses: tuple[Clause, ...]) -> _Prediction | None:
        if self._check is not None:
            self._check()
        cached = self._cache.get(clauses)
        if cached is not None:
            self._cache.move_to_end(clauses)
            return cached
        expression = self.expression(clauses)
        if not clauses or expression is None:
            return None
        # Validate the complete source even when short circuiting hides a leaf.
        parse_candidate(self.patch_format, expression,
                        observation_count=len(self._slots) if self.observation_policy else None)
        size = (len(self._flat) + 7) // 8
        if self.patch_format == "ERM generic":
            universe = (1 << len(self._flat)) - 1
            ones_int = traps_int = 0
            for clause in clauses:
                if self._check is not None:
                    self._check()
                clause_ones, clause_traps = universe, 0
                for factor in clause:
                    right_ones, right_traps = self._signature(factor, self._flat, self._environments)
                    # AND visits the right side only where the left is true;
                    # a visited trap terminates that state, never becomes false.
                    clause_traps |= clause_ones & int.from_bytes(right_traps, "little")
                    clause_ones &= int.from_bytes(right_ones, "little")
                # OR visits the right clause only on an untrapped false left.
                active = universe & ~(ones_int | traps_int)
                traps_int |= active & clause_traps
                ones_int |= active & clause_ones
            ones, traps = ones_int.to_bytes(size, "little"), traps_int.to_bytes(size, "little")
            cases = [0, 0, 0]
            for index, mask in enumerate(self._state_cases):
                if self._check is not None and index % 256 == 0:
                    self._check()
                bit = 1 << (index % 8)
                branch = 2 if traps[index // 8] & bit else int(bool(ones[index // 8] & bit))
                cases[branch] |= mask
        else:
            ones_int, traps_int = self._clamps.branches(clauses)
            zeros_int = self._clamps.universe & ~(ones_int | traps_int)
            cases = tuple(self._clamps.project(bits) for bits in (zeros_int, ones_int, traps_int))
            ones, traps = ones_int.to_bytes(size, "little"), traps_int.to_bytes(size, "little")
        prediction = _Prediction(ones, traps, self._pack_cases(*cases))
        self._cache[clauses] = prediction
        capacity = min(self._cache_limit, max(1, (16 << 20) // max(1, 2 * size + len(expression) + 128)))
        while len(self._cache) > capacity:
            self._cache.popitem(last=False)
        return prediction

    def prediction_signature(self, clauses: tuple[Clause, ...]) -> tuple[bytes, bytes] | None:
        """Exact seen-state equivalence for revision-local scheduling only.

        Not a complete execution vector or an authorization for outcome reuse.
        Callers must independently gate incomplete/unknown execution evidence.
        """
        if not self._signature_ready:
            return None
        prediction = self._prediction(clauses)
        if prediction is not None:
            return prediction.ones, prediction.traps
        if clauses:
            return None
        zero = bytes((len(self._flat) + 7) // 8)
        return zero, zero

    def branch_membership(self, clauses: tuple[Clause, ...]) -> _CaseBranches:
        """Return compact firing, trapping and branch membership for ranking."""
        prediction = self._prediction(clauses)
        if prediction is not None:
            return prediction.cases
        return self._true_cases if clauses else self._neutral_cases

    def predict(self, clauses: tuple[Clause, ...]) -> dict[str, tuple[int, ...]]:
        prediction = self._prediction(clauses)
        if prediction is None:
            # Empty program is neutral; CWE's unencodable true draft is only a
            # heuristic, not an executable candidate or outcome assertion.
            branch = int(bool(clauses))
            result, vectors = {}, {}
            for case, indices in self._indices.items():
                if self._check is not None:
                    self._check()
                if len(indices) not in vectors:
                    vectors[len(indices)] = (branch,) * len(indices)
                result[case] = vectors[len(indices)]
            return result
        ones, traps, _ = prediction
        result, vectors = {}, {}
        for case, indices in self._indices.items():
            if self._check is not None:
                self._check()
            if id(indices) not in vectors:
                branches = []
                for turn, index in enumerate(indices):
                    if self._check is not None and turn % 256 == 0:
                        self._check()
                    bit = 1 << (index % 8)
                    branches.append(2 if traps[index // 8] & bit else int(bool(ones[index // 8] & bit)))
                vectors[id(indices)] = tuple(branches)
            result[case] = vectors[id(indices)]
        return result
