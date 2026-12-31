"""Bounded, prediction-only search over ordered GPE/1 guards.

Inputs are authenticated neutral hits, not execution outcomes. Predictions only
order proposals; the caller owns trials, counterexamples and publication. Every
call rebuilds its search from the supplied sample prefix, so prediction aliases
from an earlier epoch are never permanently excluded.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import zip_longest
from time import monotonic
from typing import Callable, Iterable, Iterator

from binradar.general_patch import Plan, compile_patch
from binradar.gpe_capture import Frame, decode_program, evaluate_program

from .observation_atoms import _address_literal


_REGISTERS = ("rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rsp", "rbp",
              "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15")
_MAX_SAMPLES = 64
_MASK = (1 << 64) - 1


def _statement(expression: str) -> str:
    return f"if ({expression}) goto error_handling;"


@dataclass(frozen=True, slots=True)
class Prediction:
    """Per-hit bit masks; false is the remainder of ``count`` bits.

    Bit zero belongs to the first sample. A trap is never a true prediction.
    """

    truth: int
    trap: int
    count: int

    @property
    def false(self) -> int:
        return ((1 << self.count) - 1) & ~(self.truth | self.trap)


def combine_predictions(left: Prediction, operator: str,
                        right: Prediction) -> Prediction:
    """Compose masks without eagerly visiting the right-hand expression."""
    if left.count != right.count:
        raise ValueError("prediction sample counts differ")
    if operator == "&&":
        return Prediction(left.truth & right.truth,
                          left.trap | (left.truth & right.trap), left.count)
    if operator == "||":
        return Prediction(left.truth | (left.false & right.truth),
                          left.trap | (left.false & right.trap), left.count)
    raise ValueError("expected ordered Boolean operator")


def predict(plan: Plan, statement: str, frames: Iterable[Frame]) -> Prediction:
    """Predict a full statement using the authoritative frozen-input codec.

    Quantifiers evaluate the entire body on each slot, 255 down to zero,
    including empty slots. Missing inputs raise rather than becoming false.
    This helper deliberately has no sample cap; ``proposals`` caps its inputs.
    """
    program = decode_program(compile_patch(statement, plan), plan)
    truth = trap = count = 0
    for count, frame in enumerate(frames, 1):
        result = evaluate_program(program, frame)
        truth |= (result == 1) << (count - 1)
        trap |= (result == 2) << (count - 1)
    return Prediction(truth, trap, count)


@dataclass(frozen=True, slots=True)
class _Scalar:
    source: str
    signed: bool = False
    status: bool = False
    bits: int = 64


@dataclass(frozen=True, slots=True)
class _Candidate:
    expression: str
    descriptor: bytes
    prediction: Prediction
    nodes: int = 1


def _scalars(plan: Plan, observation_widths: tuple[int, ...]) -> list[_Scalar]:
    if observation_widths and len(observation_widths) != plan.observation_count:
        raise ValueError('observation_widths must match the frozen observation count')
    # Decoded inputs and observations precede generic registers at small budgets.
    result = [_Scalar(f"op[{i}]", status=True, bits=operand.width * 8)
              for i, operand in enumerate(plan.operands)]
    result.extend(_Scalar(f"obs[{i}]", bool(plan.signed_observations & (1 << i)), True,
                          observation_widths[i] * 8 if observation_widths else 64)
                  for i in range(plan.observation_count))
    # Bound stack source discovery even when the capture extent is a megabyte.
    result.extend(_Scalar(f"stack({offset},{width})", bits=width * 8)
                  for offset in range(0, min(plan.stack_size, 64), 8)
                  for width in (8, 4, 2, 1) if offset + width <= plan.stack_size)
    result.extend(_Scalar(register) for register in _REGISTERS)
    result.extend(_Scalar(f"mem[{i}].{field}")
                  for i in range(plan.memory_count) for field in ("addr", "size", "access"))
    return result


def _values(scalar: _Scalar, frames: tuple[Frame, ...]) -> Iterator[int]:
    # Constants are observations of a declared source, never labels or hit IDs.
    source = scalar.source
    for frame in frames[:8]:
        if source in _REGISTERS:
            value = frame.regs[_REGISTERS.index(source)]
        elif source.startswith("op["):
            i = int(source[3:-1])
            if frame.status[i]:
                continue
            value = frame.operands[i]
        elif source.startswith("obs["):
            i = int(source[4:-1])
            if frame.observation_status[i]:
                continue
            value = frame.observations[i]
        elif source.startswith("stack("):
            offset, width = map(int, source[6:-1].split(","))
            value = int.from_bytes(frame.stack[offset:offset + width], "little")
        else:
            head, field = source.split(".")
            value = frame.mem[int(head[4:-1])][("addr", "size", "access").index(field)]
        if scalar.signed and value & (1 << 63):
            value -= 1 << 64
        yield value


def _scalar_atoms(scalar: _Scalar, frames: tuple[Frame, ...]) -> Iterator[str]:
    source = scalar.source
    yield f"{source} == 0"
    # Never derive a cutoff (including an adjacent one) from a sampled
    # layout address. The scalar itself remains eligible for relations.
    observed = tuple(dict.fromkeys(value for value in _values(scalar, frames)
                                   if not _address_literal(value & _MASK)))
    boundary = next((value for value in observed if value != 0), None)
    if boundary is not None:
        yield f"{source} == {boundary}"
    if scalar.status:
        yield f"invalid({source})"
        yield f"valid({source})"
    yield f"{source} != 0"
    signed = source if scalar.signed else f"sext({source},{scalar.bits})"
    yield f"{signed} < 0"
    yield f"{signed} >= 0"
    constants: dict[int, None] = {}
    for value in observed:
        for delta in (0, -1, 1):
            neighbor = value + delta
            if _address_literal(neighbor & _MASK):
                continue
            if (-(1 << 63) <= neighbor < (1 << 63) if scalar.signed
                    else 0 <= neighbor <= _MASK):
                constants.setdefault(neighbor, None)
    for value in (1, 2, 4, 8, 16, 32, 64, 255, 4096,
                  -1 if scalar.signed else _MASK):
        constants.setdefault(value, None)
    for constant in constants:
        for operator in ("==", "<", ">", "!="):
            yield f"{source} {operator} {constant}"


def _provider_atoms(plan: Plan) -> Iterator[str]:
    for i in range(plan.memory_count):
        for name, mask in (("heap_oob", plan.heap_mask),
                           ("access_denied", plan.denied_mask), ("freed", plan.freed_mask)):
            if mask & (1 << i):
                yield f"{name}(mem[{i}])"
                yield f"!{name}(mem[{i}])"
    for address, size in plan.ranges:
        yield f"freed_range({address}, {size})"
        yield f"!freed_range({address}, {size})"


def _relations(scalars: list[_Scalar]) -> Iterator[str]:
    # Compare declared sizes/results with ABI arguments even when many obs slots
    # separate them in source order. Cast explicitly, never infer signedness.
    declared = [scalar for scalar in scalars
                if scalar.status or scalar.source.startswith("stack(")]
    for operator in (">", "<", "==", "!="):
        for register in ("rdx", "rcx", "rax", "rdi", "rsi"):
            for scalar in declared:
                left = f"i64({register})" if scalar.signed else register
                yield f"{left} {operator} {scalar.source}"
    # Distance-first visits both early and late sources, not one quadratic row.
    for distance in range(1, len(scalars)):
        for operator in (">", "<", "==", "!=", ">=", "<="):
            for i in range(len(scalars) - distance):
                left, right = scalars[i], scalars[i + distance]
                if left.signed == right.signed:
                    yield f"{left.source} {operator} {right.source}"


def _projection_atoms(plan: Plan) -> Iterator[str]:
    if not plan.projection:
        return
    # Keep the expensive 256-slot scans a small, explicit part of the budget.
    pointers = [(f"mem[{i}].addr", f"mem[{i}].size") for i in range(plan.memory_count)]
    pointers.extend((("rdi", None), ("rsi", None)))
    for address, size in pointers:
        for quantifier in ("none", "any"):
            if size is not None:
                yield f"{quantifier}(c, fits(c, {address}, {size}))"
            yield f"{quantifier}(c, fits(c, {address}, 1))"
            yield f"{quantifier}(c, fits(c, {address}, rdx))"
            yield (f"{quantifier}(c, fits(c, {address}, 1) && "
                   "rdx <= c.end - c.begin)")


def _atoms(plan: Plan, frames: tuple[Frame, ...], scalars: list[_Scalar]) -> Iterator[str]:
    streams = [_scalar_atoms(scalar, frames) for scalar in scalars]
    # Provider facts and relations get early turns without consuming every slot.
    rounds = zip_longest(*streams)
    providers = iter(_provider_atoms(plan))
    relations = iter(_relations(scalars))
    projection = iter(_projection_atoms(plan))
    for row in rounds:
        fact = next(providers, None)
        if fact is not None:
            yield fact
        for expression in row:
            if expression is not None:
                yield expression
        for _ in range(max(4, len(scalars) // 2)):
            relation = next(relations, None)
            if relation is not None:
                yield relation
        projected = next(projection, None)
        if projected is not None:
            yield projected
    yield from providers
    yield from relations
    yield from projection


class ProposalPreparationTimeout(TimeoutError):
    """Host-sliced proposal preparation hit its slice cutoff before completing."""


def proposals(plan: Plan, samples: Iterable[tuple[str, Frame]], *,
              observation_widths: tuple[int, ...] = (),
              max_atoms: int = 1024, beam_width: int = 12,
              deadline: float | Callable[[], float | None] | None = None) -> Iterator[str]:
    """Yield full statements in deterministic predicted-quality order.

    ``observation_widths`` supplies the frozen slots' byte widths in slot order;
    an empty tuple leaves metadata-free observations at their 64-bit codec width.
    Width hints affect explicit sign extension, never the plan's signed types.
    Retain at most 64 priority hits and ``max_atoms`` distinct leaf/quantifier
    descriptors. Ordered depth-three Boolean search uses a diverse beam, but
    keeps *all* atoms as possible components, including trap-prone ones. Nothing
    is cached across calls. The deadline is absolute monotonic time; preparation
    stops at half the remaining interval, retaining a completely predicted atom
    while sampling so a slow fetch cannot discard all proposal work. A numeric
    deadline also bounds emission. With no deadline the work
    bound, rather than wall-clock scheduling, determines the result. A callable
    deadline bounds preparation by the initial host slice. The host then owns
    admission between yields, so expiry never discards the buffered frontier;
    if preparation itself was truncated by a short slice, ``ProposalPreparationTimeout``
    is raised after yielding any ready candidates so the next slice can rebuild.
    """
    if max_atoms < 1 or beam_width < 1:
        raise ValueError("max_atoms and beam_width must be positive")
    host_sliced = callable(deadline)
    current_deadline = deadline if host_sliced else lambda: deadline
    initial_deadline = current_deadline()
    now = monotonic()
    if initial_deadline is not None and now >= initial_deadline:
        if host_sliced:
            raise ProposalPreparationTimeout("proposal preparation deadline reached")
        return
    scalars = _scalars(plan, observation_widths)
    preparation_end = None if initial_deadline is None else now + (initial_deadline - now) / 2
    truncated = False

    def expired() -> bool:
        nonlocal truncated
        if preparation_end is not None and monotonic() >= preparation_end:
            truncated = True
            return True
        return False

    retained = []
    samples = iter(samples)
    seed_expression = None
    seed_descriptor = b""
    seed_program = None
    seed_truth = seed_trap = 0
    for _ in range(_MAX_SAMPLES):
        if expired():
            break
        try:
            label, frame = next(samples)
        except StopIteration:
            break
        if expired():
            break
        if label not in ("target", "normal", "other-crash"):
            raise ValueError("unknown GPE sample label")
        if frame.plan != plan:
            raise ValueError("sample/plan mismatch")
        if deadline is not None:
            # Keep one completely predicted atom before another capture fetch
            # can consume the rest of the preparation interval.
            if seed_program is None:
                seed_expression = next(_atoms(plan, (frame,), scalars))
                seed_descriptor = compile_patch(_statement(seed_expression), plan)
                seed_program = decode_program(seed_descriptor, plan)
            if expired():
                break
            branch = evaluate_program(seed_program, frame)
            seed_truth |= (branch == 1) << len(retained)
            seed_trap |= (branch == 2) << len(retained)
        retained.append((label, frame))
    if not retained:
        if host_sliced and truncated:
            raise ProposalPreparationTimeout("proposal preparation deadline reached")
        return
    frames = tuple(frame for _, frame in retained)
    atoms: list[_Candidate] = []
    if seed_expression is not None:
        atoms.append(_Candidate(seed_expression, seed_descriptor,
                                Prediction(seed_truth, seed_trap, len(frames))))
    if expired():
        # Sampling may overrun its cutoff. Do no new prediction or composition
        # work here; retain only the complete seed, subject to host admission.
        limit = current_deadline()
        if atoms and (host_sliced or (limit is not None and monotonic() < limit)):
            yield _statement(atoms[0].expression)
        if host_sliced:
            raise ProposalPreparationTimeout("proposal preparation deadline reached")
        return
    targets = sum(1 << i for i, (label, _) in enumerate(retained) if label == "target")
    normals = sum(1 << i for i, (label, _) in enumerate(retained) if label == "normal")
    others = ((1 << len(frames)) - 1) & ~(targets | normals)

    def rank(candidate: _Candidate) -> tuple:
        prediction = candidate.prediction
        return (prediction.trap.bit_count(),
                (prediction.truth & normals).bit_count(),
                (targets & ~prediction.truth).bit_count(),
                (prediction.truth & others).bit_count(),
                candidate.nodes, len(candidate.descriptor), candidate.expression)

    descriptors: set[bytes] = {candidate.descriptor for candidate in atoms}
    for expression in _atoms(plan, frames, scalars):
        if expired() or len(atoms) >= max_atoms:
            break
        if expression == seed_expression:
            continue
        statement = _statement(expression)
        descriptor = compile_patch(statement, plan)
        if descriptor in descriptors:
            continue
        program = decode_program(descriptor, plan)
        truth = trap = 0
        complete = True
        for i, frame in enumerate(frames):
            if expired():
                complete = False
                break
            branch = evaluate_program(program, frame)
            truth |= (branch == 1) << i
            trap |= (branch == 2) << i
        if not complete:
            break
        descriptors.add(descriptor)
        atoms.append(_Candidate(expression, descriptor, Prediction(truth, trap, len(frames))))
    if not atoms:
        return

    def beam(candidates: Iterable[_Candidate]) -> list[_Candidate]:
        ordered = sorted(candidates, key=rank)
        selected: list[_Candidate] = []
        signatures = set()
        # Reserve a component that can benefit from a short-circuit trap guard.
        trapped = next((candidate for candidate in ordered if candidate.prediction.trap), None)
        for candidate in ordered:
            signature = (candidate.prediction.truth, candidate.prediction.trap)
            if signature not in signatures:
                signatures.add(signature)
                selected.append(candidate)
                if len(selected) == beam_width:
                    break
        if trapped is not None and trapped not in selected and beam_width > 1:
            selected = selected[:beam_width - 1] + [trapped]
        if len(selected) < beam_width:
            for candidate in ordered:
                if candidate not in selected:
                    selected.append(candidate)
                    if len(selected) == beam_width:
                        break
        return selected

    frontier = beam(atoms)
    results = list(atoms)
    # Bounded retention per prediction preserves alternate ordered descriptors;
    # the complete atom inventory remains available at every expansion depth.
    for _ in range(2):
        buckets: dict[tuple[int, int], list[_Candidate]] = {}
        stop = False
        components = atoms + [candidate for candidate in frontier if candidate.nodes > 1]
        for left in frontier:
            if stop:
                break
            for right in components:
                if expired():
                    stop = True
                    break
                for first, second in ((left, right), (right, left)):
                    if first.descriptor == second.descriptor:
                        continue
                    for operator, tag in (("&&", b"\x26"), ("||", b"\x27")):
                        prediction = combine_predictions(first.prediction, operator, second.prediction)
                        nodes = first.nodes + second.nodes + 1
                        size = len(first.descriptor) + len(second.descriptor) - 3
                        if size > 4096:
                            continue
                        signature = (prediction.truth, prediction.trap)
                        bucket = buckets.get(signature, [])
                        if len(bucket) == 2 and (nodes, size) > (
                                bucket[-1].nodes, len(bucket[-1].descriptor)):
                            continue
                        expression = f"({first.expression}) {operator} ({second.expression})"
                        if len(expression) + 27 > 4096:
                            continue
                        if len(bucket) == 2 and (nodes, size, expression) >= (
                                bucket[-1].nodes, len(bucket[-1].descriptor), bucket[-1].expression):
                            continue
                        descriptor = b"GPE\x01" + tag + first.descriptor[4:] + second.descriptor[4:]
                        if any(item.descriptor == descriptor for item in bucket):
                            continue
                        bucket.append(_Candidate(expression, descriptor, prediction, nodes))
                        buckets[signature] = bucket
                        bucket.sort(key=rank)
                        del bucket[2:]
                # Bound prediction diversity independently of the sample masks.
                if len(buckets) > beam_width * 16:
                    best = sorted(buckets, key=lambda key: rank(buckets[key][0]))[:beam_width * 8]
                    buckets = {key: buckets[key] for key in best}
        composed = [candidate for bucket in buckets.values() for candidate in bucket]
        results.extend(composed)
        frontier = beam(composed)
        if stop or not frontier:
            break
    emitted: set[bytes] = set()
    for candidate in sorted(results, key=rank):
        limit = current_deadline()
        if not host_sliced and limit is not None and monotonic() >= limit:
            return
        if candidate.descriptor not in emitted:
            emitted.add(candidate.descriptor)
            yield _statement(candidate.expression)
    if host_sliced and truncated:
        raise ProposalPreparationTimeout("proposal preparation deadline reached")
