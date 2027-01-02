"""Bounded, prediction-only search over ordered GPE/1 guards.

Inputs are authenticated neutral hits, not execution outcomes. Predictions only
order proposals; the caller owns trials, counterexamples and publication. Every
call rebuilds its search from the supplied sample prefix, so prediction aliases
from an earlier epoch are never permanently excluded.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby, tee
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
    substantive: bool = True


@dataclass(frozen=True, slots=True)
class _ScaledAtom:
    expression: str
    descriptor: bytes
    hypothesis: str
    count_slot: int
    bound_slot: int
    scale: int


def _observation_widths(plan: Plan, observation_slots) -> tuple[int, ...]:
    if observation_slots is None:
        return ()
    if len(observation_slots) != plan.observation_count:
        raise ValueError('observation_slots must match the frozen observation count')
    signed_mask = 0
    for index, slot in enumerate(observation_slots):
        if (type(slot.get('id')) is not int or slot['id'] != index
                or type(slot.get('width')) is not int or slot['width'] not in (1, 2, 4, 8)
                or type(slot.get('signed')) is not bool):
            raise ValueError('observation_slots require ordered IDs, widths and explicit signedness')
        signed_mask |= int(slot['signed']) << index
    if signed_mask != plan.signed_observations:
        raise ValueError('observation_slots disagree with the frozen signed mask')
    return tuple(slot['width'] for slot in observation_slots)


def _scaled_atoms(plan: Plan, observation_slots) -> Iterator[_ScaledAtom]:
    """Lazy inventory under the caller's atom cap; labels are hypotheses, not facts."""
    if observation_slots is None:
        return
    bounds = [slot for slot in observation_slots if slot['kind'] == 'heap_meta'
              and slot.get('meta_op') in ('obj_remaining', 'obj_size') and not slot['signed']]

    def bound_priority(slot):
        return (slot['meta_op'] != 'obj_remaining',
                len(slot.get('offsets', ())),
                slot.get('root', {}).get('kind') != 'reg')

    bounds.sort(key=lambda slot: (*bound_priority(slot), slot['id']))

    def scalar_count(slot):
        if (slot['kind'] not in ('reg', 'global', 'deref_chain')
                or slot.get('semantic_kind') not in (None, 'scalar', 'size_or_index')):
            return False
        # A value also used as the pointer of an admitted bound is not a count.
        for bound in bounds:
            if slot.get('root') != bound.get('root'):
                continue
            offsets = slot.get('offsets', ())
            if ((slot['kind'] == 'reg' and not bound.get('offsets'))
                    or (slot['kind'] == 'deref_chain' and offsets == bound.get('offsets'))):
                return False
        return True

    counts = [(slot['kind'] == 'deref_chain'
               and slot.get('root') == {'kind': 'reg', 'reg': 'rsp'}
               and len(slot.get('offsets', ())) == 1, slot)
              for slot in observation_slots if scalar_count(slot)]
    def distinct_paths_first(slots):
        paths, distinct, aliases = [], [], []
        for slot in slots:
            # Width variants stay eligible, but do not monopolize early pairs.
            path = (slot['kind'], slot.get('root'), slot.get('offsets', ()))
            if path in paths:
                aliases.append(slot)
            else:
                paths.append(path)
                distinct.append(slot)
        return distinct + aliases

    def pairs():
        # Finish direct RSP hypotheses before weaker scalar sources. Within
        # each bound tier, diagonals advance both counts and bounds instead of
        # exhausting the entire scaled budget on the first bound.
        for preferred in (True, False):
            ordered_counts = distinct_paths_first(sorted(
                (count for direct, count in counts if direct == preferred),
                key=lambda count: count['signed']))
            if not ordered_counts:
                continue
            for _, tier in groupby(bounds, key=bound_priority):
                ordered_bounds = distinct_paths_first(tier)
                for diagonal in range(len(ordered_counts) + len(ordered_bounds) - 1):
                    start = max(0, diagonal - len(ordered_bounds) + 1)
                    stop = min(diagonal + 1, len(ordered_counts))
                    for index in range(start, stop):
                        yield ordered_counts[index], ordered_bounds[diagonal - index]

    seen = set()
    for count, bound in pairs():
        source, capacity = f"obs[{count['id']}]", f"obs[{bound['id']}]"
        # Conversion preserves a count only after its declared signed value is
        # known nonnegative. Invalid observations short-circuit before reads.
        count_guard = f"valid({source})"
        if count['signed']:
            count_guard += f" && {source} >= 0"
        quantity = f"u64({source})" if count['signed'] else source
        hypothesis = ('remaining-capacity' if bound['meta_op'] == 'obj_remaining'
                      else 'total-size-weaker')
        root = bound.get('root', {})
        pointer = (root.get('reg') if plan.projection and root.get('kind') == 'reg'
                   and not bound.get('offsets') else None)
        # Complete each four-scale hypothesis before visiting bound aliases.
        for projected in (False, True):
            if projected and pointer is None:
                continue
            for scale in (1, 2, 4, 8):
                if projected:
                    fits = f"none(c, fits(c, {pointer}, {quantity}))" if scale == 1 else (
                        f"(mul_overflow({scale}, {quantity}) || "
                        f"none(c, fits(c, {pointer}, {scale} * {quantity})))")
                    expression = f"{count_guard} && {quantity} != 0 && {fits}"
                else:
                    limit = capacity if scale == 1 else f"{capacity} / {scale}"
                    expression = f"{count_guard} && valid({capacity}) && {quantity} > {limit}"
                descriptor = compile_patch(_statement(expression), plan)
                if descriptor in seen:
                    continue
                seen.add(descriptor)
                yield _ScaledAtom(expression, descriptor,
                                  'projected-range' if projected else hypothesis,
                                  count['id'], bound['id'], scale)


def _scalars(plan: Plan, observation_widths: tuple[int, ...]) -> list[_Scalar]:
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
    for frame in frames:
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


def _pointer_sources(plan, scalars, frames, observation_slots):
    """Search hints only; explicit scalar recipes override address-shaped values."""
    pointers = set()
    for scalar in scalars:
        source = scalar.source
        if source.startswith('mem['):
            if source.endswith('.addr'):
                pointers.add(source)
            continue
        if source.startswith('obs[') and observation_slots is not None:
            slot = observation_slots[int(source[4:-1])]
            hint = str(slot.get('semantic_kind', '')).lower().removeprefix('kind_')
            if hint in ('pointer', 'ptr', 'address'):
                pointers.add(source)
                continue
            if slot['kind'] == 'heap_meta' or hint in (
                    'scalar', 'size_or_index', 'enum_or_flags', 'enum', 'flags'):
                continue
        if source.startswith('op['):
            operand = plan.operands[int(source[3:-1])]
            if operand.width < 8:
                continue
            if operand.kind == 'reg' and _REGISTERS[operand.index] in ('rsp', 'rbp'):
                pointers.add(source)
                continue
        if source in ('rsp', 'rbp'):
            pointers.add(source)
            continue
        observed = False
        for value in _values(scalar, frames):
            if not value:
                continue
            observed = True
            if not _address_literal(value & _MASK):
                break
        else:
            if observed:
                pointers.add(source)
    return pointers


def _substantive_guard(node, plan, pointers):
    """Availability and address arithmetic need a diagnostic conjunct.

    These atoms remain composition components. They cannot alone justify an
    all-true proposal in a scope without normal samples. This is proposal
    policy, not a compiler restriction or a veto on typed fixed templates.
    """
    def source(value):
        if value.op == 'reg':
            return _REGISTERS[value.value]
        if value.op in ('op', 'obs'):
            return f'{value.op}[{value.value}]'
        if value.op in ('addr', 'size', 'access'):
            return f'mem[{value.value}].{value.op}'
        if value.op == 'stack':
            return f'stack({value.value},{value.width})'
        return None

    def identity(value):
        if value.op == 'op':
            operand = plan.operands[value.value]
            if operand.kind == 'imm':
                return ('literal', operand.value)
            if operand.kind == 'reg' and operand.width == 8:
                return ('reg', operand.index)
        if value.op in ('reg', 'obs', 'literal', 'signed'):
            return (value.op, value.value)
        return None

    def pointer(value):
        return source(value) in pointers or any(pointer(arg) for arg in value.args)

    def address_arithmetic(value):
        if value.op in ('*', 'mul_overflow') and any(pointer(arg) for arg in value.args):
            return True
        if value.op in ('add_overflow', 'sub_overflow') and all(pointer(arg) for arg in value.args):
            return True
        return any(address_arithmetic(arg) for arg in value.args)

    if node.op in ('&&', '||'):
        left = _substantive_guard(node.args[0], plan, pointers)
        right = _substantive_guard(node.args[1], plan, pointers)
        return left or right if node.op == '&&' else left and right
    if node.op == 'valid':
        return False
    if node.op in ('==', '<=', '>='):
        left, right = map(identity, node.args)
        if left is not None and left == right:
            return False
    return not address_arithmetic(node)


def _scalar_atoms(scalar: _Scalar, frames: tuple[Frame, ...]) -> Iterator[str]:
    source = scalar.source
    yield f"{source} == 0"
    # Never derive a cutoff (including an adjacent one) from a sampled
    # layout address. The scalar itself remains eligible for relations.
    observed = tuple(dict.fromkeys(value for value in _values(scalar, frames)
                                   if not _address_literal(value & _MASK)))
    boundary = max((value for value in observed if value != 0), key=abs, default=None)
    if boundary is not None:
        yield f"{source} == {boundary}"
        yield f"{source} > {boundary}"
        yield f"{source} < {boundary}"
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
    declared = [scalar for scalar in scalars
                if scalar.status or scalar.source.startswith("stack(")]

    def abi():
        for scalar in declared:
            for register in ("rdx", "rcx", "rax", "rdi", "rsi"):
                left = f"i64({register})" if scalar.signed else register
                for operator in (">", "<", "==", "!="):
                    yield _guard(f"{left} {operator} {scalar.source}", scalar)

    def pairs():
        # Distance-first reaches late sources without exhausting one row; each
        # pair gets inequality/equality turns instead of one operator monopoly.
        for distance in range(1, len(scalars)):
            for i in range(len(scalars) - distance):
                left, right = scalars[i], scalars[i + distance]
                if left.signed == right.signed:
                    for operator in (">", "<", "==", "!=", ">=", "<="):
                        yield _guard(f"{left.source} {operator} {right.source}", left, right)

    yield from _round_robin((abi(), pairs()))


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


def _round_robin(streams):
    active = [iter(stream) for stream in streams]
    while active:
        remaining = []
        for stream in active:
            value = next(stream, None)
            if value is not None:
                yield value
                remaining.append(stream)
        active = remaining


def _guard(expression, *scalars):
    sources = dict.fromkeys(scalar.source for scalar in scalars if scalar.status)
    return ' && '.join([*(f'valid({source})' for source in sources), expression])


def _arithmetic_atoms(scalars):
    def unary(scalar):
        source = scalar.source
        for constant in (1, 2, 4, 8):
            for operator in ('+', '-', '%', '&', '|', '^', '<<', '>>'):
                yield _guard(f'({source} {operator} {constant}) == 0', scalar)
            for name in ('add_overflow', 'sub_overflow', 'mul_overflow'):
                yield _guard(f'{name}({source}, {constant})', scalar)

    def pairs():
        for distance in range(1, len(scalars)):
            for index in range(len(scalars) - distance):
                left, right = scalars[index], scalars[index + distance]
                if left.signed != right.signed:
                    continue
                for operator in ('+', '-', '%', '&', '|', '^'):
                    expression = f'({left.source} {operator} {right.source}) == 0'
                    if operator == '%':
                        # Signed MIN % -1 is also a trapping operation.
                        divisor = f'{right.source} != 0'
                        if left.signed:
                            divisor += f' && {right.source} != -1'
                        expression = f'{divisor} && {expression}'
                    yield _guard(expression, left, right)
                for name in ('add_overflow', 'sub_overflow', 'mul_overflow'):
                    yield _guard(f'{name}({left.source}, {right.source})', left, right)
    yield from _round_robin(((atom for scalar in scalars for atom in unary(scalar)), pairs()))


def _atoms(plan: Plan, frames: tuple[Frame, ...], scalars: list[_Scalar]) -> Iterator[str]:
    inventories = [(scalar, tee(_scalar_atoms(scalar, frames), 3 if scalar.status else 2))
                   for scalar in scalars]

    def family(index, operators):
        streams = [iter(expression for expression in forks[index]
                        if any(f' {operator} ' in expression for operator in operators))
                   for _, forks in inventories]
        while streams:
            active = []
            for stream in streams:
                # A source gets its observed boundary alongside its NULL test,
                # not only after every stack/register source consumed a turn.
                for _ in range(2):
                    expression = next(stream, None)
                    if expression is None:
                        break
                    yield expression
                else:
                    active.append(stream)
            streams = active

    def guarded_source(scalar, stream):
        for expression in stream:
            if not expression.startswith(('invalid(', 'valid(')):
                yield _guard(expression, scalar)

    def guarded():
        return _round_robin(guarded_source(scalar, forks[2])
                            for scalar, forks in inventories if scalar.status)

    def signs():
        for scalar in scalars:
            source = scalar.source if scalar.signed else f'sext({scalar.source},{scalar.bits})'
            yield f'{source} < 0'
            yield f'{source} >= 0'

    # Each family gets a turn before another full source row. Raw stack source
    # counts cannot exhaust the budget before relations, cutoffs or projection.
    yield from _round_robin((_provider_atoms(plan), family(0, ('==',)), family(1, ('<', '>', '!=')),
                            _relations(scalars), _projection_atoms(plan), guarded(),
                            _arithmetic_atoms(scalars), signs(),
                            _round_robin((f'invalid({s.source})', f'valid({s.source})')
                                         for s in scalars if s.status)))


def _interleaved_atoms(plan, frames, scalars, observation_slots, scaled_bounds):
    ordinary = iter(_atoms(plan, frames, scalars))
    if scaled_bounds:
        scaled = iter(_scaled_atoms(plan, observation_slots))
        while True:
            for _ in range(4):
                expression = next(ordinary, None)
                if expression is not None:
                    yield expression
            for _ in range(4):
                atom = next(scaled, None)
                if atom is None:
                    yield from ordinary
                    return
                yield atom
    else:
        yield from ordinary


class ProposalPreparationTimeout(TimeoutError):
    """Preparation paused; the same iterator resumes on the next host slice."""


_PREPARATION_PAUSE = object()


class _ProposalIterator:
    def __init__(self, work):
        self.work = work

    def __iter__(self):
        return self

    def __next__(self):
        value = next(self.work)
        if value is _PREPARATION_PAUSE:
            raise ProposalPreparationTimeout('proposal preparation deadline reached')
        return value


def proposals(plan: Plan, samples: Iterable[tuple[str, Frame]], *,
              observation_slots: tuple[dict, ...] | None = None,
              _scaled_bounds: bool = True, max_atoms: int = 1024, beam_width: int = 12,
              deadline: float | Callable[[], float | None] | None = None) -> Iterator[str]:
    """Return a bounded search whose preparation survives host slice pauses."""
    return _ProposalIterator(_proposals(plan, samples, observation_slots=observation_slots,
        _scaled_bounds=_scaled_bounds, max_atoms=max_atoms, beam_width=beam_width,
        deadline=deadline))


def _proposals(plan: Plan, samples: Iterable[tuple[str, Frame]], *,
              observation_slots: tuple[dict, ...] | None = None,
              _scaled_bounds: bool = True,
              max_atoms: int = 1024, beam_width: int = 12,
              deadline: float | Callable[[], float | None] | None = None) -> Iterator[str]:
    """Yield full statements in deterministic predicted-quality order.

    ``observation_slots`` is the admitted ordered recipe inventory. Its exact
    count and signed mask must match the frozen plan. Widths govern explicit sign
    extension; unsigned scalar/bound recipes offer guarded scales 1, 2, 4 and 8.
    None retains metadata-free observations at their 64-bit codec width. The
    internal ``_scaled_bounds=False`` arm suppresses only the scaled stream.
    Retain at most 64 priority hits and ``max_atoms`` distinct descriptors.
    Ordered depth-three Boolean search retains every atom as a component.
    Without normal samples, all-true availability, typed tautologies and
    address-arithmetic guards need a substantive diagnostic conjunct before
    standalone admission. Explicit scalar recipes retain arithmetic hypotheses.
    Numeric deadlines bound preparation and emission. Callable deadlines pause
    preparation at half the remaining host slice; the iterator preserves fetched
    samples, partial masks, atom cursors and composition cursors across
    ``ProposalPreparationTimeout``. Advance the deadline and resume that same
    iterator. A completed seed may be emitted before a preparation pause; ready
    results remain available for the host's own execution admission boundary.
    """
    if max_atoms < 1 or beam_width < 1:
        raise ValueError("max_atoms and beam_width must be positive")
    host_sliced = callable(deadline)
    current_deadline = deadline if host_sliced else lambda: deadline
    initial_deadline = current_deadline()
    now = monotonic()
    while initial_deadline is not None and now >= initial_deadline:
        if not host_sliced:
            return
        yield _PREPARATION_PAUSE
        initial_deadline = current_deadline()
        now = monotonic()
    scalars = _scalars(plan, _observation_widths(plan, observation_slots))
    preparation_end = None if initial_deadline is None else now + (initial_deadline - now) / 2

    def expired() -> bool:
        return not host_sliced and preparation_end is not None and monotonic() >= preparation_end

    seed_emitted = False

    def checkpoint():
        nonlocal preparation_end, seed_emitted
        if not host_sliced:
            return
        while preparation_end is not None and monotonic() >= preparation_end:
            # A completed seed can be admitted before preparation resumes. Its
            # prediction covers exactly the already retained sample prefix.
            if seed_expression is not None and not seed_emitted and (
                    any(label == 'normal' for label, _ in retained)
                    or seed_truth != (1 << len(retained)) - 1
                    or _substantive_guard(seed_program.root, plan, ())):
                seed_emitted = True
                yield _statement(seed_expression)
            yield _PREPARATION_PAUSE
            now = monotonic()
            limit = current_deadline()
            preparation_end = None if limit is None else now + max(0., limit - now) / 2

    retained = []
    samples = iter(samples)
    seed_expression = None
    seed_descriptor = b""
    seed_program = None
    seed_truth = seed_trap = 0
    for _ in range(_MAX_SAMPLES):
        yield from checkpoint()
        if expired():
            break
        try:
            label, frame = next(samples)
        except StopIteration:
            break
        yield from checkpoint()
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
                seed = next(_interleaved_atoms(plan, (frame,), scalars,
                                               observation_slots, _scaled_bounds))
                seed_expression = seed.expression if isinstance(seed, _ScaledAtom) else seed
                seed_descriptor = (seed.descriptor if isinstance(seed, _ScaledAtom)
                                   else compile_patch(_statement(seed_expression), plan))
                seed_program = decode_program(seed_descriptor, plan)
            if expired():
                break
            branch = evaluate_program(seed_program, frame)
            seed_truth |= (branch == 1) << len(retained)
            seed_trap |= (branch == 2) << len(retained)
        retained.append((label, frame))
    if not retained:
        return
    frames = tuple(frame for _, frame in retained)
    normals = sum(1 << i for i, (label, _) in enumerate(retained) if label == 'normal')
    atoms: list[_Candidate] = []
    if seed_expression is not None:
        atoms.append(_Candidate(seed_expression, seed_descriptor,
                                Prediction(seed_truth, seed_trap, len(frames)),
                                substantive=bool(normals) or _substantive_guard(seed_program.root, plan, ())))
    universe = (1 << len(frames)) - 1

    def standalone(candidate):
        return bool(normals or candidate.prediction.truth != universe or candidate.substantive)

    if expired():
        # Sampling may overrun its cutoff. Do no new prediction or composition
        # work here; retain only the complete seed, subject to host admission.
        limit = current_deadline()
        if atoms and standalone(atoms[0]) and limit is not None and monotonic() < limit:
            yield _statement(atoms[0].expression)
        return
    targets = sum(1 << i for i, (label, _) in enumerate(retained) if label == "target")
    others = universe & ~(targets | normals)
    pointers = _pointer_sources(plan, scalars, frames, observation_slots) if not normals else ()

    def rank(candidate: _Candidate) -> tuple:
        prediction = candidate.prediction
        return (prediction.trap.bit_count(),
                (targets & ~prediction.truth).bit_count(),
                (prediction.truth & normals).bit_count(),
                (prediction.truth & others).bit_count(),
                candidate.nodes, len(candidate.descriptor), candidate.expression)

    descriptors: set[bytes] = {candidate.descriptor for candidate in atoms}
    for atom in _interleaved_atoms(plan, frames, scalars, observation_slots, _scaled_bounds):
        yield from checkpoint()
        if expired() or len(atoms) >= max_atoms:
            break
        expression = atom.expression if isinstance(atom, _ScaledAtom) else atom
        if expression == seed_expression:
            continue
        descriptor = (atom.descriptor if isinstance(atom, _ScaledAtom)
                      else compile_patch(_statement(expression), plan))
        if descriptor in descriptors:
            continue
        program = decode_program(descriptor, plan)
        truth = trap = 0
        complete = True
        for i, frame in enumerate(frames):
            yield from checkpoint()
            if expired():
                complete = False
                break
            branch = evaluate_program(program, frame)
            truth |= (branch == 1) << i
            trap |= (branch == 2) << i
        if not complete:
            break
        descriptors.add(descriptor)
        atoms.append(_Candidate(expression, descriptor, Prediction(truth, trap, len(frames)),
                                substantive=bool(normals) or _substantive_guard(program.root, plan, pointers)))
    if not atoms:
        return

    def beam(candidates: Iterable[_Candidate]) -> list[_Candidate]:
        ordered = sorted(candidates, key=rank)
        selected: list[_Candidate] = []
        signatures = set()
        # Reserve a component that can benefit from a short-circuit trap guard.
        trapped = next((candidate for candidate in ordered if candidate.prediction.trap), None)
        for candidate in ordered:
            signature = (candidate.prediction.truth, candidate.prediction.trap, candidate.substantive)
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
        buckets: dict[tuple[int, int, bool], list[_Candidate]] = {}
        stop = False
        components = atoms + [candidate for candidate in frontier if candidate.nodes > 1]
        for left in frontier:
            if stop:
                break
            for right in components:
                yield from checkpoint()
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
                        substantive = (first.substantive or second.substantive if operator == '&&'
                                       else first.substantive and second.substantive)
                        signature = (prediction.truth, prediction.trap, substantive)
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
                        bucket.append(_Candidate(expression, descriptor, prediction, nodes, substantive))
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
    emitted: set[bytes] = {seed_descriptor} if seed_emitted else set()
    for candidate in sorted(results, key=rank):
        limit = current_deadline()
        if not host_sliced and limit is not None and monotonic() >= limit:
            return
        if candidate.descriptor not in emitted and standalone(candidate):
            emitted.add(candidate.descriptor)
            yield _statement(candidate.expression)
