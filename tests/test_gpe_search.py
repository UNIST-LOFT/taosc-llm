"""Prediction/search boundaries; no guest execution or legacy runtime inputs."""
from dataclasses import replace
from itertools import product

import pytest

from binradar.general_patch import Operand, Plan, compile_patch
from binradar.gpe_capture import Frame
from taosc_llm.no_llm import gpe
from taosc_llm.no_llm.gpe import Prediction, combine_predictions, predict, proposals


_U64 = (1 << 64) - 1


def statement(expression):
    return f"if ({expression}) goto error_handling;"


def frame(plan, *, registers=None, **kwargs):
    regs = [0] * 16
    for name, value in (registers or {}).items():
        regs[gpe._REGISTERS.index(name)] = value
    values = dict(regs=tuple(regs), mem=((0, 0, 0),) * plan.memory_count,
                  operands=(0,) * len(plan.operands), status=(0,) * len(plan.operands),
                  observations=(0,) * plan.observation_count,
                  observation_status=(0,) * plan.observation_count,
                  heap=0 if plan.heap_mask else None,
                  denied=0 if plan.denied_mask else None,
                  life=(0,) * (plan.freed_mask.bit_count() + len(plan.ranges)),
                  stack=bytes(plan.stack_size),
                  projection=((0, 0),) * 256 if plan.projection else None)
    values.update(kwargs)
    return Frame(plan, **values)


def observation_slots(plan, widths):
    return tuple({'id': index, 'kind': 'deref_chain',
                  'root': {'kind': 'reg', 'reg': 'rsp'}, 'offsets': [16 + index * 8],
                  'width': width, 'signed': bool(plan.signed_observations & (1 << index))}
                 for index, width in enumerate(widths))


def allocation_slots(*, offset=16, register='r12', projection=True):
    plan = Plan(observation_count=3, projection=projection)
    slots = (
        {'id': 0, 'kind': 'heap_meta', 'meta_op': 'obj_size',
         'root': {'kind': 'reg', 'reg': register}, 'offsets': [], 'width': 8, 'signed': False},
        {'id': 1, 'kind': 'heap_meta', 'meta_op': 'obj_remaining',
         'root': {'kind': 'reg', 'reg': register}, 'offsets': [], 'width': 8, 'signed': False},
        {'id': 2, 'kind': 'deref_chain', 'root': {'kind': 'reg', 'reg': 'rsp'},
         'offsets': [offset], 'width': 4, 'signed': False},
    )
    return plan, slots


def test_mask_composition_retains_visited_traps_and_operand_order():
    # Exhaust the three-valued truth table; 2 must never become truthy.
    for left, right in product(range(3), repeat=2):
        a = Prediction(int(left == 1), int(left == 2), 1)
        b = Prediction(int(right == 1), int(right == 2), 1)
        for operator in ("&&", "||"):
            expected = (left if left == 2 or (operator == "&&" and left == 0)
                        or (operator == "||" and left == 1) else right)
            prediction = combine_predictions(a, operator, b)
            assert prediction == Prediction(int(expected == 1), int(expected == 2), 1)
    with pytest.raises(ValueError, match="counts"):
        combine_predictions(Prediction(0, 0, 0), "&&", Prediction(0, 0, 1))


def test_observation_status_guards_do_not_eagerly_consume_values():
    plan = Plan(observation_count=1)
    hits = [frame(plan, observation_status=(1,)),
            frame(plan, observations=(0,)), frame(plan, observations=(7,))]
    assert predict(plan, statement("valid(obs[0]) && obs[0] == 0"), hits) == Prediction(2, 0, 3)
    assert predict(plan, statement("obs[0] == 0 && valid(obs[0])"), hits) == Prediction(2, 1, 3)
    assert predict(plan, statement("invalid(obs[0]) || obs[0] == 0"), hits) == Prediction(3, 0, 3)
    assert predict(plan, statement("obs[0] == 0 || invalid(obs[0])"), hits) == Prediction(2, 1, 3)


def test_quantifiers_require_one_whole_body_witness():
    plan = Plan(projection=True)
    slots = [(0, 0)] * 256
    slots[255], slots[254] = (100, 115), (200, 300)
    hit = frame(plan, registers={"rdi": 110, "rdx": 20}, projection=tuple(slots))
    body = "fits(c, rdi, 1) && rdx <= c.end - c.begin"
    assert predict(plan, statement(f"any(c, {body})"), [hit]) == Prediction(0, 0, 1)
    assert predict(plan, statement(f"none(c, {body})"), [hit]) == Prediction(1, 0, 1)
    # Independent quantification would invent a witness from two objects.
    separate = "any(c, fits(c, rdi, 1)) && any(c, rdx <= c.end - c.begin)"
    assert predict(plan, statement(separate), [hit]) == Prediction(1, 0, 1)


@pytest.mark.parametrize("max_atoms", [32, 256])
def test_projection_search_uses_actual_memory_width_before_guessed_lengths(max_atoms):
    plan = Plan(memory_count=1, projection=True)
    slots = [(0, 0)] * 256
    slots[255] = (100, 116)
    target = frame(plan, mem=((114, 4, 1),), projection=tuple(slots))
    slots[255] = (100, 118)
    normal = replace(target, projection=tuple(slots))
    output = list(proposals(plan, [("target", target), ("normal", normal)],
                            max_atoms=max_atoms, beam_width=2))
    assert predict(plan, output[0], [target, normal]) == Prediction(1, 0, 2)
    assert statement("none(c, fits(c, mem[0].addr, mem[0].size))") in output
    if max_atoms == 256:
        for quantifier in ("none", "any"):
            for length in ("mem[0].size", "1", "rdx"):
                assert statement(f"{quantifier}(c, fits(c, mem[0].addr, {length}))") in output
            assert statement(f"{quantifier}(c, fits(c, mem[0].addr, 1) && "
                             "rdx <= c.end - c.begin)") in output


def test_quantifiers_visit_empty_slots_and_stop_before_later_traps():
    plan = Plan(projection=True, observation_count=1)
    empty = frame(plan, observation_status=(2,))
    assert predict(plan, statement("any(c, obs[0] == 0)"), [empty]) == Prediction(0, 1, 1)
    assert predict(plan, statement("none(c, obs[0] == 0)"), [empty]) == Prediction(0, 1, 1)
    # All-zero slots are real slots: their scalar-independent body can be true.
    assert predict(plan, statement("any(c, c.begin == 0)"), [empty]) == Prediction(1, 0, 1)
    slots = [(0, 0)] * 256
    slots[255] = (9, 10)
    hit = replace(empty, projection=tuple(slots))
    body = "c.begin == 9 || obs[0] == 0"
    assert predict(plan, statement(f"any(c, {body})"), [hit]) == Prediction(1, 0, 1)
    assert predict(plan, statement(f"none(c, {body})"), [hit]) == Prediction(0, 0, 1)
    slots[255], slots[0] = slots[0], slots[255]
    assert predict(plan, statement(f"any(c, {body})"),
                   [replace(hit, projection=tuple(slots))]) == Prediction(0, 1, 1)


def test_signed_observations_and_decoded_operand_width_are_not_raw_registers():
    plan = Plan(observation_count=2, signed_observations=1,
                operands=(Operand("reg", width=1, index=0),))
    hit = frame(plan, registers={"rax": 255}, observations=(_U64, _U64), operands=(255,))
    assert predict(plan, statement("obs[0] < 0"), [hit]).truth == 1
    assert predict(plan, statement("obs[1] < 0"), [hit]).truth == 0
    assert predict(plan, statement("sext(op[0],8) < 0"), [hit]).truth == 1
    assert predict(plan, statement("i64(rax) < 0"), [hit]).truth == 0
    output = list(proposals(plan, [("target", hit)], max_atoms=192, beam_width=2))
    assert statement("obs[0] < 0") in output
    assert statement("sext(op[0],8) < 0") in output
    for candidate in output:
        compile_patch(candidate, plan)


@pytest.mark.parametrize('width', [1, 2, 4, 8])
def test_observation_leaf_widths_preserve_unsigned_type_and_signed_mask(width):
    plan = Plan(observation_count=2, signed_observations=2)
    sign = 1 << (width * 8 - 1)
    target = frame(plan, observations=(sign, _U64))
    normal = frame(plan, observations=(sign - 1, 1))
    output = list(proposals(plan, [('target', target), ('normal', normal)],
                            observation_slots=observation_slots(plan, (width, width)),
                            max_atoms=256, beam_width=2))
    negative = statement(f'sext(obs[0],{width * 8}) < 0')
    assert negative in output and statement('obs[1] < 0') in output
    assert predict(plan, negative, [target, normal]) == Prediction(1, 0, 2)
    assert predict(plan, statement('obs[0] < 0'), [target, normal]) == Prediction(0, 0, 2)
    assert predict(plan, statement('obs[1] < 0'), [target, normal]) == Prediction(1, 0, 2)
    assert not any('sext(obs[1]' in guard or 'stack(' in guard for guard in output)


@pytest.mark.parametrize('count,widths', [(2, (4,)), (1, (4, 2)), (0, (4,))])
def test_recipes_must_account_for_exactly_the_frozen_observations(count, widths):
    plan = Plan(observation_count=count)
    with pytest.raises(ValueError, match='observation_slots'):
        next(proposals(plan, [('target', frame(plan))],
                       observation_slots=observation_slots(plan, widths)))


@pytest.mark.parametrize('change', [
    {'signed': True}, {'signed': 0}, {'id': 1}, {'id': False}, {'width': 3}, {'width': True},
])
def test_recipe_types_and_signed_mask_must_match_the_frozen_plan(change):
    plan = Plan(observation_count=1)
    slots = observation_slots(plan, (4,))
    slots = ({**slots[0], **change},)
    with pytest.raises(ValueError, match='observation_slots'):
        next(proposals(plan, [('target', frame(plan))], observation_slots=slots))


def test_capability_absence_does_not_disable_scalar_search_or_invent_inputs():
    plan = Plan()
    output = list(proposals(plan, [("target", frame(plan))], max_atoms=48, beam_width=2))
    assert output
    assert not any(token in candidate for candidate in output
                   for token in ("obs[", "op[", "stack(", "mem[", "freed", "any(", "none("))
    for expression in ("heap_oob(mem[0])", "none(c, true)", "obs[0] == 0"):
        with pytest.raises(ValueError):
            predict(plan, statement(expression), [frame(plan)])
    with pytest.raises(ValueError, match="missing captured"):
        predict(plan, statement("rax == 0"), [Frame(plan)])


def test_declared_provider_facts_and_range_traps_use_recorded_query_slots():
    plan = Plan(memory_count=1, heap_mask=1, denied_mask=1, freed_mask=1,
                ranges=(("rdi", "rdx"),))
    hit = frame(plan, heap=1, denied=0, life=(0, 2), registers={"rdx": 0})
    assert predict(plan, statement("freed(mem[0])"), [hit]) == Prediction(0, 0, 1)
    assert predict(plan, statement("freed_range(rdi, rdx)"), [hit]) == Prediction(0, 1, 1)
    assert predict(plan, statement("rdx != 0 && freed_range(rdi, rdx)"), [hit]) == Prediction(0, 0, 1)
    output = list(proposals(plan, [("target", hit)], max_atoms=192, beam_width=2))
    for expression in ("heap_oob(mem[0])", "access_denied(mem[0])", "freed(mem[0])",
                       "freed_range(rdi, rdx)"):
        assert statement(expression) in output
    assert not any("none(" in candidate or "any(" in candidate for candidate in output)


def test_small_atom_budget_starts_with_declared_operand_and_bounds_sample_consumption():
    plan = Plan(operands=(Operand("reg", width=4, index=2),))
    consumed = 0

    def samples():
        nonlocal consumed
        for _ in range(1000):
            consumed += 1
            yield "target", frame(plan)

    assert list(proposals(plan, samples(), max_atoms=1)) == [statement("op[0] == 0")]
    assert consumed == 64
    assert list(proposals(plan, samples(), deadline=-1)) == []
    assert consumed == 64


def test_repeated_epochs_revisit_prediction_aliases_on_distinguishing_states():
    plan = Plan()
    first = [("target", frame(plan, registers={"rax": 0, "rbx": 0})),
             ("normal", frame(plan, registers={"rax": 1, "rbx": 1}))]
    initial = list(proposals(plan, first, max_atoms=64, beam_width=3))
    assert statement("rax == 0") in initial and statement("rbx == 0") in initial
    later = first + [("normal", frame(plan, registers={"rax": 0, "rbx": 2}))]
    changed = list(proposals(plan, later, max_atoms=64, beam_width=3))
    assert changed.index(statement("rbx == 0")) < changed.index(statement("rax == 0"))
    assert changed == list(proposals(plan, later, max_atoms=64, beam_width=3))


def test_search_finds_useful_nontrivial_conjunction_and_preserves_all_atoms():
    plan = Plan()
    samples = [("target", frame(plan, registers={"rax": 0, "rbx": 0})),
               ("normal", frame(plan, registers={"rax": 0, "rbx": 1})),
               ("normal", frame(plan, registers={"rax": 1, "rbx": 0})),
               ("normal", frame(plan, registers={"rax": 1, "rbx": 1}))]
    output = list(proposals(plan, samples, max_atoms=64, beam_width=4))
    best = predict(plan, output[0], (hit for _, hit in samples))
    assert best == Prediction(1, 0, 4)
    assert statement("rax == 0") in output
    assert statement("rbx == 0") in output


def test_search_finds_disjunction_without_rewriting_error_edge_polarity():
    plan = Plan()
    samples = [("target", frame(plan, registers={"rax": 0, "rbx": 1})),
               ("target", frame(plan, registers={"rax": 1, "rbx": 0})),
               ("target", frame(plan, registers={"rax": 0, "rbx": 0})),
               ("normal", frame(plan, registers={"rax": 1, "rbx": 1}))]
    output = list(proposals(plan, samples, max_atoms=64, beam_width=4))
    assert predict(plan, output[0], (hit for _, hit in samples)) == Prediction(7, 0, 4)


@pytest.mark.parametrize('widths', [None, (4,)])
def test_search_keeps_trapping_atom_for_safe_ordered_refinement(widths):
    plan = Plan(observation_count=1)
    samples = [("target", frame(plan, observations=(0,))),
               ("normal", frame(plan, observation_status=(1,))),
               ("normal", frame(plan, observations=(7,)))]
    slots = None if widths is None else observation_slots(plan, widths)
    output = list(proposals(plan, samples, observation_slots=slots,
                            max_atoms=96, beam_width=4))
    assert predict(plan, output[0], (hit for _, hit in samples)) == Prediction(1, 0, 3)
    assert statement("obs[0] == 0") in output  # raw atom traps on the middle hit
    assert "&&" in output[0]


def test_stack_sources_respect_declared_extent_and_signed_load_width():
    plan = Plan(stack_size=2)
    target = frame(plan, stack=b"\x80\xff")
    normal = frame(plan, stack=b"\x01\x00")
    output = list(proposals(plan, [("target", target), ("normal", normal)],
                            max_atoms=128, beam_width=2))
    assert statement("sext(stack(0,2),16) < 0") in output
    assert not any("stack(0,4)" in candidate or "stack(0,8)" in candidate for candidate in output)
    assert predict(plan, statement("sext(stack(0,2),16) < 0"), [target, normal]) == Prediction(1, 0, 2)


def test_deadline_leaves_a_proposal_ready_before_actual_evaluation_cutoff(monkeypatch):
    plan = Plan()
    clock = [0.0]

    def monotonic():
        clock[0] += 0.0001
        return clock[0]

    monkeypatch.setattr(gpe, "monotonic", monotonic)
    candidate = next(proposals(plan, [("target", frame(plan))],
                               max_atoms=10000, deadline=0.05))
    assert compile_patch(candidate, plan)
    assert clock[0] < 0.05


@pytest.mark.parametrize("arrival", [0.03, 0.06])
@pytest.mark.parametrize("max_atoms", [1, 10000])
@pytest.mark.parametrize('source', ['observation', 'operand', 'provider'])
@pytest.mark.parametrize('host_sliced', [False, True])
def test_slow_sample_keeps_completed_atom_without_work_after_preparation_cutoff(
        monkeypatch, arrival, max_atoms, source, host_sliced):
    plan, slots = allocation_slots(projection=False)
    if source == 'operand':
        plan = replace(plan, operands=(Operand('reg', width=4, index=2),))
    elif source == 'provider':
        plan = replace(plan, memory_count=1, heap_mask=1)
    target = frame(plan, observations=(0, 40, 6),
                   **({'heap': 1} if source == 'provider' else {}))
    normal = frame(plan, observations=(7, 48, 6), operands=(7,) * len(plan.operands))
    seed = {'observation': 'obs[0] == 0', 'operand': 'op[0] == 0',
            'provider': 'heap_oob(mem[0])'}[source]
    clock = [0.0]
    consumed = []
    work_times = []
    original_compile = gpe.compile_patch
    original_evaluate = gpe.evaluate_program

    def compile_candidate(*args):
        work_times.append(clock[0])
        return original_compile(*args)

    def evaluate_candidate(*args):
        work_times.append(clock[0])
        return original_evaluate(*args)

    def samples():
        consumed.append("target")
        yield "target", target
        consumed.append("normal")
        yield "normal", normal
        clock[0] = arrival
        consumed.append("late")
        yield "target", normal
        pytest.fail("sampling continued after the preparation cutoff")

    with monkeypatch.context() as patch:
        patch.setattr(gpe, "monotonic", lambda: clock[0])
        patch.setattr(gpe, "compile_patch", compile_candidate)
        patch.setattr(gpe, "evaluate_program", evaluate_candidate)
        deadline = (lambda: 0.05) if host_sliced else 0.05
        iterator = proposals(plan, samples(), observation_slots=slots,
                             max_atoms=max_atoms, deadline=deadline)
        if host_sliced:
            output = [next(iterator)]
            with pytest.raises(gpe.ProposalPreparationTimeout):
                next(iterator)
        else:
            output = list(iterator)
    assert consumed == ["target", "normal", "late"]
    assert work_times and all(when < 0.025 for when in work_times)
    if host_sliced or arrival < 0.05:
        assert output == [statement(seed)]
        assert predict(plan, output[0], [target, normal]) == Prediction(1, 0, 2)
    else:
        assert output == []


@pytest.mark.parametrize('address', [0x200000000, 0x200001000, 0x4000001000, 0x555555559000, 0x7FFFFFFFDEA0])
def test_observed_addresses_and_neighbors_do_not_become_proposal_literals(address):
    plan = Plan(memory_count=1, observation_count=1, signed_observations=1)
    sample = frame(plan, registers={'rsp': address, 'rbp': address}, observations=(address,),
                   mem=((address, 8, 1),))
    other = frame(plan, registers={'rsp': 37}, observations=(37,), mem=((37, 8, 1),))
    guards = list(proposals(plan, [('target', sample), ('normal', other)], max_atoms=512, beam_width=2))
    for value in (address - 1, address, address + 1):
        assert not any(str(value) in guard for guard in guards)
    assert statement('rsp == 37') in guards and statement('mem[0].addr == 37') in guards
    assert statement('obs[0] == 37') in guards
    assert statement('rsp == 0') in guards


def test_small_budget_separates_observed_nonzero_values():
    plan = Plan()
    hits = [frame(plan, registers={"rax": 37}), frame(plan, registers={"rax": 39})]
    output = list(proposals(plan, zip(("target", "normal"), hits),
                            max_atoms=32, beam_width=2))
    assert predict(plan, output[0], hits) == Prediction(1, 0, 2)


def test_proposals_follow_prediction_quality_not_discovery_order():
    plan = Plan(observation_count=1)
    hits = [frame(plan, observations=(0,)), frame(plan, observations=(2,)),
            frame(plan, observation_status=(1,))]
    output = list(proposals(plan, zip(("target", "normal", "other-crash"), hits),
                            max_atoms=64, beam_width=3))
    qualities = []
    for candidate in output:
        prediction = predict(plan, candidate, hits)
        qualities.append((prediction.trap.bit_count(),
                          (1 & ~prediction.truth).bit_count(),
                          (prediction.truth & 2).bit_count(),
                          (prediction.truth & 4).bit_count()))
    assert qualities == sorted(qualities)


@pytest.mark.parametrize('count,capacity,statuses,expected', [
    (5, 40, (0, 0, 0), 0), (6, 40, (0, 0, 0), 1),
    (0, 0, (0, 0, 0), 0), (_U64, _U64, (0, 0, 0), 1),
    (_U64 // 8, _U64, (0, 0, 0), 0),
    (50, 40, (0, 1, 0), 0), (50, 40, (0, 0, 2), 0),
])
def test_scaled_division_is_unsigned_overflow_free_and_status_guarded(count, capacity, statuses, expected):
    plan, slots = allocation_slots()
    slots = (*slots[:2], {**slots[2], 'width': 8})
    atom = next(atom for atom in gpe._scaled_atoms(plan, slots)
                if atom.hypothesis == 'remaining-capacity' and atom.scale == 8)
    values = tuple(0 if status else value
                   for value, status in zip((capacity, capacity, count), statuses))
    hit = frame(plan, observations=values, observation_status=statuses)
    assert predict(plan, statement(atom.expression), [hit]) == Prediction(expected, 0, 1)


def test_scaled_bound_missing_status_is_not_a_known_unavailable_value():
    plan, slots = allocation_slots(projection=False)
    atom = next(atom for atom in gpe._scaled_atoms(plan, slots) if atom.scale == 8)
    hit = frame(plan, observations=(40, 40, 50), observation_status=())
    with pytest.raises(ValueError, match='missing captured'):
        predict(plan, statement(atom.expression), [hit])


@pytest.mark.parametrize('register', ['r12', 'r9'])
def test_scaled_projection_uses_actual_pointer_and_keeps_total_size_weaker(register):
    plan, slots = allocation_slots(register=register)
    slots = (*slots[:2], {**slots[2], 'width': 8})
    atoms = list(gpe._scaled_atoms(plan, slots))
    projection = next(atom for atom in atoms if atom.hypothesis == 'projected-range' and atom.scale == 8)
    remaining = next(atom for atom in atoms if atom.hypothesis == 'remaining-capacity' and atom.scale == 8)
    total = next(atom for atom in atoms if atom.hypothesis == 'total-size-weaker' and atom.scale == 8)
    objects = [(0, 0)] * 256
    objects[255] = (100, 200)
    hit = frame(plan, registers={register: 196}, observations=(100, 4, 1), projection=tuple(objects))
    assert f'fits(c, {register},' in projection.expression
    assert predict(plan, statement(projection.expression), [hit]) == Prediction(1, 0, 1)
    assert predict(plan, statement(remaining.expression), [hit]) == Prediction(1, 0, 1)
    assert predict(plan, statement(total.expression), [hit]) == Prediction(0, 0, 1)
    # Zero is not a range violation, even when no object can witness the pointer.
    zero = replace(hit, observations=(100, 4, 0), projection=((0, 0),) * 256)
    invalid = replace(zero, observation_status=(0, 0, 1))
    overflow = replace(hit, observations=(_U64, _U64, _U64), projection=None)
    assert predict(plan, statement(projection.expression), [zero, invalid, overflow]) == Prediction(4, 0, 3)
    # Exactly the remaining capacity is allowed by both independent hypotheses.
    equal = replace(hit, observations=(100, 8, 1), regs=tuple(192 if i == gpe._REGISTERS.index(register)
                                                         else value for i, value in enumerate(hit.regs)))
    assert predict(plan, statement(projection.expression), [equal]) == Prediction(0, 0, 1)


@pytest.mark.parametrize('offsets', [[0], [8, 0], [8, 16, 0]])
def test_multihop_bound_does_not_project_the_register_at_the_start_of_the_chain(offsets):
    plan, slots = allocation_slots()
    slots = tuple({**slot, 'offsets': offsets} if slot['kind'] == 'heap_meta' else slot for slot in slots)
    atoms = list(gpe._scaled_atoms(plan, slots))
    assert {atom.hypothesis for atom in atoms} == {'remaining-capacity', 'total-size-weaker'}
    assert {atom.scale for atom in atoms} == {1, 2, 4, 8}


def test_missing_projection_omits_only_projection_and_private_toggle_preserves_ordinary_search():
    plan, slots = allocation_slots(projection=False)
    samples = [('target', frame(plan, observations=(100, 40, 50))),
               ('normal', frame(plan, observations=(100, 40, 1)))]
    atoms = list(gpe._scaled_atoms(plan, slots))
    scaled = list(proposals(plan, samples, observation_slots=slots, max_atoms=16, beam_width=2))
    ordinary = list(proposals(plan, samples, observation_slots=slots, _scaled_bounds=False,
                              max_atoms=16, beam_width=2))
    assert not any(atom.hypothesis == 'projected-range' for atom in atoms)
    bound = statement(next(atom.expression for atom in atoms if atom.scale == 8
                           and atom.hypothesis == 'remaining-capacity'))
    assert bound in scaled and bound not in ordinary
    assert ordinary == list(proposals(plan, samples, max_atoms=16, beam_width=2))
    assert predict(plan, bound, [hit for _, hit in samples]) == Prediction(1, 0, 2)


def test_scaled_inventory_prioritizes_direct_rsp_counts_and_short_bounds_with_distinct_budget():
    plan = Plan(observation_count=14, signed_observations=1 << 2, projection=True)
    _, basic = allocation_slots()
    slots = [dict(basic[0], id=0, offsets=[8, 16]),
             dict(basic[2], id=1, root={'kind': 'reg', 'reg': 'rbp'}),
             dict(basic[2], id=2, signed=True),
             dict(basic[1], id=3, meta_op='is_live'),
             dict(basic[2], id=4),
             dict(basic[2], id=5, kind='reg', root={'kind': 'reg', 'reg': 'r12'}, offsets=[])]
    slots.extend(dict(basic[1], id=index, offsets=[] if index == 13 else [index * 8])
                 for index in range(6, 14))
    atoms = list(gpe._scaled_atoms(plan, tuple(slots)))
    assert len(atoms) == len({atom.descriptor for atom in atoms})
    assert [(atom.count_slot, atom.bound_slot, atom.scale) for atom in atoms[:4]] == [
        (4, 13, scale) for scale in (1, 2, 4, 8)]
    assert all(atom.count_slot not in (0, 3, 5) for atom in atoms)
    assert any(atom.count_slot == 2 for atom in atoms)
    scale_one = atoms[0]
    assert scale_one.descriptor == compile_patch(statement(
        'valid(obs[4]) && valid(obs[13]) && obs[4] > obs[13]'), plan)
    assert ' / 1' not in scale_one.expression


def test_scaled_diagonals_reach_second_buffer_before_count_aliases_or_deep_bounds():
    _, basic = allocation_slots()
    plan = Plan(observation_count=11, projection=True)
    slots = (
        dict(basic[1], id=0, root={'kind': 'reg', 'reg': 'r13'}),
        dict(basic[1], id=1, root={'kind': 'reg', 'reg': 'r13'}, width=4),
        dict(basic[1], id=2),
        dict(basic[1], id=3, root={'kind': 'reg', 'reg': 'r15'}, offsets=[8]),
        dict(basic[0], id=4),
        dict(basic[2], id=5),
        dict(basic[2], id=6, width=8),
        dict(basic[2], id=7, offsets=[32]),
        dict(basic[2], id=8, offsets=[48]),
        dict(basic[2], id=9, offsets=[64]),
        dict(basic[2], id=10, kind='reg', root={'kind': 'reg', 'reg': 'rcx'}, offsets=[]),
    )
    atoms = list(gpe._scaled_atoms(plan, slots))
    assert len(atoms) == len({atom.descriptor for atom in atoms})
    assert {5, 7, 8, 9, 10} <= {atom.count_slot for atom in atoms}
    assert {0, 2, 3, 4} <= {atom.bound_slot for atom in atoms}
    objects = ((100, 140), (1000, 1100)) + ((0, 0),) * 254
    target = frame(plan, registers={'r12': 100, 'r13': 1000}, projection=objects,
                   observations=(100, 100, 40, 100, 100, 6, 6, 0, 0, 0, 0))
    normal = replace(target, observations=(100, 100, 48, 100, 100, 6, 6, 0, 0, 0, 0),
                     projection=((100, 148),) + objects[1:])
    output = list(proposals(plan, [('target', target), ('normal', normal)],
                            observation_slots=slots, max_atoms=64, beam_width=2))
    for hypothesis in ('remaining-capacity', 'projected-range'):
        actual = next(atom for atom in atoms if atom.count_slot == 5 and atom.bound_slot == 2
                      and atom.scale == 8 and atom.hypothesis == hypothesis)
        guard = statement(actual.expression)
        assert predict(plan, guard, [target, normal]) == Prediction(1, 0, 2)
        assert guard in output


@pytest.mark.parametrize('source', ['operand', 'provider'])
def test_reduced_scaled_budget_keeps_ordinary_seed_and_both_scale_eight_hypotheses(source):
    plan, slots = allocation_slots()
    if source == 'operand':
        plan = replace(plan, operands=(Operand('reg', width=4, index=2),))
        seed = statement('op[0] == 0')
    else:
        plan = replace(plan, memory_count=1, heap_mask=1)
        seed = statement('heap_oob(mem[0])')
    target = frame(plan, registers={'r12': 100}, observations=(100, 40, 6),
                   projection=((100, 140),) + ((0, 0),) * 255,
                   **({'heap': 1} if source == 'provider' else {}))
    normal = replace(target, observations=(100, 48, 6),
                     operands=(7,) * len(plan.operands), heap=0 if plan.heap_mask else None,
                     projection=((100, 148),) + ((0, 0),) * 255)
    samples = [('target', target), ('normal', normal)]
    assert list(proposals(plan, samples, observation_slots=slots, max_atoms=1)) == [seed]
    output = list(proposals(plan, samples, observation_slots=slots, max_atoms=16, beam_width=2))
    assert seed in output
    for atom in gpe._scaled_atoms(plan, slots):
        if atom.bound_slot == 1 and atom.scale == 8:
            assert statement(atom.expression) in output


def test_other_unsigned_scalars_use_only_residual_budget_and_scaled_atoms_share_the_cap(monkeypatch):
    _, basic = allocation_slots(projection=False)
    plan = Plan(observation_count=4)
    slots = (*basic, dict(basic[2], id=3, kind='reg',
                          root={'kind': 'reg', 'reg': 'rcx'}, offsets=[]))
    inventory = list(gpe._scaled_atoms(plan, slots))
    assert [atom.count_slot for atom in inventory] == [2] * 8 + [3] * 8
    assert {atom.scale for atom in inventory if atom.count_slot == 3} == {1, 2, 4, 8}
    decoded = []
    decode = gpe.decode_program

    def counted(descriptor, frozen_plan):
        decoded.append(descriptor)
        return decode(descriptor, frozen_plan)

    monkeypatch.setattr(gpe, 'decode_program', counted)
    list(proposals(plan, [('target', frame(plan, observations=(100, 40, 50, 50)))],
                   observation_slots=slots, max_atoms=9, beam_width=2))
    assert len(decoded) == len(set(decoded)) == 9
    assert set(decoded) & {atom.descriptor for atom in inventory} == {
        atom.descriptor for atom in inventory[:4]}


@pytest.mark.parametrize('subject,offset,normal_count', [
    ('42489565', 16, None), ('42518516', 32, 50), ('42491698', 16, 1),
])
@pytest.mark.parametrize('max_atoms,beam_width', [(1024, 12), (16, 2)])
def test_recorded_shape_fixtures_reach_scale_eight_without_claiming_normal_separation(
        subject, offset, normal_count, max_atoms, beam_width):
    # Controlled scalar/projection parity only, not archived frames or repair evidence.
    plan, slots = allocation_slots(offset=offset)
    objects = [(0, 0)] * 256
    objects[255] = (100, 140)
    target = frame(plan, registers={'r12': 100}, observations=(40, 40, 50), projection=tuple(objects))
    samples = [('target', target)]
    if normal_count is not None:
        samples.append(('normal', replace(target, observations=(40, 40, normal_count))))
    guards = list(proposals(plan, samples, observation_slots=slots,
                            max_atoms=max_atoms, beam_width=beam_width))
    guard = statement('valid(obs[2]) && valid(obs[1]) && obs[2] > obs[1] / 8')
    assert guard in guards, subject
    expected = 3 if normal_count == 50 else 1
    assert predict(plan, guard, [hit for _, hit in samples]) == Prediction(expected, 0, len(samples))
    if normal_count == 50:
        assert all(predict(plan, proposal, [target, samples[1][1]]).truth in (0, 3)
                   for proposal in guards)


@pytest.mark.parametrize('operand', [Operand('reg', width=8, index=0),
                                  Operand('imm', width=8, value=0)])
def test_zero_normal_scope_does_not_emit_availability_or_typed_alias_tautologies(operand):
    plan = Plan(operands=(operand,))
    hit = frame(plan)
    output = list(proposals(plan, [('target', hit)], max_atoms=128, beam_width=2))
    assert statement('valid(op[0])') not in output
    if operand.kind == 'reg':
        assert statement('rax == op[0]') not in output
    else:
        assert statement('op[0] == 0') not in output
    # A zero-divisor hypothesis remains legal without normal controls.
    if operand.kind == 'reg':
        assert statement('op[0] == 0') in output


@pytest.mark.parametrize('first,second', [('rsp', 'rbp'), ('r12', 'r13')])
def test_zero_normal_scope_does_not_propose_accidental_address_overflow(first, second, monkeypatch):
    plan = Plan()
    hit = frame(plan, registers={first: 0x7FFFFFFFDE00, second: 0x7FFFFFFFE000})
    expression = f'mul_overflow({first}, {second})'
    guard = statement(expression)
    assert expression in gpe._arithmetic_atoms(gpe._scalars(plan, ()))
    assert predict(plan, guard, [hit]) == Prediction(1, 0, 1)
    with monkeypatch.context() as patch:
        patch.setattr(gpe, '_interleaved_atoms',
                      lambda *a: iter((expression, f'{first} == 0')))
        output = list(proposals(plan, [('target', hit)], max_atoms=8, beam_width=2))
    assert guard not in output
    # Pointer comparisons and genuine scalar overflow are still hypotheses.
    assert statement(f'{first} == 0') in output
    scalar = frame(plan, registers={'rax': _U64, 'rbx': 2})
    scalar_guards = list(proposals(plan, [('target', scalar)], max_atoms=512, beam_width=2))
    assert statement('mul_overflow(rax, rbx)') in scalar_guards


def test_normal_discrimination_and_explicit_scalar_recipes_keep_overflow_proposals():
    plan = Plan(operands=(Operand('reg', width=8, index=6),
                          Operand('reg', width=8, index=7)), observation_count=2)
    slots = tuple(dict(slot, semantic_kind='size_or_index')
                  for slot in observation_slots(plan, (8, 8)))
    target = frame(plan, registers={'rsp': 0x7FFFFFFFDE00, 'rbp': 0x7FFFFFFFE000},
                   operands=(0x7FFFFFFFDE00, 0x7FFFFFFFE000),
                   observations=(0x7FFFFFFFDE00, 0x7FFFFFFFE000))
    normal = replace(target, regs=(0,) * 16, operands=(0, 0), observations=(0, 0))
    output = list(proposals(plan, [('target', target), ('normal', normal)],
                            observation_slots=slots, max_atoms=512, beam_width=2))
    assert statement('valid(op[0])') in output
    typed = list(proposals(plan, [('target', target)], observation_slots=slots,
                           max_atoms=512, beam_width=2))
    assert statement('valid(obs[0]) && valid(obs[1]) && mul_overflow(obs[0], obs[1])') in typed


def test_zero_normal_availability_remains_a_safe_composition_component(monkeypatch):
    plan = Plan(observation_count=1)
    hit = frame(plan, observations=(0,))
    monkeypatch.setattr(gpe, '_interleaved_atoms',
        lambda *a: iter(('valid(obs[0])', 'obs[0] == 0')))
    output = list(proposals(plan, [('target', hit)], max_atoms=8, beam_width=3))
    assert statement('valid(obs[0])') not in output
    guarded = statement('(valid(obs[0])) && (obs[0] == 0)')
    assert guarded in output
    unavailable = replace(hit, observation_status=(1,))
    assert predict(plan, guarded, [hit, unavailable]) == Prediction(1, 0, 2)


def test_zero_normal_unsupported_atoms_do_not_escape_through_boolean_composition(monkeypatch):
    plan = Plan(operands=(Operand('reg', width=8, index=0),))
    hit = frame(plan, registers={'rsp': 0x7FFFFFFFDE00, 'rbp': 0x7FFFFFFFE000})
    monkeypatch.setattr(gpe, '_interleaved_atoms',
        lambda *a: iter(('valid(op[0])', 'mul_overflow(rsp, rbp)')))
    assert list(proposals(plan, [('target', hit)], max_atoms=8, beam_width=3)) == []


def test_invalid_label_or_foreign_plan_is_not_a_negative_sample():
    plan = Plan()
    with pytest.raises(ValueError, match="label"):
        list(proposals(plan, [("timeout", frame(plan))]))
    with pytest.raises(ValueError, match="plan mismatch"):
        list(proposals(plan, [("target", frame(Plan(stack_size=1)))]))


def test_retained_iterator_uses_updated_slice_deadline_without_repredicting(monkeypatch):
    plan = Plan()
    clock, deadline = [0.0], [10.0]
    monkeypatch.setattr(gpe, 'monotonic', lambda: clock[0])
    work = []
    evaluate = gpe.evaluate_program

    def counted(*args):
        work.append(True)
        return evaluate(*args)

    monkeypatch.setattr(gpe, 'evaluate_program', counted)
    iterator = proposals(plan, [('target', frame(plan))], max_atoms=8, beam_width=2,
                         deadline=lambda: deadline[0])
    first = next(iterator)
    preparation_work = len(work)
    # Expiry between the host's boundary check and next() must leave a ready
    # proposal, not close the iterator. The host still checks before execution.
    clock[0] = 11.0
    second = next(iterator)
    deadline[0] = 20.0
    third = next(iterator)
    assert len({first, second, third}) == 3 and len(work) == preparation_work
    assert all(compile_patch(guard, plan) for guard in (first, second, third))


def test_truncated_host_sliced_preparation_raises_instead_of_exhausting(monkeypatch):
    plan = Plan(observation_count=1)
    clock, deadline = [0.0], [0.02]
    monkeypatch.setattr(gpe, 'monotonic', lambda: clock[0])

    def slow_samples():
        yield 'target', frame(plan, observations=(0,))
        clock[0] = 0.015  # Past preparation_end (0.01) before finishing sampling.
        yield 'normal', frame(plan, observations=(7,))

    iterator = proposals(plan, slow_samples(), max_atoms=64, beam_width=2,
                         deadline=lambda: deadline[0])
    seed = next(iterator)
    assert compile_patch(seed, plan)
    with pytest.raises(gpe.ProposalPreparationTimeout):
        next(iterator)
    deadline[0] = 10.
    remaining = list(iterator)
    assert statement('valid(obs[0]) && obs[0] == 0') in remaining
    assert seed not in remaining


def test_late_observed_cutpoint_is_not_limited_to_first_eight_hits():
    plan = Plan()
    frames = tuple(frame(plan, registers={'rax': 37 if index == 55 else 1})
                   for index in range(64))
    atoms = set(gpe._scalar_atoms(gpe._Scalar('rax'), frames))
    assert 'rax == 37' in atoms and 'rax > 37' in atoms


def test_atom_families_remain_available_with_a_large_raw_stack():
    from itertools import islice
    plan = Plan(stack_size=64, observation_count=1, projection=True)
    hit = frame(plan, observations=(37,))
    atoms = tuple(islice(gpe._atoms(plan, (hit,), gpe._scalars(plan, (4,))), 1024))
    assert 'rdx > stack(0,8)' in atoms
    assert 'rdx < stack(0,8)' in atoms
    assert 'none(c, fits(c, rdi, rdx))' in atoms
    assert 'obs[0] > 37' in atoms
    for operator in ('+', '-', '%', '&', '|', '^', '<<', '>>'):
        assert any(f' {operator} ' in atom for atom in atoms), operator
    for function in ('add_overflow', 'sub_overflow', 'mul_overflow'):
        assert any(function + '(' in atom for atom in atoms)
    for atom in atoms:
        compile_patch(statement(atom), plan)
    unavailable = replace(hit, observations=(0,), observation_status=(1,))
    guarded = [atom for atom in atoms if atom.startswith('valid(obs[0]) &&')]
    assert any(' + ' in atom for atom in guarded)
    assert all(predict(plan, statement(atom), [unavailable]).trap == 0 for atom in guarded)


def test_signed_scaled_counts_require_nonnegative_values_before_unsigned_conversion():
    plan, slots = allocation_slots()
    plan = replace(plan, signed_observations=1 << 2)
    slots = (*slots[:2], dict(slots[2], signed=True))
    atom = next(atom for atom in gpe._scaled_atoms(plan, slots)
                if atom.hypothesis == 'remaining-capacity' and atom.scale == 8)
    hits = [frame(plan, observations=(40, 40, value)) for value in (_U64, 5, 6)]
    assert predict(plan, statement(atom.expression), hits) == Prediction(4, 0, 3)
    assert 'obs[2] >= 0' in atom.expression and 'u64(obs[2])' in atom.expression


def test_host_slice_resumes_partial_atom_masks_without_refetching_samples(monkeypatch):
    plan = Plan()
    clock, deadline = [0.], [2.]
    consumed, evaluated = [], []
    evaluate = gpe.evaluate_program

    def samples():
        for value in (0, 1):
            consumed.append(value)
            yield 'target' if value == 0 else 'normal', frame(plan, registers={'rax': value})

    def timed(program, hit):
        evaluated.append((program, hit.regs[0]))
        clock[0] += .2
        return evaluate(program, hit)

    monkeypatch.setattr(gpe, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(gpe, 'evaluate_program', timed)
    iterator = proposals(plan, samples(), max_atoms=8, beam_width=2, deadline=lambda: deadline[0])
    output, pauses = [], 0
    while True:
        try:
            output.append(next(iterator))
        except gpe.ProposalPreparationTimeout:
            pauses += 1
            deadline[0] = clock[0] + 2.
        except StopIteration:
            break
    assert pauses and consumed == [0, 1]
    assert len(evaluated) == 16  # Exactly once per complete atom and sample.
    assert len(output) == len(set(output))
    assert statement('rax == 0') in output
