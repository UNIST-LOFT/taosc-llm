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
                            observation_widths=(width, width), max_atoms=256, beam_width=2))
    negative = statement(f'sext(obs[0],{width * 8}) < 0')
    assert negative in output and statement('obs[1] < 0') in output
    assert predict(plan, negative, [target, normal]) == Prediction(1, 0, 2)
    assert predict(plan, statement('obs[0] < 0'), [target, normal]) == Prediction(0, 0, 2)
    assert predict(plan, statement('obs[1] < 0'), [target, normal]) == Prediction(1, 0, 2)
    assert not any('sext(obs[1]' in guard or 'stack(' in guard for guard in output)


@pytest.mark.parametrize('count,widths', [(2, (4,)), (1, (4, 2)), (0, (4,))])
def test_widths_must_account_for_exactly_the_frozen_observations(count, widths):
    plan = Plan(observation_count=count)
    with pytest.raises(ValueError, match='observation_widths'):
        next(proposals(plan, [('target', frame(plan))], observation_widths=widths))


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
    assert "&&" in output[0]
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
    assert "||" in output[0]


@pytest.mark.parametrize('observation_widths', [(), (4,)])
def test_search_keeps_trapping_atom_for_safe_ordered_refinement(observation_widths):
    plan = Plan(observation_count=1)
    samples = [("target", frame(plan, observations=(0,))),
               ("normal", frame(plan, observation_status=(1,))),
               ("normal", frame(plan, observations=(7,)))]
    output = list(proposals(plan, samples, observation_widths=observation_widths,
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
def test_slow_sample_keeps_completed_atom_without_work_after_preparation_cutoff(
        monkeypatch, arrival, max_atoms):
    plan = Plan(observation_count=1)
    target = frame(plan, observations=(0,))
    normal = frame(plan, observations=(7,))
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
        output = list(proposals(plan, samples(), max_atoms=max_atoms, deadline=0.05))
    assert consumed == ["target", "normal", "late"]
    assert work_times and all(when < 0.025 for when in work_times)
    if arrival < 0.05:
        assert len(output) == 1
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


def test_small_budget_uses_observed_nonzero_boundary_before_large_enumeration():
    plan = Plan()
    hits = [frame(plan, registers={"rax": 37}), frame(plan, registers={"rax": 39})]
    output = list(proposals(plan, zip(("target", "normal"), hits),
                            max_atoms=32, beam_width=2))
    assert predict(plan, output[0], hits) == Prediction(1, 0, 2)
    assert statement("rax == 37") in output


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
                          (prediction.truth & 2).bit_count(),
                          (1 & ~prediction.truth).bit_count(),
                          (prediction.truth & 4).bit_count()))
    assert qualities == sorted(qualities)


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
