"""Epoch-local offline tools and Pi's opt-in GPE operation, without network."""
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from binradar.general_patch import Operand, Plan, compile_patch
from binradar.gpe_capture import Frame, decode_program, evaluate_program
from binradar.gpe_generation import Generation
from taosc_llm import bridge, gpe_model
from taosc_llm.gpe_model import ModelOperationCancelled, ModelOperationDeadline, ToolSession, propose


class Session:
    def __init__(self, plan=None, cases=None, frames=None, observation_slots=()):
        self.epoch_id = 'a' * 64
        self.scope_revision = 0
        self.generation = Generation('b' * 64, Path('/private/artifact'), plan or Plan(), 0,
                                     observation_slots=observation_slots)
        self.cases = tuple(cases or (SimpleNamespace(id='system:target', domain='system', scope='target', gap=None),
                                    SimpleNamespace(id='function:normal', domain='function', scope='normal', gap=None)))
        self.incumbent = None
        self.calls = []
        self.reads = []
        self.states = frames or {case.id: (Frame(self.generation.plan, regs=(0,) * 16),) for case in self.cases}
        self.rows = None

    def frames(self, case_id):
        self.reads.append(case_id)
        return self.states[case_id]

    def evaluate(self, statement, *, execute, origin='llm'):
        assert execute is False, 'model gained execution authority'
        self.calls.append((statement, execute))
        descriptor = compile_patch(statement, self.generation.plan)
        program = decode_program(descriptor, self.generation.plan)
        rows = self.rows
        if rows is None:
            rows = []
            for case in self.cases:
                branches = tuple(evaluate_program(program, frame) for frame in self.states[case.id])
                rows.append(SimpleNamespace(id=case.id, domain=case.domain, scope=case.scope,
                                            outcome=case.scope if 1 not in branches else None,
                                            hits=len(branches), fired=1 in branches, trapped=2 in branches, reason=None,
                                            regression=case.scope == 'normal' and 1 in branches))
        return SimpleNamespace(descriptor=descriptor, statement=statement, rows=tuple(rows),
                               rejected=any(row.trapped for row in rows),
                               summary=lambda: {'total': len(self.cases), 'domains': {
                                   domain: sum(case.domain == domain for case in self.cases)
                                   for domain in ('system', 'function')}})


def call(tools, name, **args):
    return tools.call_tool(name, {'context_id': tools.context_id, **args})


def final(tools, statement, evidence=(), **overrides):
    return json.dumps({'schema_version': 1, 'context_id': tools.context_id,
                       'decision': 'abstain' if statement is None else 'candidate',
                       'statement': statement, 'evidence_ids': list(evidence),
                       'assumptions': [], 'reason': 'Bounded offline evidence only.', **overrides})


def test_tools_keep_gpe_polarity_and_do_not_execute():
    session = Session()
    tools = ToolSession(session)
    false = call(tools, 'evaluate_gpe', statement='if (false) goto error_handling;')
    true = call(tools, 'evaluate_gpe', statement='if (true) goto error_handling;')
    assert false['feedback']['target_misses']['system']['count'] == 1
    assert false['feedback']['target_not_fired']['system']['count'] == 1
    assert true['feedback']['normal_fire']['function']['count'] == 1
    assert true['feedback']['regressions']['function']['count'] == 1
    assert session.calls == [('if (false) goto error_handling;', False), ('if (true) goto error_handling;', False)]
    assert session.reads == []


@pytest.mark.parametrize('statement', [
    'if (obs[0] == 0) goto error_handling;',
    'if (false && freed(mem[0])) goto error_handling;',
    'if (none(c, fits(c, rdi, 1))) goto error_handling;',
    'if (false && none(c, fits(c, r12, 8 * rdx))) goto error_handling;',
    'if (freed_range(rdi, 4)) goto error_handling;',
    'if (rax) goto error_handling;', 'rax == 0',
    'if (true) goto another_label;',
    'if (true) goto error_handling; system("x");',
    'if (' + '!' * 257 + 'true) goto error_handling;',
    'if (true) goto error_handling;' + ' ' * 4096,
])
def test_invalid_or_unfrozen_capabilities_never_reach_evaluation(statement):
    session = Session()
    result = call(ToolSession(session), 'evaluate_gpe', statement=statement)
    assert not result['ok']
    assert session.calls == []


@pytest.mark.parametrize('statement', [
    'if (rax == 0x200001000) goto error_handling;',
    'if ((rax + 0x200001000) == rbx) goto error_handling;',
    'if (rax < (0x100000800 * 2)) goto error_handling;',
    'if (i64(rax) == i64(0x200001000)) goto error_handling;',
    'if (rax < checked_add(0x200000000, 4096)) goto error_handling;',
    'if ((rax & 0x200001000) < 0x200001000) goto error_handling;',
    'if ((rax | 0x200001000) == 0x200001000) goto error_handling;',
    'if ((rax & 0x200001000) == 0x200002000) goto error_handling;',
    'if ((rax & 0x200001000) != (0x200001000 - 1)) goto error_handling;',
    'if (((rax + 0x200001000) & 0x200001000) == 0x200001000) goto error_handling;',
])
def test_nonportable_folded_address_cuts_are_rejected(statement):
    session = Session()
    tools = ToolSession(session)
    assert not call(tools, 'evaluate_gpe', statement=statement)['ok']
    assert session.calls == []
    with pytest.raises(ValueError):
        tools.validate_final(final(tools, statement))


@pytest.mark.parametrize('expression', [
    'rax == 0', 'rax < 65536', '(rax & 0x200001000) == 0',
    '(rax & 0x200001000) == 0x200001000', '(rax & 0x200001000) != 0x200001000',
    '0x200001000 == (0x200001000 & rax)', '0x200001000 != (0x200001000 & rax)',
    '(rax & (0x100000800 * 2)) == checked_add(0x200000000, 4096)',
    '(i64(rax) & i64(0x200001000)) == i64(0x200001000)',
    'rax * 4 < rbx', 'none(c, fits(c, rdi, rdx))',
    'freed_range(rdi, rdx)', 'valid(obs[0]) && obs[0] == 0',
    'valid(obs[0]) && obs[0] > rdx / 8',
    'valid(obs[0]) && obs[0] != 0 && (mul_overflow(8, obs[0]) || '
    'none(c, fits(c, r12, 8 * obs[0])))',
])
def test_masks_relations_and_declared_gpe_capabilities_are_not_address_cuts(expression):
    plan = Plan(projection=True, observation_count=1, ranges=(('rdi', 'rdx'),))
    session = Session(plan)
    session.states = {case.id: (Frame(plan, regs=(0,) * 16, observations=(0,),
                                     observation_status=(0,), projection=((0, 0),) * 256,
                                     life=(0,)),) for case in session.cases}
    statement = f'if ({expression}) goto error_handling;'
    tools = ToolSession(session)
    result = call(tools, 'evaluate_gpe', statement=statement)
    assert result['ok']
    assert tools.validate_final(final(tools, statement, [result['result_id']])) == statement


def test_checked_final_identity_is_ordered_but_not_whitespace_sensitive():
    tools = ToolSession(Session())
    statement = 'if (rax == 0 || rbx == 0) goto error_handling;'
    result = call(tools, 'evaluate_gpe', statement=statement)
    equivalent = ' if ((rax == 0) || (rbx == 0)) goto error_handling; '
    assert tools.validate_final(final(tools, equivalent, [result['result_id']])) == equivalent
    with pytest.raises(ValueError, match='checked ordered descriptor'):
        tools.validate_final(final(tools, 'if (rbx == 0 || rax == 0) goto error_handling;', [result['result_id']]))
    with pytest.raises(ValueError, match='checked ordered descriptor'):
        tools.validate_final(final(tools, statement))
    with pytest.raises(ValueError, match='unissued'):
        tools.validate_final(final(tools, statement, ['invented']))


@pytest.mark.parametrize('change', [
    {'schema_version': True}, {'unknown': 'x'}, {'decision': 'publish'},
    {'reason': ''}, {'assumptions': ['x' * 513]}, {'evidence_ids': ['r1', 'r1']},
    {'decision': 'abstain'},
])
def test_final_proposal_strict_schema(change):
    tools = ToolSession(Session())
    statement = 'if (false) goto error_handling;'
    result = call(tools, 'evaluate_gpe', statement=statement)
    with pytest.raises(ValueError):
        tools.validate_final(final(tools, statement, [result['result_id']], **change))


def test_abstention_and_foreign_context_citations():
    session = Session()
    first, second = ToolSession(session), ToolSession(session)
    assert first.validate_final(final(first, None)) is None
    result = call(first, 'evaluate_gpe', statement='if (false) goto error_handling;')
    other = call(second, 'evaluate_gpe', statement='if (false) goto error_handling;')
    assert other['result_id'] != result['result_id']
    assert not call(second, 'get_gpe_result', result_id=result['result_id'])['ok']
    with pytest.raises(ValueError):
        second.validate_final(final(first, None))
    first.close()
    assert call(first, 'get_gpe_context')['error']['code'] == 'stale_context'


@pytest.mark.parametrize('name,args', [
    ('get_gpe_context', {}), ('list_gpe_cases', {}),
    ('get_gpe_case', {'case_id': 'system:target'}),
    ('get_gpe_result', {'result_id': 'r1'}),
    ('evaluate_gpe', {'statement': 'if (false) goto error_handling;'}),
])
@pytest.mark.parametrize('return_to_original', [False, True])
def test_epoch_change_invalidates_entire_tool_session(name, args, return_to_original):
    session = Session()
    tools = ToolSession(session)
    session.epoch_id = 'c' * 64
    session.scope_revision += 1
    if return_to_original:
        session.epoch_id = tools.epoch_id
        session.scope_revision += 1
    assert call(tools, name, **args)['error']['code'] == 'stale_context'
    assert session.calls == [] and session.reads == []
    with pytest.raises(ValueError):
        tools.validate_final(final(tools, None))
    fresh = ToolSession(session)
    assert call(fresh, 'get_gpe_context')['ok']
    assert fresh.validate_final(final(fresh, None)) is None


@pytest.mark.parametrize('stale', [False, True])
def test_session_failure_is_not_an_invalid_statement(stale):
    session = Session()
    tools = ToolSession(session)
    def unavailable(*args, **kwargs):
        if stale:
            session.scope_revision += 1
        raise ValueError('private invalidated pool diagnostic')
    session.evaluate = unavailable
    assert call(tools, 'evaluate_gpe', statement='invalid')['error']['code'] == 'invalid_statement'
    response = call(tools, 'evaluate_gpe', statement='if (false) goto error_handling;')
    assert response['error']['code'] == ('stale_context' if stale else 'not_available')
    assert 'private' not in json.dumps(response) and not tools._results


@pytest.mark.parametrize('return_to_original', [False, True])
def test_epoch_change_during_evaluation_cannot_issue_result(return_to_original):
    session = Session()
    evaluate = session.evaluate

    def advance(statement, *, execute, origin='llm'):
        report = evaluate(statement, execute=execute, origin=origin)
        session.epoch_id = 'c' * 64
        session.scope_revision += 1
        if return_to_original:
            session.epoch_id = tools.epoch_id
            session.scope_revision += 1
        return report

    session.evaluate = advance
    tools = ToolSession(session)
    assert call(tools, 'evaluate_gpe', statement='if (false) goto error_handling;')['error']['code'] == 'stale_context'
    assert tools._results == {} and tools._evidence == set()


def test_trap_rejection_survives_later_unavailable_report():
    session = Session()
    tools = ToolSession(session)
    statement = 'if (rax / 0 == 0) goto error_handling;'
    trapped = call(tools, 'evaluate_gpe', statement=statement)
    assert trapped['known_trap_rejected']
    session.rows = tuple(SimpleNamespace(id=case.id, domain=case.domain, scope=case.scope,
                                        outcome=None, hits=None, fired=False, trapped=False, reason='/private/error',
                                        regression=None) for case in session.cases)
    later = call(tools, 'evaluate_gpe', statement=statement)
    assert later['known_trap_rejected']
    assert call(tools, 'get_gpe_result', result_id=trapped['result_id'])['known_trap_rejected']
    with pytest.raises(ValueError, match='trap'):
        tools.validate_final(final(tools, statement, [later['result_id']]))
    safe = 'if (rax != 0 && rbx / rax == 0) goto error_handling;'
    session.rows = None
    result = call(tools, 'evaluate_gpe', statement=safe)
    assert tools.validate_final(final(tools, safe, [result['result_id']])) == safe


def test_feedback_separates_domains_gaps_other_crashes_and_private_reasons():
    session = Session()
    session.rows = (SimpleNamespace(id='system:target', domain='system', scope='target', outcome='other-crash',
                                    hits=1, fired=True, trapped=False, reason=None, regression=False),
                    SimpleNamespace(id='function:normal', domain='function', scope='normal', outcome=None,
                                    hits=None, fired=False, trapped=False, reason='/private/credential-fd failed', regression=None))
    tools = ToolSession(session)
    result = call(tools, 'evaluate_gpe', statement='if (true) goto error_handling;')
    assert result['feedback']['other_crashes']['system']['count'] == 1
    assert result['feedback']['target_misses']['system']['count'] == 0
    assert result['feedback']['gaps']['function']['count'] == 1
    assert result['feedback']['normal_fire']['function']['count'] == 0
    assert '/private' not in json.dumps(result) and 'credential-fd' not in json.dumps(result)
    assert '/private/artifact' not in tools.initial_prompt()


def test_failure_feedback_counts_all_cases_but_bounds_witnesses():
    cases = tuple(SimpleNamespace(id=f'system:{i}', domain='system', scope='target', gap=None) for i in range(20))
    tools = ToolSession(Session(cases=cases))
    result = call(tools, 'evaluate_gpe', statement='if (false) goto error_handling;')
    group = result['feedback']['target_misses']['system']
    assert group['count'] == 20
    assert [row['case_id'] for row in group['examples']] == ['system:0', 'system:1', 'system:2']
    with pytest.raises(ValueError, match='unissued'):
        tools.validate_final(final(tools, None, ['system:19']))


def test_case_pages_bound_reads_and_scope_cursors():
    cases = tuple(SimpleNamespace(id=f'system:{i}', domain='system', scope='target', gap=None) for i in range(130))
    session = Session(cases=cases)
    tools = ToolSession(session)
    first = call(tools, 'list_gpe_cases', domain='system')
    second = call(tools, 'list_gpe_cases', domain='system', cursor=first['next_cursor'])
    assert [row['case_id'] for row in first['cases']] == [f'system:{i}' for i in range(64)]
    assert [row['case_id'] for row in second['cases']] == [f'system:{i}' for i in range(64, 128)]
    assert session.reads == []
    assert call(tools, 'list_gpe_cases', domain='function', cursor=first['next_cursor'])['error']['code'] == 'invalid_cursor'
    assert call(ToolSession(session), 'list_gpe_cases', domain='system', cursor=first['next_cursor'])['error']['code'] == 'invalid_cursor'


@pytest.mark.parametrize('name,args', [
    ('get_gpe_context', {}), ('list_gpe_cases', {}),
    ('get_gpe_case', {'case_id': 'system:0'}),
    ('evaluate_gpe', {'statement': 'if (false) goto error_handling;'}),
])
@pytest.mark.parametrize('stop', ['timeout', 'scope_change'])
def test_failed_final_operation_check_issues_no_handles(name, args, stop):
    cases = tuple(SimpleNamespace(id=f'system:{i}', domain='system', scope='target', gap=None) for i in range(65))
    session = Session(cases=cases)
    session.states['system:0'] *= 4
    if name == 'get_gpe_context':
        session.incumbent = session.evaluate('if (false) goto error_handling;', execute=False)
    tools = ToolSession(session)
    checks = 0

    def operation_check():
        nonlocal checks
        checks += 1
        if checks == 2:
            if stop == 'timeout':
                raise TimeoutError('operation expired')
            session.scope_revision += 1

    result = tools.call_tool(name, {'context_id': tools.context_id, **args}, operation_check=operation_check)
    assert result['error']['code'] == ('not_available' if stop == 'timeout' else 'stale_context')
    assert tools._evidence == set() and tools._checked == {}
    assert tools._states == {} and tools._cursors == {} and tools._results == {}
    if stop == 'timeout':
        with pytest.raises(ValueError, match='unissued'):
            tools.validate_final(final(tools, None, ['system:0']))
        if session.incumbent is not None:
            result_id = tools.projection['incumbent']['result']['result_id']
            assert call(tools, 'get_gpe_result', result_id=result_id)['error']['code'] == 'out_of_scope'
        assert call(tools, name, **args)['ok']
        assert tools.validate_final(final(tools, None, ['system:0'])) is None


@pytest.mark.parametrize('error', [OSError, TimeoutError, ValueError, IndexError])
def test_failed_frame_retrieval_does_not_authorize_case_citation(error):
    session = Session()

    def unavailable(case_id):
        raise error('/private/capture')

    session.frames = unavailable
    tools = ToolSession(session)
    result = call(tools, 'get_gpe_case', case_id='system:target')
    assert result['error']['code'] == 'not_available'
    assert '/private' not in json.dumps(result)
    with pytest.raises(ValueError, match='unissued'):
        tools.validate_final(final(tools, None, ['system:target']))


def test_failed_later_frame_discards_earlier_state_and_cursor_handles():
    class UnavailableFrame:
        @property
        def regs(self):
            raise ValueError('missing registers')

    session = Session()
    frame = session.states['system:target'][0]
    session.states['system:target'] = (frame, UnavailableFrame(), frame, frame)
    tools = ToolSession(session)
    assert call(tools, 'get_gpe_case', case_id='system:target')['error']['code'] == 'not_available'
    assert tools._states == {} and tools._cursors == {} and tools._evidence == set()
    with pytest.raises(ValueError, match='unissued'):
        tools.validate_final(final(tools, None, ['system:target']))


@pytest.mark.parametrize('source', ['foreign', 'wrong_query', 'unknown'])
@pytest.mark.parametrize('gap', [False, True])
def test_invalid_case_cursor_rejects_before_reading_frames(source, gap):
    cases = tuple(SimpleNamespace(id=f'system:{i}', domain='system', scope='target', gap=None) for i in range(65))
    session = Session(cases=cases)
    session.states['system:0'] *= 4
    tools = ToolSession(session)
    if source == 'foreign':
        cursor = call(ToolSession(session), 'get_gpe_case', case_id='system:0')['next_cursor']
    elif source == 'wrong_query':
        cursor = call(tools, 'list_gpe_cases')['next_cursor']
    else:
        cursor = 'unissued'
    session.reads.clear()
    if gap:
        cases[0].gap = 'unavailable'
    result = call(tools, 'get_gpe_case', case_id='system:0', cursor=cursor)
    assert result['error']['code'] == 'invalid_cursor'
    assert session.reads == []


def test_neutral_state_detail_bounds_preserve_projection_zeros_and_exact_bits():
    plan = Plan(stack_size=1024, projection=True, memory_count=1,
                operands=(Operand('reg', 8),), observation_count=1)
    session = Session(plan)
    frame = Frame(plan, regs=(_MASK := (1 << 64) - 1,) * 16,
                  mem=((_MASK, 1, 1),), operands=(_MASK,), status=(0,),
                  observations=(0,), observation_status=(3,), stack=bytes(range(256)) * 4,
                  projection=((0, 0),) * 255 + ((1, 8),))
    session.states = {case.id: (frame,) * 5 for case in session.cases}
    tools = ToolSession(session)
    page = call(tools, 'get_gpe_case', case_id='system:target')
    assert len(page['states']) == 3 and page['total'] == 5
    state = page['states'][0]
    assert state['registers']['rax'] == str(_MASK)
    assert state['observations'][0] == {'value': '0', 'status': 3}
    assert 'stack_hex' not in state and 'clamps' not in state
    next_page = call(tools, 'get_gpe_case', case_id='system:target', cursor=page['next_cursor'])
    assert [row['hit_index'] for row in next_page['states']] == [3, 4]
    stack = call(tools, 'get_gpe_case', case_id='system:target', state_id=state['state_id'], stack_offset=256)
    assert stack['stack_hex'] == bytes(range(256)).hex() and stack['next_stack_offset'] == 512
    clamps = call(tools, 'get_gpe_case', case_id='system:target', state_id=state['state_id'], clamp_index=240)
    assert clamps['clamps'][0] == {'index': 240, 'begin': '0', 'end': '0'}
    assert clamps['clamps'][-1] == {'index': 255, 'begin': '1', 'end': '8'}
    assert len(clamps['clamps']) == 16 and 'stack_hex' not in clamps
    wrong = call(tools, 'get_gpe_case', case_id='function:normal', state_id=state['state_id'])
    assert wrong['error']['code'] == 'out_of_scope'
    both = call(tools, 'get_gpe_case', case_id='system:target', state_id=state['state_id'], stack_offset=0, clamp_index=0)
    assert both['error']['code'] == 'invalid_arguments'


def test_stack_observation_recipes_are_context_only_without_raw_stack_authority():
    slots = (
        {'id': 0, 'kind': 'deref_chain', 'root': {'kind': 'reg', 'reg': 'rsp'},
         'offsets': [4092], 'width': 4, 'signed': False},
        {'id': 1, 'kind': 'deref_chain', 'root': {'kind': 'reg', 'reg': 'rsp'},
         'offsets': [65], 'width': 1, 'signed': True},
        {'id': 2, 'kind': 'deref_chain', 'root': {'kind': 'stack', 'offset': 64},
         'offsets': [0], 'width': 8, 'signed': False},
        {'id': 3, 'kind': 'deref_chain', 'root': {'kind': 'reg', 'reg': 'rdi'},
         'offsets': [4092], 'width': 4, 'signed': False},
    )
    plan = Plan(observation_count=4, signed_observations=2, projection=True)
    session = Session(plan, observation_slots=slots)
    hit = Frame(plan, observations=(1 << 31, (1 << 64) - 1, 0, 0),
                observation_status=(0, 0, 2, 0), stack=b'', projection=((0, 0),) * 256)
    session.states = {case.id: (hit,) for case in session.cases}
    tools = ToolSession(session)
    context = json.loads(tools.initial_prompt())
    assert context['frozen_plan']['stack_size'] == 0
    assert context['observation_slots'] == list(slots)
    assert call(tools, 'get_gpe_context')['context']['observation_slots'] == list(slots)
    page = call(tools, 'get_gpe_case', case_id='system:target')
    state = page['states'][0]
    assert state['observations'] == [
        {'value': '2147483648', 'status': 0}, {'value': '-1', 'status': 0},
        {'value': '0', 'status': 2}, {'value': '0', 'status': 0}]
    assert 'observation_slots' not in state and 'stack_hex' not in state
    for args in ({}, {'stack_offset': 0}, {'stack_offset': 65}, {'stack_offset': 4092}):
        denied = call(tools, 'get_gpe_case', case_id='system:target', state_id=state['state_id'], **args)
        assert denied['error']['code'] == 'not_available' and 'stack_hex' not in denied
    clamps = call(tools, 'get_gpe_case', case_id='system:target', state_id=state['state_id'], clamp_index=0)
    assert clamps['ok'] and clamps['clamps'][0] == {'index': 0, 'begin': '0', 'end': '0'}
    foreign = call(tools, 'get_gpe_case', case_id='function:normal', state_id=state['state_id'], stack_offset=0)
    assert foreign['error']['code'] == 'out_of_scope'
    assert call(tools, 'evaluate_gpe', statement='if (false && stack(4092,4) == 0) goto error_handling;')['error']['code'] == 'invalid_statement'
    assert session.calls == []
    guard = 'if (valid(obs[0]) && sext(obs[0],32) < 0 && obs[1] < 0) goto error_handling;'
    result = call(tools, 'evaluate_gpe', statement=guard)
    assert result['ok'] and tools.validate_final(final(tools, guard, [result['result_id']])) == guard
    session.scope_revision += 1
    assert call(tools, 'get_gpe_case', case_id='system:target', state_id=state['state_id'])['error']['code'] == 'stale_context'


def test_frozen_plan_preserves_high_signedness_bits_and_immediates_as_strings():
    mask = (1 << 63) | 1
    immediate = (1 << 64) - 1
    plan = Plan(observation_count=64, signed_observations=mask,
                operands=(Operand('imm', 8, value=immediate),))
    session = Session(plan)
    values = ((1 << 64) - 1,) * 64
    session.states['system:target'] = (Frame(plan, observations=values, observation_status=(0,) * 64),)
    tools = ToolSession(session)
    for context in (json.loads(tools.initial_prompt()), call(tools, 'get_gpe_context')['context']):
        frozen = context['frozen_plan']
        assert context['observation_slots'] == []
        assert frozen['signed_observations'] == str(mask)
        assert frozen['operands'][0]['value'] == str(immediate)
        assert (int(frozen['signed_observations']) & 1) == 1
        assert (int(frozen['signed_observations']) >> 63) == 1
    observations = call(tools, 'get_gpe_case', case_id='system:target')['states'][0]['observations']
    assert observations[0]['value'] == '-1' and observations[63]['value'] == '-1'
    assert observations[1]['value'] == str(immediate)


def test_signed_observation_display_keeps_exact_plan_type():
    plan = Plan(observation_count=2, signed_observations=1)
    session = Session(plan)
    session.states['system:target'] = (Frame(plan, observations=((1 << 64) - 1,) * 2,
                                            observation_status=(0, 0)),)
    page = call(ToolSession(session), 'get_gpe_case', case_id='system:target')
    assert page['states'][0]['observations'] == [
        {'value': '-1', 'status': 0}, {'value': '18446744073709551615', 'status': 0}]


def test_case_gap_is_not_zero_hits_or_private_text():
    cases = (SimpleNamespace(id='system:gap', domain='system', scope='target', gap='/private/capture failed'),)
    session = Session(cases=cases)
    tools = ToolSession(session)
    gap = call(tools, 'get_gpe_case', case_id='system:gap')
    assert gap['available'] is False and 'zero_hits' not in gap
    assert '/private' not in json.dumps(gap) and session.reads == []
    cases[0].gap = None
    session.states[cases[0].id] = ()
    empty = call(tools, 'get_gpe_case', case_id='system:gap')
    assert empty['available'] and empty['zero_hits']


@pytest.mark.parametrize('name,args', [
    ('test_candidate', {'statement': 'if (true) goto error_handling;'}),
    ('get_gpe_context', {'path': '/private/secret'}),
    ('evaluate_gpe', {'statement': 'if (true) goto error_handling;', 'execute': True}),
    ('list_gpe_cases', {'domain': 'all'}),
    ('get_gpe_case', {'case_id': 'system:target', 'stack_offset': True}),
])
def test_no_extra_execution_path_or_schema_authority(name, args):
    session = Session()
    assert not call(ToolSession(session), name, **args)['ok']
    assert session.calls == [] and session.reads == []


def test_expired_proposal_does_not_load_credentials_or_start_pi(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('expired proposal started provider work')

    monkeypatch.setattr(gpe_model, 'load_provider', forbidden)
    monkeypatch.setattr(bridge, 'adapter_command', forbidden)
    with pytest.raises(ModelOperationDeadline):
        propose(Session(), tmp_path / 'absent.env', tmp_path, deadline=time.monotonic() - 1)


@pytest.mark.parametrize('outcome,finished,error', [
    ('timeout', 110.0, ModelOperationDeadline), ('timeout', 109.0, bridge.AdapterError),
    ('host_evaluation_timeout', 110.0, ModelOperationDeadline),
    ('host_evaluation_timeout', 109.0, ModelOperationDeadline),
    ('transport_timeout', 110.0, ModelOperationDeadline), ('transport_timeout', 109.0, gpe_model.ModelOperationFailed),
    ('provider_error', 110.0, bridge.AdapterError), ('provider_error', 109.0, bridge.AdapterError),
    ('adapter_exception', 110.0, bridge.AdapterError),
    ('complete', 110.0, ModelOperationDeadline), ('complete', 109.0, None),
    ('validation_expired', 109.0, ModelOperationDeadline), ('abstain', 109.0, None),
])
def test_proposal_deadline_does_not_hide_unrelated_adapter_errors(tmp_path, monkeypatch, outcome, finished, error):
    clock = [100.0]
    monkeypatch.setattr(gpe_model.time, 'monotonic', lambda: clock[0])
    provider = SimpleNamespace(max_tool_calls=8, max_turns=4, context_window=4096, max_tokens=256)
    monkeypatch.setattr(gpe_model, 'load_provider', lambda path: provider)
    monkeypatch.setattr(bridge, 'adapter_command', lambda: ['offline'])
    contexts = []
    statement = 'if (false) goto error_handling;'
    previous_deadline = bridge._SYNTHESIS_DEADLINE.get()

    async def adapter(tools, *args, **kwargs):
        contexts.append(tools)
        assert bridge._SYNTHESIS_DEADLINE.get() == 110.0
        clock[0] = finished
        if outcome == 'transport_timeout':
            raise TimeoutError('transport timed out')
        if outcome == 'adapter_exception':
            raise bridge.AdapterError('invalid adapter envelope')
        if outcome == 'abstain':
            return {'type': 'turn_complete', 'final_text': final(tools, None)}
        if outcome in ('complete', 'validation_expired'):
            if finished >= 110.0:
                return {'type': 'turn_complete', 'final_text': 'late malformed response'}
            checked = call(tools, 'evaluate_gpe', statement=statement)
            return {'type': 'turn_complete', 'final_text': final(tools, statement, [checked['result_id']])}
        return {'type': 'turn_failed', 'error_code': outcome}

    monkeypatch.setattr(bridge, 'run_adapter', adapter)
    if outcome == 'validation_expired':
        validate = ToolSession.validate_final

        def expire(tools, text):
            result = validate(tools, text)
            clock[0] = 110.0
            return result

        monkeypatch.setattr(ToolSession, 'validate_final', expire)
    if error is not None:
        with pytest.raises(error):
            propose(Session(), tmp_path / 'provider.env', tmp_path, deadline=110.0)
    else:
        expected = statement if outcome == 'complete' and finished < 110.0 else None
        assert propose(Session(), tmp_path / 'provider.env', tmp_path, deadline=110.0) == expected
    assert bridge._SYNTHESIS_DEADLINE.get() == previous_deadline
    assert len(contexts) == 1 and contexts[0]._closed


def test_provider_setup_cannot_start_pi_after_absolute_deadline(tmp_path, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(gpe_model.time, 'monotonic', lambda: clock[0])

    def load(path):
        clock[0] = 110.0
        return SimpleNamespace(max_tool_calls=8)

    def forbidden():
        pytest.fail('provider setup exhausted the host deadline')

    monkeypatch.setattr(gpe_model, 'load_provider', load)
    monkeypatch.setattr(bridge, 'adapter_command', forbidden)
    with pytest.raises(ModelOperationDeadline):
        propose(Session(), tmp_path / 'provider.env', tmp_path, deadline=110.0)


def test_host_cancellation_drains_model_before_returning(tmp_path, monkeypatch):
    import asyncio
    provider = SimpleNamespace(max_tool_calls=8, max_turns=4, context_window=4096, max_tokens=256)
    monkeypatch.setattr(gpe_model, 'load_provider', lambda path: provider)
    monkeypatch.setattr(bridge, 'adapter_command', lambda: ['offline'])
    state = {'cancel': False, 'drained': False}
    contexts = []

    async def adapter(tools, *args, **kwargs):
        contexts.append(tools)
        state['cancel'] = True
        try:
            await asyncio.Event().wait()
        finally:
            state['drained'] = True

    monkeypatch.setattr(bridge, 'run_adapter', adapter)
    with pytest.raises(ModelOperationCancelled):
        propose(Session(), tmp_path / 'provider.env', tmp_path,
                deadline=time.monotonic() + 3600, cancelled=lambda: state['cancel'])
    assert state['drained'] and contexts[0]._closed


@pytest.mark.parametrize('code', ['provider_authentication_failed', 'provider_rate_limited',
                                  'provider_capability_rejected', 'adapter_error'])
def test_expected_provider_failure_preserves_code_without_host_retry(tmp_path, monkeypatch, code):
    monkeypatch.setattr(gpe_model, 'load_provider', lambda path: SimpleNamespace(
        max_tool_calls=8, max_turns=4, context_window=4096, max_tokens=256))
    monkeypatch.setattr(bridge, 'adapter_command', lambda: ['offline'])
    calls = []
    async def adapter(*args, **kwargs):
        calls.append(True)
        return {'type': 'turn_failed', 'error_code': code, 'request_count': 1}
    monkeypatch.setattr(bridge, 'run_adapter', adapter)
    with pytest.raises(gpe_model.ModelOperationFailed) as raised:
        propose(Session(), tmp_path / 'provider.env', tmp_path, deadline=time.monotonic() + 3)
    assert raised.value.code == code and raised.value.retryable is False
    assert len(calls) == 1


def test_offline_divergence_exposes_prediction_not_actual_success():
    session = Session()
    session.rows = tuple(SimpleNamespace(id=case.id, domain=case.domain, scope=case.scope,
        outcome=None, hits=None, fired=False, trapped=False, reason='offline-divergence', regression=None,
        predicted_fired=True, predicted_trapped=True, predicted_hits=2, divergence_index=0,
        prediction_reason='branch-divergence') for case in session.cases)
    tools = ToolSession(session)
    result = call(tools, 'evaluate_gpe', statement='if (true) goto error_handling;')
    assert not result['known_trap_rejected']
    assert result['feedback']['normal_fire']['function']['count'] == 0
    assert result['feedback']['regressions']['function']['count'] == 0
    assert result['predictions']['normal_fire']['function']['count'] == 1
    assert result['predictions']['target_fire']['system']['count'] == 1
    witness = result['predictions']['traps']['function']['examples'][0]
    assert witness['predicted_trapped'] is True and witness['divergence_index'] == 0
    assert witness['prediction_reason'] == 'branch-divergence'
    assert all(witness[key] is None for key in ('actual_fired', 'actual_hits', 'actual_trapped',
                                               'actual_outcome', 'actual_regression'))
    assert call(tools, 'get_gpe_result', result_id=result['result_id'])['predictions'] == result['predictions']
    assert session.calls == [('if (true) goto error_handling;', False)]


def test_report_prediction_summary_preserves_unknown_actual_activity():
    from dataclasses import replace
    from taosc_llm.incremental.model import Candidate, Report, Row
    row = Row('normal', 'system', 'normal', None, None, False, False, None, 'offline-divergence',
              predicted_fired=True, predicted_trapped=True, predicted_hits=2, divergence_index=0,
              prediction_reason='branch-divergence')
    candidate = Candidate('candidate', 'if (true) goto error_handling;', b'guard', 'llm')
    report = Report(candidate, 'generation', 'context', 'epoch', 'scope', 'evaluation', 'offline',
                    (row,), (), False, None, {}, {})
    system = report.summary()['domains']['system']
    assert system['unknown_activity'] == 1 and system['known_activity'] == 0
    assert system['unknown_outcomes'] == 1 and system['comparable'] == 0
    assert system['normal_fires'] == 0 and system['traps'] == 0
    assert system['predictions']['normal_fires'] == 1 and system['predictions']['traps'] == 1
    assert system['predictions']['divergent'] == 1
    legacy = replace(report, rows=(replace(row, predicted_fired=None, predicted_trapped=None),))
    assert legacy.summary()['domains']['system']['predictions']['unknown_firing'] == 1


def test_case_tail_and_hit_index_select_neutral_hits_with_bound_cursors():
    session = Session()
    session.states['system:target'] = tuple(Frame(session.generation.plan, regs=(i,) + (0,) * 15)
                                           for i in range(10))
    tools = ToolSession(session)
    tail = call(tools, 'get_gpe_case', case_id='system:target', tail=True)
    assert [state['hit_index'] for state in tail['states']] == [7, 8, 9]
    first = call(tools, 'get_gpe_case', case_id='system:target', hit_index=4)
    assert [state['registers']['rax'] for state in first['states']] == ['4', '5', '6']
    explicit = call(tools, 'get_gpe_case', case_id='system:target', hit_index=4, tail=False)
    assert [state['hit_index'] for state in explicit['states']] == [4, 5, 6]
    next_page = call(tools, 'get_gpe_case', case_id='system:target', hit_index=4, cursor=first['next_cursor'])
    assert [state['hit_index'] for state in next_page['states']] == [7, 8, 9]
    assert call(tools, 'get_gpe_case', case_id='system:target', cursor=first['next_cursor'])['error']['code'] == 'invalid_cursor'
    for selectors in ({'hit_index': 10}, {'hit_index': -1}, {'hit_index': True},
                      {'hit_index': 0, 'tail': True}, {'tail': True, 'state_id': tail['states'][0]['state_id']}):
        assert call(tools, 'get_gpe_case', case_id='system:target', **selectors)['error']['code'] == 'invalid_arguments'
    session.scope_revision += 1
    assert call(tools, 'get_gpe_case', case_id='system:target', tail=True)['error']['code'] == 'stale_context'


_PRELOAD = r'''
import {deepStrictEqual} from 'node:assert/strict';
let count = 0;
globalThis.fetch = async (input, init) => {
  const body = JSON.parse(init.body);
  if (String(input) !== 'https://example.invalid/v1/chat/completions') throw Error('unexpected URL');
  if (body.model !== 'offline-gpe-model') throw Error('wrong model');
  const names = body.tools.map(t => t.function.name).sort();
  deepStrictEqual(names, ['evaluate_gpe','get_gpe_analysis','get_gpe_case','get_gpe_context','get_gpe_result','list_gpe_cases']);
  const texts = body.messages.flatMap(m => typeof m.content === 'string' ? [m.content] :
    (m.content ?? []).map(p => p.text ?? ''));
  const initial = JSON.parse(texts.find(t => t.startsWith('{"context_id":')).split('\nHost client budgets:')[0]);
  const context = initial.context_id;
  const exactPlan = plan => {
    deepStrictEqual(plan.signed_observations, '9223372036854775809');
    deepStrictEqual(BigInt(plan.signed_observations) & 1n, 1n);
    deepStrictEqual(BigInt(plan.signed_observations) >> 63n, 1n);
    deepStrictEqual(plan.operands[0].value, '18446744073709551615');
  };
  exactPlan(initial.frozen_plan);
  const statement = 'if ((rax & 0x200001000) == 0x200001000) goto error_handling;';
  let delta, finish;
  if (++count === 1) {
    delta = {role:'assistant',tool_calls:[{index:0,id:'gpe-context',type:'function',
      function:{name:'get_gpe_context',arguments:JSON.stringify({context_id:context})}}]};
    finish = 'tool_calls';
  } else {
    const message = body.messages.filter(m => m.role === 'tool').at(-1);
    const result = JSON.parse(typeof message.content === 'string' ? message.content : message.content[0].text);
    if (!result.ok || result.context_id !== context) throw Error('invalid offline result');
    if (count === 2) {
      exactPlan(result.context.frozen_plan);
      delta = {role:'assistant',tool_calls:[{index:0,id:'gpe-check',type:'function',
        function:{name:'evaluate_gpe',arguments:JSON.stringify({context_id:context,statement})}}]};
      finish = 'tool_calls';
    } else {
      if (count !== 3) throw Error('unexpected retry or inherited context');
      delta = {role:'assistant',content:JSON.stringify({schema_version:1,context_id:context,decision:'candidate',
        statement,evidence_ids:[result.result_id],assumptions:[],reason:'Offline fixture, not repair proof.'})};
      finish = 'stop';
    }
  }
  const chunk = (delta, reason=null) => 'data: '+JSON.stringify({id:'offline',object:'chat.completion.chunk',
    created:1,model:body.model,choices:[{index:0,delta,finish_reason:reason}],
    ...(reason ? {usage:{prompt_tokens:20,completion_tokens:10,total_tokens:30}} : {})})+'\n\n';
  return new Response(chunk(delta)+chunk({},finish)+'data: [DONE]\n\n',
    {headers:{'content-type':'text/event-stream'}});
};
'''


def test_actual_pi_gpe_operation_is_offline_and_fresh_each_call(tmp_path, monkeypatch):
    root = os.environ.get('TAOSC_LLM_PI_SDK_ROOT')
    if not root:
        pytest.skip('set TAOSC_LLM_PI_SDK_ROOT for offline pinned-SDK integration')
    preload = tmp_path / 'provider.mjs'
    preload.write_text(_PRELOAD)
    command = bridge.adapter_command(Path(root))
    command[1:1] = ['--import', str(preload)]
    monkeypatch.setattr(bridge, 'adapter_command', lambda: command)
    provider = tmp_path / 'provider.env'
    provider.write_text('OPENAI_API_KEY=offline-gpe-credential\nOPENAI_BASE_URL=https://example.invalid/v1\n'
                        'OPENAI_MODEL=offline-gpe-model\nTAOSC_LLM_PROFILE=openai-compatible\n'
                        'TAOSC_LLM_TIMEOUT_SECONDS=30\nTAOSC_LLM_MAX_TURNS=4\nTAOSC_LLM_MAX_TOOL_CALLS=4\n')
    session = Session(Plan(observation_count=64, signed_observations=(1 << 63) | 1,
                           operands=(Operand('imm', 8, value=(1 << 64) - 1),)))
    statement = 'if ((rax & 0x200001000) == 0x200001000) goto error_handling;'
    contexts = []
    for index in range(2):
        directory = tmp_path / f'operation-{index}'
        directory.mkdir(mode=0o700)
        assert propose(session, provider, directory, deadline=time.monotonic() + 45) == statement
        journal = (directory / 'operation.jsonl').read_text()
        assert 'offline-gpe-credential' not in journal
        frames = [json.loads(line)['frame'] for line in journal.splitlines()]
        start = frames[0]
        contexts.append(start['context_id'])
        assert start['operation'] == 'gpe/1'
        assert start['synthesis_remaining_ms'] <= 45000
        terminal = frames[-1]
        assert set(terminal['active_tools']) == {tool['name'] for tool in gpe_model.tool_definitions()}
        assert terminal['request_count'] == 3 and terminal['remote_settled']
        assert (directory / 'operation.pi.jsonl').exists()
    assert contexts[0] != contexts[1]
    assert session.calls == [(statement, False)] * 2
