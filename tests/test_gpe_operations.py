"""Bounded provider/static-context parity fixtures; no network or target execution."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from binradar.gpe_generation import Generation
from taosc_llm import bridge, gpe_model
from taosc_llm.gpe_context import FrozenContext
from taosc_llm.gpe_model import ModelOperationCancelled, ToolSession, propose
from taosc_llm.llm_slots import LlmSlots
from test_context_tools import make_dataset
from test_gpe_model import Session, call, final
from test_gpe_session import worlds, offer, statement


@pytest.fixture
def provider(monkeypatch):
    config = SimpleNamespace(max_tool_calls=16, max_turns=4, context_window=8192, max_tokens=1024)
    monkeypatch.setattr(gpe_model, 'load_provider', lambda path: config)
    monkeypatch.setattr(bridge, 'adapter_command', lambda: ['offline'])
    return config


def test_frozen_procedures_are_deduplicated_bounded_and_scope_checked(tmp_path):
    dataset = make_dataset(tmp_path / 'dataset')
    session = Session()
    generation = Generation(session.generation.generation_id, session.generation.artifact,
        session.generation.plan, dataset.manifest['patch']['destination'], manifest={
            'run': {'identity': {'original_sha256': dataset.manifest['artifacts']['fixture.orig']['sha256']}},
            'site': {'address': 4096}})
    session.generation = generation
    session._static_context = FrozenContext(dataset.root, generation, dataset.manifest['analysis'])
    tools = ToolSession(session)
    projection = json.loads(tools.initial_prompt())
    assert projection['analysis']['same_procedure']
    assert len(projection['analysis']['procedures']) == 1
    identity = projection['analysis']['procedures'][0]['procedure_id']
    first = call(tools, 'get_gpe_analysis', procedure_id=identity, view='decompilation')
    assert first['ok'] and len(first['text'].encode()) <= 8192
    assert first['truncated'] and first['next_cursor']
    second = call(tools, 'get_gpe_analysis', procedure_id=identity, view='decompilation', cursor=first['next_cursor'])
    assert second['ok'] and second['range']['start'] == first['range']['end']
    assert not call(tools, 'get_gpe_analysis', procedure_id=identity, view='instructions', cursor=first['next_cursor'])['ok']
    assert not call(tools, 'get_gpe_analysis', procedure_id='/private/unknown', view='instructions')['ok']
    assert '/private' not in json.dumps(first)
    assert tools.validate_final(final(tools, None, [first['evidence_id']])) is None
    session.scope_revision += 1
    assert call(tools, 'get_gpe_analysis', procedure_id=identity, view='decompilation')['error']['code'] == 'stale_context'


def test_gpe_function_facets_and_exact_instruction_windows(tmp_path):
    dataset = make_dataset(tmp_path / 'dataset')
    session = Session()
    session.generation = Generation(session.generation.generation_id, session.generation.artifact,
        session.generation.plan, 4097, manifest={
            'run': {'identity': {'original_sha256': dataset.manifest['artifacts']['fixture.orig']['sha256']}},
            'site': {'address': 4096}})
    context = FrozenContext(dataset.root, session.generation, dataset.manifest['analysis'])
    procedure = context.procedures['procedure:0x1000']
    procedure['views']['function'] = {'reason': None, 'complete': True, 'limitations': [],
        'value': {'callers': [{'name': 'parent'}], 'callees': [{'name': 'cleanup'}],
                  'referenced_strings': [{'text': 'invalid value'}],
                  'basic_blocks': [{'start': '0x1000', 'end': '0x1010', 'successors': ['0x1010']},
                                   {'start': '0x1010', 'end': '0x1020', 'successors': []}]}}
    session._static_context = context
    tools = ToolSession(session)
    for facet, field, value in (('callers', 'name', 'parent'), ('callees', 'name', 'cleanup'),
                                ('strings', 'text', 'invalid value')):
        result = call(tools, 'get_gpe_analysis', procedure_id='procedure:0x1000', view='function', facet=facet)
        assert result['ok'] and result['records'][0][field] == value
        assert tools.validate_final(final(tools, None, [result['evidence_id']])) is None
    cfg = call(tools, 'get_gpe_analysis', procedure_id='procedure:0x1000', view='function', facet='cfg', address='0x1002')
    assert cfg['records'][0] == {'relation': 'block', 'start': '0x1000', 'end': '0x1010'}
    window = call(tools, 'get_gpe_analysis', procedure_id='procedure:0x1000', view='instructions',
                  window={'address': '0x1005', 'before': 2, 'after': 3})
    assert [row['address'] for row in window['instructions']] == [hex(i) for i in range(4099, 4105)]
    for extra in ({'window': {'address': '0x1005', 'before': 101}}, {'facet': 'cfg'},
                  {'window': {'address': '/private/path'}}, {'address': '0x1000'}):
        response = call(tools, 'get_gpe_analysis', procedure_id='procedure:0x1000', view='instructions', **extra)
        assert response['error']['code'] == 'invalid_arguments'
    assert session.calls == [] and session.reads == []


def test_static_missing_and_oversized_views_do_not_invent_evidence(tmp_path):
    tools = ToolSession(Session())
    assert tools.projection['analysis']['availability'] == 'unavailable'
    assert call(tools, 'get_gpe_analysis', procedure_id='procedure:0x1000', view='instructions')['error']['code'] == 'not_available'
    dataset = make_dataset(tmp_path / 'dataset')
    session = Session()
    generation = SimpleNamespace(generation_id='frozen', destination=4097, manifest={
        'run': {'identity': {'original_sha256': dataset.manifest['artifacts']['fixture.orig']['sha256']}},
        'site': {'address': 4096}})
    context = FrozenContext(dataset.root, generation, dataset.manifest['analysis'])
    procedure = next(iter(context.procedures.values()))
    procedure['references']['patch']['value'] = ['label-' + 'x' * 10000] * 120
    result = context.view('procedure:0x1000', 'references', site='patch')
    assert result['availability'] == 'unavailable'
    assert result['note'] == 'Frozen view exceeds presentation limit or is unavailable'


def test_one_slot_two_subjects_cancel_drains_before_next_provider(tmp_path, monkeypatch, provider):
    entered, cancelled, drained = threading.Event(), threading.Event(), threading.Event()
    order = []

    async def adapter(tools, *args, **kwargs):
        label = tools.session.label
        order.append('start-' + label)
        if label == 'first':
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(.03)
                order.append('drained-first')
                drained.set()
        else:
            assert drained.is_set(), 'next provider overlapped cancelled adapter'
            return {'type': 'turn_complete', 'final_text': final(tools, None), 'request_count': 1}

    monkeypatch.setattr(bridge, 'run_adapter', adapter)
    first, second = Session(), Session()
    for label, session in (('first', first), ('second', second)):
        session.label, session._llm_slots, session._llm_slot_dir = label, 1, tmp_path / 'slots'
    with ThreadPoolExecutor(2) as workers:
        a = workers.submit(propose, first, tmp_path / 'provider', tmp_path,
                           deadline=time.monotonic() + 4, cancelled=cancelled.is_set)
        assert entered.wait(2)
        b = workers.submit(propose, second, tmp_path / 'provider', tmp_path,
                           deadline=time.monotonic() + 4)
        cancelled.set()
        with pytest.raises(ModelOperationCancelled):
            a.result(3)
        assert b.result(3) is None
    assert order == ['start-first', 'drained-first', 'start-second']
    assert first._provider_stats['cancellations'] == 1
    assert first._provider_stats['released_capacity'] == second._provider_stats['released_capacity'] == 1


@pytest.mark.parametrize('stop', ['cancelled', 'stale'])
def test_queued_provider_rechecks_scope_and_cancellation(tmp_path, monkeypatch, provider, stop):
    attempted = threading.Event()
    session = Session()
    session._llm_slots, session._llm_slot_dir = 1, tmp_path / 'slots'
    cancel = threading.Event()
    original = LlmSlots.acquire

    def acquire(slots, check):
        attempted.set()
        return original(slots, check)

    monkeypatch.setattr(LlmSlots, 'acquire', acquire)

    async def forbidden(*args, **kwargs):
        pytest.fail('queued stale/cancelled operation started a provider')

    monkeypatch.setattr(bridge, 'run_adapter', forbidden)
    with original(LlmSlots(session._llm_slot_dir, 1), lambda: None):
        with ThreadPoolExecutor(1) as workers:
            operation = workers.submit(propose, session, tmp_path / 'provider', tmp_path,
                deadline=time.monotonic() + 3, cancelled=cancel.is_set)
            assert attempted.wait(1)
            if stop == 'stale':
                session.scope_revision += 1
            else:
                cancel.set()
            with pytest.raises(ModelOperationCancelled):
                operation.result(2)
    assert session._provider_stats.get('operations_started', 0) == 0
    assert session._provider_stats.get('requests', 0) == 0
    assert session._provider_stats.get('released_capacity', 0) == 0


@pytest.mark.parametrize('outcome', ['complete', 'refusal', 'timeout', 'unavailable'])
def test_original_session_idle_releases_slot_and_review_cannot_change_proposal(
        tmp_path, monkeypatch, provider, outcome):
    session = Session()
    session.output = tmp_path
    session._session_feedback_enabled = True
    session._retained_operations = []
    session._llm_slots, session._llm_slot_dir = 1, tmp_path / 'slots'
    guard = 'if (false) goto error_handling;'
    host_decided = threading.Event()

    async def adapter(tools, *args, on_complete=None, **kwargs):
        checked = call(tools, 'evaluate_gpe', statement=guard)
        terminal = {'type': 'turn_complete', 'final_text': final(tools, guard, [checked['result_id']]),
                    'request_count': 1}
        if on_complete is None:
            return terminal
        review = await on_complete(terminal)
        assert host_decided.is_set()
        assert tools._closed and not tools._evidence
        if outcome == 'unavailable':
            raise bridge.AdapterError('original session disconnected')
        if review.prompt is not None:
            assert 'frozen' in review.prompt
            terminal['session_feedback'] = ({'type': 'feedback_complete', 'final_text': 'Bounded original review.',
                'request_count': 1, 'usage': {'input': 1}, 'tool_calls': 0} if outcome == 'complete' else {
                'type': 'feedback_failed', 'error_code': 'provider_refusal' if outcome == 'refusal' else 'timeout',
                'request_count': 1, 'usage': None, 'tool_calls': 0})
        return terminal

    monkeypatch.setattr(bridge, 'run_adapter', adapter)
    assert propose(session, tmp_path / 'provider', tmp_path, deadline=time.monotonic() + 3) == guard
    # The original SDK process can wait, but consumes no provider slot.
    with LlmSlots(session._llm_slot_dir, 1).acquire(lambda: None):
        assert session._provider_stats['released_capacity'] == 1
    host_decided.set()
    feedback = session._retained_operations[0].finish('Host decision is frozen.', deadline=time.monotonic() + 2)
    assert feedback['status'] == ('complete' if outcome == 'complete' else 'failed')
    assert feedback.get('tool_calls', 0) == 0
    if outcome == 'complete':
        assert (tmp_path / 'session-feedback.md').read_text() == 'Bounded original review.'
        assert (tmp_path / 'session-feedback.md').stat().st_mode & 0o777 == 0o600
    assert session.calls == [(guard, False)]


def test_provider_guard_retains_capacity_until_dead_owner_child_is_killed(tmp_path):
    # A harmless sleeping interpreter stands in for the provider SDK process.
    source = Path(gpe_model.__file__).parent
    script = '''import os,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from taosc_llm.llm_slots import LlmSlots
from taosc_llm.llm_slot_guard import ProviderLeaseGuard
with LlmSlots(Path(sys.argv[2]),1).acquire(lambda:None) as (fd,index):
 p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'],start_new_session=True)
 guard=ProviderLeaseGuard(p.pid,fd)
 print(p.pid,flush=True)
 time.sleep(30)
'''
    owner = subprocess.Popen([sys.executable, '-c', script, str(source.parent), str(tmp_path / 'slots')],
                             stdout=subprocess.PIPE, text=True)
    provider_pid = None
    try:
        assert select.select((owner.stdout,), (), (), 2)[0]
        provider_pid = int(owner.stdout.readline())
        provider_handle = os.pidfd_open(provider_pid)
        owner.kill()
        owner.wait(timeout=2)
        deadline = time.monotonic() + 3

        def check():
            if time.monotonic() >= deadline:
                raise TimeoutError('guardian failed to release')

        with LlmSlots(tmp_path / 'slots', 1).acquire(check):
            assert select.select((provider_handle,), (), (), 0)[0]
        os.close(provider_handle)
    finally:
        if owner.poll() is None:
            owner.kill()
            owner.wait(timeout=2)
        if provider_pid is not None:
            try:
                os.killpg(provider_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


@pytest.fixture
def static_preparation(tmp_path, monkeypatch):
    from dataclasses import replace
    import shutil
    from taosc_llm import gpe_context

    dataset = make_dataset(tmp_path / 'dataset')
    session = Session()
    session.output = tmp_path / 'output'
    session.static_source = dataset.root / 'workdir'
    session.generation = replace(session.generation, destination=4097, manifest={
        'run': {'identity': {'binary': 'fixture',
            'original_sha256': dataset.manifest['artifacts']['fixture.orig']['sha256']}},
        'site': {'address': 4096}})
    calls = []

    def freeze(root, original, addresses, **kwargs):
        calls.append(root)
        assert root.parent == session.output and root != session.output / 'static-context'
        (root / 'analysis').mkdir()
        (root / 'analysis-cache').mkdir()
        for record in dataset.manifest['analysis']:
            shutil.copyfile(dataset.root / record['path'], root / record['path'])
        return dataset.manifest['analysis']

    monkeypatch.setattr(gpe_context, 'prepare_analysis', freeze)
    return session, calls


@pytest.mark.parametrize('legacy', [False, True])
@pytest.mark.parametrize('phase', ['backend', 'publish'])
def test_cancelled_static_context_retries_without_partial_publication(
        static_preparation, monkeypatch, legacy, phase):
    from taosc_llm import gpe_context

    session, calls = static_preparation
    root = session.output / 'static-context'
    if legacy:
        (root / 'analysis-cache').mkdir(parents=True)
        (root / 'analysis').mkdir()
        (root / 'analysis/unfinished.json').write_text('incomplete old view')
    freeze = gpe_context.prepare_analysis
    cancelled = False

    def check():
        if cancelled:
            raise ModelOperationCancelled('cancelled static preparation')

    def interrupted(*args, **kwargs):
        nonlocal cancelled
        records = freeze(*args, **kwargs)
        assert not (root / 'context.json').exists()
        cancelled = True
        if phase == 'backend':
            kwargs['check']()
        return records

    monkeypatch.setattr(gpe_context, 'prepare_analysis', interrupted)
    with pytest.raises(ModelOperationCancelled):
        gpe_context.prepare(session, deadline=time.monotonic() + 3, check=check)
    assert not (root / 'context.json').exists()
    assert not getattr(session, '_static_unavailable', False)
    assert not list(session.output.glob('.static-context-*'))
    assert root.exists() is legacy
    cancelled = False
    monkeypatch.setattr(gpe_context, 'prepare_analysis', freeze)
    context = gpe_context.prepare(session, deadline=time.monotonic() + 3, check=check)
    assert context.root == root and context.inventory()['availability'] == 'available'
    assert context.view('procedure:0x1000', 'instructions')['availability'] == 'available'
    assert (root / 'context.json').is_file()
    assert not (root / 'analysis/unfinished.json').exists()
    assert not list(session.output.glob('.static-context-*'))
    assert len(calls) == 2


def test_static_site_cache_reuses_patch_without_rebinding_destination(tmp_path, monkeypatch):
    from dataclasses import replace
    import shutil
    from taosc_llm import gpe_context
    datasets = {address: make_dataset(tmp_path / str(address), destination=address) for address in (4097, 4098)}
    source = datasets[4097]
    calls = []

    def freeze(root, original, addresses, **kwargs):
        calls.append((dict(addresses), kwargs['rea']))
        dataset = datasets[addresses.get('destination', 4097)]
        records = [record for record in dataset.manifest['analysis'] if record['function_id'] in addresses]
        for record in records:
            shutil.copyfile(dataset.root / record['path'], root / record['path'])
        return records

    monkeypatch.setattr(gpe_context, 'prepare_analysis', freeze)
    def operation(destination):
        session = Session()
        session.output = tmp_path / ('action-' + str(destination))
        session.static_source = source.root / 'workdir'
        session._rea = '/host/rea'
        session._static_cache_dir = tmp_path / 'shared-static'
        session.generation = replace(session.generation, destination=destination, manifest={
            'run': {'identity': {'binary': 'fixture',
                'original_sha256': source.manifest['artifacts']['fixture.orig']['sha256']}},
            'site': {'address': 4096}})
        return gpe_context.prepare(session, deadline=time.monotonic() + 3)

    first = operation(4097)
    gpe_context._STATIC_VIEWS.clear()  # independent worker has no process-local index
    second = operation(4098)
    gpe_context._STATIC_VIEWS.clear()
    terminated = operation(0)
    assert calls == [({'patch': 4096, 'destination': 4097}, '/host/rea'),
                     ({'destination': 4098}, '/host/rea')]
    assert first.inventory()['sites']['destination']['address'] == '0x1001'
    assert second.inventory()['sites']['destination']['address'] == '0x1002'
    assert terminated.inventory()['sites']['destination']['procedure_id'] is None
    assert 'termination sentinel' in terminated.inventory()['sites']['destination']['note']
    assert first.view('procedure:0x1000', 'instructions', site='patch')['instructions'] == second.view(
        'procedure:0x1000', 'instructions', site='patch')['instructions']
    assert json.loads((second.root / 'context.json').read_bytes())['binding']['action'] == 4098
    receipt = next((tmp_path / 'shared-static').glob('*/patch-0x1000/records.json'))
    record = json.loads(receipt.read_bytes())['records'][0]
    (receipt.parent / record['path']).write_text('changed immutable evidence')
    gpe_context._STATIC_VIEWS.clear()
    assert operation(4097) is None
    assert len(calls) == 2  # corruption is a gap, never reanalysis or silently repaired evidence


def test_completed_static_context_reopens_without_reanalysis(static_preparation):
    from taosc_llm import gpe_context

    session, calls = static_preparation
    first = gpe_context.prepare(session, deadline=time.monotonic() + 3)
    saved = (first.root / 'context.json').read_bytes()
    del session._static_context
    reopened = gpe_context.prepare(session, deadline=time.monotonic() + 3)
    assert reopened.inventory() == first.inventory()
    assert reopened.view('procedure:0x1000', 'instructions') == first.view('procedure:0x1000', 'instructions')
    assert len(calls) == 1 and (first.root / 'context.json').read_bytes() == saved


@pytest.mark.parametrize('changed', ['original', 'site', 'action', 'frozen-file'])
def test_saved_static_context_never_rebinds_or_repairs_frozen_files(static_preparation, changed):
    from dataclasses import replace
    from taosc_llm import gpe_context

    session, calls = static_preparation
    first = gpe_context.prepare(session, deadline=time.monotonic() + 3)
    saved = (first.root / 'context.json').read_bytes()
    del session._static_context
    manifest = json.loads(json.dumps(session.generation.manifest))
    if changed == 'original':
        manifest['run']['identity']['original_sha256'] = 'f' * 64
    elif changed == 'site':
        manifest['site']['address'] += 1
    elif changed == 'frozen-file':
        record = json.loads(saved)['records'][0]
        (first.root / record['path']).write_text('changed frozen evidence')
    session.generation = replace(session.generation, manifest=manifest,
        destination=4098 if changed == 'action' else session.generation.destination)
    assert gpe_context.prepare(session, deadline=time.monotonic() + 3) is None
    assert len(calls) == 1 and (first.root / 'context.json').read_bytes() == saved


@pytest.mark.parametrize('retained', [False, True])
def test_guard_release_failure_closes_lease_and_tool_context(
        tmp_path, monkeypatch, provider, retained):
    from taosc_llm import llm_slot_guard

    session = Session()
    session.output = tmp_path
    session._session_feedback_enabled = retained
    session._retained_operations = []
    session._llm_slots, session._llm_slot_dir = 1, tmp_path / 'slots'
    descriptors, contexts, settled = [], [], []

    class Guard:
        def __init__(self, pid, descriptor):
            descriptors.append(descriptor)

        def release(self):
            assert settled, 'capacity released before the provider settled'
            raise RuntimeError('guardian failed')

    async def adapter(tools, *args, on_complete=None, **kwargs):
        contexts.append(tools)
        tools.provider_started(os.getpid())
        terminal = {'type': 'turn_complete', 'final_text': final(tools, None), 'request_count': 1}
        settled.append(True)
        if on_complete is not None:
            await on_complete(terminal)
        return terminal

    monkeypatch.setattr(llm_slot_guard, 'ProviderLeaseGuard', Guard)
    monkeypatch.setattr(bridge, 'run_adapter', adapter)
    previous_deadline = bridge._SYNTHESIS_DEADLINE.get()
    with pytest.raises(RuntimeError, match='guardian failed'):
        propose(session, tmp_path / 'provider', tmp_path, deadline=time.monotonic() + 3)
    with pytest.raises(OSError):
        os.fstat(descriptors[0])
    assert contexts[0]._closed
    assert bridge._SYNTHESIS_DEADLINE.get() == previous_deadline
    assert session._provider_stats['released_capacity'] == 1
    with LlmSlots(session._llm_slot_dir, 1).acquire(lambda: None):
        pass


@pytest.mark.parametrize('failure', ['cancelled', 'guard-entry'])
def test_review_entry_failure_closes_new_lease_before_adapter_exit(
        tmp_path, monkeypatch, provider, failure):
    from contextlib import contextmanager
    from taosc_llm import llm_slot_guard

    session = Session()
    session.output = tmp_path
    session._session_feedback_enabled = True
    session._retained_operations = []
    session._llm_slots, session._llm_slot_dir = 1, tmp_path / 'slots'
    descriptors = []
    closed_before_exit = threading.Event()
    cancelled = threading.Event()
    acquire = LlmSlots.acquire
    statement = 'if (false) goto error_handling;'

    @contextmanager
    def leased(pool, check):
        with acquire(pool, check) as pair:
            descriptors.append(pair[0])
            if len(descriptors) == 2 and failure == 'cancelled':
                cancelled.set()
            yield pair

    class Guard:
        def __init__(self, pid, descriptor):
            if len(descriptors) == 2:
                raise RuntimeError('review guardian entry failed')

        def release(self):
            pass

    async def adapter(tools, *args, on_complete, **kwargs):
        tools.provider_started(os.getpid())
        checked = call(tools, 'evaluate_gpe', statement=statement)
        terminal = {'type': 'turn_complete', 'final_text': final(tools, statement, [checked['result_id']]),
                    'request_count': 1}
        try:
            review = await on_complete(terminal)
            assert review.prompt is None
        finally:
            if len(descriptors) == 2:
                with pytest.raises(OSError):
                    os.fstat(descriptors[-1])
                closed_before_exit.set()
        return terminal

    monkeypatch.setattr(LlmSlots, 'acquire', leased)
    monkeypatch.setattr(llm_slot_guard, 'ProviderLeaseGuard', Guard)
    monkeypatch.setattr(bridge, 'run_adapter', adapter)
    assert propose(session, tmp_path / 'provider', tmp_path, deadline=time.monotonic() + 3,
                   cancelled=cancelled.is_set) == statement
    feedback = session._retained_operations[0].finish('Frozen host decision.', deadline=time.monotonic() + 2)
    assert feedback['status'] == ('skipped' if failure == 'cancelled' else 'failed')
    assert len(descriptors) == 2 and closed_before_exit.is_set()
    with acquire(LlmSlots(session._llm_slot_dir, 1), lambda: None):
        pass
    assert session.calls == [(statement, False)]


def test_fixed_and_no_llm_never_load_provider_or_wait_for_slot(worlds, monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail('provider-free search attempted provider admission')

    monkeypatch.setattr(gpe_model, 'propose', forbidden)
    monkeypatch.setattr(LlmSlots, 'acquire', forbidden)
    world = worlds()
    world.admit(1, target=True)
    world.admit(2)
    session = world.session()
    offer(monkeypatch, statement('rax == 1'))
    fixed = session.search(mode='llm', llm_slots=1, llm_slot_dir=tmp_path / 'slots', session_feedback=True)
    assert fixed['reason'] == 'fixed-qualified'
    assert fixed['search_policy']['provider'] == {}
    assert fixed['session_feedback']['reason'] == 'original-session-unavailable'
    world.admit(1)
    session.advance(world.pool.seal().epoch_id)
    offer(monkeypatch)
    no_llm = session.search(mode='no-llm', max_atoms=2, beam_width=1, max_evaluations=2, llm_slots=1)
    assert no_llm['reason'] == 'cumulative evaluation limit reached'
    assert no_llm['search_policy']['staged_control_algorithm'] == 'stratified-v2'
    assert no_llm['search_policy']['provider'] == {}


def test_fixed_only_never_promotes_nonfixed_incumbent_or_calls_provider(worlds, monkeypatch):
    world = worlds()
    world.admit(1, target=True)
    session = world.session()
    session.evaluate(statement('true'), origin='manual')
    offer(monkeypatch)
    monkeypatch.setattr(gpe_model, 'propose', lambda *args, **kwargs: pytest.fail('fixed-only called model'))
    result = session.search(mode='llm', fixed_only=True)
    assert result['candidate'] is None and result['reason'] == 'fixed-only-diagnostic'


def test_same_epoch_feedback_and_repeated_proposal_do_not_readmit(worlds, monkeypatch):
    world = worlds()
    world.admit(1, target=True)
    world.admit(1)
    session = world.session()
    offer(monkeypatch)
    captured = []
    guard = statement('rax == 1')

    def proposal(current, *args, **kwargs):
        captured.append(json.loads(ToolSession(current).initial_prompt()))
        if len(captured) == 1:
            raise gpe_model.InvalidProposal('private malformed output')
        return guard

    monkeypatch.setattr(gpe_model, 'propose', proposal)
    result = session.search(mode='llm', provider_env='offline', rounds=4)
    assert result['reason'] == 'repeated-proposal' and result['evaluations'] == 1
    assert captured[1]['previous_proposals'][0]['status'].startswith('invalid-output')
    feedback = captured[2]['previous_proposals'][-1]
    assert feedback['statement'] == guard and feedback['basis'] == 'host-authorized-evaluation'
    assert feedback['counterexamples'][0]['case_id'] == 'system:2'
    old_handles = captured[2]['context_id']
    world.admit(2)
    session.advance(world.pool.seal().epoch_id, recheck=False)
    fresh = json.loads(ToolSession(session).initial_prompt())
    assert fresh['context_id'] != old_handles and fresh['previous_proposals'] == []


def test_original_review_unavailable_or_expired_never_reconstructs_session(worlds, monkeypatch):
    world = worlds()
    world.admit(1, target=True)
    session = world.session()
    session._session_feedback_enabled = True
    result = {'candidate': None, 'status': 'no_candidate', 'verified': False}
    assert session.finish_feedback(result, deadline=time.monotonic() + 1)['reason'] == 'original-session-unavailable'
    assert result['status'] == 'no_candidate' and result['verified'] is False


def test_publication_retains_distinct_frozen_original_neutral_and_candidate(worlds):
    world = worlds()
    target = world.admit(1, target=True)
    world.admit(2)
    session = world.session()
    result = session.search(mode='manual', statement=statement('rax == 1'))
    publication = result['candidate']
    detail = next(row for row in publication['case_details']['rows'] if row['id'] == target)
    candidate = next(row for row in publication['report']['rows'] if row['id'] == target)
    assert detail['original']['classification'] == 'target_crash'
    assert detail['neutral']['outcome']['kind'] == 'signal'
    assert candidate['outcome'] == 'normal' and candidate['fired']
    assert detail['case_identity'] == candidate['case_identity']
    assert 'path' not in detail['original'] and 'capture' not in detail['neutral']


def test_historical_pool_rejects_explicit_policy_override_before_reusing_cache(worlds):
    from binradar.gpe_policy import resolve_execution_policy
    from taosc_llm.incremental.evaluation import EpochEvaluator
    world = worlds()
    world.admit(1, target=True)
    policy = resolve_execution_policy(None, options={'case_timeout': 180}, environ={})
    with pytest.raises(ValueError, match='execution policy differs from frozen evidence'):
        EpochEvaluator(world.pool, world.root / 'policy-cache', execution_policy=policy)


@pytest.mark.parametrize('outcome', ['complete', 'refusal', 'timeout'])
def test_pinned_pi_retains_original_history_and_reviews_without_tools(tmp_path, monkeypatch, outcome):
    from test_gpe_model import _PRELOAD
    from binradar.general_patch import Operand, Plan
    sdk = os.environ.get('TAOSC_LLM_PI_SDK_ROOT')
    if not sdk:
        pytest.skip('set TAOSC_LLM_PI_SDK_ROOT for offline pinned-SDK integration')
    review_fetch = r'''
  if (!body.tools?.length) {
    const contents = JSON.stringify(body.messages);
    if (!contents.includes('Offline fixture, not repair proof.') || !contents.includes('frozen host decision'))
      throw Error('review did not retain original synthesis history and host decision');
    if (OUTCOME === 'timeout') return await new Promise((resolve,reject) => {
      init.signal.addEventListener('abort', () => reject(new Error('aborted')), {once:true});
    });
    if (OUTCOME === 'refusal') return new Response('provider refusal', {status:400});
    const chunk = (delta,finish_reason=null) => 'data: '+JSON.stringify({id:'review',object:'chat.completion.chunk',
      created:1,model:body.model,choices:[{index:0,delta,finish_reason}],
      ...(finish_reason ? {usage:{prompt_tokens:20,completion_tokens:10,total_tokens:30}} : {})})+'\n\n';
    return new Response(chunk({role:'assistant',content:'Original session review; evidence remains unverified.'})+
      chunk({},'stop')+'data: [DONE]\n\n', {headers:{'content-type':'text/event-stream'}});
  }
'''.replace('OUTCOME', json.dumps(outcome))
    preload = tmp_path / 'offline-review.mjs'
    preload.write_text(_PRELOAD.replace('  const names = body.tools.map', review_fetch + '\n  const names = body.tools.map'))
    command = bridge.adapter_command(Path(sdk))
    command[1:1] = ['--import', str(preload)]
    monkeypatch.setattr(bridge, 'adapter_command', lambda: command)
    provider_file = tmp_path / 'provider.env'
    provider_file.write_text('OPENAI_API_KEY=offline-gpe-credential\nOPENAI_BASE_URL=https://example.invalid/v1\n'
        'OPENAI_MODEL=offline-gpe-model\nTAOSC_LLM_PROFILE=openai-compatible\n'
        'TAOSC_LLM_TIMEOUT_SECONDS=5\nTAOSC_LLM_MAX_TURNS=4\nTAOSC_LLM_MAX_TOOL_CALLS=4\n')
    session = Session(Plan(observation_count=64, signed_observations=(1 << 63) | 1,
                          operands=(Operand('imm', 8, value=(1 << 64) - 1),)))
    session.output = tmp_path
    session._session_feedback_enabled = True
    session._retained_operations = []
    session._llm_slots, session._llm_slot_dir = 1, tmp_path / 'slots'
    proposal = propose(session, provider_file, tmp_path, deadline=time.monotonic() + 10)
    assert proposal == 'if ((rax & 0x200001000) == 0x200001000) goto error_handling;'
    with LlmSlots(session._llm_slot_dir, 1).acquire(lambda: None):
        pass  # Idle original Pi session consumes no model capacity.
    review = session._retained_operations[0].finish('The frozen host decision is unverified.',
        deadline=time.monotonic() + (.2 if outcome == 'timeout' else 3))
    assert review['status'] == ('complete' if outcome == 'complete' else 'failed')
    assert review.get('tool_calls', 0) == 0
    frames = [json.loads(line)['frame'] for line in (tmp_path / 'operation.jsonl').read_text().splitlines()]
    assert frames[0]['operation'] == 'gpe/1' and frames[0]['session_feedback']
    assert len([frame for frame in frames if frame['type'] == 'host_outcome']) == 1
    assert 'offline-gpe-credential' not in json.dumps(frames)


def test_frozen_poc_summary_is_bounded_separate_and_path_redacted(tmp_path):
    import hashlib
    dataset = make_dataset(tmp_path / 'dataset')
    log = dataset.root / 'poc.log'
    log.write_text('ERROR: AddressSanitizer: harmless diagnostic on address 0x1234 (pc 0x1000)\n'
                   'READ of size 4\n' + ''.join(f' #{i} 0x1000 in harmless /private/host/file.c\n' for i in range(12)))
    generation = SimpleNamespace(generation_id='frozen', destination=4097, manifest={
        'run': {'identity': {'original_sha256': dataset.manifest['artifacts']['fixture.orig']['sha256']}},
        'site': {'address': 4096}})
    context = FrozenContext(dataset.root, generation, dataset.manifest['analysis'],
        {'path': log.name, 'sha256': hashlib.sha256(log.read_bytes()).hexdigest()})
    diagnostic = context.diagnostic()
    assert diagnostic['role'] == 'original-poc-diagnostic'
    assert diagnostic['reported_pc'] == '0x1000'
    assert len(diagnostic['fault_stack']) == 6 and diagnostic['stack_truncated']
    assert '/private/host' not in json.dumps(diagnostic)
    assert 'source' not in diagnostic and 'text' not in diagnostic


def test_compact_branch_metadata_preserves_counts_and_witnesses_without_expansion(worlds, monkeypatch):
    from binradar.branch_runs import BranchRuns
    world = worlds()
    identity = world.admit(1, target=True)
    session = world.session()
    actual = {'descriptor': 'bound'}
    metadata = {'context': session.pool.context, 'case_identity': 'case', 'fingerprint': 'record',
                'completed': True, 'actual': actual,
                'branch_log': {'complete': True, 'selection': actual,
                               'branches': {'rle': '0:1000000,1:1,2:1'}}}
    monkeypatch.setattr(session.pool, 'recording_metadata', lambda evidence: metadata)
    monkeypatch.setattr(BranchRuns, '__iter__', lambda self: pytest.fail('expanded compact branch metadata'))
    case = SimpleNamespace(id=identity, entry=SimpleNamespace(neutral={}, evidence_id='evidence'))
    assert session._neutral_hits(case) == 1000002
    result = session.evaluator._activity({'case_identity': 'case', 'recording_fingerprint': 'record',
        'verdict': 'pass', 'recording_ref': {'store': 'pool', 'evidence_id': 'evidence'},
        'resident_capture': None})
    assert result == {'hits': 1000002, 'fired': True, 'trapped': True}


def test_failed_static_preparation_is_frozen_and_tools_cannot_retry_backend(tmp_path, monkeypatch):
    import hashlib
    from dataclasses import replace
    from taosc_llm import gpe_context
    session = Session()
    session.output = tmp_path / 'output'
    session.static_source = tmp_path / 'source'
    session.static_source.mkdir()
    original = session.static_source / 'harmless.orig'
    original.write_bytes(b'inert original')
    session.generation = replace(session.generation, manifest={
        'run': {'identity': {'binary': 'harmless', 'original_sha256': hashlib.sha256(original.read_bytes()).hexdigest()}},
        'site': {'address': 4096}})
    calls = []

    def failed(*args, **kwargs):
        calls.append(True)
        raise RuntimeError('/private/backend/failure')

    monkeypatch.setattr(gpe_context, 'prepare_analysis', failed)
    assert gpe_context.prepare(session, deadline=time.monotonic() + 3) is None
    assert gpe_context.prepare(session, deadline=time.monotonic() + 3) is None
    tools = ToolSession(session)
    result = call(tools, 'get_gpe_analysis', procedure_id='procedure:0x1000', view='instructions')
    assert result['error']['code'] == 'not_available' and len(calls) == 1
    assert '/private' not in tools.initial_prompt() + json.dumps(result)


def test_same_epoch_reopen_retains_feedback_and_does_not_readmit_repeated_descriptor(worlds, monkeypatch):
    world = worlds()
    world.admit(1, target=True)
    world.admit(1)
    offer(monkeypatch)
    guard = statement('rax == 1')
    monkeypatch.setattr(gpe_model, 'propose', lambda *args, **kwargs: guard)
    session = world.session()
    first = session.search(mode='llm', provider_env='offline', rounds=1)
    assert first['evaluations'] == 1
    session.close()
    reopened = world.session()
    feedback = json.loads(ToolSession(reopened).initial_prompt())['previous_proposals']
    assert feedback[-1]['statement'] == guard and feedback[-1]['status'] == 'evaluated'
    second = reopened.search(mode='llm', provider_env='offline', rounds=2)
    assert second['reason'] == 'repeated-proposal' and second['evaluations'] == 1


def test_optional_feedback_persistence_error_cannot_replace_host_decision(worlds, monkeypatch):
    import sqlite3
    world = worlds()
    world.admit(1, target=True)
    session = world.session()
    session._session_feedback_enabled = True
    decision = {'status': 'no_candidate', 'candidate': None, 'verified': False}

    def failed(*args, **kwargs):
        raise sqlite3.OperationalError('private review storage unavailable')

    monkeypatch.setattr(session.archive, 'set_state', failed)
    feedback = session.finish_feedback(decision, deadline=time.monotonic() + 1)
    assert feedback['status'] == 'failed'
    assert decision['status'] == 'no_candidate' and decision['candidate'] is None and not decision['verified']
    assert 'private' not in json.dumps(feedback)


def test_saved_case_detail_binding_preserves_legacy_publications_and_rejects_tampering(worlds):
    from taosc_llm.incremental.publication import publish, validate_publication
    world = worlds()
    world.admit(1, target=True)
    session = world.session()
    current = session.search(mode='manual', statement=statement('true'))['candidate']
    legacy = {key: value for key, value in current.items() if key != 'case_details'}
    committed = session.output / 'candidate.json'
    committed.write_text(json.dumps(legacy))
    validate_publication(session, legacy)
    fresh = publish(session, session.incumbent)
    fresh['case_details']['rows'][0]['original']['classification'] = 'normal'
    committed.write_text(json.dumps(fresh))
    with pytest.raises(ValueError, match='identity mismatch'):
        validate_publication(session, fresh)
    assert not committed.exists()


def test_interrupted_original_session_slot_wait_never_starts_provider(tmp_path, monkeypatch, provider):
    from concurrent.futures import Future
    attempted = threading.Event()
    session = Session()
    session._session_feedback_enabled = True
    session._retained_operations = []
    session._llm_slots, session._llm_slot_dir = 1, tmp_path / 'slots'
    acquire = LlmSlots.acquire
    retained_type = gpe_model._RetainedOperation

    class InterruptedProposal(Future):
        def result(self, timeout=None):
            assert attempted.wait(1)
            raise KeyboardInterrupt

    def retained(cancelled):
        operation = retained_type(cancelled)
        operation.proposal = InterruptedProposal()
        return operation

    def queued(slots, check):
        attempted.set()
        return acquire(slots, check)

    async def forbidden(*args, **kwargs):
        pytest.fail('interrupted slot wait started a provider')

    monkeypatch.setattr(gpe_model, '_RetainedOperation', retained)
    monkeypatch.setattr(LlmSlots, 'acquire', queued)
    monkeypatch.setattr(bridge, 'run_adapter', forbidden)
    with acquire(LlmSlots(session._llm_slot_dir, 1), lambda: None):
        with pytest.raises(KeyboardInterrupt):
            propose(session, tmp_path / 'provider', tmp_path, deadline=time.monotonic() + 10)
    assert session._retained_operations == []
    assert session._provider_stats.get('operations_started', 0) == 0
    assert session._provider_stats['cancellations'] == 1


def test_fixed_only_resume_keeps_current_approved_fixed_incumbent(worlds, monkeypatch):
    world = worlds()
    world.admit(1, target=True)
    world.admit(2)
    guard = statement('rax == 1')
    offer(monkeypatch, guard)
    session = world.session()
    first = session.search(fixed_only=True)
    assert first['reason'] == 'fixed-qualified'
    session.close()
    reopened = world.session()
    second = reopened.search(fixed_only=True)
    assert second['reason'] == 'fixed-qualified'
    assert second['candidate']['candidate']['id'] == first['candidate']['candidate']['id']
    assert second['evaluations'] == first['evaluations'] == 1
    offer(monkeypatch)
    removed = reopened.search(fixed_only=True)
    assert removed['candidate'] is None


def test_model_proposal_interrupted_before_admission_is_retryable(worlds, monkeypatch):
    from taosc_llm.incremental.session import SearchLimit
    world = worlds()
    world.admit(1, target=True)
    world.admit(1)
    offer(monkeypatch)
    session = world.session()
    guard = statement('rax == 1')
    proposals = []

    def proposal(*args, **kwargs):
        proposals.append(guard)
        return guard

    monkeypatch.setattr(gpe_model, 'propose', proposal)
    evaluate = session.evaluate

    def interrupted(*args, **kwargs):
        raise SearchLimit('search admission deadline reached')

    monkeypatch.setattr(session, 'evaluate', interrupted)
    first = session.search(mode='llm', provider_env='offline', rounds=1)
    assert first['evaluations'] == 0
    assert session.archive.state('model_seen', {}).get('ids', []) == []
    # Older interrupted archives could record the descriptor before admission.
    from taosc_llm.incremental.model import Candidate
    identity = Candidate.create(session.pool, guard, 'llm').id
    session.archive.set_state('model_seen', {'epoch_id': session.epoch_id, 'ids': [identity]})
    monkeypatch.setattr(session, 'evaluate', evaluate)
    second = session.search(mode='llm', provider_env='offline', rounds=1)
    assert second['evaluations'] == 1 and len(proposals) == 2
    assert session.archive.state('model_seen')['ids']


@pytest.mark.parametrize('abstain', [False, True])
def test_unselectable_retained_model_sessions_close_before_next_work(worlds, monkeypatch, abstain):
    from binradar.gpe_selection import pre_action_key
    from taosc_llm.incremental.evaluation import _digest
    from taosc_llm.incremental.model import Candidate
    world = worlds()
    world.admit(1, target=True)
    session = world.session()
    offer(monkeypatch)
    guard = statement('rax == 1')
    closed = []

    def proposal(current, *args, **kwargs):
        current._retained_operations.append(SimpleNamespace(
            statement=None if abstain else guard, epoch_id=current.epoch_id,
            finish=lambda *args, **kwargs: closed.append(True)))
        return None if abstain else guard

    monkeypatch.setattr(gpe_model, 'propose', proposal)
    candidate = Candidate.create(session.pool, guard, 'llm')
    stopped = [_digest([pre_action_key(session.generation), candidate.descriptor.hex()])]
    result = session.search(mode='llm', provider_env='offline', rounds=2, stopped_guards=stopped,
                            session_feedback=True, publish_result=False)
    assert result['evaluations'] == 0
    assert session._retained_operations == []
    assert len(closed) == (1 if abstain else 2)


def test_final_reconciliation_refreshes_epoch_and_execution_accounting(worlds, monkeypatch):
    from taosc_llm.incremental.search_worker import CoordinatedSession, operate
    world = worlds()
    world.admit(1, target=True)
    world.admit(2)
    epoch = world.pool.seal()
    offer(monkeypatch)
    monkeypatch.setattr('taosc_llm.no_llm.gpe.proposals', lambda *args, **kwargs: iter((statement('rax == 1'),)))
    with CoordinatedSession(world.pool, epoch_id=epoch.epoch_id, output=world.root / 'coordinated',
                            cache_dir=world.root / 'coordinated-cache') as session:
        request = {'kind': 'search', 'epoch_id': epoch.epoch_id, 'deadline': time.monotonic() + 5,
                   'max_evaluations': 8, 'search': {'mode': 'no-llm'}}
        first = operate(session, request, lambda *args: None, lambda: False)
        before = first['search_policy']['accounting']['case_evaluations']
        world.admit(3)
        final_epoch = world.pool.seal()
        request.update(kind='reconcile', epoch_id=final_epoch.epoch_id)
        result = operate(session, request, lambda *args: None, lambda: False)
        assert result['reconciled'] and result['candidate'] is not None
        assert result['search_policy']['epoch_id'] == final_epoch.epoch_id
        assert result['search_policy']['scope_digest'] == final_epoch.scope_digest
        assert result['search_policy']['accounting']['case_evaluations'] > before
        assert result['search_policy']['accounting'] == session.archive.state('search_accounting')
        assert json.loads((session.output / 'search.json').read_text()) == result


def test_review_is_tool_free_and_outcome_is_durable_before_optional_work(worlds, monkeypatch):
    world = worlds()
    world.admit(1, target=True)
    session = world.session()
    offer(monkeypatch)
    guard = statement('true')
    reviews = []

    def finish(prompt=None, *, deadline=None):
        persisted = json.loads((session.output / 'search.json').read_text())
        assert persisted['status'] == 'evaluated' and persisted['candidate'] is not None
        reviews.append(prompt)
        return {'status': 'complete', 'request_count': 1, 'tool_calls': 0}

    def proposal(current, *args, **kwargs):
        current._retained_operations.append(SimpleNamespace(
            statement=guard, epoch_id=current.epoch_id, finish=finish))
        return guard

    monkeypatch.setattr(gpe_model, 'propose', proposal)
    result = session.search(mode='llm', provider_env='offline', session_feedback=True)
    assert result['status'] == 'evaluated' and result['session_feedback']['status'] == 'complete'
    assert len(reviews) == 1 and 'without tools or execution' in reviews[0]
    session.finish_feedback(result, deadline=time.monotonic() + 1)
    assert len(reviews) == 1


@pytest.mark.parametrize('selection', ['selected', 'discarded', 'late-response'])
def test_coordinator_freezes_outcome_before_review_and_recovers_diagnostics(worlds, selection):
    from taosc_llm.incremental.coordinator import Coordinator
    from taosc_llm.incremental.journal import Journal, Limits
    world = worlds()
    world.admit(1, target=True)
    output = world.root.with_name(world.root.name + '-coordinator')
    limits = Limits(end=30, collect=5, search=10, drain=1, cleanup=2, max_evaluations=8)
    options = {'generation': world.generation.artifact.parent, 'concrete_run': world.root,
               'system_only': True, 'limits': limits,
               'search': {'mode': 'llm', 'session_feedback': True}}
    coordinator = Coordinator(output, **options)
    coordinator.root = output / 'runs' / 'fixture'
    coordinator.control = coordinator.root / 'control'
    coordinator.control.mkdir(parents=True)
    coordinator.generation, coordinator.pool = world.generation, world.pool
    session = world.session(output=coordinator.root / 'search')
    result = session.search(mode='manual', statement=statement('true'))
    result['reconciled'] = True
    (session.output / 'search.json').write_text(json.dumps(result))
    coordinator.status = {'epoch_id': session.epoch_id}
    reviews = []

    class Worker:
        stopped = False

        def poll(self):
            request_path = coordinator.control / 'request.json'
            if not self.stopped and request_path.is_file() and not reviews:
                request = json.loads(request_path.read_text())
                persisted = json.loads((output / 'result.json').read_text())
                assert coordinator.journal.completed
                assert persisted['candidate'] == result['candidate']
                assert request['deadline'] <= coordinator.journal.deadline('end') - limits.cleanup
                reviews.append(request['id'])
                feedback = {'status': 'complete', 'request_count': 1, 'tool_calls': 0}
                session.archive.set_state('provider_accounting', {'requests': 2, 'queue_wait_seconds': .5,
                                                                  'review_requests': 1})
                session.archive.set_state('session_feedback', feedback)
                session._provider_stats = session.archive.state('provider_accounting')
                session._refresh_search_policy(result)
                (coordinator.control / 'feedback.json').write_text(json.dumps({
                    'id': request['id'], 'session_feedback': feedback,
                    'search_policy': result['search_policy'],
                    'provider_accounting': result['provider_accounting']}))
            return 0 if self.stopped else None

        def stop(self, deadline, *, cooperative=True):
            self.stopped = True
            return 0

    coordinator.worker = Worker()
    coordinator.processes['search'] = coordinator.worker
    if selection == 'discarded':
        coordinator.post_reconcile_hook = lambda *args: False
    incoming = result
    if selection == 'late-response':
        coordinator.request = {'kind': 'reconcile'}
        incoming = {'status': 'partial', 'candidate': None, 'reconciled': False,
                    'reason': 'final-reconciliation-deadline'}
    with Journal(output, coordinator._identity(), limits) as journal:
        coordinator.journal = journal
        journal.set('final_epoch', session.epoch_id)
        completed = coordinator._finish(incoming)
    assert completed['candidate'] == result['candidate'] and completed['status'] == 'evaluated'
    assert len(reviews) == (1 if selection == 'selected' else 0)
    assert (session.output / 'candidate.json').is_file()
    restored = Coordinator(output, **options).run()
    assert restored['candidate'] == completed['candidate']
    assert restored['session_feedback'] == completed['session_feedback']
    if selection == 'selected':
        assert restored['provider_accounting']['review_requests'] == 1
        assert restored['resource_usage']['llm_slot_wait_seconds'] == .5


def test_review_skips_provider_when_only_adapter_settlement_time_remains(worlds, monkeypatch):
    world = worlds()
    world.admit(1, target=True)
    session = world.session()
    offer(monkeypatch)
    guard = statement('true')
    prompts = []

    def finish(prompt=None, *, deadline=None):
        prompts.append(prompt)
        return {'status': 'skipped', 'reason': 'not-selected'}

    def proposal(current, *args, **kwargs):
        current._retained_operations.append(SimpleNamespace(
            statement=guard, epoch_id=current.epoch_id, finish=finish))
        return guard

    monkeypatch.setattr(gpe_model, 'propose', proposal)
    result = session.search(mode='llm', provider_env='offline', session_feedback=True, publish_result=False)
    feedback = session.finish_feedback(result, deadline=time.monotonic() + 5)
    assert prompts == [None]
    assert feedback == {'status': 'skipped', 'reason': 'time-expired'}
    assert result['status'] == 'evaluated' and result['candidate'] is not None
