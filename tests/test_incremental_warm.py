"""Committed benign fixtures only: no native guests, sleeps, or benchmark inputs."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import struct
import threading
from types import SimpleNamespace
import zlib

import pytest

from binradar import concrete_stream as concrete
from binradar import gpe_capture as codec
from binradar import gpe_evaluation as native
from binradar import binradar_evidence as wire
from binradar.general_patch import Plan
from binradar.gpe_generation import Generation, _run_binding
from binradar.gpe_replay import ResidentInventory
from taosc_llm.incremental.store import EvidencePool
from taosc_llm.incremental.warm import WarmRunner, import_functions


POC = b'controlled representative'


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _row(index, payload, *, normal=False, fault=0x1234, time_ms=1):
    return (f'[testcase] [original-result] [id {index}] [file {index}_input] '
            f'[input-sha256 {_sha(payload)}] [version 4] [exit {"ok" if normal else "crash"}] '
            '[patch-loc 401a82] [func-entry 4018c0] [patch-hit 1] [func-hit 1] '
            f'[fault-addr {0 if normal else fault:x}] '
            '[tracer-fault-valid false] [tracer-fault-source unavailable] '
            '[tracer-fault-addr 0] [tracer-fault-image none] [tracer-fault-image-offset 0] '
            '[memcheck-policy unavailable] [patch-func-candidates [4018c0:1]] '
            '[stacktrace []] [concrete-oracle qasan-main-v2] '
            f'[concrete-fault-valid {str(not normal).lower()}] '
            f'[raw-fault-addr {0 if normal else fault:x}] '
            f'[concrete-fault-source {"unavailable" if normal else "native"}] [time {time_ms}]\n').encode()


def _generation(root, run):
    directory = root / 'generation'
    directory.mkdir(exist_ok=True)
    artifact = directory / 'fixture.brgpatched'
    artifact.write_bytes(b'offline controlled fixture; never executed')
    plan = Plan()
    binding = codec.Binding(plan, 0x401a82, 0, codec.plan_digest(plan), '0' * 64, '1' * 64)
    producer, _ = _run_binding(run)
    manifest = {'brgc_version': 1, 'selector_version': 1, 'policy': native.NATIVE_POLICY,
                'run': producer, 'files': {artifact.name: _sha(artifact.read_bytes())}}
    return Generation('a' * 64, artifact, plan, 0, binding, manifest)


class ControlledExecution:
    """Events control real executor tasks; C comparison authenticates fixture BRGC."""

    def __init__(self, monkeypatch):
        self.started = {index: threading.Event() for index in range(32)}
        self.release = {index: threading.Event() for index in range(32)}
        self.modes = {}
        self.normals = set()
        self.calls = []
        self.lock = threading.Lock()
        monkeypatch.setattr(native.Evaluator, '_execute_system',
                            lambda engine, case, actual: self.execute(engine, case, actual))

    def execute(self, engine, case, actual):
        index = int(case.input_path.name.split('_')[0])
        with self.lock:
            self.calls.append((index, threading.get_ident(), id(engine)))
        self.started[index].set()
        assert self.release[index].wait(5), f'fixture execution {index} was not released'
        mode = self.modes.get(index)
        if mode == 'exception':
            raise RuntimeError('controlled case failure')
        if case.oracle.kind == 'qasan-normal':
            outcome = (native.Outcome('qasan-normal') if index in self.normals else
                       native.Outcome('qasan-crash', 0x1234))
        else:
            outcome = native.Outcome('normal', 0) if index in self.normals else native.Outcome('signal', 11)
        if isinstance(mode, native.Outcome):
            outcome = mode
        frames = () if mode == 'site-miss' else (codec.Frame(engine.generation.plan, 0, 0, 0, regs=(0,) * 16),)
        raw = codec.encode_capture(engine.binding, frames, complete=mode != 'truncated')
        branches = tuple(frame.branch for frame in frames)
        completed, gap = mode != 'timeout', 'timeout' if mode == 'timeout' else None
        if mode == 'trap':
            raw, branches, completed, outcome = None, (2,), False, None
        log = native.BranchLog(actual, branches, completed, completed and not branches)
        record = engine.recording(case, actual, capture=raw, branch_log=log,
                                  completed=completed, outcome=outcome if completed else None, gap=gap)
        result = engine.compare(case, actual, record)
        return replace(result, source='executed', recording=record)

    def allow(self, *indices):
        for index in indices:
            self.release[index].set()

    def allow_all(self):
        self.allow(*self.release)

    def entered(self, *indices):
        for index in indices:
            assert self.started[index].wait(5), f'fixture execution {index} did not start'


def _settled(runner, index):
    for future, entry in runner._futures.items():
        if entry.case_id == f'system:{index}':
            # Waiting on this exact future is an event barrier, not time polling.
            future.result(timeout=5)
            return
    raise AssertionError(f'no owned future for system:{index}')


@pytest.fixture
def world(tmp_path, monkeypatch):
    run = tmp_path / 'concrete'
    run.mkdir()
    (run / 'minimized').mkdir()
    identity = {'schema_version': 1, 'kind': 'original-only-minimizer', 'binary': 'fixture',
                'original_sha256': _sha(b'original'), 'invocation': ['@@'],
                'patch_location': '0x401a82', 'poc': {'path': 'poc', 'sha256': _sha(POC)}}
    (run / 'original-identity.json').write_text(json.dumps(identity))
    (run / 'minimizer.sbsv').write_bytes(concrete.HEADER)
    writer = concrete.ConcreteWriter(run, identity, started_at=1)
    generation = _generation(tmp_path, run)
    pool = EvidencePool(tmp_path / 'pool', generation, create=True)
    control = ControlledExecution(monkeypatch)
    runners = []

    def commit(index, *, normal=False, fault=0x1234, time_ms=1):
        payload = POC if index == 0 else f'controlled input {index}'.encode()
        (run / 'minimized' / f'{index}_input').write_bytes(payload)
        row = _row(index, payload, normal=normal, fault=fault, time_ms=time_ms)
        with (run / 'minimizer.sbsv').open('ab') as stream:
            stream.write(row)
        writer.append(row)
        writer.commit(_sha(payload))
        writer.publish()
        if normal:
            control.normals.add(index)

    def runner(**kwargs):
        value = WarmRunner(pool, run, **kwargs)
        runners.append(value)
        return value

    yield SimpleNamespace(root=tmp_path, run=run, writer=writer, generation=generation,
                          pool=pool, commit=commit, runner=runner, control=control)
    control.allow_all()
    for value in runners:
        value.close()
    pool.close()
    writer.close('cancelled')


def test_representative_finishes_before_priority_and_ordinary_submissions(world):
    for index in range(4):
        world.commit(index)
    runner = world.runner(workers=1, priority_ids=('system:3',))
    assert runner.pump()['in_flight'] == 1
    world.control.entered(0)
    assert not world.control.started[3].is_set()
    world.control.allow(0)
    _settled(runner, 0)
    runner.pump()
    world.control.entered(3)
    assert world.pool.case('system:0').state == 'usable'
    assert not world.control.started[1].is_set()
    assert world.pool.case('system:0').original['classification'] == 'target_crash'
    world.control.allow_all()
    assert runner.drain()['states'] == {'usable': 4}


def test_bounded_workers_commit_out_of_order_and_ingest_while_running(world):
    for index in range(3):
        world.commit(index)
    runner = world.runner(workers=2)
    runner.pump()
    world.control.allow(0)
    _settled(runner, 0)
    assert runner.pump()['in_flight'] == 2
    world.control.entered(1, 2)
    world.commit(3)
    assert runner.pump()['in_flight'] == 2
    assert world.pool.case('system:3').state == 'pending'
    world.control.allow(2)
    _settled(runner, 2)
    assert runner.pump()['in_flight'] == 2
    world.control.entered(3)
    assert world.pool.case('system:2').state == 'usable'
    assert world.pool.case('system:1').state == 'started'
    world.control.allow_all()
    assert runner.drain()['states'] == {'usable': 4}
    by_thread = {}
    for _, thread, engine in world.control.calls:
        by_thread.setdefault(thread, set()).add(engine)
    assert len(by_thread) == 2
    assert all(len(engines) == 1 for engines in by_thread.values())
    assert len(set.union(*by_thread.values())) == 2


def test_idle_ingest_never_snapshots_rehashes_or_rescans_pool(world, monkeypatch):
    world.commit(0)
    runner = world.runner()
    assert runner.ingest() == ['system:0']
    before = runner.summary()

    def forbidden(*args, **kwargs):
        pytest.fail('idle admission must not rebuild historical evidence')

    monkeypatch.setattr(concrete.ConcreteReader, 'snapshot', forbidden)
    monkeypatch.setattr(concrete, '_sha256', forbidden)
    monkeypatch.setattr(world.pool, 'cases', forbidden)
    monkeypatch.setattr(world.pool, 'admit_cases', forbidden)
    for _ in range(3):
        assert runner.ingest() == []
        assert runner.summary() == before


def test_publication_only_watermark_change_never_opens_ingest_transaction(world):
    world.commit(0)
    runner = world.runner()
    assert runner.ingest() == ['system:0']
    before = world.pool.metadata('concrete_boundary')
    watermark = world.run / concrete.WATERMARK
    boundary = json.loads(watermark.read_text())
    boundary['published_at'] += 1
    watermark.write_text(json.dumps(boundary))
    statements = []
    world.pool._connection.set_trace_callback(statements.append)
    try:
        assert runner.ingest() == []
        assert world.pool.metadata('concrete_boundary') == before
    finally:
        world.pool._connection.set_trace_callback(None)
    assert not any(sql.startswith(('BEGIN', 'INSERT', 'UPDATE', 'COMMIT')) for sql in statements)


def test_normal_controls_get_turns_before_target_backlog_after_counterexamples(world):
    for index in range(9):
        world.commit(index, normal=index >= 7)
    runner = world.runner(workers=1, priority_ids=('system:6',))
    runner.pump()
    world.control.entered(0)
    world.control.allow(0)
    _settled(runner, 0)
    runner.pump()
    world.control.entered(6)
    world.control.allow(6)
    _settled(runner, 6)
    runner.pump()
    world.control.entered(7)
    assert not world.control.started[1].is_set()
    world.control.allow(7)
    _settled(runner, 7)
    runner.pump()
    world.control.entered(1)
    world.control.allow(1)
    _settled(runner, 1)
    runner.pump()
    world.control.entered(8)
    assert [index for index, _, _ in world.control.calls] == [0, 6, 7, 1, 8]
    world.control.allow_all()
    assert runner.drain()['states'] == {'usable': 9}


def test_resume_reconstructs_cursor_once_and_hashes_only_new_rows(world, monkeypatch):
    world.commit(0)
    world.commit(1, normal=True)
    runner = world.runner()
    assert runner.ingest() == ['system:0', 'system:1']
    runner.close()
    hashed = []
    original_hash = concrete._sha256

    def digest(path):
        hashed.append(Path(path).name)
        return original_hash(path)

    monkeypatch.setattr(concrete, '_sha256', digest)
    monkeypatch.setattr(native, 'sha256', lambda path: pytest.fail('C must use admitted input digest'))
    world.pool.close()
    with EvidencePool(world.root / 'pool', world.generation) as restored:
        with WarmRunner(restored, world.run, workers=2) as resumed:
            assert resumed.ingest() == []
            assert hashed == []
            world.commit(2)
            assert resumed.ingest() == ['system:2']
            assert hashed == ['2_input']
            world.control.allow_all()
            assert resumed.drain()['states'] == {'usable': 3}
            assert restored.case('system:1').neutral['alignment'] == 'normal'
    # The fixture still owns its original handle; close is intentionally idempotent.


def test_target_only_warms_before_producer_completion(world):
    world.commit(0)
    world.control.allow_all()
    result = world.runner().drain()
    assert result['states'] == {'usable': 1}
    assert result['closure_reason'] is None
    neutral = world.pool.case('system:0').neutral
    assert neutral['alignment'] == 'crash-outcome-only'
    assert neutral['cross_engine_fault_identity'] == 'not-established'
    assert neutral['outcome'] == {'kind': 'signal', 'value': 11}
    assert world.pool.case('system:0').case.oracle == native.Oracle()


@pytest.mark.parametrize('mode,state,reason', [
    ('exception', 'unavailable', 'warm-exception:RuntimeError'),
    ('timeout', 'truncated', 'timeout'),
    ('truncated', 'truncated', 'incomplete-capture'),
    ('site-miss', 'unavailable', 'neutral-site-miss'),
    ('trap', 'unavailable', 'authenticated-semantic-trap'),
    (native.Outcome('signal', 6), 'unavailable', 'neutral-outcome-category-drift'),
])
def test_case_gaps_never_relabel_original_or_block_other_work(world, mode, state, reason):
    world.commit(0)
    world.commit(1, normal=True)
    world.commit(2, normal=True)
    world.control.modes[1] = mode
    world.control.allow_all()
    summary = world.runner(workers=2).drain()
    entry = world.pool.case('system:1')
    assert entry.state == state and reason in entry.reason
    assert entry.original['classification'] == 'normal'
    assert entry.original['producer_row']['original']['exit'] == 'ok'
    assert world.pool.case('system:2').state == 'usable'
    assert summary['completed'] == 3
    if mode == 'trap':
        assert entry.neutral['observed_trap'] is True


def test_other_original_fault_is_diagnostic_not_a_target(world):
    world.commit(0)
    world.commit(1, fault=0x5678)
    world.control.allow_all()
    world.runner().drain()
    entry = world.pool.case('system:1')
    assert entry.original['classification'] == 'other_crash'
    assert entry.state == 'unavailable' and entry.reason == 'original-other-crash'
    assert [index for index, _, _ in world.control.calls] == [0]


def test_native_nonzero_exit_is_preserved_under_explicit_candidate_oracle(world):
    world.commit(0)
    world.commit(1, normal=True)
    world.control.modes[1] = native.Outcome('normal', 17)
    world.control.allow_all()
    world.runner(oracle=native.Oracle('normal', 17)).drain()
    entry = world.pool.case('system:1')
    assert entry.state == 'usable'
    assert entry.case.oracle.value == 17
    assert entry.neutral['outcome'] == {'kind': 'normal', 'value': 17}
    assert entry.neutral['alignment'] == 'normal'


@pytest.mark.parametrize('observed,state,reason', [
    (native.Outcome('qasan-crash', 0x1234), 'usable', None),
    (native.Outcome('qasan-crash', 0x5678), 'unavailable', 'neutral-fault-identity-drift'),
    (native.Outcome('qasan-normal'), 'unavailable', 'neutral-outcome-category-drift'),
    (native.Outcome('normal', 0), 'unavailable', 'neutral-outcome-category-drift'),
    ('site-miss', 'unavailable', 'neutral-site-miss'),
    ('timeout', 'truncated', 'timeout'),
    ('truncated', 'truncated', 'incomplete-capture'),
])
def test_qasan_target_requires_exact_neutral_fault_without_native_fallback(world, observed, state, reason):
    world.generation.manifest['qasan_system'] = {'source': str(world.root)}
    world.commit(0)
    world.commit(1)
    world.commit(2, normal=True)
    world.control.modes.update({0: observed, 1: native.Outcome('qasan-crash', 0x1234),
                               2: native.Outcome('qasan-normal')})
    world.control.allow_all()
    summary = world.runner(workers=2).drain()
    target = world.pool.case('system:0')
    assert target.state == state and target.reason == reason
    assert target.original['classification'] == 'target_crash'
    assert target.original['fault'] == 0x1234
    assert target.case.oracle == native.Oracle('qasan-normal', None, 'qasan-main-v2')
    assert target.neutral['alignment'] == ('exact-qasan-fault' if state == 'usable' else 'unavailable')
    assert target.neutral['cross_engine_fault_identity'] == 'same-engine'
    assert world.pool.case('system:1').state == 'usable'
    assert world.pool.case('system:2').state == 'usable'
    assert summary['completed'] == 3
    assert world.pool.counts()['targets'] == (2 if state == 'usable' else 1)
    assert world.pool.case('system:2').neutral['alignment'] == 'normal'


def test_cutoff_drains_started_only_and_explicit_resume_recovers_backlog(world):
    for index in range(3):
        world.commit(index)
    runner = world.runner(workers=2)
    runner.pump()
    world.control.entered(0)
    world.control.allow(0)
    result = runner.drain(cutoff=True)
    assert result['states'] == {'usable': 1, 'unstarted-at-cutoff': 2}
    runner.close()
    world.commit(3)
    assert world.pool.resume_pending() == 2
    resumed = world.runner(workers=2)
    world.control.allow_all()
    assert resumed.drain()['states'] == {'usable': 4}
    assert [index for index, _, _ in world.control.calls].count(0) == 1


def test_close_joins_workers_before_committing_observation(world, monkeypatch):
    from taosc_llm.incremental import warm

    world.commit(0)
    clock = SimpleNamespace(now=1.)
    monkeypatch.setattr(warm, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    runner = world.runner(execution_deadline=2.)
    runner.pump()
    world.control.entered(0)
    frozen = world.pool.case('system:0').case
    clock.now = 2.
    closing = threading.Event()
    shutdown = runner._executor.shutdown

    def owned_shutdown(**kwargs):
        closing.set()
        return shutdown(**kwargs)

    monkeypatch.setattr(runner._executor, 'shutdown', owned_shutdown)

    def release_during_close():
        assert closing.wait(5)
        world.control.allow(0)

    release = threading.Thread(target=release_during_close)
    release.start()
    try:
        runner.close()
    finally:
        world.control.allow_all()
        release.join(timeout=5)
    assert not release.is_alive()
    assert all(not thread.is_alive() for thread in runner._executor._threads)
    assert runner._futures == {}
    entry = world.pool.case('system:0')
    assert entry.state == 'usable' and entry.reason is None
    assert entry.case == frozen and frozen.timeout == 60
    assert world.pool.counts() == dict(system=1, function=0, targets=1, normals=0,
                                      representative_target=1, obligations=1, completed=1)


def test_close_records_cancelled_queue_admission_as_unstarted(world, monkeypatch):
    from concurrent.futures import Future

    for index in range(3):
        world.commit(index)
    runner = world.runner(workers=2)
    world.control.allow(0)
    runner.pump()
    _settled(runner, 0)
    runner._collect()
    queued = []

    def enqueue(*args):
        future = Future()
        queued.append(future)
        return future

    monkeypatch.setattr(runner._executor, 'submit', enqueue)
    runner.pump()
    assert len(queued) == 2
    for future in queued:
        assert future.cancel()
    runner.close()
    assert runner.summary()['states'] == {'usable': 1, 'unstarted-at-cutoff': 2}
    assert runner.summary()['completed'] == 1
    assert runner.summary()['in_flight'] == 0
    for index in (1, 2):
        entry = world.pool.case(f'system:{index}')
        assert entry.state == entry.reason == 'unstarted-at-cutoff'
        assert entry.evidence_id is None and not entry.neutral
    assert world.pool.counts()['completed'] == 3
    assert [index for index, _, _ in world.control.calls] == [0]
    assert world.pool.resume_pending() == 2
    assert world.pool.counts()['completed'] == 1


def test_many_warm_completions_update_counts_without_aggregate_scans(world):
    for index in range(12):
        world.commit(index, normal=index > 0)
    runner = world.runner(workers=3)
    world.control.allow_all()
    statements = []
    world.pool._connection.set_trace_callback(statements.append)
    try:
        runner.drain()
        assert world.pool.counts() == dict(system=12, function=0, targets=1, normals=11,
                                          representative_target=1, obligations=12, completed=12)
    finally:
        world.pool._connection.set_trace_callback(None)
    assert not any('GROUP BY' in sql.upper() for sql in statements)


@pytest.mark.parametrize('during', ['ingest', 'claim_pending'])
def test_deadline_during_admission_never_submits_new_work(world, monkeypatch, during):
    from taosc_llm.incremental import warm
    world.commit(0)
    world.commit(1)
    world.control.allow_all()
    clock = SimpleNamespace(now=1)
    monkeypatch.setattr(warm, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    runner = world.runner(deadline=2)
    owner = runner if during == 'ingest' else world.pool
    original = getattr(owner, during)
    def expire(*args, **kwargs):
        result = original(*args, **kwargs)
        clock.now = 2
        return result
    monkeypatch.setattr(owner, during, expire)
    result = runner.drain()
    assert world.control.calls == []
    assert result['states'] == {'unstarted-at-cutoff': 2}
    assert [entry.state for entry in world.pool.cases()] == ['unstarted-at-cutoff'] * 2


def test_follow_waits_for_completions_and_polls_idle_producer(world, monkeypatch):
    from taosc_llm.incremental import warm
    world.commit(0)
    world.control.allow_all()
    clock = SimpleNamespace(now=0)
    def idle(delay):
        assert world.pool.case('system:0').state == 'usable'
        clock.now += delay
        world.commit(1, normal=True)
        world.writer.close('cancelled')
    monkeypatch.setattr(warm, 'time', SimpleNamespace(monotonic=lambda: clock.now, sleep=idle))
    result = world.runner(workers=1, deadline=2).drain(follow=True)
    assert result['collection_closed'] and result['states'] == {'usable': 2}
    assert [index for index, _, _ in world.control.calls] == [0, 1]


def test_deadline_drains_only_work_already_submitted(world, monkeypatch):
    from taosc_llm.incremental import warm
    world.commit(0)
    world.commit(1)
    clock = SimpleNamespace(now=1)
    monkeypatch.setattr(warm, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    runner = world.runner(deadline=2)
    runner.pump()
    world.control.entered(0)
    clock.now = 2
    world.control.allow_all()
    result = runner.drain(follow=True)
    assert result['states'] == {'usable': 1, 'unstarted-at-cutoff': 1}
    assert [index for index, _, _ in world.control.calls] == [0]


@pytest.mark.parametrize('damage', ['identity', 'run', 'truncate'])
def test_source_or_cursor_failure_invalidates_pool_not_one_case(world, damage):
    world.commit(0)
    runner = world.runner()
    runner.ingest()
    if damage == 'identity':
        path = world.run / 'original-identity.json'
        value = json.loads(path.read_text())
        value['invocation'] = ['changed', '@@']
        path.write_text(json.dumps(value))
    elif damage == 'run':
        path = world.run / concrete.WATERMARK
        value = json.loads(path.read_text())
        value['run_id'] = 'another-producer'
        path.write_text(json.dumps(value))
    else:
        (world.run / 'minimizer.sbsv').write_bytes(concrete.HEADER)
    with pytest.raises(concrete.ConcreteError):
        runner.ingest()
    with pytest.raises(ValueError):
        world.pool.assert_valid()


def _group(*, crash=True, branch=0, source='guest-signal', fault=0x1234, hits=1):
    payload = wire.BINRADAR_GROUP_STRUCT.pack(
        0, wire.OUTCOME_CRASH if crash else wire.OUTCOME_NORMAL, 0,
        1 if crash and source == 'guest-signal' else 0, fault if crash else 0, hits, 1)
    packed = bytearray((hits + 3) // 4)
    for index in range(hits):
        packed[index // 4] |= branch << (2 * (index % 4))
    return payload + (struct.pack('<H', 11) if crash else b'') + bytes(packed) + b'\x00'


def _commits(path, indices=(2,), *, torn=None, baseline_fault=0x1234, branches=None,
             baseline_normal=False, baseline_certified=True, hits=1):
    branches = branches or {}
    with path.open('wb') as stream:
        wire._write_header(stream, wire.EvidenceKind.BINRADAR)
        for index in (1, *indices):
            if index == torn:
                stream.write(wire.FRAME_HEADER_STRUCT.pack(100, int(wire.RecordType.BINRADAR_ITERATION), 1))
                stream.write(b'partial')
                break
            wire._write_frame(stream, wire.RecordType.BINRADAR_ITERATION,
                              struct.pack('<II', index, 1) + _group(
                                  fault=baseline_fault if index == 1 else 0x1234,
                                  crash=not (index == 1 and baseline_normal),
                                  branch=branches.get(index, 0), hits=hits if index != 1 else 1),
                              wire.BINRADAR_ITERATION_TIMEOUT_EXCLUDED
                              if index != 1 or baseline_certified else 0)


def _function_pair_fixture(directory, binding, index=2, *, iteration=None, compressed=False, hits=1):
    iteration = index if iteration is None else iteration
    directory.mkdir(exist_ok=True)
    stem = f'iteration-{index:08d}-patch-00000000'
    suffix = '.brgc.zlib' if compressed else '.brgc'
    capture = directory / (stem + suffix)
    raw = codec.encode_capture(binding, [codec.Frame(binding.plan, 0, iteration, 0, regs=(0,) * 16)
                                         for _ in range(hits)])
    capture.write_bytes(zlib.compress(raw) if compressed else raw)
    branches = ','.join('0' for _ in range(hits))
    sidecar = directory / (stem + '.sbsv')
    sidecar.write_text(
        f'[binradar-feedback] [version 5] [iteration {index}] [patch 0] '
        f'[snapshot-file {capture.name}] [snapshot-count {hits}] [branches {branches}] '
        '[outcome crash] [fault-addr 1234] [fault-valid true] [fault-source guest-signal] '
        '[poc-fault-addr 1234] [poc-fault-valid true] [poc-fault-source guest-signal] '
        '[same-fault true] [result malicious] [mutation-writes 0] '
        '[fault-image none] [fault-image-offset 0] [poc-fault-image none] [poc-fault-image-offset 0] '
        '[finding-stopped false] [poc-finding-stopped false] [fault-signal 11] [poc-fault-signal 11] '
        '[fault-callee-image none] [fault-callee-offset 0] '
        '[poc-fault-callee-image none] [poc-fault-callee-offset 0]\n')
    return capture, sidecar


@pytest.fixture
def resident(world, monkeypatch):
    root = world.root / 'resident'
    root.mkdir()
    endpoint = root / 'replay.sock'
    endpoint.touch()  # Trusted fake client never opens this as a socket.
    metadata = {'schema_version': 1, 'generation_id': world.generation.generation_id,
                'resident_id': 'parent-a', 'execution_sha256': 'b' * 64,
                'model_sha256': 'c' * 64, 'verified': False}
    (root / 'gpe-run.json').write_text(json.dumps(metadata))
    state = {'ids': (2,), 'status_calls': 0, 'resident_id': 'parent-a',
             'execution_sha256': 'b' * 64, 'model_sha256': 'c' * 64}

    class Client:
        def __init__(self, endpoint, generation, *, timeout, deadline_monotonic):
            self.cached = None
            state['execution_deadline'] = deadline_monotonic

        def status(self, *, ready_only=False, compact=False):
            state['status_calls'] += 1
            self.cached = ResidentInventory(state['resident_id'], state['execution_sha256'],
                                            tuple(state['ids']), frozenset(state['ids']))
            return {**metadata, 'resident_id': state['resident_id'],
                    'execution_sha256': state['execution_sha256'],
                    'model_sha256': state['model_sha256'], 'state': 'ready',
                    'inventory_revision': len(state['ids']), 'retained_mutations': len(state['ids'])}

        def inventory(self):
            assert self.cached is not None
            return self.cached

    monkeypatch.setattr('taosc_llm.incremental.warm.GPEReplayClient', Client)
    _commits(root / 'binradar.br')
    paths = _function_pair_fixture(root / 'binradar-feedback', world.generation.binding)
    return SimpleNamespace(root=root, endpoint=endpoint, state=state, paths=paths, metadata=metadata)


def test_importer_resident_requests_share_operation_deadline(world, resident):
    import time
    deadline = time.monotonic() + 10
    report = import_functions(world.pool, resident.root, resident.endpoint, deadline=deadline)
    assert report['imported'] == ['function:parent-a:2']
    assert callable(resident.state['execution_deadline'])
    assert resident.state['execution_deadline']() == deadline


def test_admission_decodes_each_capture_once_and_reports_reference_full_evidence(world, resident, monkeypatch):
    from taosc_llm.incremental.evaluation import EpochEvaluator
    world.commit(0)
    world.control.allow_all()
    decoded = []
    read = codec.read_capture
    def counted(raw, binding, *args, **kwargs):
        if 'selected_id' in kwargs:  # encoder self-checks have no selector
            decoded.append((kwargs['selected_id'], kwargs['iteration']))
        return read(raw, binding, *args, **kwargs)
    monkeypatch.setattr(codec, 'read_capture', counted)
    world.runner().drain()
    import_functions(world.pool, resident.root, resident.endpoint)
    assert decoded == [(0, 0), (0, 2)]
    assert world.pool.verify()['ok']
    assert sorted(decoded) == [(0, 0), (0, 0), (0, 2), (0, 2)]
    epoch = world.pool.seal()
    with EpochEvaluator(world.pool, world.root / 'cache') as evaluator:
        report = evaluator.evaluate(epoch.epoch_id, 'if (false) goto error_handling;', execute=False)
        saved = evaluator._cache.db.execute('SELECT value FROM reports').fetchone()[0]
        assert json.loads(saved) == report
        assert all(key not in saved for key in ('producer_row', 'neutral_groups', 'sidecar', 'branches'))
    system, function = report['cases']
    assert system['original']['classification'] == 'target_crash'
    full = world.pool.case(function['case_id'], function['evidence_id'])
    assert full.neutral['sidecar']['branches'] == '0'
    assert full.original['neutral_groups'][0]['branches'] == [0]


def test_interrupted_import_resumes_existing_integer_limit_without_rebinding(world, resident):
    pool = world.pool
    oracle = native.Oracle('resident-normal', None)
    identity = native._identity([pool.context, 'FUNCTION', 'parent-a', 'b' * 64, 2, oracle.identity, 120])
    case = native.Case(pool.context, identity, 'FUNCTION', oracle, 120, 6144,
                       endpoint=resident.endpoint, resident_id='parent-a',
                       execution_sha256='b' * 64, mutation_id=2)
    case_id = 'function:parent-a:2'
    pool.admit_cases([{'case_id': case_id, 'case': case, 'original': {'attempt': 2},
                       'order': 2, 'representative': False}])
    pool.begin(case_id)
    result = import_functions(pool, resident.root, resident.endpoint, timeout=120.0)
    assert result['imported'] == [case_id]
    assert pool.load_recording(pool.case(case_id).evidence_id).case_identity == identity


def test_function_committed_join_uses_actual_selector_iteration_and_pins_parent(world, resident, monkeypatch):
    report = import_functions(world.pool, resident.root, resident.endpoint)
    assert report['imported'] == ['function:parent-a:2'] and report['gaps'] == []
    entry = world.pool.case('function:parent-a:2')
    assert entry.case.oracle == native.Oracle('resident-normal', None)
    record = world.pool.load_recording(entry.evidence_id)
    assert record.actual.iteration == 2 and record.actual.iteration != 0
    assert record.outcome == native.Outcome('resident-target-crash')
    assert entry.original['reference']['source'] == 'guest-signal'
    assert resident.state['status_calls'] == 1
    def no_scan(*args, **kwargs):
        pytest.fail('completed READY import reread the mutation corpus')
    with monkeypatch.context() as patch:
        patch.setattr(wire, 'read_binradar', no_scan)
        patch.setattr(world.pool, 'cases', no_scan)
        again = import_functions(world.pool, resident.root, resident.endpoint, timeout=120.0)
        assert again['imported'] == [] and resident.state['status_calls'] == 2
    assert world.pool.case(entry.case_id).evidence_id == entry.evidence_id
    with pytest.raises(ValueError, match='identity changed'):
        import_functions(world.pool, resident.root, resident.endpoint, timeout=120.5)


@pytest.mark.parametrize('damage,reason', [
    ('missing-sidecar', 'missing-function-sidecar'),
    ('missing-capture', 'missing-or-ambiguous-function-capture'),
    ('truncated-sidecar', 'incomplete-function-sidecar'),
    ('truncated-capture', 'truncated-function-capture'),
    ('vector', 'function-independent-vector-mismatch'),
    ('reference', 'function-sidecar-reference-mismatch'),
    ('selector', 'capture selector mismatch'),
])
def test_function_gaps_are_case_local_and_never_files_alone(world, resident, damage, reason):
    resident.state['ids'] = (2, 3)
    _commits(resident.root / 'binradar.br', (2, 3))
    _function_pair_fixture(resident.root / 'binradar-feedback', world.generation.binding, 3,
                           compressed=True)
    capture, sidecar = resident.paths
    if damage == 'missing-sidecar':
        sidecar.unlink()
    elif damage == 'missing-capture':
        capture.unlink()
    elif damage == 'truncated-sidecar':
        sidecar.write_bytes(b'[binradar-feedback] [version 5]')
    elif damage == 'truncated-capture':
        capture.write_bytes(capture.read_bytes()[:-1])
    elif damage == 'vector':
        sidecar.write_text(sidecar.read_text().replace('[branches 0]', '[branches 1]'))
    elif damage == 'reference':
        sidecar.write_text(sidecar.read_text().replace('[poc-fault-addr 1234]', '[poc-fault-addr 5678]')
                           .replace('[same-fault true]', '[same-fault false]')
                           .replace('[result malicious]', '[result ignored]'))
    elif damage == 'selector':
        # Mixed actual publication iterations cannot form one recording.
        capture.write_bytes(codec.encode_capture(world.generation.binding, [
            codec.Frame(world.generation.plan, 0, 17, 0, regs=(0,) * 16),
            codec.Frame(world.generation.plan, 0, 18, 0, regs=(0,) * 16)]))
    report = import_functions(world.pool, resident.root, resident.endpoint)
    assert report['imported'] == ['function:parent-a:3']
    damaged = world.pool.case('function:parent-a:2')
    assert damaged.state in ('unavailable', 'truncated')
    assert reason in damaged.reason
    assert world.pool.case('function:parent-a:3').state == 'usable'
    assert resident.state['status_calls'] == 1


def test_orphan_pair_cannot_admit_function_evidence_and_torn_commit_is_a_gap(world, resident):
    resident.state['ids'] = (2, 4)
    _commits(resident.root / 'binradar.br', (2, 4), torn=4)
    _function_pair_fixture(resident.root / 'binradar-feedback', world.generation.binding, 4)
    _function_pair_fixture(resident.root / 'binradar-feedback', world.generation.binding, 9)
    report = import_functions(world.pool, resident.root, resident.endpoint)
    assert report['imported'] == ['function:parent-a:2']
    assert world.pool.case('function:parent-a:4').reason == 'function-missing-committed-frame'
    assert [entry.case_id for entry in world.pool.cases(domain='FUNCTION')] == [
        'function:parent-a:2', 'function:parent-a:4']


@pytest.mark.parametrize('field', ['resident_id', 'execution_sha256', 'model_sha256'])
def test_stale_resident_run_identity_cannot_create_function_cases(world, resident, field):
    resident.state[field] = 'foreign-parent-or-model'
    with pytest.raises(ValueError, match='identity mismatch'):
        import_functions(world.pool, resident.root, resident.endpoint)
    assert list(world.pool.cases(domain='FUNCTION')) == []


def test_function_oracle_is_attempt_one_not_original_concrete_fault(world, resident):
    _commits(resident.root / 'binradar.br', baseline_fault=0x5678)
    report = import_functions(world.pool, resident.root, resident.endpoint)
    assert report['imported'] == []
    assert world.pool.case('function:parent-a:2').reason == 'function-sidecar-reference-mismatch'


@pytest.mark.parametrize('missing', ['fault', 'timeout-certification'])
def test_function_attempt_one_cannot_supply_missing_fault_oracle(world, resident, missing):
    _commits(resident.root / 'binradar.br', baseline_normal=missing == 'fault',
             baseline_certified=missing != 'timeout-certification')
    with pytest.raises(ValueError, match='typed attempt-1 native fault oracle'):
        import_functions(world.pool, resident.root, resident.endpoint)
    assert list(world.pool.cases(domain='FUNCTION')) == []


def test_legacy_completed_admission_runs_once_and_reports_closure(world, monkeypatch):
    world.commit(0)
    terminal = b'[minimizer] [done]\n'
    with (world.run / 'minimizer.sbsv').open('ab') as stream:
        stream.write(terminal)
    world.writer.append(terminal)
    world.writer.close('done')
    (world.run / concrete.WATERMARK).unlink()
    root = world.root / 'legacy-generation'
    root.mkdir()
    generation = _generation(root, world.run)
    calls = []
    completed = concrete.completed_rows

    def admit(*args, **kwargs):
        calls.append(True)
        return completed(*args, **kwargs)

    monkeypatch.setattr(concrete, 'completed_rows', admit)
    with EvidencePool(world.root / 'legacy-pool', generation, create=True) as pool:
        with WarmRunner(pool, world.run) as runner:
            assert runner.ingest() == ['system:0']
            assert runner.ingest() == []
            assert runner.summary()['collection_closed'] is True
            assert runner.summary()['closure_reason'] == 'done'
            assert calls == [True]
            with (world.run / 'minimizer.sbsv').open('ab') as stream:
                stream.write(b'[diagnostic] changed after closure\n')
            with pytest.raises(concrete.ConcreteError, match='changed after admission'):
                runner.ingest()
            with pytest.raises(ValueError):
                pool.assert_valid()


@pytest.mark.parametrize('failure', ['io', 'sqlite', 'metadata'])
@pytest.mark.parametrize('initial', [False, True])
def test_failed_admission_rolls_back_cursor_and_retries_same_runner(world, monkeypatch, failure, initial):
    import errno
    import sqlite3

    world.commit(0)
    runner = world.runner()
    if initial:
        runner.ingest()
    boundary = world.pool.metadata('concrete_boundary')
    world.commit(1)
    world.commit(2, normal=True)
    write = world.pool._write_metadata
    error = {'io': OSError(errno.ENOSPC, 'controlled full device'),
             'sqlite': sqlite3.OperationalError('controlled database failure'),
             'metadata': ValueError('controlled metadata validation')}[failure]

    def fail(values):
        write(values)
        raise error

    with monkeypatch.context() as patch:
        patch.setattr(world.pool, '_write_metadata', fail)
        with pytest.raises(type(error), match='controlled'):
            runner.ingest()
    world.pool.assert_valid()
    assert world.pool.metadata('concrete_boundary') == boundary
    expected = ['system:0'] if initial else []
    assert [entry.case_id for entry in world.pool.cases()] == expected
    assert runner.ingest() == (['system:1', 'system:2'] if initial else
                               ['system:0', 'system:1', 'system:2'])
    assert runner.ingest() == []
    assert runner.summary()['states'] == {'pending': 3}


def test_wrapped_enospc_after_partial_reader_progress_is_retryable(world, monkeypatch):
    import errno

    world.commit(0)
    runner = world.runner()
    runner.ingest()
    world.commit(1)
    world.commit(2)
    digest = concrete._sha256

    def fail(path):
        if path.name == '2_input':
            raise OSError(errno.ENOSPC, 'controlled reader failure')
        return digest(path)

    with monkeypatch.context() as patch:
        patch.setattr(concrete, '_sha256', fail)
        with pytest.raises(concrete.ConcreteError, match='controlled reader failure'):
            runner.ingest()
    world.pool.assert_valid()
    assert runner.ingest() == ['system:1', 'system:2']
    assert [entry.case_id for entry in world.pool.cases()] == ['system:0', 'system:1', 'system:2']


def test_transient_producer_metadata_decode_failure_does_not_invalidate(world):
    world.commit(0)
    runner = world.runner()
    runner.ingest()
    path = world.run / concrete.WATERMARK
    saved = path.read_bytes()
    path.write_bytes(b'{')
    with pytest.raises(concrete.ConcreteError, match='invalid concrete metadata'):
        runner.ingest()
    world.pool.assert_valid()
    path.write_bytes(saved)
    assert runner.ingest() == []
    world.commit(1)
    assert runner.ingest() == ['system:1']


def test_wrong_caller_path_cannot_invalidate_existing_source(world):
    world.commit(0)
    runner = world.runner()
    runner.ingest()
    other = world.root / 'wrong-source'
    other.mkdir()
    with pytest.raises(ValueError, match='another concrete source path'):
        WarmRunner(world.pool, other)
    world.pool.assert_valid()
    world.commit(1)
    assert runner.ingest() == ['system:1']


@pytest.mark.parametrize('arguments', [
    {'workers': 0}, {'timeout': -1}, {'memory_mb': 0}, {'deadline': float('inf')},
    {'oracle': native.Oracle('resident-normal', None)},
])
def test_invalid_warm_arguments_do_not_invalidate_pool(world, arguments):
    with pytest.raises(ValueError):
        WarmRunner(world.pool, world.run, **arguments)
    world.pool.assert_valid()
    world.commit(0)
    assert world.runner().ingest() == ['system:0']


def test_startup_counts_do_not_hydrate_cases_without_stream_cursor(world):
    import sqlite3

    world.commit(0)
    case = world.pool.evaluator.system_case(world.run / 'minimized' / '0_input')
    world.pool.admit_cases([{'case_id': 'system:0', 'case': case, 'original': {},
                            'order': 0, 'representative': True}])

    def scalar_only(action, table, column, database, trigger):
        if action == sqlite3.SQLITE_READ and table == 'cases' and column.endswith('_json'):
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    world.pool._connection.set_authorizer(scalar_only)
    try:
        runner = world.runner()
        assert runner.summary()['states'] == {'pending': 1}
    finally:
        world.pool._connection.set_authorizer(lambda *args: sqlite3.SQLITE_OK)


def test_unretained_attempts_are_counted_without_case_or_epoch_bloat(world, resident, monkeypatch):
    resident.state['ids'] = (2, 6)
    _commits(resident.root / 'binradar.br', (2, 3, 4, 5))
    queried = []
    status = world.pool._case_status

    def indexed(case_id):
        queried.append(case_id)
        return status(case_id)

    monkeypatch.setattr(world.pool, '_case_status', indexed)
    report = import_functions(world.pool, resident.root, resident.endpoint)
    assert report['discarded_unretained'] == 3
    assert report['imported'] == ['function:parent-a:2']
    assert report['gaps'] == [{'case_id': 'function:parent-a:6',
                               'reason': 'function-missing-committed-frame'}]
    assert set(queried) == {'function:parent-a:2', 'function:parent-a:6'}
    assert [entry.case_id for entry in world.pool.cases()] == ['function:parent-a:2', 'function:parent-a:6']
    epoch = world.pool.seal()
    assert epoch.function_ids == ('function:parent-a:2',)
    assert [row['case_id'] for row in epoch.exclusions] == ['function:parent-a:6']
    assert world.pool.metadata('function_import:parent-a')['discarded_unretained'] == 3

    with monkeypatch.context() as patch:
        patch.setattr(wire, 'read_binradar', lambda *args: pytest.fail('completed import reread frames'))
        again = import_functions(world.pool, resident.root, resident.endpoint)
    assert again['imported'] == again['gaps'] == []
    assert again['discarded_unretained'] == 3
    assert world.pool.seal().epoch_id == epoch.epoch_id

    _commits(resident.root / 'binradar.br', (2, 3, 4, 5, 7))
    changed = import_functions(world.pool, resident.root, resident.endpoint)
    assert changed['imported'] == changed['gaps'] == []
    assert changed['discarded_unretained'] == 4
    assert world.pool._connection.execute('SELECT COUNT(*) FROM observations').fetchone()[0] == 2


def test_function_ticks_bound_unretained_frames_and_preserve_ready_snapshot(world, resident, monkeypatch):
    from taosc_llm.incremental.warm import _function_batches

    resident.state['ids'] = (1000,)
    _commits(resident.root / 'binradar.br', tuple(range(2, 302)))
    inventory = ResidentInventory('parent-a', 'b' * 64, (1000,), frozenset((1000,)))
    read = wire.read_binradar
    seen = []

    def tracked(path):
        for frame in read(path):
            seen.append(frame.iteration)
            yield frame

    monkeypatch.setattr(wire, 'read_binradar', tracked)
    batches = _function_batches(world.pool, resident.root, resident.endpoint,
        timeout=120, deadline=None, ready=(resident.metadata, inventory), batch_seconds=10)
    try:
        assert next(batches) == (0, 0)
        assert len(seen) == 128  # Includes attempt-1 baseline admission.
        assert not world.pool._connection.in_transaction
        previous = len(seen)
        assert next(batches) == (0, 0)
        assert len(seen) - previous == 128
        assert resident.state['status_calls'] == 0
        assert world.pool.counts()['obligations'] == 0
    finally:
        batches.close()
    assert not world.pool._connection.in_transaction
    assert world.pool.metadata('function_import:parent-a') is None
    report = import_functions(world.pool, resident.root, resident.endpoint)
    assert report['discarded_unretained'] == 300
    assert report['gaps'] == [{'case_id': 'function:parent-a:1000',
                               'reason': 'function-missing-committed-frame'}]
    assert world.pool.counts()['completed'] == world.pool.counts()['obligations'] == 1
    assert world.pool.metadata('function_import:parent-a') is not None


def test_function_ticks_bound_inventory_hashing_and_keep_standalone_receipt_identity(world, resident, monkeypatch):
    from taosc_llm.incremental import warm

    ids = tuple(range(2, 262))
    resident.state['ids'] = ids
    inventory = ResidentInventory('parent-a', 'b' * 64, ids, frozenset(ids))
    clock = SimpleNamespace(now=0.)

    def advancing_clock():
        clock.now += .001
        return clock.now

    with monkeypatch.context() as patch:
        patch.setattr(warm, 'time', SimpleNamespace(monotonic=advancing_clock))
        batches = warm._function_batches(world.pool, resident.root, resident.endpoint,
            timeout=120, deadline=None, ready=(resident.metadata, inventory), batch_seconds=.02)
        assert next(batches) == (0, 0)
        assert next(batches) == (0, 0)
        assert world.pool.counts()['obligations'] == 0
        assert not world.pool._connection.in_transaction
        while True:
            try:
                next(batches)
            except StopIteration as done:
                report = done.value
                break
    assert report['imported'] == ['function:parent-a:2']
    assert len(report['gaps']) == 259
    monkeypatch.setattr(wire, 'read_binradar',
                        lambda *args: pytest.fail('cooperative receipt identity differs from standalone'))
    again = import_functions(world.pool, resident.root, resident.endpoint)
    assert again['imported'] == again['gaps'] == []


def test_function_tick_elapsed_budget_commits_and_resumes_without_duplicate_observations(
        world, resident, monkeypatch):
    from taosc_llm.incremental import warm

    ids = tuple(range(2, 12))
    resident.state['ids'] = ids
    _commits(resident.root / 'binradar.br', ids)
    clock = SimpleNamespace(now=0.)
    finish = world.pool._finish

    def timed_finish(case_id, **kwargs):
        result = finish(case_id, **kwargs)
        clock.now += .011
        return result

    with monkeypatch.context() as patch:
        patch.setattr(warm, 'time', SimpleNamespace(monotonic=lambda: clock.now))
        patch.setattr(world.pool, '_finish', timed_finish)
        batches = warm._function_batches(world.pool, resident.root, resident.endpoint,
            timeout=120, deadline=None, batch_seconds=.02)
        assert next(batches) == (1, 2)
        assert world.pool.counts()['obligations'] == world.pool.counts()['completed'] == 2
        assert not world.pool._connection.in_transaction
        saved = world.pool.case('function:parent-a:2').evidence_id
        batches.close()
    assert world.pool.metadata('function_import:parent-a') is None
    report = import_functions(world.pool, resident.root, resident.endpoint)
    assert report['imported'] == []
    assert [gap['case_id'] for gap in report['gaps']] == [f'function:parent-a:{i}' for i in range(4, 12)]
    assert world.pool.case('function:parent-a:2').evidence_id == saved
    assert world.pool._connection.execute('SELECT COUNT(*) FROM observations').fetchone()[0] == len(ids)


def test_function_ticks_return_summary_only_after_completed_receipt(world, resident):
    from taosc_llm.incremental.warm import _function_batches

    batches = _function_batches(world.pool, resident.root, resident.endpoint,
                                timeout=120, deadline=None, batch_seconds=.02)
    assert next(batches) == (1, 1)
    assert world.pool.metadata('function_import:parent-a') is None
    assert not world.pool._connection.in_transaction
    with pytest.raises(StopIteration) as done:
        next(batches)
    assert done.value.value['imported'] == ['function:parent-a:2']
    assert world.pool.metadata('function_import:parent-a') is not None


@pytest.mark.parametrize('committed,transactions', [(True, 4), (False, 5)])
def test_function_import_batches_usable_and_gap_transactions(world, resident, committed, transactions):
    ids = tuple(range(2, 262))
    resident.state['ids'] = ids
    _commits(resident.root / 'binradar.br', ids if committed else (2,))
    statements = []
    world.pool._connection.set_trace_callback(statements.append)
    try:
        report = import_functions(world.pool, resident.root, resident.endpoint)
    finally:
        world.pool._connection.set_trace_callback(None)
    assert report['imported'] == ['function:parent-a:2']
    assert len(report['gaps']) == 259
    assert sum(sql == 'BEGIN IMMEDIATE' for sql in statements) == transactions
    assert sum(sql == 'COMMIT' for sql in statements) == transactions
    assert not any(sql.startswith('SAVEPOINT') for sql in statements)
    assert not any('GROUP BY' in sql.upper() or 'json_extract' in sql.lower() for sql in statements)
    assert world.pool.counts() == dict(system=0, function=1, targets=0, normals=0,
                                      representative_target=0, obligations=260, completed=260)
    reason = 'missing-function-sidecar' if committed else 'function-missing-committed-frame'
    assert world.pool.case('function:parent-a:261').reason == reason


def test_function_batch_failure_rolls_back_only_incomplete_batch_and_resumes(world, resident, monkeypatch):
    import sqlite3

    ids = tuple(range(2, 132))
    resident.state['ids'] = ids
    _commits(resident.root / 'binradar.br', ids)
    finish = world.pool._finish

    def fail(case_id, **kwargs):
        result = finish(case_id, **kwargs)
        if case_id == 'function:parent-a:131':
            raise sqlite3.OperationalError('controlled batch failure')
        return result

    with monkeypatch.context() as patch:
        patch.setattr(world.pool, '_finish', fail)
        with pytest.raises(sqlite3.OperationalError, match='controlled batch failure'):
            import_functions(world.pool, resident.root, resident.endpoint)
    world.pool.assert_valid()
    assert world.pool.metadata('function_import:parent-a') is None
    assert world.pool._case_status('function:parent-a:129')[1] == 'unavailable'
    assert world.pool._case_status('function:parent-a:130') is None
    assert world.pool._case_status('function:parent-a:131') is None
    saved = world.pool.case('function:parent-a:2').evidence_id
    report = import_functions(world.pool, resident.root, resident.endpoint)
    assert report['imported'] == []
    assert [row['case_id'] for row in report['gaps']] == ['function:parent-a:130', 'function:parent-a:131']
    assert world.pool.case('function:parent-a:2').evidence_id == saved
    assert world.pool._connection.execute('SELECT COUNT(*) FROM observations').fetchone()[0] == 130
    assert world.pool.metadata('function_import:parent-a') is not None


def test_function_deadline_preserves_committed_batches_without_receipt(world, resident, monkeypatch):
    from taosc_llm.incremental import warm
    ids = tuple(range(2, 132))
    resident.state['ids'] = ids
    _commits(resident.root / 'binradar.br', ids)
    clock = SimpleNamespace(now=0.0)
    finish = world.pool._finish
    def finish_then_expire(case_id, **kwargs):
        result = finish(case_id, **kwargs)
        if case_id == 'function:parent-a:130':
            clock.now = 1.0
        return result
    with monkeypatch.context() as patch:
        patch.setattr(warm, 'time', SimpleNamespace(monotonic=lambda: clock.now))
        patch.setattr(world.pool, '_finish', finish_then_expire)
        with pytest.raises(ValueError, match='function-import-admission-deadline'):
            import_functions(world.pool, resident.root, resident.endpoint, deadline=1)
    assert world.pool.metadata('function_import:parent-a') is None
    assert world.pool._case_status('function:parent-a:129')[1] == 'unavailable'
    assert world.pool._case_status('function:parent-a:130') is None
    again = import_functions(world.pool, resident.root, resident.endpoint)
    assert [row['case_id'] for row in again['gaps']] == ['function:parent-a:130', 'function:parent-a:131']
    assert world.pool.metadata('function_import:parent-a') is not None


def test_failed_function_receipt_does_not_repeat_finished_observations(world, resident, monkeypatch):
    import sqlite3

    write = world.pool._write_metadata

    def fail(values):
        write(values)
        if any(name.startswith('function_import:') for name, _ in values):
            raise sqlite3.OperationalError('controlled receipt failure')

    with monkeypatch.context() as patch:
        patch.setattr(world.pool, '_write_metadata', fail)
        with pytest.raises(sqlite3.OperationalError, match='controlled receipt failure'):
            import_functions(world.pool, resident.root, resident.endpoint)
    world.pool.assert_valid()
    saved = world.pool.case('function:parent-a:2').evidence_id
    assert world.pool.metadata('function_import:parent-a') is None
    again = import_functions(world.pool, resident.root, resident.endpoint)
    assert again['imported'] == again['gaps'] == []
    assert world.pool.case('function:parent-a:2').evidence_id == saved
    assert world.pool._connection.execute('SELECT COUNT(*) FROM observations').fetchone()[0] == 1


def test_failed_warm_completion_commit_reuses_finished_future(world, monkeypatch):
    import sqlite3

    world.commit(0)
    runner = world.runner()
    runner.pump()
    world.control.allow(0)
    _settled(runner, 0)
    connection = world.pool._connection

    class FailedCommit:
        def __getattr__(self, name):
            return getattr(connection, name)

        def commit(self):
            raise sqlite3.OperationalError('controlled completion commit failure')

    with monkeypatch.context() as patch:
        patch.setattr(world.pool, '_connection', FailedCommit())
        with pytest.raises(sqlite3.OperationalError, match='controlled completion commit failure'):
            runner.pump()
    world.pool.assert_valid()
    assert world.pool.case('system:0').state == 'started'
    assert world.pool.case('system:0').evidence_id is None
    assert runner.pump()['states'] == {'usable': 1}
    assert [index for index, _, _ in world.control.calls] == [0]
    assert world.pool._connection.execute('SELECT COUNT(*) FROM observations').fetchone()[0] == 1


def test_resumed_startup_io_failure_preserves_healthy_pool(world, monkeypatch):
    import errno

    world.commit(0)
    runner = world.runner()
    runner.ingest()
    reader = concrete._json

    def fail(path):
        if path.name == concrete.WATERMARK:
            try:
                raise OSError(errno.ENOSPC, 'controlled startup failure')
            except OSError as exc:
                raise concrete.ConcreteError('controlled wrapped startup failure') from exc
        return reader(path)

    with monkeypatch.context() as patch:
        patch.setattr(concrete, '_json', fail)
        with pytest.raises(concrete.ConcreteError, match='controlled wrapped startup failure'):
            WarmRunner(world.pool, world.run)
    world.pool.assert_valid()
    assert world.runner().ingest() == []


def test_function_import_preserves_compressed_capture_and_decompresses_once(world, resident, monkeypatch):
    from taosc_llm.incremental import store, warm

    resident.paths[0].unlink()
    _commits(resident.root / 'binradar.br', hits=128)
    capture, _ = _function_pair_fixture(resident.root / 'binradar-feedback', world.generation.binding,
                                        compressed=True, hits=128)
    physical = capture.read_bytes()
    decoded = []
    decompress = warm.decompress_capture_bytes

    def counted(data):
        decoded.append(data)
        return decompress(data)

    with monkeypatch.context() as patch:
        patch.setattr(warm, 'decompress_capture_bytes', counted)
        patch.setattr(store, 'encode_capture_bytes',
                      lambda *args: pytest.fail('import recompressed an existing producer stream'))
        report = import_functions(world.pool, resident.root, resident.endpoint)
    assert report['imported'] == ['function:parent-a:2']
    assert decoded == [physical]
    entry = world.pool.case('function:parent-a:2')
    row = world.pool._connection.execute('SELECT recording_json,capture FROM observations WHERE evidence_id=?',
                                         (entry.evidence_id,)).fetchone()
    assert json.loads(row[0])['capture_codec'] == 'zlib'
    assert row[1] == physical
    restored = world.pool.load_recording(entry.evidence_id)
    assert restored.capture == decompress(physical)
    assert restored.branch_log.branches == (0,) * 128
    assert replace(restored).fingerprint == restored.fingerprint


def _live_batches(pool, resident, ids, *, status=None, **kwargs):
    from taosc_llm.incremental.warm import _function_batches

    ids = tuple(ids)
    inventory = ResidentInventory('parent-a', 'b' * 64, ids, frozenset(ids))
    pinned = {**resident.metadata, 'state': 'generating', 'replay_available': True,
              'mutation_ids': list(ids), 'inventory_revision': len(ids)}
    if status is not None:
        pinned.update(status)
    return _function_batches(pool, resident.root, resident.endpoint,
        timeout=120, deadline=None, ready=(pinned, inventory), live=True, **kwargs)


def _completed_function_prefix(batches):
    while True:
        try:
            next(batches)
        except StopIteration as done:
            return done.value


def _append_function_commits(path, ids):
    with path.open('ab') as stream:
        for index in ids:
            wire._write_frame(stream, wire.RecordType.BINRADAR_ITERATION,
                struct.pack('<II', index, 1) + _group(),
                wire.BINRADAR_ITERATION_TIMEOUT_EXCLUDED)


def test_live_function_generating_without_closure_imports_exact_native_pair(world, resident):
    (resident.root / 'gpe-run.json').unlink()
    report = _completed_function_prefix(_live_batches(world.pool, resident, (2,)))
    assert report['imported'] == ['function:parent-a:2']
    assert report['gaps'] == []
    assert report['prefix_complete'] and report['inventory_revision'] == 1
    entry = world.pool.case('function:parent-a:2')
    assert entry.original['model_sha256'] == 'c' * 64
    assert world.pool.load_recording(entry.evidence_id).actual.iteration == 2
    assert world.pool.metadata('function_cursor:parent-a')['revision'] == 1
    assert world.pool.metadata('function_import:parent-a') is None
    assert resident.state['status_calls'] == 0


def test_live_function_zero_revision_needs_neither_closure_nor_log(world, resident, monkeypatch):
    (resident.root / 'gpe-run.json').unlink()
    (resident.root / 'binradar.br').unlink()
    report = _completed_function_prefix(_live_batches(world.pool, resident, ()))
    assert report['retained'] == report['inventory_revision'] == 0
    assert report['imported'] == report['gaps'] == []
    assert report['prefix_complete']
    assert world.pool.counts()['obligations'] == 0
    cursor = world.pool.metadata('function_cursor:parent-a')
    assert cursor['revision'] == 0 and cursor['baseline'] is None
    monkeypatch.setattr(world.pool, 'set_metadata',
                        lambda *args: pytest.fail('idle empty prefix rewrote its cursor'))
    assert _completed_function_prefix(_live_batches(world.pool, resident, ())) == report


def test_live_function_growth_seeks_new_sparse_interval_after_pool_resume(world, resident, monkeypatch):
    (resident.root / 'gpe-run.json').unlink()
    parsed = []
    parse = wire._parse_binradar_iteration

    def counted(payload, version):
        frame = parse(payload, version)
        parsed.append(frame.iteration)
        return frame

    monkeypatch.setattr(wire, '_parse_binradar_iteration', counted)
    first = _completed_function_prefix(_live_batches(world.pool, resident, (2,)))
    assert first['imported'] == ['function:parent-a:2'] and parsed == [1, 2]
    saved = world.pool.case('function:parent-a:2').evidence_id
    _append_function_commits(resident.root / 'binradar.br', (3, 5, 8))
    _function_pair_fixture(resident.root / 'binradar-feedback', world.generation.binding, 8)
    world.pool.close()
    with EvidencePool(world.root / 'pool', world.generation) as resumed:
        second = _completed_function_prefix(_live_batches(resumed, resident, (2, 8)))
        assert second['imported'] == ['function:parent-a:8']
        assert second['discarded_unretained'] == 2 and second['gaps'] == []
        assert parsed == [1, 2, 3, 5, 8]
        assert resumed.case('function:parent-a:2').evidence_id == saved
        assert resumed._connection.execute('SELECT COUNT(*) FROM observations').fetchone()[0] == 2
        monkeypatch.setattr(wire, '_parse_binradar_iteration',
                            lambda *args: pytest.fail('unchanged prefix reread historical frames'))
        again = _completed_function_prefix(_live_batches(resumed, resident, (2, 8)))
        assert again['imported'] == again['gaps'] == []
        assert again['discarded_unretained'] == 2


def test_live_function_frozen_prefix_excludes_later_retention_and_preserves_its_frame(world, resident):
    _append_function_commits(resident.root / 'binradar.br', (4,))
    _function_pair_fixture(resident.root / 'binradar-feedback', world.generation.binding, 4)
    batches = _live_batches(world.pool, resident, (2,))
    assert next(batches) == (1, 1)
    # Both inventory and file can grow while this exact prefix is suspended.
    resident.state['ids'] = (2, 4, 7)
    _append_function_commits(resident.root / 'binradar.br', (7,))
    _function_pair_fixture(resident.root / 'binradar-feedback', world.generation.binding, 7)
    report = _completed_function_prefix(batches)
    assert report['retained'] == 1 and report['imported'] == ['function:parent-a:2']
    assert world.pool._case_status('function:parent-a:4') is None
    assert world.pool._case_status('function:parent-a:7') is None
    assert world.pool.metadata('function_cursor:parent-a')['previous_iteration'] == 2
    grown = _completed_function_prefix(_live_batches(world.pool, resident, (2, 4, 7)))
    assert grown['imported'] == ['function:parent-a:4', 'function:parent-a:7']
    assert grown['discarded_unretained'] == 0


def test_live_function_unretained_torn_tail_and_orphan_pairs_never_create_cases(world, resident):
    path = resident.root / 'binradar.br'
    _commits(path, (2, 4), torn=4)
    _function_pair_fixture(resident.root / 'binradar-feedback', world.generation.binding, 4)
    _function_pair_fixture(resident.root / 'binradar-feedback', world.generation.binding, 9)
    first = _completed_function_prefix(_live_batches(world.pool, resident, (2,)))
    cursor = world.pool.metadata('function_cursor:parent-a')
    assert first['imported'] == ['function:parent-a:2']
    assert world.pool._case_status('function:parent-a:4') is None
    second = _completed_function_prefix(_live_batches(world.pool, resident, (2, 4)))
    assert second['imported'] == []
    assert second['gaps'] == [{'case_id': 'function:parent-a:4',
                               'reason': 'function-missing-committed-frame'}]
    assert world.pool.metadata('function_cursor:parent-a')['offset'] == cursor['offset']
    assert world.pool._case_status('function:parent-a:9') is None
    # Completing the old torn tail must not retry a completed gap or count it
    # as unretained when a genuinely new retained obligation arrives.
    with path.open('r+b') as stream:
        stream.truncate(cursor['offset'])
    _append_function_commits(path, (4, 6))
    _function_pair_fixture(resident.root / 'binradar-feedback', world.generation.binding, 6)
    third = _completed_function_prefix(_live_batches(world.pool, resident, (2, 4, 6)))
    assert third['imported'] == ['function:parent-a:6']
    assert third['discarded_unretained'] == 0
    assert world.pool.case('function:parent-a:4').state == 'unavailable'
    assert world.pool._connection.execute('SELECT COUNT(*) FROM observations').fetchone()[0] == 3


def test_live_function_missing_sidecar_is_a_case_gap_without_blocking_next_retention(world, resident):
    _append_function_commits(resident.root / 'binradar.br', (5,))
    _function_pair_fixture(resident.root / 'binradar-feedback', world.generation.binding, 5)
    resident.paths[1].unlink()
    report = _completed_function_prefix(_live_batches(world.pool, resident, (2, 5)))
    assert report['imported'] == ['function:parent-a:5']
    assert report['gaps'] == [{'case_id': 'function:parent-a:2', 'reason': 'missing-function-sidecar'}]
    assert world.pool.metadata('function_cursor:parent-a')['revision'] == 2


@pytest.mark.parametrize('field', ['resident_id', 'execution_sha256', 'model_sha256'])
def test_live_function_status_and_closure_must_identify_same_parent(world, resident, field):
    with pytest.raises(ValueError, match='identity mismatch'):
        _completed_function_prefix(_live_batches(world.pool, resident, (2,),
            status={field: 'another-parent-or-model'}))
    assert world.pool.counts()['obligations'] == 0
    assert world.pool.metadata('function_cursor:parent-a') is None


def test_live_function_model_and_inventory_prefix_cannot_change_after_admission(world, resident):
    (resident.root / 'gpe-run.json').unlink()
    _completed_function_prefix(_live_batches(world.pool, resident, (2,)))
    with pytest.raises(ValueError, match='identity changed'):
        _completed_function_prefix(_live_batches(world.pool, resident, (2,),
            status={'model_sha256': 'd' * 64}))
    with pytest.raises(ValueError, match='identity changed'):
        _completed_function_prefix(_live_batches(world.pool, resident, (3, 4)))
    assert world.pool.metadata('function_cursor:parent-a')['revision'] == 1
    assert world.pool.counts()['obligations'] == 1


@pytest.mark.parametrize('missing', ['fault', 'timeout-certification'])
def test_live_function_requires_typed_native_baseline_without_closure(world, resident, missing):
    (resident.root / 'gpe-run.json').unlink()
    _commits(resident.root / 'binradar.br', baseline_normal=missing == 'fault',
             baseline_certified=missing != 'timeout-certification')
    with pytest.raises(ValueError, match='typed attempt-1 native fault oracle'):
        _completed_function_prefix(_live_batches(world.pool, resident, (2,)))
    assert world.pool.counts()['obligations'] == 0
    assert world.pool.metadata('function_cursor:parent-a') is None


def test_live_function_ticks_bound_unretained_frames_and_resume_without_history(world, resident, monkeypatch):
    _commits(resident.root / 'binradar.br', tuple(range(2, 302)))
    _function_pair_fixture(resident.root / 'binradar-feedback', world.generation.binding, 301)
    parsed = []
    parse = wire._parse_binradar_iteration

    def counted(payload, version):
        frame = parse(payload, version)
        parsed.append(frame.iteration)
        return frame

    monkeypatch.setattr(wire, '_parse_binradar_iteration', counted)
    batches = _live_batches(world.pool, resident, (301,), batch_seconds=10)
    assert next(batches) == (0, 0)
    assert parsed == list(range(1, 129))
    assert not world.pool._connection.in_transaction
    assert world.pool.counts()['obligations'] == 0
    assert world.pool.metadata('function_cursor:parent-a')['revision'] == 0
    batches.close()
    parsed.clear()
    report = _completed_function_prefix(_live_batches(world.pool, resident, (301,)))
    assert parsed == list(range(129, 302))
    assert report['imported'] == ['function:parent-a:301']
    assert report['discarded_unretained'] == 299
    assert world.pool.metadata('function_cursor:parent-a')['revision'] == 1


def test_live_function_elapsed_tick_suspends_with_atomic_cursor_and_no_duplicate(world, resident, monkeypatch):
    from taosc_llm.incremental import warm

    ids = tuple(range(2, 9))
    _commits(resident.root / 'binradar.br', ids)
    clock = SimpleNamespace(now=0.)
    finish = world.pool._finish

    def timed_finish(case_id, **kwargs):
        result = finish(case_id, **kwargs)
        clock.now += .011
        return result

    with monkeypatch.context() as patch:
        patch.setattr(warm, 'time', SimpleNamespace(monotonic=lambda: clock.now))
        patch.setattr(world.pool, '_finish', timed_finish)
        batches = _live_batches(world.pool, resident, ids, batch_seconds=.02)
        assert next(batches) == (1, 2)
        assert not world.pool._connection.in_transaction
        assert world.pool.metadata('function_cursor:parent-a')['revision'] == 2
        assert world.pool.counts()['completed'] == 2
        saved = world.pool.case('function:parent-a:2').evidence_id
        batches.close()
    report = _completed_function_prefix(_live_batches(world.pool, resident, ids))
    assert report['imported'] == []
    assert [row['case_id'] for row in report['gaps']] == [f'function:parent-a:{i}' for i in range(4, 9)]
    assert world.pool.case('function:parent-a:2').evidence_id == saved
    assert world.pool._connection.execute('SELECT COUNT(*) FROM observations').fetchone()[0] == len(ids)


def test_live_function_failed_batch_rolls_back_cursor_and_only_uncommitted_cases(world, resident, monkeypatch):
    import sqlite3

    ids = tuple(range(2, 132))
    _commits(resident.root / 'binradar.br', ids)
    finish = world.pool._finish

    def fail(case_id, **kwargs):
        result = finish(case_id, **kwargs)
        if case_id == 'function:parent-a:131':
            raise sqlite3.OperationalError('controlled live batch failure')
        return result

    with monkeypatch.context() as patch:
        patch.setattr(world.pool, '_finish', fail)
        with pytest.raises(sqlite3.OperationalError, match='controlled live batch failure'):
            _completed_function_prefix(_live_batches(world.pool, resident, ids))
    assert world.pool.metadata('function_cursor:parent-a')['revision'] == 127
    assert world.pool._case_status('function:parent-a:128')[1] == 'unavailable'
    assert world.pool._case_status('function:parent-a:129') is None
    report = _completed_function_prefix(_live_batches(world.pool, resident, ids))
    assert [row['case_id'] for row in report['gaps']] == [f'function:parent-a:{i}' for i in (129, 130, 131)]
    assert world.pool._connection.execute('SELECT COUNT(*) FROM observations').fetchone()[0] == len(ids)
    assert world.pool.metadata('function_cursor:parent-a')['revision'] == len(ids)


def test_live_function_cursor_commit_failure_cannot_leave_orphan_admission(world, resident, monkeypatch):
    import sqlite3

    write = world.pool._write_metadata

    def fail(values):
        write(values)
        if any(name.startswith('function_cursor:') for name, _ in values):
            raise sqlite3.OperationalError('controlled cursor commit failure')

    with monkeypatch.context() as patch:
        patch.setattr(world.pool, '_write_metadata', fail)
        with pytest.raises(sqlite3.OperationalError, match='controlled cursor commit failure'):
            _completed_function_prefix(_live_batches(world.pool, resident, (2,)))
    assert world.pool.metadata('function_cursor:parent-a') is None
    assert world.pool._case_status('function:parent-a:2') is None
    assert world.pool._connection.execute('SELECT COUNT(*) FROM observations').fetchone()[0] == 0
    report = _completed_function_prefix(_live_batches(world.pool, resident, (2,)))
    assert report['imported'] == ['function:parent-a:2']
    assert world.pool._connection.execute('SELECT COUNT(*) FROM observations').fetchone()[0] == 1


def test_live_function_missing_prefix_commit_does_not_consume_future_retention(world, resident, monkeypatch):
    path = resident.root / 'binradar.br'
    _append_function_commits(path, (7,))
    _function_pair_fixture(resident.root / 'binradar-feedback', world.generation.binding, 7)
    parsed = []
    parse = wire._parse_binradar_iteration

    def counted(payload, version):
        frame = parse(payload, version)
        parsed.append(frame.iteration)
        return frame

    monkeypatch.setattr(wire, '_parse_binradar_iteration', counted)
    report = _completed_function_prefix(_live_batches(world.pool, resident, (2, 6)))
    assert report['imported'] == ['function:parent-a:2']
    assert report['gaps'] == [{'case_id': 'function:parent-a:6',
                              'reason': 'function-missing-committed-frame'}]
    assert parsed == [1, 2]  # Attempt 7 is outside the frozen prefix, not work.
    assert world.pool.metadata('function_cursor:parent-a')['previous_iteration'] == 2
    later = _completed_function_prefix(_live_batches(world.pool, resident, (2, 6, 7)))
    assert later['imported'] == ['function:parent-a:7']
    assert parsed == [1, 2, 7]
    assert later['discarded_unretained'] == 0


def test_live_function_complete_corrupt_commit_cannot_admit_or_advance_cursor(world, resident):
    path = resident.root / 'binradar.br'
    raw = path.read_bytes()
    path.write_bytes(raw[:-1] + bytes((raw[-1] ^ 1,)))
    with pytest.raises(wire.EvidenceError, match='checksum'):
        _completed_function_prefix(_live_batches(world.pool, resident, (2,)))
    assert world.pool.metadata('function_cursor:parent-a') is None
    assert world.pool._case_status('function:parent-a:2') is None
    path.write_bytes(raw)
    report = _completed_function_prefix(_live_batches(world.pool, resident, (2,)))
    assert report['imported'] == ['function:parent-a:2']
