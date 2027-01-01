"""Benign E9/resident FUNCTION evidence through the actual Stage D importer."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import shutil
import subprocess
import threading
import time

import pytest

from binradar import binradar_setup as setup, concrete_stream as concrete, paths
from binradar.gpe_generation import Inputs, build_generation
from binradar.gpe_replay import resident
from taosc_llm.incremental.evaluation import EpochEvaluator
from taosc_llm.incremental.store import EvidencePool
from taosc_llm.incremental.warm import import_functions


@pytest.mark.parametrize('stack_slot', [False, True])
def test_real_retained_function_evidence_import_and_divergent_replay(tmp_path, monkeypatch, stack_slot):
    if not shutil.which('cc') or not shutil.which('nm') or not os.access(paths.TRACER_BIN, os.X_OK):
        pytest.skip('host C tools and matching native tracer required')
    try:
        tools = (paths.e9compile(), paths.e9tool(), paths.e9patch())
    except (OSError, subprocess.SubprocessError) as error:
        pytest.skip(f'E9 tools unavailable: {error}')
    if not all(os.access(path, os.X_OK) for path in tools):
        pytest.skip('executable E9 tools required')
    source, run = tmp_path / 'source', tmp_path / 'concrete'
    source.mkdir()
    run.mkdir()
    program = source / 'benign.c'
    program.write_text('''volatile unsigned long observed_value;
__attribute__((noinline)) void encounter(void) {
    unsigned long value = observed_value;
    __asm__ volatile("sub $160, %%rsp\\nmovw $-2, 131(%%rsp)\\n"
                     ".globl patch_site\\npatch_site: add $0x1234, %%rax\\nadd $160, %%rsp"
                     : "+a"(value) : : "memory", "cc");
    __builtin_trap(); /* controlled SIGILL oracle, not a vulnerability */
}
int main(void) { encounter(); return 0; }
''')
    original = source / 'benign.orig'
    built = subprocess.run(['cc', '-O0', '-fno-builtin', '-no-pie', str(program), '-o', str(original)],
                           capture_output=True, timeout=20)
    assert built.returncode == 0, built.stderr
    symbols = subprocess.run(['nm', str(original)], check=True, capture_output=True,
                             text=True, timeout=5).stdout
    addresses = {parts[2]: int(parts[0], 16) for line in symbols.splitlines()
                 if len(parts := line.split()) == 3}
    poc = b'controlled native fixture'
    (source / 'poc').write_bytes(poc)
    (source / 'patch-location').write_text(hex(addresses['patch_site']))
    (source / 'destinations').write_text('0\n')
    setup.save_env({'BINARY': 'benign', 'PATCH_LOC': hex(addresses['patch_site']),
                    'TEST_CMD': '@@', 'POC_INPUT': 'poc'}, source / 'generate-concrete.env')
    identity = {'schema_version': 1, 'kind': 'original-only-minimizer', 'binary': 'benign',
                'original_sha256': hashlib.sha256(original.read_bytes()).hexdigest(),
                'invocation': ['@@'], 'patch_location': hex(addresses['patch_site']),
                'poc': {'path': 'poc', 'sha256': hashlib.sha256(poc).hexdigest()}}
    (run / 'original-identity.json').write_text(json.dumps(identity))
    (run / 'minimizer.sbsv').write_bytes(concrete.HEADER)
    with _writer(run, identity):
        plan_path = None
        if stack_slot:
            plan_path = tmp_path / 'stack-plan.json'
            plan_path.write_text(json.dumps({'schema_version': 1, 'analysis_status': 'ok',
                'artifact_orig_sha256': identity['original_sha256'], 'patch_location': identity['patch_location'],
                'slots': [{'id': 0, 'kind': 'deref_chain', 'root': {'kind': 'reg', 'reg': 'rsp'},
                           'offsets': [131], 'width': 2, 'signed': True}]}))
        generation = build_generation(source, run, tmp_path / 'generation', observation_plan=plan_path,
                                      inputs=Inputs(registers_only=not stack_slot))
        output = tmp_path / 'resident'
        with resident(generation, source, run, output, timeout=20, child_timeout=2,
                      attempts=8, entrypoint=addresses['encounter']) as active:
            assert active.inventory['mutation_ids'], 'benign primitive-zero fixture must retain cases'
            ready = threading.Event()
            update = active.service.update_generation
            def notify(**fields):
                update(**fields)
                if fields.get('state') == 'ready':
                    ready.set()
            monkeypatch.setattr(active.service, 'update_generation', notify)
            with ThreadPoolExecutor(max_workers=1) as service:
                serving = service.submit(active.serve)
                try:
                    assert ready.wait(5)
                    with EvidencePool(tmp_path / 'pool', generation, create=True) as pool:
                        imported = import_functions(pool, output, output / 'replay.sock', timeout=5)
                        entries = list(pool.cases(domain='FUNCTION'))
                        assert entries and all(entry.state == 'usable' for entry in entries), imported
                        assert {entry.case.mutation_id for entry in entries} == set(active.inventory['mutation_ids'])
                        for entry in entries:
                            record = pool.load_recording(entry.evidence_id)
                            assert record.actual.id == 0
                            assert record.actual.iteration == entry.case.mutation_id
                            assert record.branch_log.complete and record.branch_log.branches
                            if stack_slot:
                                from binradar.gpe_capture import read_capture
                                capture = read_capture(record.capture, generation.binding, 0, entry.case.mutation_id)
                                hit, = capture.records
                                assert capture.complete and hit.stack == b'' and hit.observation_status == (0,)
                                assert hit.observations == ((1 << 64) - 2,)
                        epoch = pool.seal()
                        deadline = [time.monotonic() + 10]
                        with EpochEvaluator(pool, tmp_path / 'cache',
                                            execution_deadline=lambda: deadline[0]) as evaluator:
                            neutral = evaluator.evaluate(epoch.epoch_id, 'if (false) goto error_handling;', execute=False)
                            deadline[0] = time.monotonic() + 10
                            assert neutral['summary']['fail'] == len(entries)
                            condition = 'obs[0] == -2' if stack_slot else 'true'
                            executed = evaluator.evaluate(epoch.epoch_id, f'if ({condition}) goto error_handling;')
                            assert executed['summary']['pass'] == len(entries)
                            assert executed['summary']['unavailable'] == 0
                            assert executed['verified'] is False
                finally:
                    active.service.request_shutdown()
                    serving.result(timeout=5)


def _writer(run, identity):
    from contextlib import contextmanager
    @contextmanager
    def owned():
        writer = concrete.ConcreteWriter(run, identity, started_at=1)
        try:
            yield writer
        finally:
            writer.close('cancelled')
    return owned()
