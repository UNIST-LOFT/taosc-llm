"""Real GPE synthesis boundaries on benign native and resident SIGILL fixtures."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time

import pytest

from binradar import binradar_setup as setup, concrete_stream as concrete, paths
from binradar.gpe_capture import read_capture
from binradar.gpe_generation import Inputs, build_generation, load_generation
from binradar.gpe_replay import resident
from taosc_llm import gpe_model
from taosc_llm.gpe_model import ToolSession
from taosc_llm.incremental.__main__ import main
from taosc_llm.incremental.publication import validate_publication
from taosc_llm.incremental.session import Session
from taosc_llm.incremental.store import EvidencePool
from taosc_llm.incremental.warm import import_functions
from taosc_llm.tools import ToolError

from test_incremental_cli import native_world  # noqa: F401 -- shared real C fixture
from test_incremental_native import _writer


FALSE = 'if (false) goto error_handling;'
GUARD = 'if (rax == 0) goto error_handling;'
TRUE = 'if (true) goto error_handling;'
TRAP = 'if (rax / 0 == 0) goto error_handling;'


def _common(generation, run, pool):
    return ['--generation', str(generation), '--concrete-run', str(run), '--pool', str(pool)]


def _warm(world, tmp_path, capsys, *, populated=True):
    generation, run, _, commit = world
    if populated:
        commit(0, b'!')
        commit(1, b'A')
    common = _common(generation, run, tmp_path / 'pool')
    main(['warm', *common, '--workers', '1', '--case-timeout', '2',
          '--normal-exit', '17', '--seal'])
    warmed = json.loads(capsys.readouterr().out)
    return common, warmed['epoch_id']


def _search_args(common, epoch, output, cache, mode, *, statement=None):
    args = ['synthesize', *common, '--epoch', epoch, '--output', str(output),
            '--cache', str(cache), '--mode', mode, '--weakness', 'CWE-369',
            '--max-evaluations', '8', '--timeout', '15', '--max-atoms', '32',
            '--beam-width', '2', '--rounds', '1']
    if statement is not None:
        args += ['--statement', statement]
    return args


def _assert_direct_execution(record, generation, run):
    selector = record['selector']
    assert selector['mode'] == 'direct'
    assert selector['id'] == 1 and selector['iteration'] == 0
    assert selector['descriptor'] == record['descriptor']
    assert selector['activation'] == {'PATCH_ID': '1', 'TAOSC_PRED': record['descriptor']}
    for index, expected_exit, branch in ((0, 128, 1), (1, 17, 0)):
        env = os.environ.copy()
        for key in ('PATCH_ID', 'TAOSC_PRED', 'PATCH_FD', 'PATCH_CACHED_FD',
                    'BINRADAR_PATCH_SHM_KEY'):
            env.pop(key, None)
        env.update(selector['activation'])
        with tempfile.TemporaryFile() as text, tempfile.TemporaryFile() as capture:
            env.update(PATCH_FD=str(text.fileno()), PATCH_CACHED_FD=str(capture.fileno()))
            result = subprocess.run(
                [record['artifact']['path'], str(run / 'minimized' / f'{index}_input')],
                env=env, cwd=generation.artifact.parent,
                pass_fds=(text.fileno(), capture.fileno()), capture_output=True, timeout=3)
            assert result.returncode == expected_exit, result.stderr
            text.seek(0)
            assert text.read().splitlines() == [f'[patch] [id 1] [br {branch}] [v 0]'.encode()]
            capture.seek(0)
            actual = read_capture(capture.read(), generation.binding, 1, 0)
            assert actual.complete and [frame.branch for frame in actual.records] == [branch]


def test_cli_manual_and_no_llm_publish_the_existing_native_artifact(native_world, tmp_path, capsys):
    common, epoch = _warm(native_world, tmp_path, capsys)
    directory, run, _, _ = native_world
    generation = load_generation(directory, run)
    artifact = generation.artifact
    before = artifact.stat()
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    files = {path.name for path in directory.iterdir()}
    for mode in ('manual', 'no-llm'):
        output = tmp_path / mode
        main(_search_args(common, epoch, output, tmp_path / f'{mode}-cache', mode,
                          statement=GUARD if mode == 'manual' else None))
        result = json.loads(capsys.readouterr().out)
        assert result['status'] == 'evaluated' and result['verified'] is False
        record = json.loads((output / 'candidate.json').read_text())
        assert result['candidate'] == record
        assert record['artifact'] == {'path': str(artifact.resolve()), 'sha256': digest}
        assert record['verified'] is False and record['verification'] == 'not_run'
        assert record['report']['mode'] == 'host'
        rows = {row['scope']: row for row in record['report']['rows']}
        assert rows['target']['outcome'] == 'normal' and rows['target']['fired']
        assert rows['target']['hits'] == 1 and not rows['target']['trapped']
        assert rows['normal']['outcome'] == 'normal' and not rows['normal']['fired']
        assert rows['normal']['regression'] is False
        assert record['report']['oracle_basis']['system_cross_engine_fault_identity'] == 'not-established'
        assert json.loads((output / 'selector.json').read_text()) == record['selector']
        assert (output / 'candidate.brgm').is_file()
        assert not list(output.rglob('*.brgpatched'))
        _assert_direct_execution(record, generation, run)
    after = artifact.stat()
    assert (after.st_ino, after.st_size, after.st_mtime_ns) == (
        before.st_ino, before.st_size, before.st_mtime_ns)
    assert hashlib.sha256(artifact.read_bytes()).hexdigest() == digest
    assert {path.name for path in directory.iterdir()} == files


@pytest.mark.parametrize('max_evaluations', [8, 1])
def test_select_cli_rejects_fixed_normal_activation_and_respects_cumulative_cap(
        native_world, tmp_path, capsys, max_evaluations):
    _, epoch = _warm(native_world, tmp_path, capsys)
    directory, run, _, _ = native_world
    generation = load_generation(directory, run)
    artifact_before = generation.artifact.stat()
    artifact_digest = hashlib.sha256(generation.artifact.read_bytes()).hexdigest()
    bindings = tmp_path / 'bindings'
    bindings.mkdir()
    trials = bindings / 'trials.json'
    trials.write_text(json.dumps([{
        'generation': os.path.relpath(directory, bindings),
        'concrete_run': os.path.relpath(run, bindings),
        'pool': os.path.relpath(tmp_path / 'pool', bindings),
        'epoch': epoch,
    }]))
    output, cache = tmp_path / 'selection', tmp_path / 'selection-cache'
    args = ['select', '--trials', str(trials), '--output', str(output),
            '--cache', str(cache), '--mode', 'no-llm', '--weakness', 'CWE-617',
            '--max-evaluations', str(max_evaluations), '--timeout', '15',
            '--max-atoms', '32', '--beam-width', '2', '--rounds', '1']
    for attempt in range(2 if max_evaluations == 1 else 1):
        main(args)
        result = json.loads(capsys.readouterr().out)
        assert result == json.loads((output / 'selection.json').read_text())
        assert result['verified'] is False
        if attempt == 0:
            fixed_trial, = result['trials']
            assert fixed_trial['status'] == 'evaluated' and fixed_trial['statement'] == TRUE
            assert fixed_trial['decision']['accepted'] is False
            assert fixed_trial['decision']['stop_guard'] is True
            assert fixed_trial['decision']['reason'] == 'normal_repair_fired'
            assert fixed_trial['decision']['normal_activations'] == 1
        if max_evaluations == 1:
            assert result['status'] == 'no_candidate' and result['candidate'] is None
            assert result['evaluations'] == 1
            assert not list(output.rglob('candidate.json'))
            assert not list(output.rglob('selector.json'))
        else:
            assert result['status'] == 'evaluated' and 1 < result['evaluations'] <= max_evaluations
            record = result['candidate']
            assert record['candidate']['origin'] == 'no-llm'
            assert record['artifact'] == {'path': str(generation.artifact.resolve()),
                                          'sha256': artifact_digest}
            published = output / 'generations' / generation.generation_id / 'candidate.json'
            assert record == json.loads(published.read_text())
            assert record['report']['mode'] == 'host'
            target = next(row for row in record['report']['rows'] if row['scope'] == 'target')
            normal = next(row for row in record['report']['rows'] if row['scope'] == 'normal')
            assert target['outcome'] == 'normal' and target['fired'] and not target['trapped']
            assert normal['outcome'] == 'normal' and normal['regression'] is False
            _assert_direct_execution(record, generation, run)
    with EvidencePool(tmp_path / 'pool', generation, readonly=True) as pool:
        with Session(pool, epoch_id=epoch,
                     output=output / 'generations' / generation.generation_id,
                     cache_dir=cache / generation.generation_id) as session:
            reports = session.archive.reports()
            fixed = [report for report in reports if report.candidate.origin == 'fixed']
            assert len(fixed) == 1 and fixed[0].statement == TRUE
            assert fixed[0].qualification['accepted'] is False
            assert session.archive.evaluations == result['evaluations']
            if max_evaluations == 1:
                assert len(reports) == 1 and session.incumbent is None
            else:
                assert any(report.candidate.origin == 'no-llm' for report in reports)
                validate_publication(session, result['candidate'])
    artifact_after = generation.artifact.stat()
    assert (artifact_after.st_ino, artifact_after.st_size, artifact_after.st_mtime_ns) == (
        artifact_before.st_ino, artifact_before.st_size, artifact_before.st_mtime_ns)
    assert hashlib.sha256(generation.artifact.read_bytes()).hexdigest() == artifact_digest
    assert not list(output.rglob('*.brgpatched'))


def test_select_isolates_missing_generation_epoch_and_neutral_target(native_world, tmp_path, capsys):
    from binradar.gpe_generation import _digest
    _, epoch = _warm(native_world, tmp_path, capsys)
    directory, run, _, _ = native_world
    empty_dir = tmp_path / 'empty-generation'
    shutil.copytree(directory, empty_dir)
    path = empty_dir / 'generation.json'
    manifest = json.loads(path.read_bytes())
    del manifest['generation_id']
    manifest['weakness'] = 'CWE-617'
    manifest['generation_id'] = _digest(manifest)
    path.write_text(json.dumps(manifest))
    with EvidencePool(tmp_path / 'empty', load_generation(empty_dir, run), create=True) as pool:
        empty = pool.seal()
    good = {'generation': directory.name, 'concrete_run': run.name, 'pool': 'pool', 'epoch': epoch}
    unavailable = [dict(good, generation='missing'), dict(good, epoch='epoch:missing'),
                   dict(good, generation=empty_dir.name, pool='empty', epoch=empty.epoch_id)]
    trials = tmp_path / 'trials.json'
    args = ['select', '--trials', str(trials), '--output', str(tmp_path / 'selection'),
            '--mode', 'no-llm', '--weakness', 'CWE-617', '--max-evaluations', '8',
            '--max-atoms', '32', '--beam-width', '2']
    trials.write_text(json.dumps(unavailable))
    main(args)
    result = json.loads(capsys.readouterr().out)
    assert result['status'] == 'no_candidate' and result['evaluations'] == 0
    assert [row['reason'] for row in result['trials']] == [
        'generation-unavailable', 'epoch-unavailable', 'missing-usable-neutral-target']
    trials.write_text(json.dumps([*unavailable, good]))
    main(args)
    result = json.loads(capsys.readouterr().out)
    assert result['status'] == 'evaluated' and result['candidate']['epoch_id'] == epoch
    assert result['candidate']['candidate']['origin'] == 'no-llm'
    assert [row['status'] for row in result['trials']] == ['gap', 'gap', 'gap', 'evaluated']


def test_select_refuses_mixed_original_runs_before_writing(native_world, tmp_path):
    from binradar.gpe_generation import _digest, _run_binding
    directory, run, _, _ = native_world
    alt_run, alt_dir = tmp_path / 'other-run', tmp_path / 'other-generation'
    shutil.copytree(run, alt_run)
    shutil.copytree(directory, alt_dir)
    watermark = alt_run / concrete.WATERMARK
    boundary = json.loads(watermark.read_bytes())
    boundary['run_id'] = 'a' * 32
    watermark.write_text(json.dumps(boundary))
    manifest = json.loads((alt_dir / 'generation.json').read_bytes())
    del manifest['generation_id']
    manifest['run'] = _run_binding(alt_run)[0]
    manifest['generation_id'] = _digest(manifest)
    (alt_dir / 'generation.json').write_text(json.dumps(manifest))
    trials = tmp_path / 'trials.json'
    trials.write_text(json.dumps([{'generation': folder.name, 'concrete_run': source.name,
                                  'pool': 'missing', 'epoch': 'missing'}
                                 for folder, source in ((directory, run), (alt_dir, alt_run))]))
    output = tmp_path / 'result'
    with pytest.raises(SystemExit) as error:
        main(['select', '--trials', str(trials), '--output', str(output)])
    assert error.value.code == 2 and not output.exists()


def test_cli_trap_withdraws_candidate_and_overwrite_preserves_unrelated_files(native_world, tmp_path, capsys):
    common, epoch = _warm(native_world, tmp_path, capsys)
    output, cache = tmp_path / 'synthesis', tmp_path / 'cache'
    main(_search_args(common, epoch, output, cache, 'manual', statement=GUARD))
    assert json.loads(capsys.readouterr().out)['status'] == 'evaluated'
    unrelated = output / 'keep.txt'
    unrelated.write_text('caller-owned')
    main([*_search_args(common, epoch, output, cache, 'manual', statement=TRAP), '--overwrite'])
    result = json.loads(capsys.readouterr().out)
    assert result['status'] == 'no_candidate' and result['candidate'] is None
    assert unrelated.read_text() == 'caller-owned'
    assert not any((output / name).exists() for name in ('candidate.json', 'candidate.brgm', 'selector.json'))
    directory, run, _, _ = native_world
    with EvidencePool(tmp_path / 'pool', load_generation(directory, run), readonly=True) as pool:
        with Session(pool, epoch_id=epoch, output=output, cache_dir=cache) as session:
            rejected = session.evaluate(TRAP, execute=False)
            assert rejected.rejected and rejected.trap_witness is not None
            assert any(row.trapped for row in rejected.rows)
            assert session.incumbent is None


def test_cli_empty_epoch_is_not_a_candidate(native_world, tmp_path, capsys):
    common, epoch = _warm(native_world, tmp_path, capsys, populated=False)
    output = tmp_path / 'empty-synthesis'
    main(_search_args(common, epoch, output, tmp_path / 'cache', 'manual', statement=TRUE))
    result = json.loads(capsys.readouterr().out)
    assert result['status'] == 'no_candidate' and result['candidate'] is None
    assert not (output / 'candidate.json').exists()


def _thread_call(tools, name, **arguments):
    async def call():
        return await asyncio.to_thread(
            tools.call_tool, name, {'context_id': tools.context_id, **arguments})
    return asyncio.run(call())


def _final(tools, statement, result_id):
    return json.dumps({'schema_version': 1, 'context_id': tools.context_id,
                       'decision': 'candidate', 'statement': statement,
                       'evidence_ids': [result_id], 'assumptions': [],
                       'reason': 'Benign offline proposal; host execution is still required.'})


def test_tools_use_sqlite_from_worker_threads_without_execution_and_expire_on_advance(
        native_world, tmp_path, capsys):
    _, epoch = _warm(native_world, tmp_path, capsys)
    directory, run, _, _ = native_world
    with EvidencePool(tmp_path / 'pool', load_generation(directory, run)) as pool:
        with Session(pool, epoch_id=epoch, output=tmp_path / 'tools',
                     cache_dir=tmp_path / 'cache') as session:
            tools = ToolSession(session)
            try:
                inventory = _thread_call(tools, 'list_gpe_cases', domain='system', scope='target')
                assert inventory['ok'] and inventory['total'] == 1
                case_id = inventory['cases'][0]['case_id']
                detail = _thread_call(tools, 'get_gpe_case', case_id=case_id)
                assert detail['ok'] and detail['states'][0]['registers']['rax'] == '0'
                checked = _thread_call(tools, 'evaluate_gpe', statement=GUARD)
                assert checked['ok'] and checked['feedback']['gaps']['system']['count'] == 1
                assert session.evaluator.last_stats['executed_cases'] == 0
                assert session.archive.evaluations == 0 and session.incumbent is None
                assert not (session.output / 'candidate.json').exists()
                abstain = json.loads(_final(tools, GUARD, checked['result_id']))
                abstain.update(decision='abstain', statement=None)
                assert tools.validate_final(json.dumps(abstain)) is None
                assert session.archive.shortlist() == ()
                advanced = pool.seal(parent_epoch=epoch, policy={'integration': 'next-scope'})
                assert advanced.epoch_id != epoch
                assert session.advance(advanced.epoch_id) == ()
                assert session.archive.evaluations == 0 and session.incumbent is None
                stale = _thread_call(tools, 'get_gpe_result', result_id=checked['result_id'])
                assert stale['error']['code'] == 'stale_context'
                with pytest.raises(ToolError) as expired:
                    tools.validate_final(_final(tools, GUARD, checked['result_id']))
                assert expired.value.code == 'stale_context'
                fresh = ToolSession(session)
                try:
                    assert fresh.context_id != tools.context_id
                    foreign = _thread_call(fresh, 'get_gpe_result', result_id=checked['result_id'])
                    assert foreign['error']['code'] == 'out_of_scope'
                finally:
                    fresh.close()
                session.advance(epoch)
                assert _thread_call(tools, 'get_gpe_context')['error']['code'] == 'stale_context'
                with pytest.raises(ToolError) as returned:
                    tools.validate_final(_final(tools, GUARD, checked['result_id']))
                assert returned.value.code == 'stale_context'
                assert session.archive.evaluations == 0 and session.incumbent is None
            finally:
                tools.close()


def test_cli_llm_proposal_is_offline_until_the_host_evaluates_it(
        native_world, tmp_path, capsys, monkeypatch):
    common, epoch = _warm(native_world, tmp_path, capsys)
    provider = tmp_path / 'provider.env'
    provider.write_text('OPENAI_API_KEY=unused-offline-fixture\n')
    contexts = []

    def proposal(session, provider_env, directory, *, deadline, cancelled=None):
        # Substitute only the provider boundary, never the pool or evaluator.
        assert provider_env == provider and directory.is_dir() and deadline > time.monotonic()
        tools = ToolSession(session)
        try:
            contexts.append(tools.context_id)
            checked = _thread_call(tools, 'evaluate_gpe', statement=GUARD)
            assert checked['ok'] and checked['feedback']['gaps']['system']['count'] == 1
            assert session.evaluator.last_stats['executed_cases'] == 0
            assert session.archive.evaluations == 0 and session.incumbent is None
            assert not (session.output / 'candidate.json').exists()
            return tools.validate_final(_final(tools, GUARD, checked['result_id']))
        finally:
            tools.close()

    monkeypatch.setattr(gpe_model, 'propose', proposal)
    output = tmp_path / 'llm'
    main([*_search_args(common, epoch, output, tmp_path / 'cache', 'llm'),
          '--provider-env', str(provider)])
    result = json.loads(capsys.readouterr().out)
    assert len(contexts) == 1 and result['status'] == 'evaluated'
    record = result['candidate']
    assert record['candidate']['origin'] == 'llm' and record['report']['mode'] == 'host'
    assert all(row['outcome'] == 'normal' for row in record['report']['rows'])
    assert next(row for row in record['report']['rows'] if row['scope'] == 'target')['fired']
    directory, run, _, _ = native_world
    with EvidencePool(tmp_path / 'pool', load_generation(directory, run), readonly=True) as pool:
        with Session(pool, epoch_id=epoch, output=output, cache_dir=tmp_path / 'cache') as session:
            validate_publication(session, record)
            raw = session.evaluator.report(record['evaluation_id'])
            target = next(row for row in raw['cases'] if row['original']['classification'] == 'target_crash')
            assert target['source'] == 'executed'


@pytest.mark.parametrize('malformed', ['markdown', 'foreign-handle'])
def test_selection_keeps_first_host_report_after_invalid_second_model_turn(
        native_world, tmp_path, capsys, monkeypatch, malformed):
    from types import SimpleNamespace
    _, epoch = _warm(native_world, tmp_path, capsys)
    directory, run, _, _ = native_world
    trials = tmp_path / 'trials.json'
    trials.write_text(json.dumps([{'generation': directory.name, 'concrete_run': run.name,
                                  'pool': 'pool', 'epoch': epoch}]))
    output = tmp_path / 'model-selection'
    operations = []
    async def adapter(tools, *args, **kwargs):
        operations.append(tools.context_id)
        if len(operations) == 1:
            response = tools.call_tool('evaluate_gpe', {'context_id': tools.context_id, 'statement': FALSE})
            text = _final(tools, FALSE, response['result_id'])
        else:
            text = '```json\n{}\n```' if malformed == 'markdown' else _final(tools, GUARD, 'r-foreign')
        return {'type': 'turn_complete', 'final_text': text}
    provider = SimpleNamespace(max_tool_calls=8, max_turns=4, context_window=4096, max_tokens=256)
    monkeypatch.setattr(gpe_model, 'load_provider', lambda path: provider)
    monkeypatch.setattr(gpe_model.bridge, 'adapter_command', lambda: ['offline'])
    monkeypatch.setattr(gpe_model.bridge, 'run_adapter', adapter)
    main(['select', '--trials', str(trials), '--output', str(output), '--mode', 'llm',
          '--provider-env', str(tmp_path / 'unused.env'), '--rounds', '2'])
    result = json.loads(capsys.readouterr().out)
    assert result == json.loads((output / 'selection.json').read_text())
    assert len(operations) == 2 and result['evaluations'] == 1
    assert result['invalid_proposal_rounds'] == [2]
    assert result['status'] == 'evaluated' and result['candidate']['candidate']['statement'] == FALSE
    assert not result['verified']


def test_overwrite_keeps_old_model_operation_and_uses_fresh_directory(native_world, tmp_path, capsys, monkeypatch):
    common, epoch = _warm(native_world, tmp_path, capsys)
    output = tmp_path / 'llm'
    args = [*_search_args(common, epoch, output, tmp_path / 'llm-cache', 'llm'),
            '--provider-env', str(tmp_path / 'provider.env')]
    directories = []
    def abstain(session, provider_env, directory, *, deadline, cancelled=None):
        directories.append(directory)
        assert not list(directory.iterdir())
        (directory / 'operation.jsonl').write_text(str(len(directories)))
        return None
    monkeypatch.setattr(gpe_model, 'propose', abstain)
    for extra in ([], ['--overwrite']):
        main(args + extra)
        assert json.loads(capsys.readouterr().out)['status'] == 'no_candidate'
    assert [(path / 'operation.jsonl').read_text() for path in directories] == ['1', '2']


@pytest.fixture
def resident_world(tmp_path, monkeypatch):
    if not shutil.which('cc') or not shutil.which('nm') or not os.access(paths.TRACER_BIN, os.X_OK):
        pytest.skip('resident integration requires host cc/nm and the matching executable native tracer')
    try:
        tools = (paths.e9compile(), paths.e9tool(), paths.e9patch())
    except (OSError, subprocess.SubprocessError) as error:
        pytest.skip(f'resident integration requires matching E9 tools: {error}')
    if not all(os.access(path, os.X_OK) for path in tools):
        pytest.skip('resident integration requires executable E9 compile/tool/patch tools')
    source, run = tmp_path / 'source', tmp_path / 'concrete'
    source.mkdir()
    run.mkdir()
    program = source / 'benign.c'
    program.write_text('''volatile unsigned long observed_value;
__attribute__((noinline)) void encounter(void) {
    unsigned long value = observed_value;
    __asm__ volatile(".globl patch_site\\npatch_site: add $0x1234, %%rax" : "+a"(value));
    __builtin_trap(); /* controlled SIGILL, not a vulnerability */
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
        generation = build_generation(source, run, tmp_path / 'generation',
                                      inputs=Inputs(registers_only=True))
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
                    assert ready.wait(5), 'resident must expose its replay endpoint'
                    with EvidencePool(tmp_path / 'pool', generation, create=True) as pool:
                        import_functions(pool, output, output / 'replay.sock', timeout=2)
                        entries = tuple(pool.cases(domain='FUNCTION'))
                        assert entries and all(entry.state == 'usable' for entry in entries)
                        assert {entry.case.mutation_id for entry in entries} == set(active.inventory['mutation_ids'])
                        yield generation, pool, pool.seal(), active, serving
                finally:
                    active.service.request_shutdown()
                    serving.result(timeout=5)


def test_resident_divergence_becomes_compact_activity_ranked_publication_and_unknown_is_not_success(
        resident_world, tmp_path):
    generation, pool, epoch, active, serving = resident_world
    with Session(pool, epoch_id=epoch.epoch_id, output=tmp_path / 'synthesis',
                 cache_dir=tmp_path / 'cache') as session:
        assert all('neutral_groups' not in case.entry.original and 'sidecar' not in case.entry.neutral
                   for case in session.cases)
        baseline = session.evaluate(FALSE)
        assert all(row.domain == 'function' and row.outcome == 'target' for row in baseline.rows)
        assert session.incumbent.candidate.id == baseline.candidate.id
        tools = ToolSession(session)
        try:
            offline = _thread_call(tools, 'evaluate_gpe', statement=TRUE)
            assert offline['ok']
            assert offline['feedback']['gaps']['function']['count'] == len(baseline.rows)
            assert session.evaluator.last_stats['executed_cases'] == 0
            assert session.incumbent.candidate.id == baseline.candidate.id
        finally:
            tools.close()
        result = session.search(mode='manual', statement=TRUE, max_evaluations=4, timeout=15)
        assert result['status'] == 'evaluated'
        record = result['candidate']
        report = session.incumbent
        assert report.candidate.id != baseline.candidate.id and report.mode == 'host'
        assert all(row.outcome == 'normal' and row.hits == 1 and row.fired and not row.trapped
                   for row in report.rows)
        assert report.summary()['domains']['function']['repairs'] == len(baseline.rows)
        assert record['artifact']['path'] == str(generation.artifact.resolve())
        assert record['selector']['iteration'] == 0 and record['verified'] is False
        assert record['report'] == report.to_dict()
        assert all(not ({'capture', 'resident_capture', 'branch_log', 'branches', 'original', 'neutral'} & row.keys())
                   for row in record['report']['rows'])
        validate_publication(session, record)
        raw = session.evaluator.report(record['evaluation_id'])
        for row in raw['cases']:
            assert row['resident_capture'] is not None
            entry = pool.case(row['case_id'], row['evidence_id'])
            capture = row['resident_capture']
            observed = read_capture(Path(capture['path']).read_bytes(), generation.binding,
                                    1, entry.case.mutation_id)
            assert observed.complete and [frame.branch for frame in observed.records] == [1]
    # A real dead endpoint gives gaps, not repairs, even though neutral replay
    # predicts that the proposed error edge would fire.
    active.service.request_shutdown()
    serving.result(timeout=5)
    with Session(pool, epoch_id=epoch.epoch_id, output=tmp_path / 'unknown',
                 cache_dir=tmp_path / 'unknown-cache') as session:
        result = session.search(mode='manual', statement=TRUE, max_evaluations=2, timeout=5)
        assert result['status'] == 'no_candidate' and result['candidate'] is None
        unknown = session.evaluate(TRUE, execute=False)
        assert all(row.outcome is None and row.hits is None and not row.fired for row in unknown.rows)
        assert session.incumbent is None and not (session.output / 'candidate.json').exists()
