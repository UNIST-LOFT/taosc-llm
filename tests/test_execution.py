"""Exercise per-execution ownership without running a target or a provider."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import json

import pytest

from binradar.native_exec import ExecutionUnavailable, PrivateQemuRunner, sha256
from taosc_llm import execution


class FixtureDataset:
    binary = 'fixture'
    patch_format = 'ERM generic'

    def __init__(self, root):
        self.root = root
        self.workdir = root / 'frozen'
        self.workdir.mkdir()
        for name in ('fixture.orig', 'fixture.brcached'):
            (self.workdir / name).write_bytes(b'harmless')
        (self.workdir / 'fixture.brcached.brobs.json').write_text(json.dumps({
            'schema_version': 1, 'artifact_sha256': sha256(self.workdir / 'fixture.brcached'),
            'original_sha256': sha256(self.workdir / 'fixture.orig'),
            'plan_sha256': '0' * 64, 'plan_crc32': 0, 'count': 0, 'probe_pc': 0}))
        (root / 'input').write_bytes(b'input')
        self.manifest = {'patch': {'location': 0x10, 'destination': 0x20},
                         'artifacts': {
                             path.name: {'sha256': sha256(path)}
                             for path in self.workdir.iterdir()}}

    def artifact(self, name):
        return self.workdir / name

    def observation_binding(self):
        return {'schema_version': 1, 'count': 0, 'plan_sha256': '0' * 64, 'plan_crc32': 0}

    def execution_environment(self):
        return {'BINARY': self.binary, 'TEST_CMD': '@@', 'PATCH_LOC': '0x10'}


def test_each_execution_owns_runner_cwd_env_input_and_capture_channels(tmp_path, monkeypatch):
    dataset = FixtureDataset(tmp_path)
    settings = dict(dataset.execution_environment(), BRCACHE_MAX_CAPTURE_BYTES='067108864')
    monkeypatch.setattr(dataset, 'execution_environment', lambda: settings)
    case = {'input_path': 'input', 'input_sha256': sha256(tmp_path / 'input')}
    observed = []
    class Runner(PrivateQemuRunner):
        def load_instruction_map(self, binary):
            assert self.brcache_max_bytes == '67108864'
            assert Path(binary).parent == Path(self.dir)
        def e9_metadata_for_binary(self, binary):
            return '', []
        def _test_with_capture(self, binary, patch_id, input_file, *, capture_cached, base_env):
            assert capture_cached
            assert Path(input_file).parent == Path(self.dir)
            assert Path(input_file).read_bytes() == b'input'
            assert 'TEST_PROVIDER_SECRET' not in base_env
            assert 'PYTHONPATH' not in base_env
            assert 'LD_PRELOAD' not in base_env
            observed.append((self, self.dir, input_file, base_env))
            Path(self.dir, 'private-output').write_bytes(b'worker-local')
            self.run_results = SimpleNamespace(success=True, timed_out=False)
            probe = SimpleNamespace(exit_info='ok', patch_hit_cnt=0, concrete_fault_addr=None,
                                    concrete_oracle='qasan-main-v2')
            return probe, b'', b''
    monkeypatch.setattr(execution, 'PrivateQemuRunner', Runner)
    monkeypatch.setenv('TEST_PROVIDER_SECRET', 'must-not-reach-target')
    monkeypatch.setenv('PYTHONPATH', '/private/python')
    monkeypatch.setenv('LD_PRELOAD', '/private/preload')
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: execution.execute_capture(dataset, case, 'p0', tmp_path / 'owned'), range(2)))
    assert len({item[1] for item in observed}) == 2
    assert observed[0][0] is not observed[1][0]
    assert observed[0][3] is not observed[1][3]
    assert all(r['complete'] and r['branches'] == [] for r in results)
    assert not (dataset.workdir / 'private-output').exists()
    assert all(not Path(item[1]).exists() for item in observed)


def test_original_observation_runs_orig_without_neutral_state_channel(tmp_path, monkeypatch):
    dataset = FixtureDataset(tmp_path)
    case = {'input_path': 'input', 'input_sha256': sha256(tmp_path / 'input')}
    observed = []
    class Runner(PrivateQemuRunner):
        def load_instruction_map(self, binary):
            pytest.fail('original observation must not load a cached instruction map')
        def e9_metadata_for_binary(self, binary):
            return '', []
        def _test_with_capture(self, binary, patch_id, input_file, *, capture_cached, base_env):
            assert Path(binary).name == 'fixture.orig'
            assert not capture_cached
            assert Path(binary).read_bytes() == dataset.artifact('fixture.orig').read_bytes()
            assert Path(input_file).read_bytes() == b'input'
            assert 'TEST_PROVIDER_SECRET' not in base_env
            observed.append(self.dir)
            self.run_results = SimpleNamespace(success=True, timed_out=False)
            return SimpleNamespace(exit_info='crash', concrete_fault_addr=33, patch_hit_cnt=3,
                                   concrete_oracle='qasan-main-v2'), None, None
    monkeypatch.setattr(execution, 'PrivateQemuRunner', Runner)
    monkeypatch.setenv('TEST_PROVIDER_SECRET', 'must-not-reach-target')
    result = execution.execute_original(dataset, case, tmp_path / 'owned')
    assert result['artifact_sha256'] == sha256(dataset.artifact('fixture.orig'))
    assert result['outcome']['outcome'] == 'crash'
    assert result['patch_hits'] == 3
    assert 'path' not in result and 'branches' not in result
    assert observed and not Path(observed[0]).exists()


def test_relative_cache_directory_resolves_before_launch(tmp_path, monkeypatch):
    """Worker inputs must stay valid when the child changes into its scratch."""
    dataset = FixtureDataset(tmp_path)
    case = {'input_path': 'input', 'input_sha256': sha256(tmp_path / 'input')}
    seen = []
    class Runner(PrivateQemuRunner):
        def load_instruction_map(self, binary):
            pass
        def e9_metadata_for_binary(self, binary):
            return '', []
        def _test_with_capture(self, binary, patch_id, input_file, *, capture_cached, base_env):
            seen.append(Path(self.dir))
            self.run_results = SimpleNamespace(success=True, timed_out=False)
            return SimpleNamespace(exit_info='ok', patch_hit_cnt=0, concrete_fault_addr=None,
                                   concrete_oracle='qasan-main-v2'), b'', b''
    monkeypatch.setattr(execution, 'PrivateQemuRunner', Runner)
    monkeypatch.chdir(tmp_path)
    result = execution.execute_capture(dataset, case, 'p0', Path('relative-cache'))
    assert result['complete']
    # The child cwd must not reinterpret a relative cache path a second time.
    assert seen and seen[0].is_absolute()
    assert (tmp_path / 'relative-cache') in seen[0].parents


def test_repeated_workers_stage_only_frozen_runtime_files(tmp_path, monkeypatch):
    from taosc_llm.preparation import prepare_dataset
    from test_preparation import preparation_inputs

    config, work, run = preparation_inputs(tmp_path)
    patch = (work / 'patch-location').read_text()
    with config.open('a') as stream:
        stream.write(f'PATCH_LOC={patch}\nBRCACHED_E9_EXCLUDE_RANGES=0x700000000000-0x700000001000\n')
    (work / 'fixture.brcached').chmod(0o751)
    (work / 'trace').mkdir()
    (work / 'trace/resource').write_bytes(b'original resource')
    dataset = prepare_dataset(config, work, run, None, output=tmp_path / 'dataset',
                              analysis_provider='none')
    (dataset.workdir / 'unlisted').write_bytes(b'not frozen')
    owned = tmp_path / 'owned'

    class Runner(PrivateQemuRunner):
        def _test_with_capture(self, binary, patch_id, input_file, *, capture_cached, base_env):
            cwd = Path(self.dir)
            assert not (cwd / 'fixture.brcached.json').exists()
            assert not (cwd / 'unlisted').exists()
            assert not (cwd / 'leftover').exists()
            assert Path(input_file).read_bytes() == b'case bytes'
            Path(input_file).write_bytes(b'guest output')
            assert Path(binary).stat().st_mode & 0o777 == 0o751
            assert not Path(binary).samefile(dataset.artifact('fixture.brcached'))
            assert (cwd / 'trace/resource').read_bytes() == b'original resource'
            assert self.concrete_fault_identity(int(patch, 16), binary) == (int(patch, 16), 'native')
            (cwd / 'trace/resource').write_bytes(b'dirty')
            Path(binary).write_bytes(b'dirty')
            (cwd / 'leftover').symlink_to(dataset.workdir)
            self.run_results = SimpleNamespace(success=True, timed_out=False)
            return SimpleNamespace(exit_info='ok', patch_hit_cnt=0, concrete_fault_addr=None,
                                   concrete_oracle='qasan-main-v2'), b'', b''

    from contextlib import closing
    from taosc_llm.evaluation import _EvaluationSession
    monkeypatch.setattr(execution, 'PrivateQemuRunner', Runner)
    with closing(_EvaluationSession()) as session:
        for _ in range(2):
            with session.validation(dataset) as validated:
                case = validated.case('system:0')
                assert execution.execute_capture(validated, case, 'p0', owned)['complete']
        with session.validation(dataset) as validated, monkeypatch.context() as patcher:
            patcher.setattr(execution.os, 'copy_file_range', lambda *args: 0)
            with pytest.raises(ExecutionUnavailable, match='copied-artifact-mismatch'):
                execution.execute_capture(validated, case, 'p0', owned)
    with dataset.validation() as validated:
        case = validated.case('system:0')
        for _ in range(2):
            assert execution.execute_capture(validated, case, 'p0', owned)['complete']
        # Even after a successful map load, each copied dependency must authenticate.
        dataset.artifact('fixture.brcached.e9map.json').write_bytes(b'changed')
        with pytest.raises(ExecutionUnavailable, match='copied-artifact-mismatch'):
            execution.execute_capture(validated, case, 'p0', owned)
    assert not list(owned.glob('execution-*'))
    assert dataset.artifact('trace/resource').read_bytes() == b'original resource'


@pytest.mark.parametrize('changed', ['fixture.orig', 'fixture.brcached', '.evaluation-input'])
def test_changed_private_copy_never_reaches_runner(tmp_path, monkeypatch, changed):
    dataset = FixtureDataset(tmp_path)
    case = {'input_path': 'input', 'input_sha256': sha256(tmp_path / 'input')}
    copy = execution.shutil.copyfile if changed == '.evaluation-input' else execution._copy_artifact

    def change_copy(source, destination, *args, **kwargs):
        result = copy(source, destination, *args, **kwargs)
        if Path(destination).name == changed:
            Path(destination).write_bytes(b'changed benign fixture')
        return result

    def forbidden_runner(*args, **kwargs):
        pytest.fail('changed copied bytes must fail before constructing a runner')

    if changed == '.evaluation-input':
        monkeypatch.setattr(execution.shutil, 'copyfile', change_copy)
    else:
        monkeypatch.setattr(execution, '_copy_artifact', change_copy)
    monkeypatch.setattr(execution.verifier.BinRadarQemuRunner, 'from_env', forbidden_runner)
    reason = 'copied-input-mismatch' if changed == '.evaluation-input' else 'copied-artifact-mismatch'
    with pytest.raises(ExecutionUnavailable, match=reason):
        execution.execute_capture(dataset, case, 'p0', tmp_path / 'owned')
    assert dataset.artifact('fixture.orig').read_bytes() == b'harmless'
    assert (tmp_path / 'input').read_bytes() == b'input'


@pytest.mark.parametrize('present', [False, True])
def test_private_qasan_command_requires_loadable_sibling(tmp_path, monkeypatch, present):
    qemu = tmp_path / 'afl-qemu-trace'
    qemu.write_bytes(b'host tracer')
    if present:
        library = qemu.with_name('libqasan.so')
        library.write_bytes(b'non-executable preload')
        library.chmod(0o400)
    monkeypatch.setattr(execution.paths, 'QASAN_QEMU_BIN', str(qemu))
    runner = PrivateQemuRunner(str(tmp_path), 'fixture', '@@', '0x10')
    with pytest.raises(ExecutionUnavailable, match='qasan-library-unavailable'):
        runner.get_qemu_stacktrace_command_for_binary(str(tmp_path / 'fixture.orig'), str(tmp_path / 'input'))


def test_execution_identity_binds_qasan_preload_bytes(tmp_path, monkeypatch):
    qemu = tmp_path / 'afl-qemu-trace'
    qemu.write_bytes(b'host tracer')
    library = qemu.with_name('libqasan.so')
    library.write_bytes(b'preload one')
    monkeypatch.setattr(execution.paths, 'QASAN_QEMU_BIN', str(qemu))
    first = execution.execution_identity()
    library.write_bytes(b'preload two')
    second = execution.execution_identity()
    assert first['qemu'] == second['qemu']
    assert first['qasan_library'] != second['qasan_library']
    library.unlink()
    assert execution.execution_identity()['qasan_library'] is None


def test_execution_identity_binds_shared_native_implementation(tmp_path, monkeypatch):
    from binradar import native_exec

    monkeypatch.setattr(execution.paths, 'QASAN_QEMU_BIN', str(tmp_path / 'absent-qemu'))
    implementation = tmp_path / 'native_exec.py'
    implementation.write_bytes(b'first native implementation')
    monkeypatch.setattr(native_exec, '__file__', str(implementation))
    first = execution.execution_identity()
    implementation.write_bytes(b'changed native implementation')
    second = execution.execution_identity()
    assert first['native'] != second['native']


def test_execution_identity_binds_allowed_native_environment(tmp_path, monkeypatch):
    qemu = tmp_path / 'afl-qemu-trace'
    qemu.write_bytes(b'host tracer')
    qemu.with_name('libqasan.so').write_bytes(b'host preload')
    monkeypatch.setattr(execution.paths, 'QASAN_QEMU_BIN', str(qemu))
    monkeypatch.setenv('PATH', '/first/host/path')
    first = execution.execution_identity()
    monkeypatch.setenv('PATH', '/second/host/path')
    second = execution.execution_identity()
    assert first['qemu'] == second['qemu']
    assert first['qasan_library'] == second['qasan_library']
    assert first['environment']['PATH'] != second['environment']['PATH']


@pytest.mark.parametrize('original', [False, True])
def test_silent_preload_failure_is_not_an_observation(tmp_path, monkeypatch, original):
    dataset = FixtureDataset(tmp_path)
    case = {'input_path': 'input', 'input_sha256': sha256(tmp_path / 'input')}
    class Runner(PrivateQemuRunner):
        def load_instruction_map(self, binary):
            pass
        def e9_metadata_for_binary(self, binary):
            return '', []
        def _test_with_capture(self, binary, patch_id, input_file, *, capture_cached, base_env):
            assert base_env['AFL_PATH'] == str(Path(execution.paths.QASAN_QEMU_BIN).resolve().parent)
            self.run_results = SimpleNamespace(
                success=True, timed_out=False,
                stderr="ERROR: ld.so: object '/host/libqasan.so' from LD_PRELOAD cannot be preloaded (cannot open shared object file): ignored.\n")
            return SimpleNamespace(exit_info='ok', patch_hit_cnt=0, concrete_fault_addr=None,
                                   concrete_oracle='qasan-main-v2'), b'', b''
    monkeypatch.setattr(execution, 'PrivateQemuRunner', Runner)
    monkeypatch.setenv('AFL_PATH', '/untrusted-parent-runtime')
    with pytest.raises(ExecutionUnavailable, match='qasan-preload-unavailable'):
        if original:
            execution.execute_original(dataset, case, tmp_path / 'owned')
        else:
            execution.execute_capture(dataset, case, 'p0', tmp_path / 'owned')


@pytest.mark.parametrize('original', [False, True])
@pytest.mark.parametrize('failure', ['deadline', 'probe-timeout', 'infrastructure', 'missing-probe'])
def test_target_timeouts_preserve_reason_without_admitting_partial_capture(
        tmp_path, monkeypatch, original, failure):
    dataset = FixtureDataset(tmp_path)
    case = {'input_path': 'input', 'input_sha256': sha256(tmp_path / 'input')}
    class Runner(PrivateQemuRunner):
        def load_instruction_map(self, binary):
            pass
        def e9_metadata_for_binary(self, binary):
            return '', []
        def _test_with_capture(self, *args, **kwargs):
            self.run_results = SimpleNamespace(success=failure != 'infrastructure',
                                               timed_out=failure == 'deadline')
            probe = (None if failure in ('deadline', 'missing-probe') else
                     SimpleNamespace(exit_info='timeout' if failure == 'probe-timeout' else 'ok'))
            return probe, b'partial patch', b'partial BRCH'
    monkeypatch.setattr(execution, 'PrivateQemuRunner', Runner)
    expected = 'timeout' if failure in ('deadline', 'probe-timeout') else 'execution-unavailable'
    with pytest.raises(ExecutionUnavailable, match=f'^{expected}$'):
        if original:
            execution.execute_original(dataset, case, tmp_path / 'owned')
        else:
            execution.execute_capture(dataset, case, 'p0', tmp_path / 'owned')
    assert list((tmp_path / 'owned').iterdir()) == []


@pytest.mark.parametrize('reason', ['timeout', 'unsupported-external-state',
                                    'qasan-library-unavailable', 'execution-unavailable'])
def test_host_evaluation_preserves_ignored_reason_without_success_or_cache(
        tmp_path, monkeypatch, reason):
    from taosc_llm import evaluation
    from test_evaluation import Dataset
    dataset = Dataset(tmp_path)
    monkeypatch.setattr(evaluation, 'execution_identity', lambda: {'fixture': True})
    def unavailable(*args):
        raise ExecutionUnavailable(reason)
    monkeypatch.setattr(evaluation, 'execute_capture', unavailable)
    cache = tmp_path / 'cache'
    result = evaluation.evaluate_dataset(dataset, '0', include_poc=False, cache_dir=cache)
    row = result['cases'][0]
    assert row['reason'] == row['neutral_baseline']['reason'] == reason
    assert row['status'] == row['neutral_baseline']['status'] == 'unavailable'
    assert row.get('ignored', False) == (reason in ('timeout', 'unsupported-external-state'))
    assert row.get('capture') is None and row['branches'] is None and row.get('outcome') is None
    assert row['report']['candidate']['outcome'] == 'unknown'
    assert row['report']['neutral_baseline']['outcome'] == 'unknown'
    assert result['quality']['counts']['improved'] == 0
    assert not list(cache.rglob('*.representatives.json'))
    assert not list(cache.rglob('*.brch*'))


def test_unexpected_execution_contract_error_is_not_ignored_timeout(tmp_path, monkeypatch):
    from taosc_llm import evaluation
    from test_evaluation import Dataset
    dataset = Dataset(tmp_path)
    monkeypatch.setattr(evaluation, 'execution_identity', lambda: {'fixture': True})
    def broken(*args):
        raise RuntimeError('broken execution contract')
    monkeypatch.setattr(evaluation, 'execute_capture', broken)
    with pytest.raises(RuntimeError, match='broken execution contract'):
        evaluation.evaluate_dataset(dataset, '0', include_poc=False, cache_dir=tmp_path / 'cache')


@pytest.mark.parametrize('destination', [0, 0x20])
def test_pie_candidate_capability_is_explicit_not_false_execution(tmp_path, destination):
    dataset = FixtureDataset(tmp_path)
    dataset.manifest['patch']['destination'] = destination
    header = bytearray(20)
    header[:6] = b'\x7fELF\x02\x01'
    header[16:18] = (3).to_bytes(2, 'little')
    dataset.artifact('fixture.brcached').write_bytes(header)
    dataset.manifest['artifacts']['fixture.brcached']['sha256'] = sha256(dataset.artifact('fixture.brcached'))
    case = {'input_path': 'input', 'input_sha256': sha256(tmp_path / 'input')}
    with pytest.raises(ExecutionUnavailable, match='pie-descriptor-relocation-capability-unavailable'):
        execution.execute_capture(dataset, case, 'p1', tmp_path / 'owned')


@pytest.mark.parametrize("expression", ["o0", "1 || o0", "0 && valid(o0)"])
def test_execution_rejects_unbound_observation_before_creating_worker(tmp_path, expression):
    from taosc_llm.family import parse_candidate
    dataset = FixtureDataset(tmp_path)
    descriptor = parse_candidate(dataset.patch_format, expression).descriptor
    case = {'input_path': 'input', 'input_sha256': sha256(tmp_path / 'input')}
    with pytest.raises(ValueError, match='observation'):
        execution.execute_capture(dataset, case, descriptor, tmp_path / 'owned')
    assert not (tmp_path / 'owned').exists()




