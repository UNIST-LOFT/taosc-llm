"""Exercise per-execution ownership without running a target or a provider."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier, local
from types import SimpleNamespace
import gc
import json
import os
import shutil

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
    case_file = (tmp_path / 'input').rename(tmp_path / 'input.zip')
    case = {'input_path': case_file.name, 'input_sha256': sha256(case_file)}
    observed = []
    class Runner(PrivateQemuRunner):
        def load_instruction_map(self, binary):
            pytest.fail('original observation must not load a cached instruction map')
        def e9_metadata_for_binary(self, binary):
            return '', []
        def _test_with_capture(self, binary, patch_id, input_file, *, capture_cached, base_env):
            assert Path(binary).name == 'fixture.orig'
            assert not capture_cached
            assert Path(input_file).name == '.evaluation-input.zip'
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


@pytest.fixture
def staged_dataset(tmp_path):
    from taosc_llm.preparation import prepare_dataset
    from test_preparation import preparation_inputs

    config, work, run = preparation_inputs(tmp_path)
    (work / 'poc').rename(work / 'poc.pdf')
    for env in (config, work / 'generate-concrete.env', work / 'generate-binradar.env'):
        env.write_text(env.read_text().replace('POC_INPUT=poc', 'POC_INPUT=poc.pdf'))
    patch = (work / 'patch-location').read_text()
    with config.open('a') as stream:
        stream.write(f'PATCH_LOC={patch}\nBRCACHED_E9_EXCLUDE_RANGES=0x700000000000-0x700000001000\n')
    (work / 'fixture.brcached').chmod(0o751)
    (work / 'trace').mkdir()
    (work / 'trace/resource').write_bytes(b'original resource')
    dataset = prepare_dataset(config, work, run, None, output=tmp_path / 'dataset',
                              analysis_provider='none')
    return dataset


def test_session_reuses_only_clean_private_artifacts(tmp_path, staged_dataset, monkeypatch):
    from taosc_llm.dataset import load_dataset
    from taosc_llm.evaluation import _EvaluationSession

    seen = local()
    owned = tmp_path / 'owned'
    dataset = staged_dataset

    class Runner(PrivateQemuRunner):
        def _test_with_capture(self, binary, patch_id, input_file, *, capture_cached, base_env):
            work = Path(self.dir)
            assert (work / 'fixture.brcached').exists() == capture_cached
            assert not Path(binary).samefile(dataset.artifact(Path(binary).name))
            assert base_env['HOME'] == base_env['TMPDIR'] == self.dir
            assert Path(input_file) == work / '.evaluation-input.pdf'
            assert Path(input_file).read_bytes() == b'case bytes'
            Path(input_file).write_bytes(b'guest output')
            seen.last = self, base_env, Path(binary), Path(binary).stat()
            self.run_results = SimpleNamespace(success=True, timed_out=False)
            return SimpleNamespace(exit_info='ok', patch_hit_cnt=0, concrete_fault_addr=None,
                                   load_bias=0, patch_loc=int(self.patch_loc, 16),
                                   concrete_oracle='qasan-main-v2'), b'', b''

    monkeypatch.setattr(execution, 'PrivateQemuRunner', Runner)
    barrier = Barrier(2)
    with closing(_EvaluationSession()) as session:
        def launch(original=False, root=owned):
            case = view.case('system:0')
            if original:
                execution.execute_original(view, case, root)
            else:
                assert execution.execute_capture(view, case, 'p0', root)['complete']
            assert not (seen.last[2].parent / '.evaluation-input.pdf').exists()
            return seen.last

        def pair():
            first = launch()
            # Both threads retain their own tree even when between calls.
            barrier.wait(timeout=5)
            second = launch()
            assert first[0] is not second[0] and first[1] is not second[1]
            assert first[2] == second[2] and os.path.samestat(first[3], second[3])
            return first[2].parent

        with session.validation(dataset) as view:
            pool = session.executor(2)
            pending = [pool.submit(pair) for _ in range(2)]
            a, b = [f.result() for f in pending]
            assert a != b
            _, _, cached, identity = launch()
            _, _, original, _ = launch(original=True)
            assert len({a, b, cached.parent, original.parent}) == 4
        with session.validation(dataset) as view:
            assert os.path.samestat(identity, launch()[3])
            other = launch(root=tmp_path / 'other')[2]
            assert tmp_path / 'other' in other.parents and not cached.exists()
        assert all(p.exists() for p in (a, b, original, other))
        with session.validation(load_dataset(dataset.root)) as view:
            assert not any(p.exists() for p in (a, b, original, other))
            assert launch()[2].exists()
    assert not list(tmp_path.rglob('execution-*'))
    assert (dataset.root / dataset.case('system:0')['input_path']).read_bytes() == b'case bytes'


@pytest.mark.parametrize('change', ['restored-time', 'link', 'scratch', 'nested', 'work-link',
                                    'missing', 'timeout', 'incomplete'])
def test_session_discards_stale_or_failed_worker(tmp_path, staged_dataset, monkeypatch, change):
    from taosc_llm.evaluation import _EvaluationSession

    dataset = staged_dataset
    owned = tmp_path / 'owned'
    outside = tmp_path / 'outside'
    outside.mkdir()
    sentinel = outside / '.evaluation-input.pdf'
    sentinel.write_bytes(b'untouched')
    seen = []

    class Runner(PrivateQemuRunner):
        def _test_with_capture(self, binary, patch_id, input_file, *, capture_cached, base_env):
            work = Path(self.dir)
            resource = work / 'trace/resource'
            assert not resource.is_symlink() and resource.read_bytes() == b'original resource'
            assert not (work / 'scratch').exists() and not (work / 'trace/extra').exists()
            assert Path(input_file).read_bytes() == b'case bytes'
            seen.append(work)
            self.run_results = SimpleNamespace(success=True, timed_out=False)
            raw = b''
            if len(seen) == 1:
                if change == 'restored-time':
                    before = resource.stat()
                    resource.write_bytes(b'X' * before.st_size)
                    os.utime(resource, ns=(before.st_atime_ns, before.st_mtime_ns))
                elif change == 'link':
                    resource.unlink()
                    resource.symlink_to(dataset.artifact('trace/resource'))
                elif change == 'scratch':
                    (work / 'scratch').write_bytes(b'unexpected')
                elif change == 'nested':
                    (work / 'trace/extra').mkdir()
                elif change == 'work-link':
                    shutil.rmtree(work)
                    work.symlink_to(outside)
                elif change == 'timeout':
                    self.run_results.timed_out = True
                elif change == 'incomplete':
                    raw = None
            return SimpleNamespace(exit_info='ok', patch_hit_cnt=0, concrete_fault_addr=None,
                                   load_bias=0, patch_loc=int(self.patch_loc, 16),
                                   concrete_oracle='qasan-main-v2'), b'', raw

    monkeypatch.setattr(execution, 'PrivateQemuRunner', Runner)
    with closing(_EvaluationSession()) as session, session.validation(dataset) as view:
        case = view.case('system:0')
        if change == 'timeout':
            with pytest.raises(ExecutionUnavailable, match='timeout'):
                execution.execute_capture(view, case, 'p0', owned)
        else:
            first = execution.execute_capture(view, case, 'p0', owned)
            assert first['complete'] == (change != 'incomplete')
        if change == 'missing':
            shutil.rmtree(seen[0].parent)
        assert execution.execute_capture(view, case, 'p0', owned)['complete']
        assert seen[0] != seen[1] and not seen[0].parent.exists()
    assert sentinel.read_bytes() == b'untouched'
    assert not list(owned.glob('execution-*'))


def test_abandoned_session_releases_workspace(tmp_path, staged_dataset, monkeypatch):
    from taosc_llm.evaluation import _EvaluationSession

    class Runner(PrivateQemuRunner):
        def _test_with_capture(self, binary, patch_id, input_file, *, capture_cached, base_env):
            self.run_results = SimpleNamespace(success=True, timed_out=False)
            return SimpleNamespace(exit_info='ok', patch_hit_cnt=0, concrete_fault_addr=None,
                                   load_bias=0, patch_loc=int(self.patch_loc, 16),
                                   concrete_oracle='qasan-main-v2'), b'', b''

    monkeypatch.setattr(execution, 'PrivateQemuRunner', Runner)
    session = _EvaluationSession()
    owned = tmp_path / 'owned'
    with session.validation(staged_dataset) as view:
        assert execution.execute_capture(view, view.case('system:0'), 'p0', owned)['complete']
    assert list(owned.glob('execution-*'))
    del session
    gc.collect()
    assert not list(owned.glob('execution-*'))


def test_repeated_workers_stage_only_frozen_runtime_files(tmp_path, monkeypatch, staged_dataset):
    dataset = staged_dataset
    patch = (dataset.workdir / 'patch-location').read_text()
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
                                   load_bias=0, patch_loc=int(self.patch_loc, 16),
                                   concrete_oracle='qasan-main-v2'), b'', b''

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


@pytest.fixture
def guix_qasan(tmp_path, monkeypatch):
    qemu = tmp_path / 'store/bin/afl-qemu-trace'
    library = tmp_path / 'store/lib/afl/libqasan.so'
    profile = tmp_path / 'profile/bin/afl-qemu-trace'
    for path in (qemu, library, profile):
        path.parent.mkdir(parents=True)
    qemu.write_bytes(b'host tracer')
    library.write_bytes(b'Guix preload')
    library.chmod(0o755)
    profile.symlink_to(qemu)
    monkeypatch.setattr(execution.paths, 'QASAN_QEMU_BIN', str(profile))
    monkeypatch.setenv('AFL_PATH', '/untrusted-parent-runtime')
    return qemu, library


def test_qasan_override_is_host_only(tmp_path, monkeypatch):
    import runpy

    override = str(tmp_path / 'bin/afl-qemu-trace')
    monkeypatch.setenv('BINRADAR_QASAN_QEMU', override)
    assert runpy.run_path(execution.paths.__file__)['QASAN_QEMU_BIN'] == override
    assert 'BINRADAR_QASAN_QEMU' not in execution.native_environment()
    monkeypatch.setenv('BINRADAR_QASAN_QEMU', '')
    defaults = runpy.run_path(execution.paths.__file__)
    assert defaults['QASAN_QEMU_BIN'] == str(defaults['_CHECKOUT'] / 'utils/binradar-aflplusplus/afl-qemu-trace')


def test_qasan_profile_resolves_guix_preload_and_prefers_sibling(guix_qasan, tmp_path):
    qemu, library = guix_qasan
    paths = execution.paths
    runner = execution.verifier.BinRadarQemuRunner(str(tmp_path), 'fixture', '@@', '0x10')
    assert paths.qasan_library(qemu) == paths.qasan_library() == library
    assert paths.qasan_library_dir() == library.parent
    assert runner.get_env_for_exec('0', binary=runner.original_binary())['AFL_PATH'] == str(library.parent)

    sibling = qemu.with_name('libqasan.so')
    sibling.symlink_to(library)
    assert paths.qasan_library() == sibling
    assert paths.qasan_library_dir(qemu) == qemu.parent
    sibling.unlink()
    library.unlink()
    assert paths.qasan_library() == sibling
    assert paths.qasan_library_dir() == qemu.parent
    assert runner.get_env_for_exec('0', binary=runner.original_binary())['AFL_PATH'] == '/untrusted-parent-runtime'


def test_private_qasan_command_requires_loadable_guix_preload(guix_qasan, tmp_path):
    qemu, library = guix_qasan
    runner = PrivateQemuRunner(str(tmp_path), 'fixture', '@@', '0x10')
    args = runner.original_binary(), str(tmp_path / 'input')
    assert runner.get_qemu_stacktrace_command_for_binary(*args)[0] == str(qemu)
    sibling = qemu.with_name('libqasan.so')
    sibling.touch(mode=0o400)
    with pytest.raises(ExecutionUnavailable, match='qasan-library-unavailable'):
        runner.get_qemu_stacktrace_command_for_binary(*args)
    sibling.unlink()
    library.chmod(0o400)
    with pytest.raises(ExecutionUnavailable, match='qasan-library-unavailable'):
        runner.get_qemu_stacktrace_command_for_binary(*args)


def test_execution_identity_binds_guix_preload_bytes(guix_qasan):
    qemu, library = guix_qasan
    first = execution.execution_identity()
    assert first['qemu'] == sha256(qemu)
    assert first['qasan_library'] == sha256(library)
    library.write_bytes(b'changed Guix preload')
    assert execution.execution_identity()['qasan_library'] != first['qasan_library']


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


def test_execution_identity_ignores_live_python_edits(tmp_path, monkeypatch):
    from binradar import native_exec

    monkeypatch.setattr(execution.paths, 'QASAN_QEMU_BIN', str(tmp_path / 'absent-qemu'))
    implementation = tmp_path / 'native_exec.py'
    implementation.write_bytes(b'first native implementation')
    monkeypatch.setattr(native_exec, '__file__', str(implementation))
    first = execution.execution_identity()
    implementation.write_bytes(b'changed native implementation')
    second = execution.execution_identity()
    assert first == second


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
def test_silent_preload_failure_is_not_an_observation(tmp_path, monkeypatch, original, guix_qasan):
    _, library = guix_qasan
    dataset = FixtureDataset(tmp_path)
    case = {'input_path': 'input', 'input_sha256': sha256(tmp_path / 'input')}
    class Runner(PrivateQemuRunner):
        def load_instruction_map(self, binary):
            pass
        def e9_metadata_for_binary(self, binary):
            return '', []
        def _test_with_capture(self, binary, patch_id, input_file, *, capture_cached, base_env):
            assert base_env['AFL_PATH'] == str(library.parent)
            self.run_results = SimpleNamespace(
                success=True, timed_out=False,
                stderr="ERROR: ld.so: object '/host/libqasan.so' from LD_PRELOAD cannot be preloaded (cannot open shared object file): ignored.\n")
            return SimpleNamespace(exit_info='ok', patch_hit_cnt=0, concrete_fault_addr=None,
                                   concrete_oracle='qasan-main-v2'), b'', b''
    monkeypatch.setattr(execution, 'PrivateQemuRunner', Runner)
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


@pytest.mark.parametrize('bias', [None, 0x31000000, 0x6500000000])
def test_pie_candidate_requires_observed_bias_and_exact_e9_map(tmp_path, monkeypatch, bias):
    from binradar.binradar_taosc_predicates import (
        CACHED_SNAPSHOT_HEADER, CACHED_SNAPSHOT_MAGIC, CACHED_SNAPSHOT_REGS, CACHED_SNAPSHOT_VERSION)
    dataset = FixtureDataset(tmp_path)
    header = bytearray(20)
    header[:6] = b'\x7fELF\x02\x01'
    header[16:18] = (3).to_bytes(2, 'little')
    binary = dataset.artifact('fixture.brcached')
    binary.write_bytes(header)
    sidecar = dataset.artifact('fixture.brcached.brobs.json')
    sidecar.write_text(json.dumps({**json.loads(sidecar.read_text()), 'artifact_sha256': sha256(binary)}))
    for path in (binary, sidecar):
        dataset.manifest['artifacts'][path.name]['sha256'] = sha256(path)
    case = {'input_path': 'input', 'input_sha256': sha256(tmp_path / 'input')}
    class Runner(PrivateQemuRunner):
        def load_instruction_map(self, binary):
            return {0xffffffffffffffe0: 0x12}
        def e9_metadata_for_binary(self, binary):
            return '0xffffffffffffff00-0x0', []
        def _test_with_capture(self, binary, patch_id, input_file, *, capture_cached, base_env):
            self.run_results = SimpleNamespace(success=True, timed_out=False)
            image = f'[main-image] [load-bias {bias:x}]\n' if bias is not None else ''
            probe = execution.verifier.BinRadarProbeResult.from_log(
                image + '[patch-info] [set true] [location 10]\n'
                f'[patch-cov] [location {(bias or 0) + 0x10:x}] [covered true] [hits 1]\n'
                '[qemu-exit] [kind crash] [detail target crash]\n[exit] [result crash]\n'
                '[fault-addr] [idx 0] [addr ffffffffffffffe0] [symbol target]\n')
            self._normalize_probe(probe, binary)
            raw = (CACHED_SNAPSHOT_HEADER.pack(CACHED_SNAPSHOT_MAGIC, CACHED_SNAPSHOT_VERSION, 0, 1, 0, 0, 0, 0)
                   + CACHED_SNAPSHOT_REGS.pack(*([0] * 16)))
            return probe, b'[patch] [id 0] [br 1] [v 0]\n', raw
    monkeypatch.setattr(execution, 'PrivateQemuRunner', Runner)
    if bias is None:
        with pytest.raises(ExecutionUnavailable, match='pie-load-bias-unavailable'):
            execution.execute_capture(dataset, case, 'p1', tmp_path / 'owned')
    else:
        result = execution.execute_capture(dataset, case, 'p1', tmp_path / 'owned')
        assert result['complete'] and result['branches'] == [1]
        assert result['load_bias'] == bias
        assert result['outcome']['fault_addr'] == 0x12
        assert result['outcome']['fault_source'] == 'relocated'


def test_pie_coverage_must_match_runtime_site():
    assert execution.verifier.BinRadarProbeResult.from_log(
        '[main-image] [load-bias 71234000]\n[patch-info] [set true] [location 10]\n'
        '[patch-cov] [location 71234011] [covered true] [hits 1]\n'
        '[qemu-exit] [kind end] [detail exit]\n[exit] [result ok]\n') is None


@pytest.mark.parametrize("expression", ["o0", "1 || o0", "0 && valid(o0)"])
def test_execution_rejects_unbound_observation_before_creating_worker(tmp_path, expression):
    from taosc_llm.family import parse_candidate
    dataset = FixtureDataset(tmp_path)
    descriptor = parse_candidate(dataset.patch_format, expression).descriptor
    case = {'input_path': 'input', 'input_sha256': sha256(tmp_path / 'input')}
    with pytest.raises(ValueError, match='observation'):
        execution.execute_capture(dataset, case, descriptor, tmp_path / 'owned')
    assert not (tmp_path / 'owned').exists()


def test_execute_capture_handles_large_truncated_rle_without_expanding_list(tmp_path, monkeypatch):
    from binradar.binradar_taosc_predicates import (
        CACHED_SNAPSHOT_FLAG_TRUNCATED, CACHED_SNAPSHOT_HEADER,
        CACHED_SNAPSHOT_MAGIC, CACHED_SNAPSHOT_VERSION)
    from taosc_llm.evaluation import _copy_capture

    dataset = FixtureDataset(tmp_path)
    case = {'input_path': 'input', 'input_sha256': sha256(tmp_path / 'input')}
    hits = 56_417_565

    class Runner(PrivateQemuRunner):
        def load_instruction_map(self, binary):
            return {}
        def e9_metadata_for_binary(self, binary):
            return '', []
        def _test_with_capture(self, binary, patch_id, input_file, *, capture_cached, base_env):
            self.run_results = SimpleNamespace(success=True, timed_out=False)
            probe = execution.verifier.BinRadarProbeResult.from_log(
                '[patch-info] [set true] [location 10]\n'
                f'[patch-cov] [location 10] [covered true] [hits {hits}]\n'
                '[qemu-exit] [kind crash] [detail target crash]\n[exit] [result crash]\n'
                '[fault-addr] [idx 0] [addr 10] [symbol target]\n')
            raw = CACHED_SNAPSHOT_HEADER.pack(
                CACHED_SNAPSHOT_MAGIC, CACHED_SNAPSHOT_VERSION, 0, 0, 0,
                CACHED_SNAPSHOT_FLAG_TRUNCATED, 0, 0)
            return probe, f'[patch-rle] [id 0] [br 0] [v 0] [n {hits}]\n'.encode(), raw

    monkeypatch.setattr(execution, 'PrivateQemuRunner', Runner)
    result = execution.execute_capture(dataset, case, 'p0', tmp_path / 'owned')
    assert result['complete'] is False
    assert result['branches'] is None
    assert result['branches_rle'] == [[0, hits]]
    assert result['total_hits'] == hits
    copied = _copy_capture(result)
    assert copied['branches'] is None
    assert copied['branches_rle'] == [[0, hits]]


def test_execute_capture_accepts_complete_rle_runs(tmp_path, monkeypatch):
    from binradar.binradar_taosc_predicates import (
        CACHED_SNAPSHOT_HEADER, CACHED_SNAPSHOT_MAGIC, CACHED_SNAPSHOT_REGS, CACHED_SNAPSHOT_VERSION)

    dataset = FixtureDataset(tmp_path)
    case = {'input_path': 'input', 'input_sha256': sha256(tmp_path / 'input')}

    class Runner(PrivateQemuRunner):
        def load_instruction_map(self, binary):
            return {}
        def e9_metadata_for_binary(self, binary):
            return '', []
        def _test_with_capture(self, binary, patch_id, input_file, *, capture_cached, base_env):
            self.run_results = SimpleNamespace(success=True, timed_out=False)
            probe = execution.verifier.BinRadarProbeResult.from_log(
                '[patch-info] [set true] [location 10]\n'
                '[patch-cov] [location 10] [covered true] [hits 3]\n'
                '[qemu-exit] [kind end] [detail exit]\n[exit] [result ok]\n')
            raw = b''.join(
                CACHED_SNAPSHOT_HEADER.pack(CACHED_SNAPSHOT_MAGIC, CACHED_SNAPSHOT_VERSION, 0, br, 0, 0, 0, 0)
                + CACHED_SNAPSHOT_REGS.pack(*([0] * 16))
                for br in (0, 0, 1)
            )
            return probe, b'[patch-rle] [id 0] [br 0] [v 0] [n 2]\n[patch-rle] [id 0] [br 1] [v 0] [n 1]\n', raw

    monkeypatch.setattr(execution, 'PrivateQemuRunner', Runner)
    result = execution.execute_capture(dataset, case, 'p0', tmp_path / 'owned')
    assert result['complete'] is True
    assert result['branches'] == [0, 0, 1]





