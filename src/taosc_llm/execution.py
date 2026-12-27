"""Private concrete execution using BinRadar's QASAN protocol inside the caller's container."""
from __future__ import annotations

from contextlib import contextmanager
import errno
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from threading import Lock, current_thread

from binradar import paths, observation_plan
from binradar import binradar_verifier as verifier
from binradar.binradar_feedback_capture import concrete_result
from binradar.binradar_taosc_predicates import (
    parse_cached_snapshots, parse_predicate_descriptor,
    validate_predicate_observations,
)
from binradar.native_exec import (
    ExecutionUnavailable, PrivateQemuRunner, native_environment, safe_input_suffix, sha256,
)

from binradar.binradar_capture import encode_capture_bytes
from .dataset import _ValidatedDataset


def _copy_artifact(source: Path, destination: Path, *, preserve_mode=True) -> None:
    # copy_file_range allows filesystem CoW but always creates a separate inode.
    # Cross-device copies and filesystems without this operation still work.
    with source.open('rb') as reader, destination.open('xb') as writer:
        size = remaining = os.fstat(reader.fileno()).st_size
        while remaining:
            try:
                copied = os.copy_file_range(reader.fileno(), writer.fileno(), remaining)
            except OSError as exc:
                if exc.errno not in (errno.EXDEV, errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL):
                    raise
                shutil.copyfileobj(reader, writer, length=1024 * 1024)
                break
            if not copied:
                raise ExecutionUnavailable('copied-artifact-mismatch')
            remaining -= copied
        if writer.tell() != size:
            raise ExecutionUnavailable('copied-artifact-mismatch')
    if preserve_mode:
        shutil.copystat(source, destination)


def _worker_artifacts(dataset, original: bool, test_cmd: str):
    """The concrete cache and worker must agree on all guest-visible files."""
    cached = dataset.binary + '.brcached'
    host_only = {cached + '.json', 'brobs_plan.inc', 'br-observation.h', 'predicates',
                 'patch-location', 'patch-destination', 'patch-format', 'stack-size',
                 'config.env', 'binradar.env', 'generate-concrete.env', 'generate-binradar.env'}
    if original:
        host_only.update((cached, cached + '.brobs.json', cached + '.e9map.json',
                          'observation-plan.json'))
    for name, record in dataset.manifest['artifacts'].items():
        if name in host_only and name not in test_cmd:
            continue
        # Probe and mutation metadata live under sources/, not the guest cwd.
        if 'path' not in record or record['path'].startswith('workdir/'):
            yield name, record


def _worker_files(dataset, original: bool, test_cmd: str):
    cached = dataset.binary + '.brcached'
    files = []
    directories = set()
    root = dataset.workdir
    for name, record in _worker_artifacts(dataset, original, test_cmd):
        source = dataset.artifact(name)
        if name in (cached, dataset.binary + '.orig') and source != root / name:
            raise ExecutionUnavailable('copied-artifact-mismatch')
        if source.is_relative_to(root):
            relative = source.relative_to(root)
            directories.update(relative.parents)
            files.append((source, relative, record['sha256']))
    return sorted(directories), files


def _stage_workdir(dataset, work: Path, original: bool, test_cmd: str):
    def inventory():
        return _worker_files(dataset, original, test_cmd)

    directories, files = (dataset._memo('worker-files', original, inventory)
                          if isinstance(dataset, _ValidatedDataset) else inventory())
    for relative in directories:
        (work / relative).mkdir(mode=0o700)
    for source, relative, digest in files:
        copied = work / relative
        if source.is_symlink() or not source.is_file():
            raise ExecutionUnavailable('copied-artifact-mismatch')
        _copy_artifact(source, copied)
        if getattr(dataset, '_inventory', None) is None and sha256(copied) != digest:
            raise ExecutionUnavailable('copied-artifact-mismatch')
    # Restore directory modes only after populating read-only resource trees.
    for relative in reversed(directories):
        shutil.copystat(dataset.workdir / relative, work / relative)
    return directories, files


class _Workspace:
    def __init__(self, directory):
        # TemporaryDirectory also retires an abandoned session's private files.
        self.temporary = tempfile.TemporaryDirectory(prefix='execution-', dir=directory)
        self.scratch = Path(self.temporary.name)
        self.work = self.scratch / 'work'
        self.input_file = self.work / '.evaluation-input'

    def close(self):
        if self.scratch.is_symlink() or not self.scratch.is_dir():
            self.scratch.unlink(missing_ok=True)
        self.temporary.cleanup()

    def remember(self, directories, files):
        # Parents precede children. Check every expected name without following
        # links, plus directory counts to exclude any additional scratch files.
        self.directories = [(self.scratch, self.scratch.lstat(), 1)]
        for relative in directories:
            path = self.work / relative
            self.directories.append((path, path.lstat(), len(os.listdir(path))))
        self.files = []
        for _, relative, digest in files:
            path = self.work / relative
            self.files.append((path, path.lstat(), digest))

    def clean(self):
        try:
            for path, before, count in self.directories:
                after = path.lstat()
                # mode (including file type), inode, device, links, uid, gid.
                # Creating/removing the input changes work's size and times.
                if (after[:6] != before[:6] or len(os.listdir(path)) != count
                        or (path != self.work and after.st_ctime_ns != before.st_ctime_ns)):
                    return False
            for path, before, digest in self.files:
                after = path.lstat()
                if (after[:7] != before[:7] or after.st_mtime_ns != before.st_mtime_ns
                        or after.st_ctime_ns != before.st_ctime_ns):
                    return False
                # The guest cannot restore ctime. If staging and input creation
                # shared a filesystem clock tick, a first write could share it
                # too. Authenticate that ambiguous file before trusting it again.
                if after.st_ctime_ns >= self.input_ctime and sha256(path) != digest:
                    return False
            return True
        except OSError:
            return False

    def remove_input(self):
        try:
            # Never unlink through a replaced parent after returning from native code.
            for path, before, _ in self.directories[:2]:
                # An immediately created symlink can reuse the removed
                # directory's inode, so device/inode equality alone is unsafe.
                after = path.lstat()
                if after.st_mode != before.st_mode or not os.path.samestat(after, before):
                    return False
            self.input_file.unlink()
            return True
        except OSError:
            return False


class _Workspaces:
    """One idle private tree per execution thread and mode, never a live runner."""

    def __init__(self):
        self._idle = {}
        self._lock = Lock()

    def close(self):
        # Session ownership guarantees all workers have drained.
        for workspace in self._idle.values():
            workspace.close()
        self._idle.clear()

    def take(self, directory, original):
        with self._lock:
            workspace = self._idle.pop((current_thread(), original), None)
        if workspace and (workspace.scratch.parent != directory or not workspace.clean()):
            workspace.close()
            return None
        return workspace

    def put(self, original, workspace):
        with self._lock:
            self._idle[current_thread(), original] = workspace


@contextmanager
def _workspace(dataset, directory, original, test_cmd):
    pool = (dataset._evaluation_session.workspaces
            if getattr(dataset, '_inventory', None) is not None else None)
    workspace = pool.take(directory, original) if pool else None
    try:
        if workspace is None:
            workspace = _Workspace(directory)
            inventory = _stage_workdir(dataset, workspace.work, original, test_cmd)
            if pool:
                workspace.remember(*inventory)
        workspace.complete = True
        yield workspace
        if pool and workspace.complete and workspace.remove_input():
            pool.put(original, workspace)
            workspace = None
    finally:
        if workspace is not None:
            workspace.close()


def _runtime_environment(dataset, runner, binary: Path, original: Path) -> dict:
    key = str(binary)

    def load():
        if binary != original:
            runner.load_instruction_map(key)
        return observation_plan.artifact_observation_environment(
            binary, original=original, expected_binding=dataset.observation_binding(),
            known_digests={name: dataset.manifest['artifacts'][name]['sha256']
                           for name in (binary.name, original.name)})

    if binary == original or not isinstance(dataset, _ValidatedDataset):
        return load()

    # The frozen ELF pair, map, sidecar and plan have the same identity in
    # every clean tree. Share their derivatives, never a runner or its paths.
    def parse():
        return (load(), runner._instruction_maps[key], runner._instruction_native_ranges[key],
                runner._instruction_entrypoints[key])

    (environment, runner._instruction_maps[key], runner._instruction_native_ranges[key],
     runner._instruction_entrypoints[key]) = dataset._memo('worker-runtime', None, parse)
    return environment


def _is_pie(binary: Path) -> bool:
    with binary.open("rb") as stream:
        header = stream.read(18)
    return (len(header) == 18 and header[:4] == b"\x7fELF"
            and int.from_bytes(header[16:], "little" if header[5] == 1 else "big") == 3)


def _execute(dataset, case: dict, descriptor: str, directory: Path, *, original=False) -> dict:
    """Run the original or an explicit descriptor, never manifest selection.

    Every call owns private runtime files, input, environment, cwd and runner.
    The ordinary collector's empty-manifest fallback is deliberately not used.
    """
    if isinstance(dataset, _ValidatedDataset) and not dataset._full:
        raise ValueError('read-only dataset scope cannot execute')
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Commands and copied inputs must remain valid after Popen changes cwd
    # into the worker, even when the caller supplied a relative cache path.
    directory = directory.resolve()
    settings = dataset.execution_environment()
    with _workspace(dataset, directory, original, settings['TEST_CMD']) as workspace:
        work = workspace.work
        original_binary = work / (dataset.binary + '.orig')
        binary = original_binary if original else work / (dataset.binary + '.brcached')
        if not binary.is_file() or not original_binary.is_file():
            raise ExecutionUnavailable('cached-artifact-unavailable')
        artifact_hash = dataset.manifest['artifacts'][binary.name]['sha256']

        pie = _is_pie(binary)
        input_suffix = safe_input_suffix(settings.get('POC_INPUT')) or safe_input_suffix(case.get('input_path'))
        workspace.input_file = work / f'.evaluation-input{input_suffix}'
        input_file = workspace.input_file
        if getattr(dataset, '_inventory', None) is not None:
            # The session owns the frozen sources. A fresh inode still isolates
            # guest writes; neither source nor copy needs another digest pass.
            source = dataset._verify({'path': case['input_path'], 'sha256': case['input_sha256']})
            _copy_artifact(source, input_file, preserve_mode=False)
            workspace.input_ctime = input_file.stat().st_ctime_ns
        else:
            source = (dataset.root / case['input_path']).resolve(strict=True)
            if sha256(source) != case['input_sha256']:
                raise ExecutionUnavailable('input-identity-mismatch')
            shutil.copyfile(source, input_file)
            if sha256(input_file) != case['input_sha256']:
                raise ExecutionUnavailable('copied-input-mismatch')
        runner = PrivateQemuRunner.from_env(str(work), settings)
        patch_id = '0'
        environment = native_environment()
        environment.update(HOME=str(work), TMPDIR=str(work), LC_ALL='C',
                           AFL_PATH=str(paths.qasan_library_dir()),
                           AFL_USE_QASAN='1', PATCH_ID=patch_id, TAOSC_PRED=descriptor,
                           BRCACHE_STACK_SIZE=str(runner.brcache_stack_size))
        environment.update(_runtime_environment(dataset, runner, binary, original_binary))
        ranges, _ = runner.e9_metadata_for_binary(str(binary))
        if ranges:
            environment['AFL_QEMU_INST_RANGES'] = ranges
        probe, text, raw = runner._test_with_capture(
            str(binary), patch_id, str(input_file),
            capture_cached=not original, base_env=environment)
        execution = runner.run_results
        if execution is not None and any(
                'libqasan.so' in line and 'cannot be preloaded' in line
                for line in getattr(execution, 'stderr', '').splitlines()):
            raise ExecutionUnavailable('qasan-preload-unavailable')
        if getattr(execution, 'failure_reason', None):
            raise ExecutionUnavailable(execution.failure_reason)
        if ((execution is not None and execution.timed_out)
                or (probe is not None and probe.exit_info == 'timeout')):
            raise ExecutionUnavailable('timeout')
        if (execution is None or not execution.success
                or probe is None or probe.exit_info not in ('ok', 'crash')):
            raise ExecutionUnavailable('execution-unavailable')
        if pie and (getattr(probe, "load_bias", None) is None
                    or probe.patch_loc != int(settings["PATCH_LOC"], 16)):
            raise ExecutionUnavailable("pie-load-bias-unavailable")
        if original:
            return {'artifact_sha256': artifact_hash, 'outcome': concrete_result(probe),
                    'patch_hits': getattr(probe, 'patch_hit_cnt', None)}
        parsed_runs = (verifier.BinRadarPatchResult.runs_from_log(text.decode(errors='replace'))
                       if text else None)
        if probe.patch_hit_cnt == 0 and not text:
            branch_runs, total_hits = [], 0
        elif (parsed_runs is None or parsed_runs[0] != int(patch_id)
              or parsed_runs[2] != probe.patch_hit_cnt):
            raise ExecutionUnavailable('branch-capture-mismatch')
        else:
            branch_runs, total_hits = parsed_runs[1], parsed_runs[2]
        
        binding = dataset.observation_binding()
        snapshots, error = (parse_cached_snapshots(
            raw, expected_observation_count=binding['count'],
            expected_observation_plan_crc32=binding['plan_crc32'])
            if raw is not None else ([], 'missing-brch'))
        if error is None and len(snapshots) == total_hits:
            branches = [br for br, count in branch_runs for _ in range(count)]
            complete = [s.branch for s in snapshots] == branches
        else:
            complete = False
            branches = ([br for br, count in branch_runs for _ in range(count)]
                        if total_hits <= 4096 else None)
        expected_cwe = dataset.patch_format == 'ERM CWE-805'
        if complete and any(s.patch_id != 0 or s.is_CWE805 != expected_cwe
                            or len(s.stack) != runner.brcache_stack_size
                            for s in snapshots):
            complete, error = False, 'capture-family-or-stack-mismatch'
        workspace.complete = complete
        raw = raw or b''
        digest = hashlib.sha256(raw).hexdigest()
        suffix, stored = encode_capture_bytes(raw) if complete else ('.brch', None)
        state = directory / (digest + suffix)
        if stored is not None:
            # State files are owned here, never in a producer's run directory.
            fd, part = tempfile.mkstemp(prefix='.state-', dir=directory)
            try:
                with os.fdopen(fd, 'wb') as stream:
                    stream.write(stored)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(part, state)
                if state.parent == getattr(dataset, '_state_directory', None):
                    key = (str(state), digest)
                    dataset._evaluation_session.index._put(('brch', key), raw, len(raw) + 512)
                    dataset._memo('parsed-brch', digest, lambda: tuple(snapshots))
            finally:
                if os.path.exists(part):
                    os.unlink(part)
        return {'path': str(state), 'sha256': digest, 'artifact_sha256': artifact_hash,
                'branches': branches, 'descriptor': descriptor, 'complete': complete,
                **({'branches_rle': [[br, count] for br, count in branch_runs],
                    'total_hits': total_hits} if branches is None else {}),
                **({"load_bias": probe.load_bias} if pie else {}),
                'observation': binding,
                'reason': error or ('none' if complete else 'capture-hit-mismatch'),
                'outcome': concrete_result(probe)}


def execute_capture(dataset, case: dict, descriptor: str, directory: Path) -> dict:
    """Collect explicit-descriptor cached states in a private owned worker."""
    parsed = parse_predicate_descriptor(descriptor)
    validate_predicate_observations(parsed, dataset.observation_binding()["count"])
    if descriptor != "p0" and isinstance(parsed, str) == (dataset.patch_format == "ERM CWE-805"):
        raise ValueError("capture descriptor family mismatch")
    return _execute(dataset, case, descriptor, directory)


def execute_original(dataset, case: dict, directory: Path) -> dict:
    """Observe the real .orig artifact; never substitute neutral .brcached states."""
    return _execute(dataset, case, 'p0', directory, original=True)


# Bump only for incompatible parser, execution or oracle semantics.
# Version 2 preserves the subject's input suffix; v1 observations may differ.
CACHE_VERSION = 2


def execution_identity() -> dict:
    """Bind the actual QASAN deployment, not mutable Python source files."""
    qemu = Path(paths.QASAN_QEMU_BIN).resolve()
    library = paths.qasan_library(qemu)
    return {'qemu': sha256(qemu) if qemu.is_file() else None,
            'qasan_library': sha256(library) if library.is_file() else None,
            'cache_version': CACHE_VERSION,
            'environment': native_environment(), 'oracle': verifier.CONCRETE_ORACLE}


def _versioned_runtime(saved: dict) -> dict:
    """Translate only the four old source identity fields to their first version."""
    sources = ('predicates', 'verifier', 'execution', 'native')
    if 'cache_version' in saved or not all(key in saved for key in sources):
        return saved
    return {**{k: v for k, v in saved.items() if k not in sources}, 'cache_version': 1}
