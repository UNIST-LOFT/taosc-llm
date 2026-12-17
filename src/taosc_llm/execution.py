"""Private concrete execution using BinRadar's QASAN protocol inside the caller's container."""
from __future__ import annotations

import errno
import hashlib
import os
from pathlib import Path
import shutil
import tempfile

from binradar import paths, observation_plan, native_exec
from binradar import binradar_verifier as verifier
from binradar.binradar_feedback_capture import concrete_result
from binradar.binradar_taosc_predicates import (
    parse_cached_snapshots, parse_predicate_descriptor,
    validate_predicate_observations,
)
from binradar.native_exec import (
    ExecutionUnavailable, PrivateQemuRunner, native_environment, sha256,
)

from .dataset import _ValidatedDataset, encode_capture_bytes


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


def _worker_files(dataset, original: bool, test_cmd: str):
    """Keep auxiliary resources, but not host build inputs or provenance."""
    cached = dataset.binary + '.brcached'
    host_only = {cached + '.json', 'brobs_plan.inc', 'br-observation.h', 'predicates',
                 'patch-location', 'patch-destination', 'patch-format', 'stack-size',
                 'config.env', 'binradar.env', 'generate-concrete.env', 'generate-binradar.env'}
    if original:
        host_only.update((cached, cached + '.brobs.json', cached + '.e9map.json',
                          'observation-plan.json'))
    files = []
    directories = set()
    root = dataset.workdir
    for name, record in dataset.manifest['artifacts'].items():
        if name in host_only and name not in test_cmd:
            continue
        source = dataset.artifact(name)
        if name in (cached, dataset.binary + '.orig') and source != root / name:
            raise ExecutionUnavailable('copied-artifact-mismatch')
        if source.is_relative_to(root):
            relative = source.relative_to(root)
            directories.update(relative.parents)
            files.append((source, relative, record['sha256']))
    return sorted(directories), files


def _stage_workdir(dataset, work: Path, original: bool, test_cmd: str) -> None:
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


def _runtime_environment(dataset, runner, binary: Path, original: Path) -> dict:
    key = str(binary)

    def load():
        if binary != original:
            runner.load_instruction_map(key)
        return observation_plan.artifact_observation_environment(
            binary, original=original, expected_binding=dataset.observation_binding())

    if binary == original or not isinstance(dataset, _ValidatedDataset):
        return load()

    # Every worker has just authenticated its own ELF pair, map, sidecar and
    # plan. Share only their read-only derivatives, never a runner or its paths.
    def parse():
        return (load(), runner._instruction_maps[key], runner._instruction_native_ranges[key],
                runner._instruction_entrypoints[key])

    (environment, runner._instruction_maps[key], runner._instruction_native_ranges[key],
     runner._instruction_entrypoints[key]) = dataset._memo('worker-runtime', None, parse)
    return environment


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
    with tempfile.TemporaryDirectory(prefix='execution-', dir=directory) as temporary:
        scratch = Path(temporary)
        work = scratch / 'work'
        settings = dataset.execution_environment()
        _stage_workdir(dataset, work, original, settings['TEST_CMD'])
        original_binary = work / (dataset.binary + '.orig')
        binary = original_binary if original else work / (dataset.binary + '.brcached')
        if not binary.is_file() or not original_binary.is_file():
            raise ExecutionUnavailable('cached-artifact-unavailable')
        artifact_hash = dataset.manifest['artifacts'][binary.name]['sha256']

        # Native PIE repair actions work, but the host QASAN path has not
        # established PIE hit-count/fault-address parity, even for exit(128).
        # A neutral p0 attempt never establishes nonneutral execution capability.
        with binary.open('rb') as stream:
            header = stream.read(20)
        if (len(header) >= 18 and header[:4] == b'\x7fELF'
                and int.from_bytes(header[16:18], 'little' if header[5] == 1 else 'big') == 3
                and descriptor != 'p0'):
            raise ExecutionUnavailable('pie-descriptor-relocation-capability-unavailable')
        input_file = work / '.evaluation-input'
        if getattr(dataset, '_inventory', None) is not None:
            # The session owns the frozen sources. A fresh inode still isolates
            # guest writes; neither source nor copy needs another digest pass.
            source = dataset._verify({'path': case['input_path'], 'sha256': case['input_sha256']})
            _copy_artifact(source, input_file, preserve_mode=False)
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
                           AFL_PATH=str(Path(paths.QASAN_QEMU_BIN).resolve().parent),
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
        if ((execution is not None and execution.timed_out)
                or (probe is not None and probe.exit_info == 'timeout')):
            raise ExecutionUnavailable('timeout')
        if (execution is None or not execution.success
                or probe is None or probe.exit_info not in ('ok', 'crash')):
            raise ExecutionUnavailable('execution-unavailable')
        if original:
            return {'artifact_sha256': artifact_hash, 'outcome': concrete_result(probe),
                    'patch_hits': getattr(probe, 'patch_hit_cnt', None)}
        patch = verifier.BinRadarPatchResult.from_log(text.decode(errors='replace')) if text else None
        if probe.patch_hit_cnt == 0 and not text:
            branches = []
        elif (patch is None or patch.patch_id != int(patch_id)
              or len(patch.br_selection) != probe.patch_hit_cnt):
            raise ExecutionUnavailable('branch-capture-mismatch')
        else:
            branches = patch.br_selection
        
        binding = dataset.observation_binding()
        snapshots, error = (parse_cached_snapshots(
            raw, expected_observation_count=binding['count'],
            expected_observation_plan_crc32=binding['plan_crc32'])
            if raw is not None else ([], 'missing-brch'))
        complete = error is None and len(snapshots) == len(branches) and [s.branch for s in snapshots] == branches
        expected_cwe = dataset.patch_format == 'ERM CWE-805'
        if complete and any(s.patch_id != 0 or s.is_CWE805 != expected_cwe
                            or len(s.stack) != runner.brcache_stack_size
                            for s in snapshots):
            complete, error = False, 'capture-family-or-stack-mismatch'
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


def execution_identity() -> dict:
    """Bind cache entries to the actual host tracer and evaluator implementations."""
    from binradar import binradar_taosc_predicates as predicates
    qemu = Path(paths.QASAN_QEMU_BIN).resolve()
    library = qemu.with_name('libqasan.so')
    return {'qemu': sha256(qemu) if qemu.is_file() else None,
            'qasan_library': sha256(library) if library.is_file() else None,
            'predicates': sha256(Path(predicates.__file__)),
            'verifier': sha256(Path(verifier.__file__)),
            'execution': sha256(Path(__file__)),
            'native': sha256(Path(native_exec.__file__)),
            'environment': native_environment(), 'oracle': verifier.CONCRETE_ORACLE}
