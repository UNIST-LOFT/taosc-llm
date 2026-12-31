"""Private preparation and bounded ownership for opt-in subject producers.

Deadlines are absolute ``time.monotonic()`` values. Starting a process never
waits for stage completion; the coordinator owns stage admission/watchdogs.
"""
from __future__ import annotations

import fcntl
import json
import math
import os
from pathlib import Path
import select
import shutil
import signal
import socket
import sys
import tempfile
import time
import uuid

from binradar.process_supervisor import Supervisor, _stat


class ProcessOwnershipError(RuntimeError):
    """An existing producer cannot safely be started again or reattached."""


def _identity(pid: int, *, parent: int | None = None) -> dict | None:
    state = _stat(pid)
    if state is None or parent is not None and state[0] != parent:
        return None
    return {"pid": pid, "started": state[1],
            "boot_id": Path('/proc/sys/kernel/random/boot_id').read_text().strip()}


def _pin(identity: dict) -> int:
    if _identity(identity['pid']) != identity:
        raise ProcessOwnershipError('producer identity lost; retain committed output as a gap')
    try:
        descriptor = os.pidfd_open(identity['pid'])
    except ProcessLookupError as error:
        raise ProcessOwnershipError('producer exited; no snapshot can be restored') from error
    if _identity(identity['pid']) != identity or select.select([descriptor], [], [], 0)[0]:
        os.close(descriptor)
        raise ProcessOwnershipError('producer identity lost; no replacement is permitted')
    return descriptor


def _started_descriptor(identity: dict | None, *, parent: int | None = None) -> int | None:
    # A short successful command can already be reaped during the startup
    # handshake. It remains a completed stage, not a failed producer start.
    if identity is None:
        return None
    try:
        descriptor = os.pidfd_open(identity['pid'])
    except ProcessLookupError:
        return None
    if _identity(identity['pid'], parent=parent) != identity:
        os.close(descriptor)
        return None
    return descriptor


def _publish(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, sort_keys=True) + '\n')
    temporary.replace(path)


class OwnedProcess:
    """One command and its dedicated descendant-owning Linux subreaper.

    The guardian inherits the writer lock, so a vanished coordinator cannot
    release output ownership while its children are still writing. Its existing
    EOF cleanup also drains descendants which create their own process sessions.
    """

    pid: int
    pgid: int

    @classmethod
    def start(cls, name, argv, *, cwd, log, env=None) -> OwnedProcess:
        cwd, log = Path(cwd).resolve(strict=True), Path(log).resolve()
        log.parent.mkdir(parents=True, exist_ok=True)
        owner = log.with_name(log.name + '.owner.json')
        lock = log.with_name(log.name + '.lock').open('a')
        try:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ProcessOwnershipError(f'{name}: active producer writer') from error
            if owner.exists():
                raise ProcessOwnershipError(f'{name}: recorded producer exists; attach or report a gap')
            result = cls()
            result.name, result.argv, result.cwd, result.log = name, list(map(str, argv)), cwd, log
            result._lock, result._owner = lock, owner
            result._terminal = {'path': str(owner.with_name(owner.name + '.terminal.json')),
                                'token': uuid.uuid4().hex}
            result._job = None
            result._guardian_fd = result._command_fd = None
            result._closed = False
            result._supervisor = Supervisor(.2, held_fds=(lock.fileno(),))
            result._job = result._supervisor.start(
                result.argv, cwd=cwd, stdout=log,
                stderr=log.with_name(log.name + '.stderr'), env=env, name=name,
                terminal=result._terminal)
            result.pid = result._job.pid
            result.pgid = result.pid  # Supervisor starts the command in its own session.
            guardian_pid = result._job.process.pid
            result._guardian = _identity(guardian_pid, parent=os.getpid())
            result._command = _identity(result.pid, parent=guardian_pid)
            result._guardian_fd = _started_descriptor(result._guardian, parent=os.getpid())
            result._command_fd = _started_descriptor(result._command, parent=guardian_pid)
            _publish(owner, result.record())
            return result
        except BaseException:
            try:
                if 'result' in locals():
                    # start() can fail after creating its guardian but before
                    # returning a Job. The supervisor still owns that tree.
                    result._supervisor.close()
            finally:
                if 'result' in locals():
                    result._release()
                else:
                    lock.close()
            raise

    @classmethod
    def attach(cls, record: dict) -> OwnedProcess:
        """Reuse the pinned guardian, including while it drains an exited leader."""
        if record.get('schema_version') != 1 or record.get('guardian') is None:
            raise ProcessOwnershipError('producer has no attachable ownership identity')
        owner = Path(record['owner'])
        if not owner.is_file() or json.loads(owner.read_text()) != record:
            raise ProcessOwnershipError('producer ownership record changed')
        guardian = _pin(record['guardian'])
        try:
            command_identity = record['command']
            if command_identity is not None:
                current = _identity(command_identity['pid'])
                if current is not None and current != command_identity:
                    raise ProcessOwnershipError('producer identity lost; no replacement is permitted')
            command = _started_descriptor(command_identity, parent=record['guardian']['pid'])
        except BaseException:
            os.close(guardian)
            raise
        result = cls()
        result.name, result.argv = record['name'], record['argv']
        result.cwd, result.log = Path(record['cwd']), Path(record['log'])
        result.pid, result.pgid = record['pid'], record['pgid']
        result._command, result._guardian = record['command'], record['guardian']
        result._command_fd, result._guardian_fd = command, guardian
        result._job, result._lock, result._owner = None, None, owner
        result._terminal = record.get('terminal')
        result._status = None
        result._closed = False
        return result

    @staticmethod
    def writer_active(record: dict) -> bool:
        """Check the recorded writer lock without taking over its process tree."""
        owner = Path(record['owner'])
        if not owner.is_file() or json.loads(owner.read_text()) != record:
            raise ProcessOwnershipError('producer ownership record changed')
        log = Path(record['log'])
        with log.with_name(log.name + '.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
        return False

    @staticmethod
    def completed_status(record: dict) -> int | None:
        """Recover a drained command's receipt only after its writer releases ownership."""
        owner = Path(record['owner'])
        if not owner.is_file() or json.loads(owner.read_text()) != record:
            raise ProcessOwnershipError('producer ownership record changed')
        terminal = record.get('terminal')
        if terminal is None:
            return None  # Historical owners have no durable terminal status.
        log = Path(record['log'])
        with log.with_name(log.name + '.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return None
            path = Path(terminal['path'])
            if not path.is_file():
                return None
            result = json.loads(path.read_text())
            guardian = record.get('guardian')
            if (result.get('token') != terminal['token']
                    or result.get('command_pid') != record['pid']
                    or guardian is not None and result.get('guardian_pid') != guardian['pid']
                    or result.get('survivors') != []
                    or type(result.get('returncode')) is not int):
                raise ProcessOwnershipError('producer terminal receipt differs from its ownership binding')
            return result['returncode']

    def record(self) -> dict:
        return {'schema_version': 1, 'name': self.name, 'argv': self.argv,
                'cwd': str(self.cwd), 'log': str(self.log), 'owner': str(self._owner),
                'pid': self.pid, 'pgid': self.pgid,
                'command': self._command, 'guardian': self._guardian,
                **({'terminal': self._terminal} if self._terminal is not None else {})}

    def poll(self) -> int | None:
        if self._job is not None:
            code = self._job.poll()
            # A launcher exit alone does not release its descendants or writer.
            if self._job.process.poll() is None:
                return None
            if self._job._survivors:
                raise ProcessOwnershipError(f'{self.name}: descendants survived cleanup')
            self._release()
            return code if code is not None else 255
        if self._closed:
            return self._status
        if select.select([self._guardian_fd], [], [], 0)[0]:
            self._status = self.completed_status(self.record())
            if self._status is None:
                self._status = 255  # A missing receipt cannot establish success.
            self._release()
            return self._status
        return None

    def send_signal(self, signum) -> None:
        """Signal the pinned command, never a recycled PID or unrelated group."""
        if self._command_fd is not None and not self._closed:
            try:
                signal.pidfd_send_signal(self._command_fd, signum)
            except ProcessLookupError:
                pass

    def stop(self, deadline, cooperative=True) -> int:
        """Request stop before waiting, then force bounded kill/reap of descendants.

        Cooperative resident *generation closure* is a separate socket operation;
        this method shuts down the owned process tree at the final deadline.
        """
        if not math.isfinite(deadline):
            raise ValueError('stop requires a finite monotonic deadline')
        if self._closed:
            return self.poll()
        remaining = max(0., deadline - time.monotonic())
        force_at = time.monotonic() + remaining / 2 if cooperative else time.monotonic()
        # The guardian signals every owned descendant once per escalation.
        # Signalling the leader here as well can interrupt its SIGINT cleanup.
        if self._job is not None:
            try:
                self._job._channel.send({'stop': True, 'force': not cooperative})
            except OSError:
                pass  # EOF already requests guardian cleanup.
        else:
            try:
                signal.pidfd_send_signal(self._guardian_fd, signal.SIGINT)
            except ProcessLookupError:
                return self.poll()
        forced = False
        while True:
            code = self.poll()
            if code is not None:
                return code
            now = time.monotonic()
            if not forced and now >= force_at:
                if self._job is not None:
                    try:
                        self._job._channel.send({'force': True})
                    except OSError:
                        pass
                else:
                    try:
                        signal.pidfd_send_signal(self._guardian_fd, signal.SIGTERM)
                    except ProcessLookupError:
                        return self.poll()
                forced = True
            if now >= deadline:
                raise TimeoutError(f'{self.name}: bounded cleanup has not reaped the guardian')
            # Startup can observe an already-reaped guardian before pidfd_open.
            # The local Job still owns its status channel and Popen reaping.
            descriptors = [] if self._guardian_fd is None else [self._guardian_fd]
            select.select(descriptors, [], [], min(.02, deadline - now))

    def _release(self):
        if self._closed:
            return
        self._closed = True
        for descriptor in (self._guardian_fd, self._command_fd):
            if descriptor is not None:
                os.close(descriptor)
        if self._job is not None:
            self._job._channel.connection.close()
        if self._lock is not None:
            self._lock.close()


def _python(module: str, *arguments) -> list[str]:
    return [sys.executable, '-m', module, *map(str, arguments)]


def _positive(value, name):
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be positive and finite')
    return value


def _child_timeout(value):
    _positive(value, 'child timeout')
    if int(value) != value:
        raise ValueError('child timeout must be a positive integer')
    return int(value)


class Preparation:
    """Disjoint private workdir, evidence outputs and per-stage execution scratch."""

    def __init__(self, source: Path, output: Path, *, execution_policy=None):
        self.execution_policy = execution_policy
        self.source = Path(source).resolve(strict=True)
        self.output = Path(output).resolve()
        if self.output.is_relative_to(self.source) or self.source.is_relative_to(self.output):
            raise ValueError('subject output overlaps immutable init source')
        self.workdir = self.output / 'workdir'
        self.concrete = self.output / 'concrete'
        self.plan = self.output / 'planning' / 'observation-plan.json'
        self.generation = self.output / 'generation'
        self.resident = self.output / 'resident'
        self.logs = self.output / 'logs'
        self.scratch = self.output / 'scratch'

    def stage_source(self) -> Path:
        """Copy common init bytes atomically; never include previous out/cache trees."""
        from binradar.binradar_setup import load_env
        from binradar.patch_selection import _copy_tree

        self.output.mkdir(parents=True, exist_ok=True)
        if self.execution_policy is not None:
            policy_path = self.output / 'execution-policy.json'
            if policy_path.exists() and json.loads(policy_path.read_text()) != self.execution_policy:
                raise ProcessOwnershipError('preparation execution policy changed')
            if not policy_path.exists():
                _publish(policy_path, self.execution_policy)
        with (self.output / '.preparation.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ProcessOwnershipError('preparation has an active writer') from error
            marker = {'schema_version': 1, 'source': str(self.source)}
            if self.workdir.exists():
                saved = self.workdir / '.preparation.json'
                if not saved.is_file() or json.loads(saved.read_text()) != marker:
                    raise ProcessOwnershipError('incomplete or foreign preparation; retain it as a gap')
                return self.workdir
            environment = load_env(self.source / 'generate-concrete.env')
            binary = environment['BINARY']
            if Path(binary).name != binary or binary in ('.', '..'):
                raise ValueError('init BINARY must be a basename')
            paths = [Path(environment[key]) for key in ('POC_DIR', 'POC_INPUT')]
            if any(path.is_absolute() or '..' in path.parts or path == Path('.') for path in paths):
                raise ValueError('init PoC paths must stay inside the private workdir')
            with tempfile.TemporaryDirectory(prefix='.prepare-', dir=self.output) as temporary:
                private = Path(temporary) / 'workdir'
                private.mkdir(mode=0o700)
                for name in ('args', 'poc', 'weakness', 'stack-size', 'patch-format', 'patch-location',
                             'destinations', 'generate-concrete.env', f'{binary}.orig'):
                    path = self.source / name
                    if path.is_file():
                        shutil.copy2(path, private / name)
                    elif name in ('patch-location', 'destinations', 'generate-concrete.env', f'{binary}.orig'):
                        raise FileNotFoundError(path)
                # Setup consumes config.env, not generate-concrete.env. Bind
                # it to the same frozen paths/argv whose inputs we just copied.
                shutil.copy2(self.source / 'generate-concrete.env', private / 'config.env')
                if self.execution_policy is not None:
                    from binradar.binradar_setup import save_env
                    config = load_env(private / 'config.env')
                    effective = self.execution_policy['effective']
                    config.update(BINRADAR_QEMU_EXEC_TIMEOUT=str(effective['case_timeout']),
                                  BINRADAR_QEMU_MEMORY_MB=str(effective['memory_mb']))
                    save_env(config, private / 'config.env')
                directory, poc = paths
                _copy_tree(self.source / directory, private / directory)
                if not (private / poc).exists():
                    (private / poc).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(self.source / poc, private / poc)
                if (self.source / 'trace').is_dir():
                    _copy_tree(self.source / 'trace', private / 'trace')
                _publish(private / '.preparation.json', marker)
                private.replace(self.workdir)
        return self.workdir

    def setup_argv(self) -> list[str]:
        return _python('binradar.binradar_setup', '--generate-concrete',
                       '-c', self.workdir, '-w', self.workdir)

    def concrete_argv(self, timeout, child_timeout=None) -> list[str]:
        argv = _python('binradar.cli', '--generate-concrete', '-w', self.workdir,
                       '--output', self.concrete, '--timeout', math.ceil(_positive(timeout, 'timeout')))
        if child_timeout is not None:
            argv += ['--forkserver-child-timeout', str(_child_timeout(child_timeout))]
        return argv

    def plan_argv(self, timeout, *, subject_timeout=None, max_wait=300,
                  fault_reference=None) -> list[str]:
        from binradar.binradar_setup import load_env
        environment = load_env(self.workdir / 'generate-concrete.env')
        if fault_reference is None:
            path = self.workdir / 'trace' / 'crash.address'
            text = path.read_text().strip() if path.exists() else ''
            if text:
                fault_reference = int(text, 16)
        argv = _python('binradar.plan_observations', '--stream', '--config', self.workdir / 'config.env',
                       '--binary', self.workdir / (environment['BINARY'] + '.orig'),
                       '--patch-location', (self.workdir / 'patch-location').read_text().strip(),
                       '--concrete-run', self.concrete, '--output-dir', self.plan.parent,
                       '--timeout', _positive(timeout, 'planning timeout'),
                       '--wait-timeout', _positive(max_wait, 'planning wait'))
        if fault_reference is not None:
            argv += ['--fault-reference', hex(fault_reference)]
        if subject_timeout is not None:
            argv += ['--subject-timeout', str(_positive(subject_timeout, 'subject timeout'))]
        return argv

    def stack_argv(self, timeout) -> list[str]:
        return _python('binradar.taosc_adapter', '--measure-stack', self.workdir,
                       '--timeout', _positive(timeout, 'stack measurement timeout'))

    def generation_inputs(self, weakness: str | None = None) -> dict:
        """Resolve providers and the explicitly prepared stack byte extent."""
        from binradar.taosc_adapter import read_stack_size
        inputs = {'stack_size': read_stack_size(self.workdir / 'stack-size')}
        if weakness is None:
            path = self.workdir / 'weakness'
            weakness = path.read_text().strip() if path.exists() else None
        if weakness == 'CWE-805':
            inputs.update(heap='plt', projection=True)
        elif weakness == 'CWE-416':
            # Preserve standalone-capable PLT tracking by default. A supplied
            # generation can explicitly select the engine-owned QASAN source.
            inputs['lifetime'] = True
            if self.execution_policy is not None:
                source = self.execution_policy['effective']['lifetime_source']
                if source != 'plt':
                    inputs['lifetime_source'] = source
        elif weakness == 'CWE-823':
            inputs['permissions'] = True
        return inputs

    def generation_argv(self, destination=None, *, observation_plan=None, stack_size=0,
                        registers_only=False, heap=None, projection=False, lifetime=False,
                        lifetime_source=None, permissions=False, quarantine_bytes=None) -> list[str]:
        plan = self.plan if observation_plan is None else Path(observation_plan).resolve()
        if not plan.is_file():
            raise ValueError('generation requires the completed frozen observation plan')
        argv = _python('binradar.binradar_setup', '--generate-gpe', '-w', self.workdir,
                       '--concrete-run', self.concrete, '--output', self.generation,
                       '--observation-plan', plan, '--stack-size', stack_size)
        if self.execution_policy is not None:
            argv += ['--execution-policy', str(self.output / 'execution-policy.json')]
        for key, value in (('destination', hex(destination) if destination is not None else None),
                           ('heap', heap), ('lifetime-source', lifetime_source),
                           ('quarantine-bytes', quarantine_bytes)):
            if value is not None:
                argv += ['--' + key, str(value)]
        for key, value in (('registers-only', registers_only), ('projection', projection),
                           ('lifetime', lifetime), ('permissions', permissions)):
            if value:
                argv.append('--' + key)
        return argv

    def resident_argv(self, timeout, child_timeout, *, attempts=0, entrypoint=None,
                      generation=None, concrete_run=None) -> list[str]:
        generation = self.generation if generation is None else Path(generation).resolve()
        concrete_run = self.concrete if concrete_run is None else Path(concrete_run).resolve()
        # Prebuilt-generation callers need no concrete setup/staging step. The
        # resident reads init bytes and copies all mutable execution state itself.
        source = self.workdir if self.workdir.is_dir() else self.source
        argv = _python('binradar.gpe_replay', '--generation', generation,
                       '--source', source, '--concrete-run', concrete_run,
                       '--output', self.resident, '--timeout', _positive(timeout, 'resident timeout'),
                       '--child-timeout', _child_timeout(child_timeout), '--attempts', attempts)
        if self.execution_policy is not None:
            effective = self.execution_policy['effective']
            if effective['mount_namespace']:
                argv.append('--mount-namespace')
            argv += ['--capture-max-bytes', str(effective['capture_max_bytes'])]
        if entrypoint is not None:
            argv += ['--entrypoint', hex(entrypoint)]
        return argv

    def start(self, name, argv) -> OwnedProcess:
        if not name or Path(name).name != name or name in ('.', '..'):
            raise ValueError('stage name must be a basename')
        cwd = self.scratch / name
        cwd.mkdir(parents=True, exist_ok=True, mode=0o700)
        environment = dict(os.environ)
        # A private cwd must not hide either editable source checkout.
        import binradar
        from binradar import paths
        environment['BINRADAR_QASAN_QEMU'] = paths.QASAN_QEMU_BIN
        roots = [str(Path(binradar.__file__).resolve().parent.parent),
                 str(Path(__file__).resolve().parents[2])]
        if environment.get('PYTHONPATH'):
            roots.append(environment['PYTHONPATH'])
        environment.update(PYTHONPATH=os.pathsep.join(roots), TMPDIR=str(cwd))
        return OwnedProcess.start(name, argv, cwd=cwd, log=self.logs / (name + '.log'), env=environment)


def stop_generation(endpoint: Path, timeout: float) -> dict:
    """Acknowledge collection closure without cancelling the current attempt."""
    _positive(timeout, 'resident control timeout')
    deadline = time.monotonic() + timeout
    def remaining():
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError('resident collection closure deadline reached')
        return seconds
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(remaining())
        connection.connect(str(Path(endpoint).resolve(strict=True)))
        connection.settimeout(remaining())
        connection.sendall(b'{"op":"stop-generation"}\n')
        data = bytearray()
        while b'\n' not in data:
            connection.settimeout(remaining())
            chunk = connection.recv(4096)
            if not chunk or len(data) + len(chunk) > 65536:
                raise ValueError('resident collection closure has no complete acknowledgement')
            data.extend(chunk)
        row = json.loads(bytes(data).split(b'\n', 1)[0])
        if not isinstance(row, dict) or row.get('accepted') is not True:
            raise ValueError(f'resident refused collection closure: {row}')
        return row
