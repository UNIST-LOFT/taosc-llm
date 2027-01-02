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


def _add_note(error: BaseException, note: str) -> None:
    """Keep secondary cleanup diagnostics on Python 3.10 as well as 3.11+."""
    notes = getattr(error, '__notes__', None)
    if notes is None:
        notes = []
        error.__notes__ = notes
    notes.append(note)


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
                                'control_path': str(owner.with_name(owner.name + '.control.json')),
                                'token': uuid.uuid4().hex}
            result._job = None
            result._guardian_fd = result._command_fd = None
            result._closed = False
            # The fallback grace covers an unannounced owner disconnect only.
            # Explicit stop requests carry their own absolute escalation time.
            result._supervisor = Supervisor(1., held_fds=(lock.fileno(),))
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
        except BaseException as error:
            try:
                if 'result' in locals():
                    # start() can fail after creating its guardian but before
                    # returning a Job. The supervisor still owns that tree.
                    result._supervisor.close()
            except BaseException as cleanup_error:
                _add_note(error, f'producer cleanup failed: {type(cleanup_error).__name__}: {cleanup_error}')
            finally:
                try:
                    if 'result' in locals():
                        result._release()
                    else:
                        lock.close()
                except BaseException as release_error:
                    _add_note(error, f'producer release failed: {type(release_error).__name__}: {release_error}')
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

    def request_stop(self, deadline, cooperative=True) -> None:
        """Begin idempotent shutdown without waiting; later requests only tighten it."""
        if not math.isfinite(deadline):
            raise ValueError('stop requires a finite monotonic deadline')
        if self._closed:
            return
        if self._job is not None and self._job.process.poll() is not None:
            self.poll()  # Drain/authenticate terminal status before releasing ownership.
            return
        now = time.monotonic()
        remaining = max(0., deadline - now)
        force_at = deadline - min(1., remaining / 4) if cooperative and remaining else now
        original = None
        try:
            if self._terminal is not None and self._terminal.get('control_path'):
                path = Path(self._terminal['control_path'])
                if path.exists():
                    previous = json.loads(path.read_bytes())
                    if previous.get('token') == self._terminal['token']:
                        force_at = min(force_at, previous['force_at'])
                _publish(path, {'token': self._terminal['token'], 'force_at': force_at})
            if self._job is not None:
                self._job._channel.send({'stop': True, 'force': not cooperative or remaining == 0,
                                         'force_at': force_at})
        except (OSError, ValueError) as error:
            if isinstance(error, (BrokenPipeError, ConnectionResetError)) and self._job is not None:
                # A natural exit can close the request direction immediately
                # after the nonblocking exit check. Drain its terminal event
                # before closing the response direction; poll still raises any
                # genuine status/protocol failure instead of hiding it.
                self.poll()
                if self._job._done and not self._job._survivors:
                    return
            original = error
            if self._job is not None:
                self._job._channel.connection.close()
        # A reattached owner has no channel. SIGINT is an idempotent wakeup,
        # not a second interrupt to the command's watermark publication.
        if self._job is None or original is not None:
            if self._guardian_fd is not None:
                try:
                    signal.pidfd_send_signal(self._guardian_fd,
                                            signal.SIGINT if cooperative else signal.SIGTERM)
                except ProcessLookupError:
                    pass
        if original is not None:
            raise original

    def stop(self, deadline, cooperative=True) -> int:
        """Request stop before waiting, then force bounded kill/reap of descendants.

        Cooperative resident *generation closure* is a separate socket operation;
        this method shuts down the owned process tree at the final deadline.
        """
        if not math.isfinite(deadline):
            raise ValueError('stop requires a finite monotonic deadline')
        if self._closed:
            return self.poll()
        now = time.monotonic()
        remaining = max(0., deadline - now)
        # Leave a bounded part of the supplied budget for forced kill/reap,
        # rather than truncating every cooperative terminal write at 0.2s.
        force_at = deadline - min(1., remaining / 4) if cooperative else now
        original = None

        def request(force=False):
            nonlocal original
            try:
                self.request_stop(deadline, cooperative=not force)
            except BaseException as error:
                if original is None:
                    original = error

        request(force=not cooperative or remaining == 0)
        forced = not cooperative or remaining == 0
        while True:
            if original is None:
                try:
                    code = self.poll()
                    if code is not None:
                        return code
                except BaseException as error:
                    original = error
            if original is not None:
                # Status is diagnostic, not the authority for whether this
                # guardian has exited. Reap independently and retain the first
                # failure even if a valid terminal receipt eventually arrives.
                exited = (self._job.process.poll() is not None if self._job is not None
                          else bool(select.select([self._guardian_fd], [], [], 0)[0]))
                if exited:
                    self._release()
                    raise original
            now = time.monotonic()
            if not forced and (original is not None or now >= force_at):
                request(force=True)
                forced = True
            if now >= deadline:
                error = TimeoutError(f'{self.name}: bounded cleanup has not reaped the guardian')
                if original is not None:
                    _add_note(original, str(error))
                    raise original
                raise error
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

    def __init__(self, source: Path, output: Path, *, execution_policy=None, frozen_view=None):
        from binradar.gpe_policy import validate_execution_policy
        self.execution_policy = (None if execution_policy is None
                                 else validate_execution_policy(execution_policy))
        self.source = Path(source).resolve(strict=True)
        self.output = Path(output).resolve()
        if self.output.is_relative_to(self.source) or self.source.is_relative_to(self.output):
            raise ValueError('subject output overlaps immutable init source')
        self.workdir = self.output / 'workdir'
        self.frozen_view = frozen_view
        if frozen_view is not None:
            frozen_view.validate(verify_inputs=False)
            if self.source != frozen_view.source:
                raise ValueError('preparation differs from frozen init source')
        self.concrete = self.output / 'concrete' if frozen_view is None else frozen_view.run
        self.plan = self.output / 'planning' / 'observation-plan.json'
        self.generation = self.output / 'generation'
        self.resident = self.output / 'resident'
        self.logs = self.output / 'logs'
        self.scratch = self.output / 'scratch'

    @property
    def input_source(self) -> Path:
        """Immutable init for frozen consumers; staged init for live producers."""
        if self.frozen_view is not None:
            return self.frozen_view.source
        return self.workdir

    def _configuration(self, environment: dict) -> dict:
        from binradar.binradar_setup import load_env
        frozen_path = next((path for path in (self.source / 'work' / 'config.env',
            self.source / 'config.env') if path.is_file()), None)
        config = {**environment, **(load_env(frozen_path) if frozen_path else {})}
        if self.frozen_view is not None:
            from binradar.frozen_corpus import collection_receipt
            receipt = collection_receipt(self.source)
            if receipt is not None:
                config.update(receipt.get('consumer_settings', {}))
        # Observation discovery is consumer-owned. Capture fresh overrides once;
        # resumed/lazy commands subsequently read the private saved config.
        config.update((key, value) for key, value in os.environ.items()
                      if key.startswith('BINRADAR_OBS_'))
        # The captured invocation owns input identity, not stale subject paths.
        for key in ('BINARY', 'POC_DIR', 'POC_INPUT', 'TEST_CMD', 'PATCH_LOC'):
            if key in environment:
                config[key] = environment[key]
        if self.frozen_view is not None:
            for key in ('POC_DIR', 'POC_INPUT'):
                config[key] = str(self.input_source / config[key])
        if self.execution_policy is not None:
            from binradar.gpe_policy import _FIELDS
            for field, (key, _) in _FIELDS.items():
                if key is not None:
                    value = self.execution_policy['effective'][field]
                    if value is None:
                        config.pop(key, None)
                    else:
                        config[key] = str(int(value)) if type(value) is bool else str(value)
        return config

    def stage_source(self) -> Path:
        """Publish private config; only live producers copy init execution bytes."""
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
            if self.frozen_view is not None:
                marker['frozen_inputs'] = self.frozen_view.binding
            if self.workdir.exists():
                saved = self.workdir / '.preparation.json'
                if not saved.is_file() or json.loads(saved.read_text()) != marker:
                    raise ProcessOwnershipError('incomplete or foreign preparation; retain it as a gap')
                return self.workdir
            environment = load_env(self.source / 'generate-concrete.env')
            config = self._configuration(environment)
            if self.frozen_view is None:
                binary = environment['BINARY']
                if Path(binary).name != binary or binary in ('.', '..'):
                    raise ValueError('init BINARY must be a basename')
                paths = [Path(environment[key]) for key in ('POC_DIR', 'POC_INPUT')]
                if any(path.is_absolute() or '..' in path.parts or path == Path('.') for path in paths):
                    raise ValueError('init PoC paths must stay inside the private workdir')
            with tempfile.TemporaryDirectory(prefix='.prepare-', dir=self.output) as temporary:
                private = Path(temporary) / 'workdir'
                private.mkdir(mode=0o700)
                from binradar.binradar_setup import save_env
                save_env(config, private / 'config.env')
                if self.frozen_view is None:
                    for name in ('args', 'poc', 'weakness', 'patch-format', 'patch-location',
                                 'destinations', 'generate-concrete.env', f'{binary}.orig'):
                        path = self.source / name
                        if path.is_file():
                            shutil.copy2(path, private / name)
                        elif name in ('patch-location', 'destinations', 'generate-concrete.env', f'{binary}.orig'):
                            raise FileNotFoundError(path)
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
        if self.frozen_view is not None:
            raise ValueError('frozen input consumption cannot run concrete setup')
        return _python('binradar.binradar_setup', '--generate-concrete',
                       '-c', self.workdir, '-w', self.workdir)

    def concrete_argv(self, timeout, child_timeout=None) -> list[str]:
        if self.frozen_view is not None:
            raise ValueError('frozen input consumption cannot launch concrete production')
        argv = _python('binradar.cli', '--generate-concrete', '-w', self.workdir,
                       '--output', self.concrete, '--timeout', math.ceil(_positive(timeout, 'timeout')))
        if child_timeout is not None:
            argv += ['--forkserver-child-timeout', str(_child_timeout(child_timeout))]
        return argv

    def plan_argv(self, timeout, *, subject_timeout=None, max_wait=300) -> list[str]:
        from binradar.binradar_setup import load_env
        source = self.input_source
        environment = load_env(source / 'generate-concrete.env')
        # Stream mode authenticates the committed qasan-main-v2 representative.
        # A legacy raw tracer PC is neither that oracle nor its address domain.
        argv = _python('binradar.plan_observations', '--stream', '--config', self.workdir / 'config.env',
                       '--binary', source / (environment['BINARY'] + '.orig'),
                       '--patch-location', (source / 'patch-location').read_text().strip(),
                       '--concrete-run', self.concrete, '--output-dir', self.plan.parent,
                       '--timeout', _positive(timeout, 'planning timeout'),
                       '--wait-timeout', _positive(max_wait, 'planning wait'))
        if self.frozen_view is not None:
            argv.remove('--stream')
            position = argv.index('--wait-timeout')
            del argv[position:position + 2]
            argv += ['--frozen-view', str(self.frozen_view.path)]
        config_path = self.workdir / 'config.env'
        config = (load_env(config_path) if config_path.is_file() else
                  self._configuration(environment))
        key = ('BINRADAR_OBS_CASE_TIMEOUT' if 'BINRADAR_OBS_CASE_TIMEOUT' in config
               else 'BINRADAR_QEMU_EXEC_TIMEOUT')
        if key in config:
            from binradar.binradar_utils import parse_positive_timeout
            argv += ['--case-timeout', str(parse_positive_timeout(key, config[key]))]
        if subject_timeout is not None:
            argv += ['--subject-timeout', str(_positive(subject_timeout, 'subject timeout'))]
        return argv

    def generation_inputs(self, weakness: str | None = None) -> dict:
        """Resolve the providers for the frozen subject weakness."""
        inputs = {}
        if weakness is None:
            path = self.input_source / 'weakness'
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

    def generation_argv(self, destination=None, *, observation_plan=None,
                        registers_only=False, heap=None, projection=False, lifetime=False,
                        lifetime_source=None, permissions=False, quarantine_bytes=None) -> list[str]:
        plan = self.plan if observation_plan is None else Path(observation_plan).resolve()
        if not plan.is_file():
            raise ValueError('generation requires the completed frozen observation plan')
        argv = _python('binradar.binradar_setup', '--generate-gpe', '-w', self.input_source,
                       '--concrete-run', self.concrete, '--output', self.generation,
                       '--observation-plan', plan)
        if self.frozen_view is not None:
            argv += ['--frozen-view', str(self.frozen_view.path)]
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

    def generation_fallback_argv(self, generation, *, observation_plan=None) -> list[str] | None:
        """Select a new output only for a completed, recorded provider refusal."""
        from dataclasses import asdict
        from binradar.gpe_generation import fresh_generation_fallback
        receipt = self.output / 'generation-fallback.json'
        if receipt.exists() and json.loads(receipt.read_bytes())['artifact'] == str(self.generation):
            return None  # A provider refusal never authorizes a retry chain.
        inputs = fresh_generation_fallback(generation, self.input_source)
        if inputs is None:
            return None
        previous = self.generation
        self.generation = previous.with_name(previous.name + '-allocator-fallback')
        _publish(self.output / 'generation-fallback.json', {
            'source_generation_id': generation.generation_id,
            'source_artifact': str(previous), 'artifact': str(self.generation),
            'allocator_availability': generation.manifest['providers']['allocator_availability'],
            'requested_inputs': asdict(inputs)})
        return self.generation_argv(generation.destination, observation_plan=observation_plan,
            **{key: getattr(inputs, key) for key in ('registers_only', 'heap', 'projection',
                'lifetime', 'lifetime_source', 'permissions', 'quarantine_bytes')})

    def resident_argv(self, timeout, child_timeout=None, *, attempts=0, entrypoint=None,
                      generation=None, concrete_run=None) -> list[str]:
        generation = self.generation if generation is None else Path(generation).resolve()
        concrete_run = self.concrete if concrete_run is None else Path(concrete_run).resolve()
        # Prebuilt-generation callers need no concrete setup/staging step. The
        # resident reads init bytes and copies all mutable execution state itself.
        source = self.input_source
        if self.frozen_view is None and not source.is_dir():
            source = self.source
        if child_timeout is None:
            child_timeout = (60 if self.execution_policy is None
                             else self.execution_policy['effective']['child_timeout'])
        argv = _python('binradar.gpe_replay', '--generation', generation,
                       '--source', source, '--concrete-run', concrete_run,
                       '--output', self.resident, '--timeout', _positive(timeout, 'resident timeout'),
                       '--child-timeout', _child_timeout(child_timeout), '--attempts', attempts)
        if self.execution_policy is not None:
            argv += ['--execution-policy', str(self.output / 'execution-policy.json')]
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
        config_path = self.workdir / 'config.env'
        if config_path.is_file() or self.frozen_view is not None:
            from binradar.binradar_setup import load_env
            config = (load_env(config_path) if config_path.is_file() else
                      self._configuration(load_env(self.input_source / 'generate-concrete.env')))
            settings = (('BRCACHE_MAX_CAPTURE_BYTES', 'TAOSC_LLM_MOUNT_NAMESPACE')
                        if self.frozen_view is not None else ())
            for key in tuple(environment):
                if key.startswith('BINRADAR_OBS_') or key in settings:
                    environment.pop(key)
            environment.update((key, value) for key, value in config.items()
                if key.startswith('BINRADAR_OBS_') or key in settings)
        if self.execution_policy is not None:
            from binradar.gpe_policy import _FIELDS
            for field, (key, _) in _FIELDS.items():
                if key is None:
                    continue
                value = self.execution_policy['effective'][field]
                if value is None:
                    environment.pop(key, None)
                else:
                    environment[key] = str(int(value)) if type(value) is bool else str(value)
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
