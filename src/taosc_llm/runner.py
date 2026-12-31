"""Supervise scoped ERM synthesis or authenticated Single normal verification."""

from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import os
import shutil
import socket
import struct
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from binradar.patch_selection import SelectionError, load_patch_selection
from binradar.process_supervisor import RunnerInterrupted, RunnerTimeout, Supervisor

from . import prepared_run
from .cli import COMPLETED_SYNTHESIS_STATUSES
from .llm_slots import LlmSlots
from .runner_options import allocate_run, parse_args
from .warm import bind_population, scope_summary, select_population, warm_population

_SEARCH_OPTIONS = ("search_timeout", "max_evaluations", "partial_stall_evaluations",
                   "objective_stall_evaluations", "max_atoms", "beam_width", "max_clauses",
                   "max_factors", "operand_depth", "search_policy")


class StageFailure(RuntimeError):
    """A required stage failed; its private logs retain the actual diagnostic."""


@contextmanager
def _directory_lock(path: Path, *, nofollow: bool = True, shared: bool = False):
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC
    if nofollow:
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags)
    try:
        try:
            mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
            fcntl.flock(descriptor, mode | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"another runner owns {path}") from error
        yield descriptor
    finally:
        os.close(descriptor)


def _read_json(path: Path) -> dict:
    with path.open() as stream:
        result = json.load(stream)
    if not isinstance(result, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return result


def _save(root: Path, record: dict) -> None:
    """Publish only complete summaries; search's own immutable journal is separate."""
    temporary = root / ".run.json.tmp"
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(record, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, root / "run.json")
        directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def _progress(args, root: Path, phase: str, status: str = "running") -> None:
    path = args.progress_file
    if path is None:
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with temporary.open("w") as stream:
            json.dump({"pid": os.getpid(), "updated_at": time.time(), "run_directory": str(root),
                       "mode": args.mode, "status": status, "phase": phase}, stream)
            stream.write("\n")
        os.replace(temporary, path)
    except OSError:
        pass
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def _options(args) -> dict:
    return {key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items() if not key.startswith("_")}


def _provider_preflight(args) -> None:
    from .bridge import adapter_command
    from binradar.native_exec import native_environment
    from .provider import load_provider

    # Parse only the explicit file, then discard the credentials. The probe has
    # no credential pipe, model request, inherited auth or user SDK discovery.
    load_provider(args.provider_env)
    command = [*adapter_command(args.pi_sdk_root), "--check"]
    with TemporaryDirectory(prefix="taosc-llm-preflight-") as temporary:
        root = Path(temporary)
        environment = native_environment()
        environment.update(HOME=temporary, TMPDIR=temporary, LC_ALL="C")
        with Supervisor(args.graceful_timeout) as supervisor:
            job = supervisor.start(command, cwd=root, env=environment,
                                   stdout=root / "stdout", stderr=root / "stderr", name="provider-preflight")
            if supervisor.wait(job, timeout=30) != 0:
                raise ValueError("Pi runtime preflight failed; check Node >=22.19 and the pinned SDK installation")


def _subject_preflight(args, patch_format, subject: Path) -> None:
    from binradar import binradar_setup as setup
    from binradar.binradar_config import resolve_concrete_input_schedule, validate_original_baseline
    from .preparation import _address

    def metadata(name):
        path = args.workdir / name
        return path if os.path.lexists(path) else subject / name

    _address(metadata("patch-location"))
    if not (args.concrete_only and args.stop_after == "generation"):
        destination = next((directory / name for directory in (args.workdir, subject)
                            for name in ("patch-destination", "destinations")
                            if os.path.lexists(directory / name)), metadata("patch-destination"))
        _address(destination, allow_zero=True)
        if patch_format == "ERM CWE-805":
            stack = int(metadata("stack-size").read_text().strip(), 0)
            if not 0 <= stack <= 1048576:
                raise ValueError("stack-size must be in 0..1048576")
            if setup.parse_allocator_trace(metadata("trace")) is None:
                raise ValueError("ERM CWE-805 requires a complete allocator trace")
    environment = setup.load_env(subject / "config.env")
    setup._validate_setup_timeouts(environment)
    for key in ("BINARY", "TEST_CMD", "POC_INPUT", "POC_DIR"):
        if key not in environment or (key != "TEST_CMD" and not environment[key].strip()):
            raise ValueError(f"{key} not found or empty in config.env")
    binary = environment["BINARY"]
    if Path(binary).name != binary or binary in (".", ".."):
        raise ValueError("BINARY must be an executable basename")
    if setup.resolve_poc(subject, args.workdir, environment["POC_INPUT"]) is None:
        raise ValueError("config.env POC_INPUT does not resolve to an existing file")
    if not any((directory / environment["POC_DIR"]).is_dir() for directory in (args.workdir, subject)):
        raise ValueError("config.env POC_DIR does not resolve to an existing directory")
    if args.concrete_run is None:
        validate_original_baseline(resolve_concrete_input_schedule(None, environment),
                                   environment.get("BINRADAR_FEEDBACK_MODE", "0") == "1")
    if args.stop_after == "synthesis" and args.mode == "manual":
        from .family import parse_candidate
        parse_candidate(patch_format, args.predicate)


def _bind_selection(args, expected=None) -> dict:
    selection = load_patch_selection(args.workdir)
    if args.mode == "single" and selection["selection"] != "single":
        raise SelectionError("--mode single requires a selected Single artifact")
    if expected is not None and selection != expected:
        raise SelectionError("selected patch identity changed since the recorded run")
    concrete = args.workdir / selection["concrete_run"]
    if args.concrete_run is not None and args.concrete_run.resolve() != concrete.resolve():
        raise ValueError("--concrete-run contradicts the authenticated selected concrete run")
    args.concrete_run = concrete
    args._patch_selection = selection
    return selection


def _stage_single_mutation(source: Path, private: Path, selection: dict) -> None:
    """Use the selected executable, not another setup build or ERM cache."""
    from contextlib import redirect_stdout
    from binradar import binradar_setup, binradar_utils, observation_plan
    from binradar.binradar_taosc_predicates import PATCH_FORMAT_TO_FAMILY
    from .preparation import _copy

    artifacts = selection["artifacts"]
    binary = selection["binary"]
    patched, original = binary + ".brpatched", binary + ".orig"
    private.mkdir(mode=0o700)

    def copy(name):
        ref = artifacts.get(name)
        if not isinstance(ref, dict) or _copy(source / name, private, name) != ref:
            raise SelectionError(f"selected artifact checksum mismatch: {name}")

    copy("binradar.env")
    env = binradar_setup.load_env(private / "binradar.env")
    family = PATCH_FORMAT_TO_FAMILY[selection["patch_format"]]
    if (env.get("BINARY") != binary or env.get("PATCH_LOC") != selection["patch_location"]
            or env.get("BINRADAR_PATCH_KIND") != family.value
            or env.get("TOTAL_PATCHES") != "1" or env.get("FILTER_TOTAL_PATCHES") != "1"):
        raise SelectionError("selected environment does not select exactly Single candidate 1")
    poc = str(Path(env.get("POC_INPUT", "")))
    target = selection.get("target")
    if (not isinstance(target, dict) or Path(poc).is_absolute() or ".." in Path(poc).parts
            or not isinstance(target.get("poc"), dict) or artifacts.get(poc) != target["poc"]
            or artifacts[original].get("sha256") != selection["concrete"].get("original_sha256")):
        raise SelectionError("selected Single original or PoC identity mismatch")
    for name in (poc, original, patched):
        copy(name)
    sidecars = (patched + ".e9map.json", patched + ".brobs.json")
    if any(name in artifacts for name in sidecars):
        for name in sidecars:
            copy(name)
        return

    # Earlier schema-5 selections retained the E9 input JSON but not the two
    # derived runtime sidecars. Recreate only those in the private workdir.
    copy(patched + ".json")
    with redirect_stdout(sys.stderr):
        metadata = binradar_setup.extract_e9_runtime_metadata(
            private / patched, private / (patched + ".json"), private / original,
            int(selection["patch_location"], 16), require_qemu_compatible=True)
    if binradar_utils.get_e9_metadata(env, "brpatched") != (
            metadata.exclude_ranges_str(), metadata.relocated_calls_str()):
        raise SelectionError("selected Single E9 metadata disagrees with binradar.env")
    observation_plan.publish_artifact_observations(private / patched, private / original)


def _selected_observation_plan(path: Path, selection: dict) -> dict:
    from binradar.observation_plan import load_observation_plan

    concrete = selection["concrete"]
    plan, binding = load_observation_plan(path, original_sha256=concrete["original_sha256"],
                                          patch_location=int(selection["patch_location"], 16))
    if plan.get("concrete_source") != {"identity_sha256": concrete["identity"]["sha256"],
                                       "minimizer_sha256": concrete["minimizer_sha256"]}:
        raise ValueError("observation plan does not bind the selected concrete producer; regenerate with --concrete-run")
    result = {"analysis_status": plan["analysis_status"], "binding": binding}
    if plan.get("k0_fallback") is True:
        result["k0_fallback"] = True
    return result


def _synthesis_options(args) -> None:
    if args.stop_after == "synthesis":
        if args.mode == "manual" and args.predicate is None:
            raise ValueError("manual synthesis requires --predicate")
        if args.mode == "llm" and args.provider_env is None:
            raise ValueError("LLM synthesis requires explicit --provider-env")


def _preflight(args) -> None:
    """Validate before reserving output or touching caller-owned producer data."""
    if args.resume:
        return None
    if args.mode == "single" or (args.dataset is None and os.path.lexists(args.workdir / "patch-selection.json")):
        selection = _bind_selection(args)
        if selection["selection"] == "single":
            if args.mount_namespace:
                raise ValueError("--mount-namespace requires owned ERM mutation generation, not Single verification")
            if args.mode == "paired":
                raise ValueError("paired evaluation requires an authenticated ERM selection")
            if args.stop_after == "preparation":
                raise ValueError("cached preparation requires an authenticated ERM selection")
            if args.observation_plan is not None:
                raise ValueError("an explicit observation plan cannot be applied to a selected Single artifact")
            if args.binradar_run is not None or args.replay_socket is not None:
                raise ValueError("selected Single verification cannot reuse ERM mutation/replay runs")
            if args.generation_timeout == 0:
                raise ValueError("selected Single verification requires a finite --generation-timeout")
            return None
        if args.observation_plan is not None:
            args._admitted_plan = _selected_observation_plan(args.observation_plan, selection)
            if args.prepared_run is not None:
                output = args.output or args.workdir / "out"
                if output.resolve().is_relative_to(args.prepared_run.resolve()):
                    raise ValueError("runner output cannot be inside the prepared run")
                args._prepared_files, args._prepared_digest = prepared_run.load(
                    args.prepared_run, selection, args.observation_plan, args._admitted_plan["binding"])
    elif args.plan_observations or args.observation_plan is not None:
        raise ValueError("observation planning/import requires an authenticated binradar-select-patch workdir")
    _synthesis_options(args)
    if args.dataset is not None:
        from .dataset import load_dataset
        dataset = load_dataset(args.dataset)
        if args.mode == "manual" and args.stop_after == "synthesis":
            from .family import parse_candidate
            parse_candidate(dataset.patch_format, args.predicate, observation_count=dataset.observation_binding()["count"])
    else:
        patch_format = None
        subject = args.workdir if getattr(args, "_patch_selection", None) else args.subject
        if not subject.is_dir() or not args.workdir.is_dir():
            raise ValueError("--subject and --workdir must identify an existing prepared subject")
        if not (args.concrete_only and args.stop_after == "generation"):
            format_path = args.workdir / "patch-format"
            if not os.path.lexists(format_path):
                format_path = subject / "patch-format"
            patch_format = format_path.read_text().strip()
            if not patch_format:
                raise ValueError(f"patch-format is empty: {format_path}")
            if patch_format not in ("ERM generic", "ERM CWE-805"):
                raise ValueError(f"unsupported or unbound patch-format: {patch_format} ({format_path}); "
                                 "prepare an authenticated binradar-select-patch selection")
        if not (args.workdir / "patch-location").is_file():
            raise ValueError(f"{args.workdir} has no patch-location; prepare Taosc artifacts first")
        if not (subject / "config.env").is_file():
            raise ValueError(f"subject config.env not found: {subject}")
        if args.concrete_run is not None:
            manifest = args.concrete_run / "minimizer.sbsv"
            if not manifest.is_file() or not manifest.stat().st_size:
                raise ValueError(f"--concrete-run requires a completed nonempty {manifest}")
        if args.binradar_run is not None and not (args.binradar_run / "binradar.br").is_file():
            raise ValueError(f"--binradar-run has no committed binradar.br: {args.binradar_run}")
        if args.replay_socket is not None:
            expected = args.binradar_run / "replay.sock"
            if args.replay_socket.resolve() != expected.resolve():
                raise ValueError("--replay-socket must belong to --binradar-run")
        _subject_preflight(args, patch_format, subject)
    if args.replay_socket is not None:
        from . import replay
        if args.dataset is not None:
            replay.validate_dataset(dataset, args.replay_socket)
        else:
            state = replay.status(args.replay_socket)
            if state["state"] not in ("ready", "evaluating"):
                raise ValueError("external replay endpoint must be ready before reuse")
    if args.mode in ("llm", "paired") and args.stop_after == "synthesis":
        _provider_preflight(args)
    if (args.mode != "no-llm" and args.dataset is None
            and args.stop_after not in ("observations", "preparation", "generation")):
        rea = args.rea or os.environ.get("TAOSC_LLM_REA")
        if rea:
            executable = shutil.which(rea)
            if executable is None:
                raise ValueError(f"REA executable not found: {rea}")
            args.rea = os.path.abspath(executable)
        elif not (Path(__file__).absolute().parents[2] / "static-runtime.scm").is_file() or not shutil.which("guix"):
            raise ValueError("pass --rea or set TAOSC_LLM_REA; no installed pinned REA runtime available")
    return None


def _resume_record(root: Path, args) -> dict:
    path = root / "run.json"
    if path.is_symlink():
        raise ValueError("runner summary must not be a symlink")
    record = _read_json(path)
    if record.get("schema_version") != 1 or record.get("engine") != "taosc-llm-run":
        raise ValueError("--resume requires a taosc-llm-run session")
    if record.get("mode") == "paired" or "pair_directory" in record:
        raise ValueError("paired snapshots cannot be resumed; start a fresh pair")
    selected = record.get("patch_selection")
    if selected is not None:
        source = record.get("selection_workdir")
        if not isinstance(source, str) or not Path(source).is_absolute():
            raise ValueError("runner selection workdir is missing")
        if args._workdir_explicit and args.workdir.resolve() != Path(source).resolve():
            raise ValueError("resume must preserve the recorded selection workdir")
        args.workdir = Path(source)
        _bind_selection(args, selected)
        if selected["selection"] == "single":
            if args.replay_socket is not None:
                raise ValueError("selected Single verification cannot reuse ERM replay runs")
            if args.mode != record.get("mode") or args.dataset is not None:
                raise ValueError("Single resume must preserve the recorded mode and workdir selection")
            if args.generation_timeout == 0:
                raise ValueError("selected Single verification requires a finite --generation-timeout")
            return record
    if record.get("mode") != "no-llm" or args.mode != "no-llm":
        raise ValueError("--resume requires a no-llm search or authenticated Single session")
    if not (root / "result" / "identity.json").is_file():
        raise ValueError("search was not initialized; reuse the prepared dataset in a fresh run")
    saved = record.get("options")
    if (not isinstance(saved, dict) or not isinstance(record.get("dataset"), str)
            or any(name not in saved for name in ("execution_workers", *_SEARCH_OPTIONS))):
        raise ValueError("runner resume metadata is incomplete")
    if not args._search_policy_explicit and (saved.get("plan_observations") or saved.get("observation_plan")):
        args.search_policy = saved["search_policy"]
    for name in ("execution_workers", *_SEARCH_OPTIONS):
        if getattr(args, name) != saved[name]:
            raise ValueError(f"resume must preserve --{name.replace('_', '-')}")
    dataset = Path(record["dataset"])
    if args.dataset is not None:
        actual = args.dataset.parent if args.dataset.name == "manifest.json" else args.dataset
        expected = dataset.parent if dataset.name == "manifest.json" else dataset
        if actual.resolve() != expected.resolve():
            raise ValueError("resume must preserve the recorded dataset")
    args.dataset = dataset
    saved_socket = record.get("replay_socket")
    if args.replay_socket is not None and str(args.replay_socket) != saved_socket:
        raise ValueError("resume must preserve the recorded replay socket")
    args.replay_socket = Path(saved_socket) if saved_socket else None
    # No source setup, generator restart or new snapshot can restore old replay identity.
    return record


def _python(module: str, *arguments) -> list[str]:
    return [sys.executable, "-u", "-m", module, *map(str, arguments)]


def _cli(entry: str, *arguments) -> list[str]:
    # The entrypoint is a host literal, never a caller-supplied Python fragment.
    return [sys.executable, "-u", "-c",
            f"from taosc_llm.cli import {entry}; raise SystemExit({entry}())", *map(str, arguments)]


def _new_record(args, root: Path) -> dict:
    record = {"schema_version": 1, "engine": "taosc-llm-run", "mode": args.mode,
              "run_directory": str(root), "options": _options(args), "created_at": time.time(),
              "verified": False, "binradar_verification": "not_run"}
    selection = getattr(args, "_patch_selection", None)
    if selection is not None:
        record.update(patch_selection=selection, selection_workdir=str(args.workdir))
        if selection["selection"] == "single":
            record.update(publication=selection["publication"], publication_status="published",
                          verification={"status": "not_run", "final_observed": False})
    return record


def _reserve_arms(args, root: Path, record: dict):
    """Reserve both ordinary runs before launching anything. Never adopt an existing arm."""
    record["arms"] = {}
    for mode in ("no-llm", "llm"):
        arm = copy.copy(args)
        arm.mode = mode
        if mode == "no-llm":
            arm.provider_env = arm.pi_sdk_root = arm.rea = arm.max_rounds = None
            arm.session_feedback = False
            arm.llm_slots = arm.llm_slot_dir = arm._llm_pool = None
        if args.output is not None:
            arm.output = root / mode
        else:
            arm.run_prefix = f"{args.run_prefix}-{mode}"
            arm.run_id = root.name.rsplit("-", 1)[1]
        directory = allocate_run(arm)
        summary = _new_record(arm, directory)
        summary.update(pair_directory=str(root), status="not_run", exit_code=None)
        _save(directory, summary)
        record["arms"][mode] = {"run_directory": str(directory), "status": "not_run"}
        yield arm, directory, summary


class Experiment:
    def __init__(self, args, root: Path, record: dict, supervisor: Supervisor, *, owner=None):
        self.args, self.root, self.record, self.supervisor = args, root, record, supervisor
        self.owner = owner
        self.pinned_socket = None
        self.concrete_job = self.resident_job = self.ready_job = None
        self.concrete_started = self.ready_started = None
        self.warm_population = None
        self.shutting_down = False
        attempts = record.setdefault("attempts", [])
        self.log = root / "logs" / f"attempt-{len(attempts):05d}"
        self.log.mkdir(mode=0o700, parents=True)
        self.attempt: dict = {"started_at": time.time(), "logs": str(self.log), "stages": []}
        attempts.append(self.attempt)
        record.update(status="running", exit_code=None)
        for key in ("error", "cleanup_error", "synthesis", "synthesis_result"):
            record.pop(key, None)
        self.persist()
        self.progress(f"{args.mode}:starting")

    def progress(self, phase: str, status: str = "running") -> None:
        owner = self.owner or self
        _progress(owner.args, owner.root, phase, status)

    def persist(self):
        self.record["updated_at"] = time.time()
        _save(self.root, self.record)

    def _start(self, name, command, *, cwd=None, structured=True):
        self.supervisor.check()
        print(f"[{name}] logs: {self.log / name}", file=sys.stderr, flush=True)
        stdout = self.log / (name + (".json" if structured else ".log"))
        stderr = self.log / (name + ".stderr.log") if structured else stdout
        stage = {"name": name, "started_at": time.time(), "stdout": str(stdout),
                 "stderr": str(stderr), "status": "running"}
        self.attempt["stages"].append(stage)
        self.persist()
        phase = ({"llm": "llm", "no-llm": "no_llm"}.get(self.args.mode)
                 if name == "synthesis" else None)
        operation = f"ready+{name}" if self.ready_job is not None else name
        self.progress(phase or f"{self.args.mode}:{operation}")
        from binradar import paths
        environment = dict(os.environ, BINRADAR_QASAN_QEMU=paths.QASAN_QEMU_BIN)
        job = self.supervisor.start(command, cwd=cwd, env=environment,
                                    stdout=stdout, stderr=stderr, name=name)
        stage["pid"] = job.pid
        self.persist()
        return job

    def _finish(self, job, code):
        stage = next(item for item in reversed(self.attempt["stages"]) if item["name"] == job.name)
        if stage["status"] == "running":
            stage.update(exit_code=code, ended_at=time.time(), status="finished")
            self.persist()
        return code

    def health(self):
        if self.owner is not None:
            return self.owner.health()
        self.supervisor.check()
        if self.concrete_job is not None:
            code = self.concrete_job.poll()
            if code is not None:
                self._finish(self.concrete_job, code)
                self.concrete_job = None
                if code != 0:
                    raise StageFailure(f"concrete producer failed (exit {code}); see {self.log}")
            elif self.args.concrete_timeout and time.monotonic() - self.concrete_started >= self.args.concrete_timeout:
                raise RunnerTimeout(self.concrete_job, self.args.concrete_timeout)
        if self.resident_job is not None and not self.shutting_down:
            code = self.resident_job.poll()
            if code is not None:
                self._finish(self.resident_job, code)
                raise StageFailure(f"resident producer exited before shutdown (exit {code}); see {self.log}")

        if self.ready_job is not None:
            job = self.ready_job
            code = job.poll()
            if code is not None:
                self._complete_stage(job, code)
                self.ready_job = None
                active = self.attempt['stages'][-1]
                if active['status'] == 'running':
                    self.progress(f"{self.args.mode}:{active['name']}")
            elif self.args.ready_timeout and time.monotonic() - self.ready_started >= self.args.ready_timeout:
                raise RunnerTimeout(job, self.args.ready_timeout)

    def _complete_stage(self, job, code):
        self._finish(job, code)
        if code == 130:
            raise RunnerInterrupted()
        if code != 0:
            raise StageFailure(f"{job.name} failed (exit {code}); see {self.log}")

    def stage(self, name, command, *, timeout=None, cwd=None, structured=True):
        job = self._start(name, command, cwd=cwd, structured=structured)
        code = self.supervisor.wait(job, timeout=self.args.stage_timeout if timeout is None else timeout,
                                    tick=self.health)
        self._complete_stage(job, code)
        self.health()
        return code

    def resolve_rea(self) -> str:
        rea = self.args.rea or os.environ.get("TAOSC_LLM_REA")
        if not rea:
            package = Path(__file__).absolute().parents[2]
            recipe = package / "static-runtime.scm"
            if not recipe.is_file() or not shutil.which("guix"):
                raise ValueError("pass --rea or set TAOSC_LLM_REA; no installed pinned REA runtime available")
            self.stage("resolve-rea", ["guix", "package", f"--profile={package / '.guix-rea'}",
                                      f"--install-from-file={recipe}"], structured=False)
            rea = str(package / ".guix-rea" / "bin" / "rea")
        executable = shutil.which(rea)
        if executable is None:
            raise ValueError(f"REA executable not found: {rea}")
        return os.path.abspath(executable)

    def _copy_selection(self, selection: dict, name: str) -> Path:
        """Give native setup owned bytes, never the immutable selected workdir."""
        private = self.log / name
        private.mkdir(mode=0o700)
        for relative in prepared_run.selection_inputs(selection):
            target = private / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.args.workdir / relative, target)
        return private

    def _prepare_observations(self, selection: dict, workdir: Path, concrete: Path) -> None:
        """Plan against original-only evidence; activate only in our cache-build copy."""
        from .preparation import _copy

        args = self.args
        source = args.observation_plan or self.root / "observation-analysis" / "observation-plan.json"
        record = self.record["observation_plan"] = {"source": "generated" if args.plan_observations else "supplied",
                                                  "path": str(source)}
        self.persist()
        if args.plan_observations:
            subject = args.subject
            if not args._subject_explicit:
                source_meta = selection.get("source")
                configuration = source_meta.get("configuration") if isinstance(source_meta, dict) else None
                subject_path = configuration.get("subject") if isinstance(configuration, dict) else None
                if not isinstance(subject_path, str) or not Path(subject_path).is_absolute():
                    raise ValueError("selected observation planning requires an absolute source configuration subject")
                subject = Path(subject_path)
            config = subject / "config.env"
            fault_reference = (args.observation_fault_reference if args.observation_fault_reference is not None
                               else selection["target"]["fault_addr"])
            record.update(config=str(config), timeout=args.observation_timeout, fault_reference=hex(fault_reference))
            self.persist()
            try:
                self.stage("plan-observations", _python(
                    "binradar.plan_observations", "--config", config,
                    "--binary", workdir / (selection["binary"] + ".orig"),
                    "--patch-location", selection["patch_location"], "--fault-reference", hex(fault_reference),
                    "--timeout", args.observation_timeout,
                    "--concrete-run", concrete, "--output-dir", source.parent), cwd=workdir)
            except StageFailure:
                # A published diagnostic is useful even when the planner failed.
                # It never admits slots or changes the operational failure exit.
                if not source.is_symlink() and source.is_file():
                    try:
                        diagnostic = _read_json(source)
                        slots = diagnostic.get("slots")
                        if (isinstance(diagnostic.get("analysis_status"), str)
                                and isinstance(slots, list) and len(slots) <= 64):
                            record.update(analysis_status=diagnostic["analysis_status"], slots=len(slots))
                    except (OSError, ValueError) as error:
                        record["diagnostic_error"] = str(error)
                    self.persist()
                raise
            summary = _read_json(self.log / "plan-observations.json")
            if (summary.get("plan") != str(source) or source.is_symlink() or not source.is_file()
                    or not isinstance(summary.get("analysis_status"), str)
                    or type(summary.get("slots")) is not int or not 0 <= summary["slots"] <= 64):
                raise StageFailure("planner returned no complete observation analysis")
            record.update(analysis_status=summary["analysis_status"], slots=summary["slots"])
            self.persist()
            if args.stop_after == "observations":
                return  # A diagnostic-only analysis is reportable, never an active runtime plan.
            if (args.allow_k0_fallback
                    and summary["analysis_status"] not in ("ok", "no_additional_separating_slot", "execution_error")
                    and summary["slots"] == 0):
                fallback_plan = _read_json(source)
                if (isinstance(fallback_plan, dict) and fallback_plan.get("slots") == []
                        and fallback_plan.get("analysis_status") == summary["analysis_status"]):
                    fallback_plan["k0_fallback"] = True
                    part = source.with_suffix(".json.part")
                    part.write_text(json.dumps(fallback_plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                    part.replace(source)
                    record["k0_fallback"] = True
                    self.persist()
        if args.prepared_run is not None:
            record["source"] = "prepared"
            plan_digest = args._prepared_files["observation-plan.json"]
        else:
            plan_digest = _copy(source, workdir, "observation-plan.json")["sha256"]
        details = _selected_observation_plan(workdir / "observation-plan.json", selection)
        if args.observation_plan is not None and details != args._admitted_plan:
            raise ValueError("observation plan changed since preflight")
        if args.mode == "manual" and args.stop_after == "synthesis":
            from .family import parse_candidate
            parse_candidate(selection["patch_format"], args.predicate, observation_count=details["binding"]["count"])
        record.update(**details, file_sha256=plan_digest, slots=details["binding"]["count"])
        self.persist()

    def prepare(self) -> tuple[Path, Path, Path, Path | None, str | None] | None:
        """Prepare shared sources once, leaving an owned producer live for dataset import."""
        args = self.args
        workdir, subject = args.workdir, args.subject
        selection = getattr(args, "_patch_selection", None)
        if selection is not None:
            if args.prepared_run is None:
                workdir = self._copy_selection(selection, "preparation-workdir")
            else:
                workdir = self.log / "preparation-workdir"
                prepared_run.restore(args.prepared_run, workdir, args._prepared_files, selection,
                                     args._admitted_plan["binding"])
                self.record["prepared_manifest_sha256"] = args._prepared_digest
            subject = workdir
            self.record["preparation_workdir"] = str(workdir)
        concrete = args.concrete_run or self.root / "concrete"
        mutation = None
        if not args.concrete_only and args.stop_after not in ("observations", "preparation"):
            mutation = args.binradar_run or self.root / "binradar"
        self.record["sources"] = {"concrete_run": str(concrete),
                                  "binradar_run": str(mutation) if mutation else None,
                                  "owns_concrete": args.concrete_run is None,
                                  "owns_binradar": mutation is not None and args.binradar_run is None}
        if args.plan_observations or args.observation_plan is not None:
            self._prepare_observations(selection, workdir, concrete)
            if args.stop_after == "observations":
                return None
        if (self.record.get("observation_plan", {}).get("k0_fallback") is True
                and mutation is not None and args.binradar_run is None):
            mutation = None
            self.record["sources"].update(binradar_run=None, owns_binradar=False,
                                          binradar_skipped_reason="observation-k0-fallback")
            self.persist()
        rea = (self.resolve_rea()
               if args.mode != "no-llm" and args.stop_after not in ("preparation", "generation") else None)
        if args.concrete_run is None:
            self.stage("prepare-concrete", _python("binradar.binradar_setup", "--generate-concrete",
                                                   "-c", subject, "-w", workdir), cwd=subject, structured=False)
        # A concrete-only search still needs .brcached. Never rewrite a supplied
        # mutation run's artifact/environment identity, nor concrete reuse metadata.
        if (args.prepared_run is None and args.binradar_run is None
                and (mutation is not None or args.stop_after != "generation")):
            freeze = args.stop_after == "preparation"
            if freeze:
                build = prepared_run.build_identity()
            self.stage("prepare-cached", _python("binradar.binradar_setup", "--generate-binradar",
                                                 "-c", subject, "-w", workdir), cwd=subject, structured=False)
            if freeze:
                digest = prepared_run.publish(self.root, workdir, selection, self.record["observation_plan"], build)
                self.record.update(prepared_manifest_sha256=digest, preparation_workdir=str(self.root / "prepared"))
                self.persist()
                return None
        native_limits = ["--timeout", str(args.generation_timeout)]
        if args.forkserver_child_timeout is not None:
            native_limits.extend(("--forkserver-child-timeout", str(args.forkserver_child_timeout)))
        if args.concrete_run is None:
            self.concrete_started = time.monotonic()
            self.concrete_job = self._start("concrete", _python(
                "binradar.cli", "-w", workdir, "--output", concrete,
                "--generate-concrete", *native_limits), cwd=subject, structured=False)
        if mutation is not None and args.binradar_run is None:
            mutation_limits = list(native_limits)
            if args.mount_namespace:
                mutation_limits.append("--mount-namespace")
            if args.binradar_representative_budget is not None:
                mutation_limits.extend(("--binradar-representative-budget", str(args.binradar_representative_budget)))
            self.resident_job = self._start("binradar", _python(
                "binradar.cli", "-w", workdir, "--output", mutation,
                "--generate-binradar", "--replay-server", *mutation_limits),
                cwd=subject, structured=False)
            args.replay_socket = mutation / "replay.sock"
        self.record["replay_socket"] = str(args.replay_socket) if args.replay_socket else None
        self.persist()
        if args.replay_socket is not None:
            # The supervisor owns this watchdog and cleanup. A second client
            # deadline at the same instant races the native ready transition.
            command = _python("taosc_llm.replay", "wait", "--socket", args.replay_socket,
                              "--timeout", 0)
            if self.resident_job is not None:
                command.extend(("--pid", str(self.resident_job.pid)))
            if (self.resident_job is not None and args.concrete_run is not None
                    and args.stop_after in ('warm', 'synthesis')):
                # Keep both children under the same guardian/health loop. The
                # readiness watchdog runs even during import and QASAN work.
                self.ready_job = self._start('ready', command)
                self.ready_started = time.monotonic()
                snapshot = self._freeze_dataset(subject, workdir, concrete, None, None, warm_only=True)
                snapshot_id = _read_json(self.log / 'warm-dataset.json').get('dataset_id')
                if not isinstance(snapshot_id, str) or not snapshot_id:
                    raise StageFailure('concrete setup returned no dataset identity')
                self.warm_population = self._run_warm(snapshot, snapshot_id)
                if self.warm_population['function_cases']:
                    raise StageFailure('concrete warm unexpectedly included function cases')
                shutil.rmtree(snapshot)
            else:
                self.stage('ready', command, timeout=args.ready_timeout)
        if self.concrete_job is not None:
            job = self.concrete_job
            code = self.supervisor.wait(job, tick=self.health)
            self._finish(job, code)
            self.health()
        manifest = concrete / "minimizer.sbsv"
        if not manifest.is_file() or not manifest.stat().st_size:
            raise StageFailure(f"concrete run has no admitted producer manifest: {manifest}")
        self.health()
        if args.stop_after == "generation":
            return None
        if args.mode == "paired" and mutation is not None:
            from .replay import validate_status

            self.pinned_socket = self._owned_endpoint()
            self.record["replay_socket"] = str(self.pinned_socket)
            self.record["ready"] = validate_status(_read_json(self.log / "ready.json"))
            if self.record["ready"]["state"] != "ready":
                raise StageFailure("paired producer did not reach readiness")
            self.persist()
        return subject, workdir, concrete, mutation, rea

    def _freeze_dataset(self, subject, workdir, concrete, mutation, rea, *, warm_only=False) -> Path:
        args = self.args
        name = 'warm-dataset' if warm_only else 'dataset'
        dataset = self.root / name
        command = _cli("setup_main", "--config", subject / "config.env", "--workdir", workdir,
                       "--concrete-run", concrete, "--output", dataset,
                       "--analysis-timeout", args.analysis_timeout,
                       "--analysis-query-timeout", args.analysis_query_timeout)
        if warm_only or args.mode == "no-llm":
            command.extend(("--analysis-provider", "none"))
        else:
            command.extend(("--rea", rea))
        if mutation is not None:
            command.extend(("--binradar-run", str(mutation)))
        self.stage(name, command, cwd=subject)
        return dataset

    def _owned_endpoint(self) -> Path:
        """Pin the private socket, not the replaceable public symlink or just a case count."""
        self.health()
        endpoint = self.args.replay_socket.resolve(strict=True)
        if self.pinned_socket is not None and endpoint != self.pinned_socket:
            raise StageFailure("paired replay endpoint changed")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
            peer.settimeout(5)
            peer.connect(str(endpoint))
            credentials = struct.Struct("3i")
            pid, _, _ = credentials.unpack(peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, credentials.size))
            if pid != self.resident_job.pid:
                raise StageFailure("paired replay endpoint is not owned by the supervised producer")
        return endpoint

    def _begin_arm(self, args, root, record) -> Experiment:
        self.health()
        binradar_run = self.record["sources"]["binradar_run"]
        args.binradar_run = Path(binradar_run) if binradar_run is not None else None
        args.replay_socket = self.pinned_socket
        record.update(options=_options(args), preparation_workdir=self.record["preparation_workdir"],
                      sources={**self.record["sources"], "owns_binradar": False},
                      observation_plan=self.record["observation_plan"],
                      replay_socket=str(args.replay_socket) if args.replay_socket is not None else None)
        if args.prepared_run is not None:
            record["prepared_manifest_sha256"] = self.record["prepared_manifest_sha256"]
        self.record["arms"][args.mode]["status"] = "running"
        self.persist()
        return Experiment(args, root, record, self.supervisor, owner=self)

    def _bind_pair(self, frozen) -> None:
        from . import replay
        from .dataset import canonical

        owner = self.owner
        manifest = frozen.manifest
        mutation = self.args.binradar_run
        expected_sources = {'concrete_run': str(self.args.concrete_run.resolve()),
                            'binradar_run': str(mutation.resolve()) if mutation is not None else None}
        if manifest["sources"] != expected_sources:
            raise StageFailure("paired dataset does not bind the shared producers")
        plan = self.record["observation_plan"]
        if (manifest.get("observation") != plan["binding"] or
                manifest["artifacts"].get("observation-plan.json", {}).get("sha256") != plan["file_sha256"]):
            raise StageFailure("paired dataset does not bind the admitted observation plan")
        if owner.pinned_socket is not None:
            _, cases, _ = replay.validate_dataset(frozen, owner._owned_endpoint(), operation_check=self.health)
            retained = len(cases)
        else:
            retained = 0
        # The entire ordered case file (including capture identities), oracles,
        # cached build and observation binding must agree. Only static views differ.
        common = {k: v for k, v in manifest.items() if k not in ("analysis", "dataset_id")}
        evidence = {"sha256": hashlib.sha256(canonical(common)).hexdigest(),
                    "cases_sha256": manifest["cases"]["sha256"], "retained_mutations": retained}
        self.record['paired_evidence'] = evidence
        if owner.record.setdefault("paired_evidence", evidence) != evidence:
            raise StageFailure("paired datasets disagree on frozen evidence")
        owner.persist()

    @contextmanager
    def _llm_admission(self):
        pool = getattr(self.args, "_llm_pool", None)
        if pool is None:
            yield
            return
        started = time.monotonic()
        gate = {"directory": str(pool.directory), "capacity": pool.capacity, "wait_started_at": time.time()}
        self.record["llm_gate"] = self.attempt["llm_gate"] = gate
        if self.owner is not None:
            self.owner.record["llm_gate"] = gate
            self.owner.persist()
        self.persist()
        self.progress("wait_llm")
        with pool.acquire(self.health) as (descriptor, index):
            gate.update(admitted_at=time.time(), wait_seconds=time.monotonic() - started, slot=index)
            if self.owner is not None:
                self.owner.persist()
            self.persist()
            held = self.supervisor.held_fds
            self.supervisor.held_fds = (*held, descriptor)
            try:
                yield
            finally:
                # Only synthesis's guardian inherits this FD. Earlier producer
                # guardians and later shutdown helpers must not retain a slot.
                self.supervisor.held_fds = held

    def synthesize(self, dataset: Path) -> int:
        if self.owner is not None and self.owner.pinned_socket is not None:
            self.owner._owned_endpoint()
        args = self.args
        command = _python("taosc_llm.no_llm" if args.mode == "no-llm" else "taosc_llm",
                          "--dataset", dataset, "--output", self.root / "result",
                          "--cache-dir", self.root / "cache", "--execution-workers", args.execution_workers)
        if 'warm_scope_sha256' in self.record:
            command.extend(('--warm-scope', str(self.root / 'warm-scope.json'), self.record['warm_scope_sha256']))
        if args.replay_socket is not None:
            command.extend(("--replay-socket", str(args.replay_socket)))
        if args.mode == "no-llm":
            for name in _SEARCH_OPTIONS:
                flag = "--timeout" if name == "search_timeout" else "--" + name.replace("_", "-")
                command.extend((flag, str(getattr(args, name))))
            if args.resume:
                command.append("--resume")
        elif args.mode == "manual":
            command.extend(("--predicate", args.predicate))
        else:
            command.extend(("--provider-env", str(args.provider_env), "--max-rounds", str(args.max_rounds)))
            if args.synthesis_timeout is not None:
                command.extend(("--timeout", str(args.synthesis_timeout)))
            if args.pi_sdk_root is not None:
                command.extend(("--pi-sdk-root", str(args.pi_sdk_root)))
            if args.session_feedback:
                command.append("--session-feedback")
        with self._llm_admission():
            self.stage("synthesis", command)
        output = self.log / "synthesis.json"
        result = _read_json(output)
        if args.mode == "no-llm":
            completed = (result.get("schema_version") == 1
                         and result.get("engine") == "taosc-llm-no-llm"
                         and result.get("termination") in (
                             "observed-goals-met", "no-target-cases", "evidence-unavailable",
                             "bounded-search-exhausted", "partial-evidence-stalled", "objective-stalled",
                             "clause-budget-reached", "wall-time-reached", "evaluation-budget-reached"))
        else:
            completed = result.get("status") in COMPLETED_SYNTHESIS_STATUSES
        if (not completed or (args.mode == "no-llm" and "predicate" not in result)
                or ('warm_scope_sha256' in self.record and result.get('synthesis_scope') != self.record['synthesis_scope'])
                or result.get("verified") is not False
                or result.get("binradar_verification") != "not_run"):
            raise StageFailure(f"synthesis did not return a completed scoped result: {output}")
        self.record["synthesis_result"] = str(output)
        self.record["result_directory"] = str(self.root / "result")
        self.record["synthesis"] = {key: result[key] for key in (
            "status", "termination", "coverage", "predicate", "quality", "selected_round",
            "score", "publication_status", "budgets", "result_record",
            "verified", "binradar_verification") if key in result}
        return 0

    def _observe_single_final(self) -> dict | None:
        """Retain actual FINAL evidence without promoting incomplete execution."""
        from binradar.binradar_collect_results import (
            parse_final_coverage, parse_final_sbsv, parse_sbsv_line,
        )
        from .dataset import sha256

        verification = self.record["verification"]
        final = Path(verification["run_directory"]) / "final.sbsv"
        if not final.is_file():
            return None
        verification.update(final_observed=True, final_result=str(final),
                            final_sha256=sha256(final))
        done = None
        for line in final.read_text().splitlines():
            row = parse_sbsv_line(line)
            if row and row.get("_phase") == "final" and row.get("_action") == "done":
                done = row
        verifier, mutation, _ = parse_final_sbsv(str(final))
        verification.update(verifier=verifier.get(1), binradar=mutation.get(1, {}).get("res"),
                            coverage=parse_final_coverage(str(final)))
        return done

    def verify_single(self, selection: dict) -> int:
        from binradar.binradar_setup import load_env
        from .dataset import sha256

        args = self.args
        self.record["sources"] = {"concrete_run": str(args.concrete_run),
                                  "binradar_run": None, "owns_concrete": False,
                                  "owns_binradar": False}
        self.record.update(verified=False, binradar_verification="not_run")
        self.record["verification"] = {"status": "not_run", "final_observed": False}
        self.persist()
        if args.stop_after != "synthesis":
            return 0
        # Every attempt gets fresh scratch, including resumed verification.
        private = self.log / "verification-workdir"
        output = self.log / "verification"
        verification = self.record["verification"]
        verification.update(status="preparing", workdir=str(private), run_directory=str(output))
        self.record["binradar_verification"] = "running"
        self.persist()
        try:
            if args.mode == "single":
                verification["kind"] = "mutation"
                _stage_single_mutation(args.workdir, private, selection)
                self.record["sources"].update(binradar_run=str(output), owns_binradar=True)
            else:
                self._copy_selection(selection, "verification-workdir")
                self.stage("prepare-single-verification", _python(
                    "binradar.binradar_setup", "setup", "-c", private, "-w", private),
                    cwd=private, structured=False)
                artifact = selection["publication"]["artifact"]
                if sha256(private / artifact["path"]) != artifact["sha256"]:
                    raise StageFailure("ordinary setup changed the selected Single artifact; "
                                       "its earlier observations do not authenticate the rebuilt binary")
                environment = load_env(private / "binradar.env")
                filter_result = private / "filter.sbsv"
                verification["setup_filter"] = {"path": str(filter_result), "sha256": sha256(filter_result)}
                if environment.get("TOTAL_PATCHES") == "0":
                    # Actual setup rejection is an outcome, not an invented FINAL.
                    verification.update(status="rejected_setup", final_observed=False)
                    self.record["binradar_verification"] = "rejected"
                    self.persist()
                    return 0
                if environment.get("TOTAL_PATCHES") != "1":
                    raise StageFailure("ordinary Single setup did not produce exactly candidate 1")
            verification["status"] = "running"
            self.persist()
            command = _python("binradar.cli", "-w", private, "--output", output,
                              "--timeout", args.generation_timeout)
            if args.forkserver_child_timeout is not None:
                command.extend(("--forkserver-child-timeout", str(args.forkserver_child_timeout)))
            if args.binradar_representative_budget is not None:
                command.extend(("--binradar-representative-budget", str(args.binradar_representative_budget)))
            if args.mode == "single":
                from binradar.binradar_results import single_mutation_result

                command.extend(("--run-single-phase", "binradar"))
                self.stage("single-mutation", command, cwd=private, structured=False)
                verification.update(single_mutation_result(str(output)))
                self.record["binradar_verification"] = verification["status"]
                self.persist()
                return 0
            self.stage("single-verification", command, cwd=private, structured=False)
            done = self._observe_single_final()
            if not verification["final_observed"]:
                raise StageFailure("ordinary BinRadar returned without final.sbsv; verification is unavailable")
            if done is None:
                raise StageFailure("ordinary BinRadar has no completed FINAL record")
            concrete_verdict = verification["verifier"]
            mutation_verdict = verification["binradar"]
            coverage = verification["coverage"]
            if done.get("issues") == "true":
                raise StageFailure("ordinary BinRadar FINAL reports failed evidence phases")
            if concrete_verdict not in ("verified", "rejected"):
                raise StageFailure("ordinary BinRadar FINAL has no concrete verdict for selected candidate 1")
            if "rejected" in (concrete_verdict, mutation_verdict):
                status = "rejected"
            elif (concrete_verdict == mutation_verdict == "verified"
                  and done.get("issues") == "false" and done.get("failed-phases") == "none"
                  and done.get("wall-time-reached") == "false"
                  and coverage.get("binradar-coverage") == "complete"
                  and coverage.get("collection-complete") == "true"
                  and coverage.get("fault-reference-valid") == "true"):
                from binradar.binradar_evidence import read_verifier

                concrete = read_verifier(output / "verifier.br")
                if (set(concrete.patches) != {1} or not concrete.patches[1].verified
                        or concrete.patches[1].security_rejected):
                    raise StageFailure("Single FINAL disagrees with verifier.br")
                status = ("verified" if not concrete.stop_reason and concrete.patches[1].total_evidences
                          else "unavailable")
            else:
                status = "unavailable"
            verification["status"] = status
            self.record.update(verified=status == "verified", binradar_verification=status)
            self.persist()
            return 0
        except (OSError, ValueError, RuntimeError, RunnerTimeout, RunnerInterrupted, KeyboardInterrupt):
            verification["status"] = "failed"
            self.record.update(verified=False, binradar_verification="failed")
            self.persist()
            raise

    def execute(self) -> int:
        args = self.args
        selection = getattr(args, "_patch_selection", None)
        if selection is not None and selection["selection"] == "single":
            if args.plan_observations:
                self.record["observation_plan"] = {"source": "not_applicable", "reason": "selected-single"}
            return self.verify_single(selection)
        if args.dataset is not None:
            return self._evaluate(args.dataset)
        sources = self.prepare()
        return 0 if sources is None else self._evaluate(self._freeze_dataset(*sources))

    def _evaluate(self, dataset: Path) -> int:
        population = self._warm(dataset)
        if population is not None:
            self._select_scope(select_population(population))
        if self.args.stop_after in ('dataset', 'warm'):
            return 0
        return self.synthesize(dataset)

    def _warm(self, dataset: Path) -> dict | None:
        args = self.args
        self.record["dataset"] = str(dataset)
        self.record["replay_socket"] = str(args.replay_socket) if args.replay_socket else None
        self.persist()
        if args.stop_after == 'dataset' or args.resume:
            return None
        if self.owner is None and self.warm_population is None:
            population = self._run_warm(dataset)
            self.record['dataset_id'] = self.record['warm_dataset_id']
            return population

        from .dataset import load_dataset
        frozen = load_dataset(dataset)
        self.record['dataset_id'] = frozen.dataset_id
        coordinator = self.owner or self
        if self.owner is not None:
            self._bind_pair(frozen)
            if coordinator.warm_population is None:
                # Explicit K=0 fallback has no resident to overlap. Warm the
                # first frozen arm once, still outside both search caches.
                coordinator.warm_population = coordinator._run_warm(dataset, frozen.dataset_id)
            for key in ('warm', 'warm_result', 'warm_dataset_id', 'warm_input_sha256'):
                self.record[key] = coordinator.record[key]
            cache = self.root / 'cache'
            cache.mkdir(mode=0o700)
            (cache / 'warm').symlink_to(os.path.relpath(coordinator.root / 'cache', cache),
                                        target_is_directory=True)
        self.persist()
        return bind_population(frozen, coordinator.warm_population, self.record['warm_input_sha256'])

    def _run_warm(self, dataset: Path, expected_id: str | None = None) -> dict:
        args = self.args
        command = _cli('evaluate_main', '--dataset', dataset, '--warm',
                       '--workers', args.execution_workers, '--cache-dir', self.root / 'cache')
        if args.warm_timeout:
            command.extend(('--timeout', str(args.warm_timeout)))
        self.stage('warm', command)
        if self.ready_job is not None:
            self.progress(f'{args.mode}:ready')
            self.supervisor.wait(self.ready_job, tick=self.health)
            self.health()
        output = self.log / 'warm.json'
        result = _read_json(output)
        if (result.get('status') not in ('not_rejected', 'reject_same_crash', 'unavailable')
                or result.get('verified') is not False or result.get('predicate') is not None
                or not isinstance(result.get('dataset_id'), str)
                or (expected_id is not None and (result['dataset_id'] != expected_id
                    or not isinstance(result.get('warm_input_sha256'), str)))):
            raise StageFailure(f'warm did not return a completed neutral evaluation: {output}')
        population = warm_population(result)
        self.record['warm_dataset_id'] = result['dataset_id']
        self.record['warm_input_sha256'] = result.get('warm_input_sha256')
        self.record['warm_result'] = str(output)
        self.record['warm'] = {key: result[key] for key in (
            'status', 'predicate', 'quality', 'summary', 'verified', 'warm_budget') if key in result}
        self.persist()
        return population

    def _select_scope(self, selection: dict) -> None:
        self.record['synthesis_scope'] = scope_summary(selection)
        if selection['excluded']:
            from .dataset import sha256
            from .evaluation import _atomic
            path = self.root / 'warm-scope.json'
            _atomic(path, {'dataset_id': self.record['dataset_id'], 'selection': selection})
            self.record['warm_scope_sha256'] = sha256(path)
        self.persist()

    def shutdown(self):
        """Only the producer launched by this invocation is ours to shut down."""
        if self.resident_job is None or self.ready_job is not None or self.supervisor.interrupted:
            return
        endpoint = self.args.replay_socket
        if self.args.mode == "paired":
            if self.pinned_socket is None:
                return  # No authenticated endpoint; let the guardian drain only its own processes.
            endpoint = self._owned_endpoint()
        self.shutting_down = True
        self.stage("shutdown", _python("taosc_llm.replay", "shutdown", "--socket", endpoint),
                   timeout=min(self.args.graceful_timeout, 5))
        code = self.supervisor.wait(self.resident_job, timeout=self.args.graceful_timeout)
        self._finish(self.resident_job, code)
        if code != 0:
            raise StageFailure(f"resident shutdown exited {code}; see {self.log}")
        self.resident_job = None

    def _end_attempt(self, status: str, code: int, error: str | None = None) -> None:
        self.record.update(status=status, exit_code=code)
        if error is not None:
            self.record["error"] = error
        if self.supervisor.cleanup_error:
            self.record["cleanup_error"] = self.supervisor.cleanup_error
        self.attempt.update(ended_at=time.time(), exit_code=code, status=status)
        for key in ("error", "cleanup_error"):
            if key in self.record:
                self.attempt[key] = self.record[key]
        for stage in self.attempt["stages"]:
            if stage["status"] == "running":
                stage.update(status=status, ended_at=time.time())
        self.persist()
        if self.owner is not None:
            self.owner.record["arms"][self.args.mode].update(status=status, exit_code=code)
            self.owner.persist()
        else:
            self.progress(status, status)


def _execute(args, root, record, *, held_fds=()) -> int:
    experiment = arm = None
    warmed = []
    code = 1
    try:
        with ExitStack() as lifetime:
            selection = getattr(args, "_patch_selection", None)
            if (args.dataset is None and not args.resume) or selection is not None:
                # Selected ERM and mutation-only Single readers copy into private workdirs.
                # Keep writers excluded through cleanup, including guardian-owned children.
                shared = selection is not None and (
                    selection["selection"] == "erm" or args.mode == "single")
                descriptor = lifetime.enter_context(_directory_lock(args.workdir, nofollow=False, shared=shared))
                held_fds = (*held_fds, descriptor)
                if selection is not None:
                    _bind_selection(args, selection)
            arms = []
            if args.mode == "paired":
                for reservation in _reserve_arms(args, root, record):
                    held_fds = (*held_fds, lifetime.enter_context(_directory_lock(reservation[1])))
                    arms.append(reservation)
            supervisor = lifetime.enter_context(Supervisor(args.graceful_timeout, held_fds=held_fds))
            experiment = Experiment(args, root, record, supervisor)
            try:
                if arms:
                    sources = experiment.prepare()
                    # Both final inventories must match the same neutral run
                    # and each other before either search can start.
                    for reservation in arms:
                        arm = experiment._begin_arm(*reservation)
                        dataset = arm._freeze_dataset(*sources)
                        population = arm._warm(dataset)
                        warmed.append((arm, dataset))
                        arm = None
                    selection = select_population(population)
                    record['synthesis_scope'] = scope_summary(selection)
                    experiment.persist()
                    for arm, _ in warmed:
                        arm._select_scope(selection)
                    for arm, dataset in warmed:
                        code = arm.synthesize(dataset)
                        arm._end_attempt("finished", code)
                        arm = None
                else:
                    code = experiment.execute()
            finally:
                prior_error = sys.exc_info()[0] is not None
                try:
                    experiment.shutdown()
                except (OSError, ValueError, RuntimeError, RunnerTimeout, RunnerInterrupted) as error:
                    if not prior_error:
                        raise
                    record["cleanup_error"] = str(error)
                    print(f"[cleanup] {error}", file=sys.stderr)
        record["status"] = "finished"
    except RunnerInterrupted as error:
        code = error.exit_code
        record.update(status="interrupted", error=str(error))
    except RunnerTimeout as error:
        code = 124
        record.update(status="timed-out", error=str(error))
    except (OSError, ValueError, RuntimeError) as error:
        code = 1
        record.update(status="failed", error=str(error))
    except KeyboardInterrupt:
        code = 130
        record.update(status="interrupted", error="interrupted")
    if arm is not None:
        arm._end_attempt(record["status"], code, record.get("error"))
    for pending, _ in warmed:
        if pending.record['status'] == 'running':
            pending._end_attempt('skipped', code, 'pair stopped before synthesis')
    if experiment is not None:
        verification = record.get("verification")
        if args.mode != "single" and isinstance(verification, dict) and verification.get("status") == "failed":
            # Observe only after owned children have stopped, including graceful
            # shutdown output. Their partial FINAL never establishes success.
            try:
                experiment._observe_single_final()
            except (OSError, ValueError, RuntimeError) as error:
                verification["final_error"] = str(error)
        experiment._end_attempt(record["status"], code)
    else:
        record.update(exit_code=code, updated_at=time.time())
        _save(root, record)
    return code


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        _preflight(args)
        args._llm_pool = LlmSlots(args.llm_slot_dir, args.llm_slots) if args.llm_slots is not None else None
        root = allocate_run(args)
        with _directory_lock(root) as run_lock:
            record = _resume_record(root, args) if args.resume else _new_record(args, root)
            code = _execute(args, root, record, held_fds=(run_lock,))
            print(json.dumps(record, sort_keys=True))
            return code
    except RunnerInterrupted as error:
        print(f"taosc-llm-run: {error}", file=sys.stderr)
        return error.exit_code
    except (OSError, ValueError, RuntimeError) as error:
        print(f"taosc-llm-run: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
