"""Validated runner options and exclusive, non-destructive run allocation."""
from __future__ import annotations

import argparse
import math
import os
import re
from pathlib import Path

from .no_llm.model import SEARCH_POLICIES, SearchLimits


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _seconds(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative finite seconds")
    return number


def _positive_seconds(value: str) -> float:
    number = _seconds(value)
    if number == 0:
        raise argparse.ArgumentTypeError("must be positive finite seconds")
    return number


def _observation_seconds(value: str) -> float:
    number = _positive_seconds(value)
    if number > 3600:
        raise argparse.ArgumentTypeError("must not exceed 3600 seconds")
    return number


def _fault_reference(value: str) -> int:
    try:
        number = int(value, 16)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a hexadecimal native fault PC") from error
    if not 0 < number < 2**64:
        raise argparse.ArgumentTypeError("must be a positive uint64 hexadecimal native fault PC")
    return number


def _prefix(value: str) -> str:
    if not value or value in (".", "..") or "/" in value or "\\" in value or "\x00" in value:
        raise argparse.ArgumentTypeError("must be a nonempty simple basename")
    return value


def _run_id(value: str) -> str:
    if value not in ("n", "l") and re.fullmatch(r"[0-9]+", value) is None:
        raise argparse.ArgumentTypeError("must be n, l, or a decimal run number")
    if value not in ("n", "l"):
        try:
            int(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError("run number is too large") from exc
    return value


def _absolute(value: str | Path, base: Path) -> Path:
    path = Path(value).expanduser()
    return Path(os.path.abspath(path if path.is_absolute() else base / path))


def parse_args(argv=None) -> argparse.Namespace:
    """Validate all option combinations without creating or changing files."""
    parser = argparse.ArgumentParser(
        prog="taosc-llm-run", allow_abbrev=False,
        description="Run generation, dataset preparation and bounded synthesis in a private run directory.",
    )
    parser.add_argument("--mode", choices=("no-llm", "manual", "llm", "paired", "single"), default="no-llm",
                        help="single: check a selected fixed patch with PROBE + BINRADAR only (not FINAL); "
                             "paired: run no-llm then llm on one live selected-ERM producer; "
                             "requires --observation-plan or --prepared-run, and --provider-env")
    parser.add_argument("--subject", type=Path)
    parser.add_argument("--workdir", type=Path)
    path_options = {
        "dataset": "existing immutable dataset; skip preparation and generation",
        "concrete-run": "completed concrete producer to reuse read-only; omitted: generate",
        "binradar-run": "committed mutation producer to reuse read-only; omitted: generate",
        "replay-socket": "explicit caller-owned resident endpoint; reused mutations default to offline",
        "output": "exact fresh run directory (never replace); conflicts with run-prefix/run-id",
    }
    for name, help_text in path_options.items():
        parser.add_argument(f"--{name}", type=Path, help=help_text)
    parser.add_argument("--concrete-only", action="store_true")
    parser.add_argument("--mount-namespace", action="store_true",
                        help="give the owned mutation producer a private Linux mount namespace with workdir /mnt")
    observations = parser.add_mutually_exclusive_group()
    observations.add_argument("--plan-observations", action="store_true",
                              help="run the offline planner on the selected ERM's concrete corpus before building its cache")
    observations.add_argument("--observation-plan", type=Path,
                              help="use an explicit planner output bound to the selected ERM and its concrete producer")
    observations.add_argument("--prepared-run", type=Path,
                              help="reuse the plan and cached build from a completed --stop-after preparation run")
    parser.add_argument("--observation-timeout", type=_observation_seconds,
                        help="total generated planner invocation seconds, positive finite <=3600 (default 1800)")
    parser.add_argument("--observation-fault-reference", type=_fault_reference,
                        help="explicit native fault PC for generated plans; default: selected concrete target PC")
    parser.add_argument("--allow-k0-fallback", action="store_true",
                        help="on non-fatal diagnostic-only generated plans (excluding execution_error), mark k0_fallback=true and continue with K=0 slots")
    parser.add_argument("--stop-after", choices=("observations", "preparation", "generation", "dataset", "warm", "synthesis"),
                        default="synthesis", help="observations: plan only; preparation: plan and freeze the neutral build")
    parser.add_argument("--run-prefix", type=_prefix,
                        help="default taosc-llm-no-llm-out (no-llm), taosc-llm-paired (paired), "
                             "post-patch-single (single), otherwise taosc-llm-out")
    parser.add_argument("--run-id", type=_run_id,
                        help="n=new (default), decimal=exact numbered run, l=latest with --resume")
    parser.add_argument("--resume", action="store_true",
                        help="resume an initialized no-llm search or start a fresh verification attempt for a selected Single")
    parser.add_argument("--predicate")
    parser.add_argument("--provider-env", type=Path)
    parser.add_argument("--pi-sdk-root", type=Path)
    parser.add_argument("--max-rounds", type=_positive_int)
    parser.add_argument("--synthesis-timeout", type=_positive_seconds,
                        help="overall LLM synthesis wall-clock budget in seconds across all rounds (default 10800)")
    parser.add_argument("--session-feedback", action="store_true")
    parser.add_argument("--llm-slots", type=_positive_int,
                        help="opt-in host-local synthesis capacity")
    parser.add_argument("--llm-slot-dir", type=Path,
                        help="shared flock pool directory (default /tmp/binradar-llm-slots-UID)")
    parser.add_argument("--progress-file", type=Path,
                        help="atomic diagnostic progress sidecar (not completion authority)")
    parser.add_argument("--rea")
    parser.add_argument("--analysis-timeout", type=_positive_int, default=900)
    parser.add_argument("--analysis-query-timeout", type=_positive_int, default=120)
    parser.add_argument("--execution-workers", type=_positive_int, default=4)
    parser.add_argument("--generation-timeout", type=int, default=7200,
                        help="native per-phase seconds; 0 means unlimited")
    parser.add_argument("--forkserver-child-timeout", type=_positive_int,
                        help="native per-child cap; omitted: subject configuration/default")
    parser.add_argument("--binradar-representative-budget", type=int,
                        help="native mutation generation representative cap; 0 means unlimited")
    parser.add_argument("--ready-timeout", type=_seconds, default=0.0,
                        help="optional wall cap waiting for replay readiness; 0: native budgets only (default)")
    parser.add_argument("--concrete-timeout", type=_seconds, default=0.0,
                        help="optional concrete wall cap from launch, including PROBE and minimizer drain; default 0")
    parser.add_argument("--warm-timeout", type=_seconds, default=7200.0,
                        help="soft neutral warm-up seconds, shared by paired arms (default 7200; 0: unlimited)")
    parser.add_argument("--stage-timeout", type=_seconds, default=0.0,
                        help="optional planning/setup/dataset/warm/synthesis wall cap; default 0, independent of generation")
    parser.add_argument("--graceful-timeout", type=_positive_seconds, default=10.0)
    parser.add_argument("--search-timeout", type=_positive_seconds)
    limits = SearchLimits()
    search_names = ("max_evaluations", "max_atoms", "beam_width", "max_clauses", "max_factors", "operand_depth")
    for name in search_names:
        parser.add_argument("--" + name.replace("_", "-"), type=_positive_int)
    parser.add_argument("--search-policy", choices=SEARCH_POLICIES,
                        help="no-LLM proposal policy; defaults to " + limits.search_policy)
    parser.add_argument("--partial-stall-evaluations", type=int,
                        help="no-LLM distinct evaluations without improvement after satisfying known obligations "
                             f"on partial evidence (default {limits.partial_stall_evaluations}; 0 disables)")
    parser.add_argument("--objective-stall-evaluations", type=int,
                        help="no-LLM distinct evaluations without improvement at zero target crashes and branch "
                             f"regressions with unresolved other crashes (default {limits.objective_stall_evaluations}; 0 disables)")
    search_names += ("search_policy", "partial_stall_evaluations", "objective_stall_evaluations")
    args = parser.parse_args(argv)

    if args.mode == "single" and (args.stop_after != "synthesis" or args.dataset is not None
            or args.concrete_only or args.binradar_run is not None or args.replay_socket is not None
            or args.mount_namespace or args.plan_observations or args.observation_plan is not None
            or args.prepared_run is not None):
        parser.error("--mode single requires a selected workdir without ERM stages, replay or --concrete-only")
    if args.llm_slot_dir is not None and args.llm_slots is None:
        parser.error("--llm-slot-dir requires --llm-slots")
    if args.llm_slots is not None:
        if args.mode not in ("llm", "paired") or args.stop_after != "synthesis" or args.resume:
            parser.error("LLM slots require fresh --mode llm or paired with --stop-after synthesis")
        if args.llm_slot_dir is None:
            args.llm_slot_dir = Path(f"/tmp/binradar-llm-slots-{os.getuid()}")
    if args.mount_namespace and (args.stop_after in ("observations", "preparation") or args.resume
                                 or args.concrete_only or args.binradar_run is not None or args.dataset is not None):
        parser.error("--mount-namespace requires owned mutation generation")
    if args.stop_after in ("observations", "preparation"):
        if args.observation_plan is not None or args.prepared_run is not None:
            parser.error(f"--stop-after {args.stop_after} generates a new plan; omit --observation-plan and --prepared-run")
        args.plan_observations = True
    if args.prepared_run is not None:
        args.prepared_run = _absolute(args.prepared_run, Path.cwd())
        args.observation_plan = args.prepared_run / "observation-analysis" / "observation-plan.json"
    if not args.plan_observations and (args.observation_timeout is not None or args.observation_fault_reference is not None):
        parser.error("--observation-timeout and --observation-fault-reference require generated planning "
                     "(--plan-observations or --stop-after observations/preparation)")
    if args.allow_k0_fallback and (not args.plan_observations or args.stop_after == "observations"):
        parser.error("--allow-k0-fallback requires generated planning with runtime activation "
                     "(--plan-observations or --stop-after preparation)")
    if args.observation_timeout is None:
        args.observation_timeout = 1800.0
    observation_workflow = args.plan_observations or args.observation_plan is not None
    if observation_workflow and (args.dataset is not None or args.binradar_run is not None or args.resume):
        parser.error("observation planning/import requires fresh preparation, not --dataset, --binradar-run or --resume")
    if observation_workflow and args.concrete_only and args.stop_after == "generation":
        parser.error("no cached runtime to activate; use --stop-after observations or dataset")
    if args.output is not None and (args.run_prefix is not None or args.run_id is not None):
        parser.error("--output conflicts with explicitly supplied --run-prefix/--run-id")
    if args.dataset is not None:
        if args.concrete_run is not None or args.binradar_run is not None or args.concrete_only:
            parser.error("--dataset conflicts with --concrete-run, --binradar-run and --concrete-only")
        if args.stop_after in ("generation", "dataset"):
            parser.error("--dataset requires --stop-after warm or synthesis")
    if args.concrete_only and args.binradar_run is not None:
        parser.error("--concrete-only conflicts with --binradar-run")
    if args.replay_socket is not None and (args.concrete_only or (args.binradar_run is None and args.dataset is None and not args.resume)):
        parser.error("--replay-socket requires externally reused --binradar-run, --dataset or --resume, without --concrete-only")
    if args.predicate is not None and args.mode != "manual":
        parser.error("--predicate requires --mode manual")
    if args.mode == "paired":
        if args.observation_plan is None or args.provider_env is None:
            parser.error("--mode paired requires --observation-plan or --prepared-run and explicit --provider-env")
        if args.stop_after != "synthesis" or args.concrete_only:
            parser.error("--mode paired requires synthesis with owned mutation generation")
    if args.mode not in ("llm", "paired") and any((args.provider_env is not None, args.pi_sdk_root is not None,
                                                   args.max_rounds is not None, args.synthesis_timeout is not None,
                                                   args.session_feedback)):
        parser.error("--provider-env, --pi-sdk-root, --max-rounds, --synthesis-timeout and --session-feedback require --mode llm or paired")
    if args.synthesis_timeout is not None and args.synthesis_timeout > 2147483:
        parser.error("--synthesis-timeout must not exceed 2147483 seconds")
    if args.mode not in ("no-llm", "paired") and (args.search_timeout is not None or any(getattr(args, name) is not None for name in search_names)):
        parser.error("search options require --mode no-llm or paired")
    if args.max_rounds is not None and args.max_rounds > 16:
        parser.error("--max-rounds must be between 1 and 16")
    if args.execution_workers > 32:
        parser.error("--execution-workers must be between 1 and 32")
    if args.generation_timeout < 0:
        parser.error("--generation-timeout must be nonnegative whole seconds")
    if args.stop_after in ("observations", "preparation") and (
            args.forkserver_child_timeout is not None or args.binradar_representative_budget is not None):
        parser.error(f"--stop-after {args.stop_after} does not launch a forkserver")
    if args.binradar_representative_budget is not None:
        if not 0 <= args.binradar_representative_budget <= 2147483647:
            parser.error("--binradar-representative-budget must be in 0..2147483647")
        if args.concrete_only or args.binradar_run is not None or args.dataset is not None or args.resume:
            parser.error("--binradar-representative-budget requires owned mutation generation")
    if args.forkserver_child_timeout is not None and (args.dataset is not None or args.resume
            or (args.concrete_run is not None and (args.concrete_only or args.binradar_run is not None))):
        parser.error("--forkserver-child-timeout requires owned generation")
    if max(args.analysis_timeout, args.analysis_query_timeout) > 2147483:
        parser.error("analysis timeouts must not exceed 2147483 seconds")
    if args.run_id == "l" and not args.resume:
        parser.error("--run-id l requires --resume")
    if args.resume:
        if args.concrete_run is not None or args.binradar_run is not None or args.concrete_only:
            parser.error("--resume conflicts with --concrete-run, --binradar-run and --concrete-only")
        if args.stop_after != "synthesis":
            parser.error("--resume requires synthesis")
        if args.output is None and args.run_id in (None, "n"):
            parser.error("--resume requires --output or a non-n --run-id")

    args._search_policy_explicit = args.search_policy is not None
    if observation_workflow and args.mode in ("no-llm", "paired") and args.search_policy is None:
        args.search_policy = "stratified-v2"
    for name in search_names:
        if getattr(args, name) is None:
            setattr(args, name, getattr(limits, name))
    if args.search_timeout is None:
        args.search_timeout = limits.timeout
    try:
        SearchLimits(timeout=args.search_timeout, **{name: getattr(args, name) for name in search_names})
    except ValueError as exc:
        parser.error(str(exc))
    if args.max_rounds is None and args.mode in ("llm", "paired"):
        args.max_rounds = 4
    if args.run_prefix is None:
        args.run_prefix = {"no-llm": "taosc-llm-no-llm-out", "paired": "taosc-llm-paired",
                           "single": "post-patch-single"}.get(args.mode, "taosc-llm-out")
    if args.run_id is None:
        args.run_id = "n"
    args.cwd = Path(os.getcwd())
    args._subject_explicit = args.subject is not None
    args.subject = _absolute(args.subject if args.subject is not None else args.cwd, args.cwd)
    args._workdir_explicit = args.workdir is not None
    args.workdir = _absolute(args.workdir if args.workdir is not None else Path("workdir-0.1.24"), args.subject)
    for name in ("dataset", "concrete_run", "binradar_run", "replay_socket", "output", "provider_env",
                 "pi_sdk_root", "observation_plan", "llm_slot_dir", "progress_file"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, _absolute(value, args.cwd))
    if args.rea is not None and "/" in args.rea:
        args.rea = str(_absolute(args.rea, args.cwd))
    # Authentication belongs to preflight. The marker only defers requirements
    # that a selected fixed artifact does not use; an invalid marker still fails.
    selected = args.dataset is None and os.path.lexists(args.workdir / "patch-selection.json")
    if not args.resume and not selected and args.stop_after == "synthesis":
        if args.mode == "manual" and args.predicate is None:
            parser.error("manual synthesis requires --predicate")
        if args.mode == "llm" and args.provider_env is None:
            parser.error("LLM synthesis requires explicit --provider-env")
    return args


def output_base(args: argparse.Namespace) -> Path:
    """Return the allocation parent, independent of later working-directory changes."""
    return args.cwd if args.dataset is not None else args.workdir / "out"


def _numbered(base: Path, prefix: str):
    pattern = re.compile(re.escape(prefix) + r"-([0-9]+)\Z")
    for path in base.iterdir():
        match = pattern.fullmatch(path.name)
        if match is not None:
            yield int(match[1]), path


def _resume_directory(path: Path) -> Path:
    if path.is_symlink():
        raise FileExistsError(f"refusing symlink run directory: {path}")
    if not path.exists():
        raise FileNotFoundError(f"run directory does not exist: {path}")
    if not path.is_dir():
        raise NotADirectoryError(f"run path is not a directory: {path}")
    return path


def allocate_run(args: argparse.Namespace) -> Path:
    """Reserve a new 0700 root atomically, or select an existing resume root."""
    if args.output is not None:
        path = args.output
    else:
        base = output_base(args)
        if args.run_id == "l":
            directories = ((number, path) for number, path in _numbered(base, args.run_prefix)
                           if not path.is_symlink() and path.is_dir())
            latest = max(directories, key=lambda item: (item[0], item[1].name), default=None)
            if latest is None:
                raise FileNotFoundError(f"no numbered run directories in {base}")
            return _resume_directory(latest[1])
        if args.run_id == "n":
            base.mkdir(parents=True, exist_ok=True)
            number = max((number for number, _ in _numbered(base, args.run_prefix)), default=-1) + 1
            while True:
                path = base / f"{args.run_prefix}-{number:05d}"
                try:
                    path.mkdir(mode=0o700)
                    return path
                except FileExistsError:
                    if not os.path.lexists(path):
                        raise
                    number += 1
        path = base / f"{args.run_prefix}-{int(args.run_id):05d}"
    if args.resume:
        return _resume_directory(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir(mode=0o700)
    return path
