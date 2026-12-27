"""Prepare datasets, evaluate ERM candidates, and run isolated Pi refinement."""

import argparse
import json
import math
import os
import subprocess
import sys
from contextlib import contextmanager, redirect_stdout
from pathlib import Path


# Scoped manual/LLM quality outcomes, also consumed by the experiment runner.
COMPLETED_SYNTHESIS_STATUSES = (
    "built", "abstained", "not_rejected", "reject_same_crash", "reject_predicate_trap",
    "rejected", "unavailable", "no_candidate", "refinement_exhausted",
)


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _positive_timeout(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or not 0 < number <= 2147483:
        raise argparse.ArgumentTypeError("must be positive finite seconds <= 2147483")
    return number


@contextmanager
def _diagnostics_to_stderr():
    """Reserve CLI stdout for JSON, including inherited native/child output."""
    sys.stdout.flush()
    saved = os.dup(1)
    try:
        os.dup2(2, 1)
        with redirect_stdout(sys.stderr):
            yield
    finally:
        os.dup2(saved, 1)
        os.close(saved)


def _run(label: str, operation) -> int:
    try:
        with _diagnostics_to_stderr():
            result = operation()
        print(json.dumps(result, allow_nan=False))
        status = result.get("status")
        if status == "cancelled":
            return 130
        # Process completion is independent of the observed repair quality.
        return 0 if status in COMPLETED_SYNTHESIS_STATUSES or status in ("prepared", "warmed", "dataset_valid") else 1
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"{label}: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(f"{label}: cancelled", file=sys.stderr)
        return 130


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="taosc-llm",
        description="Synthesize or build an ERM predicate from a prepared dataset; not final repair verification.",
    )
    parser.add_argument("--dataset", type=Path, required=True, help="prepared directory or manifest.json")
    parser.add_argument("--warm-scope", nargs=2, metavar=("FILE", "SHA256"),
                        help="runner-owned warm selection for this synthesis only")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--predicate", help="manual family-specific predicate, evaluated before building")
    mode.add_argument("--provider-env", type=Path, help="explicit provider file; enables isolated Pi refinement")
    parser.add_argument("--output", type=Path, help="exact private result directory")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing explicit --output before starting")
    parser.add_argument("--execution-workers", type=_positive, default=1, help="concrete evaluation workers")
    parser.add_argument("--max-rounds", type=_positive, help="maximum proposal/build/refinement rounds (LLM mode; default: 4)")
    parser.add_argument("--timeout", type=_positive_timeout,
                        help="overall synthesis wall-clock budget in seconds across all rounds (LLM mode; default: 10800)")
    parser.add_argument("--pi-sdk-root", type=Path, help="pinned SDK project; Guix supplies its own default")
    parser.add_argument(
        "--replay-socket", type=Path,
        help=("trusted host bridge: evaluate function cases against the dataset's "
              "resident --generate-binradar --replay-server snapshot; never a model "
              "argument and never a tool-schema field"))
    parser.add_argument(
        "--cache-dir", type=Path,
        help=("host-owned evaluation cache shared with taosc-llm-evaluate; default "
              "is private to each run directory"))
    parser.add_argument("--session-feedback", action="store_true",
                        help="review the final host result in the original LLM session; saves private session-feedback.md")
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    args = parser.parse_args(arguments)
    if args.predicate is not None and (args.session_feedback or any(value is not None for value in (
            args.pi_sdk_root, args.base_url, args.model, args.max_rounds, args.timeout))):
        parser.error("provider options require --provider-env")

    def execute():
        if args.warm_scope:
            from .warm import scoped_dataset
            args.dataset = scoped_dataset(args.dataset, *args.warm_scope)
        if args.predicate is not None:
            from .synthesis import generate_manual
            return generate_manual(args.dataset, args.predicate,
                                   execution_workers=args.execution_workers, output=args.output,
                                   replay_socket=args.replay_socket, cache_dir=args.cache_dir,
                                   overwrite=args.overwrite)
        from .bridge import DEFAULT_SYNTHESIS_TIMEOUT
        from .synthesis import generate_with_pi
        return generate_with_pi(args.dataset, args.provider_env,
                                sdk_root=args.pi_sdk_root, base_url=args.base_url, model=args.model,
                                execution_workers=args.execution_workers, max_rounds=4 if args.max_rounds is None else args.max_rounds,
                                output=args.output, replay_socket=args.replay_socket,
                                cache_dir=args.cache_dir, session_feedback=args.session_feedback,
                                overwrite=args.overwrite,
                                timeout=DEFAULT_SYNTHESIS_TIMEOUT if args.timeout is None else args.timeout)
    return _run("taosc-llm", execute)


def setup_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="taosc-llm-setup",
        description="Freeze Taosc artifacts and admitted generation evidence; prepare static analysis without an LLM.",
    )
    parser.add_argument("--config", "-c", type=Path, required=True, metavar="config.env")
    parser.add_argument("--workdir", "-w", type=Path, required=True)
    parser.add_argument("--concrete-run", type=Path, required=True, help="explicit run containing minimized inputs and original observations")
    parser.add_argument("--binradar-run", type=Path, help="explicit BinRadar run containing committed patch-zero mutation evidence")
    parser.add_argument("--output", type=Path, help="prepared dataset output root")
    parser.add_argument("--overwrite", action="store_true", help="replace the prepared dataset at --output")
    parser.add_argument("--rea", help="explicit local REA executable; never a shell command")
    parser.add_argument("--analysis-provider", default="ghidra",
                        help="local static analysis backend: ghidra or none (do not launch REA)")
    parser.add_argument("--analysis-timeout", type=_positive, default=900, metavar="SECONDS",
                        help="Ghidra initial analysis budget (default: 900 seconds)")
    parser.add_argument("--analysis-query-timeout", type=_positive, default=120, metavar="SECONDS",
                        help="budget per query after initial analysis (default: 120 seconds)")
    args = parser.parse_args(argv)

    def execute():
        from .preparation import prepare_dataset
        dataset = prepare_dataset(args.config, args.workdir, args.concrete_run, args.binradar_run,
                                  output=args.output, rea=args.rea, analysis_provider=args.analysis_provider,
                                  analysis_timeout=args.analysis_timeout,
                                  analysis_query_timeout=args.analysis_query_timeout,
                                  overwrite=args.overwrite)
        return {"status": "prepared", "dataset_id": dataset.dataset_id,
                "dataset": str(dataset.root), "manifest": str(dataset.root / "manifest.json"),
                "patch_format": dataset.patch_format, "verified": False}
    return _run("taosc-llm-setup", execute)


def evaluate_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="taosc-llm-evaluate",
        description="Reuse complete captures or execute concrete cases; mutation evidence is offline, rejection-only.",
    )
    parser.add_argument("--dataset", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--predicate", help="family-specific candidate expression")
    mode.add_argument("--warm", action="store_true", help="capture neutral concrete executions without a candidate")
    mode.add_argument("--verify", action="store_true", help="verify all dataset file hashes without executing targets")
    parser.add_argument("--strict-verify", action="store_true", help="verify all dataset file hashes before evaluation")
    parser.add_argument("--case", dest="case_ids", action="append", help="scoped case ID; repeat to select development cases")
    from .runner_options import _positive_seconds
    parser.add_argument("--workers", type=_positive, default=1)
    parser.add_argument("--timeout", type=_positive_seconds, metavar="SECONDS",
                        help="stop admitting new --warm executions after this budget; drain active workers")
    parser.add_argument("--offline", action="store_true", help="never execute a target")
    parser.add_argument("--cache-dir", type=Path, help="private evaluator cache; does not modify source producer files")
    parser.add_argument(
        "--replay-socket", type=Path,
        help=("trusted host bridge: evaluate function cases against the dataset's "
              "resident --generate-binradar --replay-server snapshot; requires "
              "--predicate and a dataset prepared with --binradar-run"))
    args = parser.parse_args(argv)
    if args.timeout is not None and not args.warm:
        parser.error("--timeout requires --warm")
    if args.warm and (args.offline or args.case_ids):
        parser.error("--warm captures the dataset's concrete cases; it cannot be combined with --offline or --case")
    if args.replay_socket is not None and (args.warm or args.offline or args.verify):
        parser.error("--replay-socket evaluates live function cases; it cannot be combined with --warm, --offline or --verify")

    def execute():
        from .evaluation import evaluate_dataset, warm_dataset
        if args.verify or args.strict_verify:
            from .dataset import load_dataset
            dataset = load_dataset(args.dataset, strict_verify=True)
            if args.verify:
                return {"status": "dataset_valid", "dataset_id": dataset.dataset_id,
                        "verified": False, "binradar_verification": "not_run"}
        if args.warm:
            return warm_dataset(args.dataset, workers=args.workers, cache_dir=args.cache_dir,
                                timeout=args.timeout)
        return evaluate_dataset(args.dataset, args.predicate, case_ids=args.case_ids,
                                workers=args.workers, execute=not args.offline, cache_dir=args.cache_dir,
                                replay_socket=args.replay_socket)
    return _run("taosc-llm-evaluate", execute)
