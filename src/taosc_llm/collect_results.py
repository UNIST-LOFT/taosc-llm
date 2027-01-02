"""Collect saved, selected Taosc results without loading datasets or running targets.

The target counters describe only the observed cohort, not universal repair or
FINAL verification. Producer lifecycle and legacy quality are separate facts.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
from typing import TextIO

from .collection_metrics import METRIC_FIELDS, candidate_admission, collect_metrics


ROW_FIELDS = (
    "subject", "run", "run_directory", "mode", "lifecycle",
    "exit_code", "run_error", "observation_fallback", "observation_analysis_status",
    "observation_slots", "observation_plan_source", "observation_plan_reason",
    "binradar_skipped_reason", "synthesis_status", "selected_round", "predicate",
    "checkpoint_predicate", "checkpoint_status",
    "termination", "legacy_quality", "publication_status", "final_admission", "verified",
    "binradar_verification", "selection", "patch_format", "patch_location", "patch_destination",
    "artifact_kind", "artifact_path", "artifact_sha256", "verification_status", "final_observed",
    "verification_kind", "mutation_coverage", "mutation_stop_reason", "mutation_reason",
    "mutation_iteration", "mutation_committed", "mutation_observed", "mutation_normal_branch_differences",
    "evaluation_source", "collection_status", "collection_error",
    "warm_timed_out", "warm_unstarted_cases", "synthesis_scope_id",
    "synthesis_total_cases", "synthesis_selected_cases", "warm_excluded_normal",
    "warm_excluded_target_crash", "warm_excluded_other_crash", "warm_excluded_unknown",
)
GPE_FIELDS = (
    "workflow", "format", "generation_id", "context", "epoch_id", "scope_digest",
    "candidate_role", "candidate_id", "candidate_statement", "candidate_origin", "candidate_origins",
    "descriptor", "coverage", "reconciled", "final_epoch", "last_completed_epoch",
    "checkpoint_candidate_id", "checkpoint_statement", "checkpoint_epoch_id", "checkpoint_candidate_origin",
    "gpe_summary", "gpe_checkpoint_summary", "budget", "closure", "cleanup_gaps", "elapsed_seconds",
    "campaign_id", "attempt_id", "source_attempt_id", "source", "attempt_mode", "arm", "arm_status",
    "evidence_stage", "matched", "pairing_basis", "pairing_key", "pairing_error", "paired_arms",
    "publication_identity", "verification_identity", "verification_attempt_id", "concrete_engine", "concrete_status", "concrete_coverage",
    "concrete_counts", "mutation_counts", "held_out", "verification_domains", "execution_policy",
    "schedule", "deadlines", "fallback", "observation_plan", "plan_admission", "llm_slot_wait_seconds", "resource_usage",
    "lifetime_source", "model_usage", "provider_accounting", "search_policy", "session_feedback", "saved_metadata",
    "gpe_case_rows", "gpe_case_details", "gpe_case_details_available", "gpe_exclusions", "evidence_rows", "saved_file", "attempt_metadata",
    "identity_status", "recorded_verdict", "metadata_conflicts", "verification_id", "corpus_identity",
    "held_out_identity", "held_out_inputs", "synthesis_execution_policy", "deadline_monotonic",
    "verification_contract", "required_domains", "disabled_domains",
    "input_mode", "frozen_view", "frozen_inputs", "budget_scope", "source_cost",
    "input_supply", "input_scope", "system_scope", "function_scope", "timing",
    "verify_frozen_tail", "frozen_tail", "collection_receipt", "frozen_corpus",
)
COLUMNS = ROW_FIELDS + METRIC_FIELDS + GPE_FIELDS
_COMPACT_COLUMNS = (
    "subject", "mode", "campaign_id", "attempt_id", "arm", "evidence_stage", "matched",
    "binradar_verification", "mutation_coverage", "mutation_reason",
    "observation_fallback", "observation_analysis_status",
    "predicate", "final_admission", "target_status", "candidate_known", "candidate_normal",
    "system_candidate_target_crashes", "function_candidate_target_crashes",
    "branch_comparable", "branch_regressions", "synthesis_total_cases", "synthesis_selected_cases",
    "workflow", "format", "synthesis_status", "candidate_role", "candidate_id", "candidate_statement",
    "candidate_origin", "coverage", "reconciled", "generation_id", "epoch_id", "scope_digest",
    "verified", "verification_status", "collection_status", "collection_error",
)
_MODES = ("llm", "manual", "no-llm", "single")
_PAYLOAD = re.compile(r"payloads/([0-9a-f]{64})\.([A-Za-z0-9][A-Za-z0-9._-]{0,31})")


@dataclass(frozen=True)
class RunSpec:
    subject: str
    directory: Path
    problem: str | None = None
    detail: str | None = None


def _pairs(items):
    value = {}
    for key, child in items:
        if key in value:
            raise ValueError(f"duplicate JSON key: {key}")
        value[key] = child
    return value


def _decode(raw: bytes, source: Path) -> dict:
    def invalid(value):
        raise ValueError(f"invalid JSON constant: {value}")
    value = json.loads(raw, object_pairs_hook=_pairs, parse_constant=invalid)
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {source}")
    return value


def _consult(path: Path, dependencies: list[Path] | None) -> Path:
    if dependencies is not None:
        dependencies.append(path)
    return path


def _read_json(path: Path, dependencies: list[Path] | None = None) -> dict:
    _consult(path, dependencies)
    return _decode(path.read_bytes(), path)


def _canonical(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("utf-8")


def load_experiment_list(exp_file: str | Path) -> tuple[Path, list[Path], list[str]]:
    """Resolve whole-line paths (including spaces) relative to the list itself."""
    path = Path(exp_file).absolute()
    entries = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    directories = [Path(os.path.abspath(path.parent / entry)) for entry in entries]
    return path.parent, directories, entries


def discover_runs(exp_file: str | Path, *, workdir: str = "workdir",
                  run_prefix: str = "taosc-llm-out", runs: str = "all",
                  single_only: bool = False, include_gpe: bool = False) -> list[RunSpec]:
    """Discover selected workdir runs; sibling GPE attempts require explicit opt-in."""
    _, subjects, labels = load_experiment_list(exp_file)
    pattern = re.compile(re.escape(run_prefix) + r"-([0-9]+)")
    found = []
    seen = set()
    for subject, label in zip(subjects, labels):
        directory = subject / workdir
        try:
            sibling = directory.with_name(directory.name + '-gpe')
            if not directory.is_dir() and not (include_gpe and sibling.is_dir()):
                found.append(RunSpec(label, directory, "missing_workdir",
                                     f"workdir not found: {directory}"))
                continue
            if (directory / 'frozen-corpus.json').is_file():
                found.append(RunSpec(label, directory))
                continue
            # Only explicit experiment/GPE discovery adds another workdir's
            # immutable attempts to the selected workdir's numbered runs.
            attempts = []
            bases = [directory, directory / 'gpe', directory / 'out' / 'gpe']
            if include_gpe:
                bases.append(sibling)
            for base in bases:
                attempt_root = base / 'attempts'
                if attempt_root.is_dir():
                    attempts.extend(child for child in attempt_root.iterdir()
                                    if child.is_dir() and (child / 'attempt.json').is_file())
            if (directory / 'attempt.json').is_file():
                attempts.append(directory)
            if attempts:
                attempts = sorted(set(attempts), key=lambda path: path.name)
                found.extend(RunSpec(label, path) for path in (attempts[-1:] if runs == 'latest' else attempts))
            if (directory / 'manifest.json').is_file() and (directory / 'state.json').is_file():
                found.append(RunSpec(label, directory))
                continue
            patch_format = directory / "patch-format"
            if patch_format.is_file():
                value = patch_format.read_text(encoding="utf-8").strip()
                if value.startswith("Single ") and not (directory / "patch-selection.json").is_file():
                    found.append(RunSpec(label, directory, "unsupported",
                                         f"unbound Single patch format: {value}"))
                    continue
            output = directory / "out"
            candidates = []
            if output.is_dir():
                for child in output.iterdir():
                    match = pattern.fullmatch(child.name)
                    if match and child.is_dir():
                        candidates.append((int(match[1]), child.name, child))
            candidates.sort()
            if runs == "latest":
                candidates = candidates[-1:]
            if not candidates:
                selection_path = directory / "patch-selection.json"
                selected = _read_json(selection_path) if selection_path.is_file() else {}
                if selected.get("selection") == "single":
                    found.append(RunSpec(label, directory))
                elif single_only and selected.get("status") == "selected" and selected.get("selection") == "erm":
                    continue
                elif not attempts:
                    found.append(RunSpec(label, output, "missing_runs",
                                         f"no {run_prefix}-NUMERIC run directories: {output}"))
            for _, _, child in candidates:
                identity = child.resolve()
                if identity not in seen:
                    seen.add(identity)
                    found.append(RunSpec(label, child))
        except (OSError, ValueError, UnicodeError) as error:
            found.append(RunSpec(label, directory, "collection_error",
                                 f"{type(error).__name__}: {error}"))
    return found


def _path(value: object, base: Path, *, relocate=None) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("saved path must be a nonempty string")
    path = Path(value)
    return (relocate(path) if relocate else path) if path.is_absolute() else base / path


def _compact(record: dict) -> dict:
    """Discard repeated round evaluations before opening the selected report."""
    keys = ("engine", "mode", "status", "exit_code", "error", "predicate", "termination",
            "descriptor", "patch_format", "family", "synthesis_scope",
            "selected_round", "quality", "publication_status", "verified", "checkpoint",
            "binradar_verification", "result_record", "result_directory", "synthesis_result")
    result = {key: record[key] for key in keys if key in record}
    proposal = record.get("proposal")
    if isinstance(proposal, dict) and proposal.get("decision") == "candidate":
        result["predicate"] = proposal.get("predicate")
    # New LLM/manual records keep final or rejected diagnostics inline;
    # historical LLM results also have selected per-round evaluation files.
    if "evaluation" in record:
        result["evaluation"] = record["evaluation"]
    if "provider" in record or "rounds" in record:
        result["mode"] = "llm"
    return result


def _payload_path(root: Path, reference: dict, dependencies: list[Path] | None = None, *, relocate=None) -> Path:
    if not isinstance(reference, dict):
        raise ValueError("invalid journal payload reference")
    name, digest = reference.get("path"), reference.get("sha256")
    if isinstance(name, str) and Path(name).is_absolute():
        try:
            name = str(_path(name, root, relocate=relocate).relative_to(root))
        except ValueError as exc:
            raise ValueError("escaping journal payload reference") from exc
    match = _PAYLOAD.fullmatch(name) if isinstance(name, str) else None
    if not match or match[1] != digest:
        raise ValueError("invalid journal payload path or checksum")
    path = _consult(root / name, dependencies)
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError(f"journal payload is not a regular file: {path}")
    return path


def _load_payload(root: Path, reference: dict,
                  dependencies: list[Path] | None = None, *, relocate=None) -> tuple[dict, Path]:
    path = _payload_path(root, reference, dependencies, relocate=relocate)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != reference["sha256"]:
        raise ValueError(f"journal payload checksum mismatch: {path}")
    return _decode(raw, path), path


def _result_reference(root: Path, result_path: Path) -> dict:
    try:
        relative = str(result_path.relative_to(root))
    except ValueError as exc:
        raise ValueError("result_record is outside the saved journal") from exc
    match = _PAYLOAD.fullmatch(relative)
    if not match or match[2] != "json":
        raise ValueError("result_record is not a content-addressed JSON payload")
    return {"path": relative, "sha256": match[1]}


def _journal_result(root: Path, dependencies: list[Path] | None = None, *, relocate=None) -> tuple[dict, Path]:
    """Find the last saved result event without opening a live Journal."""
    segments = _consult(root / "segments", dependencies)
    paths = sorted((p for p in segments.iterdir()
                    if re.fullmatch(r"[0-9]{8}\.jsonl", p.name)), reverse=True)
    for path in paths:
        _consult(path, dependencies)
        selected = None
        with path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break  # An uncommitted torn tail is not a final result.
                event = _decode(line, path)
                if event.get("kind") != "result":
                    continue
                unsigned = {key: value for key, value in event.items() if key != "sha256"}
                if hashlib.sha256(_canonical(unsigned)).hexdigest() != event.get("sha256"):
                    raise ValueError(f"journal result event checksum mismatch: {path}")
                data = event.get("data")
                if not isinstance(data, dict) or not isinstance(data.get("result"), dict):
                    raise ValueError(f"malformed journal result event: {path}")
                selected = data["result"]
        if selected is not None:
            return _load_payload(root, selected, dependencies, relocate=relocate)
    raise ValueError(f"no saved final result in journal: {root}")


def _mode(record: dict) -> str:
    if record.get("engine") == "taosc-llm-no-llm":
        return "no-llm"
    if record.get("mode") in _MODES:
        return record["mode"]
    if "provider" in record or "rounds" in record:
        return "llm"
    return "manual" if "predicate" in record else "unknown"


def _apply_metadata(row: dict, summary: dict) -> None:
    warm = summary.get('warm')
    if isinstance(warm, dict) and isinstance(warm.get('warm_budget'), dict):
        budget = warm['warm_budget']
        row['warm_timed_out'] = budget.get('timed_out')
        row['warm_unstarted_cases'] = budget.get('unstarted_cases')
    scope = summary.get('synthesis_scope')
    if isinstance(scope, dict):
        for key in ('scope_id', 'total_cases', 'selected_cases'):
            row['synthesis_' + key] = scope.get(key)
        excluded = scope.get('excluded_by_outcome', {})
        for label in ('normal', 'target_crash', 'other_crash', 'unknown'):
            row['warm_excluded_' + label] = excluded.get(label)
    checkpoint = summary.get("checkpoint")
    if isinstance(checkpoint, dict):
        if isinstance(checkpoint.get("predicate"), str):
            row["checkpoint_predicate"] = checkpoint["predicate"]
        if isinstance(checkpoint.get("publication_status"), str):
            row["checkpoint_status"] = checkpoint["publication_status"]
    plan = summary.get("observation_plan")
    if isinstance(plan, dict):
        for source, destination in (("analysis_status", "observation_analysis_status"),
                                    ("source", "observation_plan_source"),
                                    ("reason", "observation_plan_reason")):
            if isinstance(plan.get(source), str):
                row[destination] = plan[source]
        slots = plan.get("slots")
        if slots is None and isinstance(plan.get("binding"), dict):
            slots = plan["binding"].get("count")
        if type(slots) is int and slots >= 0:
            row["observation_slots"] = slots
        fallback = plan.get("k0_fallback")
        if type(fallback) is bool:
            row["observation_fallback"] = fallback
        elif plan.get("analysis_status") in ("ok", "no_additional_separating_slot"):
            row["observation_fallback"] = False
    sources = summary.get("sources")
    if isinstance(sources, dict) and isinstance(sources.get("binradar_skipped_reason"), str):
        row["binradar_skipped_reason"] = sources["binradar_skipped_reason"]
        # Historical runners may retain the owned-mutation skip without the flag.
        if sources["binradar_skipped_reason"] == "observation-k0-fallback":
            row["observation_fallback"] = True
    row["synthesis_status"] = summary.get("status")
    for key in ("selected_round", "predicate", "termination", "publication_status",
                "verified", "binradar_verification"):
        if key in summary:
            row[key] = summary[key]
    quality = summary.get("quality")
    if quality is not None:
        row["legacy_quality"] = quality.get("status") if isinstance(quality, dict) else quality


def _validate_predicate_identity(predicate: str, evaluation: dict, summary: dict) -> None:
    saved = evaluation.get("predicate")
    if not isinstance(saved, str) or not saved.strip():
        raise ValueError("selected candidate evaluation has no predicate")
    if predicate == saved:
        # Historical exact-text records need neither family metadata nor a parser
        # dependency. Canonical matching only broadens accepted presentation.
        return

    formats = {"ERM generic": "ERM generic", "generic-erm": "ERM generic",
               "ERM CWE-805": "ERM CWE-805", "CWE805-erm": "ERM CWE-805"}
    patch_formats = set()
    descriptors = []
    for record in (summary, evaluation):
        for key in ("patch_format", "family"):
            if record.get(key) is not None:
                value = record[key]
                if not isinstance(value, str) or value not in formats:
                    raise ValueError("selected predicate has an invalid saved family")
                patch_formats.add(formats[value])
        if record.get("descriptor") is not None:
            descriptor = record["descriptor"]
            if not isinstance(descriptor, str) or not descriptor:
                raise ValueError("selected predicate has an invalid saved descriptor")
            descriptors.append(descriptor)
    if len(patch_formats) > 1:
        raise ValueError("selected predicate family disagrees with its saved evaluation")

    # Pure parsing only: do not load datasets, authenticate runtime artifacts or
    # execute an evaluator just to identify two saved expressions.
    from .family import parse_candidate

    for patch_format in patch_formats or ("ERM generic", "ERM CWE-805"):
        try:
            selected_descriptor = parse_candidate(patch_format, predicate).descriptor
            saved_descriptor = parse_candidate(patch_format, saved).descriptor
        except ValueError:
            continue
        if (selected_descriptor == saved_descriptor
                and all(descriptor == selected_descriptor for descriptor in descriptors)):
            return
    raise ValueError("selected predicate disagrees with its saved evaluation")


def _collect_selected(row: dict, summary: dict, result_root: Path, *,
                      report: bool = False, cases: bool = False,
                      dependencies: list[Path] | None = None, relocate=None) -> None:
    _apply_metadata(row, summary)
    evaluation = None
    source = None
    if row["mode"] == "no-llm":
        if summary.get("result_record") is not None:
            path = _path(summary["result_record"], result_root, relocate=relocate)
            summary, _ = _load_payload(result_root, _result_reference(result_root, path), dependencies, relocate=relocate)
            if summary.get("engine") != "taosc-llm-no-llm":
                raise ValueError("result_record does not identify a no-LLM result")
            _apply_metadata(row, summary)
        if row["predicate"] is not None:
            evaluation, source = _load_payload(result_root, summary.get("evaluation"), dependencies, relocate=relocate)
    elif row["mode"] == "llm":
        selected = summary.get("selected_round")
        if selected is not None:
            if type(selected) is not int or selected < 1:
                raise ValueError("selected_round must be a positive integer")
            evaluation = summary.get("evaluation")
            source = result_root / "run.json"
            if evaluation is None:
                source = result_root / "candidates" / str(selected) / "evaluation.json"
                evaluation = _read_json(source, dependencies)
            if row["predicate"] is None:
                row["predicate"] = evaluation.get("predicate")
        elif (summary.get("evaluation") is not None
              and (summary.get("status") == "no_candidate"
                   or candidate_admission(summary["evaluation"])["status"] == "rejected-predicate-trap")):
            evaluation = summary["evaluation"]
            source = result_root / "run.json"
            if row["predicate"] is None:
                row["predicate"] = evaluation.get("predicate")
        elif row["predicate"] is not None:
            raise ValueError("LLM candidate has no saved selected_round")
    else:
        evaluation = summary.get("evaluation")
        if evaluation is not None:
            if not isinstance(evaluation, dict):
                raise ValueError("manual evaluation must be an object")
            source = result_root / "run.json"
            if row["predicate"] is None:
                row["predicate"] = evaluation.get("predicate")
        elif row["predicate"] is not None and row["lifecycle"] not in (
                "failed", "interrupted", "timed-out", "running", "prepared",
                "infrastructure_error", "cancelled"):
            raise ValueError("selected manual candidate is missing its evaluation")
    if row["predicate"] is not None and (not isinstance(row["predicate"], str)
                                          or not row["predicate"].strip()):
        raise ValueError("selected predicate must be a nonempty string or null")
    if evaluation is not None and row["predicate"] is None:
        raise ValueError("saved selected evaluation has no predicate")
    if evaluation is not None:
        _validate_predicate_identity(row["predicate"], evaluation, summary)
    row["evaluation_source"] = str(source) if source is not None else None
    admission = candidate_admission(evaluation)
    row['final_admission'] = admission['status']
    if (evaluation is not None and evaluation.get('cases')
            and not any(case.get('report') for case in evaluation['cases'])):
        row['final_admission'] = 'not_evaluated'
    candidate_present = (row['predicate'] is not None
                         and admission['status'] == 'eligible'
                         and summary.get('status') not in ('no_candidate', 'reject_predicate_trap'))
    row.update(collect_metrics(evaluation, candidate_present=candidate_present,
                               report=report, cases=cases))
    if evaluation is not None and row["legacy_quality"] is None:
        quality = evaluation.get("quality")
        if isinstance(quality, dict):
            row["legacy_quality"] = quality.get("status")


def _selected_reference(root: Path, reference: dict,
                        dependencies: list[Path] | None = None) -> Path:
    if not isinstance(reference, dict) or not isinstance(reference.get("path"), str):
        raise ValueError("selected artifact requires a relative path and checksum")
    relative = Path(reference["path"])
    if relative.is_absolute() or not relative.parts or any(part in (".", "..") for part in relative.parts):
        raise ValueError("unsafe selected artifact path")
    # Local archives may preserve files through symlinks. The saved digest,
    # not the spelling or storage layout of the path, authenticates the bytes.
    path = _consult(root / relative, dependencies)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != reference.get("sha256"):
        raise ValueError(f"selected artifact checksum mismatch: {path}")
    return path


def _collect_single(row: dict, record: dict, workdir: Path,
                    dependencies: list[Path] | None = None) -> None:
    selection = record.get("patch_selection", record)
    publication = selection.get("publication")
    # Read-only historical reporting is not admission to resume or execute a selection.
    if (selection.get("schema_version") not in (2, 3, 4, 5) or selection.get("kind") != "single-first-selection"
            or selection.get("status") != "selected" or selection.get("selection") != "single"
            or not isinstance(publication, dict) or publication.get("kind") != "single-patch"
            or publication.get("status") != "published"):
        raise ValueError("invalid saved Single selection/publication")
    if record.get("publication", publication) != publication:
        raise ValueError("runner fixed publication disagrees with its selected artifact")
    artifact = publication.get("artifact")
    if not isinstance(artifact, dict):
        raise ValueError("Single publication is missing its fixed artifact")
    row.update(mode="single", selection="single", artifact_kind="single-patch", publication_status="published",
               predicate=None, final_admission="fixed-artifact", artifact_sha256=artifact.get("sha256"),
               artifact_path=str(workdir / artifact.get("path", "")))
    for key in ("patch_format", "patch_location", "patch_destination"):
        row[key] = selection.get(key)
    verification = record.get("verification", {})
    if not isinstance(verification, dict):
        raise ValueError("saved verification must be an object")
    row.update(verification_status=verification.get("status", "not_run"),
               final_observed=verification.get("final_observed", False))
    if verification.get("kind") == "mutation":
        if (record.get("verified") is not False or row["final_observed"] is not False
                or "verified" in (row["verification_status"], row["binradar_verification"])):
            row.update(verified=None, binradar_verification=None, verification_status=None, final_observed=None)
            raise ValueError("mutation alone cannot establish Single FINAL verification")
        coverage = verification.get("coverage", {})
        row.update(verification_kind="mutation", mutation_coverage=coverage.get("binradar-coverage"),
                   mutation_stop_reason=coverage.get("stop-reason"), mutation_reason=verification.get("reason"),
                   mutation_iteration=verification.get("iteration"), mutation_committed=coverage.get("mutation-committed"),
                   mutation_observed=coverage.get("observed"),
                   mutation_normal_branch_differences=coverage.get("normal-branch-differences"))
    # This is a fixed artifact, not a cached predicate with invented captures.
    row.update(collect_metrics(None, candidate_present=True))
    _selected_reference(workdir, artifact, dependencies)
    evaluation = _selected_reference(workdir, selection.get("evaluation"), dependencies)
    row["evaluation_source"] = str(evaluation)


def _collect_run(spec: RunSpec, *, report: bool = False, cases: bool = False, relocate=None) -> dict:
    row = dict.fromkeys(COLUMNS)
    row.update(subject=spec.subject, run=spec.directory.name,
               run_directory=str(spec.directory), mode="unknown", lifecycle="unknown",
               collection_status="collected", collection_error=None)
    row.update(collect_metrics(None, candidate_present=False, report=report))
    dependencies = [] if report else None
    if report:
        row['dependencies'] = ()
    if spec.problem is not None:
        row["collection_status"] = spec.problem
        if spec.problem == "unsupported":
            row["lifecycle"] = "unsupported"
            row["run_error"] = spec.detail
        else:
            row["collection_error"] = spec.detail
        return row
    root = spec.directory
    record_path = root / "run.json"
    try:
        if (root / 'frozen-corpus.json').is_file():
            from binradar.gpe_collection import project_collection
            saved_path = root / 'frozen-corpus.json'
            row.update(project_collection(_read_json(saved_path, dependencies)),
                       collection_receipt=str(saved_path))
            return row
        if (root / 'attempt.json').is_file() or (root / 'summary.json').is_file():
            from binradar.gpe_collection import project_saved
            saved_path = root / ('attempt.json' if (root / 'attempt.json').is_file() else 'summary.json')
            saved = _read_json(saved_path, dependencies)
            def read_metadata(path):
                return _consult(path, dependencies).read_bytes()
            evidence_rows = project_saved(saved, root, read_metadata, details=not report or cases)
            row.update(mode='gpe', workflow='gpe-attempt', evidence_rows=evidence_rows,
                       attempt_id=saved.get('attempt_id'), evaluation_source=str(saved_path),
                       verified=False, verification_status='not_run', final_observed=False)
            return row
        if (root / 'manifest.json').is_file() and (root / 'state.json').is_file():
            from binradar.gpe_collection import (
                merge_saved_rows, project_saved, resolve_saved_path, verification_summary_expected,
            )
            manifest = _read_json(root / 'manifest.json', dependencies)
            state = _read_json(root / 'state.json', dependencies)
            evidence_rows = []
            if manifest.get('collect_only'):
                from binradar.gpe_collection import project_collection
                for subject in manifest.get('subjects', []):
                    cell = state.get('subjects', {}).get(subject, {}).get('br-gen-con', {})
                    try:
                        locator = cell.get('collection_receipt')
                        if locator:
                            path = resolve_saved_path(locator, root, relocate=relocate)
                            raw = _consult(path, dependencies).read_bytes()
                            if hashlib.sha256(raw).hexdigest() != cell.get('collection_receipt_sha256'):
                                raise ValueError('campaign collection receipt checksum mismatch')
                            saved = _decode(raw, path)
                        else:
                            saved = cell.get('frozen_corpus') or {'format': 'gpe-frozen-corpus-v1',
                                                               'status': cell.get('status', 'missing')}
                        item = project_collection(saved)
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        item = {'mode': 'collection', 'input_mode': 'collection',
                                'evidence_stage': 'collection', 'collection_error': str(exc),
                                'candidate_role': 'none', 'verified': False, 'final_observed': False}
                    evidence_rows.append({**item, 'subject': subject, 'campaign_id': root.name})
                row.update(mode='collection', workflow='gpe-collection', input_mode='collection',
                           evidence_rows=evidence_rows, verified=False, final_observed=False,
                           verification_status='not_run')
                return row
            for subject, stages in state.get('subjects', {}).items():
                consulted = set()
                for stage, cell in stages.items():
                    if (cell.get('status') in ('failed', 'cancelled', 'interrupted', 'error')
                            and not cell.get('attempt_receipt')
                            and not verification_summary_expected(cell)):
                        gap_row = {'subject': subject, 'mode': 'gpe', 'campaign_id': root.name,
                            'attempt_id': cell.get('attempt_id'), 'stage': stage,
                            'arm': {'gpe-no-llm': 'no-llm', 'gpe-llm': 'llm'}.get(stage),
                            'evidence_stage': 'final' if stage == 'gpe-verify' else
                                              'synthesis' if stage.startswith('gpe-') and stage != 'gpe-prepare' else 'preparation',
                            'synthesis_status': cell['status'], 'candidate_role': 'none',
                            'collection_error': cell.get('error') or cell.get('reason') or f"{stage} {cell['status']}",
                            'coverage': 'unavailable', 'verified': False, 'final_observed': False,
                            'matched': False, 'pairing_key': None,
                            **{key: cell[key] for key in ('input_mode', 'frozen_inputs', 'budget_scope') if key in cell}}
                        if 'frozen_inputs' not in gap_row:
                            manifest_frozen = (manifest.get('frozen_inputs') or {}).get(subject)
                            if isinstance(manifest_frozen, dict):
                                gap_row['frozen_inputs'] = manifest_frozen
                        if 'budget_scope' not in gap_row and manifest.get('budget_scope'):
                            gap_row['budget_scope'] = manifest['budget_scope']
                        evidence_rows.append(gap_row)
                    for key in ('attempt_receipt', 'verification_summary'):
                        if key == 'verification_summary' and not verification_summary_expected(cell):
                            continue
                        value = cell.get(key)
                        if not value:
                            continue
                        path = resolve_saved_path(value, root, relocate=relocate)
                        checksum = cell.get(key + '_sha256')
                        identity = (path, checksum)
                        if identity in consulted:
                            continue
                        consulted.add(identity)
                        try:
                            raw = _consult(path, dependencies).read_bytes()
                            if checksum is not None and hashlib.sha256(raw).hexdigest() != checksum:
                                raise ValueError('campaign pinned metadata checksum mismatch')
                            saved = _decode(raw, path)
                            if saved.get('attempt_id') != cell.get('attempt_id'):
                                raise ValueError('campaign attempt identity mismatch')
                            def read_metadata(target):
                                return _consult(target, dependencies).read_bytes()
                            projected = project_saved(saved, path.parent, read_metadata, details=not report or cases)
                            evidence_rows.extend({**item, 'subject': subject, 'campaign_id': root.name,
                                                  'saved_file': item.get('saved_file', str(path))}
                                                 for item in projected)
                        except (OSError, ValueError, KeyError, TypeError) as exc:
                            evidence_rows.append({'subject': subject, 'mode': 'gpe', 'campaign_id': root.name,
                                                  'attempt_id': cell.get('attempt_id'), 'evidence_stage': stage,
                                                  'collection_error': str(exc), 'verified': False})
            if manifest.get('workflow') != 'gpe' and not evidence_rows:
                raise ValueError('campaign has no pinned GPE attempts')
            if manifest.get('input_mode') == 'frozen':
                present = {item['subject'] for item in evidence_rows}
                for subject in manifest.get('subjects', []):
                    if subject in present:
                        continue
                    missing_row = {'subject': subject, 'mode': 'gpe', 'campaign_id': root.name,
                        'input_mode': 'frozen', 'evidence_stage': 'synthesis',
                        'collection_error': 'No pinned frozen attempt evidence for declared subject',
                        'candidate_role': 'none', 'coverage': 'unavailable', 'verified': False,
                        'final_observed': False, 'matched': False, 'pairing_key': None}
                    manifest_frozen = (manifest.get('frozen_inputs') or {}).get(subject)
                    if isinstance(manifest_frozen, dict):
                        missing_row['frozen_inputs'] = manifest_frozen
                    if manifest.get('budget_scope'):
                        missing_row['budget_scope'] = manifest['budget_scope']
                    evidence_rows.append(missing_row)
            row.update(mode='gpe', workflow='gpe-campaign', evidence_rows=merge_saved_rows(evidence_rows))
            return row
        if record_path.is_file() and not any((root / name).is_file() for name in
                ('gpe-final.json', 'paired-result.json', 'result.json', 'candidate.json')):
            record = _read_json(record_path)
            runner = record.get("engine") == "taosc-llm-run"
            row.update(mode=_mode(record), lifecycle=record.get("status", "unknown"),
                       exit_code=record.get("exit_code"), run_error=record.get("error"))
            _apply_metadata(row, record)
            selection = record.get("patch_selection")
            if isinstance(selection, dict) and selection.get("selection") == "single":
                _collect_single(row, record, _path(record.get("selection_workdir"), root, relocate=relocate), dependencies)
                return row
            if runner:
                if report and isinstance(selection, dict) and selection.get('selection') == 'erm':
                    for key in ('patch_format', 'patch_location', 'patch_destination'):
                        row[key] = selection.get(key)
                result_root = _path(record["result_directory"], root, relocate=relocate) if record.get("result_directory") else root / "result"
                summary = record.get("synthesis")
                if summary is not None and not isinstance(summary, dict):
                    raise ValueError("runner synthesis summary must be an object")
                # Compact LLM summary names exactly the retained candidate;
                # do not read either giant repeated synthesis report on this path.
                if (row["mode"] == "llm" and summary is not None
                        and summary.get('status') != 'no_candidate'):
                    pass
                elif row["mode"] == "no-llm" and summary is not None and summary.get("result_record"):
                    pass
                elif _consult(result_root / "run.json", dependencies).is_file():
                    summary = _compact(_read_json(result_root / "run.json", dependencies))
                elif record.get("synthesis_result"):
                    summary = _compact(_read_json(_path(record["synthesis_result"], root, relocate=relocate), dependencies))
                elif _consult(result_root / "segments", dependencies).is_dir():
                    summary, _ = _journal_result(result_root, dependencies, relocate=relocate)
                elif summary is None:
                    # Generation/dataset/warm stops and operational failures can have
                    # no synthesis at all. A completed synthesis requires its
                    # saved result, not an invented no-candidate success.
                    options = record.get("options") or {}
                    if not isinstance(options, dict):
                        raise ValueError("runner options must be an object")
                    if (row["lifecycle"] == "finished"
                            and options.get("stop_after") not in ("generation", "dataset", "warm")):
                        raise ValueError("completed runner is missing saved synthesis evidence")
                    summary = {}
                else:
                    raise ValueError("saved selected synthesis evidence is missing")
                del record
            else:
                summary, result_root = _compact(record), root
                status = record.get("status")
                if row["mode"] == "no-llm":
                    row["lifecycle"] = "interrupted" if record.get("termination") == "interrupted" else "recorded"
                elif status in ("not_rejected", "reject_same_crash", "reject_predicate_trap", "no_candidate",
                                "rejected", "unavailable",
                                "abstained", "refinement_exhausted", "built"):
                    row["lifecycle"] = "finished"
                elif status == "infrastructure_error":
                    row["lifecycle"] = "failed"
                elif status == "cancelled":
                    row["lifecycle"] = "interrupted"
                elif status in ("prepared", "refining"):
                    row["lifecycle"] = "running"
                del record
        elif (root / "gpe-final.json").is_file() or (root / "paired-result.json").is_file():
            from binradar.gpe_collection import project_gpe

            row.update(mode="gpe", verified=False, verification_status="not_run",
                       binradar_verification="not_run", final_observed=False,
                       final_admission="not_applicable")
            if (root / "gpe-final.json").is_file():
                saved_path, expected = root / "gpe-final.json", "gpe-verification-v1"
            else:
                saved_path, expected = root / "paired-result.json", "gpe-paired-result-v1"
            row["evaluation_source"] = str(saved_path)
            saved = _read_json(saved_path, dependencies)
            if saved.get("format") != expected:
                raise ValueError(f"{saved_path.name} has an unrecognized saved GPE format")
            row.update(project_gpe(saved, details=not report or cases))
            row.update(collect_metrics(None, candidate_present=row["candidate_role"] != "none",
                                       report=report))
            return row
        elif (root / "result.json").is_file() or (root / "candidate.json").is_file():
            # GPE has its own saved format and metrics, not a schema-3 predicate
            # or Single verification attempt. Never follow binary/archive paths.
            from binradar.gpe_collection import project_gpe

            row.update(mode="gpe", verified=False, verification_status="not_run",
                       binradar_verification="not_run", final_observed=False,
                       final_admission="not_applicable")
            saved_path = _consult(root / "result.json", dependencies)
            if not saved_path.is_file():
                saved_path = root / "candidate.json"
            row["evaluation_source"] = str(saved_path)
            saved = _read_json(saved_path, dependencies)
            expected = ("gpe-subject-result-v1" if saved_path.name == "result.json"
                        else "gpe-synthesis-publication-v1")
            if saved.get("format") != expected:
                raise ValueError(f"{saved_path.name} has an unrecognized saved GPE format")
            row.update(project_gpe(saved, details=not report or cases))
            row.update(collect_metrics(None, candidate_present=row["candidate_role"] != "none",
                                       report=report))
            return row
        elif _consult(root / "patch-selection.json", dependencies).is_file():
            selected = _read_json(root / "patch-selection.json", dependencies)
            row.update(mode="single", lifecycle="selected", verified=False,
                       binradar_verification="not_run")
            _collect_single(row, selected, root, dependencies)
            return row
        elif _consult(root / "segments", dependencies).is_dir():
            summary, _ = _journal_result(root, dependencies, relocate=relocate)
            result_root = root
            row.update(mode="no-llm", lifecycle="recorded")
        elif _consult(root / "result" / "run.json", dependencies).is_file():
            # Preserve a recoverable candidate but report the missing runner
            # lifecycle instead of inventing a completed experiment.
            result_root = root / "result"
            summary = _compact(_read_json(result_root / "run.json", dependencies))
            row["mode"] = _mode(summary)
            row["collection_status"] = "collection_error"
            row["collection_error"] = f"runner record not found: {record_path}"
        else:
            raise FileNotFoundError(f"saved run record not found: {record_path}")
        if row["mode"] == "unknown":
            row["mode"] = _mode(summary)
        if row["mode"] == "unknown":
            raise ValueError("unrecognized saved synthesis layout or mode")
        _collect_selected(row, summary, result_root, report=report, cases=cases,
                          dependencies=dependencies, relocate=relocate)
    except Exception as error:
        row.update(collection_status="collection_error",
                   collection_error=f"{type(error).__name__}: {error}")
        row.update(collect_metrics(None, candidate_present=(row["predicate"] is not None
                                                          or row["selected_round"] is not None
                                                          or row["artifact_kind"] == "single-patch"),
                                   report=report))
    finally:
        if report:
            row['dependencies'] = tuple(dict.fromkeys(dependencies))
            if row['collection_status'] != 'collected':
                row['case_rows'] = []
    return row


def collect_run(spec: RunSpec) -> dict:
    """Reduce one selected evaluation to scalars; failures cannot erase other rows."""
    return _collect_run(spec)


def collect_report(spec: RunSpec, *, cases: bool = False, relocate=None) -> dict:
    """Project saved evidence for Python consumers without changing collector output.

    Dependencies exclude this run's ``run.json`` and include consulted missing
    sources. Single artifacts retain their existing null predicate metrics.
    ``relocate`` maps absolute saved locators before lookup and journal
    containment checks; archived bytes and checksums are never rewritten.
    GPE consults only JSON dependencies, retaining opaque artifact paths,
    separate summaries and actual GPE case rows without populating legacy metrics;
    no execution modules are loaded.
    Case rows contain saved diagnostic outcomes, including rejected candidates;
    unauthenticated branch comparisons are always unavailable.
    """
    return _collect_run(spec, report=True, cases=cases, relocate=relocate)


def collect_all(specs: list[RunSpec], jobs: int = 1) -> list[dict]:
    """Keep input order and only retain reduced rows, never full evaluations.

    jobs=0 uses up to one process per CPU/run. The default of one bounds memory
    to one evaluation; explicitly parallel workers each load one run at a time.
    """
    workers = jobs if jobs else min(os.cpu_count() or 1, len(specs))
    if workers <= 1 or len(specs) <= 1:
        collected = [collect_run(spec) for spec in specs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            collected = list(pool.map(collect_run, specs, chunksize=1))
    rows = []
    for row in collected:
        children = row.get('evidence_rows')
        if children is None and row.get('paired_arms'):
            from binradar.gpe_collection import pairing_basis
            matched, basis = pairing_basis(row)
            children = [{**arm, 'arm': name, 'evidence_stage': 'synthesis',
                         'matched': matched, 'pairing_basis': basis}
                        for name, arm in row['paired_arms'].items()]
        if children is None:
            rows.append(row)
        else:
            for child in children:
                expanded = {**row, **child, 'evidence_rows': None, 'paired_arms': None}
                if expanded.get('mode') != 'collection':
                    expanded['collection_status'] = 'collection_error' if expanded.get('collection_error') else 'collected'
                rows.append(expanded)
    if any(row.get('attempt_id') for row in rows):
        from binradar.gpe_collection import merge_saved_rows
        return merge_saved_rows(rows)
    return rows


def summarize(rows: list[dict]) -> dict:
    return {"runs": len(rows),
            "collection_errors": sum(row["collection_error"] is not None for row in rows),
            "collection_statuses": dict(sorted(Counter(row["collection_status"] for row in rows).items())),
            "lifecycles": dict(sorted(Counter(row["lifecycle"] for row in rows).items())),
            "target_statuses": dict(sorted(Counter(row["target_status"] for row in rows).items()))}


def write_output(stream: TextIO, output_format: str, rows: list[dict], *,
                 include_subject_id: bool = True, verbose: str = "full") -> None:
    columns = _COMPACT_COLUMNS if verbose == "compact" else COLUMNS
    fields = tuple(key for key in columns if include_subject_id or key != "subject")
    summary = summarize(rows)
    if output_format in ("csv", "tsv"):
        writer = csv.DictWriter(stream, fieldnames=fields,
                                delimiter="\t" if output_format == "tsv" else ",",
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows({key: json.dumps(row[key], sort_keys=True, allow_nan=False)
                         if isinstance(row[key], (dict, list)) else row[key]
                         for key in fields} if row['mode'] == 'gpe' else row
                        for row in rows)
    elif output_format == "json":
        json.dump({"schema_version": 1, "scope": "observed_cohort",
                   "rows": [{key: row[key] for key in fields} for row in rows],
                   "summary": summary}, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    else:
        stream.write("Saved observed-cohort outcomes and recorded BinRadar verification; not universal repair.\n")
        for row in rows:
            if verbose == "compact":
                stream.write("\n")
            else:
                label = f"{row['subject']} / {row['run']}" if include_subject_id else row["run"]
                stream.write(f"\n{label}\n")
            for key in fields:
                stream.write(f"  {key}: {json.dumps(row[key], ensure_ascii=False)}\n")
        stream.write("\nSummary: " + json.dumps(summary, sort_keys=True) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", help="experiment list (default exp.list); explicit selection includes sibling GPE attempts")
    parser.add_argument("--workdir", default="workdir")
    parser.add_argument("--run-prefix", help="default post-patch-single for --mode single, taosc-llm-out otherwise")
    parser.add_argument("--runs", choices=("all", "latest"), default="latest",
                        help="latest means highest numeric run, including failed runs")
    parser.add_argument("--mode", choices=("all", *_MODES, "gpe", "collection"), default="all")
    parser.add_argument("--format", choices=("log", "csv", "tsv", "json"), default="log")
    parser.add_argument("--verbose", choices=("compact", "full"), default="full",
                        help="output columns: full (default) or compact target/regression metrics")
    parser.add_argument("--output", help="output path, or - for stdout; default: exp-list-dir/logs/taosc-llm-results-TIMESTAMP.ext")
    parser.add_argument("--jobs", type=int, default=1,
                        help="collection processes (default 1; 0 = CPU/run count; each loads one report)")
    parser.add_argument("-n", "--no-subject-id", action="store_true",
                        help="omit the textual subject column for side-by-side spreadsheet comparison")
    parser.add_argument("--run-dir", "--run-directory", dest="run_dir", action="append", default=[],
                        help="saved run directory, repeatable; bypass experiment discovery")
    args = parser.parse_args(argv)
    if args.jobs < 0:
        parser.error("--jobs must be nonnegative")
    if args.run_prefix is None:
        args.run_prefix = "post-patch-single" if args.mode == "single" else "taosc-llm-out"
    if not args.run_prefix or "/" in args.run_prefix:
        parser.error("--run-prefix must be a nonempty directory-name prefix")
    try:
        if args.run_dir:
            specs = []
            seen = set()
            for value in args.run_dir:
                path = Path(value).absolute()
                if path.resolve() in seen:
                    continue
                seen.add(path.resolve())
                specs.append(RunSpec(str(path), path))
        else:
            specs = discover_runs(args.exp or "exp.list", workdir=args.workdir,
                                  run_prefix=args.run_prefix, runs=args.runs, single_only=args.mode == "single",
                                  include_gpe=args.exp is not None or args.mode == "gpe")
        rows = collect_all(specs, args.jobs)
        if args.mode != "all":
            # Unknown/missing evidence must not disappear under a mode filter.
            rows = [row for row in rows if row["mode"] in (args.mode, "unknown")]
        output = args.output
        if output is None:
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
            output = str(Path(args.exp or "exp.list").absolute().parent / "logs" /
                         f"taosc-llm-results-{timestamp}.{args.format}")
        if output == "-":
            write_output(sys.stdout, args.format, rows, include_subject_id=not args.no_subject_id,
                         verbose=args.verbose)
        else:
            path = Path(output)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8", newline="") as stream:
                write_output(stream, args.format, rows, include_subject_id=not args.no_subject_id,
                             verbose=args.verbose)
            print(f"Results written to: {path}", file=sys.stderr)
        return 1 if any(row["collection_error"] is not None for row in rows) else 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"taosc-llm-collect-results: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
