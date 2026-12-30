"""Import explicit generation runs into a new immutable dataset revision."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import tempfile

import sbsv
from binradar import binradar_baseline, binradar_evidence, binradar_feedback, binradar_setup, binradar_verifier
from elftools.elf.elffile import ELFFile
from binradar import binradar_taosc_predicates as predicates

from .analysis import prepare_analysis
from binradar.binradar_capture import encode_capture_bytes
from .dataset import (PreparedDataset, _load_runtime_manifest, canonical,
                      load_dataset, read_json, sha256)
from .execution import _copy_artifact


def _copy(source: Path, root: Path, relative: str) -> dict:
    """Use a private inode (CoW where supported) and hash the frozen bytes once."""
    if not source.is_file():
        raise ValueError(f"required regular input unavailable: {source}")
    destination = root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    _copy_artifact(source, destination)
    return {"path": relative, "sha256": sha256(destination)}


def _address(path: Path, *, allow_zero: bool = False) -> int:
    value = path.read_text().strip()
    if not re.fullmatch(r"(?:0[xX])?[0-9a-fA-F]{1,16}", value):
        raise ValueError(f"invalid ELF address: {path.name}")
    number = int(value, 16)
    if not (0 if allow_zero else 1) <= number < 2**64:
        raise ValueError(f"invalid zero/overflow ELF address: {path.name}")
    return number


def _check_map(workdir: Path, binary: str, *, artifacts: dict | None = None) -> None:
    def digest(name: str) -> str:
        return artifacts[name]["sha256"] if artifacts is not None else sha256(workdir / name)

    data = read_json(workdir / f"{binary}.brcached.e9map.json")
    if (not isinstance(data, dict) or data.get("version") != 1
            or data.get("artifact-sha256") != digest(f"{binary}.brcached")
            or data.get("original-sha256") != digest(f"{binary}.orig")):
        raise ValueError("exact E9 map artifact/original identity mismatch")
    entries = data.get("instructions")
    if not isinstance(entries, list):
        raise ValueError("exact E9 map lacks instruction identities")
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict) or any(type(entry.get(key)) is not int or not 0 <= entry[key] < 2**64 for key in ("relocated", "original")) or entry["relocated"] in seen:
            raise ValueError("invalid/duplicate exact E9 map instruction")
        seen.add(entry["relocated"])


def _original_cases(root: Path, run: Path, location: int) -> list[dict]:
    path = run / "minimizer.sbsv"
    if not path.is_file():
        return []
    parser = sbsv.parser()
    parser.add_schema("[testcase] [original-result] [id: int] [file: str] [input-sha256: str] " + binradar_verifier.PROBE_RESULT_SCHEMA_V4.removeprefix("[probe-info] ") + " [time: int]")
    rows, seen = [], set()
    with path.open() as stream:
        header = stream.readline()
        if header != "[minimizer] [baseline] [version 1] [baseline original]\n":
            raise ValueError("concrete run must publish original-only minimizer baseline v1")
        for line in stream:
            if not line.endswith("\n"):
                break  # An append in flight is not a committed row.
            if "[testcase] [original-result]" not in line:
                continue
            try:
                row = parser.parse_line_detached(line)
            except ValueError:
                continue
            if row is None:
                continue
            data = dict(row.data)
            if data.get("version") != binradar_verifier.CURRENT_PROBE_RESULT_VERSION:
                continue  # Unknown result semantics cannot establish an original observation.
            case_id, filename, expected = data.pop("id"), data.pop("file"), data.pop("input-sha256")
            if type(case_id) is not int or case_id < 0 or case_id in seen:
                raise ValueError("invalid/duplicate original case id")
            if Path(filename).name != filename or filename in ("", ".", "..") or not re.fullmatch(r"[0-9a-f]{64}", expected):
                raise ValueError("invalid original input identity")
            if data.get("patch-loc") != location or type(data.get("patch-hit")) is not int or data["patch-hit"] <= 0:
                raise ValueError("original result belongs to another patch location or has no hit")
            source = run / "minimized" / filename
            if not source.is_file() or source.is_symlink():
                continue
            try:
                record = _copy(source, root, f"inputs/system-{case_id}")
            except (FileNotFoundError, ValueError):
                continue
            if record["sha256"] != expected:
                (root / record["path"]).unlink()
                continue  # Producer may be publishing/replacing the bytes.
            seen.add(case_id)
            rows.append({"id": f"system:{case_id}", "domain": "system", "input_path": record["path"],
                         "input_sha256": expected, "source": {"kind": "original-result", "run": str(run),
                         "case_id": case_id, "filename": filename}, "observation": data, "capture": None})
    return rows


def _mutation_cases(root: Path, workdir: Path, run: Path, binary: str, artifacts: dict,
                    observation: dict, *, cwe805: bool, stack_size: int) -> tuple[list[dict], dict | None, int]:
    context_path = run / "feedback-capture" / "mutation.json"
    if not context_path.is_file():
        raise ValueError("mutation run lacks artifact-bound capture context")
    context_record = _copy(context_path, root, "sources/mutation-context.json")
    artifacts["mutation-context.json"] = context_record
    context = read_json(root / context_record["path"])
    if context.get("version") != 1:
        raise ValueError("unsupported mutation capture context version")
    # Patch-0 needs current producer provenance, not equality with today's table.
    digest = context.get(predicates.RUNTIME_MANIFEST_NAME)
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError(f"mutation capture lacks a valid {predicates.RUNTIME_MANIFEST_NAME} digest; "
                         "regenerate the mutation run and dataset")
    checks = {"artifact": artifacts[binary + ".brcached"]["sha256"], "artifact_name": binary + ".brcached",
              "generate-binradar.env": artifacts["generate-binradar.env"]["sha256"],
              "input_sha256": artifacts["poc"]["sha256"], "observation": observation}
    if any(context.get(key) != value for key, value in checks.items()):
        raise ValueError("mutation capture context artifact/configuration/POC identity mismatch")
    evidence_record = _copy(run / "binradar.br", root, "sources/mutation-evidence.br")
    artifacts["mutation-evidence.br"] = evidence_record
    evidence = root / evidence_record["path"]
    frames = list(binradar_evidence.read_binradar(evidence))
    if not frames:
        raise ValueError("mutation evidence lacks a committed baseline")
    reference = binradar_baseline.reference_from_baseline(frames[0])
    version = binradar_evidence.evidence_version(evidence, binradar_evidence.EvidenceKind.BINRADAR)
    # Archives without a policy predate finding stops and exact fault keys.
    policy = context.get("memcheck_policy", "coverage-v7")
    if binradar_evidence.MUTATION_VERSIONS.get(policy, (None, None))[0] != version:
        raise ValueError("mutation capture policy/evidence version mismatch")
    request = binradar_feedback.FeedbackExportRequest(str(workdir), str(run), binary, "", "", 0,
              lambda _: None, (), poc_memcheck_policy=policy)
    pairs = binradar_feedback._validated_mutations(request, reference, evidence_path=evidence, frames=frames)
    cases = []
    for (snapshot, sidecar), frame, group, data, raw, states in pairs:
        if data["patch"] != 0:
            raise ValueError("generation mutation evidence must be raw patch0")
        if group.branches is None:
            continue  # Unknown is not a complete zero-hit capture.
        if any(state.is_CWE805 != cwe805 or len(state.stack) != stack_size for state in states):
            raise ValueError("capture family/stack mismatch")
        iteration = frame.iteration
        stem = Path(sidecar).stem
        metadata = _copy(Path(sidecar), root, f"captures/{stem}.sbsv")
        if snapshot.endswith(".brch.zlib"):
            suffix, stored = ".brch.zlib", None
        else:
            suffix, stored = encode_capture_bytes(raw)
        brch = {"path": f"captures/{stem}{suffix}", "sha256": hashlib.sha256(raw).hexdigest()}
        if suffix == ".brch.zlib":
            brch["encoding"] = "zlib"
        if stored is None:
            _copy_artifact(Path(snapshot), root / brch["path"])
        else:
            (root / brch["path"]).write_bytes(stored)
        del raw, stored, states
        branches = group.branches
        outcome = {"outcome": data["outcome"], "fault_valid": data["fault-valid"],
                   "fault_addr": data["fault-addr"], "fault_source": data["fault-source"],
                   "fault_image": data["fault-image"], "fault_offset": data["fault-image-offset"]}
        same_crash = bool(data["same-fault"]) if reference is not None else None
        capture = {**brch, "artifact_sha256": checks["artifact"], "branches": branches,
                   "outcome": outcome, "same_crash": same_crash, "timeout_excluded": frame.timeout_excluded,
                   "complete": True, "descriptor": "p0",
                   "observation": observation,
                   "sidecar": metadata, "oracle": "selected-artifact-attempt1", "patch_id": 0}
        if version == 6:
            outcome.update(fault_signal=group.fault_signal, fault_callee_image=data["fault-callee-image"],
                           fault_callee_offset=data["fault-callee-offset"])
        if version >= 5:
            capture.update(finding_stopped=group.finding_stopped,
                           poc_finding_stopped=data["poc-finding-stopped"],
                           memcheck_policy=policy, evidence_version=version)
            outcome["finding_stopped"] = group.finding_stopped
            if group.finding_stopped:
                outcome["process_outcome"] = "unknown"
        if frame.external_unsupported:
            capture["external_unsupported"] = True
        cases.append({"id": f"function:{iteration}", "domain": "function", "input_path": None,
                      "input_sha256": None, "source": {"kind": "committed-mutation", "run": str(run),
                      "iteration": iteration, "patch_id": 0, "sidecar": metadata},
                      "observation": outcome, "capture": capture})
    oracle = ({"address": reference.address, "source": reference.source,
               "image": reference.image_id, "offset": reference.image_offset} if reference is not None else None)
    if version == 6 and reference is not None:
        oracle.update(fault_signal=reference.signal, fault_callee_image=reference.callee_image_id,
                      fault_callee_offset=reference.callee_image_offset)
    excluded = (sum(frame.external_unsupported for frame in frames)
                if os.environ.get("BINRADAR_REPLAY_STRICT_AUDIT") == "1" else 0)
    return cases, oracle, excluded


def prepare_dataset(config: Path, workdir: Path, concrete_run: Path, binradar_run: Path | None, *,
                    output: Path | None = None, rea: str | None = None,
                    analysis_provider: str = "ghidra", analysis_timeout: int = 900,
                    analysis_query_timeout: int = 120, overwrite: bool = False) -> PreparedDataset:
    if any(type(value) is not int or not 1 <= value <= 2147483
           for value in (analysis_timeout, analysis_query_timeout)):
        raise ValueError("static analysis timeouts must be 1..2147483 integer seconds")
    config, workdir, concrete_run = (Path(path).resolve(strict=True) for path in (config, workdir, concrete_run))
    binradar_run = Path(binradar_run).resolve(strict=True) if binradar_run is not None else None
    if not workdir.is_dir() or not concrete_run.is_dir() or (binradar_run is not None and not binradar_run.is_dir()):
        raise ValueError("explicit workdir and run directories are required")
    env = binradar_setup.load_env(config)
    binary = env.get("BINARY", "")
    if not binary or Path(binary).name != binary or binary in (".", ".."):
        raise ValueError("BINARY must be an executable basename")
    patch_format = (workdir / "patch-format").read_text().strip()
    if patch_format not in ("ERM generic", "ERM CWE-805"):
        raise ValueError("only explicit ERM generic and ERM CWE-805 families are supported")
    if not (workdir / predicates.RUNTIME_MANIFEST_NAME).is_file():
        raise ValueError(f"workdir requires {predicates.RUNTIME_MANIFEST_NAME}; "
                         "regenerate the cached runtime before preparing a dataset")
    location = _address(workdir / "patch-location")
    destination = _address(workdir / "patch-destination", allow_zero=True)
    if output is not None:
        output = Path(output).absolute()
        destination_path = output.resolve()
        sources = (config, workdir, concrete_run, binradar_run, workdir / "trace")
        if (output.is_symlink() or any(source is not None and source.is_relative_to(destination_path)
                                       for source in sources)):
            raise ValueError("dataset output may not replace an input or its parent")
        if output.exists() and not output.is_dir():
            raise ValueError("dataset output must be a directory")
        if overwrite and output.is_dir() and not (output / "manifest.json").is_file() and any(output.iterdir()):
            raise ValueError("refusing to overwrite a non-dataset directory")
    parent = output.parent if output is not None else workdir / "taosc-llm-datasets"
    parent.mkdir(parents=True, exist_ok=True)
    if output is not None and Path(output).exists() and not overwrite:
        raise FileExistsError("prepared dataset destinations are immutable; select a new revision")
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=parent) as temporary:
        root = Path(temporary)
        artifacts = {"config.env": _copy(config, root, "workdir/config.env")}
        required = [f"{binary}.orig", f"{binary}.brcached", f"{binary}.brcached.json",
                    f"{binary}.brcached.e9map.json", predicates.RUNTIME_MANIFEST_NAME, "patch-format", "patch-location",
                    "patch-destination", "generate-concrete.env", f"{binary}.brcached.brobs.json",
                    "brobs_plan.inc", "br-observation.h"]
        if binradar_run is not None:
            required.append("generate-binradar.env")
        optional = ["binradar.env", "generate-binradar.env", "stack-size", "predicates", "observation-plan.json"]
        for name in required + [name for name in optional if name not in required and (workdir / name).is_file()]:
            artifacts[name] = _copy(workdir / name, root, f"workdir/{name}")
        stack_text = env.get("BRCACHE_STACK_SIZE", "0")
        for name in ("binradar.env", "generate-concrete.env", "generate-binradar.env"):
            if name not in artifacts:
                continue
            generation = binradar_setup.load_env(root / artifacts[name]["path"])
            stack_text = generation.get("BRCACHE_STACK_SIZE", stack_text)
            if any(key in generation and generation[key] != env.get(key) for key in ("BINARY", "TEST_CMD", "POC_INPUT")):
                raise ValueError(f"{name} invocation disagrees with explicit configuration")
            if "PATCH_LOC" in generation and int(generation["PATCH_LOC"], 16) != location:
                raise ValueError(f"{name} patch location identity mismatch")
        for path in sorted((workdir / "trace").glob("*")):
            if path.is_file():
                name = f"trace/{path.name}"
                artifacts[name] = _copy(path, root, f"workdir/{name}")
        poc_input = env.get("POC_INPUT", "")
        poc = binradar_setup.resolve_poc(config.parent, workdir, poc_input) if poc_input else None
        if poc is None:
            raise ValueError("explicit configuration must resolve a POC input")
        if output is not None and Path(poc).resolve().is_relative_to(output.resolve()):
            raise ValueError("dataset output may not replace the POC input")
        poc_relative = poc_input if not Path(poc_input).is_absolute() and ".." not in Path(poc_input).parts else "poc"
        if poc_relative in artifacts:
            raise ValueError("POC path collides with a required artifact")
        artifacts["poc"] = _copy(poc, root, f"workdir/{poc_relative}")
        _check_map(root / "workdir", binary, artifacts=artifacts)
        with (root / "workdir" / f"{binary}.orig").open("rb") as stream:
            elf = ELFFile(stream)
            if elf.elfclass != 64 or not elf.little_endian or elf["e_machine"] != "EM_X86_64":
                raise ValueError("ERM cached-state datasets require little-endian x86-64 ELF")
            ranges = [(int(segment["p_vaddr"]), int(segment["p_vaddr"]) + int(segment["p_filesz"]))
                      for segment in elf.iter_segments() if segment["p_type"] == "PT_LOAD" and segment["p_flags"] & 1]
            code_addresses = (location, destination) if destination else (location,)
            if any(not any(start <= address < end for start, end in ranges) for address in code_addresses):
                raise ValueError("patch addresses must belong to original executable file-backed ELF ranges")
        concrete_reference = None
        probe_path = concrete_run / "probe-results.sbsv"
        if probe_path.is_file():
            probe_record = _copy(probe_path, root, "sources/concrete-probe.sbsv")
            artifacts["concrete-probe.sbsv"] = probe_record
            probe = binradar_verifier.BinRadarProbeResult.from_sbsv(str(root / probe_record["path"]))
            if probe is not None and probe.patch_loc == location and probe.concrete_oracle == binradar_verifier.CONCRETE_ORACLE:
                concrete_reference = probe.concrete_fault_addr
        observation = _load_runtime_manifest(
            root / "workdir" / predicates.RUNTIME_MANIFEST_NAME,
            predicates.parse_patch_format(root / "workdir")).observation
        if patch_format == "ERM CWE-805":
            if "stack-size" not in artifacts or predicates.parse_allocator_trace(root / "workdir/trace") is None:
                raise ValueError("CWE-805 requires complete allocator traces and stack-size")
            stack_text = (root / "workdir/stack-size").read_text().strip()
            stack = int(stack_text, 0)
            if not 0 <= stack <= 0x100000:
                raise ValueError("invalid CWE-805 stack-size")
        cases = _original_cases(root, concrete_run, location)
        oracle = None
        unsupported = 0
        if binradar_run is not None:
            mutations, oracle, unsupported = _mutation_cases(
                root, root / "workdir", binradar_run, binary, artifacts, observation,
                cwe805=patch_format == "ERM CWE-805", stack_size=int(stack_text, 0))
            cases.extend(mutations)
        case_path = root / "cases.jsonl"
        case_digest = hashlib.sha256()
        with case_path.open("wb") as stream:
            for case in cases:
                line = canonical(case) + b"\n"
                stream.write(line)
                case_digest.update(line)
        analysis = prepare_analysis(root, root / "workdir" / f"{binary}.orig",
                                    {"patch": location, "destination": destination}, rea=rea, provider=analysis_provider,
                                    timeout=analysis_timeout, query_timeout=analysis_query_timeout,
                                    artifact_hash=artifacts[f"{binary}.orig"]["sha256"])
        manifest = {"schema_version": 3, "binary": binary, "patch_format": patch_format,
                    "observation": observation,
                    "patch": {"location": location, "destination": destination, "address_domain": "elf-va"},
                    "artifacts": artifacts, "sources": {"concrete_run": str(concrete_run),
                    "binradar_run": str(binradar_run) if binradar_run else None}, "analysis": analysis,
                    "cases": {"path": "cases.jsonl", "sha256": case_digest.hexdigest()},
                    "oracles": {"mutation_reference": oracle,
                                "concrete": binradar_verifier.CONCRETE_ORACLE,
                                "concrete_reference": concrete_reference}}
        if unsupported:
            manifest["generation_exclusions"] = {"unsupported-external-state": unsupported}
        manifest["dataset_id"] = hashlib.sha256(canonical(manifest)).hexdigest()
        (root / "manifest.json").write_bytes(canonical(manifest) + b"\n")
        # Validate before touching an old revision. The imported pairs already
        # passed BRCH, family, observation and vector checks as they were read.
        load_dataset(root)
        destination_root = Path(output).absolute() if output is not None else parent / manifest["dataset_id"]
        if destination_root.exists():
            if output is None:
                return load_dataset(destination_root)
            if not overwrite:
                raise FileExistsError(destination_root)
            with tempfile.TemporaryDirectory(prefix=".previous-", dir=parent) as backup:
                previous = Path(backup) / "dataset"
                destination_root.rename(previous)
                try:
                    root.rename(destination_root)
                except OSError:
                    previous.rename(destination_root)
                    raise
        else:
            root.rename(destination_root)
    dataset = PreparedDataset(destination_root.resolve(), manifest)
    object.__setattr__(dataset, "_manifest_name", "manifest.json")
    return dataset
