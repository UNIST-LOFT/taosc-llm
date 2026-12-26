"""Build one validated ERM candidate; discovering or verifying it is separate."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from contextlib import redirect_stdout
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

from elftools.common.exceptions import ELFError
from elftools.elf.elffile import ELFFile

import binradar.binradar_taosc_predicates as predicates
from binradar import binradar_setup, paths, observation_plan

from .family import parse_candidate


def _address(path: Path, *, allow_zero: bool = False) -> int:
    text = path.read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"(?:0[xX])?[0-9a-fA-F]{1,16}", text):
        raise ValueError(f"{path}: expected exactly one hexadecimal ELF address")
    address = int(text, 16)
    if not address and not allow_zero:
        raise ValueError(f"{path}: address 0 is not a supported patch site")
    return address


def _check_original(original: Path, location: int, destination: int) -> None:
    try:
        with original.open("rb") as stream:
            elf = ELFFile(stream)
            if (elf.elfclass != 64 or elf["e_machine"] != "EM_X86_64"
                    or elf["e_type"] not in ("ET_EXEC", "ET_DYN")):
                raise ValueError(f"{original}: expected an x86-64 executable ELF")
            executable = [
                (segment["p_vaddr"], segment["p_vaddr"] + segment["p_filesz"])
                for segment in elf.iter_segments()
                if segment["p_type"] == "PT_LOAD" and segment["p_flags"] & 1
            ]
            for name, address in (("patch-location", location),
                                  ("patch-destination", destination)):
                if name == "patch-destination" and address == 0:
                    continue
                if not address or not any(start <= address < end for start, end in executable):
                    raise ValueError(f"{name}: 0x{address:x} is outside executable ELF bytes")
    except ELFError as error:
        raise ValueError(f"{original}: invalid ELF: {error}") from error


def _run(command: list[str], stage: Path) -> None:
    # stdout is reserved for the CLI's JSON result, including native diagnostics.
    subprocess.run(command, cwd=stage, stdout=sys.stderr, check=True, timeout=300)


def _instrument(stage: Path, binary: str, suffix: str,
                location: int, spec: predicates.InstrumentationSpec,
                run: Callable[[list[str], Path], None], *,
                allocator: predicates.AllocatorTrace | None = None,
                use_plt: bool = False,
                action: str | None = None,
                plugin: str | None = None,
                excluded_optional_returns: set[int] | None = None) -> None:
    original = stage / f"{binary}.orig"
    output = stage / f"{binary}.{suffix}"
    metadata = Path(f"{output}.json")
    excluded = excluded_optional_returns if excluded_optional_returns is not None else set()
    current_spec = spec
    for _ in range(4):
        run(predicates.e9tool_command(current_spec, metadata, original, fmt="json"), stage)
        run(predicates.e9tool_command(current_spec, output, original), stage)
        # Sidecars are extracted from this exact binary/JSON pair, never copied
        # between the fixed and selector-based artifacts.
        try:
            with redirect_stdout(sys.stderr):
                binradar_setup.extract_e9_runtime_metadata(
                    output, metadata, original, location,
                    require_qemu_compatible=True)
            break
        except binradar_setup.QEMUIncompatibleE9ArtifactError as error:
            if not (use_plt and allocator is not None and action and plugin):
                raise
            new_traps = binradar_setup.prune_cwe805_b0_optional_returns(
                error, stage, original, allocator, excluded)
            if not new_traps:
                raise
            excluded |= new_traps
            current_spec, use_plt = observation_plan.cwe805_instrumentation(
                stage, original, allocator, f"0x{location:x}", action, plugin,
                exclude_optional_returns=excluded)
    else:
        raise RuntimeError(f"failed to eliminate E9 B0 traps for {output.name}")
    observation_plan.publish_artifact_observations(output, original)


def generate_patch(config: Path, workdir: Path, predicate: str, *,
                   native_runner: Callable[[list[str], Path], None] | None = None
                   ) -> dict[str, object]:
    """Compile a family-typed repair predicate at a prepared location.

    Existing candidates are replaced only after both builds and metadata checks
    succeed. No target executions or correctness verdicts occur here. A caller
    must not build concurrently with another producer/verifier in this workdir.
    """
    run = native_runner if native_runner is not None else _run
    config = Path(config).resolve(strict=True)
    workdir = Path(workdir).resolve(strict=True)
    if not workdir.is_dir():
        raise ValueError(f"{workdir}: workdir must be a directory")
    env = binradar_setup.load_env(config)
    binary = env.get("BINARY", "")
    if not binary or Path(binary).name != binary or binary in (".", ".."):
        raise ValueError(f"{config}: BINARY must be a nonempty executable basename")
    patch_format = (workdir / "patch-format").read_text(encoding="utf-8").strip()
    binding = observation_plan.load_observation_binding(workdir)
    candidate = parse_candidate(patch_format, predicate, observation_count=binding["count"])
    location = _address(workdir / "patch-location")
    destination = _address(workdir / "patch-destination", allow_zero=True)
    original = workdir / f"{binary}.orig"
    _check_original(original, location, destination)
    allocator = None
    if candidate.family == predicates.PredicateFamily.CWE805_ERM:
        allocator = predicates.parse_allocator_trace(workdir / "trace")
        if allocator is None:
            raise ValueError("ERM CWE-805 requires a complete allocator trace")
        stack_text = (workdir / "stack-size").read_text(encoding="utf-8").strip()
        if not re.fullmatch(r"[0-9]+", stack_text) or not 0 <= int(stack_text) <= 1048576:
            raise ValueError("stack-size must be decimal bytes in 0..1048576")
        if candidate.required_stack_bytes > int(stack_text):
            raise ValueError("candidate stack cell exceeds prepared stack-size")
        for _, address in allocator.calls:
            _check_original(original, int(address, 16), destination)
        for address in allocator.returns:
            _check_original(original, int(address, 16), destination)
    safe_predicate = candidate.source_predicate
    branch = candidate.descriptor
    if not paths.BRPATCH_SOURCE.is_file():
        raise FileNotFoundError(
            f"BinRadar native runtime missing: {paths.BRPATCH_SOURCE}; "
            "use the Guix package or a complete BinRadar source checkout")

    names = [
        "patch-format", "predicates", predicates.RUNTIME_MANIFEST_NAME, "brpatches.inc", "brpatch.c",
        "taosc-llm-runtime.c", "taosc-llm-selector.c", "predicate.h",
        "brobs_plan.inc", "br-observation.h",
        *(["observation-plan.json"] if (workdir / "observation-plan.json").is_file() else []),
        *(f"{binary}.{suffix}{extension}"
          for suffix in ("patched", "brpatched")
          for extension in ("", ".json", ".e9map.json", ".brobs.json")),
    ]
    # Stage on the same filesystem. Validation/native failures do not replace
    # prior artifacts; publication is per-file, not a multi-file transaction.
    with TemporaryDirectory(prefix=".taosc-llm-", dir=workdir) as temporary:
        stage = Path(temporary)
        shutil.copy2(original, stage / original.name)
        if (workdir / "stack-size").is_file():
            shutil.copyfile(workdir / "stack-size", stage / "stack-size")
        if (workdir / "observation-plan.json").is_file():
            shutil.copyfile(workdir / "observation-plan.json", stage / "observation-plan.json")
        staged_binding = observation_plan.prepare_observation_plan(stage, stage / original.name, location)
        if staged_binding != binding:
            raise ValueError("observation plan changed during candidate build")
        shutil.copyfile(paths.BRPATCH_SOURCE, stage / "brpatch.c")
        (stage / "patch-format").write_text(patch_format + "\n", encoding="utf-8")
        (stage / "predicates").write_text(safe_predicate + "\n", encoding="utf-8")
        # This table is deliberately just one validated candidate plus id0.
        # No source expression is interpolated into C.
        records = [predicates.PredicateRecord(1, 1, safe_predicate, candidate.parsed)]
        predicates._emit_brpatches_inc(stage / "brpatches.inc", records)
        predicates.write_runtime_predicates(
            stage / predicates.RUNTIME_MANIFEST_NAME, candidate.family, records, observation=binding)
        # STATE.rip relocates nonzero ELF destinations for PIE. Zero instead
        # selects exit(128), independent of the image's runtime load address.
        destination_expression = ("0" if destination == 0 else
                                  f"((uintptr_t)state->rip + 0x{destination:x} - 0x{location:x})")
        (stage / "predicate.h").write_text(
            f"#define TAOSC_DEST {destination_expression}\n", encoding="utf-8")
        (stage / "taosc-llm-runtime.c").write_bytes(
            files("taosc_llm").joinpath("runtime.c").read_bytes())
        (stage / "taosc-llm-selector.c").write_text(
            '#include "predicate.h"\n#include "brpatch.c"\n', encoding="utf-8")
        compiler = paths.e9compile()
        staged_orig = stage / original.name
        selector_action = "if dest(state)@taosc-llm-selector goto"
        runtime_action = "if llm_dest(state)@taosc-llm-runtime goto"
        use_plt = False
        excluded_optional: set[int] = set()
        if allocator is not None:
            selector_spec, use_plt = observation_plan.cwe805_instrumentation(
                stage, staged_orig, allocator, f"0x{location:x}",
                selector_action, "taosc-llm-selector")
            defines = ["-DBRPATCH_CWE805", f"-DBRPATCH_ALLOC_{allocator.kind.upper()}"]
            if use_plt:
                defines.append("-DBRPATCH_CWE805_PLT")
        else:
            selector_spec = observation_plan.observation_instrumentation(
                stage, staged_orig,
                predicates.InstrumentationSpec(((f"0x{location:x}", selector_action),)),
                "taosc-llm-selector")
            defines = []
        run([compiler, "taosc-llm-selector.c", *defines], stage)
        _instrument(stage, binary, "brpatched", location, selector_spec, run,
                    allocator=allocator, use_plt=use_plt,
                    action=selector_action, plugin="taosc-llm-selector",
                    excluded_optional_returns=excluded_optional)
        if allocator is not None:
            runtime_spec, runtime_plt = observation_plan.cwe805_instrumentation(
                stage, staged_orig, allocator, f"0x{location:x}",
                runtime_action, "taosc-llm-runtime",
                exclude_optional_returns=excluded_optional)
            assert use_plt == runtime_plt
        else:
            runtime_spec = observation_plan.observation_instrumentation(
                stage, staged_orig,
                predicates.InstrumentationSpec(((f"0x{location:x}", runtime_action),)),
                "taosc-llm-runtime")
        run([compiler, "taosc-llm-runtime.c", *defines], stage)
        _instrument(stage, binary, "patched", location, runtime_spec, run,
                    allocator=allocator, use_plt=use_plt,
                    action=runtime_action, plugin="taosc-llm-runtime",
                    excluded_optional_returns=excluded_optional)
        # Check the complete set before publishing, including the exact E9 maps.
        for name in names:
            if not (stage / name).is_file():
                raise RuntimeError(f"patch build did not produce {name}")
        for name in names:
            (stage / name).replace(workdir / name)

    return {
        "status": "built",
        "verified": False,
        "binary": binary,
        "patch_location": f"0x{location:x}",
        "patch_destination": f"0x{destination:x}",
        "predicate": candidate.expression,
        "source_predicate": candidate.source_predicate,
        "descriptor": candidate.descriptor,
        "patch_format": patch_format,
        "family": candidate.family.value,
        "required_stack_bytes": candidate.required_stack_bytes,
        "observation": binding,
        "artifacts": {name: str(workdir / name) for name in names},
        "binradar_activation": {"PATCH_ID": "1"},
    }
