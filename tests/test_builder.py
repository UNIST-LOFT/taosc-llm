"""Consumer-visible validation and transactional publication guarantees."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from binradar import binradar_taosc_predicates as predicates
from elftools.elf.elffile import ELFFile
from taosc_llm.builder import generate_patch

OUTPUTS = (
    "predicates",
    "fixture.patched",
    "fixture.patched.json",
    "fixture.patched.e9map.json",
    "fixture.brpatched",
    "fixture.brpatched.json",
    "fixture.brpatched.e9map.json",
    "brpatches.inc",
    "brpatch.c",
    "binradar.env",
)


def prepared_workdir(tmp_path: Path) -> tuple[Path, Path]:
    config = tmp_path / "config.env"
    config.write_text("BINARY=fixture\n")
    workdir = tmp_path / "workdir"
    workdir.mkdir()
    original = workdir / "fixture.orig"
    shutil.copyfile(sys.executable, original)
    with original.open("rb") as stream:
        entry = ELFFile(stream).header["e_entry"]
    for name in ("patch-location", "patch-destination"):
        (workdir / name).write_text(f"0x{entry:x}\n")
    (workdir / "patch-format").write_text("ERM generic\n")
    for name in OUTPUTS:
        (workdir / name).write_bytes(f"previous {name}\n".encode())
    predicates.write_runtime_predicates(workdir / "brpatches.sbsv", predicates.PredicateFamily.GENERIC_ERM, [])
    return config, workdir


def snapshot(workdir: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in workdir.iterdir() if path.is_file()}


@pytest.mark.parametrize(
    "invalid",
    [
        "unsupported_family",
        "missing_format",
        "zero_location",
        "missing_allocator",
        "missing_location",
        "malformed_destination",
        "overflow_destination",
        "boolean_destination",
        "empty_location",
        "missing_binary_setting",
        "missing_original",
        "malformed_guard",
    ],
)
def test_invalid_inputs_preserve_previous_artifacts(tmp_path, monkeypatch, invalid):
    config, workdir = prepared_workdir(tmp_path)
    guard = "rax <= 0"
    if invalid == "unsupported_family":
        (workdir / "patch-format").write_text("Single CWE-805\n")
    elif invalid == "missing_format":
        (workdir / "patch-format").unlink()
    elif invalid == "zero_location":
        (workdir / "patch-location").write_text("0\n")
    elif invalid == "missing_allocator":
        (workdir / "patch-format").write_text("ERM CWE-805\n")
        guard = "1 * s->rax < i->end - i->begin"
    elif invalid == "missing_location":
        (workdir / "patch-location").unlink()
    elif invalid == "malformed_destination":
        (workdir / "patch-destination").write_text("0x401000\n0x401010\n")
    elif invalid == "overflow_destination":
        (workdir / "patch-destination").write_text("0x10000000000000000\n")
    elif invalid == "boolean_destination":
        (workdir / "patch-destination").write_text("true\n")
    elif invalid == "empty_location":
        (workdir / "patch-location").write_text("\n")
    elif invalid == "missing_binary_setting":
        config.write_text("OTHER=value\n")
    elif invalid == "missing_original":
        (workdir / "fixture.orig").unlink()
    elif invalid == "malformed_guard":
        guard = "rax <= 0; return 1"
    before = snapshot(workdir)
    config_before = config.read_bytes()

    def unexpected_native_process(*args, **kwargs):
        pytest.fail("invalid input must fail before invoking native tools")

    monkeypatch.setattr(subprocess, "Popen", unexpected_native_process)
    with pytest.raises((ValueError, OSError)):
        generate_patch(config, workdir, guard)

    assert snapshot(workdir) == before
    assert config.read_bytes() == config_before


@pytest.mark.parametrize("stack_size", ["7", "-1", "1048577", "unknown"])
@pytest.mark.parametrize("predicate", [
    "1 * ((uint32_t *)s->rsp)[1] < i->end - i->begin",
    "(s->rax >= i->begin && s->rax < i->end) || (1 * ((uint32_t *)s->rsp)[1] < i->end - i->begin)",
])
def test_cwe805_stack_bounds_preserve_previous_artifacts(tmp_path, stack_size, predicate):
    config, workdir = prepared_workdir(tmp_path)
    (workdir / "patch-format").write_text("ERM CWE-805\n")
    (workdir / "stack-size").write_text(stack_size + "\n")
    trace = workdir / "trace"
    trace.mkdir()
    address = (workdir / "patch-location").read_text().strip().removeprefix("0x")
    (trace / "malloc.calls").write_text(f"0 {address}\n1 {address}\n")
    (trace / "malloc.returns").write_text(address + "\n")
    before = snapshot(workdir)

    def forbidden_runner(command, stage):
        pytest.fail("invalid stack access must be rejected before native work")

    with pytest.raises(ValueError):
        generate_patch(config, workdir, predicate, native_runner=forbidden_runner)
    assert snapshot(workdir) == before


@pytest.mark.parametrize("zero_hook", ["call", "return"])
def test_zero_destination_does_not_admit_zero_allocator_hooks(tmp_path, zero_hook):
    config, workdir = prepared_workdir(tmp_path)
    (workdir / "patch-destination").write_text("0\n")
    (workdir / "patch-format").write_text("ERM CWE-805\n")
    (workdir / "stack-size").write_text("0\n")
    trace = workdir / "trace"
    trace.mkdir()
    address = (workdir / "patch-location").read_text().strip().removeprefix("0x")
    call = "0" if zero_hook == "call" else address
    returned = "0" if zero_hook == "return" else address
    (trace / "malloc.calls").write_text(f"0 {call}\n1 {address}\n")
    (trace / "malloc.returns").write_text(returned + "\n")
    before = snapshot(workdir)

    def forbidden_runner(command, stage):
        pytest.fail("zero allocator hooks must fail before native work")

    with pytest.raises(ValueError):
        generate_patch(config, workdir, "1 * s->rax < i->end - i->begin",
                       native_runner=forbidden_runner)
    assert snapshot(workdir) == before


def test_native_failure_preserves_previous_artifacts(tmp_path, monkeypatch):
    config, workdir = prepared_workdir(tmp_path)
    failing_tool = tmp_path / "fail-native"
    failing_tool.write_text(f"#!{sys.executable}\nraise SystemExit(47)\n")
    failing_tool.chmod(0o755)
    monkeypatch.setenv("E9TOOL", str(failing_tool))
    monkeypatch.setenv("E9COMPILE", str(failing_tool))
    before = snapshot(workdir)

    with pytest.raises((RuntimeError, subprocess.CalledProcessError)):
        generate_patch(config, workdir, "rax <= 0")

    assert snapshot(workdir) == before


def test_instrument_requires_qemu_compatible_and_prunes_optional_b0_traps(tmp_path, monkeypatch):
    from binradar import binradar_setup, binradar_taosc_predicates as predicates, observation_plan
    from taosc_llm import builder

    stage = tmp_path / "stage"
    stage.mkdir()
    orig = stage / "prog.orig"
    orig.write_bytes(b"ELF")

    def fake_routes(original, *, required_returns=None, max_calls=4096):
        del original, max_calls
        allocators = [(0x401010, 0)]
        calls = [
            (0x401200, 0x401205, 0),
            (0x401300, 0x401305, -1),  # PoC trace return (required)
            (0x401500, 0x401505, -1),  # optional indirect return
        ]
        if required_returns is not None:
            calls = [c for c in calls if c[2] >= 0 or c[1] in required_returns]
        return allocators, calls

    monkeypatch.setattr(observation_plan, "_allocator_routes", fake_routes)
    monkeypatch.setattr(observation_plan, "publish_artifact_observations", lambda *a, **kw: None)
    allocator = predicates.AllocatorTrace("malloc", [(0, "401300")], ["401305"])
    spec, use_plt = observation_plan.cwe805_instrumentation(
        stage, orig, allocator, "0x402000", "if dest(state)@p goto", "p")
    assert use_plt is True

    calls = []

    def fake_extract(output, metadata, original, location, *, require_qemu_compatible=False):
        del output, metadata, original, location
        assert require_qemu_compatible is True
        calls.append(1)
        if len(calls) == 1:
            raise binradar_setup.QEMUIncompatibleE9ArtifactError(
                "B0 optional", num_traps=1, trap_addrs=(0x401505,))
        return binradar_setup.E9RuntimeMetadata((), ())

    monkeypatch.setattr(binradar_setup, "extract_e9_runtime_metadata", fake_extract)
    excluded: set[int] = set()
    builder._instrument(
        stage, "prog", "brpatched", 0x402000, spec, lambda cmd, cwd: None,
        allocator=allocator, use_plt=True, action="if dest(state)@p goto",
        plugin="p", excluded_optional_returns=excluded)
    assert len(calls) == 2 and excluded == {0x401505}

    # Required trap (0x401305) must never be pruned.
    monkeypatch.setattr(
        binradar_setup, "extract_e9_runtime_metadata",
        lambda *a, **kw: (_ for _ in ()).throw(
            binradar_setup.QEMUIncompatibleE9ArtifactError(
                "B0 required", num_traps=1, trap_addrs=(0x401305,))))
    with pytest.raises(ValueError, match="B0 required"):
        builder._instrument(
            stage, "prog", "patched", 0x402000, spec, lambda cmd, cwd: None,
            allocator=allocator, use_plt=True, action="if llm_dest(state)@p goto",
            plugin="p", excluded_optional_returns=set())
