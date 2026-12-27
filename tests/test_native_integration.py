"""Real E9 proof on a harmless return-code fixture, not a vulnerable benchmark."""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

from binradar import binradar_setup, paths, observation_plan
from binradar.binradar_taosc_predicates import (
    PredicateFamily, parse_allocator_trace, parse_cached_snapshots,
)

import pytest
from elftools.elf.elffile import ELFFile
from taosc_llm.builder import generate_patch
from binradar.binradar_capture import read_capture_bytes
from taosc_llm.dataset import load_dataset
from taosc_llm.fixture import prepare_fixture

ASSEMBLY = """\
.text
.globl main
.type main, @function
main:
    push %rbp
    mov %rsp, %rbp
    movslq %edi, %rax
    sub $2, %rax
.globl patch_site
patch_site:
    mov $17, %eax
    leave
    ret
.globl error_handler
error_handler:
    mov $23, %eax
    leave
    ret
.size main, .-main
.section .note.GNU-stack,"",@progbits
"""


def require_native_tools() -> str:
    for name in ("E9TOOL", "E9COMPILE"):
        value = os.environ.get(name)
        if not value or shutil.which(value) is None:
            pytest.skip(
                "real native integration requires explicit executable E9TOOL and E9COMPILE"
            )
    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("real native integration requires gcc")
    return gcc


def symbol_addresses(binary: Path) -> dict[str, int]:
    with binary.open("rb") as stream:
        symbols = ELFFile(stream).get_section_by_name(".symtab")
        assert symbols is not None, "gcc fixture must retain its symbol table"
        return {
            name: symbols.get_symbol_by_name(name)[0]["st_value"]
            for name in ("patch_site", "error_handler")
        }


def returncode(binary: Path, argument_count: int, patch_id: str | None) -> int:
    env = os.environ.copy()
    for name in ("PATCH_ID", "PATCH_FD", "PATCH_CACHED_FD"):
        env.pop(name, None)
    if patch_id is not None:
        env["PATCH_ID"] = patch_id
    return subprocess.run(
        [str(binary), *(["argument"] * argument_count)],
        env=env,
        cwd=binary.parent,
        capture_output=True,
        timeout=5,
        check=False,
    ).returncode


def assert_native_action(binary, argument_count, patch_id, expected, branch, *,
                         descriptor=None, runtime_id=None):
    env = os.environ.copy()
    for name in ("PATCH_ID", "PATCH_FD", "PATCH_CACHED_FD", "TAOSC_PRED",
                 "BINRADAR_PATCH_SHM_KEY"):
        env.pop(name, None)
    if patch_id is not None:
        env["PATCH_ID"] = patch_id
    if descriptor is not None:
        env["TAOSC_PRED"] = descriptor
        env["BRCACHE_STACK_SIZE"] = "32"
    with tempfile.TemporaryFile() as text, tempfile.TemporaryFile() as raw:
        env["PATCH_FD"] = str(text.fileno())
        env["PATCH_CACHED_FD"] = str(raw.fileno())
        result = subprocess.run(
            [str(binary), *(["argument"] * argument_count)], env=env,
            cwd=binary.parent, pass_fds=(text.fileno(), raw.fileno()),
            capture_output=True, timeout=5, check=False)
        assert result.returncode == expected, result.stderr.decode(errors="replace")
        text.seek(0)
        selected_id = runtime_id if runtime_id is not None else int(patch_id or "0")
        assert text.read().decode().splitlines() == [
            f"[patch] [id {selected_id}] [br {branch}] [v 0]"]
        if descriptor is not None:
            raw.seek(0)
            snapshots, error = parse_cached_snapshots(raw.read())
            assert error is None
            assert [state.patch_id for state in snapshots] == [selected_id]
            assert [state.branch for state in snapshots] == [branch]


def build_cached_fixture(workdir, family):
    location = int((workdir / "patch-location").read_text().strip(), 16)
    settings = {"BINARY": "fixture", "PATCH_LOC": f"0x{location:x}"}
    metadata = binradar_setup.build_cached_binary(
        workdir, workdir, settings, family,
        parse_allocator_trace(workdir / "trace") if family == PredicateFamily.CWE805_ERM else None,
        persist_metadata=False)
    return metadata


@pytest.mark.parametrize("destination_zero", [False, True])
@pytest.mark.parametrize("link_mode", ["-no-pie", "-pie"])
@pytest.mark.parametrize("predicate", [
    "rax <= 0",
    "rax == 0 || (rax < 0 && 10 / rax < 0)",
    "rax <= 0 && (1 || 1 / 0)",
])
def test_real_fixed_and_selected_patch_semantics(tmp_path, link_mode, predicate, destination_zero):
    gcc = require_native_tools()
    workdir = tmp_path / "workdir"
    workdir.mkdir()
    source = tmp_path / "fixture.S"
    source.write_text(ASSEMBLY)
    original = workdir / "fixture.orig"
    subprocess.run(
        [gcc, link_mode, str(source), "-o", str(original)],
        capture_output=True,
        timeout=30,
        check=True,
    )
    original_bytes = original.read_bytes()
    addresses = symbol_addresses(original)
    (workdir / "patch-location").write_text(f"0x{addresses['patch_site']:x}\n")
    destination = 0 if destination_zero else addresses['error_handler']
    (workdir / "patch-destination").write_text(f"{destination:x}\n")
    (workdir / "patch-format").write_text("ERM generic\n")
    config = tmp_path / "config.env"
    config.write_text("BINARY=fixture\n")
    result = generate_patch(config, workdir, predicate)

    assert result["status"] == "built"
    assert result["verified"] is False
    assert result["binradar_activation"] == {"PATCH_ID": "1"}
    assert original.read_bytes() == original_bytes
    assert not (workdir / "binradar.env").exists()
    artifacts = {Path(value) for value in result["artifacts"].values()}
    for suffix in ("patched", "brpatched"):
        binary = workdir / f"fixture.{suffix}"
        assert binary in artifacts
        assert binary.is_absolute()
        metadata = json.loads(Path(str(binary) + ".e9map.json").read_text())
        assert metadata["artifact-sha256"] == hashlib.sha256(binary.read_bytes()).hexdigest()
        assert metadata["original-sha256"] == hashlib.sha256(original_bytes).hexdigest()

    if destination_zero:
        build_cached_fixture(workdir, PredicateFamily.GENERIC_ERM)
    # argc is 1, 2, 3: signed rax at patch_site is -1, 0, +1.
    for argument_count, branch in ((0, 1), (1, 1), (2, 0)):
        repaired = (128 if destination_zero else 23) if branch else 17
        assert returncode(original, argument_count, None) == 17
        for selector in (None, "0", "1", "123456"):
            assert_native_action(workdir / "fixture.patched", argument_count,
                                 selector, repaired, branch, runtime_id=1)
        for selector in (None, "0"):
            assert_native_action(workdir / "fixture.brpatched", argument_count,
                                 selector, 17, 0)
        assert_native_action(workdir / "fixture.brpatched", argument_count,
                             "1", repaired, branch)
        if destination_zero:
            for descriptor, expected, taken in (("p0", 17, 0),
                                                 (result['descriptor'], repaired, branch)):
                assert_native_action(workdir / "fixture.brcached", argument_count,
                                     "0", expected, taken, descriptor=descriptor)

    assert original.read_bytes() == original_bytes


CWE805_ASSEMBLY = """\
.text
.globl main
.type main, @function
main:
    push %rbp
    mov %rsp, %rbp
    sub $32, %rsp
    mov %edi, (%rsp)
.globl allocator_entry
allocator_entry:
    mov $32, %edi
.globl malloc_site
malloc_site:
    call malloc@PLT
.globl malloc_return
malloc_return:
    mov (%rsp), %edx
    sub $1, %edx
    add %rdx, %rax
    mov %rax, 8(%rsp)
.globl patch_site
patch_site:
    mov $17, %eax
    leave
    ret
.globl error_handler
error_handler:
    mov $23, %eax
    leave
    ret
.size main, .-main
.section .note.GNU-stack,"",@progbits
"""


@pytest.mark.parametrize("destination_zero", [False, True])
@pytest.mark.parametrize("link_mode", ["-no-pie", "-pie"])
@pytest.mark.parametrize("predicate,safe_count,repair_count,repair_branch", [
    ("s->rax >= i->begin && s->rax < i->end", 0, 32, 1),
    ("((uint64_t *)s->rsp)[1] >= i->begin && ((uint64_t *)s->rsp)[1] < i->end", 0, 32, 1),
    ("1 * s->rdx < i->end - i->begin", 0, 32, 1),
    ("1 * s->rdx <= i->end - i->begin", 32, 33, 1),
    ("1 * ((uint32_t *)s->rsp)[0] < i->end - i->begin", 0, 31, 1),
    ("(s->rax >= i->begin && s->rax < i->end) && (1 * s->rdx < i->end - i->begin)", 0, 32, 1),
    ("(s->rax >= i->begin && s->rax < i->end) || (1 * ((uint32_t *)s->rsp)[0] < i->end - i->begin)", 0, 32, 1),
    ("8 * s->rdx < i->end - i->begin", 0, 2, 2),
])
def test_real_cwe805_clamps_and_typed_cells(tmp_path, link_mode, predicate, safe_count, repair_count, repair_branch, destination_zero):
    gcc = require_native_tools()
    workdir = tmp_path / "workdir"
    workdir.mkdir()
    source = tmp_path / "fixture.S"
    assembly = CWE805_ASSEMBLY
    if repair_branch == 2:
        # argc=3 supplies a size whose checked scale overflows uint64.
        assembly = assembly.replace(
            "    add %rdx, %rax",
            "    cmp $2, %edx\n    jne 1f\n"
            "    movabs $0x2000000000000000, %rdx\n1:\n    add %rdx, %rax")
    source.write_text(assembly)
    original = workdir / "fixture.orig"
    subprocess.run([gcc, link_mode, str(source), "-o", str(original)],
                   capture_output=True, timeout=30, check=True)
    original_bytes = original.read_bytes()
    with original.open("rb") as stream:
        symbols = ELFFile(stream).get_section_by_name(".symtab")
        addresses = {name: symbols.get_symbol_by_name(name)[0]["st_value"]
                     for name in ("patch_site", "error_handler", "allocator_entry", "malloc_site", "malloc_return")}
    (workdir / "patch-location").write_text(f"{addresses['patch_site']:x}\n")
    destination = 0 if destination_zero else addresses['error_handler']
    (workdir / "patch-destination").write_text(f"{destination:x}\n")
    (workdir / "patch-format").write_text("ERM CWE-805\n")
    (workdir / "stack-size").write_text("32\n")
    trace = workdir / "trace"
    trace.mkdir()
    (trace / "malloc.calls").write_text(f"0 {addresses['malloc_site']:x}\n1 {addresses['allocator_entry']:x}\n")
    (trace / "malloc.returns").write_text(f"{addresses['malloc_return']:x}\n")
    config = tmp_path / "config.env"
    config.write_text("BINARY=fixture\n")
    result = generate_patch(config, workdir, predicate)
    assert result["patch_format"] == "ERM CWE-805"
    if destination_zero:
        build_cached_fixture(workdir, PredicateFamily.CWE805_ERM)
    for count, branch in ((safe_count, 0), (repair_count, repair_branch)):
        expected = (128 if destination_zero else 23) if branch == 1 else 17
        assert returncode(original, count, None) == 17
        for selector in (None, "0", "1", "123456"):
            assert_native_action(workdir / "fixture.patched", count, selector,
                                 expected, branch, runtime_id=1)
        for selector in (None, "0"):
            assert_native_action(workdir / "fixture.brpatched", count, selector, 17, 0)
        assert_native_action(workdir / "fixture.brpatched", count, "1", expected, branch)
        if destination_zero:
            for descriptor, status, taken in (("p0", 17, 0),
                                               (result['descriptor'], expected, branch)):
                assert_native_action(workdir / "fixture.brcached", count, "0",
                                     status, taken, descriptor=descriptor)
    for suffix in ("patched", "brpatched"):
        binary = workdir / f"fixture.{suffix}"
        metadata = json.loads(Path(str(binary) + ".e9map.json").read_text())
        assert metadata["artifact-sha256"] == hashlib.sha256(binary.read_bytes()).hexdigest()
        assert metadata["original-sha256"] == hashlib.sha256(original_bytes).hexdigest()
    assert original.read_bytes() == original_bytes


@pytest.mark.parametrize("destination_zero", [False, True])
@pytest.mark.parametrize("link_mode", ["-no-pie", "-pie"])
@pytest.mark.parametrize("predicate", ["1 / rax", "1 % rax"])
def test_real_fixed_and_selected_traps_follow_original(tmp_path, predicate, link_mode, destination_zero):
    gcc = require_native_tools()
    source = tmp_path / "fixture.S"
    source.write_text(ASSEMBLY)
    workdir = tmp_path / "workdir"
    workdir.mkdir()
    original = workdir / "fixture.orig"
    subprocess.run([gcc, link_mode, str(source), "-o", str(original)],
                   capture_output=True, timeout=30, check=True)
    addresses = symbol_addresses(original)
    (workdir / "patch-location").write_text(f"{addresses['patch_site']:x}\n")
    destination = 0 if destination_zero else addresses['error_handler']
    (workdir / "patch-destination").write_text(f"{destination:x}\n")
    (workdir / "patch-format").write_text("ERM generic\n")
    config = tmp_path / "config.env"
    config.write_text("BINARY=fixture\n")
    result = generate_patch(config, workdir, predicate)
    for suffix in ("patched", "brpatched"):
        assert_native_action(workdir / f"fixture.{suffix}", 1, "1", 17, 2)
    if destination_zero:
        build_cached_fixture(workdir, PredicateFamily.GENERIC_ERM)
        assert_native_action(workdir / "fixture.brcached", 1, "0", 17, 2,
                             descriptor=result['descriptor'])


@pytest.mark.parametrize('link_mode', ['-no-pie', '-pie'])
def test_real_cached_zero_runs_through_execution_worker(tmp_path, link_mode):
    from binradar import binradar_utils
    from binradar.native_exec import sha256
    from taosc_llm.execution import execute_capture

    gcc = require_native_tools()
    qemu = Path(paths.QASAN_QEMU_BIN)
    if not qemu.is_file() or not paths.qasan_library(qemu).is_file():
        pytest.skip('real execution worker requires QASAN and libqasan')
    workdir = tmp_path / 'workdir'
    workdir.mkdir()
    source = tmp_path / 'fixture.S'
    source.write_text(ASSEMBLY)
    original = workdir / 'fixture.orig'
    subprocess.run([gcc, link_mode, str(source), '-o', str(original)],
                   capture_output=True, timeout=30, check=True)
    location = symbol_addresses(original)['patch_site']
    (workdir / 'patch-location').write_text(f'{location:x}\n')
    (workdir / 'patch-destination').write_text('0\n')
    (workdir / 'patch-format').write_text('ERM generic\n')
    config = tmp_path / 'config.env'
    config.write_text('BINARY=fixture\n')
    built = generate_patch(config, workdir, 'rax <= 0')
    metadata = build_cached_fixture(workdir, PredicateFamily.GENERIC_ERM)
    settings = {'BINARY': 'fixture', 'PATCH_LOC': f'0x{location:x}',
                'TEST_CMD': '@@', 'BINRADAR_PATCH_KIND': 'generic-erm',
                'BRCACHE_STACK_SIZE': '8', 'BINRADAR_QEMU_EXEC_TIMEOUT': '5'}
    binradar_utils.set_e9_metadata(settings, 'brcached',
                                  metadata.exclude_ranges_str(), metadata.relocated_calls_str())
    manifest = {'patch': {'location': location, 'destination': 0}, 'artifacts': {
        name: {'sha256': sha256(workdir / name)} for name in (
            'fixture.orig', 'fixture.brcached', 'fixture.brcached.json',
            'fixture.brcached.e9map.json', 'fixture.brcached.brobs.json')}}
    dataset = SimpleNamespace(root=tmp_path, workdir=workdir, binary='fixture',
                              patch_format='ERM generic', manifest=manifest,
                              artifact=lambda name: workdir / name,
                              execution_environment=lambda: dict(settings),
                              observation_binding=lambda: observation_plan.load_observation_binding(workdir))
    input_file = tmp_path / 'input'
    input_file.write_bytes(b'harmless input')
    case = {'input_path': 'input', 'input_sha256': sha256(input_file)}
    for descriptor, arguments, branch in (('p0', '@@', 0),
                                         (built['descriptor'], '@@', 1),
                                         (built['descriptor'], '@@ normal', 0)):
        settings['TEST_CMD'] = arguments
        result = execute_capture(dataset, case, descriptor, tmp_path / 'capture')
        assert result['complete'], result
        assert result['branches'] == [branch]
        assert result['outcome']['outcome'] == 'normal'
        snapshots, error = parse_cached_snapshots(read_capture_bytes(Path(result['path'])))
        assert error is None and [state.branch for state in snapshots] == [branch]
        assert len(snapshots[0].stack) == 8


def test_manual_cli_publishes_evaluated_runtime_and_replays_held_out_inputs(tmp_path, capfd):
    from taosc_llm.cli import main
    from taosc_llm.fixture import verify_fixture
    require_native_tools()
    # Manual publication and held-out runtime checks require no static views.
    prepared = prepare_fixture(tmp_path / 'caller', rea=str(tmp_path / 'not-installed' / 'rea'))
    dataset = load_dataset(prepared['dataset'])
    binary = dataset.artifact('fixture.brcached')
    original_bytes = binary.read_bytes()
    capfd.readouterr()
    assert main(['--dataset', str(dataset.root), '--predicate', '1 / rax',
                 '--output', str(tmp_path / 'unsafe'), '--execution-workers', '2']) == 0
    rejected = json.loads(capfd.readouterr().out)
    assert rejected['status'] == 'reject_predicate_trap'
    assert rejected['admission']['predicate_traps'] > 0
    assert 'candidate' not in rejected and 'publication_status' not in rejected
    assert not (tmp_path / 'unsafe' / 'candidate.json').exists()
    assert main(['--dataset', str(dataset.root), '--predicate', 'rax == 0 || (rax < 0 && 1 / rax <= 0)',
                 '--output', str(tmp_path / 'candidate'), '--execution-workers', '2']) == 0
    result = json.loads(capfd.readouterr().out)
    candidate = result['candidate']
    assert candidate['artifact']['path'] == str(binary)
    assert candidate['artifact']['sha256'] == hashlib.sha256(original_bytes).hexdigest()
    assert result['publication_status'] == 'published'
    assert result['objective']['candidate_target_crashes'] == 0
    assert result['objective']['branch_regressions'] == 0
    verification = verify_fixture(tmp_path / 'caller', result)
    assert verification['status'] == 'passed'
    assert {case['mode'] for case in verification['cases']} == {
        'original', 'cached-neutral', 'cached-candidate'}
    assert binary.read_bytes() == original_bytes
    assert result['verified'] is False and result['binradar_verification'] == 'not_run'


def test_real_planned_global_reaches_both_synthesizers(tmp_path, monkeypatch, capfd):
    """A harmless arithmetic fixture: the only distinguishing operand is a global."""
    from taosc_llm import fixture, runner
    from taosc_llm.cli import main as manual
    from taosc_llm.dataset import sha256
    from taosc_llm.no_llm.cli import main as search
    from taosc_llm.preparation import prepare_dataset

    require_native_tools()
    if not Path(paths.TRACER_BIN).is_file():
        pytest.skip('observation planner requires the built BinRadar tracer')
    # Intentionally signal on nonpositive input; isolate the route from libc
    # register/stack layout. Both continuations exit without unwinding.
    clear = '\n'.join(f'xor %{reg}, %{reg}' for reg in
                      'eax ebx ecx edx esi edi ebp r8d r9d r10d r11d r12d r13d r14d r15d'.split())
    monkeypatch.setattr(fixture, 'ASSEMBLY', f'''
.data
route_value: .byte 0
.bss
.balign 16
.skip 65536
stack_end:
.text
.globl route, patch_site, error_handler, fault_site
.type route,@function
route:
    test %rdi,%rdi
    setg route_value(%rip)
    {clear}
    lea stack_end(%rip),%rsp
patch_site:
    mov $42,%eax
    xor %edx,%edx
    movzbl route_value(%rip),%ecx
fault_site:
    div %ecx
    mov $17,%edi
    jmp finish
error_handler:
    mov $23,%edi
finish:
    mov $60,%eax
    syscall
.size route,.-route
.section .note.GNU-stack,"",@progbits
''')
    unavailable_rea = str(tmp_path / 'no-rea')
    prepared = prepare_fixture(tmp_path / 'caller', rea=unavailable_rea)
    work, concrete = prepared['workdir'], prepared['concrete_run']
    original = work / 'fixture.orig'
    with original.open('rb') as stream:
        fault = ELFFile(stream).get_section_by_name('.symtab').get_symbol_by_name('fault_site')[0]['st_value']
    # Start at the runner's planning boundary, using the real producer's site,
    # target and identities. Selector admission is independently covered.
    producer = load_dataset(prepared['dataset'])
    assert producer.manifest['oracles']['concrete_reference'] == fault
    selection = {'binary': 'fixture', 'patch_format': producer.patch_format,
                 'source': {'configuration': {'subject': str(prepared['config'].parent)}},
                 'patch_location': hex(producer.manifest['patch']['location']), 'target': {'fault_addr': fault},
                 'concrete': {'original_sha256': sha256(original), 'minimizer_sha256': sha256(concrete / 'minimizer.sbsv'),
                              'identity': {'sha256': sha256(concrete / 'original-identity.json')}}}
    shutil.copyfile(prepared['config'], work / 'config.env')
    inputs = ('fixture.orig', 'config.env', 'generate-concrete.env', 'patch-location', 'patch-destination',
              'patch-format', 'stack-size', 'poc/input')
    selection.update(selection='erm', artifacts={name: {'path': name, 'sha256': sha256(work / name)}
                                                   for name in inputs})
    root = tmp_path / 'plan-run'
    args = runner.parse_args(['--stop-after', 'preparation', '--output', str(root),
                              '--workdir', str(work), '--concrete-run', str(concrete)])
    args._patch_selection = selection
    with runner.Supervisor(args.graceful_timeout) as supervisor:
        experiment = runner.Experiment(args, root, runner._new_record(args, root), supervisor)
        assert experiment.execute() == 0
        experiment._end_attempt('finished', 0)
    plan_file = root / 'observation-analysis/observation-plan.json'
    plan = json.loads(plan_file.read_text())
    assert plan['analysis_status'] == 'ok', plan.get('diagnostics')
    assert [slot['kind'] for slot in plan['slots']] == ['global']
    assert plan['concrete_source'] == {'identity_sha256': sha256(concrete / 'original-identity.json'),
                                       'minimizer_sha256': sha256(concrete / 'minimizer.sbsv')}
    assert not (work / 'observation-plan.json').exists()
    binding = runner._selected_observation_plan(plan_file, selection)['binding']
    files, _ = runner.prepared_run.load(root, selection, plan_file, binding)
    private = tmp_path / 'private'
    runner.prepared_run.restore(root, private, files, selection, binding)
    assert (private / 'observation-plan.json').read_bytes() == plan_file.read_bytes()
    dataset = prepare_dataset(private / 'config.env', private, concrete, None, output=tmp_path / 'bound', rea=unavailable_rea)
    binding = dataset.observation_binding()
    assert binding['count'] == 1
    capfd.readouterr()
    common = ['--dataset', str(dataset.root), '--cache-dir', str(tmp_path / 'cache')]
    for command, options in [(manual, ['--predicate', 'valid(o0) && o0 == 0']),
                             (search, ['--search-policy', 'stratified-v2', '--max-atoms', '16', '--max-evaluations', '12'])]:
        assert command([*common, *options, '--output', str(tmp_path / command.__module__)]) == 0
        result = json.loads(capfd.readouterr().out)
        candidate = result['candidate']
        assert 'o0' in candidate['predicate'] and candidate['observation'] == binding
        assert result['verified'] is False
        for value, expected in [('-19', 23), ('29', 17)]:
            actual = subprocess.run([candidate['artifact']['path'], value], cwd=tmp_path,
                                    env={**os.environ, **candidate['activation']}, timeout=5, check=False)
            assert actual.returncode == expected


def test_namespaced_residents_share_layout_not_outputs(tmp_path):
    """Two real producers, one fixed guest path, distinct socket and evidence owners."""
    import re
    import socket
    import struct
    import sys
    from binradar.process_supervisor import Supervisor
    from taosc_llm import replay

    require_native_tools()
    if not Path(paths.TRACER_BIN).is_file():
        pytest.skip('requires the checkout tracer')
    prepared = prepare_fixture(tmp_path / 'fixture', rea=str(tmp_path / 'no-rea'))
    parent_ns = os.readlink('/proc/self/ns/mnt')
    host_mount = Path('/mnt').stat()
    residents = []
    with Supervisor(2) as supervisor:
        for label in ('short', 'much longer output path with spaces to cross stack alignment'):
            root = tmp_path / label
            work = root / 'preparation-workdir'
            shutil.copytree(prepared['workdir'], work)
            output = root / 'binradar'
            log = root / 'producer.log'
            job = supervisor.start([sys.executable, '-m', 'binradar.cli', '--generate-binradar',
                                    '--replay-server', '--mount-namespace', '-w', str(work),
                                    '--output', str(output), '--timeout', '20',
                                    '--binradar-representative-budget', '2'],
                                   cwd=work, stdout=log, stderr=log, name=label)
            residents.append((job, output, log))
        layouts = []
        namespaces = {parent_ns}
        for job, output, log in residents:
            endpoint = output / 'replay.sock'
            try:
                state = replay.wait_ready(endpoint, timeout=30, pid=job.pid)
            except (ValueError, TimeoutError) as error:
                detail = log.read_text(errors='replace')
                if '--mount-namespace: [Errno 1] unshare' in detail:
                    pytest.skip('Linux user namespaces not permitted')
                pytest.fail(f'{error}: {detail[-3000:]}')
            namespaces.add(os.readlink(f'/proc/{job.pid}/ns/mnt'))
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
                peer.connect(str(endpoint.resolve()))
                assert struct.unpack('3i', peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[0] == job.pid
            assert state['retained_mutations'] == 1
            assert '/mnt/fixture.brcached --file /mnt/poc/input' in (output / 'binradar.log').read_text()
        assert len(namespaces) == 3
        assert not (residents[0][1] / 'binradar.br').samefile(residents[1][1] / 'binradar.br')
        for job, output, log in residents:
            replay.shutdown(output / 'replay.sock')
            assert supervisor.wait(job, timeout=10) == 0, log.read_text(errors='replace')[-1000:]
            assert not os.path.lexists(output / 'replay.sock')
            # The bounded tracer diagnostic writer flushes on shutdown, not Ready.
            stderr = (output / 'binradar-tracer-stderr.log').read_text(errors='replace')
            stack = re.search(r'start_stack\s+(0x[0-9a-f]+)', stderr)
            trace = (output / 'binradar-tracer-msg.log').read_text(errors='replace')
            digest = re.search(r'\[plan-content-digest ([0-9a-f]{128})\]', trace)
            assert stack and digest, stderr[-1000:]
            layouts.append((stack[1], digest[1]))
        assert layouts[0] == layouts[1]
    assert os.readlink('/proc/self/ns/mnt') == parent_ns
    assert os.path.samestat(host_mount, Path('/mnt').stat())


def test_real_observation_plan_survives_prepare_evaluate_replay_and_publication(tmp_path, monkeypatch):
    """Benign local ELF and actual captures, not a fabricated runtime observation."""
    from contextlib import closing
    from copy import deepcopy
    from binradar import observation_plan
    from taosc_llm import evaluation, execution, publication, replay
    from taosc_llm.context import prepare_context
    from taosc_llm.dataset import canonical
    from taosc_llm.preparation import prepare_dataset
    from taosc_llm.family import parse_candidate
    from taosc_llm.presentation import sample_cases
    from taosc_llm.cases import case_records
    require_native_tools()
    # Runtime evidence is real; static analysis deliberately uses the existing
    # genuine-unavailable path instead of depending on an installed REA provider.
    rea = str(tmp_path / 'not-installed' / 'rea')
    prepared = prepare_fixture(tmp_path / 'caller', rea=rea)
    work = prepared['workdir']
    location = int((work / 'patch-location').read_text(), 16)
    plan = {'schema_version': 1, 'analysis_status': 'ok',
            'artifact_orig_sha256': hashlib.sha256((work / 'fixture.orig').read_bytes()).hexdigest(),
            'patch_location': hex(location), 'alloc_hooks': [],
            'slots': [{'id': 0, 'kind': 'reg', 'root': {'kind': 'reg', 'reg': 'rax'},
                       'width': 8, 'signed': True, 'offsets': [], 'label': 'route input'}]}
    (work / 'observation-plan.json').write_bytes(canonical(plan))
    # Concrete generation is original-only. Rebuild the neutral capture runtime
    # and its manifest/sidecar through the actual runtime-generation entrypoint,
    # retaining minimizer outcomes from the unchanged original invocation.
    binradar_setup._generate_binradar(prepared['config'].parent, work)
    dataset = prepare_dataset(prepared['config'], work, prepared['concrete_run'], None,
                              output=tmp_path / 'observed-dataset', rea=rea)
    assert all(record['availability'] == 'unavailable' for record in dataset.manifest['analysis'])
    binding = observation_plan.load_observation_binding(work)
    assert dataset.observation_binding() == binding
    assert binding['count'] == 1 and binding['plan_sha256'] != '0' * 64
    assert dataset.artifact('observation-plan.json').read_bytes() == canonical(plan)
    predicate = 'valid(o0) && o0 <= 0'
    launches = []
    run = execution.PrivateQemuRunner._test_with_capture

    def observe(self, binary, *args, **kwargs):
        if kwargs['capture_cached']:
            launches.append((Path(binary), Path(binary).stat()))
        return run(self, binary, *args, **kwargs)

    with monkeypatch.context() as patcher, closing(evaluation._EvaluationSession()) as session:
        patcher.setattr(execution.PrivateQemuRunner, '_test_with_capture', observe)
        with session.validation(dataset) as view:
            result = evaluation.evaluate_dataset(view, predicate, cache_dir=tmp_path / 'cache')
        assert len(launches) >= 2
        binary, identity = launches[0]
        assert not binary.samefile(dataset.artifact('fixture.brcached'))
        assert all(path == binary and os.path.samestat(identity, info) for path, info in launches)
    assert not binary.parent.exists()
    assert result['observation'] == binding
    assert result['admission']['status'] == 'eligible'
    for case in result['cases']:
        states = evaluation._snapshots(dataset, case['capture'])
        assert states and all(state.observation_status == (0,) for state in states)
        assert all(state.observation_values[0] == state.registers[0] for state in states)
        assert case['capture']['observation'] == binding
    record = publication.publish_candidate(dataset, predicate, evaluation=result)
    assert record['observation'] == binding and record['schema_version'] == 3
    assert record['runtime_sidecar'] == dataset.manifest['artifacts']['fixture.brcached.brobs.json']
    assert record['observation_plan'] == dataset.manifest['artifacts']['observation-plan.json']
    context = prepare_context(dataset, run_dir=tmp_path / 'context')
    projected, = context.projection['observation_slots']
    assert projected['id'] == 0 and projected['width'] == 8 and projected['signed'] is True
    assert 'root' not in projected and 'offsets' not in projected
    examples = sample_cases(dataset, case_records(dataset, result), predicate=predicate)
    assert any(example.get('observations') for group in examples.values() for example in group)

    # Exercise the replay capture-admission seam over actual candidate bytes.
    # This is not a claim that a resident mutation campaign was executed.
    manifest = deepcopy(dataset.manifest)
    run = tmp_path / 'synthetic-replay-admission'
    (run / 'replay').mkdir(parents=True)
    manifest['sources']['binradar_run'] = str(run)
    manifest.pop('dataset_id')
    manifest['dataset_id'] = hashlib.sha256(canonical(manifest)).hexdigest()
    (dataset.root / 'manifest.json').write_bytes(canonical(manifest))
    replay_dataset = load_dataset(dataset.root)
    candidate = parse_candidate(dataset.patch_format, predicate, observation_count=1)
    actual = next(case['capture'] for case in result['cases']
                  if case['capture']['descriptor'] == candidate.descriptor)
    assert actual['outcome']['outcome'] == 'normal'
    payload = read_capture_bytes(Path(actual['path']))
    state = run / 'replay' / 'actual.brch'
    state.write_bytes(payload)
    identity = {'mutation': 1, 'path': str(state), 'sha256': hashlib.sha256(payload).hexdigest(),
                'descriptor': actual['descriptor'], 'patch_id': 0,
                'reuse': 'exact-descriptor', 'observation': binding, 'finding_stopped': False}
    row = {'mutation': 1, 'patch': 1, 'source': 'cache', 'outcome': 'normal',
           'reason': None, 'capture': identity}
    with replay_dataset.validation() as validated:
        admitted = replay._capture(validated, row, candidate)
        assert admitted['observation'] == binding
        assert evaluation._snapshots(validated, admitted)[0].observation_status == (0,)
        wrong = deepcopy(row)
        wrong['capture']['observation']['plan_sha256'] = 'f' * 64
        with pytest.raises(replay.ReplayError, match='observation plan identity'):
            replay._capture(validated, wrong, candidate)

    # Full SHA identity must be checked even if record count and CRC still match.
    changed = deepcopy(result)
    changed['dataset_id'] = replay_dataset.dataset_id
    changed['observation']['plan_sha256'] = 'f' * 64
    with pytest.raises(ValueError, match='evaluation identity'):
        publication.publish_candidate(replay_dataset, predicate, evaluation=changed)
    with pytest.raises(ValueError):
        evaluation.evaluate_dataset(replay_dataset, '1 || o1', execute=False,
                                    cache_dir=tmp_path / 'bad-slot')
