"""H32: matched paired GPE execution, shared sealed epochs, and LLM slot gating."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from binradar import concrete_stream as concrete, gpe_generation as gpe
from taosc_llm.incremental.coordinator import EpochPolicy
from taosc_llm.incremental.journal import Limits
from taosc_llm.incremental.paired import FORMAT, run_paired

PROGRAM_C = r"""
#include <stdio.h>
#include <stdlib.h>

extern int check_val(int v);
__asm__(
".text\n"
".globl check_val\n.type check_val,@function\n"
"check_val:\n"
"mov %edi, %eax\n"
".globl check_site\ncheck_site:\n"
"add $0, %eax\n"
"cmp $66, %eax\n"
"je trigger_abort\n"
"xor %eax, %eax\n"
"ret\n"
"trigger_abort:\n"
"call abort@PLT\n"
".globl safe_exit\n.type safe_exit,@function\n"
"safe_exit:\n"
"xor %eax, %eax\n"
"ret\n"
".size check_val,.-check_val\n"
);

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 3;
    int c = fgetc(f);
    fclose(f);
    if (c == EOF) return 4;
    return check_val(c);
}
"""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture(scope="module")
def paired_fixture(tmp_path_factory):
    if shutil.which("cc") is None:
        pytest.skip("host C compiler required")
    try:
        from binradar import paths
        paths.e9compile()
        paths.e9tool()
    except Exception as exc:
        pytest.skip(f"E9 tools unavailable: {exc}")

    base = tmp_path_factory.mktemp("gpe-paired-fixture")
    src_c = base / "prog.c"
    src_c.write_text(PROGRAM_C)
    source = base / "init"
    source.mkdir()
    orig = source / "prog.orig"
    subprocess.run(["cc", "-O0", "-no-pie", "-fno-builtin", str(src_c), "-o", str(orig)],
                   check=True, capture_output=True)
    nm = subprocess.run(["nm", str(orig)], check=True, capture_output=True, text=True).stdout
    syms = {parts[2]: int(parts[0], 16) for line in nm.splitlines() if len(parts := line.split()) == 3}
    site, dest = syms["check_site"], syms["safe_exit"]

    (source / "input/poc").mkdir(parents=True)
    poc = source / "input/poc/crash.bin"
    poc.write_bytes(b"B")
    (source / "patch-location").write_text(f"{hex(site)}\n")
    (source / "destinations").write_text(f"{hex(dest)}\n")
    (source / "generate-concrete.env").write_text(
        'BINARY="prog"\nTEST_CMD="@@"\nPOC_INPUT="input/poc/crash.bin"\n'
        'POC_DIR="input/poc"\n' f'PATCH_LOC="{hex(site)}"\n'
    )
    run = base / "concrete"
    run.mkdir()
    (run / "minimized").mkdir()
    identity = {
        "schema_version": 1,
        "kind": "original-only-minimizer",
        "original_sha256": _sha(orig.read_bytes()),
        "binary": "prog",
        "invocation": ["@@"],
        "patch_location": hex(site),
        "poc": {"path": "input/poc/crash.bin", "sha256": _sha(b"B")},
    }
    (run / "original-identity.json").write_text(json.dumps(identity))
    manifest = run / "minimizer.sbsv"
    manifest.write_bytes(concrete.HEADER)
    writer = concrete.ConcreteWriter(run, identity, execution={}, started_at=1.0)
    for idx, (name, payload, exit_kind) in enumerate([("poc.bin", b"B", "crash"), ("good.bin", b"G", "ok")]):
        p = run / "minimized" / name
        p.write_bytes(payload)
        row = (
            f"[testcase] [original-result] [id {idx}] [file {name}] "
            f"[input-sha256 {_sha(payload)}] [version 4] [exit {exit_kind}] "
            f"[patch-loc {hex(site)}] [func-entry {hex(site)}] [patch-hit 1] [func-hit 1] "
            f"[fault-addr {hex(site) if exit_kind == 'crash' else '0x0'}] "
            f"[tracer-fault-valid false] [tracer-fault-source unavailable] [tracer-fault-addr 0x0] "
            f"[tracer-fault-image none] [tracer-fault-image-offset 0x0] [memcheck-policy coverage-v9] "
            f"[patch-func-candidates []] [stacktrace []] "
            f"[concrete-oracle qasan-main-v2] [concrete-fault-valid {'true' if exit_kind == 'crash' else 'false'}] "
            f"[raw-fault-addr {hex(site) if exit_kind == 'crash' else '0x0'}] "
            f"[concrete-fault-source {'native' if exit_kind == 'crash' else 'unavailable'}] [time 1]\n"
        ).encode("utf-8")
        with manifest.open("ab") as s:
            s.write(row)
        writer.append(row)
        writer.commit(_sha(payload))
    done_row = b"[minimizer] [done]\n"
    with manifest.open("ab") as s:
        s.write(done_row)
    writer.append(done_row)
    writer.close("done")

    gen_dir = base / "generation"
    generation = gpe.build_generation(source, run, gen_dir, destination=dest)
    return {"source": source, "concrete_run": run, "gen_dir": gen_dir, "generation": generation}


@pytest.mark.parametrize('shared', [False, True])
def test_paired_gpe_shares_sealed_epoch_with_manual_arm_while_provider_slot_is_held(
        paired_fixture, tmp_path, monkeypatch, shared):
    from types import SimpleNamespace
    from taosc_llm.incremental.producers import Preparation
    from test_incremental_policy import _shared_preparation

    monkeypatch.setenv('TAOSC_GUARD', str(tmp_path / 'absent-helper'))
    inputs = {'generation': paired_fixture['gen_dir'], 'concrete_run': paired_fixture['concrete_run']}
    builds = []
    if shared:
        prepared = _shared_preparation(SimpleNamespace(root=tmp_path,
            run=paired_fixture['concrete_run'], generation=paired_fixture['generation']))
        value = prepared.load()
        destination = paired_fixture['generation'].destination
        (prepared.path('workdir', value) / 'destinations').write_text(f'{hex(destination)}\n')
        value['actions'] = [destination]
        prepared.manifest.write_text(json.dumps(value))
        inputs = {'preparation': prepared.manifest}
        start = Preparation.start
        def build(preparation, name, argv):
            if name != 'build':
                return start(preparation, name, argv)
            assert '--generate-gpe' in argv
            assert '--stack-size' not in argv
            assert not (preparation.workdir / 'stack-size').exists()
            assert argv[argv.index('--observation-plan') + 1] == str(prepared.path('plan', value))
            builds.append(preparation.generation)
            shutil.copytree(paired_fixture['gen_dir'], preparation.generation)
            return SimpleNamespace(poll=lambda: 0)
        monkeypatch.setattr(Preparation, 'start', build)
    slot_dir = tmp_path / "slots"
    slot_dir.mkdir()
    progress = tmp_path / "progress.json"
    out = tmp_path / "paired-out"

    # Manual host evaluation must finish without acquiring provider capacity.
    slot0 = os.open(slot_dir / "slot-0", os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(slot0, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        record = run_paired(
            out,
            **inputs,
            system_only=True,
            limits=Limits(end=120, collect=30, search=90, drain=10, cleanup=10, max_evaluations=32),
            policy=EpochPolicy(first_cases=1, first_wait=1, drained_wait=1),
            workers=2,
            llm_mode="manual",
            llm_statement="if (rax == 66) goto error_handling;",
            llm_timeout=60.0,
            progress_file=progress,
            llm_slots=1,
            llm_slot_dir=slot_dir,
        )
    finally:
        os.close(slot0)

    assert record["format"] == FORMAT
    assert record["verified"] is False
    assert record["verification"] == "not_run"
    assert record["binradar_verification"] == "not_run"
    assert record["matched"] is True
    assert len(builds) == int(shared)
    assert not (paired_fixture['source'] / 'stack-size').exists()
    allocation = record["budget"]["allocation"]
    assert allocation["post_reconcile_reserve"] == 55
    assert allocation["first_arm_factor"] == 0.5
    assert allocation["first_arm_limits"] == {
        "end": 120, "collect": 15, "search": 45, "drain": 10, "cleanup": 10, "max_evaluations": 32,
    }
    assert allocation["first_arm_work_until"] == 55
    assert allocation["second_arm_work_until"] == 110
    assert record["generation_id"] == paired_fixture["generation"].generation_id
    assert record["final_epoch"] is not None
    assert record["llm_slot_wait_seconds"] == 0
    assert record["arms"]["llm"]["provider_accounting"] == {}
    assert record["arms"]["llm"]["search_policy"]["algorithm"] == "manual-gpe-v1"
    assert 'session_feedback' not in record["arms"]["llm"]
    assert record["arms"]["no-llm"]["reconciled"] is True
    assert record["arms"]["llm"]["reconciled"] is True
    assert record["arms"]["no-llm"]["final_epoch"] == record["arms"]["llm"]["final_epoch"]
    assert record["arms"]["llm"]["status"] == "evaluated"
    assert record["arms"]["llm"]["candidate"]["candidate"]["statement"] == "if (rax == 66) goto error_handling;"
    # Private caches are distinct directories.
    assert (out / "arms/no-llm/result.json").is_file()
    assert (out / "arms/llm/result.json").is_file()
    assert (Path(record["arm_paths"]["llm"]) / "cache").is_dir()
    assert record["concrete_run"] == str(paired_fixture["concrete_run"])
    assert record["arms"]["llm"]["concrete_run"] == record["concrete_run"]
    assert (out / "paired-result.json").is_file()
    assert record["resource_usage"]["output_disk_bytes"] > 0
    assert json.loads(progress.read_text())["phase"] == "DONE"


def test_coordinate_paired_cli_help():
    res = subprocess.run(
        [sys.executable, "-m", "taosc_llm.incremental", "coordinate-paired", "--help"],
        capture_output=True, text=True, timeout=10,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
    )
    assert res.returncode == 0
    assert "--llm-slots" in res.stdout and "--subject-timeout" in res.stdout
