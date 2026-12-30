"""Real benign native warm/capture through the Stage D command surface."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from binradar import concrete_stream as concrete
from binradar import gpe_generation as generation_api
from binradar.binradar_taosc_predicates import empty_runtime_observation
from binradar.general_patch import Plan, render_plan
from binradar.gpe_capture import Binding, encode_binding, encode_manifest, plan_digest
from binradar.gpe_evaluation import NATIVE_POLICY
from binradar.observation_plan import prepare_observation_plan
from taosc_llm.incremental.__main__ import main
from taosc_llm.incremental.store import EvidencePool

ROOT = Path(__file__).resolve().parents[3]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def row(index, payload):
    normal = index != 0
    return (f'[testcase] [original-result] [id {index}] [file {index}_input] '
            f'[input-sha256 {sha(payload)}] [version 4] [exit {"ok" if normal else "crash"}] '
            '[patch-loc 1000] [func-entry 1000] [patch-hit 1] [func-hit 1] '
            f'[fault-addr {0 if normal else 0x1234:x}] '
            '[tracer-fault-valid false] [tracer-fault-source unavailable] '
            '[tracer-fault-addr 0] [tracer-fault-image none] [tracer-fault-image-offset 0] '
            '[memcheck-policy unavailable] [patch-func-candidates [1000:1]] [stacktrace []] '
            '[concrete-oracle qasan-main-v2] '
            f'[concrete-fault-valid {str(not normal).lower()}] '
            f'[raw-fault-addr {0 if normal else 0x1234:x}] '
            f'[concrete-fault-source {"unavailable" if normal else "native"}] [time 1]\n').encode()


@pytest.fixture
def native_world(tmp_path):
    if not shutil.which('cc'):
        pytest.skip('host C compiler required for benign warm integration')
    run = tmp_path / 'concrete'
    run.mkdir()
    (run / 'minimized').mkdir()
    identity = {'schema_version': 1, 'kind': 'original-only-minimizer', 'binary': 'benign',
                'original_sha256': sha(b'controlled original evidence fixture'), 'invocation': ['@@'],
                'patch_location': '0x1000', 'poc': {'path': 'poc', 'sha256': sha(b'!')}}
    (run / 'original-identity.json').write_text(json.dumps(identity))
    (run / 'minimizer.sbsv').write_bytes(concrete.HEADER)
    writer = concrete.ConcreteWriter(run, identity, started_at=1)
    directory = tmp_path / 'generation'
    directory.mkdir()
    plan = Plan()
    binding = Binding(plan, 0x1000, 0, plan_digest(plan), '0' * 64, '1' * 64)
    (directory / 'br_general_plan.inc').write_text(
        render_plan('if (false) goto error_handling;', plan) +
        '#define GPE_EXECUTION_SHA256 "' + '1' * 64 + '"\n')
    prepare_observation_plan(directory, directory / 'benign.orig', 0x1000)
    source = directory / 'benign.c'
    source.write_text('''#define TAOSC_DEST 0
#include "br_general_patch.c"
int main(int argc, char **argv, char **envp) {
    init(argc, (const char *const *)argv, envp);
    if (argc != 2) return 90;
    int fd = open(argv[1], O_RDONLY, 0);
    unsigned char mode;
    if (fd < 0 || read(fd, &mode, 1) != 1) return 91;
    close(fd);
    struct STATE state = {.rip = 0x1000, .rax = mode == '!' ? 0 : mode};
    dest(&state);
    if (mode == '!') __builtin_trap(); /* controlled signal, not a vulnerability */
    return 17;
}
''')
    artifact = directory / 'benign.brgpatched'
    built = subprocess.run(['cc', '-std=gnu11', '-O2', '-DGPE_BRGC', '-DGPE_SELECTABLE',
        '-I' + str(directory), '-I' + str(ROOT / 'resources/patches'),
        '-I' + str(ROOT / 'utils/e9patch/examples'), str(source), '-o', str(artifact)],
        capture_output=True, timeout=20)
    assert built.returncode == 0, built.stderr
    runtime = directory / 'gpe-runtime.brgm'
    runtime.write_bytes(encode_manifest(binding))
    manifest = {'schema_version': 1, 'gpe_version': 1, 'brgc_version': 1, 'selector_version': 1,
                'execution_sha256': binding.execution_sha256, 'brgc_binding': encode_binding(binding).hex(),
                'runtime_manifest': runtime.name, 'run': generation_api._run_binding(run)[0],
                'destination': 0, 'site': {'address': 0x1000}, 'plan': generation_api._plan_fields(plan),
                'observation': empty_runtime_observation(),
                'providers': {'allocator': None, 'quarantine_bytes': 0}, 'policy': NATIVE_POLICY,
                'artifact': artifact.name, 'files': {artifact.name: sha(artifact.read_bytes()),
                                                   runtime.name: sha(runtime.read_bytes())}, 'verified': False}
    manifest['generation_id'] = generation_api._digest(manifest)
    (directory / 'generation.json').write_text(json.dumps(manifest))
    def commit(index, payload):
        (run / 'minimized' / f'{index}_input').write_bytes(payload)
        data = row(index, payload)
        with (run / 'minimizer.sbsv').open('ab') as stream:
            stream.write(data)
        writer.append(data)
        writer.commit(sha(payload))
        writer.publish()
    try:
        yield directory, run, writer, commit
    finally:
        writer.close('cancelled')


def test_cli_warms_live_prefix_seals_and_reuses_delta(native_world, tmp_path, capsys):
    generation, run, writer, commit = native_world
    pool = tmp_path / 'pool'
    cache = tmp_path / 'candidate-cache'
    common = ['--generation', str(generation), '--concrete-run', str(run), '--pool', str(pool)]
    commit(0, b'!')
    commit(1, b'A')
    main(['warm', *common, '--workers', '2', '--case-timeout', '2', '--normal-exit', '17', '--seal'])
    first = json.loads(capsys.readouterr().out)
    assert first['states'] == {'usable': 2}
    assert first['collection_closed'] is False and first['verified'] is False
    first_epoch = first['epoch_id']
    main(['evaluate', *common, '--epoch', first_epoch, '--statement', 'if (false) goto error_handling;',
          '--cache', str(cache), '--offline'])
    original = json.loads(capsys.readouterr().out)
    assert original['report']['summary']['admitted'] == 2
    assert original['report']['summary']['fail'] == 1
    assert original['report']['summary']['pass'] == 1
    assert original['cache']['executed_cases'] == 0
    commit(2, b'B')
    main(['warm', *common, '--workers', '2', '--case-timeout', '2', '--normal-exit', '17', '--seal'])
    expanded = json.loads(capsys.readouterr().out)
    assert expanded['states'] == {'usable': 3} and expanded['epoch_id'] != first_epoch
    main(['evaluate', *common, '--epoch', expanded['epoch_id'], '--statement', 'if (false) goto error_handling;',
          '--cache', str(cache), '--offline'])
    newer = json.loads(capsys.readouterr().out)
    assert newer['cache']['case_cache_hits'] == 2 and newer['cache']['case_evaluations'] == 1
    assert newer['report']['summary']['admitted'] == 3
    main(['inspect', *common, '--epoch', first_epoch])
    assert len(json.loads(capsys.readouterr().out)['system_ids']) == 2
    main(['verify', *common])
    audit = json.loads(capsys.readouterr().out)
    assert audit['errors'] == [] and audit['verified'] is False
    # A failed explicit audit must not look successful to a shell caller.
    import sqlite3
    with sqlite3.connect(pool / 'pool.sqlite3') as database:
        database.execute('UPDATE observations SET capture=substr(capture,1,length(capture)-1)')
    with pytest.raises(SystemExit) as failed:
        main(['verify', *common])
    assert failed.value.code == 1
    audit = json.loads(capsys.readouterr().out)
    assert audit['ok'] is False and audit['errors']


def test_overwrite_protects_current_run_before_first_pool_creation(native_world, capsys):
    generation, run, _, commit = native_world
    commit(0, b'!')
    picked = run / 'minimized' / '0_input'
    for output in (run, run / 'minimized'):
        with pytest.raises(SystemExit) as refused:
            main(['warm', '--generation', str(generation), '--concrete-run', str(run),
                  '--pool', str(output), '--overwrite'])
        assert refused.value.code == 2 and 'overlaps' in capsys.readouterr().err
        assert picked.read_bytes() == b'!'
        assert not (output / 'pool.sqlite3').exists()


def test_cli_scope_can_be_read_while_pool_writer_is_open(native_world, tmp_path, capsys):
    generation, run, writer, commit = native_world
    commit(0, b'!')
    loaded = generation_api.load_generation(generation, run)
    root = tmp_path / 'pool'
    with EvidencePool(root, loaded, create=True):
        main(['inspect', '--generation', str(generation), '--concrete-run', str(run), '--pool', str(root)])
        output = json.loads(capsys.readouterr().out)
        assert output['generation_id'] == loaded.generation_id
        assert output['states'] == {} and output['verified'] is False
