"""Harmless installed-tool fixtures exercise stage operations, not repair QA."""
import hashlib
import os

import pytest

from taosc_llm.taosc import TaoscError, stage


_HELPERS = r'''
set -euo pipefail
save_exit_code_qasan() {
  printf 'qasan:%s:%s\n' "$1" "$2" >> "$wd/events"
  case "${MODE:-}" in
    refresh-error) return 7;;
    refresh-timeout) sleep 60;;
  esac
  exit_code=${REFRESH_STATUS:-139}
  printf 'QEMU-AddressSanitizer:DEADLYSIGNAL\n'
  printf '    #0 0x%s in fixture %s\n' "${REFRESH_FAULT:-10}" "$binary"
  printf 'previously allocated\n    #0 0x20 in __libqasan_malloc\n'
  printf '    #1 0x30 in fixture %s\n' "$binary"
  printf 'SUMMARY: QEMU-AddressSanitizer: heap-buffer-overflow\n'
}
trace_crash_qasan() {
  grep -F "$1" | head -n1 | sed -n 's/^    \(#0 0x[0-9a-f]*\).*/\1/p'
}
measure_stack_size() {
  printf 'measure:%s:%s\n' "$binary" "$patch_loc" >> "$wd/events"
  case "${MODE:-}" in
    stack-error) return 9;;
    stack-missing) return 0;;
    stack-timeout) sleep 60;;
    stack-symlink) ln -s "$wd/args" "$wd/stack-size"; return;;
  esac
  printf '%s\n' "${STACK_SIZE:-32}" > "$wd/stack-size"
}
'''
_ALLOCATOR_HELPERS = r'''
trace_alloc() {
  printf 'allocator:%s\n' "$binary" >> "$wd/events"
  # Prove that the adapter refreshed, rather than relabeling, init's log.
  grep -F "$binary" "$wd/trace/qasan.log" >/dev/null
  case "${MODE:-}" in
    allocator-error) return 8;;
    allocator-missing) return 0;;
    allocator-partial) echo '0 20' > "$wd/trace/malloc.calls"; return;;
    allocator-malformed) echo '64 20' > "$wd/trace/malloc.calls";;
    *) printf '0 20\n1 25\n' > "$wd/trace/malloc.calls";;
  esac
  echo 30 > "$wd/trace/malloc.returns"
}
'''
_GUARD = r'''#!/bin/bash
set -euo pipefail
timeout=$1
wd=$2
prefix="$(dirname "$(dirname "$(realpath "$0")")")"
. "$prefix/libexec/taosc/helpers"
printf 'guard:%s:%s\n' "$#" "$timeout" >> "$wd/events"
test "$(< "$wd/destinations")" = "$(< "$wd/patch-destination")"
case "$(< "$wd/patch-format")" in
  'Single CWE-805')
    bin="$wd/fixture"
    binary="$bin.orig"
    . "$prefix/libexec/taosc/cwe805/helpers"
    trace_alloc;;
  Single*) ;;
  *) echo 'guard must never synthesize ERM' >&2; exit 12;;
esac
case "${MODE:-}" in
  missing) exit 0;;
  error) echo 'upstream failure' >&2; exit 7;;
  timeout) sleep 60;;
  trap-timeout)
    trap '' TERM
    setsid bash -c 'trap "" TERM; echo $$ > "$1/child.pid"; while :; do sleep 1; done' child "$wd" &
    wait;;
  diagnostic) head -c 100000 /dev/zero; exit 0;;
esac
printf fixed > "$wd/fixture.patched"
chmod +x "$wd/fixture.patched"
if test "${MODE:-}" = partial; then exit 1; fi
printf selectable > "$wd/fixture.brpatched"
chmod +x "$wd/fixture.brpatched"
printf '{}' > "$wd/fixture.brpatched.json"
case "${MODE:-}" in
  json) printf broken > "$wd/fixture.brpatched.json";;
  symlink) rm "$wd/fixture.brpatched.json"; ln -s "$wd/args" "$wd/fixture.brpatched.json";;
  mutate-original) printf altered > "$wd/fixture.orig";;
  wrong-selection) echo 99 > "$wd/patch-destination";;
  reject) exit 1;;
esac
'''


@pytest.fixture
def installed(tmp_path):
    prefix = tmp_path / 'installation'
    (prefix / 'bin').mkdir(parents=True)
    (prefix / 'libexec/taosc/cwe805').mkdir(parents=True)
    guard = prefix / 'bin/taosc-guard'
    guard.write_text(_GUARD)
    guard.chmod(0o755)
    (prefix / 'libexec/taosc/helpers').write_text(_HELPERS)
    (prefix / 'libexec/taosc/cwe805/helpers').write_text(_ALLOCATOR_HELPERS)
    work = tmp_path / 'private'
    (work / 'input/poc').mkdir(parents=True)
    (work / 'trace').mkdir()
    for name, text in {'args': 'fixture @@\n', 'poc': 'sample\n',
                       'weakness': 'CWE-805\n', 'patch-location': '10\n',
                       'destinations': '20\n30\n', 'patch-format': 'ERM generic\n',
                       'trace/crash.address': '10\n', 'trace/crash.calls': '40\n',
                       'trace/qasan.log': 'original external /external/fixture\n'}.items():
        (work / name).write_text(text)
    (work / 'input/poc/sample').write_bytes(b'harmless data')
    (work / 'fixture.orig').write_bytes(b'frozen executable fixture')
    (work / 'fixture.orig').chmod(0o755)
    environment = {'PATH': os.defpath, 'TAOSC_GUARD': str(guard)}
    return work, environment, prefix


def invoke(installed, format_text='Single CWE-617', timeout=3, **environment):
    work, settings, _ = installed
    return stage(work, format_text, '0x10', '0', timeout, {**settings, **environment})


@pytest.mark.parametrize('format_text', ['Single CWE-617', 'Single CWE-369', 'Single CWE-823'])
@pytest.mark.parametrize('status', [0, 1])
def test_single_executes_guard_with_two_arguments_and_real_complete_outputs(installed, format_text, status):
    work, _, _ = installed
    result = invoke(installed, format_text, MODE='reject' if status else '')
    assert result['kind'] == 'upstream-taosc-stage'
    assert result['status'] == 'built' and result['guard_status'] == status
    assert result['verified'] is False
    assert result['patch_format'] == format_text
    assert result['patch_location'] == '0x10' and result['patch_destination'] == '0x0'
    assert result['original_sha256'] == hashlib.sha256(b'frozen executable fixture').hexdigest()
    assert (work / 'events').read_text() == 'guard:2:3\n'
    assert (work / 'destinations').read_text() == '0\n'
    assert set(result['artifacts']) == {'fixture.patched', 'fixture.brpatched', 'fixture.brpatched.json'}
    for name, record in result['artifacts'].items():
        data = (work / name).read_bytes()
        assert record == {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}
    assert not (work / 'fixture.patched.json').exists()
    assert not any((work / name).exists() for name in
                   ('patch-stage.json', 'poc-exit-code', 'source-binary', 'original-sha256', 'patch-candidates'))
    assert not list(work.glob('.upstream-stage-*'))


@pytest.mark.parametrize('stack', ['0', '32', '1048576'])
def test_generic_erm_only_calls_installed_stack_measurement(installed, stack):
    work, _, _ = installed
    result = invoke(installed, 'ERM generic', STACK_SIZE=stack)
    assert result['status'] == 'prepared' and 'guard_status' not in result
    assert set(result['artifacts']) == {'stack-size'}
    assert (work / 'stack-size').read_text() == stack + '\n'
    assert (work / 'events').read_text() == f'measure:{work}/fixture.orig:0x10\n'
    assert not (work / 'fixture.patched').exists()


def test_cwe805_refreshes_private_qasan_before_real_allocator_and_stack_helpers(installed):
    work, _, _ = installed
    result = invoke(installed, 'ERM CWE-805')
    events = (work / 'events').read_text().splitlines()
    assert events == [f'qasan:{work}/input/poc/sample:{work}/fixture.orig',
                      f'allocator:{work}/fixture.orig', f'measure:{work}/fixture.orig:0x10']
    assert '/external/fixture' not in (work / 'trace/qasan.log').read_text()
    assert set(result['artifacts']) == {'stack-size', 'trace/qasan.log',
                                        'trace/malloc.calls', 'trace/malloc.returns'}
    assert (work / 'trace/crash.address').read_text() == '10\n'
    assert not (work / 'poc-exit-code').exists()


def test_single805_uses_guard_after_qasan_refresh_without_stack_synthesis(installed):
    work, _, _ = installed
    result = invoke(installed, 'Single CWE-805')
    assert result['status'] == 'built' and result['guard_status'] == 0
    assert 'trace/malloc.calls' in result['artifacts']
    assert not (work / 'stack-size').exists()
    assert 'measure:' not in (work / 'events').read_text()


@pytest.mark.parametrize(('mode', 'message'), [
    ('missing', 'fixture.patched'), ('partial', 'fixture.brpatched'),
    ('error', r'failed \(7\): upstream failure'), ('json', 'invalid E9 JSON'),
    ('symlink', 'regular stage file'), ('diagnostic', 'diagnostic output exceeded'),
    ('mutate-original', 'changed the frozen original'), ('wrong-selection', 'changed selected'),
])
def test_single_operational_failures_are_not_rejections(installed, mode, message):
    with pytest.raises(TaoscError, match=message):
        invoke(installed, MODE=mode)


@pytest.mark.parametrize(('mode', 'message'), [
    ('stack-error', r'failed \(9\)'), ('stack-missing', 'stack-size'),
    ('stack-symlink', 'regular stage file'), ('allocator-error', r'failed \(8\)'),
    ('allocator-missing', 'complete allocator trace'),
    ('allocator-partial', 'incomplete allocator trace'),
    ('allocator-malformed', '64-bit trace mask'), ('refresh-error', r'failed \(7\)'),
])
def test_erm_missing_partial_and_helper_errors_are_operational(installed, mode, message):
    with pytest.raises(TaoscError, match=message):
        invoke(installed, 'ERM CWE-805', MODE=mode)


@pytest.mark.parametrize('stack', ['-1', '+1', '0x20', '1.0', '1048577', 'not known'])
def test_stack_measurement_never_invents_zero(installed, stack):
    with pytest.raises(TaoscError, match='stack-size must be decimal'):
        invoke(installed, 'ERM generic', STACK_SIZE=stack)


@pytest.mark.parametrize(('status', 'fault'), [('134', '10'), ('124', '10'), ('139', '11')])
def test_refreshed_poc_requires_same_real_signal_and_fault(installed, status, fault):
    work, _, _ = installed
    with pytest.raises(TaoscError, match='signal/fault disagrees'):
        invoke(installed, 'ERM CWE-805', REFRESH_STATUS=status, REFRESH_FAULT=fault)
    assert 'allocator:' not in (work / 'events').read_text()


@pytest.mark.parametrize(('format_text', 'mode'), [
    ('Single CWE-617', 'timeout'), ('Single CWE-617', 'trap-timeout'),
    ('ERM generic', 'stack-timeout'), ('ERM CWE-805', 'refresh-timeout'),
])
def test_owned_timeouts_drain_even_term_traps_and_detached_descendants(installed, format_text, mode):
    work, _, _ = installed
    with pytest.raises(TaoscError, match='exceeded its timeout'):
        invoke(installed, format_text, timeout=0.5, MODE=mode)
    marker = work / 'child.pid'
    if marker.exists():
        pid = int(marker.read_text())
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    assert not list(work.glob('.upstream-stage-*'))


def test_canonical_guard_symlink_uses_matching_installed_helpers(installed, tmp_path):
    _, environment, prefix = installed
    shim = tmp_path / 'shim'
    shim.symlink_to(prefix / 'bin/taosc-guard')
    environment['TAOSC_GUARD'] = str(shim)
    assert invoke(installed)['guard_status'] == 0


@pytest.mark.parametrize('missing', ['bin/taosc-guard', 'libexec/taosc/helpers', 'libexec/taosc/cwe805/helpers'])
def test_matching_installation_prerequisites_are_required(installed, missing):
    _, _, prefix = installed
    (prefix / missing).unlink()
    with pytest.raises(TaoscError, match='unavailable|regular stage file'):
        invoke(installed, 'ERM CWE-805')


@pytest.mark.parametrize('name', ['stack-size', 'fixture.patched', 'trace/malloc.calls'])
def test_stale_outputs_cannot_mask_failed_stages(installed, name):
    work, _, _ = installed
    (work / name).write_text('stale')
    with pytest.raises(TaoscError, match='fresh output'):
        invoke(installed, 'ERM CWE-805')


@pytest.mark.parametrize('format_text', ['ERM CWE-823', 'Single CWE-119', 'unknown'])
def test_only_supported_family_stages_are_admitted(installed, format_text):
    with pytest.raises(TaoscError, match='unsupported upstream stage format'):
        invoke(installed, format_text)


@pytest.mark.parametrize('timeout', [0, -1, float('nan'), float('inf'), True])
def test_timeout_must_be_finite_and_positive(installed, timeout):
    with pytest.raises(TaoscError, match='finite and positive'):
        invoke(installed, timeout=timeout)
