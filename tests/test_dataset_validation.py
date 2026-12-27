"""Request-local authentication boundaries; inert prepared inputs only."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
import hashlib
import os
import threading
import zlib

import pytest

from binradar import binradar_capture as capture_storage
from taosc_llm import analysis, dataset as storage
from taosc_llm.dataset import canonical, load_dataset, sha256
from taosc_llm.preparation import prepare_dataset
from test_preparation import mutation_inputs, preparation_inputs


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    monkeypatch.delenv("TAOSC_LLM_REA", raising=False)
    monkeypatch.setattr(analysis.shutil, "which", lambda _: None)
    config, work, concrete = preparation_inputs(tmp_path)
    mutation = mutation_inputs(tmp_path, work)
    return prepare_dataset(config, work, concrete, mutation, output=tmp_path / "dataset")


@pytest.mark.parametrize("field,value", [
    ("location", 0), ("location", False), ("location", True),
    ("location", -1), ("location", 2**64), ("location", "1000"),
    ("destination", False), ("destination", True), ("destination", -1),
    ("destination", 2**64), ("destination", "0"), ("destination", None),
])
def test_manifest_rejects_invalid_numeric_patch_addresses(dataset, field, value):
    manifest = deepcopy(dataset.manifest)
    manifest["patch"][field] = value
    manifest.pop("dataset_id")
    manifest["dataset_id"] = hashlib.sha256(canonical(manifest)).hexdigest()
    (dataset.root / "manifest.json").write_bytes(canonical(manifest))
    with pytest.raises(ValueError, match="invalid ELF patch addresses"):
        load_dataset(dataset.root)


def owned_path(dataset, kind):
    if kind == "input":
        return dataset.root / dataset.case("system:0")["input_path"]
    if kind == "analysis":
        return dataset.root / dataset.manifest["analysis"][0]["path"]
    if kind == "cases":
        return dataset.root / dataset.manifest["cases"]["path"]
    capture = dataset.case("function:2")["capture"]
    if kind in ("capture", "sidecar"):
        record = capture if kind == "capture" else capture["sidecar"]
        return dataset.root / record["path"]
    return dataset.artifact("config.env" if kind == "env" else "fixture.brcached")


@pytest.mark.parametrize("kind", ["input", "analysis", "cases", "env", "capture", "sidecar", "artifact"])
def test_strict_verification_detects_same_size_changes_with_restored_mtime(dataset, kind):
    path = owned_path(dataset, kind)
    original = path.read_bytes()
    before = path.stat()
    path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(ValueError, match="hash mismatch"):
        load_dataset(dataset.root, strict_verify=True)
    path.write_bytes(original)
    restored = load_dataset(dataset.root, strict_verify=True)
    assert restored.case("system:0")["domain"] == "system"


@pytest.mark.parametrize('kind', ['input', 'capture', 'sidecar', 'artifact', 'analysis', 'env', 'cases'])
def test_evaluation_session_reuses_inventory_and_reauthenticates_on_reopen(dataset, monkeypatch, kind):
    from contextlib import closing
    from taosc_llm.evaluation import _EvaluationSession

    path = owned_path(dataset, kind)
    original, before = path.read_bytes(), path.stat()
    calls = []
    validate = storage.PreparedDataset._validate_inventory

    def counted(self, **kwargs):
        calls.append(self.dataset_id)
        return validate(self, **kwargs)

    monkeypatch.setattr(storage.PreparedDataset, '_validate_inventory', counted)
    with closing(_EvaluationSession()) as session:
        with session.validation(dataset) as first:
            first.case('function:2')['capture']['branches'].clear()
        with session.validation(dataset) as second:
            assert second.case('function:2')['capture']['branches'] == [0]
            with pytest.raises(ValueError, match='expired'):
                first.cases()
        assert calls == [dataset.dataset_id]
        session.close()
        path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        with pytest.raises(ValueError, match='hash mismatch|invalid-compressed-capture'):
            with session.validation(dataset) as view:
                if kind == "analysis":
                    analysis.analysis_inventory(view)
                else:
                    view.case("system:0" if kind == "input" else "function:2")
        path.write_bytes(original)
        with session.validation(dataset) as restored:
            assert restored.case('system:0')['domain'] == 'system'


def test_evaluation_session_rechecks_aliases_on_dataset_switch(dataset, tmp_path):
    from contextlib import closing
    from taosc_llm.evaluation import _EvaluationSession

    path = owned_path(dataset, 'input')
    with closing(_EvaluationSession()) as session:
        with session.validation(dataset) as view:
            assert view.case('system:0')['input_sha256'] == sha256(path)
        other = tmp_path / 'outside'
        path.rename(other)
        path.symlink_to(other)
        with pytest.raises(ValueError, match='immutable root'):
            with session.validation(replace(dataset)) as view:
                view.case("system:0")
        path.unlink()
        other.rename(path)
        with session.validation(dataset) as view:
            assert view.case('system:0')['input_sha256'] == sha256(path)
        path.write_bytes(b'changed')
        with pytest.raises(ValueError, match='hash mismatch'):
            with session.validation(replace(dataset)) as view:
                view.case("system:0")


@pytest.mark.parametrize('kind', ['input', 'capture', 'sidecar'])
def test_read_scope_authenticates_selected_payloads_only(dataset, kind):
    selected, other = ('system:0', 'function:2') if kind == 'input' else ('function:2', 'system:0')
    path = owned_path(dataset, kind)
    before = path.stat()
    original = path.read_bytes()
    with dataset.read_validation() as view:
        assert view.case(selected)['id'] == selected
    path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    with dataset.read_validation() as view:
        assert view.case(other)['id'] == other
        with pytest.raises(ValueError, match='hash mismatch|invalid-compressed-capture'):
            view.case(selected)
    with pytest.raises(ValueError, match='expired'):
        view.case(other)
    with pytest.raises(ValueError, match='hash mismatch|invalid-compressed-capture'):
        dataset.verify_artifacts(strict_verify=True)


def test_read_scope_rejects_native_execution_before_creating_worker(dataset, tmp_path):
    from taosc_llm.execution import execute_capture, execute_original
    directory = tmp_path / 'forbidden-worker'
    with dataset.read_validation() as view:
        case = view.case('system:0')
        with pytest.raises(ValueError, match='read-only dataset scope'):
            execute_original(view, case, directory)
        with pytest.raises(ValueError, match='read-only dataset scope'):
            execute_capture(view, case, 'p0', directory)
    assert not directory.exists()


def test_read_view_does_not_grant_cached_evidence_to_a_new_evaluation(dataset, tmp_path):
    from taosc_llm.evaluation import evaluate_dataset
    path = owned_path(dataset, 'sidecar')
    with dataset.read_validation() as view:
        assert view.case('function:2')['capture']['complete']
        path.write_bytes(b'changed after the read')
        result = evaluate_dataset(view, '0', case_ids=['function:2'], execute=False,
                                  include_poc=False, cache_dir=tmp_path / 'cache')
        assert result['cases'][0]['status'] == 'unavailable'
        assert result['cases'][0]['branches'] is None
        with pytest.raises(ValueError, match='hash mismatch'):
            view.verify_artifacts(strict_verify=True)


@pytest.mark.parametrize("kind", ["input", "analysis", "env", "capture", "sidecar", "artifact"])
def test_scope_rejects_symlink_to_identical_external_bytes(dataset, tmp_path, kind):
    path = owned_path(dataset, kind)
    external = tmp_path / "outside"
    external.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(external)
    with pytest.raises(ValueError, match="immutable root"):
        dataset.verify_artifacts(strict_verify=True)


def test_scope_rejects_parent_directory_symlink_escape(dataset, tmp_path):
    record = dataset.manifest["analysis"][0]
    path = dataset.root / record["path"]
    parent = path.parent
    external = tmp_path / "analysis-outside"
    parent.rename(external)
    parent.symlink_to(external, target_is_directory=True)
    with pytest.raises(ValueError, match="immutable root"):
        dataset.verify_artifacts(strict_verify=True)


@pytest.mark.parametrize("kind", ["input", "analysis", "capture", "artifact"])
def test_scope_preserves_internal_parent_links_and_rechecks_them_next_operation(dataset, tmp_path, kind):
    path = owned_path(dataset, kind)
    parent = path.parent
    inside = dataset.root / ("relocated-" + parent.name)
    parent.rename(inside)
    parent.symlink_to(inside.name, target_is_directory=True)
    with dataset.validation() as view:
        assert view.case("system:0")["domain"] == "system"
        assert view.snapshots(view.case("function:2")["capture"])[0].branch == 0
        assert view.execution_environment()["BINARY"] == "fixture"
    # Identical bytes cannot authenticate an escaped directory in a new scope,
    # even after its internal alias and shared sibling ancestry were trusted.
    outside = tmp_path / ("outside-" + parent.name)
    inside.rename(outside)
    parent.unlink()
    parent.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="immutable root"):
        dataset.verify_artifacts(strict_verify=True)


@pytest.mark.parametrize("replacement", ["directory", "ancestor", "internal-link", "canonical-target", "root"])
def test_unseen_capture_rechecks_current_ancestry_in_same_operation(dataset, tmp_path, replacement):
    parent = dataset.root / "fresh-captures"
    target = dataset.root / "fresh-target"
    if replacement in ("internal-link", "canonical-target"):
        target.mkdir()
        parent.symlink_to(target.name, target_is_directory=True)
    else:
        parent.mkdir()
    nested = parent / "nested"
    nested.mkdir()
    with dataset.validation() as view:
        original = view.case("function:2")["capture"]
        raw = view.capture_bytes(original)
        first_path = nested / "first.brch"
        next_path = nested / "next.brch"
        first_path.write_bytes(raw)
        next_path.write_bytes(raw)
        first = {**original, "path": str(first_path.relative_to(dataset.root))}
        unseen = {**original, "path": str(next_path.relative_to(dataset.root))}
        assert view.snapshots(first)
        outside = tmp_path / "escaped-captures"
        if replacement == "internal-link":
            target.rename(outside)
            parent.unlink()
            parent.symlink_to(outside, target_is_directory=True)
        else:
            moved = {"directory": nested, "ancestor": parent,
                     "canonical-target": target, "root": dataset.root}[replacement]
            moved.rename(outside)
            moved.symlink_to(outside, target_is_directory=True)
        # Matching BRCH bytes and an authenticated sibling must never waive
        # confinement for a path that this operation has not read before.
        with pytest.raises(ValueError, match="immutable root"):
            view.snapshots(unseen)


def test_scope_preserves_ancestor_links_that_return_inside_root(dataset, tmp_path):
    inside = dataset.root / "returned"
    inside.mkdir()
    payload = inside / "payload"
    payload.write_bytes(b"owned artifact")
    outside = tmp_path / "outside-hop"
    outside.mkdir()
    (outside / "back").symlink_to(inside, target_is_directory=True)
    (dataset.root / "hop").symlink_to(outside, target_is_directory=True)
    manifest = deepcopy(dataset.manifest)
    manifest["artifacts"]["returned"] = {"path": "hop/back/payload", "sha256": sha256(payload)}
    manifest.pop("dataset_id")
    manifest["dataset_id"] = hashlib.sha256(canonical(manifest)).hexdigest()
    revision = replace(dataset, manifest=manifest)
    # Existing bound_path semantics inspect the final resolved containment, not
    # an unnecessarily stronger ban on every intermediate symlink target.
    assert revision.artifact("returned").read_bytes() == b"owned artifact"
    with revision.validation() as view:
        assert view.artifact("returned").read_bytes() == b"owned artifact"


@pytest.mark.parametrize("kind", ["input", "analysis", "cases", "env", "capture", "sidecar", "artifact"])
def test_scope_rejects_leaf_symlinks_even_to_identical_internal_bytes(dataset, kind):
    path = owned_path(dataset, kind)
    inside = path.with_name(path.name + ".original")
    path.rename(inside)
    path.symlink_to(inside.name)
    with pytest.raises(ValueError, match="immutable root"):
        dataset.verify_artifacts(strict_verify=True)


def test_scope_rejects_replaced_root_even_with_identical_files(dataset, tmp_path):
    root = dataset.root
    moved = tmp_path / "moved"
    root.rename(moved)
    root.symlink_to(moved, target_is_directory=True)
    with pytest.raises(ValueError, match="root"):
        with dataset.validation():
            pytest.fail("replaced dataset root admitted")


@pytest.mark.parametrize("failure", [FileNotFoundError, PermissionError])
def test_scope_reads_selected_evidence_without_procfs(dataset, monkeypatch, failure):
    original = os.readlink

    def unavailable(path, *args, **kwargs):
        if str(path).startswith("/proc/self/fd/"):
            raise failure("proc descriptor paths unavailable")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, "readlink", unavailable)
    with dataset.validation() as view:
        assert view.snapshots(view.case("function:2")["capture"])[0].branch == 0


@pytest.mark.parametrize("error_exit", [False, True])
def test_nested_scope_lifetime_and_expiry(dataset, error_exit):
    class Stop(Exception):
        pass

    view = None
    try:
        with dataset.validation() as view:
            with view.validation() as nested:
                assert nested.case("system:0")["domain"] == "system"
            assert view.case("system:0")["domain"] == "system"
            if error_exit:
                raise Stop()
    except Stop:
        pass
    for operation in (lambda: view.cases(), lambda: view.execution_environment(),
                      lambda: view.snapshots({}), lambda: view.artifact("fixture.orig"),
                      lambda: view.dataset_id, lambda: view.root):
        with pytest.raises(ValueError, match="expired"):
            operation()
    with pytest.raises(ValueError, match="expired"):
        with view.validation():
            pytest.fail("expired validation reused")
    with dataset.validation() as fresh:
        assert fresh.case("system:0")["domain"] == "system"


@pytest.mark.parametrize("field,value", [
    ("descriptor", ""), ("descriptor", "c1p16"),
    ("descriptor", "c1p0"),
    ("branches", [1]), ("branches", [False]), ("branches", None),
    ("patch_id", 9), ("patch_id", False), ("complete", False),
    ("artifact_sha256", "0" * 64),
])
def test_cached_capture_still_binds_all_metadata(dataset, field, value):
    with dataset.validation() as view:
        capture = view.case("function:2")["capture"]
        assert len(view.snapshots(capture)) == 1
        changed = {**capture, field: value}
        with pytest.raises(ValueError):
            view.snapshots(changed)
        assert view.snapshots(capture)[0].branch == 0


def test_cached_capture_still_authenticates_sidecar_metadata(dataset):
    with dataset.validation() as view:
        capture = view.case("function:2")["capture"]
        view.snapshots(capture)
        changed = deepcopy(capture)
        changed["sidecar"]["sha256"] = "0" * 64
        with pytest.raises(ValueError, match="hash mismatch"):
            view.snapshots(changed)


def test_shared_view_returns_independent_containers_and_immutable_states(dataset):
    with dataset.validation() as view:
        capture = view.case("function:2")["capture"]
        def read(_):
            rows = view.cases()
            rows[0]["domain"] = "changed"
            env = view.execution_environment()
            env["BINARY"] = "changed"
            states = view.snapshots(capture)
            state = states.pop()
            with pytest.raises(FrozenInstanceError):
                state.branch = 1
            assert view.case("system:0")["domain"] == "system"
            assert view.execution_environment()["BINARY"] == "fixture"
            assert view.snapshots(capture)[0].branch == 0
        with ThreadPoolExecutor(max_workers=4) as workers:
            list(workers.map(read, range(8)))


def test_public_case_copies_do_not_mutate_authenticated_inventory(dataset):
    with dataset.validation() as view:
        expected = view.case("function:2")
        rows = view.cases("function")
        row = next(item for item in rows if item["id"] == "function:2")
        row["capture"]["branches"].clear()
        row["capture"]["sidecar"]["sha256"] = "0" * 64
        row["source"]["iteration"] = -1
        rows.clear()
        assert view.case("function:2") == expected
        copied = view.case("function:2")
        copied["capture"]["branches"].append(2)
        copied["source"].clear()
        assert next(item for item in view.cases("function") if item["id"] == "function:2") == expected
        assert view.snapshots(expected["capture"])[0].branch == 0


def test_independent_thread_scopes_do_not_share_lifetime_or_mutable_data(dataset):
    barrier = threading.Barrier(2)
    first_exited = threading.Event()
    def first():
        with dataset.validation() as view:
            rows = view.cases()
            rows[0]["domain"] = "changed"
            barrier.wait()
        first_exited.set()
        with pytest.raises(ValueError, match="expired"):
            view.cases()
    def second():
        with dataset.validation() as view:
            barrier.wait()
            assert first_exited.wait(5)
            assert view.case("system:0")["domain"] == "system"
            assert view.snapshots(view.case("function:2")["capture"])[0].branch == 0
    with ThreadPoolExecutor(max_workers=2) as workers:
        tasks = [workers.submit(first), workers.submit(second)]
        for task in tasks:
            task.result()


def test_light_load_skips_payloads_but_strict_scan_and_selected_reads_detect_damage(dataset):
    path = owned_path(dataset, 'capture')
    path.write_bytes(path.read_bytes()[:-1])
    loaded = load_dataset(dataset.root)
    with loaded.validation() as view:
        assert view.case('system:0')['domain'] == 'system'
        with pytest.raises(ValueError, match='hash mismatch'):
            view.case('function:2')
    with pytest.raises(ValueError, match='hash mismatch'):
        load_dataset(dataset.root, strict_verify=True)


@pytest.mark.parametrize('capture', [None, [], [0], '', 'capture', 0, 1, 1.5, False, True])
def test_capture_validation_rejects_non_dict_json(dataset, capture):
    from taosc_llm import evaluation

    with pytest.raises(ValueError, match='^capture-record-invalid$'):
        dataset.snapshots(capture)
    with pytest.raises(ValueError, match='^capture-record-invalid$'):
        dataset.capture_bytes(capture)
    with dataset.validation() as view:
        with pytest.raises(ValueError, match='^capture-record-invalid$'):
            view.snapshots(capture)
        with pytest.raises(ValueError, match='^capture-record-invalid$'):
            evaluation._validated_snapshots(view, capture, evaluation._capture_metadata(view))


def test_matching_digest_does_not_waive_brch_length_check(dataset):
    capture = dataset.case('function:2')['capture']
    path = dataset.root / capture['path']
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match='partial cached state payload'):
        dataset.snapshots({**capture, 'sha256': sha256(path)})


def test_load_returns_independently_authenticating_unscoped_dataset(dataset):
    loaded = load_dataset(dataset.root)
    capture = loaded.case("function:2")["capture"]
    with loaded.validation():
        pass
    path = loaded.root / capture["path"]
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        loaded.snapshots(capture)
    with pytest.raises(ValueError, match="hash mismatch"):
        with loaded.validation() as view:
            view.case("function:2")


def test_owned_capture_storage_preserves_raw_compatibility_and_size_limit(tmp_path, monkeypatch):
    limit = 24 * 1024
    monkeypatch.setattr(capture_storage, "MAX_COMPRESSED_CAPTURE_BYTES", limit)
    raw = bytes(limit)
    suffix, encoded = capture_storage.encode_capture_bytes(raw)
    assert suffix == ".brch.zlib" and len(encoded) < len(raw) // 10
    assert capture_storage.decompress_capture_bytes(encoded) == raw
    oversized = raw + b"x"
    with pytest.raises(ValueError, match="too-large"):
        capture_storage.decompress_capture_bytes(zlib.compress(oversized))
    with pytest.raises(ValueError, match="too-large"):
        capture_storage.decompress_capture_bytes(oversized)
    path = tmp_path / "oversized.brch.zlib"
    path.write_bytes(oversized)
    with pytest.raises(ValueError, match="too-large"):
        capture_storage.read_capture_bytes(path)
    # Raw files have no codec limit. Never guess compression from their contents.
    for data in (b"", encoded, oversized, hashlib.shake_256(b"noise").digest(limit)):
        suffix, physical = capture_storage.encode_capture_bytes(data)
        assert suffix == ".brch"
        path = tmp_path / ("raw" + suffix)
        path.write_bytes(physical)
        assert capture_storage.read_capture_bytes(path) == data


def test_owned_capture_rejects_invalid_streams_and_unauthenticated_aliases(dataset, tmp_path):
    original = dataset.case("function:2")["capture"]
    raw = dataset.capture_bytes(original)
    encoded = zlib.compress(raw)
    path = tmp_path / "owned.brch.zlib"
    path.write_bytes(encoded)
    owned = {**original, "path": str(path)}
    assert dataset.snapshots(owned) == dataset.snapshots(original)
    with dataset.validation() as view:
        assert view.capture_bytes(owned) == raw
        with pytest.raises(ValueError, match="capture-hash-mismatch"):
            view.capture_bytes({**owned, "sha256": sha256(path)})
        with pytest.raises(ValueError, match="capture-hash-mismatch"):
            view.capture_bytes({**owned, "sidecar": {"path": str(path), "sha256": owned["sha256"]}})
        with pytest.raises(ValueError, match="vector-mismatch"):
            view.capture_bytes({**owned, "branches": [0, 0]})
        # A frozen dataset path must authenticate as raw, even with this suffix.
        (view.root / path.name).write_bytes(encoded)
        with pytest.raises(ValueError, match="dataset hash mismatch"):
            view.snapshots({**owned, "path": path.name})
    for damaged in (b"", raw, encoded[:-1], encoded + b"x", encoded + zlib.compress(b""),
                    encoded[:-1] + bytes([encoded[-1] ^ 1])):
        path.write_bytes(damaged)
        with pytest.raises(ValueError, match="invalid-compressed-capture"):
            dataset.capture_bytes(owned)
    path.write_bytes(zlib.compress(raw + b"x"))
    with pytest.raises(ValueError, match="capture-hash-mismatch"):
        dataset.capture_bytes(owned)


def test_equal_compressed_traces_keep_independent_outcomes_and_reject_bad_aliases(dataset, tmp_path):
    from taosc_llm.evaluation import evaluate_dataset

    template = dataset.case('function:2')
    raw = dataset.capture_bytes(template['capture']) * 300
    rows = []
    for index in range(2, 7):
        case = deepcopy(template)
        case['id'] = f'function:{index}'
        capture = case['capture']
        path = dataset.root / f'{index}.brch.zlib'
        path.write_bytes(zlib.compress(raw, 1 if index != 4 else 9))
        capture.update(path=path.name, encoding='zlib', sha256=hashlib.sha256(raw).hexdigest(),
                       branches=[0] * 300, same_crash=index != 3)
        if index == 3:
            capture['outcome'] = {'outcome': 'normal'}
        if index == 5:
            path.write_bytes(zlib.compress(raw + b'x'))
        if index == 6:
            capture['sidecar']['sha256'] = '0' * 64
        rows.append(case)
    manifest = deepcopy(dataset.manifest)
    inventory = dataset.root / manifest['cases']['path']
    inventory.write_bytes(b''.join(canonical(row) + b'\n' for row in rows))
    manifest['cases']['sha256'] = sha256(inventory)
    del manifest['dataset_id']
    manifest['dataset_id'] = hashlib.sha256(canonical(manifest)).hexdigest()
    revised = storage.PreparedDataset(dataset.root, manifest)
    encoded = []
    result = evaluate_dataset(revised, '0', execute=False, workers=3, include_poc=False,
                              cache_dir=tmp_path / 'cache', _encoded=encoded.append)
    assert encoded[0].data == canonical(result)
    assert [r['status'] for r in result['cases']] == [
        'reject_same_crash', 'not_rejected', 'reject_same_crash', 'unavailable', 'unavailable']
    first, second, third, *invalid = result['cases']
    first['offline_branches'].clear()
    first['capture']['branches'].clear()
    assert second['offline_branches'] == third['capture']['branches'] == [0] * 300
    assert all(r['branches'] is None and r['offline_branches'] is None for r in invalid)


def test_operation_capture_bytes_and_vectors_do_not_expose_cached_mutability(dataset, tmp_path):
    from taosc_llm import evaluation
    from taosc_llm.family import parse_candidate
    with dataset.validation() as view:
        relative = view.case('function:2')['capture']
        raw = view.capture_bytes(relative)
        absolute_path = tmp_path / 'owned.brch'
        absolute_path.write_bytes(raw)
        absolute = {**relative, 'path': str(absolute_path)}
        states = evaluation._snapshots(view, absolute)
        assert isinstance(states, tuple)
        assert view.capture_bytes(absolute) == raw
        descriptor = parse_candidate(view.patch_format, '1').descriptor
        branches = evaluation._vector(descriptor, states, dataset=view)
        assert branches == [1] * len(states)
        branches.clear()
        assert evaluation._vector(descriptor, states, dataset=view) == [1] * len(states)
        assert evaluation._vector('p0', states, dataset=view) == [0] * len(states)
        changed = {**absolute, 'patch_id': 99}
        with pytest.raises(ValueError, match='id-mismatch'):
            evaluation._snapshots(view, changed)
        assert evaluation._snapshots(view, absolute) == states
        alternate_path = tmp_path / 'corrupt-alias.brch'
        alternate_path.write_bytes(b'not the authenticated shared bytes')
        with pytest.raises(ValueError, match='capture-hash-mismatch'):
            evaluation._snapshots(view, {**absolute, 'path': str(alternate_path)})
    absolute_path.write_bytes(b'changed after operation')
    with dataset.validation() as view:
        with pytest.raises(ValueError, match='capture-hash-mismatch'):
            evaluation._snapshots(view, absolute)


def test_operation_absolute_sidecar_binding_revalidated_next_scope(dataset, tmp_path):
    import hashlib
    from taosc_llm import evaluation
    with dataset.validation() as view:
        original = view.case('function:2')['capture']
        absolute_path = tmp_path / 'owned.brch'
        absolute_path.write_bytes(view.capture_bytes(original))
        sidecar_path = tmp_path / 'owned.sbsv'
        sidecar_path.write_bytes(b'authenticated sidecar')
        sidecar = {'path': str(sidecar_path), 'sha256': hashlib.sha256(sidecar_path.read_bytes()).hexdigest()}
        capture = {**original, 'path': str(absolute_path), 'sidecar': sidecar}
        assert evaluation._snapshots(view, capture)
        with pytest.raises(ValueError, match='capture-hash-mismatch'):
            evaluation._snapshots(view, {**capture, 'sidecar': {**sidecar, 'sha256': '0' * 64}})
    sidecar_path.write_bytes(b'changed sidecar')
    with dataset.validation() as view:
        with pytest.raises(ValueError, match='capture-hash-mismatch'):
            evaluation._snapshots(view, capture)


def test_vector_cache_never_reuses_mutated_caller_state_lists(dataset):
    from taosc_llm import evaluation
    from taosc_llm.family import parse_candidate
    with dataset.validation() as view:
        states = view.snapshots(view.case('function:2')['capture'])
        descriptor = parse_candidate(view.patch_format, '1').descriptor
        assert evaluation._vector(descriptor, states, dataset=view) == [1]
        states.clear()
        assert evaluation._vector(descriptor, states, dataset=view) == []


def test_borrowed_inventory_never_escapes_in_evaluation_reports(dataset, tmp_path):
    from contextlib import closing
    from taosc_llm import evaluation

    with closing(evaluation._EvaluationSession()) as session:
        with session.validation(dataset) as view:
            result = evaluation.evaluate_dataset(view, '0', case_ids=['function:2'], include_poc=False,
                                                 execute=False, cache_dir=tmp_path / 'cache')
        row = result['cases'][0]
        row['capture']['sidecar']['sha256'] = 'bad'
        row['neutral_baseline']['branches'].clear()
        row['offline_reference']['outcome'].clear()
        with session.validation(dataset, read_only=True) as view:
            assert not view._full
            assert view.case('function:2') == dataset.case('function:2')
        with session.validation(dataset) as view:
            assert view.case('function:2') == dataset.case('function:2')


def test_session_workers_are_bounded_and_drain_before_close(dataset, tmp_path, monkeypatch):
    from contextlib import closing
    from taosc_llm import evaluation

    threads = set()
    case_result = evaluation._case_result
    def observe(*args, **kwargs):
        threads.add(threading.current_thread())
        return case_result(*args, **kwargs)
    monkeypatch.setattr(evaluation, '_case_result', observe)
    with closing(evaluation._EvaluationSession()) as session:
        for predicate in ('0', '1', 'rax == 0', 'rax == 1'):
            with session.validation(dataset) as view:
                report = evaluation.evaluate_dataset(view, predicate, execute=False, workers=2,
                                                     cache_dir=tmp_path / 'cache', include_poc=False)
                assert [row['case_id'] for row in report['cases']] == [row['id'] for row in dataset.cases()]
        assert 1 <= len(threads) <= 2
        assert all(thread.is_alive() for thread in threads)
    assert not any(thread.is_alive() for thread in threads)


def test_cooperative_validation_interrupts_and_does_not_retain_trust(dataset):
    class Cancelled(Exception):
        pass
    checks = 0
    def check():
        nonlocal checks
        checks += 1
        if checks == 3:
            raise Cancelled()
    with pytest.raises(Cancelled):
        with dataset.validation(check=check):
            pytest.fail('cancelled validation yielded')
    with dataset.validation() as view:
        assert view.case('function:2')['capture']['complete'] is True
        with pytest.raises(Cancelled):
            with view.validation(check=lambda: (_ for _ in ()).throw(Cancelled())):
                pytest.fail('cancelled nested operation yielded')


def test_schema_three_dataset_with_legacy_runtime_requires_regeneration(dataset):
    manifest = deepcopy(dataset.manifest)
    manifest["artifacts"].pop("brpatches.sbsv")
    legacy = dataset.workdir / "brpatches.json"
    legacy.write_bytes(canonical({"version": 2, "kind": "generic-erm", "predicates": [],
                                  "observation": manifest["observation"]}))
    manifest["artifacts"][legacy.name] = {"path": "workdir/brpatches.json", "sha256": sha256(legacy)}
    manifest.pop("dataset_id")
    manifest["dataset_id"] = hashlib.sha256(canonical(manifest)).hexdigest()
    (dataset.root / "manifest.json").write_bytes(canonical(manifest))
    # An unlisted SBSV file beside the old table cannot upgrade its provenance.
    with pytest.raises(ValueError, match=r"brpatches\.sbsv.*regenerate"):
        load_dataset(dataset.root)


@pytest.mark.parametrize("version", [1, 2])
def test_legacy_dataset_schema_cannot_be_reinterpreted(dataset, version):
    manifest = deepcopy(dataset.manifest)
    manifest["schema_version"] = version
    manifest.pop("dataset_id")
    manifest["dataset_id"] = hashlib.sha256(canonical(manifest)).hexdigest()
    (dataset.root / "manifest.json").write_bytes(canonical(manifest))
    with pytest.raises(ValueError, match="prepared v3"):
        load_dataset(dataset.root)


@pytest.mark.parametrize("field,value", [
    ("count", 1), ("plan_sha256", "f" * 64), ("plan_crc32", 17),
])
def test_capture_plan_binding_is_checked_before_record_parsing(dataset, field, value):
    with dataset.validation() as view:
        capture = deepcopy(view.case("function:2")["capture"])
        capture["observation"][field] = value
        with pytest.raises(ValueError, match="observation plan identity"):
            view.snapshots(capture)


def test_legacy_brch_v2_is_rejected_not_salvaged(dataset, tmp_path):
    import struct
    from taosc_llm import evaluation
    with dataset.validation() as view:
        capture = deepcopy(view.case("function:2")["capture"])
        legacy = struct.pack("<IIIIQQ", 0x48435242, 2, 0, 0, 0, 0) + bytes(128)
        path = tmp_path / "legacy.brch"
        path.write_bytes(legacy)
        capture.update(path=str(path), sha256=hashlib.sha256(legacy).hexdigest())
        with pytest.raises(ValueError):
            evaluation._snapshots(view, capture)


def test_capture_without_full_plan_sha_never_inherits_dataset_identity(dataset):
    with dataset.validation() as view:
        capture = deepcopy(view.case("function:2")["capture"])
        capture.pop("observation")
        with pytest.raises(ValueError, match="observation plan identity"):
            view.snapshots(capture)


def test_unlisted_empty_plan_is_not_authenticated_synthesis_metadata(dataset):
    with dataset.validation() as view:
        assert view.observation_plan() == {"slots": [], "cooccurrence_groups": []}
    (dataset.workdir / "observation-plan.json").write_bytes(canonical({
        "schema_version": 1, "analysis_status": "no_additional_separating_slot", "slots": [],
        "patch_location": hex(dataset.manifest["patch"]["location"]),
        "artifact_orig_sha256": dataset.manifest["artifacts"][dataset.binary + ".orig"]["sha256"]}))
    with pytest.raises(ValueError, match="missing from dataset inventory"):
        dataset.observation_plan()


def test_frozen_runtime_sidecar_is_mandatory(dataset):
    path = dataset.artifact("fixture.brcached.brobs.json")
    path.unlink()
    with pytest.raises(ValueError):
        load_dataset(dataset.root)

