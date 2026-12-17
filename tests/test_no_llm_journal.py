"""Physical journal recovery must never invent semantic search commits."""
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import zlib
from concurrent.futures import ThreadPoolExecutor

import pytest

from taosc_llm.no_llm import journal as module
from taosc_llm.no_llm.journal import Journal, JournalError


IDENTITY = {"dataset": "dataset-sha", "parser": "parser-v1", "limits": {"atoms": 32}}


def segments(directory):
    return sorted((directory / "segments").glob("*.jsonl"))


def snapshot(directory):
    return {str(path.relative_to(directory)): path.read_bytes()
            for path in directory.rglob("*") if path.is_file()}


def replace_bytes(path, data):
    path.chmod(0o600)
    path.write_bytes(data)
    path.chmod(0o400)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode()


def resign(record):
    record.pop("sha256", None)
    record["sha256"] = hashlib.sha256(canonical(record)).hexdigest()
    return canonical(record) + b"\n"


def _contend(directory, connection):
    try:
        with Journal(directory, IDENTITY, resume=True):
            connection.send("entered")
    except Exception as exc:
        connection.send((type(exc).__name__, str(exc)))
    finally:
        connection.close()


def test_resume_preserves_all_old_bytes_and_payload_identity(tmp_path):
    directory = tmp_path / "search"
    with Journal(directory, IDENTITY) as journal:
        reference = journal.store({"vector": [0, 1, 0], "unicode": "한글"})
        assert journal.store({"unicode": "한글", "vector": [0, 1, 0]}) == reference
        first = journal.append("proposal", {"evaluation": reference})
        assert first["seq"] == 1
        assert journal.load(reference) == {"vector": [0, 1, 0], "unicode": "한글"}
    old = snapshot(directory)
    with Journal(directory, IDENTITY, resume=True) as journal:
        assert journal.events == [first]
        second = journal.append("owner_commit", {"owner": ["case-1"]})
        assert second["seq"] == 2
    assert len(segments(directory)) == 2
    assert all((directory / name).read_bytes() == data for name, data in old.items())
    with Journal(directory, IDENTITY, resume=True) as journal:
        assert journal.events == [first, second]
    assert len(segments(directory)) == 3


def test_resume_rejects_changed_observation_atom_policy_without_rewriting(tmp_path):
    directory = tmp_path / "search"
    identity = {**IDENTITY, "atom_policy_version": "stratified-v2-1"}
    with Journal(directory, identity) as journal:
        journal.append("checkpoint", {"revision": 1})
    old = snapshot(directory)
    with pytest.raises(JournalError, match="atom policy changed; start a fresh output"):
        with Journal(directory, {**identity, "atom_policy_version": "changed"}, resume=True):
            pytest.fail("changed atom semantics must not resume")
    assert snapshot(directory) == old


def test_append_does_not_share_nested_event_data_with_the_caller(tmp_path):
    directory = tmp_path / "search"
    data = {"revision": {"owners": ["case-1"]}}
    with Journal(directory, IDENTITY) as journal:
        acknowledged = journal.append("owner_commit", data)
        data["revision"]["owners"].append("input-mutation")
        acknowledged["data"]["revision"]["owners"].append("return-mutation")
        expected = journal.events[0]
        assert expected["data"]["revision"]["owners"] == ["case-1"]
    with Journal(directory, IDENTITY, resume=True) as journal:
        assert journal.events == [expected]


def test_pending_evaluation_is_not_promoted_or_rewritten(tmp_path):
    directory = tmp_path / "search"
    with Journal(directory, IDENTITY) as journal:
        journal.append("owner_commit", {"revision": 1})
        journal.append("proposal", {"revision": 2})
        journal.append("evaluation_pending", {"revision": 2})
    with Journal(directory, IDENTITY, resume=True) as journal:
        assert [event["kind"] for event in journal.events] == [
            "owner_commit", "proposal", "evaluation_pending"]
        assert [event["data"]["revision"] for event in journal.events
                if event["kind"] == "owner_commit"] == [1]
        journal.append("evaluation_pending", {"revision": 2, "retry": True})
    with Journal(directory, IDENTITY, resume=True) as journal:
        assert len(journal.events) == 4
        assert sum(event["kind"] == "owner_commit" for event in journal.events) == 1


@pytest.mark.parametrize("tail", [b'{"seq":2,"kind":"owner_commit",', b'\xf0\x9f'])
def test_torn_final_tail_is_preserved_across_multiple_resumes(tmp_path, tail):
    directory = tmp_path / "search"
    with Journal(directory, IDENTITY) as journal:
        first = journal.append("owner_commit", {"revision": 1})
    original = segments(directory)[0]
    replace_bytes(original, original.read_bytes() + tail)
    old_bytes = original.read_bytes()
    with Journal(directory, IDENTITY, resume=True) as journal:
        assert journal.events == [first]
        assert journal.torn_tails == [original.name]
        journal.append("proposal", {"revision": 2})
    with Journal(directory, IDENTITY, resume=True) as journal:
        assert [event["seq"] for event in journal.events] == [1, 2]
        assert journal.torn_tails == [original.name]
    assert original.read_bytes() == old_bytes
    assert len(segments(directory)) == 3


def test_complete_record_without_newline_remains_pending(tmp_path):
    directory = tmp_path / "search"
    with Journal(directory, IDENTITY) as journal:
        journal.append("proposal", {"revision": 1})
        journal.append("owner_commit", {"revision": 1})
    path = segments(directory)[0]
    replace_bytes(path, path.read_bytes().removesuffix(b"\n"))
    with Journal(directory, IDENTITY, resume=True) as journal:
        assert [event["kind"] for event in journal.events] == ["proposal"]
        journal.append("evaluation_pending", {"revision": 1})
    with Journal(directory, IDENTITY, resume=True) as journal:
        assert [event["seq"] for event in journal.events] == [1, 2]
        assert not any(event["kind"] == "owner_commit" for event in journal.events)


@pytest.mark.parametrize("partial", [b"", b'{"schema":1,"segment":2'])
def test_torn_new_segment_header_recovers_without_deleting_bytes(tmp_path, partial):
    directory = tmp_path / "search"
    with Journal(directory, IDENTITY) as journal:
        journal.append("proposal", {"revision": 1})
    interrupted = directory / "segments" / "00000002.jsonl"
    interrupted.write_bytes(partial)
    interrupted.chmod(0o400)
    with Journal(directory, IDENTITY, resume=True) as journal:
        assert journal.torn_tails == [interrupted.name]
        journal.append("evaluation_pending", {"revision": 1})
    with Journal(directory, IDENTITY, resume=True) as journal:
        assert [event["seq"] for event in journal.events] == [1, 2]
    assert interrupted.read_bytes() == partial


@pytest.mark.parametrize("corruption", ["middle-json", "final-json", "checksum", "sequence", "prev", "unterminated-checksum"])
def test_completed_corruption_is_rejected_without_mutation(tmp_path, corruption):
    directory = tmp_path / "search"
    with Journal(directory, IDENTITY) as journal:
        journal.append("proposal", {"revision": 1})
        journal.append("owner_commit", {"revision": 1})
    path = segments(directory)[0]
    lines = path.read_bytes().splitlines(keepends=True)
    if corruption == "middle-json":
        lines[1] = b'{"broken":\n'
    elif corruption == "final-json":
        lines[-1] = b'{"broken":\n'
    else:
        record = json.loads(lines[-1])
        if corruption in {"checksum", "unterminated-checksum"}:
            record["data"] = {"revision": 99}
            lines[-1] = canonical(record) + (b"" if corruption.startswith("unterminated") else b"\n")
        elif corruption == "sequence":
            record["seq"] = 99
            lines[-1] = resign(record)
        else:
            record["prev"] = "0" * 64
            lines[-1] = resign(record)
    replace_bytes(path, b"".join(lines))
    old = snapshot(directory)
    failed = Journal(directory, IDENTITY, resume=True)
    with pytest.raises(JournalError):
        failed.__enter__()
    assert snapshot(directory) == old


def test_corruption_of_previously_recovered_torn_tail_is_not_ignored(tmp_path):
    directory = tmp_path / "search"
    with Journal(directory, IDENTITY) as journal:
        journal.append("proposal", {})
    first = segments(directory)[0]
    replace_bytes(first, first.read_bytes() + b'{"partial":')
    with Journal(directory, IDENTITY, resume=True):
        pass
    replace_bytes(first, first.read_bytes() + b"1")
    old = snapshot(directory)
    with pytest.raises(JournalError, match="chain"):
        with Journal(directory, IDENTITY, resume=True):
            pass
    assert snapshot(directory) == old


def test_identity_mismatch_fails_before_lock_or_output_mutation(tmp_path, monkeypatch):
    directory = tmp_path / "search"
    with Journal(directory, IDENTITY):
        pass
    old = snapshot(directory)
    real_open = module.os.open

    def no_writes(path, flags, *args, **kwargs):
        assert not flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)
        return real_open(path, flags, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(module.os, "open", no_writes)
        with pytest.raises(JournalError, match="identity mismatch"):
            with Journal(directory, {**IDENTITY, "parser": "different"}, resume=True):
                pass
    assert snapshot(directory) == old
    with Journal(directory, IDENTITY, resume=True):
        pass


def test_single_writer_lock_rejects_process_and_same_process_contenders(tmp_path):
    directory = tmp_path / "search"
    with Journal(directory, IDENTITY):
        with pytest.raises(JournalError, match="active writer"):
            with Journal(directory, IDENTITY, resume=True):
                pass
        with pytest.raises(JournalError, match="active writer"):
            with Journal(directory, IDENTITY):
                pass
        context = multiprocessing.get_context("fork")
        reader, writer = context.Pipe(duplex=False)
        process = context.Process(target=_contend, args=(directory, writer))
        process.start()
        writer.close()
        try:
            assert reader.poll(10), "contending writer failed to return"
            result = reader.recv()
            assert result[0] == "JournalError"
            assert "active writer" in result[1]
        finally:
            reader.close()
            process.join(10)
            if process.is_alive():
                process.terminate()
                process.join()
        assert process.exitcode == 0
    with Journal(directory, IDENTITY, resume=True):
        pass


def test_shared_writer_cannot_append_from_another_thread(tmp_path):
    with Journal(tmp_path / "search", IDENTITY) as journal:
        capture = journal.store_bytes(b"vector", suffix=".brch")
        journal.append("checkpoint", {"capture": capture})
        replace_bytes(journal.directory / capture["path"], b"tamper")
        with ThreadPoolExecutor(max_workers=1) as pool:
            with pytest.raises(RuntimeError, match="writer thread"):
                pool.submit(journal.append, "checkpoint", {}).result()
        with pytest.raises(JournalError, match="checksum"):
            journal.append("result", {"capture": capture})
        assert len(journal.events) == 1


def test_binary_payload_is_content_addressed_and_recoverable(tmp_path):
    directory = tmp_path / "search"
    data = b"\x00\xffBRCH\n\x80"
    with Journal(directory, IDENTITY) as journal:
        reference = journal.store_bytes(data, suffix=".brch")
        assert reference["sha256"] == hashlib.sha256(data).hexdigest()
        assert (directory / reference["path"]).read_bytes() == data
        assert journal.store_bytes(data, suffix=".brch") == reference
        journal.append("capture", {"bytes": reference})
    with Journal(directory, IDENTITY, resume=True) as journal:
        assert journal.events[0]["data"]["bytes"] == reference
        assert journal.store_bytes(data, suffix=".brch") == reference
    assert (directory / reference["path"]).read_bytes() == data


def test_compressed_reports_and_captures_keep_raw_identity_and_public_json(tmp_path):
    directory = tmp_path / "search"
    raw = b"ordered-vector\0" * 2048
    with Journal(directory, IDENTITY) as journal:
        capture = journal.store_bytes(raw, suffix=".brch")
        assert capture["path"].endswith(".brch.zlib")
        assert capture["sha256"] == hashlib.sha256(raw).hexdigest()
        assert zlib.decompress((directory / capture["path"]).read_bytes()) == raw
        report = {"cases": [{"capture": {**capture, "path": str(directory / capture["path"])},
                             "branches": [1, 0, 0] * 12000}]}
        data = canonical(report)
        private = journal.store(report, compress=True)
        assert private["path"].endswith(".json.zlib")
        assert (directory / private["path"]).stat().st_size < len(data)
        journal.append("evaluation", {"result": private})
        public = journal.public_json(private)
        assert public["sha256"] == private["sha256"] == hashlib.sha256(data).hexdigest()
        assert (directory / public["path"]).read_bytes() == data
        journal.append("result", {"result": journal.store({"evaluation": public})})
    old = snapshot(directory)
    with Journal(directory, IDENTITY, resume=True) as journal:
        assert journal.load(private) == journal.load(public) == report
        assert journal.store_bytes(raw, suffix=".brch") == capture
        assert journal.store(report, compress=True) == private
        assert journal.public_json(private) == public
    assert all((directory / name).read_bytes() == data for name, data in old.items())


@pytest.mark.parametrize("target", ["report", "capture"])
@pytest.mark.parametrize("damage", ["trailing", "truncated", "different"])
def test_compressed_journal_rejects_damaged_dependency_even_with_valid_zlib(
        tmp_path, target, damage):
    directory = tmp_path / "search"
    with Journal(directory, IDENTITY) as journal:
        capture = journal.store_bytes(b"vector" * 2048, suffix=".brch")
        report = journal.store({"capture": capture, "diagnostic": "x" * 65536}, compress=True)
        state = journal.store({"pending": [{"evaluation": report}]})
        journal.append("checkpoint", {"state": state})
        path = directory / (report if target == "report" else capture)["path"]
        raw = path.read_bytes()
        changed = {"trailing": raw + zlib.compress(b""), "truncated": raw[:-1],
                   "different": zlib.compress(b"{}" if target == "report" else b"vector2" * 2048)}
        replace_bytes(path, changed[damage])
        with pytest.raises(JournalError, match="checksum"):
            journal.append("publication", {"state": state})
        with pytest.raises(JournalError, match="checksum"):
            journal.load(state)
    old = snapshot(directory)
    with pytest.raises(JournalError, match="checksum|compressed"):
        with Journal(directory, IDENTITY, resume=True):
            pass
    assert snapshot(directory) == old


@pytest.mark.parametrize('kind', ['report', 'capture'])
def test_journal_rejects_oversized_compressed_files_before_inflation(tmp_path, monkeypatch, kind):
    directory = tmp_path / 'search'
    with Journal(directory, IDENTITY) as journal:
        ref = (journal.store({'data': 'x' * 65536}, compress=True) if kind == 'report'
               else journal.store_bytes(b'x' * 24288, suffix='.brch'))
        journal.append('evaluation', {'result': ref})
    limit = '_MAX_JSON_COMPRESSION' if kind == 'report' else 'MAX_COMPRESSED_CAPTURE_BYTES'
    monkeypatch.setattr(module, limit, (directory / ref['path']).stat().st_size - 1)
    with pytest.raises(JournalError, match='oversized compressed'):
        with Journal(directory, IDENTITY, resume=True):
            pass
    assert len(segments(directory)) == 1


def test_compressed_journal_rejects_excessive_decoded_size_before_resume(tmp_path, monkeypatch):
    directory = tmp_path / "search"
    with Journal(directory, IDENTITY) as journal:
        report = journal.store({"diagnostic": "x" * 65536}, compress=True)
        journal.append("evaluation", {"result": report})
    monkeypatch.setattr(module, "_MAX_JSON_COMPRESSION", 65536)
    with pytest.raises(JournalError, match="compressed"):
        with Journal(directory, IDENTITY, resume=True):
            pass
    assert len(segments(directory)) == 1


@pytest.mark.parametrize("raw", [b'{"cases":[],"cases":[]}', b'{"number":NaN}'])
def test_compressed_dependency_graph_validates_json_before_memoization(tmp_path, raw):
    with Journal(tmp_path / "search", IDENTITY) as journal:
        digest = hashlib.sha256(raw).hexdigest()
        path = f"payloads/{digest}.json.zlib"
        payload = journal.directory / path
        payload.write_bytes(zlib.compress(raw))
        payload.chmod(0o400)
        for _ in range(2):
            with pytest.raises(JournalError, match="duplicate JSON key|invalid JSON constant"):
                journal.append("evaluation", {"result": {"path": path, "sha256": digest}})
        assert not journal.events


def test_unpublished_payload_from_a_killed_writer_does_not_block_reuse(tmp_path):
    directory = tmp_path / "search"
    with Journal(directory, IDENTITY):
        pass
    pending = directory / "payloads" / ".pending-interrupted"
    pending.write_bytes(b'{"partial":')
    pending.chmod(0o400)
    with Journal(directory, IDENTITY, resume=True) as journal:
        reference = journal.store({"value": 1})
        journal.append("evaluation", {"payload": reference})
    assert pending.read_bytes() == b'{"partial":'
    with Journal(directory, IDENTITY, resume=True) as journal:
        assert journal.load(reference) == {"value": 1}


def test_missing_referenced_payload_rejects_resume_before_new_segment(tmp_path):
    directory = tmp_path / "search"
    with Journal(directory, IDENTITY) as journal:
        reference = journal.store({"vector": [1]})
        journal.append("evaluation", {"evidence": reference})
    (directory / reference["path"]).unlink()
    old = snapshot(directory)
    with pytest.raises(JournalError, match="missing"):
        with Journal(directory, IDENTITY, resume=True):
            pass
    assert snapshot(directory) == old


def test_payload_tampering_rejected_on_load_store_and_resume(tmp_path):
    directory = tmp_path / "search"
    with Journal(directory, IDENTITY) as journal:
        reference = journal.store({"outcome": "normal"})
        journal.append("evaluation", {"evidence": reference})
        replace_bytes(directory / reference["path"], b'{"outcome":"target_crash"}')
        with pytest.raises(JournalError, match="checksum"):
            journal.load(reference)
        with pytest.raises(JournalError, match="checksum"):
            journal.store({"outcome": "normal"})
    old = snapshot(directory)
    with pytest.raises(JournalError, match="checksum"):
        with Journal(directory, IDENTITY, resume=True):
            pass
    assert snapshot(directory) == old


@pytest.mark.parametrize("path", ["../secret.json", "/tmp/secret.json", "payloads/../secret.json",
                                  "payloads/nested/secret.json", "payloads/" + "0" * 64 + ".json"])
def test_payload_reference_escape_and_name_digest_mismatch(tmp_path, path):
    with Journal(tmp_path / "search", IDENTITY) as journal:
        reference = journal.store({"secret": 1})
        with pytest.raises(JournalError):
            journal.load({**reference, "path": path})
        with pytest.raises(JournalError):
            journal.store_bytes(b"unsafe", suffix="/../../outside")
        with pytest.raises(JournalError):
            journal.store_bytes(b"unsafe", suffix=".json/../../outside")


def test_external_artifact_metadata_is_not_an_owned_payload_reference(tmp_path):
    directory = tmp_path / "search"
    metadata = {"path": "/external/frozen-artifact", "sha256": "a" * 64}
    with Journal(directory, IDENTITY) as journal:
        journal.append("artifact", {"artifact": metadata})
    with Journal(directory, IDENTITY, resume=True) as journal:
        assert journal.events[0]["data"]["artifact"] == metadata


@pytest.mark.parametrize("component", ["root", "ancestor", "segments", "payloads", "identity"])
def test_resume_accepts_local_symlinked_storage(tmp_path, component):
    directory = tmp_path / "search"
    with Journal(directory, IDENTITY):
        pass
    outside = tmp_path / "outside"
    if component == "root":
        directory.rename(outside)
        directory.symlink_to(outside, target_is_directory=True)
    elif component == "ancestor":
        parent = tmp_path / "alias"
        parent.symlink_to(tmp_path, target_is_directory=True)
        directory = parent / "search"
    else:
        name = {"identity": "identity.json"}.get(component, component)
        target = directory / name
        target.rename(outside)
        target.symlink_to(outside, target_is_directory=outside.is_dir())
def test_new_output_allows_existing_real_cache(tmp_path):
    directory = tmp_path / "search"
    cache = directory / "cache"
    cache.mkdir(parents=True)
    (cache / "evidence").write_bytes(b"cached")
    with Journal(directory, IDENTITY):
        pass
    assert (cache / "evidence").read_bytes() == b"cached"


@pytest.mark.parametrize('failure', ['identity-write', 'segment-write'])
def test_failed_initial_enter_cleans_owned_files_and_releases_descriptors(tmp_path, monkeypatch, failure):
    directory = tmp_path / "search"
    cache = directory / "cache"
    cache.mkdir(parents=True)
    (cache / "evidence").write_bytes(b"keep")
    failed = Journal(directory, IDENTITY)
    real_write = module._write_all

    def fail_write(fd, data):
        if (failure == "identity-write" and b'"identity"' in data
                or failure == "segment-write" and b'"segment"' in data):
            os.write(fd, data[:5])
            raise OSError("injected write failure")
        return real_write(fd, data)

    with monkeypatch.context() as patch:
        patch.setattr(module, "_write_all", fail_write)
        with pytest.raises(OSError, match="injected"):
            failed.__enter__()
    assert sorted(path.name for path in directory.iterdir()) == ["cache"]
    assert (cache / "evidence").read_bytes() == b"keep"
    with Journal(directory, IDENTITY):
        pass


def test_failed_resume_enter_releases_lock_and_retains_old_bytes(tmp_path, monkeypatch):
    directory = tmp_path / "search"
    with Journal(directory, IDENTITY) as journal:
        journal.append("proposal", {})
    old = snapshot(directory)
    failed = Journal(directory, IDENTITY, resume=True)
    with monkeypatch.context() as patch:
        def fail_write(fd, data):
            os.write(fd, data[:4])
            raise OSError("injected failure")
        patch.setattr(module, "_write_all", fail_write)
        with pytest.raises(OSError, match="injected"):
            failed.__enter__()
    assert snapshot(directory) == old
    with Journal(directory, IDENTITY, resume=True):
        pass


def test_failed_append_poisoning_requires_a_fresh_resume(tmp_path, monkeypatch):
    directory = tmp_path / "search"
    with Journal(directory, IDENTITY) as journal:
        journal.append("proposal", {})
        with monkeypatch.context() as patch:
            def fail_write(fd, data):
                os.write(fd, data[:7])
                raise OSError("injected append failure")
            patch.setattr(module, "_write_all", fail_write)
            with pytest.raises(OSError):
                journal.append("owner_commit", {})
        with pytest.raises(RuntimeError, match="healthy"):
            journal.append("owner_commit", {})
    with Journal(directory, IDENTITY, resume=True) as journal:
        assert [event["kind"] for event in journal.events] == ["proposal"]
        journal.append("evaluation_pending", {})


@pytest.mark.parametrize("corruption", ["sequence", "prev", "kind", "reference"])
def test_unterminated_complete_event_validates_structure_and_references(tmp_path, corruption):
    directory = tmp_path / "search"
    with Journal(directory, IDENTITY) as journal:
        journal.append("proposal", {})
        journal.append("owner_commit", {})
    path = segments(directory)[0]
    lines = path.read_bytes().splitlines(keepends=True)
    record = json.loads(lines[-1])
    if corruption == "sequence":
        record["seq"] = 99
    elif corruption == "prev":
        record["prev"] = "0" * 64
    elif corruption == "kind":
        record["kind"] = ""
    else:
        record["data"] = {"state": {"path": "payloads/" + "0" * 64 + ".json",
                                    "sha256": "0" * 64}}
    lines[-1] = resign(record).removesuffix(b"\n")
    replace_bytes(path, b"".join(lines))
    old = snapshot(directory)
    with pytest.raises(JournalError):
        with Journal(directory, IDENTITY, resume=True):
            pass
    assert snapshot(directory) == old


def test_unterminated_complete_segment_header_is_not_exempt_from_chain_validation(tmp_path):
    directory = tmp_path / "search"
    with Journal(directory, IDENTITY):
        pass
    original = segments(directory)[0]
    header = json.loads(original.read_bytes())
    header["segment"] = 99
    interrupted = directory / "segments" / "00000002.jsonl"
    interrupted.write_bytes(resign(header).removesuffix(b"\n"))
    interrupted.chmod(0o400)
    old = snapshot(directory)
    with pytest.raises(JournalError, match="chain"):
        with Journal(directory, IDENTITY, resume=True):
            pass
    assert snapshot(directory) == old


@pytest.mark.parametrize("tail", [b"not-json", b'{"x":oops', b'{"x":"\\q',
                                  b'{"x":"\\u0z', b'{"x":1e+}', b'\xff'])
def test_malformed_tail_without_newline_is_not_treated_as_interruption(tmp_path, tail):
    directory = tmp_path / "search"
    with Journal(directory, IDENTITY):
        pass
    path = segments(directory)[0]
    replace_bytes(path, path.read_bytes() + tail)
    old = snapshot(directory)
    with pytest.raises(JournalError):
        with Journal(directory, IDENTITY, resume=True):
            pass
    assert snapshot(directory) == old


@pytest.mark.parametrize("tail", [b'{"x":tru', b'{"x":-', b'{"x":1e+', b'{"x":1.',
                                  b'{"x":"\\u00', b'{"x":"\\', b'{"x":"\xf0\x9f'])
def test_syntactically_incomplete_tail_remains_recoverable(tmp_path, tail):
    directory = tmp_path / "search"
    with Journal(directory, IDENTITY) as journal:
        committed = journal.append("owner_commit", {"revision": 1})
    path = segments(directory)[0]
    replace_bytes(path, path.read_bytes() + tail)
    old = path.read_bytes()
    with Journal(directory, IDENTITY, resume=True) as journal:
        assert journal.events == [committed]
        assert journal.torn_tails == [path.name]
    assert path.read_bytes() == old


@pytest.mark.parametrize("damage", ["missing", "checksum"])
@pytest.mark.parametrize("absolute_capture", [False, True])
def test_resume_authenticates_transitive_state_and_evaluation_references(tmp_path, damage, absolute_capture):
    directory = tmp_path / "search"
    with Journal(directory, IDENTITY) as journal:
        capture = journal.store_bytes(b"full-vector", suffix=".brch")
        if absolute_capture:
            capture = {**capture, "path": str(directory / capture["path"])}
        evaluation = journal.store({"cases": [{"capture": capture}]})
        state = journal.store({"evaluation": evaluation, "owners": ["case-1"]})
        journal.append("commit", {"state": state})
    capture_path = directory / capture["path"]
    if damage == "missing":
        capture_path.unlink()
    else:
        replace_bytes(capture_path, b"different-vector")
    old = snapshot(directory)
    with pytest.raises(JournalError, match=damage):
        with Journal(directory, IDENTITY, resume=True):
            pass
    assert snapshot(directory) == old


@pytest.mark.parametrize("digest", ["0" * 64, 0])
def test_resume_rechecks_digest_of_an_already_seen_path(tmp_path, digest):
    directory = tmp_path / "search"
    with Journal(directory, IDENTITY) as journal:
        reference = journal.store({"vector": [0]})
        journal.append("evaluation", {"result": reference})
        journal.append("commit", {"result": reference})
    segment = segments(directory)[0]
    lines = segment.read_bytes().splitlines(keepends=True)
    last = json.loads(lines[-1])
    last["data"]["result"] = {"path": str(directory / reference["path"]), "sha256": digest}
    lines[-1] = resign(last)
    replace_bytes(segment, b"".join(lines))
    with pytest.raises(JournalError, match="invalid or escaping payload reference"):
        with Journal(directory, IDENTITY, resume=True):
            pass
    assert segments(directory) == [segment]


def test_changing_checkpoints_skip_unchanged_reports_but_load_and_result_reopen(tmp_path, monkeypatch):
    directory = tmp_path / "search"
    with Journal(directory, IDENTITY) as journal:
        raw = b"ordered-vector" * 2048
        capture = journal.store_bytes(raw, suffix=".brch")
        report = {"cases": [{"capture": capture, "branches": [0, 1, 0],
                             "outcome": "normal"}], "diagnostic": "x" * 65536}
        result = journal.store(report, compress=True)
        state = {"pending": [{"evaluation": result}] * 3,
                 "clauses": [{"introduction": result}], "best_result": result}
        journal.append("checkpoint", {"state": journal.store(state)})
        tracked = {(directory / ref["path"]).name for ref in (result, capture)}
        opened = []
        real_open = Path.open

        def track_open(name, *args, **kwargs):
            if name.name in tracked:
                opened.append(name.name)
            return real_open(name, *args, **kwargs)

        monkeypatch.setattr(Path, "open", track_open)
        assert journal.store_bytes(raw, suffix=".brch") == capture
        journal.append('baseline', {'result': result})
        journal.append('evaluation', {'result': result})
        for index in range(3):
            next_state = journal.store({**state, "revision": index})
            journal.append("checkpoint", {"state": next_state})
        assert not opened
        assert journal.load(result) == report
        assert set(opened) == tracked
        opened.clear()
        journal.append("result", {"evaluation": result})
        assert set(opened) == tracked


def test_private_evaluation_authenticates_nested_evidence_independently(tmp_path):
    directory = tmp_path / 'search'
    with Journal(directory, IDENTITY) as journal:
        capture = journal.store_bytes(b'ordered-vector' * 2048, suffix='.brch')
        path = directory / capture['path']
        result = {'cases': [{'capture': {**capture, 'path': str(path)},
                             'branches': [1, 0, 1] * 12000}]}
        dependencies = {path.name}
        report = journal.store_evaluation(result, dependencies)
        dependencies.clear()
        assert report['sha256'] == hashlib.sha256(canonical(result)).hexdigest()
        journal.append('evaluation', {'result': report})
        state = journal.store({'future': [{'nested': (report,)}]})
        journal.append('checkpoint', {'state': state})
        replace_bytes(path, b'changed')
        for kind in ('publication', 'result'):
            with pytest.raises(JournalError, match='checksum'):
                journal.append(kind, {'state': state})
        with pytest.raises(JournalError, match='checksum'):
            journal.load(state)
        assert [event['kind'] for event in journal.events] == ['evaluation', 'checkpoint']
    with pytest.raises(JournalError, match='compressed|checksum'):
        with Journal(directory, IDENTITY, resume=True):
            pass
    assert len(segments(directory)) == 1


def test_private_evaluation_cannot_certify_an_unknown_capture(tmp_path):
    directory = tmp_path / 'search'
    with Journal(directory, IDENTITY) as journal:
        name = 'a' * 64 + '.brch'
        capture = {'path': 'payloads/' + name, 'sha256': 'a' * 64}
        report = journal.store_evaluation({'cases': [{'capture': capture}]}, {name})
        for kind in ('evaluation', 'checkpoint'):
            with pytest.raises(JournalError, match='missing'):
                journal.append(kind, {'result': report})
        assert not journal.events


def test_failed_incremental_walk_never_certifies_a_missing_child(tmp_path):
    with Journal(tmp_path / 'search', IDENTITY) as journal:
        leaf = journal.store_bytes(b'vector', suffix='.brch')
        report = journal.store({'capture': leaf})
        journal.append('checkpoint', {'result': report})
        missing = {'sha256': 'a' * 64, 'path': 'payloads/' + 'a' * 64 + '.brch'}
        new = journal.store({'nested': (report, missing)}, compress=True)
        for kind in ('evaluation', 'commit'):
            with pytest.raises(JournalError, match='missing'):
                journal.append(kind, {'result': new})
        assert len(journal.events) == 1


def test_incremental_append_authenticates_nonowned_payloads_on_first_use(tmp_path):
    output = tmp_path / 'search'
    with Journal(output, IDENTITY) as journal:
        capture = journal.store_bytes(b'vector', suffix='.brch')
    # A durable orphan is not a current writer's output or recovered evidence.
    replace_bytes(output / capture['path'], b'tamper')
    with Journal(output, IDENTITY, resume=True) as journal:
        report = journal.store({'capture': capture})
        with pytest.raises(JournalError, match='checksum'):
            journal.append('evaluation', {'report': report})
        assert journal.events == []


@pytest.mark.parametrize("target", ["report", "manifest", "capture"])
@pytest.mark.parametrize("operation", ["append", "load", "resume"])
def test_warm_graph_rejects_same_size_same_mtime_transitive_edits(tmp_path, target, operation):
    directory = tmp_path / "search"
    with Journal(directory, IDENTITY) as journal:
        capture = journal.store_bytes(b"vector0", suffix=".brch")
        manifest = journal.store({"capture": capture, "label": "normal"})
        report = journal.store({"manifest": manifest, "outcome": "normal"})
        state = journal.store({"pending": [{"evaluation": report}]})
        journal.append("checkpoint", {"state": state})
        journal.append("checkpoint", {"state": state})
        path = directory / {"report": report, "manifest": manifest, "capture": capture}[target]["path"]
        before = path.stat()
        raw = path.read_bytes()
        changed = raw.replace(b"vector0", b"vector1") if target == "capture" else raw.replace(b"normal", b"target")
        assert changed != raw and len(changed) == len(raw)
        replace_bytes(path, changed)
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert path.stat().st_mtime_ns == before.st_mtime_ns
        if operation != "resume":
            events = list(journal.events)
            with pytest.raises(JournalError, match="checksum"):
                if operation == "append":
                    journal.append("result", {"state": state})
                else:
                    journal.load(state)
            assert journal.events == events
    if operation == "resume":
        old = snapshot(directory)
        with pytest.raises(JournalError, match="checksum"):
            with Journal(directory, IDENTITY, resume=True):
                pass
        assert snapshot(directory) == old


@pytest.mark.parametrize("raw", [b'{"cases":[],"cases":[]}', b'{"cases":[{"x":1,"x":2}]}',
                                b'{"value":NaN}'])
def test_dependency_graph_cannot_bypass_strict_json_validation(tmp_path, raw):
    with Journal(tmp_path / "search", IDENTITY) as journal:
        valid = journal.store({"cases": []})
        journal.append("checkpoint", {"result": valid})
        malformed = journal.store_bytes(raw, suffix=".json")
        for _ in range(2):
            with pytest.raises(JournalError, match="duplicate JSON key|invalid JSON constant"):
                journal.append("commit", {"result": malformed})
        assert len(journal.events) == 1


def test_load_after_resume_reauthenticates_transitive_evidence(tmp_path):
    directory = tmp_path / "search"
    with Journal(directory, IDENTITY) as journal:
        capture = journal.store_bytes(b"vector", suffix=".brch")
        result = journal.store({"capture": capture})
        journal.append("evaluation", {"result": result})
    with Journal(directory, IDENTITY, resume=True) as journal:
        replace_bytes(directory / capture["path"], b"tamper")
        with pytest.raises(JournalError, match="checksum"):
            journal.load(result)


def test_load_and_append_reject_dangling_nested_evidence(tmp_path):
    directory = tmp_path / "search"
    with Journal(directory, IDENTITY) as journal:
        capture = journal.store_bytes(b"capture", suffix=".brch")
        state = journal.store({"evaluation": {"captures": [capture]}})
        (directory / capture["path"]).unlink()
        with pytest.raises(JournalError, match="missing"):
            journal.load(state)
        with pytest.raises(JournalError, match="missing"):
            journal.append("publication", {"state": state})
        assert journal.events == []


@pytest.mark.parametrize('kind', ['hardlink', 'symlink'])
def test_linked_payloads_keep_content_identity_on_resume(tmp_path, kind):
    directory = tmp_path / 'search'
    directory.mkdir(mode=0o755)
    with Journal(directory, IDENTITY) as journal:
        reference = journal.store({'vector': [1, 0]})
        journal.append('commit', {'result': reference})
    path = directory / reference['path']
    external = tmp_path / 'shared.json'
    path.rename(external)
    external.chmod(0o644)
    if kind == 'hardlink':
        path.hardlink_to(external)
    else:
        path.symlink_to(external)
    with Journal(directory, IDENTITY, resume=True) as journal:
        assert journal.load(reference)['vector'] == [1, 0]
        journal.append('result', {'result': reference})
    external.write_text('{}')
    with pytest.raises(JournalError, match='checksum'):
        with Journal(directory, IDENTITY, resume=True):
            pytest.fail('corrupt shared evidence admitted')


def test_overwrite_only_replaces_owned_journal_after_lock(tmp_path):
    output = tmp_path / 'search'
    cache = tmp_path / 'cache'
    cache.mkdir()
    output.mkdir()
    (output / 'cache').symlink_to(cache, target_is_directory=True)
    (cache / 'saved').write_bytes(b'warm')
    new = {'dataset': 'new'}
    with Journal(output, IDENTITY) as journal:
        reference = journal.store({'vector': [0]})
        journal.append('commit', {'result': reference})
        with pytest.raises(JournalError, match='active writer'):
            with Journal(output, new, overwrite=True):
                pytest.fail('active writer overwritten')
    unrelated = output / 'notes.txt'
    unrelated.write_text('keep')
    with pytest.raises(FileExistsError):
        with Journal(output, new):
            pytest.fail('occupied output overwritten')
    with pytest.raises(ValueError, match='mutually exclusive'):
        Journal(output, new, resume=True, overwrite=True)
    assert (output / reference['path']).exists()
    with Journal(output, new, overwrite=True) as journal:
        journal.append('proposal', {'number': 1})
    assert not (output / reference['path']).exists()
    assert unrelated.read_text() == 'keep'
    assert (output / 'cache' / 'saved').read_bytes() == b'warm'
    with Journal(output, new, resume=True) as journal:
        assert [event['kind'] for event in journal.events] == ['proposal']


def test_payload_replace_failure_does_not_publish_partial_evidence(tmp_path, monkeypatch):
    output = tmp_path / 'search'
    with Journal(output, IDENTITY) as journal:
        journal.append('commit', {'number': 1})
        def failed_replace(source, destination):
            assert Path(source).read_bytes() == b'complete'
            raise OSError('failed publication')
        with monkeypatch.context() as patch:
            patch.setattr(os, 'replace', failed_replace)
            with pytest.raises(OSError, match='failed publication'):
                journal.store_bytes(b'complete')
        assert not list((output / 'payloads').iterdir())
        with pytest.raises(RuntimeError, match='healthy'):
            journal.append('commit', {'number': 2})
    with Journal(output, IDENTITY, resume=True) as journal:
        assert [event['data']['number'] for event in journal.events] == [1]


def test_resume_reads_each_dependency_once_without_resync(tmp_path, monkeypatch):
    output = tmp_path / 'search'
    with Journal(output, IDENTITY) as journal:
        leaf = journal.store_bytes(b'large' * 2048, suffix='.brch')
        report = journal.store({'capture': leaf, 'vector': [1] * 40000}, compress=True)
        journal.append('evaluation', {'result': report})
        journal.append('commit', {'result': report, 'capture': leaf})
    expected = {output / 'identity.json', *segments(output), output / leaf['path'], output / report['path']}
    opened = []
    original = Path.open
    def counted(path, *args, **kwargs):
        if path in expected:
            opened.append(path)
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', counted)
    monkeypatch.setattr(os, 'fsync', lambda _: pytest.fail('re-syncing recovered evidence'))
    with Journal(output, IDENTITY, resume=True) as journal:
        assert [event['kind'] for event in journal.events] == ['evaluation', 'commit']
        assert sorted(opened) == sorted(expected)
