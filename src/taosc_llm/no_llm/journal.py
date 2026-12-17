"""Private, single-writer, append-only search evidence storage.

Events have no implicit transaction semantics: only the engine interprets commits.
Every resume seals the exact bytes of the preceding segment in a new header,
including any uncommitted final partial line. No existing file is rewritten.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import tempfile
import zlib
from pathlib import Path
from threading import get_native_id

from .._report import encode_report
from binradar.binradar_capture import MAX_COMPRESSED_CAPTURE_BYTES, decompress_capture_bytes, encode_capture_bytes


class JournalError(ValueError):
    """Invalid identity, evidence, journal structure, or storage boundary."""


_PAYLOAD_PATH = re.compile(r"payloads/([0-9a-f]{64})\.[A-Za-z0-9][A-Za-z0-9._-]{0,31}")
_MIN_JSON_COMPRESSION = 64 * 1024
_MAX_JSON_COMPRESSION = 512 * 1024 * 1024
_COMPRESSED = (".json.zlib", ".brch.zlib")


def _inflate(name: str, data: bytes) -> bytes:
    try:
        if name.endswith(".brch.zlib"):
            return decompress_capture_bytes(data)
        decoder = zlib.decompressobj()
        raw = decoder.decompress(data, _MAX_JSON_COMPRESSION + 1)
    except (ValueError, zlib.error) as exc:
        raise JournalError("invalid compressed journal payload") from exc
    if not decoder.eof or decoder.unused_data or len(raw) > _MAX_JSON_COMPRESSION:
        raise JournalError("invalid compressed journal payload")
    return raw


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("utf-8")


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _decode(data: bytes) -> dict:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise JournalError("duplicate JSON key")
            result[key] = value
        return result

    try:
        value = json.loads(data, object_pairs_hook=pairs,
                           parse_constant=lambda value: (_ for _ in ()).throw(
                               JournalError(f"invalid JSON constant: {value}")))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise JournalError("invalid journal JSON") from exc
    if not isinstance(value, dict):
        raise JournalError("journal JSON must be an object")
    return value


def _checked(record: dict) -> str:
    checksum = record.get("sha256")
    unsigned = {key: value for key, value in record.items() if key != "sha256"}
    if not isinstance(checksum, str) or checksum != _digest(_canonical(unsigned)):
        raise JournalError("journal checksum mismatch")
    return checksum


def _signed(record: dict) -> dict:
    return {**record, "sha256": _digest(_canonical(record))}


def _write_all(fd: int, data: bytes) -> None:
    remaining = memoryview(data)
    while remaining:
        written = os.write(fd, remaining)
        if written <= 0:
            raise OSError("short journal write")
        remaining = remaining[written:]


def _publish(path: Path, data: bytes) -> None:
    fd, temporary = tempfile.mkstemp(prefix='.pending-', dir=path.parent)
    try:
        try:
            _write_all(fd, data)
        finally:
            os.close(fd)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


class Journal:
    """One local writer, with atomic payloads and a recoverable JSONL tail.

    The directory lock covers creation, resume and explicit replacement. Only
    complete events populate ``events``; ``torn_tails`` names pending writes.
    """

    def __init__(self, directory: Path, identity: dict, *, resume: bool = False,
                 overwrite: bool = False):
        if not isinstance(identity, dict):
            raise TypeError('journal identity must be a dict')
        if resume and overwrite:
            raise ValueError('resume and overwrite are mutually exclusive')
        self.directory = Path(directory).resolve()
        if overwrite and self.directory == self.directory.parent:
            raise ValueError('cannot overwrite the filesystem root')
        self._identity_bytes = _canonical(identity)
        self.identity = _decode(self._identity_bytes)
        self.resume = resume
        self.overwrite = overwrite
        self.events: list[dict] = []
        self.torn_tails: list[str] = []
        self._segments = self.directory / 'segments'
        self._payloads = self.directory / 'payloads'
        self._root_fd = self._segment = None
        self._entered = self._poisoned = False
        self._seq = 0
        self._chain = ''
        self._verified: set[str] = set()
        self._dependency_graph: dict[str, tuple[str, ...]] = {}
        self._encoded_digests: dict[str, str] = {}
        self.legacy_identity = None

    def _new_output(self, identity: Path) -> None:
        if self.overwrite:
            # Never remove the output root, its cache, or unrelated entries.
            # Unlink a symlink rather than recursively clearing its target.
            for path in (identity, self._segments, self._payloads, self.directory / '.writer.lock'):
                if path.is_symlink() or not path.is_dir():
                    path.unlink(missing_ok=True)
                else:
                    shutil.rmtree(path)
        elif any(path.name != 'cache' or not path.is_dir() for path in self.directory.iterdir()):
            raise FileExistsError('output is not a new no-LLM journal directory')

    def __enter__(self) -> Journal:
        if self._entered:
            raise RuntimeError('a Journal context cannot be entered twice')
        self._entered = True
        if not self.resume:
            self.directory.mkdir(parents=True, exist_ok=True)
        self._root_fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY)
        created = []
        try:
            try:
                fcntl.flock(self._root_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise JournalError('journal already has an active writer') from exc
            identity = self.directory / 'identity.json'
            if self.resume:
                header = _decode(identity.read_bytes())
                self._validate_identity(header)
                if not self._payloads.is_dir():
                    raise JournalError('missing journal payload directory')
                previous, number, torn = self._replay(header['sha256'])
            else:
                self._new_output(identity)
                for path in (self._segments, self._payloads):
                    path.mkdir()
                    created.append(path)
                header = _signed({'schema': 1, 'identity': self.identity})
                _publish(identity, _canonical(header) + b'\n')
                created.append(identity)
                self._chain = header['sha256']
                previous, number, torn = None, 1, None
            segment_header = _signed({'schema': 1, 'segment': number,
                                      'next_seq': self._seq + 1, 'prev': self._chain,
                                      'previous_segment_sha256': previous,
                                      'previous_torn_tail_sha256': torn})
            segment = self._segments / f'{number:08d}.jsonl'
            self._segment = segment.open('xb', buffering=0)
            created.append(segment)
            _write_all(self._segment.fileno(), _canonical(segment_header) + b'\n')
            self._chain = segment_header['sha256']
            self._writer = get_native_id()
            return self
        except BaseException:
            try:
                for path in reversed(created):
                    if path.is_dir():
                        path.rmdir()
                    else:
                        path.unlink(missing_ok=True)
            finally:
                self._close()
            raise

    def _validate_identity(self, header: dict) -> None:
        _checked(header)
        if (set(header) != {'schema', 'identity', 'sha256'}
                or type(header['schema']) is not int or header['schema'] != 1
                or not isinstance(header['identity'], dict)):
            raise JournalError('unsupported journal identity schema')
        saved = header['identity']
        if saved.get('final_admission_policy') != self.identity.get('final_admission_policy'):
            raise JournalError('journal identity mismatch: final admission policy changed; start a fresh output')
        if saved.get('atom_policy_version') != self.identity.get('atom_policy_version'):
            raise JournalError('journal identity mismatch: atom policy changed; start a fresh output')
        if _canonical(saved) == self._identity_bytes:
            return
        from .backend import _versioned_session
        if _canonical(_versioned_session(saved)) != self._identity_bytes:
            raise JournalError('journal identity mismatch')
        self.legacy_identity = saved

    def _replay(self, initial: str) -> tuple[str | None, int, str | None]:
        names = sorted(path.name for path in self._segments.iterdir())
        self._chain = initial
        previous = torn = None
        for number, name in enumerate(names, 1):
            if name != f"{number:08d}.jsonl":
                raise JournalError("invalid or missing journal segment")
            raw = (self._segments / name).read_bytes()
            checksum = _digest(raw)
            lines = raw.split(b"\n")
            expected = {"schema": 1, "segment": number, "next_seq": self._seq + 1,
                        "prev": self._chain, "previous_segment_sha256": previous,
                        "previous_torn_tail_sha256": torn}
            if len(lines) < 2:
                # A kill can interrupt the first write of a new segment, too.
                # Its exact bytes become part of the next segment's recovery link.
                header = self._check_torn(raw)
                if header is not None:
                    self._segment_header(header, expected)
                self.torn_tails.append(name)
                previous = torn = checksum
                continue
            header = _decode(lines[0])
            self._segment_header(header, expected)
            self._chain = header["sha256"]
            for line in lines[1:-1]:
                record = _decode(line)
                self._event(record)
                self.events.append(record)
                self._seq += 1
                self._chain = record["sha256"]
            tail = lines[-1]
            if tail:
                pending = self._check_torn(tail)
                if pending is not None:
                    self._event(pending)
                self.torn_tails.append(name)
            previous = checksum
            torn = _digest(tail) if tail else None
        if not names:
            raise JournalError("journal has no initial segment")
        return previous, len(names) + 1, torn

    @staticmethod
    def _segment_header(header: dict, expected: dict) -> None:
        _checked(header)
        if (any(type(header.get(key)) is not int for key in ("schema", "segment", "next_seq"))
                or {key: value for key, value in header.items() if key != "sha256"} != expected):
            raise JournalError("journal segment chain mismatch")

    def _event(self, record: dict) -> None:
        _checked(record)
        if (set(record) != {"seq", "kind", "data", "prev", "sha256"}
                or type(record["seq"]) is not int or record["seq"] != self._seq + 1
                or record["prev"] != self._chain or not isinstance(record["kind"], str)
                or not record["kind"] or not isinstance(record["data"], dict)):
            raise JournalError("journal event sequence or structure mismatch")
        self._references(record["data"], incremental=True)

    @staticmethod
    def _check_torn(tail: bytes) -> dict | None:
        # Only a valid JSON prefix can be a torn write. Garbage without a final
        # newline is corruption, not permission to skip an unauthenticated row.
        partial_utf8 = False
        try:
            text = tail.decode("utf-8")
        except UnicodeDecodeError as exc:
            if exc.reason != "unexpected end of data" or exc.end != len(tail):
                raise JournalError("invalid journal UTF-8") from exc
            text = tail[:exc.start].decode("utf-8")
            partial_utf8 = True
            if not text:
                return None
        try:
            json.loads(text)
        except json.JSONDecodeError as exc:
            remaining = text[exc.pos:]
            incomplete_string = exc.msg.startswith("Unterminated string")
            incomplete = (
                incomplete_string
                or (exc.pos == len(text) and exc.msg in {
                    "Expecting value", "Expecting ',' delimiter", "Expecting ':' delimiter",
                    "Expecting property name enclosed in double quotes"})
                or (exc.msg == "Expecting value" and remaining in {
                    "t", "tr", "tru", "f", "fa", "fal", "fals", "n", "nu", "nul", "-"})
                or (exc.msg == "Expecting ',' delimiter"
                    and re.fullmatch(r"(?:\.|[eE][+-]?)", remaining) is not None)
                or (exc.msg == "Invalid \\uXXXX escape"
                    and re.fullmatch(r"u[0-9a-fA-F]{0,3}", remaining) is not None)
            )
            if incomplete and (not partial_utf8 or incomplete_string):
                return None
            raise JournalError("malformed final journal record") from exc
        if partial_utf8:
            raise JournalError("invalid trailing journal UTF-8")
        return _decode(tail)

    def _require_active(self) -> None:
        if self._segment is None or self._poisoned:
            raise RuntimeError('journal is not an active healthy writer')
        if get_native_id() != self._writer:
            raise RuntimeError('journal must be used by its original writer thread')

    def append(self, kind: str, data: dict) -> dict:
        """Publish an event only after all referenced payloads are in place."""
        self._require_active()
        if not isinstance(kind, str) or not kind or not isinstance(data, dict):
            raise TypeError("journal events require a nonempty kind and dict data")
        record = _signed({"seq": self._seq + 1, "kind": kind,
                          "data": _decode(_canonical(data)), "prev": self._chain})
        self._references(record['data'], incremental=kind in ('baseline', 'evaluation', 'checkpoint', 'commit'))
        encoded = _canonical(record)
        try:
            _write_all(self._segment.fileno(), encoded + b"\n")
        except BaseException:
            self._poisoned = True
            raise
        self._seq += 1
        self._chain = record["sha256"]
        self.events.append(record)
        return _decode(encoded)

    @staticmethod
    def _reference(path, digest) -> str:
        match = _PAYLOAD_PATH.fullmatch(path) if isinstance(path, str) else None
        if match is None or not isinstance(digest, str) or match[1] != digest:
            raise JournalError("invalid or escaping payload reference")
        return path[len("payloads/"):]

    def _load_bytes(self, name: str, digest: str) -> bytes:
        path = self._payloads / name
        try:
            if name.endswith(_COMPRESSED):
                limit = MAX_COMPRESSED_CAPTURE_BYTES if name.endswith('.brch.zlib') else _MAX_JSON_COMPRESSION
                if path.stat().st_size > limit:
                    raise JournalError('oversized compressed journal payload')
            data = path.read_bytes()
        except OSError as exc:
            raise JournalError('missing journal payload') from exc
        if name.endswith(_COMPRESSED):
            # Subsequent graph walks can verify the stored form without
            # repeatedly inflating or parsing an already checked payload.
            checksum = _digest(data)
            if checksum != self._encoded_digests.get(name, checksum):
                raise JournalError('payload checksum mismatch')
            data = _inflate(name, data)
            if _digest(data) != digest:
                raise JournalError('decoded payload checksum mismatch')
            self._encoded_digests[name] = checksum
        elif _digest(data) != digest:
            raise JournalError('payload checksum mismatch')
        return data

    def _references(self, value: dict, *, incremental: bool = False) -> None:
        owned_prefix = str(self._payloads) + '/'
        pending = list(self._dependencies(value, owned_prefix))
        seen = set()
        while pending:
            name = pending.pop()
            if name in seen or (incremental and name in self._verified):
                continue
            seen.add(name)
            if name.endswith(('.json', '.json.zlib')) and name not in self._dependency_graph:
                payload = _decode(self._load_bytes(name, name[:64]))
                self._dependency_graph[name] = self._dependencies(payload, owned_prefix)
            else:
                self._verify_payload(name)
            pending.extend(self._dependency_graph.get(name, ()))
        if incremental:
            self._verified.update(seen)

    def _dependencies(self, node: dict | list, owned_prefix: str) -> tuple[str, ...]:
        names = {}
        pending = [node]
        while pending:
            node = pending.pop()
            if isinstance(node, dict):
                path = node.get("path")
                if isinstance(path, str):
                    if path.startswith(owned_prefix):
                        # Owned captures use absolute paths in case records.
                        path = "payloads/" + path[len(owned_prefix):]
                    if path.startswith("payloads/"):
                        # Validate every occurrence, including already seen
                        # names with a conflicting claimed digest.
                        names[self._reference(path, node.get("sha256"))] = None
                children = node.values()
            else:
                children = node
            pending.extend(child for child in children if isinstance(child, (dict, list, tuple)))
        return tuple(names)

    def _verify_payload(self, name: str) -> None:
        if name.endswith(_COMPRESSED) and name not in self._encoded_digests:
            self._load_bytes(name, name[:64])
            return
        try:
            checksum = hashlib.sha256()
            with (self._payloads / name).open('rb') as stream:
                while chunk := stream.read(1024 * 1024):
                    checksum.update(chunk)
        except OSError as exc:
            raise JournalError('missing journal payload') from exc
        if checksum.hexdigest() != self._encoded_digests.get(name, name[:64]):
            raise JournalError('payload checksum mismatch')

    def store(self, value: dict, *, compress: bool = False) -> dict:
        if not isinstance(value, dict):
            raise TypeError("journal JSON payload must be a dict")
        self._require_active()
        data = _canonical(value)
        dependencies = self._dependencies(value, str(self.directory / 'payloads') + '/')
        reference = self._store_json(data, compress)
        name = reference['path'][len('payloads/'):]
        self._dependency_graph[name] = dependencies
        if all(child in self._verified for child in dependencies):
            self._verified.add(name)
        else:
            self._verified.discard(name)
        return reference

    def store_evaluation(self, result: dict, dependencies: set[str]) -> dict:
        """Stage a private backend report with all preserved capture basenames.

        Only incremental appends may rely on the producer's complete set. Never
        seed the disk authentication graph from it: full walks discover edges
        independently from the stored report, including unfamiliar shapes.
        """
        if not isinstance(result, dict):
            raise TypeError("journal evaluation must be a dict")
        self._require_active()
        reference = self._store_json(encode_report(result), True)
        name = reference['path'][len('payloads/'):]
        if (name not in self._dependency_graph
                and dependencies.issubset(self._verified)):
            self._verified.add(name)
        return reference

    def _store_json(self, data: bytes, compress: bool) -> dict:
        digest = _digest(data)
        if compress and _MIN_JSON_COMPRESSION <= len(data) <= _MAX_JSON_COMPRESSION:
            encoded = zlib.compress(data, level=1)
            if len(encoded) < len(data):
                return self._store(encoded, '.json.zlib', digest)
        return self._store(data, '.json', digest)

    def public_json(self, reference: dict) -> dict:
        """Keep the selected evaluation readable by plain-JSON result consumers."""
        self._require_active()
        digest = reference["sha256"]
        name = self._reference(reference["path"], digest)
        if not name.endswith(".json.zlib"):
            return reference
        return self._store(self._load_bytes(name, digest), ".json", digest)

    def store_bytes(self, data: bytes, suffix: str = ".bin") -> dict:
        """Publish complete content-addressed bytes before an event can refer to them."""
        self._require_active()
        if not isinstance(data, bytes):
            raise TypeError("journal byte payload must be bytes")
        if (not isinstance(suffix, str) or suffix.endswith(_COMPRESSED)
                or not re.fullmatch(r"\.[A-Za-z0-9][A-Za-z0-9._-]{0,31}", suffix)):
            raise JournalError("unsafe payload suffix")
        digest = _digest(data)
        if suffix == ".brch":
            for extension in ('.brch.zlib', '.brch'):
                if digest + extension in self._verified:
                    return {'path': 'payloads/' + digest + extension, 'sha256': digest}
            suffix, data = encode_capture_bytes(data)
        return self._store(data, suffix, digest)

    def _store(self, data: bytes, suffix: str, digest: str) -> dict:
        name = digest + suffix
        path = self._payloads / name
        if path.exists():
            self._verify_payload(name)
        else:
            try:
                _publish(path, data)
            except BaseException:
                self._poisoned = True
                raise
            if suffix in _COMPRESSED:
                self._encoded_digests[name] = _digest(data)
        if not name.endswith(('.json', '.json.zlib')):
            self._verified.add(name)
        return {'path': 'payloads/' + name, 'sha256': digest}

    def load(self, reference: dict) -> dict:
        self._require_active()
        if not isinstance(reference, dict):
            raise JournalError("invalid payload reference")
        digest = reference.get("sha256")
        name = self._reference(reference.get("path"), digest)
        value = _decode(self._load_bytes(name, digest))
        self._references(value)
        return value

    def _close(self) -> None:
        try:
            if self._segment is not None:
                self._segment.close()
                self._segment = None
        finally:
            if self._root_fd is not None:
                os.close(self._root_fd)
                self._root_fd = None

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self._close()
