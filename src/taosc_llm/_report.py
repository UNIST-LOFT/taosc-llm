"""Canonical evaluation bytes shared by identity, storage and publication."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import orjson

from .dataset import canonical


def _plain(container, arrays, depth=0) -> bool:
    # orjson also accepts e.g. datetimes, enums and raw JSON fragments, and
    # silently turns nonfinite floats into null. Only use its common subset.
    # Bound recursion here; the canonical encoder handles cycles and deep data.
    if depth == 64:
        return False
    kind = type(container)
    if kind is dict:
        for key in container:
            if type(key) is not str:
                return False
        values = container.values()
    elif kind is list or kind is tuple:
        # Reports refer to the same full branch arrays through captures,
        # baselines and predictions. Only remember completed walks, not cycles.
        if len(container) >= 256 and id(container) in arrays:
            return True
        values = container
    else:
        return False
    for value in values:
        kind = type(value)
        if kind is str or kind is int or value is None or kind is bool:
            continue
        if not _plain(value, arrays, depth + 1):
            return False
    if values is container and len(container) >= 256:
        arrays.add(id(container))
    return True


@dataclass(frozen=True, slots=True)
class EncodedReport:
    data: bytes
    # Only bytes produced by the fast encoder are known to contain no floats
    # or oversized integers (which orjson.loads could silently round).
    fast: bool = False

    @classmethod
    def encode(cls, value: object, *, _checked_arrays=None) -> EncodedReport:
        if _plain(value, set() if _checked_arrays is None else _checked_arrays):
            try:
                data = orjson.dumps(value, option=orjson.OPT_SORT_KEYS)
            except orjson.JSONEncodeError:
                pass  # Out-of-range integers and unpaired surrogates, for example.
            else:
                # ensure_ascii=True escapes DEL too, even though it is ASCII.
                if data.isascii() and b'\x7f' not in data:
                    return cls(data, True)
        return cls(canonical(value))

    def decode(self) -> dict:
        return orjson.loads(self.data) if self.fast else json.loads(self.data)


def encode_report(value: object) -> bytes:
    return EncodedReport.encode(value).data


def finalize_report(result: dict, *, _checked_arrays=None) -> EncodedReport:
    """Bind result_id to the report without that field; encode cases only once."""
    before = EncodedReport.encode({k: v for k, v in result.items() if k < 'result_id'},
                                  _checked_arrays=_checked_arrays)
    after = EncodedReport.encode({k: v for k, v in result.items() if k > 'result_id'})
    # Splice at a known top-level boundary, never by searching report text.
    prefix = memoryview(before.data)[:-1]
    suffix = memoryview(after.data)[1:]
    digest = hashlib.sha256(prefix)
    if len(prefix) > 1 and len(suffix) > 1:
        digest.update(b',')
    digest.update(suffix)
    result['result_id'] = identity = digest.hexdigest()
    data = b''.join((prefix, b',' if len(prefix) > 1 else b'', b'"result_id":"',
                     identity.encode(), b'"', b',' if len(suffix) > 1 else b'', suffix))
    return EncodedReport(data, before.fast and after.fast)
