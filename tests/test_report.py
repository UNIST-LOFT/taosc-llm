"""Canonical report identities and lossless retention at JSON boundaries."""
from datetime import date
import hashlib
import json

import orjson
import pytest

from taosc_llm._report import encode_report, finalize_report
from taosc_llm.dataset import canonical


@pytest.mark.parametrize('payload', [
    {'nested': [True, None, False, (0, -1, -(1 << 63), (1 << 64) - 1)],
     'controls': ''.join(map(chr, range(32))) + '\\"/'},
    {'delete': '\x7f', 'é': 'Ω', 'music': '\U0001d11e', 'lone': '\udfff'},
    {'large': 1 << 95, 'negative': -(1 << 100)},
    {'numbers': [1e-7, 1e20, -0.0, 5e-324]},
    {3: 'numeric keys', 12: 'sort numerically'},
])
def test_canonical_report_bytes_and_both_identities(payload):
    value = {'verified': False, 'cases': [{'report': payload, 'result_id': 'nested'}],
             'summary': {'status': 'ok'}, 'predicate': '"result_id":"embedded"'}
    original = canonical(value)
    assert encode_report(value) == original
    encoded = finalize_report(value)
    assert value['result_id'] == hashlib.sha256(original).hexdigest()
    assert encoded.data == encode_report(value) == canonical(value)
    assert encoded.decode() == json.loads(encoded.data)


@pytest.mark.parametrize('value,error', [
    (float('inf'), ValueError), (float('-inf'), ValueError), (float('nan'), ValueError),
    ({1: 'one', 'two': 2}, TypeError), (date(2023, 1, 1), TypeError),
    (orjson.Fragment(b'null'), TypeError),
])
def test_noncanonical_report_cannot_acquire_an_identity(value, error):
    report = {'cases': [{'report': value}]}
    with pytest.raises(error):
        encode_report(report)
    with pytest.raises(error):
        finalize_report(report)
    assert 'result_id' not in report


def test_cycle_keeps_canonical_rejection():
    report = {'cases': []}
    report['cases'].append(report)
    with pytest.raises(ValueError, match='Circular reference'):
        encode_report(report)
