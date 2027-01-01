"""Host-prepared GPE static facts, projected through the staged analysis reader."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time

from binradar.native_exec import cached_sha256
from binradar.gpe_generation import _output_lock

from .analysis import _frozen, _public_procedure, _view, prepare_analysis
from .context import canonical
from .dataset import sha256

_VERSION = 'gpe-static-context-v1'
# Small process-local index of immutable saved views, never live backend/session state.
# Paths identify the active source owner; ELF/site/schema identify reusable semantics.
_STATIC_VIEWS = OrderedDict()


class FrozenContext:
    """A bounded, read-only adapter for authenticated staged procedure views."""

    def __init__(self, root, generation, records, diagnostic=None):
        self.root = root
        self.binary = 'original'
        manifest = generation.manifest
        self.dataset_id = generation.generation_id
        self.manifest = {'artifacts': {'original.orig': {
            'sha256': manifest['run']['identity']['original_sha256']}},
            'patch': {'location': manifest['site']['address'], 'destination': generation.destination},
            'analysis': records}
        if diagnostic is not None:
            self.manifest['artifacts']['trace/qasan.log'] = diagnostic
        self.procedures, self.sites = _frozen(self)
        for site in self.sites.values():
            if 'limitation' in site:
                site['limitation'] = 'Frozen containing procedure unavailable'
        self.versions = sorted({(str(record.get('backend_version') or 'unavailable')[:64],
                                 str(record.get('rea_version') or 'unavailable')[:64]) for record in records})

    def _verify(self, record):
        path = self.root / record['path']
        if sha256(path) != record['sha256']:
            raise ValueError('frozen static identity mismatch')
        return path

    def diagnostic(self):
        from .evidence import poc_diagnostic
        value = poc_diagnostic(self)
        return {key: value[key] for key in ('status', 'role', 'summary_scope', 'address_domain',
            'error', 'error_truncated', 'reported_address', 'reported_pc', 'access',
            'fault_stack', 'stack_truncated', 'source_truncated')}

    def inventory(self):
        return {'format': _VERSION, 'analysis_versions': self.versions,
                'availability': 'available' if self.procedures else 'unavailable',
                'procedures': [_public_procedure(key, value) for key, value in self.procedures.items()],
                'sites': self.sites,
                'same_procedure': bool(self.sites.get('patch', {}).get('procedure_id')) and
                    self.sites['patch']['procedure_id'] == self.sites.get('destination', {}).get('procedure_id')}

    def view(self, procedure_id, view, *, site=None, offset=0, window=None, facet=None, address=None):
        try:
            result = _view(self, self.procedures, self.sites, procedure_id, view, site, window, offset, facet, address)
        except ValueError:
            return {'procedure_id': procedure_id, 'view': view, 'availability': 'unavailable',
                    'complete': False, 'note': 'Frozen view exceeds presentation limit or is unavailable',
                    'next_offset': None}
        if result['availability'] != 'available':
            result['note'] = 'Host-frozen static view unavailable'
        # Staged pages already cap UTF-8 text and record count. Apply a final
        # envelope ceiling as records can themselves contain long saved labels.
        if len(canonical(result)) > 32768:
            return {'procedure_id': procedure_id, 'view': view, 'availability': 'unavailable',
                    'complete': False, 'note': 'Frozen view exceeds presentation limit', 'next_offset': None}
        return result


@contextmanager
def _shared_writer(root, deadline, check):
    while True:
        if check is not None:
            check()
        owner = _output_lock(root)
        try:
            owner.__enter__()
        except ValueError:  # another host owns the stable sibling lock
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('static cache writer deadline') from None
            time.sleep(min(.05, remaining))
            continue
        try:
            yield
        finally:
            owner.__exit__(None, None, None)
        return


def _publish_shared(shared, binding, root, records, deadline, check):
    # Backend work is never under this lock: only bounded immutable role snapshots.
    with _shared_writer(shared, deadline, check):
        shared.mkdir(mode=0o700, parents=True, exist_ok=True)
        for role in ('patch', 'destination'):
            selected = [record for record in records if record.get('function_id') == role]
            if not selected:
                continue
            role_root = shared / (role + '-' + hex(selected[0]['requested_address']))
            if role_root.exists():
                frozen = json.loads((role_root / 'records.json').read_bytes())
                if frozen['binding'] != binding:
                    raise ValueError('shared frozen static binding mismatch')
                for record in frozen['records']:
                    if sha256(role_root / record['path']) != record['sha256']:
                        raise ValueError('shared frozen static identity mismatch')
                continue
            with tempfile.TemporaryDirectory(prefix='.static-role-', dir=shared) as directory:
                staged = Path(directory)
                for record in selected:
                    target = staged / record['path']
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(root / record['path'], target)
                    target.chmod(0o600)
                receipt = staged / 'records.json'
                receipt.write_bytes(canonical({'binding': binding, 'records': selected}) + b'\n')
                receipt.chmod(0o600)
                staged.rename(role_root)


def prepare(session, *, deadline, check=None, rea=None):
    """Freeze once per original/site/action; only the LLM host calls this function."""
    if check is not None:
        check()
    cached = getattr(session, '_static_context', None)
    if cached is not None or getattr(session, '_static_unavailable', False):
        return cached
    manifest = session.generation.manifest or {}
    source = getattr(session, 'static_source', None)
    if source is None or not manifest.get('run', {}).get('identity', {}).get('binary'):
        return None
    identity = manifest['run']['identity']
    binding = {'format': _VERSION, 'original_sha256': identity['original_sha256'],
               'site': manifest['site']['address'], 'action': session.generation.destination}
    rea = rea or getattr(session, '_rea', None) or getattr(session, 'rea', None)
    cache_key = (str(Path(source).resolve()), identity['original_sha256'], binding['site'], _VERSION, rea)
    shared = getattr(session, '_static_cache_dir', None)
    cache_binding = {'format': _VERSION, 'original_sha256': identity['original_sha256'],
                     'site': binding['site'], 'source': cache_key[0], 'rea': str(rea) if rea else None}
    shared = (Path(shared) / hashlib.sha256(canonical(cache_binding)).hexdigest()) if shared is not None else None
    root = session.output / 'static-context'
    saved = root / 'context.json'
    try:
        if saved.exists():
            document = json.loads(saved.read_bytes())
            if document['binding'] != binding:
                raise ValueError('static context belongs to another original/site/action')
            context = FrozenContext(root, session.generation, document['records'], document.get('diagnostic'))
        else:
            remaining = int(deadline - time.monotonic())
            if remaining < 1:
                return None
            original = Path(source) / (identity['binary'] + '.orig')
            session.output.mkdir(mode=0o700, parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='.static-context-', dir=session.output) as directory:
                temporary = Path(directory)
                addresses = {'patch': binding['site']}
                if binding['action']:
                    addresses['destination'] = binding['action']
                reusable = _STATIC_VIEWS.get(cache_key, {})
                reused = []
                for role, address in tuple(addresses.items()):
                    prior = None
                    if shared is not None:
                        prior_root = shared / (role + '-' + hex(address))
                        receipt = prior_root / 'records.json'
                        if receipt.exists():
                            frozen = json.loads(receipt.read_bytes())
                            if frozen['binding'] != cache_binding:
                                raise ValueError('shared frozen static binding mismatch')
                            prior = prior_root, frozen['records']
                    if prior is None:
                        prior = reusable.get((role, address))
                    if prior is None:
                        continue
                    prior_root, prior_records = prior
                    # Reauthenticate the actual frozen evidence, never a stat or source-code hash.
                    for record in prior_records:
                        path = prior_root / record['path']
                        if sha256(path) != record['sha256']:
                            raise ValueError('cached frozen static identity mismatch')
                    reused.extend((prior_root, record) for record in prior_records)
                    del addresses[role]
                if addresses and cached_sha256(original) != identity['original_sha256']:
                    raise ValueError('static original identity mismatch')
                records = (prepare_analysis(temporary, original, addresses,
                    rea=rea, provider='ghidra', timeout=min(900, remaining),
                    query_timeout=min(120, remaining), artifact_hash=identity['original_sha256'],
                    deadline=deadline, check=check) if addresses else [])
                for prior_root, record in reused:
                    target = temporary / record['path']
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(prior_root / record['path'], target)
                    target.chmod(0o600)
                    records.append(record)
                diagnostic = None
                log = Path(source) / 'trace/qasan.log'
                if log.is_file():
                    with log.open('rb') as stream:
                        payload = stream.read(65537)
                    frozen_log = temporary / 'poc-qasan.log'
                    frozen_log.write_bytes(payload)
                    frozen_log.chmod(0o600)
                    diagnostic = {'path': frozen_log.name, 'sha256': hashlib.sha256(payload).hexdigest()}
                document = {'binding': binding, 'records': records, 'diagnostic': diagnostic}
                staged = temporary / saved.name
                staged.write_bytes(canonical(document) + b'\n')
                staged.chmod(0o600)
                context = FrozenContext(temporary, session.generation, records, diagnostic)
                if check is not None:
                    check()
                # Older interrupted builds wrote directly into the final root.
                # Replace only that incomplete owned output, never a saved binding.
                if root.exists():
                    shutil.rmtree(root)
                temporary.rename(root)
                context.root = root
        if shared is not None:
            _publish_shared(shared, cache_binding, root, document['records'], deadline, check)
    except (OSError, ValueError, KeyError, TimeoutError, RuntimeError, EOFError):
        if check is not None:
            check()
        # Backend/private path diagnostics never cross the model boundary.
        session._static_unavailable = True
        return None
    roles = _STATIC_VIEWS.setdefault(cache_key, OrderedDict())
    for role in ('patch', 'destination'):
        selected = tuple(record for record in document['records'] if record.get('function_id') == role)
        if selected:
            roles[(role, selected[0]['requested_address'])] = (root, selected)
    while len(roles) > 32:
        roles.popitem(last=False)
    _STATIC_VIEWS.move_to_end(cache_key)
    while len(_STATIC_VIEWS) > 16:
        _STATIC_VIEWS.popitem(last=False)
    session._static_context = context
    return context
