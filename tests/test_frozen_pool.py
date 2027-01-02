"""Frozen pool replacement and semantic receipt reuse with inert evidence only."""
import time

import pytest

from binradar.frozen_corpus import create_view
from taosc_llm.incremental.store import EvidencePool
from taosc_llm.incremental.warm import WarmRunner

from test_incremental_frozen import bound_generation, frozen_source
from test_incremental_warm import world  # noqa: F401


@pytest.mark.parametrize('obsolete', ['receipt', 'inventory', 'moved'])
def test_overwrite_ignores_obsolete_view_but_preserves_current_sources_and_writer(world, obsolete):
    world.commit(0)
    original = frozen_source(world)
    generation = bound_generation(world, original)
    replacement = create_view(original.source, world.root / 'replacement/frozen-view.json', cutoff_ms=1)
    current = bound_generation(world, replacement, destination=1)
    root = world.root / 'replaceable-pool'
    protected = {path: path.read_bytes() for path in (
        replacement.path, replacement.inventory_path, current.artifact,
        replacement.source / 'fixture.orig', world.run / 'minimized/0_input')}
    with EvidencePool(root, generation, create=True) as pool:
        pool.set_metadata('obsolete', True)
        if obsolete == 'moved':
            original.path.parent.rename(world.root / 'retired-view')
        else:
            (original.path if obsolete == 'receipt' else original.inventory_path).unlink()
        with pytest.raises(ValueError, match='active writer'):
            EvidencePool(root, current, overwrite=True)
        assert pool.metadata('obsolete') is True
    with EvidencePool(root, current, overwrite=True) as pool:
        assert pool.metadata('obsolete') is None
        assert pool.counts()['obligations'] == 0
        assert pool.frozen_view.binding == replacement.binding
        assert pool.metadata('frozen_view') == replacement.reference(root)
    assert all(path.read_bytes() == value for path, value in protected.items())


def test_same_semantic_view_relocates_persisted_reference_without_changing_epoch(world):
    world.commit(0, time_ms=1)
    world.commit(1, normal=True, time_ms=3)
    original = frozen_source(world)
    generation = bound_generation(world, original)
    root = world.root / 'relocatable-pool'
    with EvidencePool(root, generation, create=True) as pool:
        with WarmRunner(pool, world.run, deadline=time.monotonic() - 1) as runner:
            runner.drain()
        epoch = pool.seal()
    replacement = create_view(original.source, world.root / 'replacement/frozen-view.json', cutoff_ms=1)
    assert replacement.binding == original.binding
    assert replacement.reference(root) != original.reference(root)
    original.path.unlink()
    original.inventory_path.unlink()
    with EvidencePool(root, generation, frozen_view=replacement) as pool:
        assert pool.metadata('frozen_view') == replacement.reference(root)
        assert pool.seal().epoch_id == epoch.epoch_id
    with EvidencePool(root, generation, readonly=True) as pool:
        assert pool.frozen_view.path == replacement.path
        assert pool.epoch(epoch.epoch_id).as_dict() == epoch.as_dict()
    with EvidencePool(root, generation) as pool:
        with WarmRunner(pool, world.run, deadline=time.monotonic() - 1) as runner:
            assert runner.ingest() == []
            assert runner.summary()['states'] == {'unstarted-at-cutoff': 1}
        assert pool.seal().epoch_id == epoch.epoch_id
    different_cut = create_view(original.source, world.root / 'different-cut/frozen-view.json', cutoff_ms=2)
    assert different_cut.binding['input_digest'] == replacement.binding['input_digest']
    with pytest.raises(ValueError, match='frozen view binding'):
        EvidencePool(root, generation, frozen_view=different_cut)
    with EvidencePool(root, generation, readonly=True) as pool:
        assert pool.frozen_view.path == replacement.path
        assert pool.epoch(epoch.epoch_id).as_dict() == epoch.as_dict()


def test_overwrite_protects_current_physical_corpus_outside_frozen_source(world):
    world.commit(0)
    view = frozen_source(world)
    generation = bound_generation(world, view)
    original = (world.run / 'minimized/0_input').read_bytes()
    with pytest.raises(ValueError, match='overlaps'):
        EvidencePool(world.run, generation, overwrite=True)
    assert (world.run / 'minimized/0_input').read_bytes() == original
