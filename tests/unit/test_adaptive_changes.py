"""Decision logic, state pairing, and native scoring of adaptive photon batches."""

from dataclasses import replace

import numpy as np
import pytest

from radcounter.core.models.radiation import DetectorSpec, EmissionLine, IsotopeSpec
from radcounter.core.radiation import (
    CountRateState,
    EmbreeTransportBackend,
    MaterialTable,
    MultipleScatterModel,
    SourceSampleBatch,
    estimate_count_rate_changes,
)
from radcounter.core.radiation.adaptive import _critical_value, _refine
from radcounter.core.radiation.embree_native import native_embree_available

E = 661.657
CS = IsotopeSpec("Cs-137", (EmissionLine(E, 0.851),))
COUNTER = DetectorSpec(
    "test",
    [0, 400, 800],
    [80, 300, E],
    np.array([[180, 0], [110, 0], [0, 75]]) * 1e-6,
    [2, 3],
    dead_time_s=1e-5,
)
MODEL = MultipleScatterModel(histories=64, workers=1, cache_mib=0)
PROBES = np.array([[1, 0, 0], [0, 1, 0], [2, 0, 0]], dtype=float)


def test_only_unclear_probes_receive_new_photons_and_no_forced_sign():
    visits = []

    def draw(b, ids):
        visits.append((b, ids.tolist()))
        # Large positive, persistent cancellation, large negative. Add
        # a common fluctuation larger than any of these changes.
        pre = np.full(len(ids), 500 + 200 * (-1) ** b)
        delta = np.array([3, 0, -2]) + (0.2 if b % 2 else -0.2)
        return np.stack((pre, pre + delta[ids])), 64

    result = _refine(draw, 2, 3, np.array([[0, 1]]), 0, (4, 8, 16), 0.05)
    assert visits == [(i, [0, 1, 2] if i < 4 else [1]) for i in range(16)]
    np.testing.assert_array_equal(result.batches_per_probe, [4, 16, 4])
    np.testing.assert_array_equal(result.direction, [[1, 0, -1]])
    np.testing.assert_allclose(result.change_cps, [[3, 0, -2]], atol=1e-12)
    assert result.launched_histories == 16 * 64
    assert result.history_probe_pairs == 24 * 64
    assert _critical_value(3, 4, 0.05) > _critical_value(1, 4, 0.05)


def test_adaptive_integration_uses_common_endpoint_and_electronics_once():
    def draw(b, ids):
        values = np.array([23.0, 31.0, 23.0]) + (-1) ** b * np.array([2.0, 1.0, 3.0])
        return values[:, None], 1

    r = _refine(draw, 3, 1, np.array([[0, 1], [1, 2], [0, 2]]), 0.01, (8, 16), 0.05)
    np.testing.assert_allclose(r.rates_cps[:, 0], [23 / 1.23, 31 / 1.31, 23 / 1.23])
    np.testing.assert_array_equal(r.batches_per_probe, [16])
    np.testing.assert_array_equal(r.direction[:, 0], [1, -1, 0])
    assert r.change_cps[0, 0] + r.change_cps[1, 0] == pytest.approx(r.change_cps[2, 0])


def test_constant_samples_do_not_fabricate_confidence_in_small_change():
    def draw(b, ids):
        return np.array([[5.0], [5.000001]]), 2

    result = _refine(draw, 2, 1, np.array([[0, 1]]), 0, (4, 8), 0.05)
    assert result.direction.item() == 0
    assert result.batches_per_probe.item() == 8


def test_count_window_is_only_a_first_pass_screen():
    visits = []

    def draw(b, ids):
        visits.append((b, ids.tolist()))
        # At 20 s, a two-count/s difference on a 5 cps baseline is
        # conspicuous. The smaller changes merit additional paired draws.
        delta = np.array([2 + b, 0.2, 0.0]) + (-1) ** b * 0.02
        return np.stack([np.full(len(ids), 5.0), 5 + delta[ids]]), 50

    result = _refine(draw, 2, 3, np.array([[0, 1]]), 0, (4, 8), 0.05, window_s=20)
    assert visits == [(0, [0, 1, 2])] + [(i, [1, 2]) for i in range(1, 4)] + [
        (i, [2]) for i in range(4, 8)
    ]
    np.testing.assert_array_equal(result.batches_per_probe, [1, 4, 8])
    np.testing.assert_array_equal(result.half_width_cps.mask, [[True, False, False]])
    np.testing.assert_array_equal(result.direction, [[1, 1, 0]])
    np.testing.assert_allclose(result.change_cps, [[2.02, 0.2, 0]], atol=1e-12)


class Scene:
    scatter_state = (1, None)

    def photon_scene(self):
        return self, ("air",)


def states(scene):
    samples = SourceSampleBatch(
        [[0, 0, 0], [0, 0.5, 0], [0, 1.2, 0]], [5.0, 0.0, 0.0], [0, 0, 0], [1, 1, 2], [0, 1, 0]
    )
    return [
        CountRateState(scene, samples),
        CountRateState(scene, samples.with_activity_bq(np.array([3.0, 0.0, 2.0]))),
    ]


def test_reusing_source_buffers_cannot_change_the_previous_survey():
    sample = SourceSampleBatch([[0, 0, 0], [1, 0, 0]], [5.0, 0.0], [0, 0], [0, 1], [0, 0])
    scene = Scene()
    before = CountRateState(scene, sample)
    sample.activity_bq[:] = [3.0, 2.0]
    sample.positions_world_m[1, 1] = 2.5
    after = CountRateState(scene, sample)
    np.testing.assert_array_equal(before.samples.activity_bq, [5.0, 0.0])
    np.testing.assert_array_equal(before.samples.positions_world_m[1], [1, 0, 0])
    np.testing.assert_array_equal(after.samples.activity_bq, [3.0, 2.0])
    np.testing.assert_array_equal(after.samples.positions_world_m[1], [1, 2.5, 0])


def test_fixed_geometry_reweights_faces_and_includes_new_case(monkeypatch):
    history = []

    def kernel(self, transport, sites, locations, *args, scatter_only, **kwargs):
        history.append((len(sites), self.seed, scatter_only))
        p = np.zeros((len(sites), len(locations), 2))
        if not scatter_only:
            p[:, :, 1] = 0.1 if len(sites) == 2 else 0.4
        s = np.zeros_like(p)
        s[:, :, 0] = 0.02 + (self.seed % 3) * 0.0001
        return p, p + s

    monkeypatch.setattr(MultipleScatterModel, "kernel", kernel)
    result = estimate_count_rate_changes(
        states(Scene()), [(0, 1)], PROBES, [CS], COUNTER, MODEL, looks=(8,)
    )
    assert [n for n, _, _ in history] == [2, 1] * 8
    assert len({k for _, k, _ in history}) == 16
    assert sum(not skip for _, _, skip in history) == 2
    np.testing.assert_allclose(result.change_cps, 0.6, atol=0.002)
    assert (result.direction == 1).all()


def test_invalidated_state_and_invalid_contrasts():
    scene = Scene()
    pair = states(scene)
    for kwargs in ({"looks": (2, 2)}, {"looks": (1,)}, {"alpha": 0.0}):
        with pytest.raises(ValueError):
            estimate_count_rate_changes(pair, [(0, 1)], PROBES, [CS], COUNTER, MODEL, **kwargs)
    with pytest.raises(ValueError, match="indices"):
        estimate_count_rate_changes(pair, [(0, 2)], PROBES, [CS], COUNTER, MODEL)
    for seeds in ({(1, 0): 42}, {(1, 0): 42, (2, 0): 43}):
        with pytest.raises(ValueError, match="initial"):
            estimate_count_rate_changes(
                pair, [(0, 1)], PROBES, [CS], COUNTER, MODEL, initial_seeds=seeds
            )
    with pytest.raises(ValueError, match="window_s"):
        estimate_count_rate_changes(pair, [(0, 1)], PROBES, [CS], COUNTER, MODEL, window_s=0)
    scene.scatter_state = (2, None)
    with pytest.raises(RuntimeError, match="geometry"):
        estimate_count_rate_changes(pair, [(0, 1)], PROBES, [CS], COUNTER, MODEL)


@pytest.mark.skipif(not native_embree_available(), reason="requires native transport")
def test_native_subset_matches_full_and_cannot_poison_cached_primary():
    scene = EmbreeTransportBackend()
    scene.build_scene([], MaterialTable(()))
    model = replace(
        MODEL,
        cache_mib=8,
        world_bounds_m=((-5, -5, -5), (5, 5, 5)),
        paired_aperture=True,
        histories=4096,
    )

    def sample(d, **kwargs):
        return model.kernel(scene, [[0, 0, 0]], d, [E], [0.851], COUNTER, **kwargs)

    primary, total = sample(PROBES)
    idx = [2, 0]
    p, scatter = sample(PROBES[idx], scatter_only=True)
    assert not p.any()
    assert scatter.sum() > 0
    np.testing.assert_allclose(scatter + primary[:, idx], total[:, idx], rtol=1e-13)
    np.testing.assert_array_equal(sample(PROBES)[1], total)
    # Geometry may change only between separately committed states.
    pair = states(scene)
    a = estimate_count_rate_changes(pair, [(0, 1)], PROBES, [CS], COUNTER, model, looks=(4, 8))
    z = estimate_count_rate_changes(
        pair, [(0, 1)], PROBES[::-1], [CS], COUNTER, model, looks=(4, 8)
    )
    np.testing.assert_allclose(a.rates_cps, z.rates_cps[:, ::-1], rtol=1e-13)
    np.testing.assert_array_equal(a.batches_per_probe, z.batches_per_probe[::-1])
