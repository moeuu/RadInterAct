"""Transport and measurement invariants for the native multiple-scatter solver."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import trimesh

from radcounter.core.models.radiation import (
    DetectorSpec,
    EmissionLine,
    IsotopeSpec,
    MaterialSpec,
    PointSourceState,
)
from radcounter.core.radiation.embree_native import (
    EmbreeTransportBackend,
    RadiationTriangleMesh,
    native_embree_available,
)
from radcounter.core.radiation.forward import RadiationForwardModel
from radcounter.core.radiation.materials import MaterialTable
from radcounter.core.radiation.multiple_scatter import MultipleScatterModel
from radcounter.core.radiation.public_geometry_model import PublicGeometryModel
from radcounter.core.radiation.sampled_forward import SampledRadiationForwardModel
from radcounter.core.radiation.sampling import SourceSampleBatch

ROOT = Path(__file__).resolve().parents[2]
E = 661.657
BOUNDS = ((-6, -6, -6), (6, 6, 6))
CS = IsotopeSpec("Cs-137", (EmissionLine(E, 0.851),))
DETECTOR = DetectorSpec(
    "probe",
    [0, 400, 800],
    [80, 300, E],
    np.array([[180, 0], [110, 0], [0, 75]]) * 1e-6,
    [2, 3],
    dead_time_s=1e-4,
)
MATERIALS = MaterialTable(
    tuple(MaterialSpec(m, [80, E], [100, 20]) for m in ("concrete", "lead", "steel", "unknown"))
)
pytestmark = pytest.mark.skipif(not native_embree_available(), reason="requires native transport")


def block(material="concrete", center=(1, 0, -0.3), size=(3, 3, 0.3), name="block"):
    solid = trimesh.creation.box(extents=size)
    solid.apply_translation(center)
    return RadiationTriangleMesh(solid.vertices, solid.faces, material, mesh_id=name)


def build(*parts):
    scene = EmbreeTransportBackend()
    scene.build_scene(parts, MATERIALS)
    return scene


def rates(scene, model, targets=((2, 0, 0),), detector=DETECTOR, sites=((0, 0, 0),)):
    return model.kernel(scene, sites, targets, [E], [0.851], detector)


@pytest.mark.parametrize("rebuild", [False, True])
def test_multiline_spectrum_discards_results_if_geometry_changes(monkeypatch, rebuild):
    scene = build(block("steel", (1, 0, 0), (0.08, 2, 2)))
    model = MultipleScatterModel(histories=128, workers=1, world_bounds_m=BOUNDS)
    args = (scene, [[0, 0, 0]], [[2, 0, 0]], [300, E], [1, 1], DETECTOR)
    original = MultipleScatterModel._line
    before = model.kernel(*args)

    def edit_after_scoring(self, *positional):
        value = original(self, *positional)
        if positional[-3] == E:
            if rebuild:
                scene.build_scene([], MATERIALS)
            else:
                scene.remove_geometry("block")
                scene.commit_updates()
        return value

    with monkeypatch.context() as patch:
        patch.setattr(MultipleScatterModel, "_line", edit_after_scoring)
        with pytest.raises(RuntimeError, match="geometry changed"):
            model.kernel(*args)
    recovered = model.kernel(*args)
    assert recovered[0].sum() > before[0].sum()
    np.testing.assert_array_equal(recovered, replace(model).kernel(*args))


def test_off_axis_scatter_redistributes_energy_and_reuses_only_valid_paths():
    model = MultipleScatterModel(histories=4096, world_bounds_m=BOUNDS, workers=2)
    scene = build(block())
    targets = np.array([[2.0, 0.0, 0.0], [1.75, 0.1, 0.0]])
    direct, total = rates(scene, model, targets)
    free, air_total = rates(build(), model, targets)
    np.testing.assert_allclose(direct, free, rtol=1e-12, atol=0)
    assert not direct[:, :, 0].any()
    assert np.all(total[:, :, 0] > air_total[:, :, 0])
    assert np.all(total >= direct)
    before = model.statistics
    np.testing.assert_array_equal(rates(scene, model, targets[::-1])[1], total[:, ::-1])
    assert model.statistics["cached_probes"] == 2
    rates(scene, model, [[2.1, 0.0, 0.0]])
    assert model.statistics["scored_probes"] == before["scored_probes"] + 1
    assert model.statistics["histories"] == before["histories"]
    shift = np.eye(4)
    shift[2, 3] = 0.3
    scene.update_instance_transform("block", shift)
    scene.commit_updates()
    attenuated, moved = rates(scene, model, targets)
    assert np.all(attenuated[:, :, 1] < direct[:, :, 1])
    assert model.statistics["histories"] == before["histories"] + 4096
    fresh = replace(model, workers=1, cache_mib=0)
    np.testing.assert_array_equal(rates(scene, fresh, targets)[1], moved)
    assert fresh.statistics["cached_bytes"] == 0


@pytest.mark.parametrize("radius", [0, 0.038])
def test_rotated_probe_rescores_last_flight_and_reuses_paths(radius):
    # Opposite responses A(E)*(1 +/- cos(theta))/2 sum to the isotropic result.
    scene = build(block("lead", (0.5, 1.005, 0), (0.05, 2, 2)))
    model = MultipleScatterModel(histories=512, probe_radius_m=radius, world_bounds_m=BOUNDS)
    probe = [[1, 0, 0]]
    isotropic = np.asarray(rates(scene, model, probe))
    axes = np.array([[-2, 0, 0], [1, 0, 0], [0, 0, -1], [0, 0, 1]])

    def directed(fronts, detector=DETECTOR):
        areas = np.linspace(0, 1, 3)[:, None, None] * detector.effective_area_m2_per_bin
        return np.asarray(
            model.kernel(
                scene,
                [[0, 0, 0]],
                probe * len(fronts),
                [E],
                [0.851],
                detector,
                fronts_world=fronts,
                angular_area_m2_per_bin=areas,
            )
        )

    a = directed(axes)
    for j in (0, 2):
        np.testing.assert_allclose(a[:, :, j] + a[:, :, j + 1], isotropic[:, :, 0], rtol=2e-12)
    if radius == 0:
        np.testing.assert_array_equal(a[0, :, 1], 0.0)
        assert a[1, 0, 1, 0] > 0  # Backscatter can enter from the other side.
    else:
        assert 0 < a[0, 0, 1, 1] < 1e-3 * a[0, 0, 0, 1]
    np.testing.assert_array_equal(directed(axes[::-1]), a[:, :, ::-1])
    assert model.statistics["histories"] == 512 and model.statistics["cached_probes"] == 4
    dense = DetectorSpec(
        "dense",
        np.arange(65),
        DETECTOR.response_energy_keV,
        np.repeat(DETECTOR.effective_area_m2_per_bin / 32, 32, axis=1),
        np.zeros(64),
    )
    np.testing.assert_allclose(directed(axes, dense).reshape(*a.shape, 32).sum(-1), a, rtol=2e-12)
    shift = np.eye(4)
    shift[1, 3] = -0.2
    scene.update_instance_transform("block", shift)
    scene.commit_updates()
    b = directed(axes[::-1])
    np.testing.assert_allclose(
        b[:, :, 0] + b[:, :, 1], np.asarray(rates(scene, model, probe))[:, :, 0]
    )
    assert b[0, 0, -1, 1] < a[0, 0, 0, 1]


def test_near_axis_angular_lobe_between_all_pilot_rings():
    # This close to the sphere no pilot ray enters the cos(theta) > 0.9
    # lobe. Its exact normalized integral in vacuum is 0.05/(1-cos_limit).
    model = MultipleScatterModel(uncollided_only=True, probe_radius_m=0.038, world_bounds_m=BOUNDS)
    distance = 1.01 * model.probe_radius_m
    scene = build()
    receiver = [[distance, 0, 0]]
    table = np.zeros((21, 3, 2))
    table[-1] = DETECTOR.effective_area_m2_per_bin
    normal = rates(scene, model, receiver)[0][0, 0, 1]
    directed = model.kernel(
        scene,
        [[0, 0, 0]],
        receiver,
        [E],
        [0.851],
        DETECTOR,
        fronts_world=[[-1, 0, 0]],
        angular_area_m2_per_bin=table,
    )[0][0, 0, 1]
    vacuum = 0.05 / (1 - np.sqrt(1 - (model.probe_radius_m / distance) ** 2))
    # Attenuation through less than 4 cm of air is below 0.04%.
    assert directed / normal == pytest.approx(vacuum, rel=5e-4)


def test_response_table_budget_is_shared_across_poses_and_released_on_eviction():
    scene = build()
    model = MultipleScatterModel(uncollided_only=True, probe_radius_m=0, cache_mib=1)
    table = np.ones((257, 101, 4)) * 1e-5
    spec = DetectorSpec("array", np.arange(5), np.linspace(5, 700, 101), table[-1], np.zeros(4))
    receivers = np.column_stack((np.linspace(1, 2, 72), np.zeros((72, 2))))

    def predict(scale):
        return model.kernel(
            scene,
            [[0, 0, 0]],
            receivers,
            [E],
            [1],
            replace(spec, effective_area_m2_per_bin=table[-1] * scale),
            fronts_world=-receivers,
            angular_area_m2_per_bin=table * scale,
        )[0]

    first = predict(1)
    np.testing.assert_array_equal(first, predict(1))
    assert model.statistics["cached_probes"] == 72
    assert table.nbytes < model.statistics["cached_bytes"] <= 1024**2
    np.testing.assert_allclose(predict(2), 2 * first)
    np.testing.assert_array_equal(first, predict(1))
    assert model.statistics["scored_probes"] == 3 * 72
    assert table.nbytes < model.statistics["cached_bytes"] <= 1024**2


@pytest.mark.parametrize("budget", [0, 1, 4])
def test_multiline_angular_response_changes_between_calls(budget, monkeypatch):
    from radcounter.core.radiation import multiple_scatter

    model = MultipleScatterModel(histories=32, workers=1, cache_mib=budget)
    scene = build(block())
    table = np.full((257, 128, 5), 1e-5)
    spec = DetectorSpec("wide", np.arange(6), np.linspace(5, 700, 128), table[-1], np.zeros(5))
    # All three lines use a single response lookup. A table that cannot
    # fit in the budget must not alias a previous score for these probes.
    profiles = []
    original = multiple_scatter._Cache.profile

    def capture(self, *args):
        key = original(self, *args)
        profiles.append(key is not None)
        return key

    monkeypatch.setattr(multiple_scatter._Cache, "profile", capture)

    def measure():
        return np.asarray(
            model.kernel(
                scene,
                [[0, 0, 0]],
                [[2, 0, 0]],
                [121, 300, E],
                [0.3, 1.0, 0.851],
                spec,
                fronts_world=[[1, 0, 0]],
                angular_area_m2_per_bin=table,
            )
        )

    before = measure()
    flights = model.statistics["histories"]
    table[:128] *= 2
    after = measure()
    np.testing.assert_allclose(after[0], before[0] * 2, rtol=1e-12, atol=0)
    assert np.all(after[1] > before[1])
    np.testing.assert_array_equal(after, measure())
    assert profiles == [budget == 4] * 3
    assert model.statistics["cached_probes"] == (3 if budget == 4 else 0)
    assert model.statistics["histories"] == (flights if budget else 3 * flights)
    assert model.statistics["cached_bytes"] <= budget * 1024**2


def test_long_spectrum_keeps_scores_when_not_all_paths_fit():
    scene = build(block())
    energies = np.linspace(121, E, 40)
    model = MultipleScatterModel(histories=512, workers=1, cache_mib=1, world_bounds_m=BOUNDS)
    args = (scene, [[0, 0, 0]], [[2, 0, 0], [3, 0, 0]], energies)
    before = model.kernel(*args, np.ones(len(energies)), DETECTOR)
    stats = model.statistics
    after = model.kernel(*args, np.full(len(energies), 0.25), DETECTOR)
    np.testing.assert_allclose(after, np.asarray(before) / 4, rtol=1e-14, atol=0)
    assert model.statistics["cached_probes"] == 2 * len(energies)
    assert model.statistics["histories"] == stats["histories"]
    assert 0 < model.statistics["cached_bytes"] <= 1024**2
    # Moving one probe requires new detector scores. A cyclic scan should
    # retain at least some histories in addition to the stationary column.
    moved = (scene, args[1], [[2, 0, 0], [3, 0.05, 0]], energies)
    translated = model.kernel(*moved, np.ones(len(energies)), DETECTOR)
    assert model.statistics["cached_probes"] == 3 * len(energies)
    assert 0 < model.statistics["histories"] - stats["histories"] < stats["histories"]
    np.testing.assert_array_equal(
        translated, replace(model, cache_mib=0).kernel(*moved, np.ones(len(energies)), DETECTOR)
    )
    # A geometry edit must still discard all affected scores.
    scene.remove_geometry("block")
    scene.commit_updates()
    updated = model.kernel(*args, np.ones(len(energies)), DETECTOR)
    np.testing.assert_array_equal(
        updated, replace(model, cache_mib=0).kernel(*args, np.ones(len(energies)), DETECTOR)
    )
    assert not np.array_equal(updated[1], before[1])


def test_invalid_detector_orientation_is_not_ignored():
    model = MultipleScatterModel(histories=16, world_bounds_m=BOUNDS)
    args = (build(), [[0, 0, 0]], [[1, 0, 0]], [E], [1], DETECTOR)
    table = np.stack([DETECTOR.effective_area_m2_per_bin] * 3)
    for bad in ([[0, 0, 0]], [[0, np.nan, 1]], [[1, 0, 0]] * 2, None):
        with pytest.raises(ValueError, match="front"):
            model.kernel(*args, fronts_world=bad, angular_area_m2_per_bin=table)
    for bad in (table[:1], table * -1, table * 2, table[0], None):
        with pytest.raises(ValueError, match="angular response"):
            model.kernel(*args, fronts_world=[[1, 0, 0]], angular_area_m2_per_bin=bad)


def test_rotating_a_centered_half_shield_preserves_aperture_integral():
    model = MultipleScatterModel(histories=16, world_bounds_m=BOUNDS)
    probe = [[1.0, 0.0, 0.0]]
    open_rate = rates(build(), model, probe)[0]
    full = block("lead", (0.5, 0, 0), (0.05, 2, 2))
    shielded = rates(build(full), model, probe)[0]
    # Every ray on one side has a mirror with no lead on the other.
    expected = 0.5 * (open_rate + shielded)
    scene = build(block("lead", (0.5, 1, 0), (0.05, 2, 2)))
    for angle in (0, 15, 47, 90, 132):
        pose = trimesh.transformations.rotation_matrix(np.deg2rad(angle), [1, 0, 0])
        scene.update_instance_transform("block", pose)
        scene.commit_updates()
        np.testing.assert_allclose(rates(scene, model, probe)[0], expected, rtol=5e-5)


def test_lead_attenuation_and_occupied_volume_priorities():
    model = MultipleScatterModel(histories=512, probe_radius_m=0, world_bounds_m=BOUNDS)
    lead = block("lead", (1, 0, 0), (0.01, 2, 2), "shield")
    floor = block("concrete", (1, 0, 0), (0.10, 2, 2), "floor")
    overlapping = build(lead, floor, replace(lead, mesh_id="duplicate"))
    path = overlapping.trace_path_lengths(np.zeros((1, 3)), np.array([[2.0, 0.0, 0.0]]))
    assert not path.error_flags.any()
    direct, total = rates(overlapping, model)
    with np.load(ROOT / "radcounter/core/radiation/photon_interactions.npz") as data:
        (row,) = np.flatnonzero(data["energy_keV"] == E)
        mu = dict(zip(data["materials"], data["coefficients_m_inv"][:, row, 0], strict=True))
    optical = 1.9 * mu["air"] + 0.01 * mu["lead"] + 0.09 * mu["concrete"]
    expected = 0.851 * 75e-6 * np.exp(-optical) / (4 * np.pi * 2**2)
    assert direct[0, 0, 1] == pytest.approx(expected, rel=5e-5, abs=1e-15)
    assert total[0, 0, 0] > 0
    # A leg entirely inside steel must include attenuation up to its target.
    inside = build(block("steel", (0, 0, 0), (1, 1, 1)))
    core, _ = rates(inside, model, [[0.02, 0, 0]])
    expected = 0.851 * 75e-6 * np.exp(-0.02 * mu["steel"]) / (4 * np.pi * 0.02**2)
    assert core[0, 0, 1] == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("angle", [15.0, 60.0, 105.0, 150.0])
def test_narrow_shadow_survives_cad_export_with_baked_rotation(angle):
    # A steel wall running along the beam, 10 mm off-axis. Baking the
    # rotation into the points makes all three axis extents appear wide.
    box = trimesh.creation.box(extents=(0.18, 0.0008, 2))
    box.apply_translation((0.5, 0.010, 0))
    pose = trimesh.transformations.rotation_matrix(np.deg2rad(angle), [1, 0, 0])
    instanced = build(RadiationTriangleMesh(box.vertices, box.faces, "steel", world_transform=pose))
    box.apply_transform(pose)
    baked = build(RadiationTriangleMesh(box.vertices, box.faces, "steel"))
    model = MultipleScatterModel(uncollided_only=True, world_bounds_m=BOUNDS)

    def transmission(scene):
        return rates(scene, model, targets=[[1, 0, 0]])[0].sum()

    reference = transmission(build())
    for scene in (instanced, baked):
        assert transmission(scene) / reference == pytest.approx(0.899860, abs=0.003)


def test_distant_unpaired_exit_cannot_fill_an_air_segment():
    # A crack in an imported pipe can leave an unmatched back face beyond the
    # receiver. The instance is entirely outside this source-to-probe path.
    tube = trimesh.creation.box(extents=(0.5, 1, 1))
    transform = np.eye(4)
    transform[0, 3] = 3
    partial = RadiationTriangleMesh(
        tube.vertices,
        tube.faces[tube.face_normals[:, 0] > -0.9],
        "steel",
        world_transform=transform,
    )
    end = block("concrete", (2, 0, 0), (0.02, 1, 1))
    scene = build(end, partial)
    origins = np.array([[0.0, 0, 0], [2.0, 0, 0]])
    paths = scene.trace_path_lengths(origins, origins[::-1])
    np.testing.assert_allclose(paths.lengths_m, [[0.01, 0], [0.01, 0]], atol=2e-6)
    model = MultipleScatterModel(histories=16, probe_radius_m=0, world_bounds_m=BOUNDS)
    np.testing.assert_allclose(rates(scene, model)[0], rates(build(end), model)[0], atol=1e-15)


def test_combination_of_point_surface_and_public_responses_precedes_electronics():
    model = MultipleScatterModel(histories=1024, world_bounds_m=BOUNDS, workers=2)
    geometry = block()
    scene = build(geometry)
    detectors = np.array([[2.0, 0.0, 0.0], [1.8, 0.1, 0.0]])
    sites = np.array([[0.0, 0.0, 0.0], [0.0, 0.12, 0.0]])
    source = PointSourceState("spot", sites[0], 4e6, CS.isotope_id)
    point = RadiationForwardModel(scene, buildup_model=model)
    record = point.predict_point_count_rate(detectors, [source], {CS.isotope_id: CS}, DETECTOR)
    direct, full = rates(scene, model, detectors)
    gross = source.activity_bq * full[0] + DETECTOR.background_cps_per_bin
    live = 1 / (1 + DETECTOR.dead_time_s * gross.sum(axis=1, keepdims=True))
    np.testing.assert_allclose(record.count_rate_cps_per_bin, gross * live)
    np.testing.assert_allclose(
        record.direct_count_rate_cps_per_bin, source.activity_bq * direct[0] * live
    )
    surface = SampledRadiationForwardModel(scene, buildup_model=model)
    sites_batch = SourceSampleBatch(sites, [2e6, 3e6], [0, 0], [0, 0], [0, 1])
    matrix = surface.build_transfer_matrix(detectors, sites_batch, [CS], DETECTOR)
    before = model.statistics
    after = sites_batch.with_activity_bq(np.array([0.0, 1.5e6]))
    new = surface.predict_count_rate(
        detectors, after, [CS], DETECTOR, include_background=False, apply_dead_time=False
    )
    np.testing.assert_allclose(new.count_rate_cps_per_bin.ravel(), matrix @ after.activity_bq)
    assert model.statistics["histories"] == before["histories"]
    public = PublicGeometryModel([geometry], MATERIALS, {CS.isotope_id: CS}, [DETECTOR] * 2, model)
    estimate = public.kernel(sites, [CS.isotope_id] * 2, detectors)
    np.testing.assert_allclose(estimate.reshape(2, -1).T, matrix)
    assert model.statistics["histories"] == before["histories"]


def test_public_geometry_keeps_angular_calibrations_and_tracks_stationary_rotations():
    from radcounter.isaac.runtime.public_scene import detector_response_spec

    from radcounter.core.models.radiation import DirectionalDetectorSpec

    model = MultipleScatterModel(histories=256, world_bounds_m=BOUNDS, workers=1)

    def instrument(back):
        normal = DETECTOR.effective_area_m2_per_bin
        counter = DirectionalDetectorSpec(
            "angle",
            DETECTOR.energy_bin_edges_keV, DETECTOR.response_energy_keV,
            normal, DETECTOR.background_cps_per_bin,
            front_local=[1, 0, 0],
            angular_area_m2_per_bin=np.stack((normal * back, normal)),
        )
        return detector_response_spec(counter)

    sensors = [instrument(0.0), instrument(0.6), DETECTOR]
    inputs = ([block()], MATERIALS, {CS.isotope_id: CS}, sensors, model)
    with pytest.raises(ValueError, match="front direction"):
        PublicGeometryModel(*inputs)
    axes = [[1, 0, 0], [1, 0, 0], None]
    public = PublicGeometryModel(*inputs, fronts_world=axes)
    points = np.tile([2.0, 0.0, 0.0], (3, 1))
    query = ([[0, 0, 0]], [CS.isotope_id], points)
    low, medium, high = public.kernel(*query)[0]
    np.testing.assert_allclose(medium, 0.6 * high + 0.4 * low)
    assert high.sum() > medium.sum() > low.sum()
    public.update_detector_fronts(axes)
    assert public.revision == 0
    axes[0][0] = -1
    public.update_detector_fronts(axes)
    assert public.revision == 1
    first, second, third = public.kernel(*query)[0]
    np.testing.assert_allclose(first + low, high)
    np.testing.assert_array_equal(second, medium)
    np.testing.assert_array_equal(third, high)
    with pytest.raises(ValueError, match="orientation"):
        public.update_detector_fronts([[0, 0, 0], [1, 0, 0], None])
    assert public.revision == 1
    with pytest.raises(RuntimeError, match="interrupt"), public.hypothetical_fronts(
        [[1, 0, 0], [1, 0, 0], None]
    ):
        np.testing.assert_allclose(public.kernel(*query)[0, 0], low)
        raise RuntimeError("interrupt forecast")
    np.testing.assert_array_equal(public.kernel(*query)[0, 0], first)
    assert public.revision == 1


def test_directional_forecast_rotates_receiver_mount_along_last_approach():
    from scripts.run_joint_intervention import _arrival_pose

    # Start facing west with the sensor 30 cm in front. Final approach
    # is north. Repeated terminal waypoints do not determine the heading.
    base = np.diag([-1, -1, 1, 1])
    position, axis = _arrival_pose(
        base, np.array([-0.3, 0, 1.1]), [-1, 0, 0], [[2, 0], [2, 3], [2, 3]]
    )
    np.testing.assert_allclose(position, [2, 3.3, 1.1])
    np.testing.assert_allclose(axis, [0, 1, 0], atol=1e-12)


def test_joint_forecast_does_not_create_evidence_from_duplicate_point_locations():
    from radcounter.core.planning.intervention_model import (
        JointSourceEffectModel,
        PublicInterventionState,
    )
    from radcounter.core.planning.joint_intervention import JointInterventionPosterior

    model = MultipleScatterModel(histories=512, workers=2, world_bounds_m=BOUNDS)
    public = PublicGeometryModel([block()], MATERIALS, {CS.isotope_id: CS}, [DETECTOR], model)
    point = [0.5, 0.1, 0.0]
    waste = [0.8, -0.2, 0.0]
    pose = np.array([[2.0, 0.0, 0.0]])
    positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.1, 0.0], point, point])
    posterior = JointInterventionPosterior(
        np.ones(4), {"site": np.arange(4)}, response_contract_id="scattered"
    )
    joint = JointSourceEffectModel(
        public,
        posterior,
        activity_bq=np.eye(4),
        coefficients_s_inv=np.ones((4, 4)),
        isotope_ids=[CS.isotope_id] * 4,
        detector_positions_m=pose,
        background_cps=np.zeros((1, 2)),
        dead_time_s=np.zeros(1),
        waste_position_m=waste,
        surface_count=2,
    )
    # Both surface rows end at the same collection point. The attachment
    # and residue hypotheses are indistinguishable until the object moves.
    rates = joint.rates(PublicInterventionState(positions, np.array([1000, 1000, 0, 0]), {}))
    for first, location in ((0, waste), (2, point)):
        expected = public.kernel([location], [CS.isotope_id], pose)[0]
        np.testing.assert_array_equal(rates[first], expected)
        np.testing.assert_array_equal(rates[first + 1], expected)
    assert public._buildup.statistics["histories"] == 3 * model.histories


def test_pair_channel_and_high_channel_spectra():
    # A line detector around the annihilation energy, away from both primaries.
    knots = np.array([5, 509.999, 510, 511.999, 512, 800, 1173.228, 1332.492, 3000])
    band = ((knots >= 510) & (knots < 512)).astype(float)
    area = 1e-4 * np.column_stack((band, 1 - band))
    spec = DetectorSpec("band", [0, 1, 2], knots, area, np.zeros(2))
    scene = build(block("lead", (1, 0, 0), (0.05, 4, 4)))
    model = MultipleScatterModel(histories=4096, workers=2, world_bounds_m=BOUNDS)
    args = (scene, [[0, 0, 0]], [[2, 0, 0], [1.8, 0.3, 0]], [1173.228, 1332.492], [1, 1])
    primary, total = model.kernel(*args, spec)
    assert not primary[..., 0].any()
    assert (total[..., 0] > 0).all()
    assert (total[..., 1] > primary[..., 1]).all()
    with np.load(ROOT / "radcounter/core/radiation/photon_interactions.npz") as table:
        energy = table["energy_keV"]
        rates = table["coefficients_m_inv"]
        assert not rates[:, energy <= 1022, 5].any()
        assert np.all(rates[:, energy == 1332.492, 5] > 0)
    # Re-encoding the two spectra in 1024 output bins exercises the deferred
    # response fold. Summing each half must recover the direct method.
    dense = DetectorSpec(
        "dense", np.arange(1025), knots, np.repeat(area / 512, 512, axis=1), np.zeros(1024)
    )
    for compact, broad in zip((primary, total), model.kernel(*args, dense), strict=True):
        np.testing.assert_allclose(
            broad.reshape(1, 2, 2, 512).sum(axis=-1), compact, atol=1e-18, rtol=1e-10
        )


def test_unsupported_transport_is_explicit():
    model = MultipleScatterModel(histories=8, world_bounds_m=BOUNDS)
    with pytest.raises(ValueError, match="native Embree"):
        rates(object(), model)
    with pytest.raises(ValueError, match="collision data"):
        rates(build(block("unknown")), model)
    with pytest.raises(ValueError, match="thin_sheet"):
        rates(build(replace(block(), geometry_mode="thin_sheet", explicit_thickness_m=0.1)), model)
    with pytest.raises(ValueError, match="outside photon world"):
        rates(build(), model, [[9, 0, 0]])
    with pytest.raises(ValueError, match="source inside"):
        rates(build(), model, [[0.001, 0, 0]])
    with pytest.raises(ValueError, match="outside interaction tables"):
        model.kernel(build(), [[0, 0, 0]], [[1, 0, 0]], [3100], [1], DETECTOR)
    with pytest.raises(ValueError, match="cover emission energy"):
        model.kernel(build(), [[0, 0, 0]], [[1, 0, 0]], [40, E], [1, 1], DETECTOR)
    with pytest.raises(ValueError, match="nonfinite"):
        rates(build(), model, [[np.inf, 0, 0]])


def test_optical_mixture_preserves_detector_mean_and_direct_term():
    with pytest.raises(ValueError, match="first_flight_bias"):
        MultipleScatterModel(first_flight_bias=1)
    shield = build(block("lead", (0.5, 0, 0), (0.03, 2, 2)))
    pairs = []
    for i in range(8):
        ordinary = MultipleScatterModel(
            histories=8192, seed=190001 + i * 557, probe_radius_m=0.038, workers=1
        )
        mixture = replace(ordinary, first_flight_bias=0.4)
        p, a = rates(shield, ordinary, [[1, 0, 0]])
        q, b = rates(shield, mixture, [[1, 0, 0]])
        np.testing.assert_array_equal(p, q)
        assert (a.sum() > p.sum()) and (b.sum() > q.sum())
        pairs.append([a.sum(), b.sum()])
    # Compare independently randomized angular lattices at the same budget.
    delta = np.diff(pairs, axis=1).ravel()
    assert abs(delta.mean()) < 4 * delta.std(ddof=1) / np.sqrt(len(delta))


def test_overlap_priority_at_equal_density_preserves_table_order():
    lead = block("lead", (1, 0, 0), (0.01, 2, 2), "plate")
    steel = replace(lead, material_id="steel", mesh_id="frame")
    for rho, winner in ((7.85, lead), (7.84, steel)):
        model = MultipleScatterModel(uncollided_only=True, density_g_cm3={"lead": rho})
        np.testing.assert_array_equal(rates(build(lead, steel), model), rates(build(winner), model))


def test_bulk_density_scales_all_paths_and_survives_priority_change():
    from radcounter.core.models.config import RadiationConfig
    from radcounter.core.radiation.multiple_scatter import photon_materials

    scene = build(block("concrete", (1, 0, 0), (0.125, 2, 2)))
    # Embree intersections use single-precision distances.
    depth = scene.trace_path_lengths(np.zeros((1, 3)), np.array([[2.0, 0, 0]])).lengths_m.item()
    assert depth == pytest.approx(0.125, abs=2e-7)
    original = photon_materials()
    default = MultipleScatterModel(probe_radius_m=0, histories=256, workers=1)
    baseline = rates(scene, default)
    for density in (2.195, 3.1):
        config = RadiationConfig(
            transport_backend="embree",
            scatter_model="multiple_scatter",
            density_g_cm3={"air": 0.00124, "concrete": density},
        )
        adjusted = replace(default, density_g_cm3=config.density_g_cm3)
        table = photon_materials(config.density_g_cm3)
        a, b = rates(scene, adjusted)
        # A point probe on the central ray has exactly 1/8 m of concrete.
        mu = original.attenuation_m_inv("concrete", [E])[0] * density / 2.3
        assert table.attenuation_m_inv("concrete", [E])[0] == pytest.approx(mu)
        air = table.attenuation_m_inv("air", [E])[0]
        expected = 0.851 * 75e-6 * np.exp(-(2 - depth) * air - depth * mu) / (16 * np.pi)
        assert a.sum() == pytest.approx(expected, rel=1e-7, abs=1e-15)
        assert b.sum() > a.sum()
        for control in (
            replace(adjusted, uncollided_only=True),
            replace(adjusted, local_bremsstrahlung=True),
        ):
            np.testing.assert_array_equal(rates(scene, control)[0], a)
            assert control.settings["density_g_cm3"] == adjusted.settings["density_g_cm3"]
    np.testing.assert_array_equal(rates(scene, replace(default)), baseline)
    assert "density_g_cm3" not in default.settings
    with pytest.raises(ValueError, match="requires uncollided"):
        RadiationConfig(density_g_cm3={"air": 0.00124})
    for invalid in ({"air": 0}, {"lead": True}, {"air": np.inf}, {"tin": 7.0}):
        with pytest.raises(ValueError):
            replace(default, density_g_cm3=invalid)


def test_emission_cone_preserves_both_sides_and_is_not_a_source_beam():
    from radcounter.core.models.config import EmissionCone, RadiationConfig

    with pytest.raises(ValueError, match="axis"):
        EmissionCone(axis_world=(0, 0, 0), half_angle_deg=40)
    with pytest.raises(ValueError):
        EmissionCone(axis_world=(0, 0, 1), half_angle_deg=45, mixture_fraction=1)
    cone = EmissionCone(axis_world=(2, 0, 0), half_angle_deg=48)
    with pytest.raises(ValueError, match="requires multiple_scatter"):
        RadiationConfig(importance_cone=cone)
    with pytest.raises(ValueError, match="uncollided"):
        MultipleScatterModel(uncollided_only=True, importance_cone=cone)
    # The two opposite plates make the test sensitive to a missing or
    # incorrect weight either inside or outside the chosen cone.
    scene = build(
        block("steel", (0.5, 0, 0), (0.02, 2, 2), "east"),
        block("steel", (-0.5, 0, 0), (0.02, 2, 2), "west"),
    )
    probes = [[1, 0, 0], [-1, 0, 0]]
    errors = []
    for i in range(10):
        base = MultipleScatterModel(
            histories=4096, seed=401231 + 317 * i, workers=1, world_bounds_m=BOUNDS
        )
        focused = replace(base, importance_cone=cone)
        assert focused.settings["importance_cone"] == cone.model_dump(mode="json")
        a, full = rates(scene, base, probes)
        b, improved = rates(scene, focused, probes)
        np.testing.assert_array_equal(a, b)
        if i == 0:
            rebuilt = replace(base, importance_cone=focused.settings["importance_cone"], workers=2)
            np.testing.assert_array_equal(rates(scene, rebuilt, probes)[1], improved)
        errors.append((improved - full).sum(axis=-1))
    errors = np.array(errors)
    assert np.all(
        np.abs(errors.mean(axis=0)) < 4 * errors.std(axis=0, ddof=1) / np.sqrt(len(errors))
    )


def test_energy_streams_preserve_the_same_lines_when_reordered_or_scored_separately():
    from radcounter.core.radiation.multiple_scatter import _line_seed

    scene = build(block())
    model = MultipleScatterModel(
        seed=2**64 - 1, histories=2048, workers=1, separate_line_streams=True,
        world_bounds_m=BOUNDS,
    )
    coords = (scene, [[0, 0, 0]], [[1, 0, 0]])
    lines = [300.0, E]
    paired = np.stack(model.kernel(*coords, lines, [0.2, 0.8], DETECTOR))
    assert model.settings["separate_line_streams"] and model.statistics["histories"] == 4096
    reverse = replace(model, workers=2).kernel(*coords, lines[::-1], [0.8, 0.2], DETECTOR)
    np.testing.assert_allclose(reverse, paired, rtol=1e-13, atol=0)
    independent = [
        replace(model, seed=_line_seed(model.seed, e), separate_line_streams=False)
        for e in lines
    ]
    assert independent[0].seed != independent[1].seed
    pieces = [
        m.kernel(*coords, [e], [y], DETECTOR)
        for m, e, y in zip(independent, lines, [0.2, 0.8], strict=True)
    ]
    np.testing.assert_allclose(np.sum(pieces, axis=0), paired, rtol=1e-13, atol=0)
    standard = replace(model, separate_line_streams=False)
    ordinary = standard.kernel(*coords, lines, [0.2, 0.8], DETECTOR)
    np.testing.assert_array_equal(paired[0], ordinary[0])
    assert not np.array_equal(paired[1], ordinary[1])
    with pytest.raises(ValueError, match="separate_line_streams"):
        replace(model, separate_line_streams=1)
    with pytest.raises(ValueError, match="uncollided"):
        replace(model, uncollided_only=True)


@pytest.mark.parametrize("phase_samples", [0, 4])
def test_paired_aperture_preserves_later_photons_across_a_response_cutoff(phase_samples):
    scene = build(block("concrete", (0.5, 0, 0), (0.4, 2, 2)))
    probes = np.array([[0.78, 0, 0], [1.0, 0.06, 0.02]])
    # Adding an insensitive energy interval lengthens some tracked paths,
    # but cannot change a contribution above 300 keV in this model.
    limited = DetectorSpec("short", [0, 800], [300, E], [[0], [75e-6]], [0])
    extended = DetectorSpec("long", [0, 800], [5, 300, E], [[0], [0], [75e-6]], [0])
    model = MultipleScatterModel(
        histories=1024, workers=1, paired_aperture=True, rayleigh_samples=phase_samples,
        world_bounds_m=BOUNDS,
    )
    other = replace(model, workers=3)
    short = rates(scene, model, probes, limited)
    long = rates(scene, other, probes[::-1], extended)
    assert model.settings["paired_aperture"] is True
    assert other.statistics["collisions"] > model.statistics["collisions"]
    np.testing.assert_allclose(short, np.stack(long)[:, :, ::-1], rtol=1e-13, atol=0)
    # The test fixture must exercise actual aperture draws after histories
    # of unequal length. The same block stream then shifts between queries.
    ordinary = replace(model, paired_aperture=False)
    a = rates(scene, ordinary, probes, limited)
    b = rates(scene, ordinary, probes, extended)
    np.testing.assert_array_equal(a[0], b[0])
    assert not np.array_equal(a[1], b[1])
    if phase_samples:
        baseline = rates(scene, replace(model, rayleigh_samples=0), probes, limited)
        assert not np.array_equal(short[1], baseline[1])
    with pytest.raises(ValueError, match="paired_aperture"):
        replace(model, paired_aperture=1)
    with pytest.raises(ValueError, match="finite probe"):
        replace(model, rayleigh_samples=0, probe_radius_m=0)


def test_rayleigh_balance_preserves_primary_and_handles_directional_receivers():
    scene = build(block("lead", (0.5, 0, 0), (0.05, 2, 2)))
    targets = np.array([[0.60, 0, 0], [0.86, 0.08, -0.1], [1.0, 0, 0]])
    axes = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]])
    profile = np.stack([DETECTOR.effective_area_m2_per_bin * a for a in (0.1, 0.5, 1)])
    common = MultipleScatterModel(
        histories=2048, workers=1, first_flight_bias=0.4,
        importance_cone={"axis_world": [1, 0, 0], "half_angle_deg": 30},
        world_bounds_m=BOUNDS,
    )
    model = replace(common, rayleigh_samples=4)
    assert model.settings["rayleigh_samples"] == 4
    direct, ordinary = rates(scene, common, targets)
    first, total = rates(scene, model, targets)
    np.testing.assert_array_equal(direct, first)
    assert np.all(total >= direct) and not np.array_equal(ordinary, total)
    assert common.statistics["collisions"] == model.statistics["collisions"]
    # Neither the selection of extra rays nor the random stream can depend
    # on which other probes have cached columns or the order of the probes.
    np.testing.assert_allclose(
        rates(scene, replace(model, workers=3), targets[::-1])[1], total[:, ::-1], rtol=1e-12
    )
    model.clear()
    rates(scene, model, targets[1:])
    np.testing.assert_allclose(rates(scene, model, targets)[1], total, rtol=1e-12)
    directional = model.kernel(
        scene, [[0, 0, 0]], targets, [E], [0.851], DETECTOR, fronts_world=axes,
        angular_area_m2_per_bin=profile,
    )
    assert np.all(directional[1] >= directional[0])
    assert np.all(directional[1] <= total * (1 + 1e-9))
    for invalid in (-1, True, 1.2):
        with pytest.raises(ValueError, match="rayleigh_samples"):
            replace(common, rayleigh_samples=invalid)
    with pytest.raises(ValueError, match="finite probe"):
        replace(model, probe_radius_m=0)
    with pytest.raises(ValueError, match="uncollided"):
        MultipleScatterModel(rayleigh_samples=4, uncollided_only=True)


def test_headless_cli_transports_through_the_declared_mesh(tmp_path):
    import json

    import yaml

    from radcounter.core.cli import headless_main

    config = yaml.safe_load((ROOT / "configs/scenarios/analytic_free_space.yaml").read_text())
    config["runtime"]["output_directory"] = str(tmp_path)
    config["radiation"].update(
        transport_backend="embree",
        scatter_model="multiple_scatter",
        scatter_histories=1024,
        local_bremsstrahlung=True,
        rayleigh_samples=4,
        paired_aperture=True,
        separate_line_streams=True,
        importance_cone={"axis_world": [1, 0, 0], "half_angle_deg": 30},
    )
    mesh = trimesh.creation.box(extents=[0.01, 2, 2])
    mesh.apply_translation([0.5, 0, 0])
    mesh.export(tmp_path / "panel.obj")
    config["environment"] = {
        "environment_id": "panel",
        "uri": "panel.obj",
        "format": "obj",
        "default_material_id": "lead",
        "cache_directory": str(tmp_path / "meshes"),
    }
    path = tmp_path / "scene.yaml"
    path.write_text(yaml.safe_dump(config))
    assert headless_main([str(path)]) == 0
    records = json.loads(next(tmp_path.rglob("measurements.json")).read_text())
    assert len(records) == 2
    assert records[0]["buildup_model_name"] == "multiple_scatter"
    # The panel suppresses the uncollided 500 keV line and redistributes
    # some of the signal into the lower instrument channel.
    assert 0 < records[0]["primary_rate_cps_per_bin"][1] < 30
    assert records[0]["expected_rate_cps_per_bin"][0] > 0.1


def test_local_continuum_is_optional_and_keeps_the_primary_and_air_identical():
    from radcounter.core.models.config import RadiationConfig

    with pytest.raises(ValueError, match="local_bremsstrahlung"):
        MultipleScatterModel(local_bremsstrahlung="false")
    with pytest.raises(ValueError, match="requires multiple_scatter"):
        RadiationConfig(local_bremsstrahlung=True)

    energy = 2614.511
    base = MultipleScatterModel(histories=16384, workers=1, world_bounds_m=BOUNDS)
    added = replace(base, local_bremsstrahlung=True)
    assert not base.settings["local_bremsstrahlung"] and added.settings["local_bremsstrahlung"]
    grid = np.array([5, 299.99, 300, 3000])
    bands = 1e-4 * np.column_stack((grid < 300, grid >= 300))
    spec = DetectorSpec("entry", np.arange(3), grid, bands, np.zeros(2))
    targets = [[1, -0.24, 0], [1, 0, 0], [1, 0.24, 0]]

    def score(scene, model):
        return model.kernel(scene, [[0, 0, 0]], targets, [energy], [1], spec)

    air = build()
    np.testing.assert_array_equal(score(air, base), score(air, added))
    scene = build(block("concrete", (0.5, 0, 0), (0.08, 2, 2)))
    primary, photons = score(scene, base)
    direct, combined = score(scene, added)
    np.testing.assert_array_equal(primary, direct)
    assert np.all(np.isfinite(combined)) and np.all(combined >= direct)
    assert combined[..., 0].sum() > photons[..., 0].sum()
    np.testing.assert_array_equal(score(scene, replace(added, workers=2))[1], combined)


def test_electron_escape_distinguishes_a_cad_seam_from_an_air_gap():
    thickness = 2**-9
    whole = build(block("steel", (0.5, 0, 0), (thickness, 2, 2)))

    def split(gap):
        return build(
            *(
                block(
                    "steel",
                    (0.5 + i * (thickness / 4 + gap / 2), 0, 0),
                    (thickness / 2, 2, 2),
                    str(i),
                )
                for i in (-1, 1)
            )
        )

    grid = np.array([5, 299.99, 300, 3000])
    spec = DetectorSpec(
        "entry",
        np.arange(3),
        grid,
        1e-4 * np.column_stack((grid < 300, grid >= 300)),
        np.zeros(2),
    )
    model = MultipleScatterModel(
        histories=65536, workers=1, world_bounds_m=BOUNDS, local_bremsstrahlung=True
    )

    def continuum(scene):
        _, total = model.kernel(
            scene, [[0, 0, 0]], [[1, 0, 0], [1, 0.24, 0]], [2614.511], [1], spec
        )
        return total[..., 0]

    base = continuum(whole)
    np.testing.assert_allclose(continuum(split(0)), base, rtol=1e-12, atol=0)
    assert not np.allclose(continuum(split(2**-10)), base, rtol=1e-3, atol=0)


def test_electron_table_matches_density_and_rejects_nonphysical_ranges():
    import _radcounter_embree as native

    path = ROOT / "radcounter/core/radiation"
    with (
        np.load(path / "electron_stopping.npz") as electron,
        np.load(path / "photon_interactions.npz") as photons,
    ):
        np.testing.assert_array_equal(electron["materials"], photons["materials"])
        np.testing.assert_array_equal(electron["density_g_cm3"], photons["density_g_cm3"])
        data = electron["stopping"]
        water = data[list(electron["materials"]).index("water")]
        np.testing.assert_allclose(water[water[:, 0] == 1000, 1:], [[0.004367, 0.003579]])
        inputs = [
            photons[k]
            for k in ("energy_keV", "coefficients_m_inv", "fluorescence_keV", "angular_probability")
        ]
    for bad, reason in [(data[:, :-1], "cover"), (data[:, :, 1:], "stopping")]:
        with pytest.raises(ValueError, match=reason):
            native.InteractionTables(*inputs, bad)
    for j, value in [(0, 0), (1, -0.001), (2, np.nan), (2, 1.1)]:
        broken = data.copy()
        broken[0, 1, j] = value
        with pytest.raises(ValueError, match="stopping"):
            native.InteractionTables(*inputs, broken)


def test_uncollided_control_is_the_same_finite_aperture_with_zero_histories():
    from radcounter.core.radiation.embree_native import native_transport_used

    model = MultipleScatterModel(histories=2048, workers=2, world_bounds_m=BOUNDS)
    control = replace(model, uncollided_only=True)
    assert control.model_name == control.settings["mode"] == "uncollided"
    assert "histories" not in control.settings
    scene = build(block("lead", (0.5, 0.2, 0), (0.05, 0.4, 1)))
    targets = [[1, -0.3, 0], [1, 0, 0], [1, 0.3, 0]]
    direct, total = rates(scene, model, targets)
    p, q = rates(scene, control, targets)
    np.testing.assert_array_equal(p, direct)
    np.testing.assert_array_equal(q, direct)
    assert np.all(total.sum(axis=-1) > direct.sum(axis=-1))
    stats = {f"scatter_{k}": v for k, v in control.statistics.items()}
    assert native_transport_used(stats, "uncollided")
    assert not native_transport_used(stats, "multiple_scatter")
    assert not native_transport_used({"scatter_scored_probes": 3}, "uncollided")
    assert not native_transport_used({**stats, "scatter_histories": 10}, "uncollided")
    for extra in ({"local_bremsstrahlung": True}, {"first_flight_bias": 0.2}):
        with pytest.raises(ValueError, match="uncollided"):
            replace(control, **extra)
