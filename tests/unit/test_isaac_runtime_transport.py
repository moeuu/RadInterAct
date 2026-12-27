import importlib
import json
from pathlib import Path

import numpy as np
import pytest

import radcounter
from radcounter.core.radiation.embree_native import native_transport_used

ROOT = Path(__file__).resolve().parents[2]
EXTENSION_NAMESPACE = str(ROOT / "source/extensions/radcounter.isaac/radcounter")
if EXTENSION_NAMESPACE not in radcounter.__path__:
    radcounter.__path__.append(EXTENSION_NAMESPACE)

_runtime = importlib.import_module("radcounter.isaac.runtime.simulation")
_ensure_material_columns = _runtime._ensure_material_columns
RuntimeConfiguration = _runtime.RuntimeConfiguration
RuntimeDetector = _runtime.RuntimeDetector
NativeStageTransport = _runtime.NativeStageTransport
IsaacRadiationSimulation = _runtime.IsaacRadiationSimulation
RuntimeSource = _runtime.RuntimeSource
_usd_row_matrix_values = importlib.import_module(
    "radcounter.isaac.usd.environment"
)._usd_row_matrix_values


def test_common_trial_spectrum_sets_public_and_hidden_sources_only_in_the_session():
    usd = pytest.importorskip("pxr.Usd")
    from types import SimpleNamespace

    from pxr import Sdf

    from scripts.run_gui_validation import _set_trial_isotope

    stage = usd.Stage.CreateInMemory()
    for name in ("Wall", "Drum"):
        prim = stage.DefinePrim("/" + name, "Xform")
        prim.CreateAttribute("rad:source:isotopeId", Sdf.ValueTypeNames.String).Set("Cs-137")
        prim.CreateAttribute("rad:source:hiddenFromEstimator", Sdf.ValueTypeNames.Bool).Set(
            name == "Drum"
        )
        prim.SetDisplayName(name + " Cs-137")
    config = SimpleNamespace(
        isotopes={
            "Co-60": (
                _runtime.RuntimeLine(1173.228, 0.9985),
                _runtime.RuntimeLine(1332.492, 0.999826),
            )
        }
    )
    with pytest.raises(ValueError, match="spectrum"):
        _set_trial_isotope(stage, config, "unknown")
    result = _set_trial_isotope(stage, config, "Co-60")
    assert [line["energy_keV"] for line in result["lines"]] == [1173.228, 1332.492]
    for prim in stage.Traverse():
        assert prim.GetAttribute("rad:source:isotopeId").Get() == "Co-60"
        assert prim.GetDisplayName().endswith("Co-60")
        assert prim.GetAttribute("rad:source:hiddenFromEstimator").Get() == (
            prim.GetName() == "Drum"
        )
    stage.GetSessionLayer().Clear()
    assert all(
        prim.GetAttribute("rad:source:isotopeId").Get() == "Cs-137" for prim in stage.Traverse()
    )


def test_activity_bars_and_position_rings_do_not_replace_source_data():
    usd = pytest.importorskip("pxr.Usd")
    geom = pytest.importorskip("pxr.UsdGeom")
    visual = importlib.import_module("radcounter.isaac.visualization")
    stage = usd.Stage.CreateInMemory()
    layer = visual.SourceEstimateVisualizer(stage)
    pos = [[1, 2, 0.1], [2, 2, 0.5]]
    source, uncertainty = layer.author(pos, [3e6, 1e6], activity_standard_deviation_bq=[2e5, 1e5])
    curves = geom.Points.Get(stage, uncertainty)
    assert curves.GetPrim().GetAttribute("rad:visualization:annotationOnly").Get()
    points = np.asarray(curves.GetPointsAttr().Get()).reshape(2, -1, 3)
    np.testing.assert_allclose(points[:, -1, 2] - points[:, 0, 2], [0.32, 0.16], atol=1e-7)
    np.testing.assert_allclose(geom.Points.Get(stage, source).GetPointsAttr().Get(), pos)
    layer.author(pos, [3e6, 1e6], position_standard_deviation_m=[0.2, 0.3])
    rings = np.asarray(curves.GetPointsAttr().Get()).reshape(2, -1, 3)
    radii = np.linalg.norm(rings - np.asarray(pos)[:, None, :], axis=2)
    np.testing.assert_allclose(radii[0], 0.2, atol=2e-7)
    np.testing.assert_allclose(radii[1], 0.3, atol=2e-7)
    layer.author(pos, [3e6, 1e6])
    assert not stage.GetPrimAtPath(uncertainty)


def test_absent_configured_materials_are_zero_padded() -> None:
    paths = _ensure_material_columns(np.asarray([[0.4, 0.2]]), material_count=3)
    np.testing.assert_allclose(paths, [[0.4, 0.2, 0.0]])


def test_source_points_follow_parent_rotation_scale_and_translation():
    usd = pytest.importorskip("pxr.Usd")
    geom = pytest.importorskip("pxr.UsdGeom")
    gf = pytest.importorskip("pxr.Gf")
    stage = usd.Stage.CreateInMemory()
    parent = geom.Xform.Define(stage, "/Carrier")
    translate = parent.AddTranslateOp()
    parent.AddRotateZOp().Set(30)
    child = geom.Xform.Define(stage, "/Carrier/Source")
    child.AddScaleOp().Set((2.0, 3.0, 0.5))
    points = np.array([[2.0, 0, -1], [0, 3, 1], [4, -5, 6]])
    for shift in ((4, -2, 1), (-1, 3, -2)):
        translate.Set(shift)
        transform = geom.XformCache().GetLocalToWorldTransform(child.GetPrim())
        expected = [transform.Transform(gf.Vec3d(*point)) for point in points]
        np.testing.assert_allclose(
            IsaacRadiationSimulation._world_points(child.GetPrim(), points),
            expected,
            atol=1e-14,
            rtol=0,
        )


def test_runtime_detects_atomic_map_updates_and_rejects_stale_or_invalid_data(tmp_path):
    usd = pytest.importorskip("pxr.Usd")
    from radcounter.core.scene import SurfaceActivityMap

    stage = usd.Stage.Open(str(ROOT / "assets/environments/radcounter_vertical_slice.usda"))
    stage.SetEditTarget(stage.GetSessionLayer())
    floor = stage.GetPrimAtPath("/World/ContaminatedFloor")
    path = tmp_path / "activity.npz"
    floor.GetAttribute("rad:source:activityMapUri").Set(str(path))
    data = SurfaceActivityMap.load(
        "floor_activity.npz", base_directory=ROOT / "assets/contaminated_objects"
    )
    data.save(path)
    sim = IsaacRadiationSimulation.from_config(
        stage, ROOT / "configs/scenarios/vertical_slice.runtime.json", require_native=False
    )
    previous = sim._surface_map(floor)
    sim.synchronize()
    assert previous is sim._surface_map(floor)
    before = previous.activity_bq.sum()
    data.activity_bq *= 0.5
    data.save(path)
    sim.synchronize()
    assert sim._surface_map(floor) is not previous
    surface = next(s for s in sim.sources if s.prim_path == str(floor.GetPath()))
    assert surface.total_activity_bq == pytest.approx(0.5 * before)
    np.savez(path, activity_bq=[1.0], triangle_indices=[0])
    with pytest.raises(ValueError, match="cover exactly"):
        sim.synchronize()
    path.unlink()
    with pytest.raises(FileNotFoundError):
        sim.synchronize()


def test_stationary_point_prior_can_be_fitted_without_modifying_sources_or_rates():
    usd = pytest.importorskip("pxr.Usd")
    stage = usd.Stage.Open(str(ROOT / "assets/environments/radcounter_vertical_slice.usda"))
    config = ROOT / "configs/scenarios/vertical_slice.runtime.json"
    sim = IsaacRadiationSimulation.from_config(stage, config, require_native=False)
    sources = sim.sources
    original = sim.expected_rates()
    position = [2.9, 0.0, 0.5]
    sim.add_point_hypothesis("LoadingBay", position, "Cs-137")
    position[0] = 1.0
    public = sim.public_source_response()
    assert public.source_paths == ("/World/ContaminatedFloor", "/Candidates/LoadingBay")
    assert sim.sources is sources and sim.expected_rates() == original
    np.testing.assert_array_equal(public.source_positions_world_m[-1], [2.9, 0.0, 0.5])
    assert not stage.GetPrimAtPath("/Candidates/LoadingBay")
    with pytest.raises(ValueError, match="already in use"):
        sim.add_point_hypothesis("LoadingBay", position, "Cs-137")
    with pytest.raises(ValueError, match="hidden"):
        sim.public_source_response(source_paths=["/World/HiddenContaminatedDrum"])
    drum = stage.GetPrimAtPath("/World/HiddenContaminatedDrum")
    drum.GetAttribute("rad:source:activityBq").Set(0.0)
    sim.synchronize()
    assert sim.expected_rates() != original
    np.testing.assert_array_equal(
        public.source_rate_cps_per_bq, sim.public_source_response().source_rate_cps_per_bq
    )


def test_mobile_case_hypothesis_follows_geometry_without_source_metadata():
    usd = pytest.importorskip("pxr.Usd")
    geo = pytest.importorskip("pxr.UsdGeom")
    sdf = pytest.importorskip("pxr.Sdf")
    stage = usd.Stage.Open(str(ROOT / "assets/environments/radcounter_vertical_slice.usda"))
    shift = geo.Xform.Define(stage, "/Case").AddTranslateOp()
    for side, x in (("A", -0.09), ("B", 0.09)):
        part = geo.Cube.Define(stage, "/Case/" + side)
        part.AddTranslateOp().Set((x, 0, 0))
        part.GetPrim().CreateAttribute("rad:material:id", sdf.ValueTypeNames.String).Set("steel")
    sim = IsaacRadiationSimulation.from_config(
        stage, ROOT / "configs/scenarios/vertical_slice.runtime.json", require_native=False
    )
    original = sim.expected_rates()
    sim.add_carrier_hypothesis("SampleCase", "/Case/A", "/Case/B", "Cs-137")
    for xyz in ((2.4, 0, 0.5), (-4.6, 2.6, 0.5)):
        shift.Set(xyz)
        sim.synchronize()
        response = sim.public_source_response()
        assert response.source_paths[-1] == "/Candidates/SampleCase"
        np.testing.assert_allclose(response.source_positions_world_m[-1], xyz)
        assert sim.expected_rates() == original
    stage.RemovePrim("/Case/B")
    with pytest.raises(ValueError, match="housing"):
        sim.public_source_response()


def test_same_scattered_counts_can_be_fitted_with_uncollided_public_columns():
    from dataclasses import replace

    from radcounter.core.robot_monitoring import photon_model_text

    usd = pytest.importorskip("pxr.Usd")
    pytest.importorskip("_radcounter_embree")
    stage = usd.Stage.Open(str(ROOT / "assets/environments/radcounter_vertical_slice.usda"))
    path = ROOT / "configs/scenarios/vertical_slice.runtime.json"
    full = RuntimeConfiguration.from_json(
        path, photon_transport="multiple_scatter", scatter_histories=512
    )
    bare = RuntimeConfiguration.from_json(path, photon_transport="uncollided")
    with pytest.raises(ValueError, match="multiple_scatter"):
        replace(bare, direct_fit=True)
    mixed = replace(full, direct_fit=True)
    assert "Direct fit" in photon_model_text(mixed)
    assert mixed.photon_settings["public_transport"] == "uncollided"
    assert "public_transport" not in full.photon_settings
    control = IsaacRadiationSimulation(stage, bare)
    reference = control.public_source_response()

    def observe(config):
        sim = IsaacRadiationSimulation(stage, config)
        if config.direct_fit:
            probe = sim.detectors[0]
            position = (0.7, 0, 0.8)
            assert sim.public_point_rate(position, "Cs-137", probe) == pytest.approx(
                control.public_point_rate(position, "Cs-137", probe), abs=1e-16
            )
        now = [0.0]

        def advance():
            now[0] += 0.5

        return sim.measure(
            duration_s=1, capture_public_response=True, advance_physics=advance,
            simulation_time_s=lambda: now[0], sample_period_s=0.5,
        )

    a, b = observe(full), observe(mixed)
    for x, y in zip(a, b, strict=True):
        assert x.detector_path == y.detector_path
        np.testing.assert_array_equal(x.counts_per_bin, y.counts_per_bin)
        np.testing.assert_array_equal(x.expected_rate_cps_per_bin, y.expected_rate_cps_per_bin)
    before, after = a[0].public_exposure.response, b[0].public_exposure.response
    assert before.source_paths == after.source_paths == reference.source_paths
    assert before.detector_paths == after.detector_paths == reference.detector_paths
    np.testing.assert_allclose(
        after.source_rate_cps_per_bq, reference.source_rate_cps_per_bq, rtol=1e-12, atol=0
    )
    assert before.source_rate_cps_per_bq.sum() > after.source_rate_cps_per_bq.sum()


def test_scattered_usd_measurements_and_public_templates_follow_stage_edits():
    from dataclasses import replace

    usd = pytest.importorskip("pxr.Usd")
    pytest.importorskip("_radcounter_embree")
    stage = usd.Stage.Open(str(ROOT / "assets/environments/radcounter_vertical_slice.usda"))
    path = ROOT / "configs/scenarios/vertical_slice.runtime.json"
    sim = IsaacRadiationSimulation.from_config(
        stage, path, photon_transport="multiple_scatter", scatter_histories=1024
    )
    model = sim.configuration.buildup_model
    spectra = sim.expected_spectrum_components()
    public = sim.public_source_response()
    assert len(public.detector_paths) == 5
    assert public.source_paths == ("/World/ContaminatedFloor",)
    with pytest.raises(ValueError, match="hidden"):
        sim.public_source_response(source_paths=["/World/HiddenContaminatedDrum"])
    records = sim.measure(duration_s=2)
    exported, *_ = _runtime.measurement_payload(records)["measurements"]
    assert exported["counts_per_bin"] == records[0].counts_per_bin.tolist()
    assert not any(k.startswith("expected_") for k in exported)
    full, *_ = _runtime.measurement_payload(records, evaluation=True)["measurements"]
    assert full["expected_rate_cps"] == records[0].expected_rate_cps
    assert native_transport_used(sim.transport.statistics, "multiple_scatter")
    assert not native_transport_used(
        {"native_trace_calls": 1, "traced_rays": 25}, "multiple_scatter"
    )
    for record in records:
        assert record.buildup_model_name == "multiple_scatter"
        prediction = spectra[record.detector_path]
        assert prediction.primary_cps_per_bin[0] == 0
        assert prediction.corrected_source_cps_per_bin[0] > 0
        np.testing.assert_array_equal(
            prediction.total_cps_per_bin, record.expected_rate_cps_per_bin
        )
    first = model.statistics
    # Modifying the truth activity cannot change the public per-Bq response.
    sim.sources = tuple(replace(s, activity_bq=s.activity_bq * 0.3) for s in sim.sources)
    public_after = sim.public_source_response()
    np.testing.assert_array_equal(
        public.source_rate_cps_per_bq, public_after.source_rate_cps_per_bq
    )
    pose = sim.detectors[0].position_m
    poses = np.stack((pose, pose + [0.15, 0, 0]))
    after = sim.fixed_response_snapshot(poses)
    assert np.isclose(sim.dose_proxy_map(poses)[0], after.source_cps[0])
    assert model.statistics["histories"] == first["histories"]
    assert model.statistics["scored_probes"] == first["scored_probes"] + len(sim.sources)
    # The same stage now has a new shield pose. Never reuse a collision
    # path based only on the source-to-detector segment.
    stage.GetPrimAtPath("/World/LeadShield").GetAttribute("xformOp:translate").Set((2.0, 0.0, 0.0))
    assert sim.synchronize()
    updated = sim.expected_spectra()
    assert model.statistics["histories"] == 2 * first["histories"]
    assert model.statistics["reused_apertures"] > 0
    other = IsaacRadiationSimulation.from_config(
        stage, path, photon_transport="multiple_scatter", scatter_histories=1024
    )
    check = other.expected_spectra()
    for detector, spectrum in updated.items():
        np.testing.assert_allclose(spectrum, check[detector], rtol=1e-12)
    corrected = IsaacRadiationSimulation(
        stage, replace(sim.configuration, buildup_model=replace(model, local_bremsstrahlung=True))
    )
    assert (
        corrected.fixed_response_snapshot(poses).detector_response_id
        != sim.fixed_response_snapshot(poses).detector_response_id
    )


@pytest.mark.parametrize("mode", ["uncollided", "multiple_scatter"])
def test_detector_rotation_updates_acquisition_public_fit_and_fixed_views(tmp_path, mode):
    usd = pytest.importorskip("pxr.Usd")
    geo = pytest.importorskip("pxr.UsdGeom")
    pytest.importorskip("_radcounter_embree")
    from radcounter.isaac.runtime.acquisition import IsaacTimeResolvedAcquisition

    stage = usd.Stage.Open(str(ROOT / "assets/environments/radcounter_vertical_slice.usda"))
    settings = json.loads((ROOT / "configs/scenarios/vertical_slice.runtime.json").read_text())
    gain = np.array([0, 0.5, 1.0])[:, None, None]
    matrix = np.broadcast_to(gain * 75e-6, (3, 2, 1))
    np.savez(
        tmp_path / "matrix.npz",
        energy_keV=[80, 700],
        edges_keV=[0, 800],
        cosines=[-1, 0, 1],
        area_m2=matrix,
    )
    settings["detectors"]["gamma-counter"] = {
        "response_npz": "matrix.npz", "front_local": [1, 0, 0],
        "dead_time_s": 0, "background_cps_per_bin": [2],
    }
    config = tmp_path / "runtime.json"
    config.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match="directional"):
        RuntimeConfiguration.from_json(config, photon_transport="primary_only")
    path = "/World/DetectorStations/Protected"
    turn = geo.Xformable(stage.GetPrimAtPath("/World/DetectorStations")).AddRotateZOp()
    turn.Set(0)
    sim = IsaacRadiationSimulation.from_config(
        stage, config, photon_transport=mode,
        scatter_histories=512 if mode == "multiple_scatter" else None,
    )
    # The parent rotates about this station. Its position remains fixed.
    sim.add_point_hypothesis("Beacon", (0.7, 0, 0.8), "Cs-137")
    acq = IsaacTimeResolvedAcquisition(
        sim, integration_time_s=1, maximum_sample_interval_s=0.5,
        seed=7, detector_paths=[path],
    )
    model = sim.configuration.buildup_model
    poses = np.array([[0, 0, 0.8]])
    predictions, fits, ids, histories = [], [], [], []
    for i, axis in enumerate(([1, 0, 0], [0, 1, 0], [-1, 0, 0])):
        turn.Set(90 * i)
        acq.sample(0.5 * i)
        actual = acq.rate_samples[-1]["fronts_world"][path]
        np.testing.assert_allclose(actual, axis, atol=1e-12)
        loc = next(d for d in sim.detectors if d.prim_path == path)
        np.testing.assert_allclose(loc.position_m, poses[0])
        live = sim.expected_rates(detector_paths=[path])[path]
        predicted = sim.fixed_response_snapshot(poses, fronts_world=[actual])
        assert live == pytest.approx(predicted.total_cps[0])
        np.testing.assert_allclose(
            sim.dose_proxy_map(poses, fronts_world=[actual]), predicted.source_cps
        )
        response = sim.public_source_response(detector_paths=[path])
        assert response.source_paths == ("/World/ContaminatedFloor", "/Candidates/Beacon")
        np.testing.assert_allclose(
            response.source_rate_cps_per_bq[0, 1],
            sim.public_point_rate((0.7, 0, 0.8), "Cs-137", loc),
        )
        predictions.append(live)
        fits.append(response.source_rate_cps_per_bq[0, 1])
        ids.append(predicted.detector_response_id)
        histories.append(model.statistics["histories"])
    assert len(set(ids)) == 3 and len(set(histories)) == 1
    assert np.ptp(predictions) > 0 and fits[0] > fits[1] > fits[2]
    assert len(acq.observations) == 1
    assert sim.fixed_response_snapshot(poses).total_cps[0] == pytest.approx(predictions[0])
    with pytest.raises(ValueError, match="direction"):
        sim.fixed_response_snapshot(poses, fronts_world=[[0, 0, 0]])
    # The clock reaches 1 s but the steering count ends at 0.75 s.
    # Integrate the first half step fully, then just half of the next.
    from radcounter.isaac.workflow import IsaacPublicPoissonEstimator, IsaacWorkflowServices

    turn.Set(0)
    clock = [0.0]

    def advance():
        clock[0] += 0.5
        turn.Set(180 * clock[0])

    records = sim.measure(
        duration_s=0.75,
        detector_paths=[path],
        advance_physics=advance,
        simulation_time_s=lambda: clock[0],
        sample_period_s=0.5,
    )
    (record,) = records
    dt = np.array([0.25, 0.4375, 0.0625])
    np.testing.assert_allclose(record.public_exposure.durations_s, dt)
    assert record.expected_rate_cps == pytest.approx(dt @ predictions / 0.75)
    readings = IsaacWorkflowServices._public(records)
    exported = readings[0].as_dict()
    assert sum(exported["counts_per_bin"]) == record.counts
    assert "public_exposure" not in exported and "expected_rate_cps" not in exported
    # The visible beacon is deliberately the only fitted hypothesis.
    # Check the likelihood against count data, not against private activity.
    solver = IsaacPublicPoissonEstimator(sim, source_paths=["/Candidates/Beacon"])
    estimate = solver(readings, None)
    assert solver.last_audit["response_samples"] == 3
    activity = max(0, record.counts - 0.75 * 2) / (dt @ fits)
    assert estimate.source_strength_bq[0] == pytest.approx(activity, rel=1e-5)
    # Even after a later turn, the previous observation retains its own exposure.
    turn.Set(45)
    sim.synchronize()
    np.testing.assert_allclose(solver(readings, None).source_strength_bq, [activity], rtol=1e-5)
    from dataclasses import replace

    with pytest.raises(ValueError, match="coincide"):
        solver((replace(readings[0], duration_s=1.0),), None)


def test_moving_case_shares_strength_only_during_a_declared_interval():
    from types import SimpleNamespace

    from radcounter.isaac.workflow import IsaacPublicPoissonEstimator

    def measure(start, counts, coefficient, name="case"):
        # Only public counts and changing exposure. There is no simulator.
        response = SimpleNamespace(
            detector_paths=("det",), source_paths=(name,), template_kinds=("point",),
            source_positions_world_m=np.array([[start, 0, 0.5]]),
            source_rate_cps_per_bq=np.array([[coefficient]]),
            background_rate_cps=np.zeros(1), dead_time_s=np.zeros(1),
        )
        exposure = SimpleNamespace(
            start_s=start, end_s=start + 1, durations_s=[1.0], response=response
        )
        return (SimpleNamespace(
            detector_path="det", counts=counts, duration_s=1,
            started_sim_s=start, completed_sim_s=start + 1, public_exposure=exposure,
        ),)

    fit = IsaacPublicPoissonEstimator(None)
    single = fit(measure(2, 10, 0.5), None)
    assert single.source_strength_bq[0] == pytest.approx(20)
    fit.begin_constant_activity_interval()
    first = fit(measure(0, 5, 1.0), None)
    with pytest.raises(ValueError, match="disjoint"):
        fit(measure(0, 5, 1.0), first)
    with pytest.raises(ValueError, match="candidates"):
        fit(measure(2, 10, 0.5, "other"), first)
    joint = fit(measure(2, 10, 0.5), first)
    assert joint.source_strength_bq[0] == pytest.approx(10, rel=1e-6)
    assert fit.last_audit["fit_windows"] == 2
    assert fit.last_audit["observed_counts"] == [10]
    np.testing.assert_allclose(fit.last_audit["predicted_counts"], [5], rtol=1e-6)
    fit.begin_constant_activity_interval()
    after = fit(measure(4, 1, 0.5), joint)
    assert after.source_strength_bq[0] == pytest.approx(2, rel=1e-6)
    assert fit.last_audit["fit_windows"] == 1


def test_public_window_detects_a_shield_edit_already_seen_by_a_second_acquisition():
    usd = pytest.importorskip("pxr.Usd")
    pytest.importorskip("_radcounter_embree")
    stage = usd.Stage.Open(str(ROOT / "assets/environments/radcounter_vertical_slice.usda"))
    sim = IsaacRadiationSimulation.from_config(
        stage, ROOT / "configs/scenarios/vertical_slice.runtime.json",
        photon_transport="uncollided",
    )
    path = "/World/DetectorStations/Protected"
    sim.add_point_hypothesis("Beacon", [2.8, 0, 0.8], "Cs-137")
    before = sim.public_source_response(detector_paths=[path])
    now = [0.0]

    def advance():
        stage.GetPrimAtPath("/World/LeadShield").GetAttribute("xformOp:translate").Set((2, 0, 0))
        assert sim.synchronize()
        now[0] = 1

    (record,) = sim.measure(
        duration_s=1, detector_paths=[path], simulation_time_s=lambda: now[0],
        advance_physics=advance, sample_period_s=1, capture_public_response=True,
    )
    after = sim.public_source_response(detector_paths=[path])
    old = before.source_rate_cps_per_bq
    new = after.source_rate_cps_per_bq
    assert not np.array_equal(old, new)
    np.testing.assert_allclose(record.public_exposure.kernels, np.stack([old, new]))
    np.testing.assert_allclose(record.public_exposure.durations_s, [0.5, 0.5])


def test_only_edited_subtrees_and_simulated_bodies_need_transform_polling(monkeypatch):
    usd = pytest.importorskip("pxr.Usd")
    geom = pytest.importorskip("pxr.UsdGeom")
    physics = pytest.importorskip("pxr.UsdPhysics")
    sdf = pytest.importorskip("pxr.Sdf")
    pytest.importorskip("_radcounter_embree")
    stage = usd.Stage.CreateInMemory()
    rack = geom.Xform.Define(stage, "/Rack").AddTranslateOp()
    camera = geom.Camera.Define(stage, "/Cam").AddTranslateOp()
    marks = geom.Points.Define(stage, "/Marks").CreatePointsAttr([(2, 0, 1)])
    carrier = geom.Xform.Define(stage, "/Carrier")
    physics.RigidBodyAPI.Apply(carrier.GetPrim())
    body = carrier.AddTranslateOp()
    for path in ("/Wall", "/Rack/A", "/Rack/B", "/Carrier/Panel"):
        p = geom.Cube.Define(stage, path).GetPrim()
        p.CreateAttribute("rad:material:id", sdf.ValueTypeNames.String).Set("steel")
    config = RuntimeConfiguration.from_json(ROOT / "configs/scenarios/vertical_slice.runtime.json")
    transport = NativeStageTransport(stage, config)
    checks = []
    read = transport._definition

    def track(prim, cache):
        checks.append(str(prim.GetPath()))
        return read(prim, cache)

    monkeypatch.setattr(transport, "_definition", track)
    camera.Set((1, 0, 0))
    marks.Set([(3, 0, 1)])
    assert not transport.synchronize_transforms()
    assert checks == ["/Carrier/Panel"]
    checks.clear()
    rack.Set((2, 0, 0))
    assert set(transport.synchronize_transforms()) == {"/Rack/A", "/Rack/B"}
    assert sorted(checks) == ["/Carrier/Panel", "/Rack/A", "/Rack/B"]
    body.Set((3, 0, 0))
    transport._pending_geometry.clear()  # Emulate a silent physics write.
    assert transport.synchronize_transforms() == ("/Carrier/Panel",)
    stage.RemovePrim("/Rack/A")
    assert transport.synchronize_transforms() == ("/Rack/A",)
    stage.GetPrimAtPath("/Wall").GetAttribute("size").Set(0.5)
    assert transport.synchronize_transforms() == ("/Wall",)


def test_interrupted_native_edit_rebuilds_before_cached_rays_can_be_reused():
    usd = pytest.importorskip("pxr.Usd")
    geom = pytest.importorskip("pxr.UsdGeom")
    sdf = pytest.importorskip("pxr.Sdf")
    pytest.importorskip("_radcounter_embree")
    stage = usd.Stage.CreateInMemory()
    plate = geom.Cube.Define(stage, "/Plate")
    plate.GetPrim().CreateAttribute("rad:material:id", sdf.ValueTypeNames.String).Set("lead")
    shift = plate.AddTranslateOp()
    shift.Set((1, 2, 0))
    plate.AddScaleOp().Set((0.02, 0.4, 0.4))
    cfg = RuntimeConfiguration.from_json(
        ROOT / "configs/scenarios/vertical_slice.runtime.json", photon_transport="uncollided"
    )
    transport = NativeStageTransport(stage, cfg)
    origins, probes = np.zeros((1, 3)), np.array([[2.0, 0, 0]])
    args = (transport, origins, probes, [661.657], [1.0], cfg.detectors["gamma-counter"])
    assert transport.path_lengths(origins, probes).sum() == 0
    before = cfg.buildup_model.kernel(*args)[0].sum()
    original = transport._scene

    class Interrupt:
        revision = original.revision
        update_instance_transform = original.update_instance_transform

        def commit(self):
            raise RuntimeError("commit failed")

    transport._scene = Interrupt()
    shift.Set((1, 0, 0))
    with pytest.raises(RuntimeError, match="commit failed"):
        transport.synchronize_transforms()
    with pytest.raises(RuntimeError, match="synchronize"):
        transport.path_lengths(origins, probes)
    with pytest.raises(RuntimeError, match="synchronize"):
        cfg.buildup_model.kernel(*args)
    assert transport.synchronize_transforms() == ("/Plate",)
    assert transport.path_lengths(origins, probes).sum() == pytest.approx(0.04, abs=2e-6)
    assert cfg.buildup_model.kernel(*args)[0].sum() < before


def test_scatter_refresh_covers_grazing_sphere_and_skipped_revisions():
    from dataclasses import replace

    usd = pytest.importorskip("pxr.Usd")
    geom = pytest.importorskip("pxr.UsdGeom")
    sdf = pytest.importorskip("pxr.Sdf")
    pytest.importorskip("_radcounter_embree")
    stage = usd.Stage.CreateInMemory()
    plate = geom.Cube.Define(stage, "/plate")
    plate.GetPrim().CreateAttribute("rad:material:id", sdf.ValueTypeNames.String).Set("lead")
    shift = plate.AddTranslateOp()
    shift.Set((0.5, 0.5, 0.0))
    plate.AddScaleOp().Set((0.025, 0.2, 0.4))
    cfg = RuntimeConfiguration.from_json(
        ROOT / "configs/scenarios/vertical_slice.runtime.json",
        photon_transport="multiple_scatter",
        scatter_histories=512,
    )
    transport = NativeStageTransport(stage, cfg)
    model = cfg.buildup_model
    cold = replace(model, cache_mib=0)
    origins = np.array([[0, 0, 0], [0, -1, 0]])
    probes = np.array([[1, 0, 0], [1, -1, 0]])
    args = (transport, origins, probes, [661.657], [1.0], cfg.detectors["gamma-counter"])
    initial = model.kernel(*args)
    # The closest edge misses the center ray by 1 cm. Part of the cone
    # still intersects lead, so the aperture score must be recalculated.
    shift.Set((0.5, 0.210, 0.0))
    assert transport.synchronize_transforms()
    changed = model.kernel(*args)
    assert changed[0][0, 0].sum() < initial[0][0, 0].sum()
    assert 0 < model.statistics["reused_apertures"] < 4
    np.testing.assert_array_equal(changed, cold.kernel(*args))
    count = model.statistics["reused_apertures"]
    for y in (0.7, 0.8):
        shift.Set((0.5, y, 0))
        assert transport.synchronize_transforms()
    np.testing.assert_array_equal(model.kernel(*args), cold.kernel(*args))
    assert model.statistics["reused_apertures"] == count


def test_scatter_configuration_and_cli_preserve_recorded_run_defaults(tmp_path):
    import json

    from radcounter.core.system_profiles import resolve_system_selection
    from scripts.run_gui_validation import _arguments, _selected_photon_transport

    path = ROOT / "configs/scenarios/vertical_slice.runtime.json"
    payload = json.loads(path.read_text())
    payload["photon_buildup"] = {"mode": "multiple_scatter", "histories": 1234, "workers": 1}
    config = tmp_path / "runtime.json"
    config.write_text(json.dumps(payload))
    assert RuntimeConfiguration.from_json(config).buildup_model.histories == 1234
    override = RuntimeConfiguration.from_json(config, scatter_histories=2456)
    assert override.buildup_model.workers == 1
    assert override.buildup_model.histories == 2456
    payload["photon_buildup"]["probe_radius_m"] = 0.054
    payload["photon_buildup"]["density_g_cm3"] = {"concrete": 2.195}
    payload["photon_buildup"]["rayleigh_samples"] = 4
    config.write_text(json.dumps(payload))
    assert RuntimeConfiguration.from_json(config).photon_settings["rayleigh_samples"] == 4
    control = RuntimeConfiguration.from_json(config, photon_transport="uncollided")
    assert control.buildup_model.uncollided_only
    assert control.buildup_model.rayleigh_samples == 0
    assert control.photon_settings["probe_radius_m"] == 0.054
    assert control.photon_settings["density_g_cm3"] == {"concrete": 2.195}
    assert control.photon_settings["mode"] == "uncollided"
    with pytest.raises(SystemExit):
        _arguments(["--photon-transport", "uncollided", "--scatter-histories", "256"])
    assert _arguments([]).photon_transport is None
    for profile in ("vertical-slice", "fukushima-packbot"):
        choice = resolve_system_selection(profile_id=profile)
        assert _selected_photon_transport(_arguments([]), choice) is None
        assert (
            _selected_photon_transport(_arguments(["--interactive"]), choice) == "multiple_scatter"
        )
        custom = _arguments(["--interactive", "--runtime-config", str(path)])
        assert _selected_photon_transport(custom, choice) is None
        direct = _arguments(["--interactive", "--photon-transport", "primary_only"])
        assert _selected_photon_transport(direct, choice) == "primary_only"
    assert _arguments(["--scatter-histories", "4096"]).photon_transport == "multiple_scatter"
    with pytest.raises(SystemExit):
        _arguments(["--scatter-histories", "0"])
    with pytest.raises(ValueError, match="requires multiple_scatter"):
        RuntimeConfiguration.from_json(path, scatter_histories=10)


def test_native_scene_cannot_return_more_materials_than_configured() -> None:
    with pytest.raises(ValueError, match="4 material columns"):
        _ensure_material_columns(np.ones((2, 4)), material_count=3)


def test_ray_cache_evicts_least_recent_batch_and_bypasses_oversized_requests() -> None:
    usd = pytest.importorskip("pxr.Usd")
    pytest.importorskip("_radcounter_embree")
    configuration = RuntimeConfiguration.from_json(
        ROOT / "configs/scenarios/vertical_slice.runtime.json"
    )
    transport = NativeStageTransport(usd.Stage.CreateInMemory(), configuration)
    bytes_per_ray = (6 + len(configuration.materials)) * np.dtype(np.float64).itemsize
    transport._ray_cache_budget_bytes = 2 * bytes_per_ray

    def trace(first_x: float, rays: int = 1) -> np.ndarray:
        origins = np.full((rays, 3), first_x)
        targets = origins + 1
        return transport.path_lengths(origins, targets)

    first = trace(0)
    with pytest.raises(ValueError, match="equal shape"):
        transport.path_lengths(np.zeros((1, 3)), np.ones(3))
    trace(2)
    np.testing.assert_array_equal(trace(0), first)
    trace(4)
    oversized = trace(6, 3)
    np.testing.assert_array_equal(oversized, np.zeros((3, len(configuration.materials))))
    assert transport.statistics["ray_cache_payload_bytes"] == 2 * bytes_per_ray
    assert transport.statistics["ray_cache_entries"] == 2
    trace(0)
    trace(2)
    assert transport.statistics["cache_hits"] == 2
    assert transport.statistics["native_trace_calls"] == 5


def test_cache_refresh_includes_rays_rounded_onto_native_material_boundary() -> None:
    usd = pytest.importorskip("pxr.Usd")
    pytest.importorskip("_radcounter_embree")
    from pxr import Sdf, UsdGeom

    stage = usd.Stage.CreateInMemory()
    configuration = RuntimeConfiguration.from_json(
        ROOT / "configs/scenarios/vertical_slice.runtime.json"
    )
    transport = NativeStageTransport(stage, configuration)
    origins = np.asarray([[-2.0, 0.5000000001, 0.0]])
    targets = np.asarray([[2.0, 0.5000000001, 0.0]])
    assert not np.any(transport.path_lengths(origins, targets))
    cube = UsdGeom.Cube.Define(stage, "/Lead")
    cube.CreateSizeAttr(1.0)
    cube.GetPrim().CreateAttribute("rad:material:id", Sdf.ValueTypeNames.String).Set("lead")
    transport.synchronize_transforms()

    refreshed = transport.path_lengths(origins, targets)
    fresh = transport._trace_paths(origins, targets)
    assert np.isclose(fresh.sum(), 1.0)
    np.testing.assert_array_equal(refreshed, fresh)


def test_native_usd_reference_transposes_column_vector_transform() -> None:
    matrix = np.asarray(
        [
            [0.0, -0.001, 0.0, -35.0],
            [0.001, 0.0, 0.0, 2.0],
            [0.0, 0.0, 0.001, 3.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    rows = np.asarray(_usd_row_matrix_values(matrix))
    np.testing.assert_allclose(rows, matrix.T)
    np.testing.assert_allclose(rows[3, :3], (-35.0, 2.0, 3.0))


def test_millimetre_cad_cooks_local_edges_without_changing_world_points(tmp_path):
    usd = pytest.importorskip("pxr.Usd")
    geom = pytest.importorskip("pxr.UsdGeom")
    from radcounter.isaac.usd.environment import EnvironmentUsdWriter

    from radcounter.core.environment import EnvironmentImportConfig, EnvironmentImportPipeline

    source = tmp_path / "plant.usdc"
    stage = usd.Stage.CreateNew(str(source))
    root = geom.Xform.Define(stage, "/Plant")
    stage.SetDefaultPrim(root.GetPrim())
    geom.SetStageMetersPerUnit(stage, 0.001)
    geom.SetStageUpAxis(stage, geom.Tokens.z)
    points = np.array([[0, 0, 0], [3000, 0, 0], [0, 1500, 0]], dtype=np.float32)
    for name in ("Panel", "Animated", "Assembly"):
        mesh = geom.Mesh.Define(stage, "/Plant/" + name)
        mesh.AddTranslateOp().Set((500, 0, 200))
        mesh.CreatePointsAttr(points)
        mesh.CreateExtentAttr([(0, 0, 0), (3000, 1500, 0)])
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    geom.Mesh.Get(stage, "/Plant/Animated").GetPointsAttr().Set(points * 2, 1.0)
    geom.Xform.Define(stage, "/Plant/Assembly/Anchor")
    stage.GetRootLayer().Save()
    cfg = EnvironmentImportConfig(uri=str(source), cache_directory=str(tmp_path / "cache"))
    result = EnvironmentImportPipeline().import_environment(cfg, base_directory=tmp_path)
    path = EnvironmentUsdWriter().write_import(result)
    assert path.suffix == ".usdc"
    scene = usd.Stage.Open(str(path))
    panel = geom.Mesh.Get(scene, "/World/Environment/Panel")
    local = np.array(panel.GetPointsAttr().Get())
    assert local.max() < 4
    transform = geom.XformCache().GetLocalToWorldTransform(panel.GetPrim())
    actual = np.c_[local, np.ones(len(local))] @ np.asarray(transform)
    np.testing.assert_allclose(actual[:, :3], points / 1000 + [0.5, 0, 0.2], atol=1e-8)
    np.testing.assert_array_equal(panel.GetExtentAttr().Get(), [local.min(0), local.max(0)])
    np.testing.assert_array_equal(panel.GetFaceVertexIndicesAttr().Get(), [0, 1, 2])
    for name in ("Animated", "Assembly"):
        other = geom.Mesh.Get(scene, "/World/Environment/" + name)
        np.testing.assert_array_equal(other.GetPointsAttr().Get(), points)
    np.testing.assert_array_equal(
        geom.Mesh.Get(stage, "/Plant/Panel").GetPointsAttr().Get(), points
    )


def test_runtime_detector_uses_binned_effective_area_and_rejects_extrapolation() -> None:
    detector = RuntimeDetector(
        detector_id="d",
        energy_bin_edges_keV=np.asarray((0.0, 500.0, 1000.0)),
        response_energy_keV=np.asarray((100.0, 1000.0)),
        effective_area_m2_per_bin=np.asarray(((0.02, 0.0), (0.0, 0.01))),
        background_cps_per_bin=np.asarray((0.1, 0.2)),
        dead_time_s=0.0,
    )
    np.testing.assert_allclose(detector.effective_area_m2(np.asarray((550.0,))), [[0.01, 0.005]])
    with pytest.raises(ValueError, match="does not cover"):
        detector.effective_area_m2(np.asarray((1001.0,)))


def test_vertical_slice_runtime_uses_canonical_detector_response_schema() -> None:
    configuration = RuntimeConfiguration.from_json(
        ROOT / "configs/scenarios/vertical_slice.runtime.json"
    )
    detector = configuration.detectors["gamma-counter"]
    assert detector.energy_bin_count == 4
    assert detector.effective_area_m2_per_bin.shape == (4, 4)
    assert configuration.buildup_model.model_name == "primary_only"


def test_calibrated_pulse_response_is_shared_by_live_and_public_predictions(tmp_path):
    usd = pytest.importorskip("pxr.Usd")
    pytest.importorskip("_radcounter_embree")
    # Pulse height groups are independent of the incident energies. Keeping
    # channels by their centers permits an explicit lower threshold.
    source = json.loads((ROOT / "configs/scenarios/vertical_slice.runtime.json").read_text())
    spec = {
        "response_npz": "measured.npz",
        "background_cps_per_bin": [0.1, 0.3],
        "dead_time_s": 1e-6,
        "energy_bin_edges_keV": [100, 300, 800],
    }
    source["detectors"] = {"gamma-counter": spec}
    path = tmp_path / "scene.json"
    path.write_text(json.dumps(source))
    matrix = np.array([[4, 3, 2, 1], [1, 2, 2, 5]]) * 1e-5
    np.savez(
        tmp_path / "measured.npz",
        edges_keV=[0, 100, 200, 300, 800],
        area_m2=matrix,
        energy_keV=[80, 800],
    )
    stage = usd.Stage.Open(str(ROOT / "assets/environments/radcounter_vertical_slice.usda"))
    sim = IsaacRadiationSimulation.from_config(
        stage, path, photon_transport="multiple_scatter", scatter_histories=512
    )
    detector = sim.configuration.detectors["gamma-counter"]
    np.testing.assert_allclose(
        detector.effective_area_m2_per_bin, np.array([[5, 1], [4, 5]]) * 1e-5
    )
    np.testing.assert_allclose(detector.effective_area_m2([440])[0], [4.5e-5, 3e-5])
    np.testing.assert_allclose(detector.effective_area_m2_at(440), [4.5e-5, 3e-5])
    response = sim.public_source_response()
    assert response.source_paths == ("/World/ContaminatedFloor",)
    # The public count estimator sees one coefficient per detector and
    # source, summed over channels before the dead-time correction.
    np.testing.assert_allclose(response.background_rate_cps, 0.4)
    (surface,) = (s for s in sim.sources if s.prim_path == response.source_paths[0])
    weights, _, _ = sim._public_template_activity(surface)
    for j, _, per_bin in sim._linear_rates(surface, weights, sim.detectors):
        assert per_bin.shape == (2,)
        assert response.source_rate_cps_per_bq[j, 0] == pytest.approx(per_bin.sum(), abs=1e-18)
    for measurement in sim.measure(duration_s=2):
        assert len(measurement.expected_rate_cps_per_bin) == 2
        np.testing.assert_array_less([0.0, 0.0], measurement.expected_rate_cps_per_bin)
    spec["response_energy_keV"] = [80, 800]
    path.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="choose one detector response"):
        RuntimeConfiguration.from_json(path)


def _assert_closed_outward(vertices: np.ndarray, triangles: np.ndarray) -> None:
    edge_counts: dict[tuple[int, int], int] = {}
    for triangle in triangles:
        for first, second in zip(triangle, np.roll(triangle, -1), strict=True):
            edge = tuple(sorted((int(first), int(second))))
            edge_counts[edge] = edge_counts.get(edge, 0) + 1
    assert set(edge_counts.values()) == {2}
    points = vertices[triangles]
    normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    centroids = points.mean(axis=1)
    assert np.all(np.einsum("ij,ij->i", normals, centroids) > 0.0)


def test_usd_mesh_orientation_and_holes_affect_transport():
    usd = pytest.importorskip("pxr.Usd")
    geom = pytest.importorskip("pxr.UsdGeom")
    stage = usd.Stage.CreateInMemory()
    mesh = geom.Mesh.Define(stage, "/Plate")
    mesh.CreatePointsAttr([(0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1), (1, 0, 0)])
    mesh.CreateFaceVertexCountsAttr([4, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 0, 4, 1])
    prim = mesh.GetPrim()
    _, right = NativeStageTransport._triangulate_mesh(prim)
    mesh.CreateFaceVertexIndicesAttr().Set([0, 3, 2, 1, 0, 1, 4])
    mesh.CreateOrientationAttr(geom.Tokens.leftHanded)
    _, left = NativeStageTransport._triangulate_mesh(prim)
    np.testing.assert_array_equal(left, right[[1, 0, 2]])
    mesh.CreateHoleIndicesAttr([0])
    _, trimmed = NativeStageTransport._triangulate_mesh(prim)
    np.testing.assert_array_equal(trimmed, right[2:])
    # PhysX and water treatment address the original face indices.
    with pytest.raises(ValueError, match="regenerate the face-indexed activity map"):
        IsaacRadiationSimulation._world_mesh(prim)
    mesh.GetHoleIndicesAttr().Set([2])
    with pytest.raises(ValueError, match="invalid hole"):
        NativeStageTransport._triangulate_mesh(prim)


def test_usd_sheet_cannot_become_an_open_solid_via_a_material_edit():
    usd = pytest.importorskip("pxr.Usd")
    geom = pytest.importorskip("pxr.UsdGeom")
    sdf = pytest.importorskip("pxr.Sdf")
    pytest.importorskip("_radcounter_embree")
    stage = usd.Stage.CreateInMemory()
    mesh = geom.Mesh.Define(stage, "/Surface")
    mesh.CreatePointsAttr([(0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)])
    mesh.CreateFaceVertexCountsAttr([3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
    mesh.CreateHoleIndicesAttr([0])
    prim = mesh.GetPrim()
    prim.CreateAttribute("rad:material:id", sdf.ValueTypeNames.String).Set("steel")
    prim.CreateAttribute("rad:material:thicknessM", sdf.ValueTypeNames.Double).Set(0.0008)
    mode = prim.CreateAttribute("rad:material:mode", sdf.ValueTypeNames.String)
    mode.Set("thin_sheet")
    cfg = RuntimeConfiguration.from_json(ROOT / "configs/scenarios/vertical_slice.runtime.json")
    scene = NativeStageTransport(stage, cfg)
    mode.Set("solid")
    with pytest.raises(ValueError, match="USD hole faces"):
        scene.synchronize_transforms()
    with pytest.raises(ValueError, match="USD hole faces"):
        NativeStageTransport(stage, cfg)


def test_sphere_transport_tessellation_is_closed_and_outward() -> None:
    vertices, triangles = NativeStageTransport._sphere_mesh_values(
        1.25, radial_segments=16, polar_segments=8
    )
    _assert_closed_outward(vertices, triangles)
    np.testing.assert_allclose(vertices.min(axis=0), (-1.25, -1.25, -1.25), atol=1e-12)
    np.testing.assert_allclose(vertices.max(axis=0), (1.25, 1.25, 1.25), atol=1e-12)


@pytest.mark.parametrize(
    ("axis", "expected_extent"),
    [("X", (2.0, 0.5, 0.5)), ("Y", (0.5, 2.0, 0.5)), ("Z", (0.5, 0.5, 2.0))],
)
def test_cylinder_transport_tessellation_tracks_usd_axis(
    axis: str, expected_extent: tuple[float, float, float]
) -> None:
    vertices, triangles = NativeStageTransport._cylinder_mesh_values(
        0.5, 4.0, radial_segments=16, axis=axis
    )
    _assert_closed_outward(vertices, triangles)
    np.testing.assert_allclose(vertices.max(axis=0), expected_extent, atol=1e-12)


def test_runtime_source_common_representation_conserves_activity() -> None:
    source = RuntimeSource(
        prim_path="/World/Source",
        isotope_id="Cs-137",
        source_type="volume",
        positions_m=np.asarray(((0.0, 0.0, 0.0), (0.1, 0.0, 0.0))),
        activity_bq=np.asarray((3.0, 7.0)),
        element_indices=np.asarray((0, 1)),
        hidden_from_estimator=False,
    )
    assert source.total_activity_bq == 10.0


def test_adaptive_surveys_keep_prior_geometry_sources_and_counting_stream() -> None:
    usd = pytest.importorskip("pxr.Usd")
    from pxr import Gf
    from radcounter.isaac.runtime import AdaptiveSurvey

    from radcounter.core.radiation.embree_native import native_embree_available

    if not native_embree_available():
        pytest.skip("native photon transport is required")
    stage = usd.Stage.Open(str(ROOT / "assets/environments/radcounter_vertical_slice.usda"))
    stage.SetEditTarget(stage.GetSessionLayer())
    sim = IsaacRadiationSimulation.from_config(
        stage,
        ROOT / "configs/scenarios/vertical_slice.runtime.json",
        photon_transport="multiple_scatter",
    )
    survey = AdaptiveSurvey(sim)
    rng = sim.rng.bit_generator.state
    probes = np.array([[0, 0, 0.55], [0, 1, 0.7], [-1.65, -1.55, 1.1]])
    a, b = survey.capture(), survey.capture()
    no_edit = survey.compare(probes, [(a, b)], batch_histories=512, looks=(4, 8))
    assert no_edit.identical_inputs.item()
    np.testing.assert_array_equal(no_edit.change_cps, 0)
    np.testing.assert_array_equal(no_edit.batches_per_probe, 4)
    plate = stage.GetPrimAtPath("/World/LeadShield").GetAttribute("xformOp:translate")
    plate.Set(Gf.Vec3d(1.5, 0, 0))
    c = survey.capture()
    pair = survey.compare(probes, [(a, c)], batch_histories=512, looks=(4, 8))
    assert not pair.identical_inputs.item()
    assert pair.change_cps[0, 0] < 0
    # Replaying the first pass is possible without looking at observed counts.
    plan = {(s.prim_path, s.isotope_id): 100_000 * j for j, s in enumerate(sim.sources)}
    screened = survey.compare(
        probes, [(a, c)], batch_histories=512, looks=(4, 8), window_s=20, initial_seeds=plan
    )
    assert (screened.batches_per_probe > 1).any()
    for n in (4, 8):
        selected = screened.batches_per_probe == n
        if selected.any():
            fixed = survey.compare(
                probes[selected], [(a, c)], batch_histories=512, looks=(n,), initial_seeds=plan
            )
            np.testing.assert_allclose(screened.rates_cps[:, selected], fixed.rates_cps)
    # Later interventions must not mutate the two states under comparison.
    plate.Set(Gf.Vec3d(4.8, 2.8, 0))
    stage.GetPrimAtPath("/World/HiddenContaminatedDrum").GetAttribute("rad:source:activityBq").Set(
        0.0
    )
    sim.synchronize()
    frozen = survey.compare(probes, [(a, c)], batch_histories=512, looks=(4, 8))
    np.testing.assert_array_equal(frozen.rates_cps, pair.rates_cps)
    assert sim.rng.bit_generator.state == rng


def test_fixed_evaluation_restores_live_detectors_on_success_and_failure() -> None:
    from types import SimpleNamespace

    runtime = IsaacRadiationSimulation.__new__(IsaacRadiationSimulation)
    runtime.configuration = RuntimeConfiguration.from_json(
        ROOT / "configs/scenarios/vertical_slice.runtime.json"
    )
    original = ("live_detector_sentinel",)
    runtime.detectors = original
    runtime._response_ids = {}

    def responses():
        return {
            location.prim_path: SimpleNamespace(
                primary_cps_per_bin=np.array([1.0]),
                corrected_source_cps_per_bin=np.array([1.0]),
                background_cps_per_bin=np.array([2.0]),
                total_cps_per_bin=np.array([3.0]),
            )
            for location in runtime.detectors
        }

    runtime.expected_spectrum_components = responses
    snapshot = runtime.fixed_response_snapshot(np.array([[0.0, 0.0, 1.0]]))
    assert runtime.detectors is original
    np.testing.assert_allclose(snapshot.total_cps, [3.0])

    def broken_response():
        raise ValueError("transport unavailable")

    runtime.expected_spectrum_components = broken_response
    with pytest.raises(ValueError, match="transport unavailable"):
        runtime.fixed_response_snapshot(np.array([[0.0, 0.0, 1.0]]))
    assert runtime.detectors is original


def test_volume_voxels_must_lie_inside_visible_primitive() -> None:
    points = np.asarray(((0.0, 0.0, 0.0), (0.9, 0.0, 0.0)))
    assert IsaacRadiationSimulation._volume_points_inside(points, ("sphere", (1.0,)))
    assert not IsaacRadiationSimulation._volume_points_inside(points, ("sphere", (0.5,)))
    assert IsaacRadiationSimulation._volume_points_inside(
        np.asarray(((0.0, 1.5, 0.2),)), ("cylinder", (0.5, 2.0, 1.0))
    )


@pytest.mark.parametrize(
    ("parts", "rayleigh", "paired"),
    [(1, 0, False), (10, 0, False), (10, 4, False), (10, 0, True), (10, 4, True)],
)
def test_scatter_reuses_only_untouched_flights_and_scores_across_edits(parts, rayleigh, paired):
    from dataclasses import replace

    usd = pytest.importorskip("pxr.Usd")
    geom = pytest.importorskip("pxr.UsdGeom")
    sdf = pytest.importorskip("pxr.Sdf")
    pytest.importorskip("_radcounter_embree")
    stage = usd.Stage.CreateInMemory()

    def box(name, material, center, half_size):
        cube = geom.Cube.Define(stage, name)
        cube.GetPrim().CreateAttribute("rad:material:id", sdf.ValueTypeNames.String).Set(material)
        shift = cube.AddTranslateOp()
        shift.Set(center)
        cube.AddScaleOp().Set(half_size)
        return shift

    box("/floor", "concrete", (0, 0, -0.6), (3, 3, 0.2))
    shift = geom.Xform.Define(stage, "/panel").AddTranslateOp()
    shift.Set((0.8, 1.5, 0.4))
    for i in range(parts):
        y = (i - (parts - 1) / 2) * 0.48 / parts
        box(f"/panel/slat{i}", "lead", (0, y, 0), (0.025, 0.24 / parts, 0.5))
    cfg = RuntimeConfiguration.from_json(
        ROOT / "configs/scenarios/vertical_slice.runtime.json",
        photon_transport="multiple_scatter",
        scatter_histories=2048,
    )
    scene = NativeStageTransport(stage, cfg)
    detector = cfg.detectors["gamma-counter"]
    model = replace(
        cfg.buildup_model,
        world_bounds_m=((-6, -6, -6), (6, 6, 6)),
        rayleigh_samples=rayleigh,
        paired_aperture=paired,
    )
    cold = replace(model, cache_mib=0)
    probes = np.array([[1.8, 0, 0.4], [1.8, 1, 0.4], [0.3, 1.2, 0.4]])
    controls = [
        replace(model, motion_reuse=level, measure_reuse=True)
        for level in ("direct", "flights", "scores")
    ] if parts == 1 else []
    sites = np.column_stack((np.zeros(98), np.linspace(-1, 1, 98), np.full(98, 0.4)))

    previous_y = 1.5
    for k, y in enumerate((previous_y, 1.4, 0.5, 0.0, -0.20, -0.21, -0.5)):
        shift.Set((0.8, y, 0.4))
        changed = scene.synchronize_transforms()
        if k:
            assert len(changed) == parts
            ((lo, hi),) = scene.latest_photon_edit[2]
            assert lo[1] <= min(previous_y, y) - 0.24
            assert hi[1] >= max(previous_y, y) + 0.24
        previous_y = y
        for positions in (sites, sites[:1]):
            args = (scene, positions, probes, [661.657], [0.851], detector)
            fast = model.kernel(*args)
            np.testing.assert_array_equal(fast, cold.kernel(*args))
            for control in controls:
                np.testing.assert_array_equal(fast, control.kernel(*args))
        if k <= 1:
            assert model.statistics["reused_blocks"] == 0
        if k == 2:
            probes = probes[::-1].copy()
        if k == 4:
            probes[0, 1] += 0.2
    stats = model.statistics
    assert 0 < stats["reused_blocks"] < stats["blocks"]
    if controls:
        direct, flights, scores = (x.statistics for x in controls)
        assert direct["relaunched_histories"] == direct["histories"]
        assert direct["relaunched_histories"] > flights["relaunched_histories"]
        assert flights["relaunched_histories"] == scores["relaunched_histories"]
        assert flights["rescored_pairs"] > scores["rescored_pairs"] > 0
    assert 0 < stats["cached_bytes"] <= model.cache_mib * 1024**2
    before = stats["reused_blocks"]
    for y in (-0.2, 0.1):
        shift.Set((0.8, y, 0.4))
        assert scene.synchronize_transforms()
    np.testing.assert_array_equal(model.kernel(*args), cold.kernel(*args))
    assert model.statistics["reused_blocks"] == before

    # For paths with extra electron rays or first-flight importance weights
    # checking only the sampled photon flights would be insufficient.
    for options in ({"first_flight_bias": 0.4}, {"local_bremsstrahlung": True}):
        other = replace(model, **options)
        other.kernel(*args)
        shift.Set((0.8, 0.23 if other.first_flight_bias else 0.12, 0.4))
        assert scene.synchronize_transforms()
        np.testing.assert_array_equal(
            other.kernel(*args), replace(other, cache_mib=0).kernel(*args)
        )
        assert other.statistics["reused_blocks"] == 0


@pytest.mark.parametrize(
    "medium,depth,width,offset,transmission",
    [
        ("lead", 0.44, 0.0004, 0.0, 0.976723),
        ("steel", 0.18, 0.0008, 0.010, 0.899860),
        ("steel", 0.18, 0.0008, 0.0, 0.968602),
    ],
)
def test_edge_on_sheet_cannot_hide_between_aperture_rays(
    medium, depth, width, offset, transmission
):
    from dataclasses import replace

    usd = pytest.importorskip("pxr.Usd")
    geom = pytest.importorskip("pxr.UsdGeom")
    sdf = pytest.importorskip("pxr.Sdf")
    pytest.importorskip("_radcounter_embree")
    stage = usd.Stage.CreateInMemory()
    part = geom.Cube.Define(stage, "/Plate")
    label = part.GetPrim().CreateAttribute("rad:material:id", sdf.ValueTypeNames.String)
    label.Set(medium)
    roll = part.AddRotateXOp()
    shift = part.AddTranslateOp()
    shift.Set((0.5, 0.3, 0.0))
    part.AddScaleOp().Set((depth / 2, width / 2, 1.0))
    cfg = RuntimeConfiguration.from_json(
        ROOT / "configs/scenarios/vertical_slice.runtime.json",
        photon_transport="uncollided",
    )
    scene = NativeStageTransport(stage, cfg)
    model = cfg.buildup_model
    args = (scene, [[0, 0, 0]], [[1, 0, 0]], [661.657], [1.0], cfg.detectors["gamma-counter"])
    open_beam = model.kernel(*args)[0].sum()
    # Independent solid-angle integrals from validation/isonees/aperture_edge.py.
    # Before the grazing check even a 10% shadow could look completely open.
    for angle in (15, 60, 105, 150):
        roll.Set(angle)
        shift.Set((0.5, offset, 0.0))
        assert scene.synchronize_transforms()
        direct = model.kernel(*args)[0]
        np.testing.assert_array_equal(direct, replace(model, cache_mib=0).kernel(*args)[0])
        assert direct.sum() / open_beam == pytest.approx(transmission, abs=0.005)
    shift.Set((0.5, 0.3, 0.0))
    assert scene.synchronize_transforms()
    assert model.kernel(*args)[0].sum() == open_beam


def test_outside_rotated_foil_cannot_change_cached_shadow_order():
    from dataclasses import replace

    usd = pytest.importorskip("pxr.Usd")
    geom = pytest.importorskip("pxr.UsdGeom")
    sdf = pytest.importorskip("pxr.Sdf")
    pytest.importorskip("_radcounter_embree")
    stage = usd.Stage.CreateInMemory()

    def solid(name):
        part = geom.Cube.Define(stage, name)
        part.GetPrim().CreateAttribute("rad:material:id", sdf.ValueTypeNames.String).Set("lead")
        return part

    wall = solid("/Screen")
    wall.AddTranslateOp().Set((0.5, 1.005, 0))
    wall.AddScaleOp().Set((0.025, 1.0, 1.0))
    foil = solid("/Foil")
    shift = foil.AddTranslateOp()
    foil.AddRotateXOp().Set(45.0)
    foil.AddScaleOp().Set((0.09, 0.0004, 0.09))

    def position(y):
        return (0.85, y + 0.0904 / np.sqrt(2), -0.0896 / np.sqrt(2))

    # Either location is outside the 38 mm probe's entire aperture. At
    # 41 mm the rolled foil is close to both individual local slab planes.
    shift.Set(position(0.12))
    cfg = RuntimeConfiguration.from_json(
        ROOT / "configs/scenarios/vertical_slice.runtime.json", photon_transport="uncollided"
    )
    scene = NativeStageTransport(stage, cfg)
    model = replace(cfg.buildup_model, world_bounds_m=((-3, -3, -3), (3, 3, 3)))
    args = (scene, [[0, 0, 0]], [[1, 0, 0]], [661.657], [1], cfg.detectors["gamma-counter"])
    base = model.kernel(*args)
    shift.Set(position(0.041))
    assert scene.synchronize_transforms()
    warm = model.kernel(*args)
    assert model.statistics["reused_apertures"] == 1
    np.testing.assert_array_equal(warm, base)
    np.testing.assert_array_equal(warm, replace(model, cache_mib=0).kernel(*args))


def test_imported_site_has_its_own_receiver_and_two_public_stations():
    usd = pytest.importorskip("pxr.Usd")
    pytest.importorskip("_radcounter_embree")
    from radcounter.isaac.robot.disposal import disposal_configuration
    from radcounter.isaac.robot.real_robots import author_wipe_station

    from radcounter.core.system_profiles import resolve_system_selection

    stage = usd.Stage.CreateInMemory()
    selection = resolve_system_selection(profile_id="fukushima-packbot")
    author_wipe_station(stage, selection)
    from scripts.run_gui_validation import _light_imported_work_area

    _light_imported_work_area(stage, selection)
    _light_imported_work_area(stage, selection)
    assert not stage.GetRootLayer().GetPrimAtPath("/World/RadInterActWorkLights")
    for name, height in (("Key", 3.0), ("Fill", 3.0), ("Side", 2.3)):
        lamp = stage.GetPrimAtPath("/World/RadInterActWorkLights/" + name)
        assert lamp.GetAttribute("inputs:intensity").Get() > 0
        assert lamp.GetAttribute("xformOp:translate").Get()[2] == pytest.approx(height)
    storage = disposal_configuration(stage, "/World/DisposalZone")
    assert len(storage.storage_geometry_paths) == 6
    assert not stage.GetPrimAtPath("/World/RemoteDeconFacility")
    with pytest.raises(ValueError, match="existing"):
        author_wipe_station(stage, selection)
    sim = IsaacRadiationSimulation(
        stage,
        RuntimeConfiguration.from_json(
            ROOT / "configs/scenarios/vertical_slice.runtime.json",
            photon_transport="multiple_scatter",
            scatter_histories=256,
        ),
    )
    positions = {d.prim_path.rsplit("/", 1)[1]: d.position_m for d in sim.detectors}
    assert set(positions) == {"WallMonitor", "RecoveryMonitor"}
    assert len(sim.transport.geometry_paths) == 6
    assert not sim.sources
    xyz = np.array(selection.spawn_anchor("wipe-receiver").translation_m)
    np.testing.assert_allclose(positions["RecoveryMonitor"] - xyz, [0, 0, 1])
    paths = sim.transport.path_lengths(xyz[None], positions["RecoveryMonitor"][None])
    assert paths[0, sim.transport._material_index["steel"]] == pytest.approx(0.0008, abs=1e-6)


def test_mobile_sheet_uses_same_boxes_for_inertia_and_photon_paths(tmp_path):
    usd = pytest.importorskip("pxr.Usd")
    pytest.importorskip("_radcounter_embree")
    from pxr import Gf, UsdPhysics
    from radcounter.isaac.planning.scene_candidates import IsaacActionCandidateGenerator
    from radcounter.isaac.robot.payloads import mass_properties, screen_parts
    from radcounter.isaac.robot.real_robots import (
        RealRobotAssetConfig,
        author_intervention_environment,
        create_decontamination_activity_map,
    )

    cfg = RealRobotAssetConfig(lightweight_screen=True, shield_initial_position_m=(4.8, 2.8, 0.0))
    parts = screen_parts(cfg.shield_grasp_offset_m)
    mass, center, tensor = mass_properties(parts)
    # Independently sum the lead foil and steel box volumes.
    steel = (
        2 * 0.36 * 0.020 * 0.003
        + 2 * 0.897 * 0.004 * 0.006
        + 2 * 0.416 * 0.005 * 0.006
        + 0.274 * 0.030 * 0.004
    )
    assert mass == pytest.approx(11350 * 0.0004 * 0.44 * 0.7 + 7850 * steel)
    for j, a in enumerate(parts):
        for b in parts[:j]:
            width = (np.array(a.size) + b.size) / 2
            assert np.any(abs(np.subtract(a.center, b.center)) >= width - 1e-12)
    layer = tmp_path / "fixture.usda"
    layer.write_bytes((ROOT / "assets/environments/radcounter_vertical_slice.usda").read_bytes())
    stage = usd.Stage.Open(str(layer))
    author_intervention_environment(
        stage,
        create_decontamination_activity_map(tmp_path / "wall.npz"),
        ROOT / "configs/decontamination/concrete_surface.synthetic.yaml",
        config=cfg,
    )
    prim = stage.GetPrimAtPath(cfg.shield_path)
    rigid = UsdPhysics.MassAPI(prim)
    assert rigid.GetMassAttr().Get() == pytest.approx(mass)
    np.testing.assert_allclose(rigid.GetCenterOfMassAttr().Get(), center)
    axes = np.array(Gf.Matrix3d(Gf.Quatd(rigid.GetPrincipalAxesAttr().Get()))).T
    diagonal = np.diag(rigid.GetDiagonalInertiaAttr().Get())
    np.testing.assert_allclose(axes @ diagonal @ axes.T, tensor, atol=3e-8)
    sim = IsaacRadiationSimulation(
        stage,
        RuntimeConfiguration.from_json(
            ROOT / "configs/scenarios/vertical_slice.runtime.json",
            photon_transport="multiple_scatter",
        ),
    )
    start = np.array([[4.3, 2.8, 0.35], [4.3, 2.8, 0.59], [4.3, 3.01, 0.35], [4.3, 2.8, 0.15]])
    paths = sim.transport.path_lengths(start, start + [1, 0, 0])
    for material, expected in (
        ("lead", [0.0004, 0.0004, 0.0004, 0]),
        ("steel", [0, 0.28, 0.006, 0]),
    ):
        np.testing.assert_allclose(
            paths[:, sim.transport._material_index[material]], expected, atol=3e-7
        )
    generator = IsaacActionCandidateGenerator.__new__(IsaacActionCandidateGenerator)
    generator.simulation = sim
    from radcounter.core.radiation.multiple_scatter import photon_materials

    lead = photon_materials().get("lead")
    mu = np.interp(661.657, lead.energies_keV, lead.linear_attenuation_m_inv)
    assert generator._shield_reduction(prim) == pytest.approx(np.exp(-mu * 0.0004))
    # The preview must not register the forecast point in the live estimator.
    paths = sim.belief_source_paths
    assert sim.public_point_rate([-4.6, 2.6, 0.02], "Cs-137", sim.detectors[0]) >= 0
    assert sim.belief_source_paths == paths


def test_portable_cargo_uses_hollow_case_and_a_separate_wipe_receiver(tmp_path):
    usd = pytest.importorskip("pxr.Usd")
    pytest.importorskip("_radcounter_embree")
    from pxr import UsdGeom, UsdPhysics
    from radcounter.isaac.planning.scene_candidates import (
        IsaacSceneFeasibilityProbe,
        SceneCandidateConfig,
    )
    from radcounter.isaac.robot.payloads import barrier_parts, carrier_parts, mass_properties
    from radcounter.isaac.robot.real_robots import (
        RealRobotAssetConfig,
        author_intervention_environment,
        create_decontamination_activity_map,
    )

    layer = tmp_path / "cargo.usda"
    layer.write_bytes((ROOT / "assets/environments/radcounter_vertical_slice.usda").read_bytes())
    stage = usd.Stage.Open(str(layer))
    cfg = RealRobotAssetConfig(
        lightweight_screen=True,
        portable_cargo=True,
        shield_initial_position_m=(4.8, 2.8, 0.0),
        decon_workbench_center_m=(14.39, 0.8, 1.15),
    )
    author_intervention_environment(
        stage,
        create_decontamination_activity_map(tmp_path / "wall.npz"),
        ROOT / "configs/decontamination/concrete_surface.synthetic.yaml",
        config=cfg,
    )
    for root, parts in (
        ("/World/HiddenContaminatedDrum", carrier_parts()),
        ("/World/MovableObstacle", barrier_parts()),
    ):
        prim = stage.GetPrimAtPath(root)
        mass, center, tensor = mass_properties(parts)
        assert 0 < mass < 2.65
        assert prim.GetAttribute("rad:manipulation:payloadKg").Get() == pytest.approx(mass)
        rigid = UsdPhysics.MassAPI(prim)
        assert rigid.GetMassAttr().Get() == pytest.approx(mass)
        np.testing.assert_allclose(rigid.GetCenterOfMassAttr().Get(), center, atol=1e-7)
        np.testing.assert_allclose(rigid.GetDiagonalInertiaAttr().Get(), np.linalg.eigvalsh(tensor))
        for j, a in enumerate(parts):
            box = stage.GetPrimAtPath(f"{root}/{a.name}")
            assert box.GetAttribute("rad:material:id").Get() == a.material
            assert box.GetAttribute("physics:collisionEnabled").Get()
            for b in parts[:j]:
                gap = np.abs(np.subtract(a.center, b.center)) - (np.array(a.size) + b.size) / 2
                assert np.max(gap) >= -1e-10
    assert not stage.GetPrimAtPath("/World/HiddenContaminatedDrum/Drum")
    assert not stage.GetPrimAtPath("/World/MovableObstacle/Body")
    zone = stage.GetPrimAtPath("/World/DisposalZone")
    receiver = stage.GetPrimAtPath(zone.GetAttribute("rad:disposal:wipeReceiver").Get())
    wipe = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(receiver).ExtractTranslation())
    np.testing.assert_allclose(wipe, [-4.6, 3.38, 0.1])
    # The first proposed screen blocked the bay exit after release. Testing
    # the goal in place must leave the real plate at its original location.
    probe = IsaacSceneFeasibilityProbe(stage, SceneCandidateConfig(mobile_clearance_m=0.55))
    initial = probe.world_position(cfg.shield_path)
    for fraction, blocked in ((0.25, True), (0.35, False), (0.65, False)):
        target = wipe * (1 - fraction) + [0.05, 0, 0]
        target[2] = 0
        departure = probe.plan_mobile_route(
            target + [-0.96, 0, 0.278],
            [13.64, 0.7625, 0.278],
            moving_robot_path=probe.config.countermeasure_robot_path,
            released_object=(cfg.shield_path, target),
        )
        assert (departure is None) == blocked
        np.testing.assert_array_equal(probe.world_position(cfg.shield_path), initial)
    sim = IsaacRadiationSimulation(
        stage,
        RuntimeConfiguration.from_json(
            ROOT / "configs/scenarios/vertical_slice.runtime.json",
            photon_transport="multiple_scatter",
        ),
    )
    carrier = next(s for s in sim.sources if s.prim_path == "/World/HiddenContaminatedDrum")
    assert carrier.hidden_from_estimator and carrier.total_activity_bq == 50e6
    # One steel wall from inside each case and two through the whole case.
    origins = np.array([carrier.positions_m[0], wipe])
    for start, n in ((origins, 1), (origins - [0.14, 0, 0], 2)):
        paths = sim.transport.path_lengths(start, origins + [0.14, 0, 0])
        np.testing.assert_allclose(
            paths[:, sim.transport._material_index["steel"]], n * 0.0008, atol=1e-6
        )

    # Include a corner, cap seam, a ray running along one sheet and a
    # receiver that should be unaffected by edits to the sample carrier.
    from dataclasses import replace

    model = replace(sim.configuration.buildup_model, histories=512, workers=1)
    cold = replace(model, cache_mib=0)
    probes = np.vstack(
        (
            origins[0] + [[0.5, 0, 0], [0.5, 0.5, 0], [0.45, 0, 0.5], [0.09, 0.5, 0]],
            wipe + [0.5, 0, 0],
        )
    )
    sites = np.vstack((origins, origins[0] + [0.09, -0.5, 0]))
    args = (
        sim.transport,
        sites,
        probes,
        [661.657],
        [0.851],
        sim.configuration.detectors["gamma-counter"],
    )

    def compare():
        scores = model.kernel(*args)
        np.testing.assert_array_equal(scores, cold.kernel(*args))
        return scores[0][0, 0].sum()

    base = compare()
    end = stage.GetPrimAtPath("/World/HiddenContaminatedDrum/EndA")
    end.GetAttribute("rad:material:id").Set("lead")
    assert sim.transport.synchronize_transforms()
    assert compare() < base
    end.SetActive(False)
    assert sim.transport.synchronize_transforms()
    assert compare() > base
    end.SetActive(True)
    end.GetAttribute("rad:material:id").Set("steel")
    assert sim.transport.synchronize_transforms()
    assert compare() == base
    body = stage.GetPrimAtPath("/World/HiddenContaminatedDrum")
    roll = UsdGeom.Xformable(body).AddRotateZOp()
    for angle in (7.5, 43.0, 90.0, 0.0):
        roll.Set(angle)
        assert sim.transport.synchronize_transforms()
        value = compare()
    assert value == base
