import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import radcounter

ROOT = Path(__file__).resolve().parents[2]
EXTENSION_NAMESPACE = str(ROOT / "source/extensions/radcounter.isaac/radcounter")
if EXTENSION_NAMESPACE not in radcounter.__path__:
    radcounter.__path__.append(EXTENSION_NAMESPACE)

Acquisition = importlib.import_module(
    "radcounter.isaac.runtime.acquisition"
).IsaacTimeResolvedAcquisition


class Scene:
    def __init__(self) -> None:
        self.detectors = [SimpleNamespace(prim_path="/d", detector_id="counter")]
        self.configuration = SimpleNamespace(
            detectors={"counter": SimpleNamespace(energy_bin_edges_keV=np.array([0.0, 1000.0]))}
        )
        self.source = 10.0
        self.pending_source = 10.0
        self.synced = False

    def commit(self) -> None:
        self.source = self.pending_source
        self.synced = False

    def synchronize(self) -> tuple[str, ...]:
        self.synced = True
        return ()

    def expected_spectrum_components(self, *, detector_paths: tuple[str]) -> dict:
        assert self.synced and detector_paths == ("/d",)
        return {
            "/d": SimpleNamespace(
                total_cps_per_bin=np.array([self.source + 2]),
                primary_cps_per_bin=np.array([self.source]),
                corrected_source_cps_per_bin=np.array([self.source]),
                background_cps_per_bin=np.array([2.0]),
                buildup_model_name="primary_only",
            )
        }


def test_live_treatment_commits_before_observation_and_uses_simulation_time() -> None:
    scene = Scene()
    recorder = Acquisition(
        scene,
        integration_time_s=1.0,
        maximum_sample_interval_s=0.25,
        seed=42,
        commit_callbacks=[scene.commit],
        telemetry=lambda: {"phase": "treating"},
    )
    recorder.sample(10.0)
    for tick in range(1, 41):
        scene.pending_source = 10.0 - tick / 4
        recorder.sample(10.0 + tick / 40)
    recorder.finish(11.0)
    audit = recorder.audit()
    assert len(audit["observations"]) == 1
    assert len(audit["execution_telemetry"]) == 5
    expected = audit["evaluation_windows"][0]["expected_counts_by_component"]
    np.testing.assert_allclose(expected["total"], [7.0])
    np.testing.assert_allclose(expected["source"], [5.0])
    assert audit["observations"][0]["timestamp_sim_s"] == 10.0
    assert "expected_counts_by_component" not in audit["observations"][0]
    assert audit["finished"]


def test_clock_reset_and_truth_telemetry_are_rejected() -> None:
    scene = Scene()
    recorder = Acquisition(scene, integration_time_s=1.0, maximum_sample_interval_s=0.1, seed=1)
    recorder.sample(1.0)
    with pytest.raises(ValueError, match="backwards"):
        recorder.sample(0.0)
    truth_recorder = Acquisition(
        scene,
        integration_time_s=1.0,
        maximum_sample_interval_s=0.1,
        seed=1,
        telemetry=lambda: {"remaining_activity_bq": 20.0},
    )
    with pytest.raises(ValueError, match="allowlist"):
        truth_recorder.sample(0.0)


def test_common_measurement_api_advances_physics_and_integrates_changing_response() -> None:
    runtime_class = importlib.import_module(
        "radcounter.isaac.runtime.simulation"
    ).IsaacRadiationSimulation
    scene = Scene()
    runtime = runtime_class.__new__(runtime_class)
    runtime.detectors = scene.detectors
    runtime.configuration = scene.configuration
    runtime.configuration.duration_s = 1.0
    runtime.configuration.buildup_model = SimpleNamespace(model_name="primary_only")
    runtime.synchronize = scene.synchronize
    runtime.expected_spectrum_components = scene.expected_spectrum_components
    runtime.rng = np.random.default_rng(42)
    now = [0.0]

    def advance() -> None:
        now[0] += 0.125
        scene.pending_source = 10.0 - 10.0 * now[0]

    records = runtime.measure(
        duration_s=1.0,
        advance_physics=advance,
        simulation_time_s=lambda: now[0],
        sample_period_s=0.25,
        commit_callbacks=[scene.commit],
    )
    assert now[0] == 1.0
    assert len(records) == 1
    assert records[0].started_sim_s == 0.0
    assert records[0].completed_sim_s == 1.0
    assert records[0].expected_rate_cps == pytest.approx(7.0)
    assert records[0].integration_rule == "piecewise_linear_rate"

    with pytest.raises(RuntimeError, match="did not advance"):
        runtime.measure(
            duration_s=1.0,
            advance_physics=lambda: None,
            simulation_time_s=lambda: now[0],
            commit_callbacks=[scene.commit],
        )
