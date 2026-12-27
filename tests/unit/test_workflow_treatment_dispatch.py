from __future__ import annotations

import asyncio
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import radcounter
from radcounter.core.actions import ResourceState
from radcounter.core.models.actions import ActionStatus, ActionType, CountermeasureAction

ROOT = Path(__file__).resolve().parents[2]
EXTENSION = ROOT / "source/extensions/radcounter.isaac"
if str(EXTENSION) not in sys.path:
    sys.path.insert(0, str(EXTENSION))
extension_namespace = str(EXTENSION / "radcounter")
if extension_namespace not in radcounter.__path__:
    radcounter.__path__.append(extension_namespace)

from radcounter.isaac.workflow import IsaacWorkflowServices  # noqa: E402


class _Simulation:
    configuration = SimpleNamespace(duration_s=1.0)

    def refresh_scene_state(self) -> None:
        pass

    def synchronize(self) -> tuple[str, ...]:
        return ("/Surface",)


class _WaterState(SimpleNamespace):
    @property
    def wastewater_capacity_remaining_l(self) -> float:
        return self.wastewater_capacity_l - self.wastewater_volume_l


class _WaterTreatment:
    treatment_method = "water_jet"
    triangle_indices = (0, 1)
    minimum_tool_dwell_s = 0.0
    treatment_model = SimpleNamespace(
        model_id="water-test",
        status="synthetic_validation_only",
        numeric_sha256="a" * 64,
    )

    def __init__(self) -> None:
        self.state = _WaterState(
            supply_remaining_l=2.0,
            wastewater_capacity_l=2.0,
            wastewater_volume_l=0.0,
            applied_water_l=0.0,
            recovered_water_l=0.0,
            retained_surface_water_l=0.0,
            discharged_water_l=0.0,
            captured_activity_bq=0.0,
            redeposited_activity_bq=0.0,
            discharged_activity_bq=0.0,
        )
        self.process = SimpleNamespace(water_balance_error_l=0.0)

    def tick(self, dt_s: float, step: int) -> object:
        del dt_s, step
        self.state.applied_water_l += 0.4
        self.state.recovered_water_l += 0.3
        self.state.wastewater_volume_l += 0.3
        return SimpleNamespace(
            removed_activity_bq=20.0,
            accepted_contacts=2,
            dwell_qualified_triangle_indices=(0, 1),
            dwell_pending_triangle_indices=(),
            activity_balance_error_bq=0.0,
        )

    def flush(self) -> str:
        return "b" * 64


def _estimator(measurements: object, previous: object) -> object:
    del measurements
    return previous


def _action() -> CountermeasureAction:
    return CountermeasureAction(
        action_id="water-surface",
        action_type=ActionType.DECONTAMINATE,
        robot_id="robot",
        target_prim_path="/Surface",
        parameters={
            "surface_path": "/Surface",
            "treatment_method": "water_jet",
            "duration_s": 0.1,
            "clean_water_l": 1.0,
            "wastewater_l": 0.75,
        },
        predicted_duration_s=0.1,
    )


def test_stationary_repeat_uses_retracted_end_and_redocks_after_any_move():
    pose = [1.0, 2.0, 0.0]
    log = []
    okay = SimpleNamespace(success=True)
    dry = SimpleNamespace(
        treatment_method="dry_contact",
        pad_contact=object(),
        flush=lambda: None,
        treatment_model=SimpleNamespace(model_id="test", status="test"),
    )
    result = SimpleNamespace(
        success=True,
        retreat_succeeded=True,
        accepted_contacts=10,
        removed_activity_bq=10.0,
        activity_balance_error_bq=0.0,
        coverage_fraction=0.9,
        minimum_tool_dwell_s=0.4,
        dwell_qualified_triangle_indices=(1, 2),
        dwell_pending_triangle_indices=(),
    )
    arm = SimpleNamespace(
        base_pose=lambda: pose,
        stow_arm=lambda: log.append("stow") or okay,
        navigate_route=lambda route, yaw: log.append("drive") or okay,
        execute_surface_decontamination=lambda *a, reverse_raster=False: (
            log.append("reverse" if reverse_raster else "forward") or result
        ),
    )
    services = IsaacWorkflowServices(
        _Simulation(),
        SimpleNamespace(),
        _estimator,
        controller=arm,
        decontaminators={"/Surface": dry},
        simulation_time_s=lambda: 0.0,
    )
    action = replace(
        _action(),
        parameters={
            "surface_path": "/Surface",
            "treatment_method": "dry_contact",
            "pickup_base_route_m": [[1.0, 2.0, 0.28]],
            "pickup_base_position_m": [1.0, 2.0, 0.28],
            "pickup_base_yaw_rad": 0.0,
        },
    )
    for _ in range(3):
        assert services._physical_execute(action).success
    assert log == ["stow", "drive", "forward", "reverse", "forward"]
    pose[0] += 0.035
    assert services._physical_execute(action).success
    assert log[-3:] == ["stow", "drive", "forward"]
    result.retreat_succeeded = False
    services._physical_execute(action)
    services._physical_execute(action)
    assert log[-3:] == ["stow", "drive", "forward"]


def test_workflow_dispatches_water_separately_and_consumes_actual_volume() -> None:
    water = _WaterTreatment()
    resources = ResourceState(
        remaining_work_time_s=10.0,
        remaining_robot_runtime_s={"robot": 10.0},
        remaining_clean_water_l=3.0,
        remaining_wastewater_capacity_l=3.0,
        remaining_countermeasure_count=3,
    )
    services = IsaacWorkflowServices(
        _Simulation(),
        SimpleNamespace(),
        _estimator,
        decontaminators={("/Surface", "water_jet"): water},
        resources=resources,
        simulation_time_s=lambda: 0.0,
        physics_dt_s=0.1,
    )
    result = asyncio.run(services.execute(_action()))
    assert result.status is ActionStatus.COMPLETED
    assert result.public_details["treatment_method"] == "water_jet"
    assert result.public_details["applied_water_l"] == 0.4
    assert result.public_details["recovered_water_l"] == 0.3
    assert resources.remaining_clean_water_l == 2.6
    assert resources.remaining_wastewater_capacity_l == 2.7


def test_workflow_never_falls_back_from_water_to_dry_implementation() -> None:
    dry = SimpleNamespace(treatment_method="dry_contact")
    services = IsaacWorkflowServices(
        _Simulation(),
        SimpleNamespace(),
        _estimator,
        decontaminators={"/Surface": dry},
        simulation_time_s=lambda: 0.0,
    )
    result = asyncio.run(services.execute(_action()))
    assert result.status is ActionStatus.FAILED
    assert "no water_jet decontaminator" in result.public_details["message"]


def test_treatment_with_an_empty_planned_route_fails_before_actuation() -> None:
    treatment = _WaterTreatment()
    action = _action()
    blocked = replace(action, parameters={**action.parameters, "pickup_base_route_m": []})
    services = IsaacWorkflowServices(
        _Simulation(),
        SimpleNamespace(),
        _estimator,
        decontaminators={("/Surface", "water_jet"): treatment},
        simulation_time_s=lambda: 0.0,
    )
    result = asyncio.run(services.execute(blocked))
    assert result.status is ActionStatus.FAILED
    assert result.public_details["message"] == "no planned route to the treatment surface"
    assert treatment.state.applied_water_l == 0.0


def test_failed_attempt_debits_actual_time_and_exposes_budget_overrun() -> None:
    clock = iter((1.0, 13.0))
    resources = ResourceState(
        remaining_work_time_s=10.0,
        remaining_robot_runtime_s={"robot": 10.0},
        remaining_countermeasure_count=3,
    )
    services = IsaacWorkflowServices(
        _Simulation(),
        SimpleNamespace(),
        _estimator,
        resources=resources,
        simulation_time_s=lambda: next(clock),
        charge_actual_execution_time=True,
    )
    result = asyncio.run(services.execute(_action()))
    assert result.status is ActionStatus.FAILED
    assert resources.remaining_work_time_s == -2.0
    assert resources.remaining_robot_runtime_s["robot"] == -2.0
    assert resources.remaining_countermeasure_count == 2
    assert result.public_details["execution_duration_s"] == 12.0


def test_gui_measurement_uses_physics_time_and_refreshes_public_estimator_input():
    import pytest

    durations = []

    def sample(seconds):
        begin = sum(durations)
        durations.append(seconds)
        return (
            SimpleNamespace(
                detector_path="/Rover/Detector",
                detector_id="counter",
                duration_s=seconds,
                counts=7 * len(durations),
                measured_rate_cps=7 * len(durations) / seconds,
                expected_rate_cps=20000,
                started_sim_s=begin,
                completed_sim_s=begin + seconds,
                integration_rule="piecewise_linear_rate",
            ),
        )

    resources = ResourceState(remaining_measurement_time_s=5.0)
    services = IsaacWorkflowServices(
        SimpleNamespace(configuration=SimpleNamespace(duration_s=2.0)),
        SimpleNamespace(),
        _estimator,
        resources=resources,
        measurement_runner=sample,
        simulation_time_s=lambda: sum(durations),
    )
    first = asyncio.run(services.measure())
    raw = services.acquire_measurement(2.5)
    (public,) = services.last_measurement
    assert raw[0].counts == public.counts == 14 and first[0].counts == 7
    assert public.completed_sim_s == 4.5 and public.started_sim_s == 2
    assert "expected_rate_cps" not in public.as_dict()
    assert resources.remaining_measurement_time_s == 0.5
    with pytest.raises(ValueError, match="duration"):
        services.acquire_measurement(float("nan"))
    with pytest.raises(RuntimeError, match="budget"):
        services.acquire_measurement(1.0)
    assert durations == [2, 2.5] and services.last_measurement == (public,)
    assert services.latest_observation == (public,)
    resources.remaining_measurement_time_s = float("inf")
    services.simulation.synchronize = lambda: None
    verified = asyncio.run(services.verify(_action()))
    assert services.latest_observation == verified and verified[0].counts == 21
    assert services.last_measurement == (public,)
    services.acquire_measurement(700.0)
    assert services.latest_observation == services.last_measurement
    assert services.latest_observation[0].counts == 28
    assert services.last_verification == verified
    view = services.workflow_view()["resources"]
    assert view["measurement_time_s"] is None and view["work_time_s"] is None
