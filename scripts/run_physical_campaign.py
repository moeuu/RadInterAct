#!/usr/bin/env python3
"""Run every predeclared physical attempt and retain failures and timeouts."""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import yaml

from radcounter.core.experiments.atomic_bundle import EvidenceClass
from radcounter.core.experiments.campaign import (
    AttemptResult,
    AttemptSpec,
    AttemptStatus,
    CampaignRecorder,
    classify_physical_completion,
)
from radcounter.core.experiments.effectiveness import FixedResponseSnapshot, compare_fixed_responses
from radcounter.core.experiments.paper import (
    EvaluationDataMode,
    summarize_physical_robot_artifact,
    validate_paper_physics_evidence,
)
from radcounter.core.planning.count_feedback import (
    DEFAULT_RATE_TARGET,
    BoundedCountPolicy,
    CountObservation,
)

ROOT = Path(__file__).resolve().parents[1]


def _relative(path: str) -> Path:
    selected = Path(path).expanduser()
    return selected.resolve() if selected.is_absolute() else (ROOT / selected).resolve()


def _terminate(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def validate_acquisition(acquisition: dict, sample_interval_s: float) -> None:
    """Require completed simulation-clock acquisition at the declared cadence."""
    gap = acquisition["largest_sample_gap_s"]
    if (
        acquisition["finished"] is not True
        or acquisition["clock"] != "simulation_time_s"
        or not any(row["complete"] for row in acquisition["observations"])
        or acquisition["requested_sample_interval_s"] != sample_interval_s
        or not math.isfinite(gap)
        or not 0 < gap <= sample_interval_s + 1e-6
    ):
        raise ValueError("physical acquisition did not meet its declared sampling contract")


def operation_duration(action: dict, result: dict) -> float:
    """Validate the public report and return actual elapsed simulation time."""
    start, end = result["started_sim_s"], result["completed_sim_s"]
    details = result["public_details"]
    if (
        result["action_id"] != action["action_id"]
        or result["status"] != "completed"
        or not math.isfinite(start)
        or not math.isfinite(end)
        or not 0 <= start < end
        or details["time_accounting"] != "measured_simulation_time"
        or not math.isclose(details["execution_duration_s"], end - start, abs_tol=1e-6)
    ):
        raise ValueError("operation lacks valid, measured simulation-time accounting")
    return end - start


def validate_bounded_accounting(
    resource_audit: dict, operations: list[dict], dedicated_observation_s: float,
    *, uncapped_work: bool = False,
) -> None:
    """Reconcile charged resources with the operations that actually ran."""
    initial, final = resource_audit["initial"], resource_audit["final"]
    robots = initial["robot_runtime_s"]
    robot_limits = {"/World/CountermeasureRobot": 300, "/World/MeasurementRobot": 300}
    if (
        initial["work_time_s"] != (None if uncapped_work else 300)
        or initial["measurement_time_s"] != 80
        or initial["countermeasure_count"] != 3
        or initial["decon_media"] != 4.5
        or initial["shield_units"] != {"lead": 3}
        or robots != ({} if uncapped_work else robot_limits)
    ):
        raise ValueError("initial resources differ from the common comparison budget")
    if not 0 < dedicated_observation_s <= initial["measurement_time_s"]:
        raise ValueError("dedicated observation exceeds the common budget")
    remaining = {
        **initial,
        "measurement_time_s": initial["measurement_time_s"] - dedicated_observation_s,
        "robot_runtime_s": dict(robots),
        "shield_units": dict(initial["shield_units"]),
    }
    for operation in operations:
        action, result = operation["action"], operation["result"]
        duration = operation_duration(action, result)
        if action["robot_id"] not in robot_limits:
            raise ValueError("unknown comparison robot")
        if not uncapped_work:
            remaining["robot_runtime_s"][action["robot_id"]] -= duration
        kind = action["action_type"]
        if kind == "measure":
            continue
        if not uncapped_work:
            remaining["work_time_s"] -= duration
        remaining["countermeasure_count"] -= 1
        parameters = action["parameters"]
        if kind == "decontaminate":
            remaining["decon_media"] -= parameters["decon_media"]
        if kind == "place_shield":
            remaining["shield_units"][parameters["shield_type"]] -= parameters["shield_units"]

    def check(name: str, expected: float, recorded: float) -> None:
        if (
            not math.isfinite(expected)
            or expected < -1e-6
            or not math.isclose(recorded, expected, rel_tol=0, abs_tol=1e-6)
        ):
            raise ValueError(f"{name} did not reconcile with the common budget and execution")

    for name in ("work_time_s", "measurement_time_s", "countermeasure_count", "decon_media"):
        if uncapped_work and name == "work_time_s":
            if final[name] is not None:
                raise ValueError("uncapped work cannot acquire a time limit during execution")
            continue
        check(name, remaining[name], final[name])
    for name in ("robot_runtime_s", "shield_units"):
        if set(remaining[name]) != set(final[name]):
            raise ValueError(f"{name} accounting changed identities during execution")
        for item, expected in remaining[name].items():
            check(f"{name}:{item}", expected, final[name][item])


def validate_surface_inventory(inventory: dict) -> None:
    """Check activity conservation against the waste source loaded by transport."""
    initial, final = inventory["initial"], inventory["final"]
    initial_surface, final_surface = initial["surface_activity_bq"], final["surface_activity_bq"]
    initial_waste, final_waste = initial["waste_activity_bq"], final["waste_activity_bq"]
    if (
        any(
            not math.isfinite(activity) or activity < 0
            for activity in (initial_surface, final_surface, initial_waste, final_waste)
        )
        or final_surface > initial_surface
        or final_waste < initial_waste
        or not math.isclose(
            initial_surface - final_surface, final_waste - initial_waste, abs_tol=1e-6
        )
    ):
        raise ValueError("surface loss did not match the increase in the live waste source")


def physical_route_metrics(payload: dict) -> dict[str, float]:
    """Recompute the dense-route values from like-for-like endpoint responses."""
    evaluation = payload["fixed_evaluation"]
    route = evaluation["task_route"]
    metrics = compare_fixed_responses(
        FixedResponseSnapshot.from_dict(route["initial"]),
        FixedResponseSnapshot.from_dict(route["final"]),
        route_dwell_s=np.asarray(route["dwell_s"]),
    )
    retained = evaluation["metrics"]
    for name, value in metrics.items():
        if name.startswith("route_") and not math.isclose(retained[name], value, abs_tol=1e-9):
            raise ValueError(f"{name} disagrees with the before/after route responses")
    if metrics["route_initial_source_count_exposure"] <= 0:
        raise ValueError("source-count reduction requires positive initial route exposure")
    return retained


def comparison_metrics(
    payload: dict, *, uncapped_work: bool = False, rate_target: float = DEFAULT_RATE_TARGET
) -> dict[str, float]:
    """Validate a three-action physical comparison, independently of the 8-step gate."""
    comparison = payload["policy_comparison"]
    if comparison.get("work_time_capped", True) != (not uncapped_work):
        raise ValueError("work-time protocol does not match this comparison")
    operations = payload["operations"]
    if len(operations) != 3 or len(comparison["decisions"]) != 3:
        raise ValueError("comparison requires exactly three declared physical action slots")
    if not payload.get("invariants") or not all(payload["invariants"].values()):
        raise ValueError("physical policy invariants did not all pass")
    if comparison["decision_input"] != "fixed_detector_observed_counts_and_duration_only":
        raise ValueError("policy input contract differs from the public count-only experiment")
    detector_path = "/World/DetectorStations/RemoteDeconRoom"

    def fixed_window(measurements: list[dict], earliest: float) -> tuple[CountObservation, float]:
        rows = [row for row in measurements if row["detector_path"] == detector_path]
        if len(rows) != 1:
            raise ValueError("every decision requires one fixed-detector count window")
        row = rows[0]
        start, end = row["started_sim_s"], row["completed_sim_s"]
        if (
            not math.isfinite(start)
            or not math.isfinite(end)
            or start < earliest - 1e-6
            or not math.isclose(row["duration_s"], 20, rel_tol=0, abs_tol=1e-6)
            or not math.isclose(end - start, 20, rel_tol=0, abs_tol=1e-6)
        ):
            raise ValueError("fixed-detector count windows must be disjoint 20 s observations")
        return CountObservation(row["counts"], row["duration_s"], detector_path), end

    survey = comparison["survey_result"]
    first, previous_end = fixed_window(comparison["initial_measurement"], survey["completed_sim_s"])
    latest = first
    policy = BoundedCountPolicy(comparison["policy_id"], remaining_rate_threshold=rate_target)
    if comparison.get("target_remaining_total_rate_fraction", DEFAULT_RATE_TARGET) != rate_target:
        raise ValueError("work-area rate target differs from the requested comparison")
    actual_time = 0.0
    for operation, logged in zip(operations, comparison["decisions"], strict=True):
        action, result = operation["action"], operation["result"]
        actual_time += operation_duration(action, result)
        if result["started_sim_s"] < previous_end - 1e-6:
            raise ValueError("policy actions and observations are out of order")
        replayed = policy.choose(first, latest)
        # Stored ratios may have rounded both 20 s rates before division.
        # Counts, durations, threshold and selected operation must still match exactly.
        predicted_ratio = replayed.pop("observed_total_rate_ratio")
        recorded_ratio = logged.get("observed_total_rate_ratio")
        if predicted_ratio != recorded_ratio and (
            predicted_ratio is None
            or recorded_ratio is None
            or not math.isclose(predicted_ratio, recorded_ratio, rel_tol=1e-14)
        ):
            raise ValueError("recorded ratio does not match the work-area counts")
        expected_kind = replayed["selected_operation"]
        matches = (
            action["action_type"] in {"place_shield", "move_shield"}
            if expected_kind == "shield"
            else action["action_type"] == expected_kind
        )
        if (
            not matches
            or action["action_id"] != logged["action_id"]
            or any(logged.get(key) != value for key, value in replayed.items())
        ):
            raise ValueError("policy decision does not reproduce from its observed counts")
        latest, previous_end = fixed_window(operation["verification"], result["completed_sim_s"])
    validate_bounded_accounting(
        payload["resource_audit"],
        [
            {
                "action": {
                    "action_id": survey["action_id"],
                    "action_type": "measure",
                    "robot_id": "/World/MeasurementRobot",
                },
                "result": survey,
            },
            *operations,
        ],
        80.0,
        uncapped_work=uncapped_work,
    )
    observed_target_reached = policy.target_reached(first, latest)
    if comparison["observed_target_reached"] is not observed_target_reached:
        raise ValueError("reported threshold outcome disagrees with the fixed-detector counts")
    initial_activity = payload["initial"]["floor_activity_bq"]
    final_activity = payload["final"]["floor_activity_bq"]
    if not math.isfinite(initial_activity) or not 0 <= final_activity <= initial_activity:
        raise ValueError("invalid before/after surface activity")
    if initial_activity <= 0:
        raise ValueError("surface reduction requires positive initial activity")
    return {
        "physical_action_count": 3.0,
        "physical_action_duration_s": actual_time,
        "task_target_reached": float(observed_target_reached),
        "surface_removed_fraction": 1 - final_activity / initial_activity,
        "decontamination_action_count": float(
            sum(
                decision["selected_operation"] == "decontaminate"
                for decision in comparison["decisions"]
            )
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only-policy", choices=("scripted", "open_loop", "count_feedback"))
    parser.add_argument(
        "--isaac-project", type=Path, default=Path.home() / ".local/isaacsim/6.0.1-uv"
    )
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    seeds = tuple(config["seeds"])
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or any(type(seed) is not int or seed < 0 for seed in seeds)
    ):
        raise ValueError("campaign seeds must be unique nonnegative integers")
    conditions = config["conditions"]
    policies = config.get("policies", ["scripted"])
    if args.only_policy is not None:
        if args.only_policy not in policies:
            raise ValueError("selected policy was not declared in the configuration")
        policies = [args.only_policy]
    if (
        not policies
        or len(policies) != len(set(policies))
        or any(policy not in {"scripted", "open_loop", "count_feedback"} for policy in policies)
    ):
        raise ValueError("policies must be unique supported policy identifiers")
    specs = [
        AttemptSpec(
            f"{condition['id']}-{policy}-{seed:05d}",
            condition["id"],
            policy,
            seed,
            EvidenceClass.PHYSICAL_ROBOT_EXECUTION,
        )
        for condition in conditions
        for policy in policies
        for seed in seeds
    ]
    input_paths = {args.config.resolve()}
    input_paths.add(ROOT / "assets/environments/radcounter_vertical_slice.usda")
    input_paths.update(
        path
        for path in (ROOT / "configs").rglob("*")
        if path.is_file() and path.suffix in {".yaml", ".yml", ".json"}
    )
    for condition in conditions:
        input_paths.update(
            _relative(condition[key])
            for key in ("runtime_config", "treatment_model", "disturbance_config")
            if condition.get(key)
        )
    recorder = CampaignRecorder(
        args.output,
        specs,
        metadata={
            "campaign_config": str(args.config.resolve()),
            "configuration": config,
            "physics_data_mode": "synthetic_validation",
            "purpose": config["purpose"],
            "success_definition": "valid physical execution; task threshold recorded separately",
            "policy_subset": args.only_policy,
            "inputs": [str(path) for path in sorted(input_paths)],
        },
    )
    by_condition = {item["id"]: item for item in conditions}
    if len(by_condition) != len(conditions):
        raise ValueError("condition IDs must be unique")
    cancelled = False
    for spec in specs:
        if cancelled:
            recorder.record(
                AttemptResult(
                    spec,
                    AttemptStatus.CANCELLED,
                    {},
                    {},
                    reason="campaign interrupted before this planned attempt",
                )
            )
            continue
        condition = by_condition[spec.scenario_id]
        runtime_config = _relative(condition["runtime_config"])
        treatment_model = _relative(condition["treatment_model"])
        execution = recorder.path / "executions" / spec.attempt_id
        execution.mkdir(parents=True)
        artifact = execution / "run.json"
        command = [
            "uv",
            "run",
            "--project",
            str(args.isaac_project),
            "--no-sync",
            "python",
            "-B",
            str(ROOT / "scripts/run_gui_validation.py"),
            "--headless",
            "--no-keep-open",
            "--phase-hold-s",
            "0",
            "--profile",
            "vertical-slice",
            "--record-acquisition",
            "--comparison-policy",
            spec.policy_id,
            "--seed",
            str(spec.seed),
            "--artifact",
            str(artifact.resolve()),
            "--runtime-config",
            str(runtime_config),
            "--treatment-model",
            str(treatment_model),
            "--acquisition-period-s",
            str(condition.get("acquisition_period_s", config["acquisition_period_s"])),
            "--integration-window-s",
            str(config["integration_window_s"]),
        ]
        if condition.get("disturbance_config"):
            command.extend(
                ["--disturbance-config", str(_relative(condition["disturbance_config"]))]
            )
        environment = dict(os.environ)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        environment["PYTHONPATH"] = os.pathsep.join(
            [
                str(ROOT / "build/native/python"),
                str(ROOT / "source/extensions/radcounter.isaac"),
                str(ROOT),
                environment.get("PYTHONPATH", ""),
            ]
        )
        recorder._atomic_json(
            execution / "invocation.json",
            {
                "argv": command,
                "runtime_config": str(runtime_config),
                "treatment_model": str(treatment_model),
                "disturbance_config": condition.get("disturbance_config"),
            },
        )
        started = time.perf_counter()
        status = AttemptStatus.INFRASTRUCTURE_FAILURE
        reason = None
        payload = {}
        metrics: dict[str, float] = {}
        try:
            physics = validate_paper_physics_evidence(
                runtime_config, mode=EvaluationDataMode.SYNTHETIC_VALIDATION
            )
            with (execution / "runtime.log").open("wb") as log:
                process = subprocess.Popen(
                    command,
                    cwd=ROOT,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    code = process.wait(timeout=float(config["timeout_s"]))
                except subprocess.TimeoutExpired:
                    _terminate(process)
                    status = AttemptStatus.TIMEOUT
                    raise TimeoutError(
                        "physical run exceeded the predeclared wall-time limit"
                    ) from None
                except KeyboardInterrupt:
                    _terminate(process)
                    raise
            if artifact.exists():
                if code == 0:
                    status = AttemptStatus.INVALID_EVIDENCE
                loaded = json.loads(artifact.read_text())
                if not isinstance(loaded, dict):
                    raise ValueError("physical child result must be a JSON object")
                payload = loaded
            status = classify_physical_completion(payload, code)
            if status is not AttemptStatus.SUCCESS:
                failed_invariants = [
                    name for name, passed in payload.get("invariants", {}).items() if not passed
                ]
                reason = str(
                    payload.get("acquisition_error")
                    or payload.get("evaluation_error")
                    or payload.get("error")
                    or (
                        "failed invariants: " + ", ".join(failed_invariants)
                        if failed_invariants
                        else None
                    )
                    or f"Isaac process exited with code {code}"
                )
            else:
                status = AttemptStatus.INVALID_EVIDENCE
                identity = {
                    "seed": spec.seed,
                    "policy": spec.policy_id,
                    "runtime_config": str(runtime_config),
                    "treatment_model": str(treatment_model),
                    "disturbance_config": (
                        str(_relative(condition["disturbance_config"]))
                        if condition.get("disturbance_config")
                        else None
                    ),
                }
                if any(payload.get(name) != value for name, value in identity.items()):
                    raise ValueError("physical result identity differs from the declared attempt")
                if spec.policy_id == "scripted":
                    record = summarize_physical_robot_artifact(artifact, physics=physics)
                    selected_metrics = record.metrics
                else:
                    selected_metrics = comparison_metrics(payload)
                acquisition = payload["time_resolved_acquisition"]
                validate_acquisition(
                    acquisition,
                    condition.get("acquisition_period_s", config["acquisition_period_s"]),
                )
                validate_surface_inventory(payload["decontamination_inventory"])
                metrics.update(
                    {
                        name: float(value)
                        for name, value in selected_metrics.items()
                        if isinstance(value, (int, float)) and not isinstance(value, bool)
                    }
                )
                metrics["acquisition_window_count"] = float(len(acquisition["observations"]))
                metrics["largest_acquisition_gap_s"] = float(acquisition["largest_sample_gap_s"])
                metrics.update(physical_route_metrics(payload))
                pose_errors = [
                    row["pose_evaluation"]["nominal_target_position_error_m"]
                    for row in payload.get("operations", [])
                    if row.get("pose_evaluation")
                ]
                if pose_errors:
                    metrics["maximum_nominal_target_position_error_m"] = max(pose_errors)
                if not all(math.isfinite(value) for value in metrics.values()):
                    raise ValueError("physical metrics must all be finite")
                status = AttemptStatus.SUCCESS
        except KeyboardInterrupt:
            cancelled = True
            status = AttemptStatus.CANCELLED
            reason = "campaign interrupted during physical execution"
        except Exception as error:
            reason = f"{type(error).__name__}: {error}"
            metrics = {}
        metrics["attempt_wall_time_s"] = time.perf_counter() - started
        recorder.record(
            AttemptResult(
                spec,
                status,
                metrics,
                payload.get("execution_runtime", {}),
                artifact_paths=tuple(
                    str(path.resolve()) for path in sorted(execution.rglob("*")) if path.is_file()
                ),
                reason=reason,
            )
        )
        print(
            json.dumps({"attempt": spec.attempt_id, "status": status.value, "reason": reason}),
            flush=True,
        )
    print(recorder.finalize(), flush=True)
    if cancelled:
        return 130
    return 0 if all(result.status is AttemptStatus.SUCCESS for result in recorder.results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
