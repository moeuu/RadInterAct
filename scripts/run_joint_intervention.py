#!/usr/bin/env python3
"""Execute finite joint Bayesian countermeasure planning in articulated Isaac.

This is an integration experiment, not a replacement for the source owner's
continuous SMC/RJ estimator. Public counts and contact exposure enter inference;
truth-side fixed-route responses are retained solely for offline evaluation.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from scripts import run_gui_validation as validation


class ExperimentComplete(Exception):
    """Stop the shared scene initializer after the independent experiment."""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--treatment-model", type=Path)
    parser.add_argument("--disturbance-config", type=Path)
    parser.add_argument("--runtime-config", type=Path)
    parser.add_argument(
        "--photon-transport", choices=("primary_only", "uncollided", "multiple_scatter")
    )
    parser.add_argument("--scatter-histories", type=int)
    parser.add_argument("--policy", choices=("joint", "open_loop"), default="joint")
    parser.add_argument("--uncapped-work", action="store_true")
    args = parser.parse_args()
    forwarded = [
        "--headless",
        "--no-keep-open",
        "--phase-hold-s",
        "0",
        "--profile",
        "vertical-slice",
        "--seed",
        str(args.seed),
        "--artifact",
        str(args.artifact),
        "--acquisition-period-s",
        str(1 / 60),
    ]
    for name in (
        "treatment_model", "disturbance_config", "photon_transport", "scatter_histories",
        "runtime_config",
    ):
        if getattr(args, name) is not None:
            forwarded.extend(("--" + name.replace("_", "-"), str(getattr(args, name))))
    runtime_args = validation._arguments(forwarded)
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": 960, "height": 640})
    from radcounter.isaac.ui.dashboard import RadCounterDashboard

    result = {
        "success": False,
        "seed": args.seed,
        "policy": args.policy,
        "evidence_class": "physical_robot_execution",
        "decisions": [],
        "operations": [],
    }
    started = time.perf_counter()

    class ExperimentDashboard(RadCounterDashboard):
        def bind_workflow(self, services, belief):
            super().bind_workflow(services, belief)
            run_experiment(services, belief, args, result)
            raise ExperimentComplete()

    dashboard = ExperimentDashboard("radinteract.joint.intervention")
    try:
        validation._run_validation(app, runtime_args, validation._ValidationPanel(), dashboard, {})
    except ExperimentComplete:
        pass
    except Exception as error:
        import traceback

        result.update(
            success=False,
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
        )
        print(result["traceback"], flush=True)
    finally:
        result["wall_time_s"] = time.perf_counter() - started
        validation._atomic_json(args.artifact, validation._jsonable(result))
        print(
            json.dumps({"artifact": str(args.artifact), "success": result["success"]}), flush=True
        )
        dashboard.shutdown()
        app.close()
    return 0 if result["success"] else 1


def _followups(options, remaining_slots):
    """Stop is the sole continuation after using the last action slot."""
    if remaining_slots == 1:
        return (None,)
    return (None, *(other.action for other in options))


def _arrival_pose(base, position, front, route):
    """Rigidly turn the sensor offset and axis with the last nonzero XY approach."""
    xy = [base[:2, 3], *(np.asarray(p[:2], dtype=float) for p in route)]
    segment = next((xy[-1] - p for p in reversed(xy[:-1])
                    if np.linalg.norm(xy[-1] - p) > 1e-8), None)
    if segment is None:
        return position, front
    yaw = np.arctan2(segment[1], segment[0]) - np.arctan2(base[1, 0], base[0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    origin = np.r_[xy[-1], base[2, 3]]
    return origin + rotation @ (position - base[:3, 3]), rotation @ front


def _forecast_key(root_targets, extra_exposure_s, attached_target_m):
    """Identity of public physical consequences within a single decision."""
    return (
        tuple((p, np.asarray(v, dtype=float).tobytes()) for p, v in sorted(root_targets.items())),
        np.asarray(extra_exposure_s, dtype=float).tobytes(),
        None if attached_target_m is None else np.asarray(attached_target_m, dtype=float).tobytes(),
    )


def run_experiment(services, belief, args, result, *, on_observation=None, on_planning=None):
    """Observe, choose one feasible operation, execute, then update and replan."""
    from pxr import UsdGeom
    from radcounter.isaac.runtime.acquisition import IsaacTimeResolvedAcquisition
    from radcounter.isaac.runtime.public_scene import (
        detector_response_spec,
        export_geometry,
        response_library,
        visible_surface_basis,
    )

    from radcounter.core.models.actions import ActionStatus, ActionType
    from radcounter.core.planning import DeterministicFeasibilityChecker
    from radcounter.core.planning.intervention_model import (
        JointSourceEffectModel,
        PublicInterventionState,
    )
    from radcounter.core.planning.intervention_planning import (
        InterventionDesign,
        InterventionLookaheadPlanner,
    )
    from radcounter.core.planning.intervention_response import (
        PredictionWindowIntegrator,
        conservative_exposure_s,
    )
    from radcounter.core.planning.joint_intervention import (
        InterventionObservation,
        JointInterventionPosterior,
    )
    from radcounter.core.radiation.public_geometry_model import PublicGeometryModel

    simulation, generator = services.simulation, services.candidate_generator
    result["execution_runtime"] = validation._physical_execution_runtime()
    default = validation.ROOT / "configs/scenarios/vertical_slice.runtime.json"
    runtime = getattr(args, "runtime_config", None) or default
    result["runtime_config"] = str(runtime.resolve())
    default_treatment = validation.ROOT / "configs/decontamination/concrete_surface.synthetic.yaml"
    result["treatment_model"] = str((args.treatment_model or default_treatment).resolve())
    result["disturbance_config"] = (
        None if args.disturbance_config is None else str(args.disturbance_config.resolve())
    )
    stage, stepper = simulation.stage, services.controller.stepper
    surface_path, shield_path = "/World/DeconWorkSurface", "/World/LeadShield"
    object_path = "/World/HiddenContaminatedDrum"
    decon = services.decontaminators[(surface_path, "dry_contact")]
    surface_positions, area_fraction = visible_surface_basis(stage, surface_path)
    surface_count = len(surface_positions)

    def pose(path):
        return np.asarray(
            UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(path)), dtype=float
        ).T

    original_object = pose(object_path)[:3, 3].copy()
    # Public room-search cells, declared before observations. Their presence or
    # activity is never obtained from the private disturbance configuration.
    search_positions = np.asarray([(11.0, 0.8, 1.0), (12.0, 1.2, 1.0), (13.0, 1.6, 1.0)])
    source_positions = np.vstack(
        (surface_positions, original_object, original_object, search_positions)
    )
    isotope_ids = ["Cs-137"] * len(source_positions)
    combinations = np.asarray(
        list(
            itertools.product(
                (1e7, 2e7, 4e7),
                (0.15, 0.4, 0.8),
                (0.0, 2.5e7, 7.5e7),
                (0, 1, 2, 3),
                (0, 1),
                (0.8, 1.0, 1.2),
                (0, 1, 2, 3, 4),
            )
        )
    )
    # Retain the complete Cartesian product. Subsampling this grid can create
    # spurious correlations and update unobservable attachment/pose variables.
    offsets = np.asarray(
        [(0, 0, 0), (-0.2, -0.2, 0), (-0.2, 0.2, 0), (0.2, -0.2, 0), (0.2, 0.2, 0)]
    )
    count = len(combinations)
    activity = np.zeros((count, len(source_positions)))
    coefficient = np.zeros_like(activity)
    activity[:, :surface_count] = combinations[:, :1] * area_fraction
    coefficient[:, :surface_count] = combinations[:, 1:2]
    attached = combinations[:, 4].astype(bool)
    activity[attached, surface_count] = combinations[attached, 2]
    activity[~attached, surface_count + 1] = combinations[~attached, 2]
    hidden = combinations[:, 3].astype(int)
    rows = np.flatnonzero(hidden)
    activity[rows, surface_count + 1 + hidden[rows]] = 5e5
    transport_name = simulation.configuration.buildup_model.model_name
    result["photon_transport"] = transport_name
    result["photon_buildup"] = simulation.configuration.photon_settings
    response = "primary" if transport_name == "primary_only" else transport_name
    contract = f"radinteract-native-{response}-effective-rate-poisson-4bin-v1"
    posterior = JointInterventionPosterior(
        np.ones(count),
        {
            "surface_activity_bq": combinations[:, 0],
            "removal_coefficient_s_inv": combinations[:, 1],
            "object_activity_bq": combinations[:, 2],
            "residual_cell": hidden,
            "attached_to_object": combinations[:, 4],
            "response_gain": combinations[:, 5],
            "shield_offset_index": combinations[:, 6],
            "shield_offset_m": offsets[combinations[:, 6].astype(int)],
        },
        response_contract_id=contract,
    )
    detector_paths = tuple(
        sorted(
            (
                "/World/DetectorStations/RemoteDeconRoom",
                "/World/DetectorStations/Protected",
                "/World/DetectorStations/NorthWest",
                "/World/MeasurementRobot/chassis_link/Detector",
            )
        )
    )
    locations = {location.prim_path: location for location in simulation.detectors}
    specs_by_id = {
        key: detector_response_spec(simulation.configuration.detectors[key])
        for key in {locations[path].detector_id for path in detector_paths}
    }
    specs = tuple(specs_by_id[locations[path].detector_id] for path in detector_paths)
    fronts = [locations[path].front_world for path in detector_paths]
    has_directions = any(axis is not None for axis in fronts)
    if set(specs_by_id) != {"gamma-counter"} or specs[0].energy_bin_count != 4:
        raise ValueError("the joint route assumes a common four-bin gamma-counter response")
    materials, isotopes = response_library(simulation.configuration)
    geometry = PublicGeometryModel(
        export_geometry(simulation.transport),
        materials,
        isotopes,
        specs,
        simulation.configuration.buildup_model,
        minimum_distance_m=simulation.configuration.minimum_distance_m,
        fronts_world=fronts,
    )
    model = JointSourceEffectModel(
        geometry,
        posterior,
        activity_bq=activity,
        coefficients_s_inv=coefficient,
        isotope_ids=isotope_ids,
        detector_positions_m=np.asarray([pose(path)[:3, 3] for path in detector_paths]),
        background_cps=np.asarray([spec.background_cps_per_bin for spec in specs]),
        dead_time_s=np.asarray([spec.dead_time_s for spec in specs]),
        waste_position_m=pose("/World/DisposalZone")[:3, 3],
        surface_count=surface_count,
        attachment_source_index=surface_count,
        residual_source_index=surface_count + 1,
        uncertain_shield_path=shield_path,
    )
    uncapped_work = getattr(args, "uncapped_work", False)
    result["protocol"] = {
        "method": "finite_joint_bayes_with_one_step_posterior_predictive_risk",
        "source_prior": "uniform_activity_per_visible_triangle_area_and_declared_room_cells",
        "source_prior_is_continuous_smc_rj": False,
        "prior_quadrature": "complete_factorial_grid_without_random_subsampling",
        "data_status": "synthetic_validation_only",
        "response_contract": contract,
        "hypotheses": count,
        "parameters": {name: value.tolist() for name, value in posterior.parameters.items()},
        "search_positions_m": search_positions.tolist(),
        "prior_definition_independent_of_observations": True,
        "acquisition_period_s": 1 / 60,
        "prediction_period_s": 0.1,
        "detector_front_local": specs[0].front_local.tolist() if has_directions else None,
        "integration_window_s": 1.0,
        "transit_windows": "recorded_but_excluded_from_this_stationary_geometry_likelihood",
        "common_budget": {
            "decision_slots": 3,
            "post_action_observation_s": 20,
            "initial_observation_s": 20,
            "work_time_s": None if uncapped_work else 300,
            "decon_media": 4.5,
        },
        "tail_mass": 0.1,
        "tail_risk_weight": 0.5,
        "loss_units": "route_expected_detector_counts_plus_declared_time_cost",
        "time_cost_counts_per_s": 0.05,
        "independent_pose_sensor_std_m": 0.06,
    }
    services.resources.remaining_measurement_time_s = 80
    services.resources.remaining_work_time_s = np.inf if uncapped_work else 300
    slots = result["protocol"]["common_budget"]["decision_slots"]
    services.resources.remaining_countermeasure_count = slots
    services.resources.remaining_decon_media = 4.5
    services.resources.remaining_robot_runtime_s = (
        {}
        if uncapped_work
        else {
            "/World/CountermeasureRobot": 300,
            "/World/MeasurementRobot": 300,
        }
    )
    resource_audit = {"initial": validation._jsonable(services.workflow_view()["resources"])}
    result["resource_audit"] = resource_audit
    phase = {"name": "initial", "eligible": True}
    integration = PredictionWindowIntegrator(1.0)
    acquisition = IsaacTimeResolvedAcquisition(
        simulation,
        integration_time_s=1.0,
        maximum_sample_interval_s=1 / 60,
        seed=args.seed,
        detector_paths=detector_paths,
        commit_callbacks=(decon.flush,),
        telemetry=lambda: {"phase": phase["name"]},
    )
    previous_prediction = [None, -np.inf]
    skipped = []
    blocked_windows = set()
    beginning = services._sim_time()
    root_commands = {}
    pose_rng = np.random.default_rng(np.random.SeedSequence([args.seed, 0x504F5345]))
    prediction_telemetry = []
    previous_exposure = np.zeros(surface_count)
    result["public_prediction_telemetry"] = prediction_telemetry

    def public_state():
        positions = source_positions.copy()
        positions[surface_count] = pose(object_path)[:3, 3]
        exposure = np.zeros(len(positions))
        exposure[:surface_count] = decon.exposure.copy()
        return PublicInterventionState(
            positions,
            exposure,
            {
                shield_path: pose(shield_path),
                object_path: pose(object_path),
            },
            dict(root_commands),
        )

    def sample_and_assimilate():
        nonlocal previous_exposure
        now = services._sim_time()
        acquisition.sample(now)
        index = int(np.floor(now - beginning + 1e-9))
        if not phase["eligible"]:
            blocked_windows.add(index)
        if now - previous_prediction[1] < 0.1 - 1e-9:
            return
        if phase["eligible"] or previous_prediction[0] is None:
            geometry.update_observed_geometry(export_geometry(simulation.transport))
            if has_directions:
                current = {d.prim_path: d.front_world for d in simulation.detectors}
                geometry.update_detector_fronts([current[path] for path in detector_paths])
            model.detector_positions = np.asarray([pose(path)[:3, 3] for path in detector_paths])
            state = public_state()
            previous_prediction[0] = model.rates(state)
            exposure = state.exposure_s[:surface_count]
            updated_faces = np.flatnonzero(exposure != previous_exposure)
            prediction_telemetry.append(
                {
                    "timestamp_sim_s": now,
                    "phase": phase["name"],
                    "updated_cumulative_exposure_s": {
                        str(int(decon.triangle_indices[index])): float(exposure[index])
                        for index in updated_faces
                    },
                    "detector_positions_world_m": model.detector_positions.tolist(),
                    **({"fronts_world": geometry.receiver_fronts} if has_directions else {}),
                    "observed_root_poses_world": {
                        path: transform.tolist() for path, transform in state.root_poses.items()
                    },
                }
            )
            previous_exposure = exposure
        previous_prediction[1] = now
        for start, end, expected in integration.add(now, previous_prediction[0]):
            window_index = int(round(start - beginning))
            if window_index in blocked_windows:
                skipped.append(
                    {
                        "started_sim_s": start,
                        "completed_sim_s": end,
                        "reason": "physical_transit_or_boundary",
                    }
                )
                continue
            rows = [
                row
                for row in acquisition.observations
                if abs(row["timestamp_sim_s"] - start) < 1e-7
                and abs(row["completed_sim_s"] - end) < 1e-7
            ]
            by_detector = {row["detector_id"]: row for row in rows}
            if set(by_detector) != set(detector_paths):
                raise RuntimeError("real acquisition and public prediction windows do not align")
            counts = np.concatenate(
                [by_detector[path]["counts_per_bin"] for path in detector_paths]
            )
            posterior.assimilate(
                InterventionObservation(f"joint-{window_index}", start, end, counts, contract),
                expected.reshape(count, -1),
                forward_contract_id=contract,
            )
            if on_observation is not None:
                on_observation(rows)

    def observe():
        try:
            sample_and_assimilate()
        except Exception as error:
            result["acquisition_error"] = f"{type(error).__name__}: {error}"
            raise

    dedicated_observations = []
    result["dedicated_observations"] = dedicated_observations

    def dwell(duration=20.0):
        start = services._sim_time()
        if duration > services.resources.remaining_measurement_time_s:
            result["failure_kind"] = "invalid_evidence"
            raise RuntimeError("dedicated observation would exceed the common budget")
        target = start + duration
        while services._sim_time() < target - 1e-9:
            stepper.step(render=False)
        observe()
        services.resources.remaining_measurement_time_s -= duration
        dedicated_observations.append(
            {
                "started_sim_s": start,
                "completed_sim_s": services._sim_time(),
                "duration_s": duration,
            }
        )

    route = np.asarray(
        [
            (-3, -2.4, 0.8),
            (0, -2.4, 0.8),
            (3, -2.4, 0.8),
            (7, -2.4, 0.8),
            (9, 0.4, 0.8),
            (11.1, 1.65, 0.8),
        ]
    )
    route_dwell = np.full(len(route), 10.0)
    # These truth responses never enter posterior construction or action selection.
    result["evaluation"] = {
        "route_positions_m": route.tolist(),
        "route_dwell_s": route_dwell.tolist(),
        "initial": simulation.fixed_response_snapshot(route).as_dict(),
    }
    result["decontamination_inventory"] = {
        "initial": validation._treatment_inventory(simulation, decon)
    }
    checker = DeterministicFeasibilityChecker()
    planner = InterventionLookaheadPlanner(virtual_observations=128, seed=args.seed + 100000)
    stepper.before_step = observe
    try:
        observe()
        dwell()
        for decision_index in range(slots):
            planning_start = time.perf_counter()
            if on_planning is not None:
                on_planning(decision_index, 0, 0)
            state = public_state()
            generator.probe.invalidate_collision_cache()
            options = []
            for candidate in generator.generate_decon_actions(belief):
                if candidate.action.parameters.get("treatment_method") != "dry_contact":
                    continue
                action = replace(
                    candidate.action,
                    predicted_duration_s=1.5,
                    parameters={
                        **candidate.action.parameters,
                        "duration_s": 1.5,
                        "decon_media": 1.5,
                    },
                )
                options.append(replace(candidate, action=action))
            for i, generate in enumerate(
                (generator.generate_shield_actions, generator.generate_move_remove_actions), 1
            ):
                if on_planning is not None:
                    on_planning(decision_index, i, 0)
                options.extend(generate(belief))
            if on_planning is not None:
                on_planning(decision_index, 3, 0)
            for candidate in generator.generate_measurement_actions(belief):
                if candidate.action.target_prim_path not in {
                    "/World/DetectorStations/RemoteDeconRoom",
                    "/World/DetectorStations/NorthWest",
                }:
                    continue
                for duration in (10.0, 20.0):
                    action = replace(
                        candidate.action,
                        action_id=f"{candidate.action.action_id}-observe-{duration:g}s",
                        parameters={
                            **candidate.action.parameters,
                            "observation_duration_s": duration,
                        },
                    )
                    options.append(replace(candidate, action=action))
            options = [
                candidate
                for candidate in options
                if checker.evaluate(candidate, services.resources).feasible
            ]
            # Preserve one representative per physical target/type and both
            # prospectively declared shield placements, independent of truth.
            selected_options = {}
            for candidate in options:
                action = candidate.action
                if action.action_type != ActionType.MEASURE and action.target_prim_path not in {
                    surface_path,
                    shield_path,
                    object_path,
                }:
                    continue
                key = (
                    action.action_type,
                    action.target_prim_path,
                    action.action_id
                    if action.action_type
                    in {ActionType.PLACE_SHIELD, ActionType.MOVE_SHIELD, ActionType.MEASURE}
                    else "",
                )
                selected_options.setdefault(key, candidate)
            options = list(selected_options.values())
            if not options:
                raise RuntimeError("no resource-feasible intervention remains")

            def forecast(actions):
                roots, extra, attached_target = {}, np.zeros(len(source_positions)), None
                for action in actions:
                    if action.action_type == ActionType.DECONTAMINATE:
                        # Nominal full-raster footprint exposure, superseded by
                        # measured per-face contact logs after actual execution.
                        extra[:surface_count] += 0.5
                    elif (
                        action.action_type != ActionType.MEASURE
                        and action.target_pose_world is not None
                    ):
                        roots[action.target_prim_path] = action.target_pose_world
                        if action.target_prim_path == object_path:
                            attached_target = action.target_pose_world[:3, 3]
                return {
                    "root_targets": roots,
                    "extra_exposure_s": extra,
                    "attached_target_m": attached_target,
                }

            designs = []
            remaining_slots = slots - decision_index
            followups = _followups(options, remaining_slots)
            # A different action order or observation dwell can give the
            # same physical endpoint. Only the route response is shared,
            # never measurements, costs, feasibility or posterior updates.
            route_cache = {}
            for option_index, candidate in enumerate(options):
                progress = (
                    partial(on_planning, decision_index, option_index, len(options))
                    if on_planning is not None
                    else None
                )
                if progress:
                    progress()
                action = candidate.action
                first = forecast([action])
                observation_duration = float(action.parameters.get("observation_duration_s", 20))
                measurement_positions = model.detector_positions.copy()
                proposed_fronts = None
                if action.action_type == ActionType.MEASURE:
                    mobile_index = detector_paths.index(
                        "/World/MeasurementRobot/chassis_link/Detector"
                    )
                    if has_directions:
                        proposed_fronts = list(geometry.receiver_fronts)
                        route_m = action.parameters.get("base_route_m")
                        (measurement_positions[mobile_index],
                         proposed_fronts[mobile_index]) = _arrival_pose(
                            pose("/World/MeasurementRobot/chassis_link"),
                            measurement_positions[mobile_index],
                            proposed_fronts[mobile_index],
                            route_m or [action.target_pose_world[:3, 3]],
                        )
                    else:
                        measurement_positions[mobile_index, :2] = action.target_pose_world[:2, 3]
                with (
                    geometry.hypothetical_fronts(proposed_fronts)
                    if proposed_fronts is not None else nullcontext()
                ):
                    expected = model.rates(
                        state,
                        detector_positions_m=measurement_positions,
                        progress=progress,
                        **first,
                    ).reshape(count, -1) * observation_duration
                losses, future_costs = [], []
                for future in followups:
                    predicted = forecast([action] if future is None else [action, future])
                    signature = _forecast_key(**predicted)
                    if signature not in route_cache:
                        # Virtual stations use identity transforms, independent
                        # of the order and headings of the physical instruments.
                        with (
                            geometry.hypothetical_fronts([specs[0].front_local] * len(specs))
                            if has_directions else nullcontext()
                        ):
                            route_cache[signature] = model.route_losses(
                                state, route, route_dwell, progress=progress, **predicted
                            )
                    loss = route_cache[signature]
                    work = 0 if future is None else max(float(future.predicted_duration_s), 0)
                    losses.append(loss + 0.05 * work)
                    future_costs.append(
                        [
                            0 if future is None else 1,
                            work,
                            1.5
                            if future is not None and future.action_type == ActionType.DECONTAMINATE
                            else 0,
                            0
                            if future is None
                            else float(future.parameters.get("observation_duration_s", 20)),
                        ]
                    )
                work = max(float(action.predicted_duration_s), 0)
                designs.append(
                    InterventionDesign(
                        action.action_id,
                        expected,
                        tuple(
                            "stop" if future is None else future.action_id for future in followups
                        ),
                        np.asarray(losses),
                        0.05 * (work + observation_duration),
                        np.asarray(
                            [
                                1,
                                work,
                                1.5 if action.action_type == ActionType.DECONTAMINATE else 0,
                                observation_duration,
                            ]
                        ),
                        np.asarray(future_costs),
                    )
                )
            decision = planner.select(
                tuple(designs),
                posterior.weights,
                np.asarray(
                    [
                        remaining_slots,
                        max(0, services.resources.remaining_work_time_s),
                        max(0, services.resources.remaining_decon_media),
                        max(0, services.resources.remaining_measurement_time_s),
                    ]
                ),
                decision_index=decision_index,
            )
            decision["planning_wall_s"] = time.perf_counter() - planning_start
            decision["unique_route_forecasts"] = len(route_cache)
            decision["requested_route_forecasts"] = len(options) * len(followups)
            if on_planning is not None:
                on_planning(decision_index, len(options), len(options))
            if args.policy == "open_loop":
                wanted = (
                    ActionType.DECONTAMINATE,
                    ActionType.PLACE_SHIELD,
                    ActionType.DECONTAMINATE,
                )[decision_index]
                fixed = next(
                    (candidate for candidate in options if candidate.action.action_type == wanted),
                    None,
                )
                if fixed is None:
                    raise RuntimeError("predeclared open-loop action is infeasible")
                decision["selected_action_id"] = fixed.action.action_id
                decision["selection_method"] = "predeclared_open_loop"
            selected = next(
                (
                    candidate
                    for candidate in options
                    if candidate.action.action_id == decision["selected_action_id"]
                ),
                None,
            )
            if selected is None:
                raise RuntimeError("joint planner has no complete feasible design")
            decision["posterior_before_action"] = posterior.weights.tolist()
            decision["conservative_contact_exposure_for_half_remaining_s"] = (
                conservative_exposure_s(
                    0.5, posterior.parameters["removal_coefficient_s_inv"], posterior.weights
                )
            )
            result["decisions"].append(decision)
            action = selected.action
            print(
                json.dumps(
                    {
                        "phase": "joint_selected",
                        "index": decision_index,
                        "action_id": action.action_id,
                    }
                ),
                flush=True,
            )
            phase.update(
                name=action.action_id, eligible=action.action_type == ActionType.DECONTAMINATE
            )
            before = services._sim_time()
            execution = validation._complete(services.execute(action))
            phase.update(name="post_action", eligible=True)
            result["operations"].append(
                {
                    "action": validation._jsonable(action),
                    "started_sim_s": before,
                    "completed_sim_s": services._sim_time(),
                    "result": validation._jsonable(execution.public_view()),
                    "execution_truth_for_evaluation_only": validation._jsonable(
                        execution.truth_details
                    ),
                }
            )
            if execution.status != ActionStatus.COMPLETED:
                raise RuntimeError(f"physical action failed: {execution.public_details}")
            if action.action_type in {ActionType.PLACE_SHIELD, ActionType.MOVE_SHIELD}:
                root_commands[shield_path] = np.array(action.target_pose_world, copy=True)
                public_pose_error = (
                    pose(shield_path)[:3, 3]
                    - action.target_pose_world[:3, 3]
                    + pose_rng.normal(0, 0.06, 3)
                )
                posterior.assimilate_pose_error(
                    observation_id=f"shield-pose-{decision_index}",
                    timestamp_sim_s=services._sim_time(),
                    observed_error_m=public_pose_error,
                    covariance_m2=np.eye(3) * 0.06**2,
                )
            dwell(float(action.parameters.get("observation_duration_s", 20)))
        result["success"] = all(
            value >= -1e-6
            for value in (
                services.resources.remaining_work_time_s,
                services.resources.remaining_measurement_time_s,
                services.resources.remaining_decon_media,
                *services.resources.remaining_robot_runtime_s.values(),
            )
        )
        if not result["success"]:
            result["failure_kind"] = "invalid_evidence"
            result["error"] = (
                "actual physical execution exceeded a predeclared common resource budget"
            )
    finally:
        stepper.before_step = None
        result["posterior_history"] = posterior.history
        result["final_marginals"] = {
            name: posterior.marginal_mass(name)
            for name, values in posterior.parameters.items()
            if values.ndim == 1
        }
        result["skipped_likelihood_windows"] = skipped
        result["resources_final"] = validation._jsonable(services.resources)
        if uncapped_work:
            result["resources_final"]["remaining_work_time_s"] = None
        resource_audit["final"] = validation._jsonable(services.workflow_view()["resources"])
        try:
            acquisition.finish(services._sim_time())
        except Exception as error:
            result["success"] = False
            result["acquisition_error"] = f"{type(error).__name__}: {error}"
        finally:
            result["acquisition"] = acquisition.audit()
        try:
            result["evaluation"]["final"] = simulation.fixed_response_snapshot(route).as_dict()
            result["evaluation"]["surface_and_waste"] = {
                "initial_activity_bq": float(np.sum(decon.initial_activity_bq)),
                "final_activity_bq": float(np.sum(decon.activity_bq)),
                "activity_balance_error_bq": decon.activity_balance_error_bq,
            }
            result["decontamination_inventory"]["final"] = validation._treatment_inventory(
                simulation, decon
            )
        except Exception as error:
            result["success"] = False
            result["failure_kind"] = "invalid_evidence"
            result["evaluation_error"] = f"{type(error).__name__}: {error}"


if __name__ == "__main__":
    raise SystemExit(main())
