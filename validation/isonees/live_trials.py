"""Fresh joint motion and measurement runs for the four count-policy conditions.

Run with the same native module and USD extension on PYTHONPATH as the GUI.
The experiment uses real engine steps. The compact record keeps all measured
R and W windows, action choices, positions, transfer, rates and any failures.
The full telemetry lives in the specified working directory on the host.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from paired_endpoints import SENSORS, R, W

from radcounter.core.radiation.embree_native import native_transport_used
from scripts.run_physical_campaign import (
    comparison_metrics,
    validate_acquisition,
    validate_surface_inventory,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/experiments/isonees_physical_final.yaml"
POLICIES = ("count_feedback", "open_loop")


def conditions(case, period, histories, mode, portable):
    return {
        **({"source_spectrum": case["source_spectrum"]} if "source_spectrum" in case else {}),
        **({"incidence": case["incidence"]} if "incidence" in case else {}),
        **({"fixture_seed": case["fixture_seed"]} if "fixture_seed" in case else {}),
        **({"feedback_fit": case["feedback_fit"]} if "feedback_fit" in case else {}),
        "treatment_model": case["treatment_model"],
        "disturbance_config": case.get("disturbance_config"),
        "runtime_config": Path(case["runtime_config"]).name,
        "sample_interval_s": period,
        "histories": histories if mode == "multiple_scatter" else 0,
        "loading_bay_prior_m": [2.4, 0.0, 0.50] if portable else None,
    }


def reduce_attempt(payload, mode, seed, policy, acquisition_period):
    """Recheck actions from public counts, clock alignment and physical inventory."""
    if (payload["photon_transport"], payload["seed"], payload["policy"]) != (mode, seed, policy):
        raise ValueError("mismatched live attempt")
    metrics = comparison_metrics(payload, uncapped_work=True)
    clock = payload["time_resolved_acquisition"]
    validate_acquisition(clock, acquisition_period)
    validate_surface_inventory(payload["decontamination_inventory"])
    stats = payload["transport_statistics"]
    if not native_transport_used(stats, mode):
        raise ValueError("no transport information for selected model")
    c = payload["policy_comparison"]
    states = payload["fixed_evaluation"]["snapshots"]
    if len(states) != 4:
        raise ValueError("initial state and three actions required")
    positions = np.array(states[0]["positions_world_m"])
    if positions.shape != (18, 3):
        raise ValueError("expected 18 fixed stations")
    np.testing.assert_allclose(positions[[R, W]], [[11.1, 1.65, 0.8], [-3.2, 2.4, 0.8]])
    for state in states:
        np.testing.assert_array_equal(state["positions_world_m"], positions)
    sources = np.array([s["source_cps"] for s in states])
    if sources.shape != (4, 18) or not np.isfinite(sources).all() or sources.min() < 0:
        raise ValueError("invalid source rates")
    windows = []
    measurements = [c["initial_measurement"], *[op["verification"] for op in payload["operations"]]]
    fits = [c.get("initial_fit"), *[op.get("public_fit") for op in payload["operations"]]]
    for rows, fit in zip(measurements, fits, strict=True):
        observed = {r["detector_path"]: r for r in rows}
        if len(observed) != 6 or len(rows) != 6:
            raise ValueError("each window requires six distinct public counters")
        times = np.array(
            [[r["started_sim_s"], r["completed_sim_s"], r["duration_s"]] for r in rows]
        )
        np.testing.assert_allclose(times, np.broadcast_to(times[0], times.shape), rtol=0, atol=1e-6)
        np.testing.assert_allclose(times[:, 2], 20, rtol=0, atol=1e-6)
        if fit:
            order = fit["detectors"]
            if len(order) != 6 or set(order) != set(observed):
                raise ValueError("public fit and verification detectors differ")
            np.testing.assert_array_equal(fit["counts"], [observed[p]["counts"] for p in order])
            if "duration_s" in fit:
                np.testing.assert_array_equal(
                    fit["duration_s"], [observed[p]["duration_s"] for p in order]
                )
        pair = []
        for path in SENSORS:
            (r,) = (x for x in rows if x["detector_path"] == path)
            pair.append([r["counts"], r["started_sim_s"], r["completed_sim_s"]])
        pulse_counts = {}
        if any("counts_per_bin" in r for r in rows):
            for p, r in observed.items():
                values = np.asarray(r["counts_per_bin"])
                if (
                    values.shape != (len(r["energy_bin_edges_keV"]) - 1,)
                    or values.dtype.kind not in "iu"
                    or values.min() < 0
                    or values.sum() != r["counts"]
                ):
                    raise ValueError("invalid controller pulse counts")
                if "trial_counter" in payload:
                    np.testing.assert_array_equal(
                        r["energy_bin_edges_keV"], payload["trial_counter"]["energy_bin_edges_keV"]
                    )
                pulse_counts[p] = values.tolist()
        np.testing.assert_allclose(pair[0][1:], pair[1][1:])
        if not np.isclose(pair[0][2] - pair[0][1], 20.0):
            raise ValueError("unexpected window duration")
        windows.append(
            {
                "R": pair[0][0],
                "W": pair[1][0],
                "counts_by_detector": {path: int(r["counts"]) for path, r in observed.items()},
                **({"pulses": pulse_counts} if pulse_counts else {}),
                "start_s": pair[0][1],
                "end_s": pair[0][2],
                "duration_s": observed[SENSORS[0]]["duration_s"],
            }
        )
    operations = []
    for record, decision in zip(payload["operations"], c["decisions"], strict=True):
        details = record["result"]["public_details"]
        motion = details.get("motion_audit", {})
        fit = record.get("public_fit")
        if (
            record["action"]["action_type"] in ("place_shield", "move_shield")
            and record["action"]["target_prim_path"] != "/World/LeadShield"
        ):
            raise ValueError("the scored panel must be the actual mobile shield")
        pose = record["pose_evaluation"]
        operations.append(
            {
                "action": record["action"]["action_type"],
                "id": record["action"]["action_id"],
                "public_fit": fit,
                "reason": decision["reason"],
                "ratio": decision["observed_total_rate_ratio"],
                "started_s": record["result"]["started_sim_s"],
                "completed_s": record["result"]["completed_sim_s"],
                "coverage": details.get("treated_area_coverage_fraction"),
                "continued_at_dock": details.get("continued_at_dock", False),
                "reverse_raster": details.get("reverse_raster", False),
                "contacts": details.get("accepted_contacts"),
                "removed_bq": details.get("removed_activity_bq"),
                "qualified_faces": len(details.get("dwell_qualified_triangle_indices", [])),
                "loaded_ticks": motion.get("loaded_pad_ticks"),
                "mean_load_n": motion.get("mean_loaded_pad_force_n"),
                "peak_load_n": motion.get("peak_pad_normal_force_n"),
                "peak_pad_compression_m": motion.get("peak_pad_compression_m"),
                "pressure_relief_moves": motion.get("pad_relief_moves"),
                "pad_reengagements": motion.get("pad_reengagements"),
                "withdrawn": motion.get("retreat_succeeded"),
                "nominal_position_m": pose.get("nominal_target_world_position_m"),
                "placed_position_m": pose.get("final_world_position_m"),
                "target_error_m": pose.get("nominal_target_position_error_m"),
                **{
                    k: decision[k]
                    for k in (
                        "planned_departure_m",
                        "blocked_departures",
                        "replanned_departure_m",
                        "release_margin_m",
                    )
                    if k in decision
                },
            }
        )
    return {
        "runtime": payload["execution_runtime"],
        "transport": payload["photon_buildup"],
        "statistics": stats,
        "work_time_capped": c["work_time_capped"],
        "survey_s": c["survey_result"]["completed_sim_s"] - c["survey_result"]["started_sim_s"],
        "decisions": operations,
        "initial_fit": c.get("initial_fit"),
        "windows": windows,
        "source_cps": sources.tolist(),
        "xyz_m": positions.tolist(),
        "inventory": payload["decontamination_inventory"],
        "invariants": payload["invariants"],
        "arm_excursion_rad": payload["dof_audit"]["franka_arm_joint_excursion_rad"],
        "arm": payload["dof_audit"].get("arm"),
        "metrics": metrics,
        "sample_interval_s": acquisition_period,
        "largest_gap_s": clock["largest_sample_gap_s"],
        "acquisition_windows": len(clock["observations"]),
    }


def run(prefix, engine, case, seed, policy, mode, config, period, histories, *, portable=False):
    key = f"{case['id']}-{policy}-{seed:05d}"
    folder = prefix / key
    folder.mkdir(parents=True, exist_ok=True)
    artifact = folder / "run.json"
    row = {"case": key, "condition": case["id"], "seed": seed, "policy": policy, "mode": mode}
    row["settings"] = conditions(case, period, histories, mode, portable)
    spectrum = case.get("source_spectrum")
    if portable:
        row["portable"] = True
    existing = artifact.exists()
    if not existing:
        cmd = [
            str(engine),
            "-B",
            str(ROOT / "scripts/run_gui_validation.py"),
            "--headless",
            "--no-keep-open",
            "--phase-hold-s",
            "0",
            "--profile",
            "vertical-slice",
            "--record-acquisition",
            "--uncapped-work",
            "--comparison-policy",
            policy,
            "--seed",
            str(seed),
            "--artifact",
            str(artifact),
            "--runtime-config",
            str(ROOT / case["runtime_config"]),
            "--treatment-model",
            str(ROOT / case["treatment_model"]),
            "--acquisition-period-s",
            str(period),
            "--integration-window-s",
            str(config["integration_window_s"]),
            "--photon-transport",
            mode,
        ]
        if spectrum:
            cmd.extend(["--source-isotope", spectrum["isotope_id"]])
        if "fixture_seed" in case:
            cmd.extend(["--fixture-seed", str(case["fixture_seed"])])
        if case.get("feedback_fit") == "direct":
            cmd.append("--direct-fit")
        if portable:
            cmd.extend(["--lightweight-screen", "--portable-cargo", "--fit-loading-bay"])
        if mode == "multiple_scatter":
            cmd.extend(["--scatter-histories", str(histories)])
        if case.get("disturbance_config"):
            cmd.extend(["--disturbance-config", str(ROOT / case["disturbance_config"])])
        print("Starting", mode, key, flush=True)
        with (folder / "application.log").open("w") as stream:
            status = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT)
        if not artifact.exists():
            raise RuntimeError(f"Isaac exited with {status.returncode} before saving {artifact}")
        if status.returncode and json.loads(artifact.read_text())["success"]:
            raise RuntimeError(f"engine shutdown error {status.returncode}, see {folder}")
    payload = json.loads(artifact.read_text())
    if existing or "policy" in payload:
        if (payload.get("seed"), payload.get("policy"), payload.get("photon_transport")) != (
            seed,
            policy,
            mode,
        ):
            raise ValueError("mismatched saved trial")
        for k in ("runtime_config", "treatment_model", "disturbance_config"):
            want, actual = case.get(k), payload.get(k)
            if bool(want) != bool(actual) or (
                want and (ROOT / want).resolve() != Path(actual).resolve()
            ):
                raise ValueError(f"mismatched {k} in saved trial")
        if payload.get("loading_bay_prior_m") != row["settings"]["loading_bay_prior_m"]:
            raise ValueError("inconsistent public loading-bay prior")
        if payload.get("source_spectrum") != spectrum:
            raise ValueError("emission spectrum differs from the requested trial")
        if payload.get("fixture_seed") != case.get("fixture_seed"):
            raise ValueError("unexpected physical seed in live trial")
        if payload["success"] and payload["photon_buildup"].get("public_transport") != (
            "uncollided" if case.get("feedback_fit") == "direct" else None
        ):
            raise ValueError("unexpected estimator transport in live trial")
        if payload["success"] and (spectrum or "incidence" in case or "trial_counter" in payload):
            from pulse_thresholds import check_counter

            counter = json.loads((ROOT / case["runtime_config"]).read_text())["detectors"][
                "gamma-counter"
            ]
            if "incidence" in case:
                from pulse_thresholds import COUNTER_FIELDS

                from radcounter.core.models.radiation import DetectorSpec

                mount = case["incidence"]
                fields = dict(counter)
                path = Path(case["runtime_config"]).parent / fields.pop("response_npz")
                detector = DetectorSpec.from_response_npz("gamma-counter", path, **fields)
                expected = {k: getattr(detector, k) for k in COUNTER_FIELDS}
                check_counter(payload["trial_counter"], expected)
                if mount != "uniform":
                    from incidence import MOUNTS

                    axis = payload["trial_counter"]["front_local"]
                    np.testing.assert_array_equal(axis, MOUNTS[mount])
                    clock = payload["time_resolved_acquisition"]
                    samples = clock["evaluation_rate_samples"]
                    if not samples:
                        raise ValueError("missing probe orientations")
                    axes = [s["fronts_world"] for s in samples]
                    if any(
                        set(a) != set(s["detectors"]) for a, s in zip(axes, samples, strict=True)
                    ):
                        raise ValueError("missing directional detector poses")
                    paths = sorted(axes[0])
                    vectors = np.array([[a[p] for p in paths] for a in axes])
                    np.testing.assert_allclose(np.linalg.norm(vectors, axis=2), 1.0, atol=1e-9)
                    mobile = "/World/MeasurementRobot/chassis_link/Detector"
                    fixed = vectors[:, [p != mobile for p in paths]]
                    np.testing.assert_allclose(fixed, np.broadcast_to(axis, fixed.shape), atol=1e-9)
                    trace = clock["execution_telemetry"]
                    np.testing.assert_array_equal(
                        [s["timestamp_sim_s"] for s in samples],
                        [s["timestamp_sim_s"] for s in trace],
                    )
                    frames = np.asarray([s["poses_world"][mobile] for s in trace])
                    rotated = frames[:, :3, :3] @ axis
                    rotated /= np.linalg.norm(rotated, axis=1, keepdims=True)
                    actual = vectors[:, paths.index(mobile)]
                    np.testing.assert_allclose(actual, rotated, rtol=0, atol=1e-10)
                    row["initial_fronts_world"] = axes[0]
                    row["angular_samples"] = len(axes)
                    cos = np.clip(actual @ actual[0], -1, 1)
                    row["mobile_turn_deg"] = float(np.rad2deg(np.arccos(cos.min())))
                    row["max_axis_residual"] = float(abs(actual - rotated).max())
                elif "front_local" in payload["trial_counter"]:
                    raise ValueError("unexpected directionality in the uniform control")
            else:
                check_counter(payload["trial_counter"], counter)
    if (
        "mobile_screen" in payload
        and (payload["mobile_screen"]["type"] == "framed_sheet") != portable
    ):
        raise ValueError("screen geometry differs from the requested fixture")
    if portable:
        row["mobile_screen"] = payload.get("mobile_screen")
        row["initial_fit"] = payload.get("policy_comparison", {}).get("initial_fit")
    if portable and payload.get("success"):
        if "/Candidates/LoadingBay" not in row["initial_fit"]["sources"]:
            raise ValueError("expected a public loading-bay column")
        if not all(s.get("payload_poses") for s in payload["fixed_evaluation"]["snapshots"]):
            raise ValueError("missing measured poses of portable equipment")
    if payload.get("success"):
        if mode == "multiple_scatter" and payload["photon_buildup"]["histories"] != histories:
            raise ValueError("changed history budget")
        row.update(reduce_attempt(payload, mode, seed, policy, period))
        if "incidence" in case:
            from live_states import extract

            (state,) = extract(folder, row, run=payload)
            ids = {s["detector_response_id"] for s in payload["fixed_evaluation"]["snapshots"]}
            if len(ids) != 1 or not all(w.get("pulses") for w in row["windows"]):
                raise ValueError("missing steering pulses or inconsistent fixed probe responses")
            row["fixed_response_id"] = ids.pop()
            row["energy_bin_edges_keV"] = payload["trial_counter"]["energy_bin_edges_keV"]
            row["actual_motion"] = {
                k: state[k].tolist() for k in ("initial_pose", "pose", "extra", "final")
            }
    else:
        # Keep rejected operations in the study. Do not run a replacement seed.
        error = payload.get("error") or payload.get("acquisition_error") or "failed"
        row["error"] = error.partition(": {")[0]
        row["invariants"] = payload.get("invariants", {})
        row["inventory"] = payload.get("decontamination_inventory", {})
        row["transport"] = payload.get("photon_buildup")
        row["statistics"] = payload.get("transport_statistics")
        row["policy_observations"] = payload.get("policy_comparison", {}).get("decisions", [])
        row["attempted_actions"] = []
        for record in payload.get("operations", []):
            result = record["result"]
            details = result.get("public_details", {})
            audit = details.get("motion_audit", {})
            row["attempted_actions"].append(
                {
                    "action": record["action"]["action_type"],
                    "status": result["status"],
                    "reason": audit.get("failure_reason") or details.get("message"),
                    "public_fit": record.get("public_fit"),
                    "nominal_position_m": record.get("pose_evaluation", {}).get(
                        "nominal_target_world_position_m"
                    ),
                    "placed_position_m": record.get("pose_evaluation", {}).get(
                        "final_world_position_m"
                    ),
                    "duration_s": details.get("execution_duration_s"),
                    "coverage": details.get("treated_area_coverage_fraction"),
                    "removed_bq": details.get("removed_activity_bq"),
                    "peak_load_n": audit.get("peak_pad_normal_force_n"),
                    "loaded_ticks": audit.get("loaded_pad_ticks"),
                    "pad_reengagements": audit.get("pad_reengagements"),
                }
            )
        row["completed"] = [
            r.get("label")
            for r in payload.get("operations", [])
            if r.get("result", {}).get("status") == "completed"
        ]
    row["success"] = bool(payload.get("success"))
    row["wall_s"] = payload.get("wall_time_s")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--engine", type=Path, required=True, help="Isaac Python executable or python.sh"
    )
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument(
        "--response", type=Path, help="pulse-height calibration for threshold trials"
    )
    parser.add_argument(
        "--mode",
        choices=("multiple_scatter", "uncollided", "primary_only"),
        default="multiple_scatter",
    )
    parser.add_argument("--policies", nargs="+", choices=POLICIES)
    parser.add_argument(
        "--feedback-fit",
        choices=("direct", "scatter"),
        help="pair two public fits at fixed scattered detector physics",
    )
    parser.add_argument(
        "--cobalt",
        action="store_true",
        help="paired Co-60 runs using the 100 keV pulse threshold in a separate --work folder",
    )
    parser.add_argument(
        "--portable", action="store_true", help="framed sheet, steel cases and loading-bay prior"
    )
    parser.add_argument(
        "--pulse-cut-keV",
        type=int,
        choices=(100, 150),
        help="feedback-only response sensitivity test, normalized above 70 keV",
    )
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--fixture-seed", type=int, help="vary only the count seed in each case")
    parser.add_argument("--conditions", nargs="+")
    parser.add_argument(
        "--incidence",
        choices=("uniform", "up", "east"),
        help="parallel-beam control or upward (+Z) or forward (+X) local axis",
    )
    parser.add_argument("--histories", type=int, default=4096)
    parser.add_argument("--period", type=float)
    args = parser.parse_args()
    if args.incidence and (
        args.pulse_cut_keV is None or args.cobalt or args.portable or args.response
    ):
        parser.error("incidence uses the built-in Cs-137 parallel beam and a pulse cut")
    if args.cobalt:
        if args.response or args.pulse_cut_keV not in (None, 100) or args.portable:
            parser.error("the Co-60 comparison uses the fixed laboratory response above 100 keV")
        args.pulse_cut_keV = 100
    if args.response and args.pulse_cut_keV is None:
        parser.error("--response requires --pulse-cut-keV")
    cfg = yaml.safe_load(CONFIG.read_text())
    if args.fixture_seed is not None:
        if args.fixture_seed < 0:
            parser.error("fixture seed must be nonnegative")
        for case in cfg["conditions"]:
            case["fixture_seed"] = args.fixture_seed
    period = args.period or cfg["acquisition_period_s"]
    work = args.work.resolve()
    series = args.mode
    if args.feedback_fit:
        if (
            args.mode != "multiple_scatter"
            or args.portable
            or args.pulse_cut_keV is not None
            or args.policies not in (None, ["count_feedback"])
        ):
            parser.error("the paired fits use scattered benchmark counts and count feedback")
        args.policies = ["count_feedback"]
        series = f"{args.feedback_fit}_fit"
        for case in cfg["conditions"]:
            case["feedback_fit"] = args.feedback_fit
    if args.portable:
        if args.pulse_cut_keV is not None or args.policies not in (None, ["count_feedback"]):
            parser.error("the portable comparison uses count feedback and the benchmark detector")
        args.policies = ["count_feedback"]
    if args.pulse_cut_keV is not None:
        from pulse_thresholds import DEFAULT_RESPONSE, cobalt_spectrum, trial_runtime

        modes = ("uncollided", "multiple_scatter") if args.cobalt else ("multiple_scatter",)
        if args.mode not in modes or args.policies not in (None, ["count_feedback"]):
            parser.error("pulse runs require count feedback with a supported transport model")
        args.policies = ["count_feedback"]
        if not args.cobalt:
            series = f"pulse_{args.pulse_cut_keV}"
        spectrum = cobalt_spectrum() if args.cobalt else None
        (runtime_path,) = {ROOT / case["runtime_config"] for case in cfg["conditions"]}
        response = args.response or DEFAULT_RESPONSE
        template = json.loads(runtime_path.read_text())
        if args.incidence:
            from incidence import live_profile

            series = f"{args.incidence}_{args.pulse_cut_keV}"
            if (work / f"{series}.json").exists() and not (work / series / "parallel.npz").exists():
                raise ValueError("missing angular profile for existing trials")
            runtime = live_profile(template, work / series, args.incidence, args.pulse_cut_keV)
            response = DEFAULT_RESPONSE.with_name("array_response.npz")
        else:
            runtime = trial_runtime(
                template,
                args.pulse_cut_keV,
                spectrum=spectrum,
                profile=response,
            )
        runtime_path = work / series / "runtime.json"
        runtime_path.parent.mkdir(parents=True, exist_ok=True)
        if runtime_path.exists():
            stored = json.loads(runtime_path.read_text())
            from pulse_thresholds import check_counter

            if not args.incidence:
                check_counter(
                    stored["detectors"]["gamma-counter"], runtime["detectors"]["gamma-counter"]
                )
                stored["detectors"]["gamma-counter"] = runtime["detectors"]["gamma-counter"]
            if stored != runtime:
                raise ValueError("pulse response differs from existing trials in this folder")
        else:
            runtime_path.write_text(json.dumps(runtime, allow_nan=False))
        for case in cfg["conditions"]:
            case["runtime_config"] = str(runtime_path)
            if args.incidence:
                case["incidence"] = args.incidence
            if spectrum:
                case["source_spectrum"] = spectrum
    folder = work / series
    folder.mkdir(parents=True, exist_ok=True)
    path = work / f"{series}.json"
    rows = json.loads(path.read_text()) if path.is_file() else []
    seen = {r["case"] for r in rows}
    configured = {case["id"]: case for case in cfg["conditions"]}
    if len(seen) != len(rows):
        raise ValueError("duplicate attempts in existing series")
    for row in rows:
        expected_key = f"{row['condition']}-{row['policy']}-{row['seed']:05d}"
        if (
            row["case"] != expected_key
            or row["policy"] not in POLICIES
            or row["condition"] not in configured
        ):
            raise ValueError("invalid saved case identity")
        settings = conditions(
            configured[row["condition"]], period, args.histories, args.mode, args.portable
        )
        if row.get("settings") != settings and (
            "settings" in row or args.portable or not row["success"]
        ):
            raise ValueError("saved case uses a different fixture or acquisition protocol")
        if row.get("portable", False) != args.portable:
            raise ValueError("use separate work directories for different load geometries")
        if row["success"] and row["transport"].get("public_transport") != (
            "uncollided" if args.feedback_fit == "direct" else None
        ):
            raise ValueError("saved estimator uses a different transport model")
        if row["mode"] != args.mode or row.get("pulse_cut_keV") != args.pulse_cut_keV:
            raise ValueError("inconsistent mode or pulse range")
        if row["success"] and (
            row.get("work_time_capped", True)
            or row["sample_interval_s"] != period
            or (args.mode == "multiple_scatter" and row["transport"]["histories"] != args.histories)
        ):
            raise ValueError("do not mix numerical budgets in a campaign")
    for seed in args.seeds or cfg["seeds"]:
        for case in cfg["conditions"]:
            if args.conditions and case["id"] not in args.conditions:
                continue
            for policy in args.policies or POLICIES:
                if f"{case['id']}-{policy}-{seed:05d}" in seen:
                    continue
                row = run(
                    folder,
                    args.engine.absolute(),
                    case,
                    seed,
                    policy,
                    args.mode,
                    cfg,
                    period,
                    args.histories,
                    portable=args.portable,
                )
                if args.pulse_cut_keV is not None:
                    row["pulse_cut_keV"] = args.pulse_cut_keV
                    row["response_file"] = response.name
                seen.add(row["case"])
                rows.append(row)
                scratch = path.with_suffix(".tmp")
                scratch.write_text(json.dumps(rows, allow_nan=False, separators=(",", ":")) + "\n")
                os.replace(scratch, path)
                print(
                    row["case"],
                    row["success"],
                    row["wall_s"],
                    row.get("error", "")[:180],
                    flush=True,
                )
                if not row["success"] and not row.get("completed"):
                    # An initialization fault needs investigation before further launches.
                    return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
