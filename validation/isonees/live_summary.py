"""Summarize the live, paired count policies without invoking Isaac Sim.

The 20 s observations concern three locations. Counts are recorded
by the live policy, while the 18-station expected rates are evaluator data.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from paired_endpoints import SCENARIOS, R, W
from scipy.stats import poisson

from radcounter.core.estimation.poisson_rate_comparison import (
    simultaneous_count_ratio_limits as limits,
)

HERE = Path(__file__).resolve().parent
POLICIES = ("count_feedback", "open_loop")
SEEDS = (317, 421, 557)
MODE = {"scatter": "multiple_scatter", "direct": "uncollided", "primary": "primary_only"}


def shield_probability(source_cps):
    """Probability of selecting the shield after the common first treatment.

    Hold the two endpoint rates fixed. A positive baseline and a ratio ≤4/5
    trigger the action. The discarded Poisson tail contributes at most 1e-12.
    This analysis never enters the controller.
    """
    # With F = u / [1 + tau (u+B)], the gross rate is (F+B)/(1+tau B).
    initial, first = 20 * (source_cps[:2, R] + 2) / (1 + 2e-6)
    counts = np.arange(1, int(poisson.isf(1e-12, initial)) + 1)
    return float(poisson.pmf(counts, initial) @ poisson.cdf((4 * counts) // 5, first))


def sweep(filename, slot):
    """Compare the same stroke before and after contact-control changes."""
    x = json.loads(filename.read_text())
    if x["policy"] not in POLICIES or x["photon_transport"] not in MODE.values():
        raise ValueError("unexpected commissioning scenario")
    operation = x["operations"][slot - 1]
    if operation["action"]["action_type"] != "decontaminate":
        raise ValueError(f"no treatment in slot {slot}")
    first = operation["result"]
    details = first["public_details"]
    motion = details["motion_audit"]
    telemetry = x["time_resolved_acquisition"]["execution_telemetry"]
    phase = [
        r
        for r in telemetry
        if first["started_sim_s"] <= r["timestamp_sim_s"] <= first["completed_sim_s"]
    ]
    (tool,) = (p for p in phase[0]["poses_world"] if p.endswith("/ContactPad"))
    pad = np.array([r["poses_world"][tool] for r in phase])
    times = np.array([r["timestamp_sim_s"] for r in phase])
    dwell = np.array([bool(r["contact_dwell_increment_s"]) for r in phase])
    x_gap_mm = (14.39 - pad[:, 0, 3]) * 1e3
    # Last half of the active raster, independent of the times of successful
    # hits. Ignore approach and withdrawal, using the visible wall's envelope.
    scan = (np.abs(x_gap_mm) < 30) & (pad[:, 0, 2] > 0.98)
    later = scan & (times >= np.median(times[scan])) if scan.any() else scan
    speed = np.linalg.norm(np.diff(pad[:, :3, 3], axis=0), axis=1) / np.diff(times)
    loaded = np.flatnonzero(dwell)
    interval = slice(loaded[0], loaded[-1] + 1) if loaded.size else slice(0, 0)
    return {
        "case": filename.parent.name,
        "slot": slot,
        "seed": x["seed"],
        "mode": x["photon_transport"],
        "transport_seed": x["photon_buildup"].get("seed"),
        "histories": x["photon_buildup"].get("histories", 0),
        "initial_R": x["policy_comparison"]["initial_observation"]["counts"],
        "action_status": first["status"],
        "duration_s": first["completed_sim_s"] - first["started_sim_s"],
        "accepted_contacts": motion["accepted_contacts"],
        "loaded_ticks": motion["loaded_pad_ticks"],
        "relief_moves": motion["pad_relief_moves"],
        "reengagements": motion.get("pad_reengagements", 0),
        "peak_load_n": motion["peak_pad_normal_force_n"],
        "peak_compression_m": motion["peak_pad_compression_m"],
        "retreated": motion["retreat_succeeded"],
        "treated_faces": len(motion["treated_triangle_indices"]),
        "coverage": motion["coverage_fraction"],
        "removed_bq": motion["removed_activity_bq"],
        "imbalance_bq": motion["activity_balance_error_bq"],
        "last_dwell_before_end_s": times[-1] - times[dwell][-1] if dwell.any() else None,
        "late_contact_ticks": int(np.sum(later & dwell)),
        "late_scan_ticks": int(later.sum()),
        "late_median_signed_gap_mm": np.median(x_gap_mm[later]) if later.any() else None,
        "max_dwell_speed_m_s": max(speed[dwell[1:]], default=None),
        "max_pad_axis_error_deg": np.degrees(np.arccos(np.clip(pad[interval, 0, 2].min(), -1, 1)))
        if loaded.size
        else None,
        "withdrawal_gap_mm": x_gap_mm[-1],
        "reason": motion.get("failure_reason"),
        "completed_operations": sum(o["result"]["status"] == "completed" for o in x["operations"]),
        "work_s": sum(
            o["result"]["public_details"]["execution_duration_s"] for o in x["operations"]
        ),
        "passed": x["success"],
        "work_time_capped": x["policy_comparison"].get("work_time_capped", True),
        "last_surface_bq": x["decontamination_inventory"]["final"]["surface_activity_bq"],
        "last_waste_bq": x["decontamination_inventory"]["final"]["waste_activity_bq"],
    }


def outcome(row):
    meta = {k: row[k] for k in ("case", "policy", "condition", "seed", "mode", "success", "wall_s")}
    if not row["success"]:
        return {**meta, "error": row["error"]}
    fixed = row["policy"] == "open_loop"
    if row.get("work_time_capped") is not False:
        raise ValueError("archived work limits cannot enter the action-matched live panel")
    ops = row["decisions"]
    counts = row["windows"]
    rates = np.array(row["source_cps"])
    if (
        rates.shape != (4, 18)
        or len(ops) != 3
        or len(counts) != 4
        or not np.isfinite(rates).all()
        or rates.min() < 0
        or not all(row["invariants"].values())
    ):
        raise ValueError("incomplete policy or station measurements")
    if row["mode"] == "multiple_scatter":
        info, stats = row["transport"], row["statistics"]
        if (
            info["mode"] != row["mode"]
            or info["histories"] != 4096
            or info["seed"] != 96487
            or stats["scatter_histories"] <= 0
            or stats["scatter_scored_probes"] <= 0
        ):
            raise ValueError("unexpected live scattering budget")
    if row["mode"] == "uncollided":
        info, stats = row["transport"], row["statistics"]
        if (
            info["mode"] != "uncollided"
            or info["probe_radius_m"] != 0.038
            or stats["scatter_histories"]
            or stats["scatter_collisions"]
            or stats["scatter_scored_probes"] <= 0
        ):
            raise ValueError("unexpected matched uncollided transport")
    times = np.array([w["start_s"] for w in counts])
    duration = [w.get("duration_s", 20.0) for w in counts]
    np.testing.assert_allclose(duration, 20.0, rtol=0, atol=1e-6)
    np.testing.assert_allclose(np.array([w["end_s"] for w in counts]) - times, 20.0, atol=1e-6)
    actions = []
    for j, action in enumerate(ops):
        if (
            action["started_s"] < counts[j]["end_s"] - 1e-6
            or action["completed_s"] > times[j + 1] + 1e-6
        ):
            raise ValueError("action and measurement overlap")
        if action["action"] == "decontaminate":
            if not (
                action["contacts"] > 0
                and action["loaded_ticks"] > 0
                and action["removed_bq"] > 0
                and action["coverage"] >= 0.35
                and action["withdrawn"]
            ):
                raise ValueError("missing contact, coverage or withdrawal evidence")
            actions.append("D")
        elif action["action"] in ("place_shield", "move_shield"):
            actions.append("S")
        else:
            raise ValueError("unknown policy action")
    if fixed and actions != ["D", "S", "D"]:
        raise ValueError("wrong comparator")
    if not fixed:
        # Reconstruct the three choices from the public work-area counts alone.
        for j, letter in enumerate(actions):
            shield = (
                j > 0
                and counts[0]["R"] > 0
                and (counts[j]["R"] / duration[j]) / (counts[0]["R"] / duration[0]) <= 0.8
                and "S" not in actions[:j]
            )
            if letter != ("S" if shield else "D"):
                raise ValueError("choice disagrees with work-area observations")
    inventory = row["inventory"]
    removed = (
        inventory["initial"]["surface_activity_bq"] - inventory["final"]["surface_activity_bq"]
    )
    waste = inventory["final"]["waste_activity_bq"] - inventory["initial"]["waste_activity_bq"]
    total = sum(op["removed_bq"] for op in ops if op["action"] == "decontaminate")
    np.testing.assert_allclose([removed, waste], total, rtol=0, atol=1e-5)
    treated = [op for op in ops if op["action"] == "decontaminate"]
    shield = next((op for op in ops if op["action"] != "decontaminate"), {})
    metrics = dict(
        actions="".join(actions),
        sampled_windows=row["acquisition_windows"],
        max_gap_s=row["largest_gap_s"],
        transfer_MBq=waste / 1e6,
        balance_error_bq=abs(removed - waste),
        min_coverage=min(t["coverage"] for t in treated),
        min_loaded_ticks=min(t["loaded_ticks"] for t in treated),
        peak_load_n=max(t["peak_load_n"] for t in treated),
        work_s=row["metrics"]["physical_action_duration_s"],
        first_R_ratio=(
            counts[1]["R"] * duration[0] / (counts[0]["R"] * duration[1])
            if counts[0]["R"]
            else np.nan
        ),
        first_shield_probability=shield_probability(rates),
        shield_target=shield.get("nominal_position_m"),
        shield_final=shield.get("placed_position_m"),
        shield_error_m=shield.get("target_error_m"),
        P_initial_source_cps=rates[0, 0],
        P_final_source_cps=rates[3, 0],
        mean_change_cps=(rates[3] - rates[0]).mean(),
        mean_change_pct=100 * (rates[3].mean() / rates[0].mean() - 1),
    )
    if audit := row.get("arm"):
        if audit["joints"] != [f"panda_joint{i}" for i in range(1, 8)]:
            raise ValueError("unexpected arm joint order")
        lo, hi, slow, shigh, v, peak = (
            np.array(audit[k])
            for k in (
                "lower_rad",
                "upper_rad",
                "min_rad",
                "max_rad",
                "velocity_limits_rad_s",
                "peak_measured_speed_rad_s",
            )
        )
        if (
            any(x.shape != (7,) or not np.isfinite(x).all() for x in (lo, hi, slow, shigh, v, peak))
            or (hi <= lo).any()
            or (v <= 0).any()
        ):
            raise ValueError("incomplete arm evidence")
        metrics.update(
            joint6_max_rad=shigh[5],
            max_position_excess_rad=max(0.0, (lo - slow).max(), (shigh - hi).max()),
            peak_speed_ratio=(peak / v).max(),
        )
    for name, station in (("R", R), ("W", W), ("P", 0)):
        if name == "P":
            observed = [
                w["counts_by_detector"]["/World/DetectorStations/Protected"] for w in counts
            ]
        else:
            observed = [w[name] for w in counts]
        first, last = observed[0], observed[-1]
        metrics[name + "0"], metrics[name + "1"] = first, last
        metrics[name + "_after_first_action"] = observed[1]
        metrics[name + "_after_second_action"] = observed[2]
        metrics[name + "_counts_delta"] = last - first
        metrics[name + "_source_delta"] = rates[-1, station] - rates[0, station]
        metrics[name + "_lower"], metrics[name + "_upper"] = limits(first, last)
    metrics["observed_target"] = counts[0]["R"] > 0 and counts[-1]["R"] / duration[-1] <= 0.8 * (
        counts[0]["R"] / duration[0]
    )
    metrics["expected_target"] = rates[3, R] + 2 <= 0.8 * (rates[0, R] + 2)
    # The common first treatment precedes any adaptive choice. Compare only
    # the two public templates, using the private ledger here after execution.
    if fit := ops[0].get("public_fit"):
        expected = ("/World/DeconWorkSurface", "/World/DecontaminationWaste")
        inferred = dict(zip(fit["sources"], fit["activity_bq"], strict=True))
        sites = set(expected)
        if row.get("portable"):
            sites.add("/Candidates/LoadingBay")
            metrics["bay_error_MBq"] = abs(inferred["/Candidates/LoadingBay"] / 1e6 - 50.0)
        if set(inferred) != sites or len(fit["detectors"]) != 6:
            raise ValueError("unexpected public basis or detector count")
        wall, store = [inferred[k] for k in expected]
        loss = ops[0]["removed_bq"]
        true_wall = inventory["initial"]["surface_activity_bq"] - loss
        true_store = inventory["initial"]["waste_activity_bq"] + loss
        metrics["wall_error_MBq"] = abs(wall - true_wall) / 1e6
        metrics["store_error_MBq"] = abs(store - true_store) / 1e6
        metrics["same_dominant_source"] = (wall > store) == (true_wall > true_store)
    if metrics["observed_target"] != row["metrics"]["task_target_reached"]:
        raise ValueError("reported threshold disagrees with the counts")
    return {**meta, **metrics}


def panel(
    path, mode, partial=False, pulse_cut=None, *, portable=False, cobalt=False, feedback_fit=None
):
    spectrum = None
    if cobalt:
        from pulse_thresholds import cobalt_spectrum

        spectrum = cobalt_spectrum()
        pulse_cut = 100
    rows = json.loads(path.read_text())
    policies = (
        ("count_feedback",) if portable or pulse_cut is not None or feedback_fit else POLICIES
    )
    planned = {f"{c}-{p}-{s:05d}" for c, p, s in itertools.product(SCENARIOS, policies, SEEDS)}
    keys = {r["case"] for r in rows}
    if (
        len(keys) != len(rows)
        or not keys <= planned
        or (not partial and keys != planned)
        or any(
            r["mode"] != mode
            or r.get("settings", {}).get("feedback_fit") != feedback_fit
            or (
                r["success"]
                and r["transport"].get("public_transport")
                != ("uncollided" if feedback_fit == "direct" else None)
            )
            or r.get("settings", {}).get("source_spectrum") != spectrum
            or r.get("portable", False) != portable
            or r.get("pulse_cut_keV") != pulse_cut
            or r["case"] != f"{r['condition']}-{r['policy']}-{r['seed']:05d}"
            for r in rows
        )
    ):
        raise ValueError("missing or mismatched trials")
    return pd.DataFrame([outcome(row) for row in rows])


def compare_fits(directory, partial=False):
    """Check the shared measurements up to the first possible placement."""
    paths = [directory / f"live_{label}.json" for label in ("direct_fit", "scatter_fit")]
    a, b = (
        panel(path, "multiple_scatter", partial, feedback_fit=label)
        for label, path in zip(("direct", "scatter"), paths, strict=True)
    )
    mixed, original = (
        {r["case"]: r for r in json.loads(path.read_bytes()) if r["policy"] == "count_feedback"}
        for path in paths
    )
    checked = 0
    for key, x in mixed.items():
        if partial and key not in original:
            continue
        y = original[key]
        if not x["success"] or not y["success"]:
            print("Incomplete", key)
            continue
        # A threshold miss can delay placement. Compare all observations up
        # to the actual branch, never the counts produced after it.
        a_order = [r["action"] for r in x["decisions"]]
        b_order = [r["action"] for r in y["decisions"]]
        if a_order != b_order or not a_order or a_order[0] != "decontaminate":
            raise ValueError(f"different action schedule before placement in {key}")
        windows = 1 + (a_order.index("place_shield") if "place_shield" in a_order else len(a_order))
        for i in range(windows):
            m, n = x["windows"][i], y["windows"][i]
            if (
                len(m["counts_by_detector"]) != 6
                or m["counts_by_detector"] != n["counts_by_detector"]
                or set(m["pulses"]) != set(m["counts_by_detector"])
                or m["pulses"] != n["pulses"]
            ):
                raise ValueError(f"different steering counts in {key} at observation {i}")
            np.testing.assert_allclose(
                [m["start_s"], m["end_s"]], [n["start_s"], n["end_s"]], atol=1e-6, rtol=0
            )
            for path, pulses in m["pulses"].items():
                if len(pulses) != 4 or sum(pulses) != m["counts_by_detector"][path]:
                    raise ValueError(f"inconsistent pulse counts in {key} for {path}")
            fits = [
                run["initial_fit"] if not i else run["decisions"][i - 1]["public_fit"]
                for run in (x, y)
            ]
            for field in (
                "detectors",
                "sources",
                "background_rate_cps",
                "dead_time_s",
                "duration_s",
            ):
                np.testing.assert_array_equal(fits[0][field], fits[1][field], err_msg=field)
            for fit in fits:
                if fit["response_integration"] != "piecewise_linear_rate":
                    raise ValueError("both fits must integrate the live exposure")
                if set(fit["detectors"]) != set(m["counts_by_detector"]):
                    raise ValueError("unexpected fitted stations")
                np.testing.assert_array_equal(
                    fit["counts"], [m["counts_by_detector"][p] for p in fit["detectors"]]
                )
        np.testing.assert_allclose(
            x["source_cps"][:windows], y["source_cps"][:windows], rtol=0, atol=1e-6
        )
        np.testing.assert_allclose(
            x["decisions"][0]["removed_bq"], y["decisions"][0]["removed_bq"], rtol=0, atol=1e-5
        )
        checked += windows * 6
    print("Common steering counts and pulse bins before placement", checked, checked * 4)
    a, b = a[a.case.isin(b.case)], b[b.case.isin(a.case)]
    paired(a, b)
    for label, d in (("direct response", a), ("scattering response", b)):
        t = d.loc[d.success]
        if not t.empty:
            print(label, len(t), "runs. Correct ranking", t.same_dominant_source.sum())
            print("Wall, store MAE", t[["wall_error_MBq", "store_error_MBq"]].mean().to_list())


def counting_trials(directory):
    """Fixed removal seed, six predeclared new detector seeds, both photon models."""
    rows = []
    for name in ("direct", "scatter"):
        records = json.loads((directory / f"live_{name}.json").read_bytes())
        expected = {f"low_efficiency-count_feedback-{k:05d}" for k in range(1001, 1007)}
        if len(records) != 6 or {r["case"] for r in records} != expected:
            raise ValueError("count study needs all six attempts per model")
        for r in records:
            if (
                r["mode"] != MODE[name]
                or r["settings"]["fixture_seed"] != 317
                or r["case"] != f"low_efficiency-count_feedback-{r['seed']:05d}"
            ):
                raise ValueError("unexpected condition in counting study")
            result = outcome(r)
            if r["success"]:
                result["removed_first_Bq"] = r["decisions"][0]["removed_bq"]
                result["R_expected_ratio"] = (r["source_cps"][1][R] + 2) / (
                    r["source_cps"][0][R] + 2
                )
            rows.append(result)
    t = pd.DataFrame(rows)
    print("Counting extension", t.groupby("mode").success.agg(["sum", "size"]))
    done = t[t.success]
    print(pd.crosstab(done["mode"], done["actions"]))
    print(
        done.groupby("mode")[
            [
                "removed_first_Bq",
                "R_expected_ratio",
                "first_shield_probability",
            ]
        ]
        .agg(["min", "max"])
        .round(5)
        .to_string()
    )
    print(
        done[
            [
                "mode",
                "seed",
                "R0",
                "R_after_first_action",
                "actions",
                "transfer_MBq",
                "R1",
                "W1",
                "mean_change_cps",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    pairs = done.pivot(index="seed", columns="mode", values="actions").dropna()
    print("Different action orders", int(pairs.nunique(axis=1).gt(1).sum()), "of", len(pairs))
    t.drop(columns=["shield_target", "shield_final"], errors="ignore").to_csv(
        directory / "counting_trials.csv", index=False, float_format="%.10g"
    )


def write_trials(directory, output):
    """One row per planned execution, retaining failures and shared case identifiers."""
    groups = []
    for folder, labels in (
        (
            "",
            ("primary", "direct", "scatter", "pulse_100", "pulse_150", "direct_fit", "scatter_fit"),
        ),
        ("portable", ("direct", "scatter")),
        ("cobalt", ("direct", "scatter")),
    ):
        for label in labels:
            cut = int(label.split("_")[1]) if label.startswith("pulse_") else None
            data = panel(
                directory / folder / f"live_{label}.json",
                MODE.get(label, "multiple_scatter"),
                pulse_cut=cut,
                portable=folder == "portable",
                cobalt=folder == "cobalt",
                feedback_fit=label.split("_")[0] if label.endswith("_fit") else None,
            )
            data.insert(0, "panel", (folder + "_" if folder else "") + label)
            data.insert(1, "source", "Co-60" if folder == "cobalt" else "Cs-137")
            data.insert(2, "shield_mm", 0.4 if folder == "portable" else 50.0)
            data.insert(3, "pulse_cut_keV", 100 if folder == "cobalt" else cut)
            groups.append(data)
    data = pd.concat(groups, ignore_index=True)
    for col in ("shield_target", "shield_final"):
        if col in data:
            poses = data.pop(col)
            for i, axis in enumerate("xyz"):
                data[f"{col}_{axis}_m"] = [p[i] if isinstance(p, list) else None for p in poses]
    data.to_csv(output, index=False, float_format="%.10g")
    print(data.groupby(["panel", "policy"], sort=False).success.agg(["sum", "size"]))
    print("Completed", int(data.success.sum()), "of", len(data), "attempts")


def report(path, mode, partial=False, pulse_cut=None, *, portable=False, cobalt=False):
    table = panel(path, mode, partial, pulse_cut, portable=portable, cobalt=cobalt)
    done = table[table.success]
    print(path.stem, "completed / attempted", len(done), len(table))
    for key in table.loc[~table.success, "case"]:
        print("Failure", key)
    if done.empty:
        return table
    for policy, d in done.groupby("policy"):
        print(
            policy,
            "sequences",
            d.actions.value_counts().to_dict(),
            "observed / expected passes",
            int(d.observed_target.astype(int).sum()),
            int(d.expected_target.astype(int).sum()),
        )
        print(
            "Per-run simultaneous 95% bounds below 0.8 at R / above 1 at W / above 1 at P",
            int((d.R_upper < 0.8).sum()),
            int((d.W_lower > 1).sum()),
            int((d.P_lower > 1).sum()),
        )
    names = [
        "transfer_MBq",
        "min_coverage",
        "min_loaded_ticks",
        "peak_load_n",
        "max_gap_s",
        "R_counts_delta",
        "W_counts_delta",
        "R_source_delta",
        "W_source_delta",
        "mean_change_cps",
        "mean_change_pct",
        "work_s",
        "wall_s",
    ]
    if "joint6_max_rad" in done:
        names.extend(["joint6_max_rad", "max_position_excess_rad", "peak_speed_ratio"])
    print(done[names].agg(["min", "median", "max"]).T.round(5).to_string())
    print("Max imbalance Bq", done.balance_error_bq.max())
    print("Above the former 300 s work allowance", int((done.work_s > 300.0).sum()))
    if "wall_error_MBq" in done:
        # Repeated first actions have the same random stream in the two policies.
        common = done.drop_duplicates(["condition", "seed"])
        print("After first treatment, one fit per condition and seed, mean absolute MBq error")
        print(
            common.groupby("condition")[
                ["wall_error_MBq", "store_error_MBq", "same_dominant_source"]
            ]
            .mean()
            .round(4)
            .to_string()
        )
        print(
            "Same dominant public source",
            int(common.same_dominant_source.astype(int).sum()),
            "of",
            len(common),
        )
    print("Nominal feedback")
    print(
        done.loc[
            done["case"] == "nominal-count_feedback-00317",
            ["actions", "R0", "R1", "W0", "W1", "transfer_MBq", "mean_change_cps"],
        ]
        .round(4)
        .to_string(index=False)
    )
    return table


def paired(a, b):
    pair = a.merge(
        b,
        on=["case", "condition", "policy", "seed"],
        suffixes=("_a", "_b"),
        validate="one_to_one",
    )
    ok = pair[pair.success_a & pair.success_b]
    if ok.empty:
        return
    print(
        "Paired completions",
        len(ok),
        "different operation types",
        sum(ok.actions_a != ok.actions_b),
        "spatial mean positive to negative / negative to positive",
        sum((ok.mean_change_cps_a > 0) & (ok.mean_change_cps_b < 0)),
        sum((ok.mean_change_cps_a < 0) & (ok.mean_change_cps_b > 0)),
    )
    print(pd.crosstab(ok.actions_a, ok.actions_b))
    for column in ("shield_target", "shield_final"):
        placements = ok.dropna(subset=[column + "_a", column + "_b"])
        if not placements.empty:
            distance = np.linalg.norm(
                np.stack(placements[column + "_a"]) - np.stack(placements[column + "_b"]), axis=1
            )
            print(
                column,
                "paired placements",
                len(distance),
                "over 1 cm",
                sum(distance > 0.01),
                "max distance m",
                round(distance.max(), 4),
            )
    feedback = ok[ok.policy == "count_feedback"]
    if not feedback.empty:
        # Before feedback, both trajectories execute the same initial
        # treatment. Vary only the decision cutoff on those public readings.
        ratios = feedback[["first_R_ratio_a", "first_R_ratio_b"]].dropna()
        between = ratios.clip(upper=1).max(axis=1) - ratios.clip(upper=1).min(axis=1)
        print(
            "First R ratios, paired feedback cases",
            len(ratios),
            "different second action at 0.80",
            int(((ratios.first_R_ratio_a <= 0.8) != (ratios.first_R_ratio_b <= 0.8)).sum()),
            "median interval width for a different choice over cutoffs in [0,1]",
            round(between.median(), 4),
        )
        print("P(shield next) after common first treatment, conditional Poisson model")
        print(
            feedback.groupby("condition")[
                ["first_shield_probability_a", "first_shield_probability_b"]
            ]
            .mean()
            .round(4)
            .to_string()
        )
    print(
        "Δ transfer MBq",
        (ok.transfer_MBq_b - ok.transfer_MBq_a).agg(["min", "median", "max"]),
    )
    print(
        "Treatment ratio pass count, same cases",
        ok.observed_target_a.astype(int).sum(),
        ok.observed_target_b.astype(int).sum(),
    )


def counting_noise(panel):
    """Compare transport noise with the conditional variance of two gross counts.

    Keep the same transport seed on both sides. For independent 20 s counts
    at fixed rates, Var(Y1 - 0.8 Y0) is E[Y1] + 0.64 E[Y0]. This comparison
    does not sample detector noise or run the policy on hypothetical inputs.
    """
    x = np.asarray(panel)
    if (
        x.ndim != 3
        or x.shape[1:] != (2, 18)
        or len(x) < 2
        or not np.isfinite(x).all()
        or x.min() < 0
    ):
        raise ValueError("expected paired station rates across transport streams")
    n0, n1 = (20 * (x[:, :, R] + 2) / (1 + 2e-6)).T
    margin = n1 - 0.8 * n0
    mc = margin.std(ddof=1)
    poisson_sd = np.sqrt(np.mean(n1 + 0.8**2 * n0))
    visits = np.array([shield_probability(p) for p in x])
    return {
        "stream_margin_mean_counts": margin.mean(),
        "stream_margin_sd_counts": mc,
        "poisson_margin_sd_counts": poisson_sd,
        "stream_to_poisson_sd": mc / poisson_sd,
        "streams_ratio_le_80pct": int(np.sum(margin <= 0)),
        "stream_mean_p_shield": visits.mean(),
        "stream_sd_p_shield": visits.std(ddof=1),
    }


def first_choice(folder, output=None):
    """Assess the first decision on its own pre-choice states.

    All outputs are computed after execution. A Geant4 forecast indicates how
    count noise and reference uncertainty would affect the switch. It does
    not replace any actions in the record.
    """
    from live_reference import (
        EDGES,
        EVENTS,
        HISTORIES,
        ONLINE_HISTORIES,
        SENSITIVITY_SEEDS,
        compare_inputs,
        read,
        reference_seeds,
        states_for,
    )
    from live_reference import (
        SEEDS as TRANSPORT_SEEDS,
    )
    from scatter_summary import interval

    with np.load(folder / "decision_states.npz", allow_pickle=False) as f:
        data = dict(f)
    _, states, ix = states_for(data)
    labels = [f"{p}-{data['key'][i]}" for p, i in states]
    compare_inputs(data, folder / "decision_solver.npz", folder / "geant4_decision.npz")
    reference = read(folder / "geant4_decision.npz", labels, reference_seeds(data, states), EVENTS)
    native = read(folder / "decision_solver.npz", labels, TRANSPORT_SEEDS, HISTORIES)
    stream_path = folder / "decision_streams.npz"
    compare_inputs(data, stream_path, folder / "geant4_decision.npz")
    streams = read(stream_path, labels, SENSITIVITY_SEEDS, ONLINE_HISTORIES)
    rows = []
    for label, transport, cut in (
        ("direct", 0, None),
        ("scatter", 1, None),
        ("pulse_100", 1, 100),
        ("pulse_150", 1, 150),
    ):
        q = 0 if cut is None else 1 + EDGES.tolist().index(cut)
        trials = json.loads((folder / f"live_{label}.json").read_text())
        feedback = {r["case"]: r for r in trials if r["policy"] == "count_feedback"}
        for i in range(0, len(data["key"]), 2):
            key = data["key"][i]
            if data["key"][i + 1] != key.replace("first-", "placed-", 1):
                raise ValueError("missing post-placement state")
            np.testing.assert_array_equal(data["final"][i], data["final"][i + 1])
            case = key.removeprefix("first-").replace("-open_loop-", "-count_feedback-")
            row = feedback[case]
            if not row["success"]:
                continue
            # The first operation occurs before feedback. Ensure that the
            # retained inventory applies to this trajectory and detector.
            np.testing.assert_allclose(
                row["decisions"][0]["removed_bq"], 20e6 - data["final"][i].sum(), atol=1e-5, rtol=0
            )
            online = np.array(row["source_cps"][:2])
            if label == "scatter":
                np.testing.assert_allclose(online, data["archived"][i], atol=1e-6, rtol=0)
            info = {"case": case, "model": label, "selected": row["decisions"][1]["action"]}
            pair = ix[:, i]
            info.update(counting_noise(streams[:, :, transport, :, q][:, pair]))
            for name, panel in (
                ("online", online[None]),
                ("native", native[:, :, transport, :, q][:, pair]),
                ("g4", reference[:, :, transport, :, q][:, pair]),
            ):
                gross = (panel[:, :, R] + 2) / (1 + 2e-6)
                ratio = gross[:, 1].mean() / gross[:, 0].mean()
                info[f"{name}_R_ratio"] = ratio
                info[f"{name}_p_shield"] = shield_probability(panel.mean(0))
                # Linear margin avoids a t approximation for a ratio.
                if name == "g4":
                    m, h = interval(gross[:, 1] - 0.8 * gross[:, 0])
                    info.update(g4_margin_cps=m, g4_half95_cps=h)
            # Only the fixed-order comparator necessarily places in slot 2.
            # These differences isolate the measured movement of that plate.
            before, after = ix[1, i : i + 2]
            for name, panel in (("native", native), ("g4", reference)):
                d = panel[:, after, transport, :, q] - panel[:, before, transport, :, q]
                mu, h = interval(d)
                for loc, station in (("P", 0), ("R", R), ("W", W)):
                    info[f"{name}_fixed_plate_{loc}_cps"] = mu[station]
                    info[f"{name}_fixed_plate_{loc}_half95"] = h[station]
            rows.append(info)
    results = pd.DataFrame(rows)
    print("First update, pairs", len(data["key"]) // 2, "states", len(labels))
    for lab, t in results.groupby("model"):
        g = t.g4_margin_cps
        offline = t.native_R_ratio <= 0.8
        online = t.online_R_ratio <= 0.8
        print(
            lab,
            "cases",
            len(t),
            "reference below / unresolved / above",
            sum(g + t.g4_half95_cps < 0),
            sum(abs(g) <= t.g4_half95_cps),
            sum(g - t.g4_half95_cps > 0),
            "matched sign online / native",
            sum(online == (g <= 0)),
            sum(offline == (g <= 0)),
        )
        print(
            "SD of expected margin across transport seeds / Poisson SD, median and max",
            np.round([t.stream_to_poisson_sd.median(), t.stream_to_poisson_sd.max()], 4),
            "largest SD of P(shield)",
            round(t.stream_sd_p_shield.max(), 4),
            "ratios both sides of 0.8",
            sum(t.streams_ratio_le_80pct.between(1, len(SENSITIVITY_SEEDS) - 1)),
        )
        print("Fixed order. Plate effect at protected station, mean range and intervals below zero")
        for engine in ("native", "g4"):
            d = t[f"{engine}_fixed_plate_P_cps"]
            h = t[f"{engine}_fixed_plate_P_half95"]
            print(engine, np.round([d.min(), d.max()], 4), sum(d + h < 0))
        print(
            "Sum P(shield) online / native / G4",
            np.round(t[["online_p_shield", "native_p_shield", "g4_p_shield"]].sum().values, 3),
            "observed",
            sum(t.selected == "place_shield"),
            "R ratio MAE online / native",
            np.round(
                [abs(v - t.g4_R_ratio).mean() for v in (t.online_R_ratio, t.native_R_ratio)], 4
            ),
        )
    if output:
        results.to_csv(output, index=False, float_format="%.10g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    parser.add_argument("--partial", action="store_true", help="inspect a running campaign")
    parser.add_argument(
        "--contact",
        nargs="+",
        type=Path,
        help="compare sweeps from raw run files in input order",
    )
    parser.add_argument("--slot", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--models", nargs="+", choices=tuple(MODE), default=tuple(MODE))
    parser.add_argument("--pulses", action="store_true", help="compare the two live pulse cuts")
    parser.add_argument("--portable", action="store_true", help="paired framed-sheet feedback runs")
    parser.add_argument(
        "--cobalt", action="store_true", help="paired Co-60 feedback runs at 100 keV"
    )
    parser.add_argument("--decisions", type=Path, help="write first-action comparison with Geant4")
    parser.add_argument("--trials", type=Path, help="export every panel to a combined CSV")
    parser.add_argument("--counting", action="store_true", help="summarize fixed removal runs")
    parser.add_argument("--compare-fits", action="store_true", help="paired inference control")
    args = parser.parse_args()
    if args.compare_fits:
        compare_fits(args.directory, args.partial)
        raise SystemExit
    if args.counting:
        counting_trials(args.directory)
        raise SystemExit
    if args.trials:
        write_trials(args.directory, args.trials)
        raise SystemExit
    if args.decisions:
        first_choice(args.directory, args.decisions)
        raise SystemExit
    if args.contact:
        print(
            pd.DataFrame([sweep(f, args.slot) for f in args.contact]).to_csv(
                index=False, float_format="%.10g"
            ),
            end="",
        )
        raise SystemExit
    if sum((args.portable, args.pulses, args.cobalt)) > 1:
        parser.error("use one live study per invocation")
    models = ("direct", "scatter") if args.portable or args.cobalt else args.models
    data = {
        name: report(
            args.directory / f"live_{name}.json",
            MODE[name],
            args.partial,
            portable=args.portable,
            cobalt=args.cobalt,
        )
        for name in models
    }
    if "scatter" in data:
        for mode in ("direct", "primary"):
            if mode in data:
                print("Comparing", MODE[mode], "and multiple scatter")
                paired(data[mode], data["scatter"])
    if args.pulses:
        low, high = [
            report(args.directory / f"live_pulse_{cut}.json", "multiple_scatter", args.partial, cut)
            for cut in (100, 150)
        ]
        print("Live feedback, 100 keV and 150 keV")
        paired(low, high)
