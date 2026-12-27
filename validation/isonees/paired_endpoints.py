"""Reduce archived ISONEES runs. This never starts a simulator or changes an execution."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2] / "artifacts/isonees2027"
SCENARIOS = ("nominal", "low_efficiency", "shield_offset", "hidden_source")
SENSORS = ("/World/DetectorStations/RemoteDeconRoom", "/World/DetectorStations/NorthWest")
R, W, NEIGHBOR = 4, 2, 7  # indices in the fixed 18-pose protocol
STORE = np.array([-4.6, 2.6, 0.02])


def omission_bound(positions, initial, final, transferred):
    """Upper bound on the change in the 18-pose mean if waste activity vanishes.

    The two closest probes see the point through the east opening. Invert
    the total-rate live fraction before subtracting the incident contribution.
    All other source-only rates are monotone in incident source intensity.
    """
    near = [W, NEIGHBOR]
    delta = positions - STORE
    distances2 = np.sum(delta**2, axis=1)
    np.testing.assert_array_equal(np.argsort(distances2)[:2], near)
    at_port = STORE + delta[near] * (0.9 / delta[near, :1])
    if not (
        np.all((at_port[:, 1] > 1.4) & (at_port[:, 1] < 3.8))
        and np.all((at_port[:, 2] > 0) & (at_port[:, 2] < 1.4))
    ):
        raise ValueError("probe ray outside the opening")
    incident = 0.851 * 7.5e-5 * transferred / (4 * np.pi * distances2[near])
    tau, background = 1e-6, 2.0
    raw = final[near] * (1 + tau * background) / (1 - tau * final[near])
    residual = raw - incident
    if np.any(residual < 0):
        raise ValueError("direct waste contribution exceeds incident rate")
    without = residual / (1 + tau * (residual + background))
    return (final - initial).mean() - (final[near] - without).sum() / len(final)


def count_endpoints(run):
    view = run["fixed_evaluation"]
    pre, post = view["snapshots"][0], view["snapshots"][-1]
    pos = np.asarray(pre["positions_world_m"])
    np.testing.assert_array_equal(pos, post["positions_world_m"])
    np.testing.assert_allclose(
        pos[[R, W, NEIGHBOR]], [[11.1, 1.65, 0.8], [-3.2, 2.4, 0.8], [-3, 2, 0.8]]
    )
    initial, final = (np.array(s["source_cps"]) for s in [pre, post])
    if initial.shape != (18,) or final.shape != (18,):
        raise ValueError("expected 18 source rates per phase")
    treatment = pos[:, 0] > 9.5
    storage = pos[:, 0] < 6.0
    if treatment.sum() != 7 or storage.sum() != 11:
        raise ValueError("expected seven treatment-room and eleven storage-room probes")
    change = final - initial
    transferred = run["initial"]["floor_activity_bq"] - run["final"]["floor_activity_bq"]
    recorded = sum(
        op["result"]["public_details"].get("removed_activity_bq", 0.0) for op in run["operations"]
    )
    np.testing.assert_allclose(transferred, recorded, rtol=0, atol=1e-5)
    route = view["task_route"]
    before, after = (np.dot(route[t]["source_cps"], route["dwell_s"]) for t in ("initial", "final"))
    result = {
        "seconds": 20,
        "transferred_MBq": transferred * 1e-6,
        "profile_reduction_pct": 100 * (1 - after / before),
        "mean_change_pct": 100 * (final.mean() / initial.mean() - 1),
        "mean_change_cps": change.mean(),
        "treatment_room_mean_change_cps": change[treatment].mean(),
        "storage_room_mean_change_cps": change[storage].mean(),
        "n_treatment_decrease": int(np.count_nonzero(change[treatment] < 0)),
        "n_storage_increase": int(np.count_nonzero(change[storage] > 0)),
        "without_nearest_two_change_cps": np.delete(change, [W, NEIGHBOR]).mean(),
        "omission_upper_cps": omission_bound(pos, initial, final, transferred),
        "n_increase_over_0.01_cps": int(np.count_nonzero(change > 0.01)),
    }
    for i, (phase, obs) in enumerate(
        [
            (pre, run["policy_comparison"]["initial_measurement"]),
            (post, run["operations"][-1]["verification"]),
        ]
    ):
        for label, path, idx in zip(("R", "W"), SENSORS, (R, W), strict=True):
            (record,) = (v for v in obs if v["detector_path"] == path)
            if record["duration_s"] != 20:
                raise ValueError("unmatched snapshot durations")
            result[f"{label}{i}"] = record["counts"]
            result[f"{label}{i}_cps"] = phase["total_cps"][idx]
    return result


def joint_endpoints(run, scenario):
    samples = run["acquisition"]["evaluation_rate_samples"]
    ops = run["operations"]
    tail = run["final_marginals"]["residual_cell"]
    p_extra = 1 - tail["0.0"]
    result = {
        "seconds": 19,
        "extra_probability": p_extra,
        "brier": (p_extra - int(scenario == "hidden_source")) ** 2,
    }
    for label, path in zip(("R", "W"), SENSORS, strict=True):
        rows = [
            r
            for r in run["acquisition"]["observations"]
            if r["detector_id"] == path and r["complete"]
        ]
        before = [r for r in rows if r["completed_sim_s"] <= ops[0]["started_sim_s"]]
        after = [r for r in rows if r["timestamp_sim_s"] >= ops[-1]["completed_sim_s"]]
        # Partial or mixed windows could straddle a change in the intervention state.
        for i, (segment, sample) in enumerate(
            [(before[:19], samples[0]), (after[-19:], samples[-1])]
        ):
            times = np.array([r["timestamp_sim_s"] for r in segment])
            if len(times) != 19 or any(r["duration_s"] != 1 for r in segment):
                raise ValueError("unmatched joint exposures")
            np.testing.assert_allclose(np.diff(times), 1, atol=1e-6)
            result[f"{label}{i}"] = sum(sum(r["counts_per_bin"]) for r in segment)
            result[f"{label}{i}_cps"] = sum(sample["detectors"][path]["components_cps_per_bin"][0])
    return result


def count_record(path):
    # Stop before the long 60 Hz stream in the archived, indented JSON.
    with path.open("rb") as stream:
        head, boundary, _ = stream.read(1024 * 1024).partition(b'\n  "time_resolved_acquisition":')
    if not boundary:
        raise ValueError(f"expected archived rate-stream boundary in {path}")
    return json.loads(head.rstrip().removesuffix(b",") + b"}")


def nominal_projection():
    """Convert the nominal transfer contrast to the reference projected area."""
    path = (
        ROOT
        / "evaluation-physical-count_feedback-s317"
        / "executions"
        / "nominal-count_feedback-00317"
        / "run.json"
    )
    record = count_record(path)
    before, first, shield, after = record["fixed_evaluation"]["snapshots"]
    np.testing.assert_array_equal(before["positions_world_m"], after["positions_world_m"])
    transferred = record["initial"]["floor_activity_bq"] - record["final"]["floor_activity_bq"]
    np.testing.assert_allclose(transferred, 7192834.03845285, rtol=1e-9)

    def raw(rates):
        s = np.array(rates["source_cps"])
        return s * (1 + 2e-6) / (1 - 1e-6 * s)

    factor = 1e6 * np.pi * 0.038**2 / (0.851 * 7.5e-5 * transferred)
    projection = factor * (raw(after) - raw(before))
    shield_change = np.subtract(shield["source_cps"], first["source_cps"])
    return projection, np.max(np.abs(shield_change))


def count_limits(before, after):
    """Central 95% conditional interval for a ratio of equal-time Poisson rates."""
    if before <= 0 or after < 0:
        raise ValueError("a positive baseline count and nonnegative follow-up are required")
    low, high = binomtest(after, before + after).proportion_ci(0.95, method="exact")
    return low / (1 - low), high / (1 - high)


def paired_endpoints():
    for family, adaptive, seeds in [
        ("physical", "count_feedback", [317, 421, 557]),
        ("joint", "joint", [331, 599]),
    ]:
        for scenario in SCENARIOS:
            for seed in seeds:
                for policy in ("open_loop", adaptive):
                    base = ROOT / f"evaluation-{family}-{policy}-s{seed}"
                    key = f"{scenario}-{policy}-{seed:05d}"
                    attempt = json.loads((base / "attempts" / f"{key}.json").read_text())
                    if attempt["status"] != "success" or attempt["spec"]["attempt_id"] != key:
                        raise ValueError(f"missing or failed primary run {key}")
                    path = base / "executions" / key / "run.json"
                    if family == "physical":
                        run = count_record(path)
                        values = count_endpoints(run)
                    else:
                        with path.open() as stream:
                            run = json.load(stream)
                        values = joint_endpoints(run, scenario)
                    if run["seed"] != seed or not run["success"]:
                        raise ValueError(f"run mismatch {key}")
                    row = {
                        "family": family,
                        "scenario": scenario,
                        "policy": policy,
                        "seed": seed,
                        "actions": "".join(
                            op["action"]["action_type"][0] for op in run["operations"]
                        ),
                    }
                    for suffix in ("", "_cps"):
                        dr = values[f"R1{suffix}"] - values[f"R0{suffix}"]
                        dw = values[f"W1{suffix}"] - values[f"W0{suffix}"]
                        row["crossing" + suffix] = -dr / (dw - dr) if dr * dw < 0 else None
                    if family == "physical" and policy == "open_loop":
                        for site in ("R", "W"):
                            lo, hi = count_limits(values[site + "0"], values[site + "1"])
                            row[site + "_ratio_low"], row[site + "_ratio_high"] = lo, hi
                    if not np.isfinite(list(values.values())).all():
                        raise ValueError(f"non-finite response {key}")
                    del run
                    yield row | values


if __name__ == "__main__":
    records = list(paired_endpoints())
    writer = csv.DictWriter(
        sys.stdout, fieldnames=list(dict.fromkeys(k for r in records for k in r))
    )
    writer.writeheader()
    writer.writerows(records)
