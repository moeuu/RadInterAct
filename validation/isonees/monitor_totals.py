"""Compare fixed-counter signals during the two common-observation trajectories.

Time starts at the close of the common post-wipe acquisition. For an
equal horizon the faster run keeps its achieved final field while the
other robot finishes. These are predicted gross counts at fixed monitors.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scatter_summary import HERE

MONITORS = dict(R="RemoteDeconRoom", W="NorthWest", P="Protected")


def extract(path, seed, direct, *, target=None):
    run = json.loads(path.read_bytes())
    clock = run["time_resolved_acquisition"]
    policy = run["policy_comparison"]
    operations = run["operations"]
    if (
        not run["success"]
        or run["seed"] != seed
        or run["policy"] != "count_feedback"
        or run["photon_transport"] != "multiple_scatter"
        or policy["work_time_capped"]
        or run["photon_buildup"].get("public_transport") != ("uncollided" if direct else None)
        or not clock["finished"]
        or clock["integration_rule"] != "piecewise_linear_rate"
    ):
        raise ValueError(f"wrong trajectory for common-observation comparison: {path}")
    if target is None and [o["action"]["action_type"] for o in operations] != [
        "decontaminate",
        "place_shield",
        "decontaminate",
    ]:
        raise ValueError("unexpected action sequence in the paired fit study")
    initial = policy["initial_measurement"]
    post = operations[0]["verification"]
    prior = [
        sorted((r["detector_path"], r["counts"], r["counts_per_bin"]) for r in records)
        for records in (initial, post)
    ]
    if any(len({path for path, _, _ in records}) != 6 or len(records) != 6 for records in prior):
        raise ValueError("missing common steering counts")
    start = post[0]["completed_sim_s"]
    end = operations[-1]["verification"][0]["completed_sim_s"]
    samples = clock["evaluation_rate_samples"]
    t = np.array([r["timestamp_sim_s"] for r in samples])
    if not t[0] < start < end <= t[-1] or not np.all(
        (np.diff(t) > 0) & (np.diff(t) <= 1 / 60 + 1e-6)
    ):
        raise ValueError("steering acquisitions not covered by the physics clock")
    knots = np.r_[start, t[(t > start) & (t < end)], end]
    fields = [knots - start]
    for name in MONITORS.values():
        key = "/World/DetectorStations/" + name
        gross = np.array([sum(r["detectors"][key]["components_cps_per_bin"][0]) for r in samples])
        fields.append(np.interp(knots, t, gross))
    if target is not None:
        prior.extend(target_fixture(run))
        endpoint = target_endpoint(path.parent, run, target)
        return prior, np.column_stack(fields), endpoint
    return prior, np.column_stack(fields)


def target_fixture(run):
    """The target is the only experimental setting that may differ."""
    if (
        run["mode"] != "visible_count_feedback"
        or run["fixture_seed"] != 317
        or run["disturbance_configuration"]
        or run["mobile_screen"]["type"] != "benchmark_plate"
        or Path(run["treatment_model"]).name != "concrete_surface.low_efficiency.synthetic.yaml"
    ):
        raise ValueError("expected the nominal plate and undisturbed low-removal GUI fixture")
    snapshots = run["fixed_evaluation"]["snapshots"]
    return [
        run["photon_buildup"],
        run["mobile_screen"],
        run["body_inertia"],
        run["robot_monitor"]["robots"],
        Path(run["stage"]).name,
        Path(run["runtime_config"]).name,
        snapshots[0]["detector_response_id"],
        snapshots[1]["surface_activity_bq"],
        run["operations"][0]["public_fit"]["activity_bq"],
    ]


def target_endpoint(folder, run, target):
    from live_states import extract as endpoint

    from scripts.run_physical_campaign import comparison_metrics

    comparison_metrics(run, uncapped_work=True, rate_target=target)
    snaps = run["fixed_evaluation"]["snapshots"]
    decisions = run["policy_comparison"]["decisions"]
    order = "".join(d["selected_operation"][0].upper() for d in decisions)
    record = dict(
        case=order,
        seed=1001,
        mode="multiple_scatter",
        policy="count_feedback",
        xyz_m=snaps[0]["positions_world_m"],
        source_cps=[s["source_cps"] for s in snaps],
    )
    (state,) = endpoint(folder, record, run=run)
    return dict(
        order=order,
        target=target,
        ratio_after_first=decisions[1]["observed_total_rate_ratio"],
        **{k: state[k] for k in ("pose", "xyz", "extra", "final")},
    )


def collect_targets(recordings, output):
    runs = [
        extract(directory / "result.json", 1001, False, target=target)
        for directory, target in zip(recordings, (0.75, 0.80), strict=True)
    ]
    if runs[0][0] != runs[1][0]:
        raise ValueError("different fixtures or observations before the decision")
    endpoints = {key: [row[key] for _, _, row in runs] for key in runs[0][2]}
    np.savez_compressed(output, A=runs[0][1], B=runs[1][1], **endpoints)


def target_rows(path):
    with np.load(path) as f:
        np.testing.assert_array_equal(f["target"], [0.75, 0.80])
        rows = compare("low_efficiency-01001", f["A"], f["B"])
        for i, side in enumerate("AB"):
            for row in rows:
                for k in ("target", "order", "ratio_after_first"):
                    row[f"{side}_{k}"] = f[k][i]
        return rows


def collect(study, recordings, output):
    pairs = []
    for label in ("direct_fit", "scatter_fit"):
        rows = json.loads((study / f"{label}.json").read_bytes())
        pairs.append({r["case"]: r["seed"] for r in rows if r["success"]})
        if len(pairs[-1]) != len(rows):
            raise ValueError("unpaired outcome or duplicate case")
    if len(pairs[0]) != 12 or pairs[0] != pairs[1]:
        raise ValueError("expected all twelve matched conditions")
    paths = {
        key: (seed, [study / fit / key / "run.json" for fit in ("direct_fit", "scatter_fit")])
        for key, seed in pairs[0].items()
    }
    paths["portable-00317"] = 317, [d / "result.json" for d in recordings]
    saved = {}
    for case, (seed, files) in paths.items():
        a, saved[f"{case}_A"] = extract(files[0], seed, True)
        b, saved[f"{case}_B"] = extract(files[1], seed, False)
        if a != b:
            raise ValueError(f"different observations before the decision for {case}")
        print("Collected", case, flush=True)
    np.savez_compressed(output, **saved)


def compare(case, a, b):
    for samples in (a, b):
        if (
            samples.ndim != 2
            or samples.shape[1] != 4
            or len(samples) < 2
            or samples[0, 0] != 0
            or not np.all(np.diff(samples[:, 0]) > 0)
            or not np.isfinite(samples).all()
            or samples.min() < 0
        ):
            raise ValueError("expected elapsed time and three nonnegative gross rates")
    np.testing.assert_allclose(a[0, 1:], b[0, 1:], rtol=0, atol=1e-7)
    early, horizon = sorted((a[-1, 0], b[-1, 0]))
    rows = []
    for j, name in enumerate(MONITORS, start=1):
        row = dict(case=case, station=name, earlier_s=early, horizon_s=horizon)
        for label, values in (("A", a), ("B", b)):
            t, rate = values[:, 0], values[:, j]
            counts = np.trapezoid(rate, t)
            cut = t < early
            row[f"{label}_earlier"] = np.trapezoid(
                np.r_[rate[cut], np.interp(early, t, rate)], np.r_[t[cut], early]
            )
            row[f"{label}_end_s"] = t[-1]
            row[f"{label}_end_cps"] = rate[-1]
            row[f"{label}_to_finish"] = counts
            row[f"{label}_common"] = counts + rate[-1] * (horizon - t[-1])
        row["earlier_B_minus_A"] = row["B_earlier"] - row["A_earlier"]
        row["B_minus_A"] = row["B_common"] - row["A_common"]
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    parser.add_argument("--study", type=Path, help="collect from the two full benchmark panels")
    parser.add_argument("--recordings", type=Path, nargs=2, metavar=("A", "B"))
    parser.add_argument(
        "--targets",
        action="store_true",
        help="compare the 0.75 and 0.80 GUI targets at fixed scattering physics, in that order",
    )
    args = parser.parse_args()
    if args.targets:
        if args.study:
            parser.error("use --recordings alone for the two target runs")
        rates = args.directory / "target_rates.npz"
        if args.recordings:
            collect_targets(args.recordings, rates)
        rows = target_rows(rates)
    else:
        if bool(args.study) != bool(args.recordings):
            parser.error("supply both --study and --recordings for collection")
        rates = args.directory / "paired_rates.npz"
        if args.study:
            collect(args.study, args.recordings, rates)
        rows = []
        with np.load(rates) as f:
            cases = {k[:-2] for k in f.files}
            if len(cases) != 13 or set(f.files) != {f"{k}_{side}" for k in cases for side in "AB"}:
                raise ValueError("expected both trajectories for all thirteen pairs")
            for key in f.files:
                if key.endswith("_A"):
                    rows.extend(compare(key[:-2], f[key], f[key[:-1] + "B"]))
    result = pd.DataFrame(rows)
    name = "target_totals.csv" if args.targets else "monitor_totals.csv"
    result.to_csv(args.directory / name, index=False, float_format="%.12g")
    print(result.query("station=='P'").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
