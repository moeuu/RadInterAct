"""Compare the steering windows with time-resolved evaluator spectra.

Only a stored steering count is a controller input. Earlier runs retained
those totals but only the separate one-second process kept its pulse channels.
For those runs, reproduce the draw conditional on the recorded rates and
counting seed. Never use a sum of one-second draws for a controller count.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MOBILE = "/World/MeasurementRobot/chassis_link/Detector"
LABEL = {"primary_only": "primary", "uncollided": "direct", "multiple_scatter": "scatter"}


def recover(run, label, key):
    from radcounter.isaac.runtime.acquisition import detector_rng

    sequence = np.random.default_rng(run["seed"])
    clock = run["time_resolved_acquisition"]
    samples = clock["evaluation_rate_samples"]
    time = np.array([float(s["timestamp_sim_s"]) for s in samples])
    if not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError("expected an increasing physical clock")
    timeline = clock["execution_telemetry"]
    np.testing.assert_array_equal(time, [s["timestamp_sim_s"] for s in timeline])
    controls = [run["policy_comparison"]["initial_measurement"]]
    controls.extend(op["verification"] for op in run["operations"])
    if not clock["finished"] or len(controls) != 4:
        raise ValueError("expected four steering windows")
    for k, records in enumerate(controls):
        seed = int(sequence.integers(0, np.iinfo(np.int64).max))
        start, end = records[0]["started_sim_s"], records[0]["completed_sim_s"]
        first = int(np.argmin(abs(time - start)))
        last = int(np.searchsorted(time, end))
        if abs(time[first] - start) > 1e-8 or last >= len(time):
            raise ValueError("no observation at the physical window boundary")
        measured = {r["detector_path"] for r in records}
        if len(records) != 6 or measured != set(clock["detector_paths"]):
            raise ValueError("inconsistent steering counters")
        frame = slice(first, last + 1)
        dt = np.diff(time[frame])
        stop = np.minimum(time[first + 1:last + 1], end)
        used = stop - time[first:last]
        if len(dt) == 0 or dt.max() > clock["requested_sample_interval_s"] + 1e-6:
            raise ValueError("missing samples during a steering window")
        poses = np.array([s["poses_world"][MOBILE] for s in timeline[frame]])
        travel = np.linalg.norm(poses[:, :3, 3] - poses[-1, :3, 3], axis=-1)
        for record in records:
            path = record["detector_path"]
            np.testing.assert_allclose(
                [record["started_sim_s"], record["completed_sim_s"], record["duration_s"]],
                [start, end, 20], rtol=0, atol=1e-6,
            )
            rate = np.asarray([
                s["detectors"][path]["components_cps_per_bin"][0] for s in samples[frame]
            ])
            if rate.shape != (len(dt) + 1, 4) or not np.isfinite(rate).all() or rate.min() < 0:
                raise ValueError("invalid four-band gross rate")
            # The partial final step must interpolate the rate at the boundary.
            right = rate[:-1] + np.diff(rate, axis=0) / dt[:, None] * used[:, None]
            means = ((rate[:-1] + right) * (0.5 * used[:, None])).sum(0)
            draws = detector_rng(seed, path).poisson(means)
            stored = record.get("counts_per_bin")
            matched = int(draws.sum()) == record["counts"]
            if stored is not None:
                matched = matched and np.array_equal(stored, draws)
                pulses, origin = stored, "stored"
            elif matched:
                pulses, origin = draws, "reconstructed"
            else:
                pulses, origin = [None] * 4, "unresolved"
            delta = rate[-1].sum() * (end - start) - means.sum()
            yield {
                "panel": label,
                "case": key,
                "window": k,
                "detector": path.rsplit("/", 1)[-1],
                "start_s": start,
                "end_s": end,
                "observed": record["counts"],
                "spectrum": origin,
                "matched": matched,
                **{f"pulse_{i}": v for i, v in enumerate(pulses)},
                **{f"expected_{i}": v for i, v in enumerate(means)},
                "terminal_minus_integral": delta,
                "shift_in_poisson_sd": delta / np.sqrt(means.sum()) if means.sum() else np.nan,
                "max_travel_from_end_mm": 1000 * travel.max() if path == MOBILE else 0.0,
            }


def study(folder, series, prefix):
    for name in series:
        rows = json.loads((folder / f"{name}.json").read_bytes())
        for row in rows:
            if not row["success"]:
                print("No complete sequence", row["case"], flush=True)
                continue
            key = row["case"]
            run = json.loads((folder / name / key / "run.json").read_bytes())
            if not (
                run["success"] and run["policy"] == row["policy"] and run["seed"] == row["seed"]
                and run["photon_transport"] == row["mode"]
            ):
                raise ValueError("steering data do not match the trial")
            yield from recover(run, prefix + LABEL.get(name, name), key)
            del run
            print("Completed", name, key, flush=True)


def summary(frame):
    if frame.duplicated(["panel", "case", "window", "detector"]).any():
        raise ValueError("repeated observation")
    if not frame.groupby(["panel", "case"]).size().eq(24).all():
        raise ValueError("incomplete steering data")
    print("Steering spectra", frame.spectrum.value_counts().to_dict())
    print("Matching draws", int(frame.matched.sum()), "/", len(frame))
    print("Largest absolute difference between terminal and integrated expectations")
    fields = ["terminal_minus_integral", "shift_in_poisson_sd", "max_travel_from_end_mm"]
    print(frame[fields].abs().groupby(frame.panel).max().round(7).to_string())
    print(frame[fields].abs().groupby(frame.detector).max().round(7).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path)
    parser.add_argument("--series", nargs="+")
    parser.add_argument("--prefix", default="")
    parser.add_argument("--table", type=Path, default=HERE / "control_windows.csv")
    args = parser.parse_args()
    if args.study:
        if not args.series:
            parser.error("select series within the work directory")
        frame = pd.DataFrame(study(args.study, args.series, args.prefix))
        frame.to_csv(args.table, index=False, float_format="%.12g")
    else:
        frame = pd.read_csv(args.table)
    summary(frame)
