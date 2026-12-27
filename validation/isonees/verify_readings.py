"""Reduce saved contact and transport runs without simulating new trajectories.

Primary contrast: low load early minus low load late. Each reference solution
comes from interval endpoints, not simulated residual activity. The six paired
robot maneuvers are a separate check conditional on motion and load.
"""

import csv
import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from analytic_wipe import INTERVALS, SEEDS, TRACES, coefficients
from scipy.stats import t

RANGES = {"near": slice(6, 12), "far": slice(12, 18)}


def read(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def write(path, rows):
    part = path.with_suffix(".part.csv")
    with part.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    part.replace(path)


def inventory(initial, wall, collected=None):
    if collected is None:
        collected = np.sum(initial - wall)
    a = np.r_[wall, collected, 50e6]
    if not np.all(np.isfinite(a)) or a.min() < 0 or (wall > initial + 1e-6).any():
        raise ValueError("nonphysical activity")
    np.testing.assert_allclose(a.sum(), 70e6, rtol=0, atol=1e-5)
    return a


def match(initial, profile, m):
    """Same analytic total and collection site but no information on load timing."""
    if profile.sum() <= 0 or m > profile.sum() + 1e-6:
        raise ValueError("cannot rescale this full-load removal profile")
    return inventory(initial, initial - profile * (m / profile.sum()), m)


def compare_contacts(folder, a, *, export_checks=True):
    initial = a["initial"]
    primary, duration = read(folder / "contact.npz"), read(folder / "duration.npz")
    for panel in (primary, duration):
        np.testing.assert_array_equal(initial, panel["initial"])
        np.testing.assert_array_equal(a["sites"], panel["sites"])
    np.testing.assert_array_equal(a["names"], list(INTERVALS))
    np.testing.assert_array_equal(primary["names"], ["continuous", "early", "late", "unloaded"])
    np.testing.assert_array_equal(duration["names"], ["early1", "late1", "early3", "late3"])
    np.testing.assert_array_equal(np.r_[primary["names"], duration["names"]], a["names"])
    np.testing.assert_array_equal(primary["clocks"], [60, 120, 240])
    np.testing.assert_array_equal(duration["clocks"], [60])
    exact, amounts, simulation = [], [], []
    checks = []
    for name in INTERVALS:
        c = primary if name in primary["names"] else duration
        solution = a[f"{name}_exact"]
        base = inventory(initial, solution[2])
        exact.append(base)
        amounts.append(match(initial, initial - a["continuous_exact"][2], base[-2]))
        for hz in c["clocks"]:
            k = f"{name}_{hz}"
            trace = c[k + "_trace"]
            if trace.shape != (8 * hz, 8) or not np.isfinite(trace).all():
                raise ValueError("incomplete clock")
            time = (np.arange(8 * hz) + 0.5) / hz
            np.testing.assert_allclose(trace[:, 0], time)
            np.testing.assert_allclose(trace[:, 1], 0.44 + 0.09 * time)
            valid = np.zeros(len(time), dtype=bool)
            for start, end in INTERVALS[name]:
                valid |= (time >= start) & (time < end)
            np.testing.assert_array_equal(trace[:, 2], np.where(valid, 18, 2))
            np.testing.assert_array_equal(trace[~valid, 5], 0)
            np.testing.assert_allclose(trace[:, 5].cumsum(), trace[:, 6], atol=1e-6, rtol=0)
            wall = c[k + "_remaining"]
            test = inventory(initial, wall, trace[-1, 6])
            if hz == 60:
                simulation.append(test)
            diff = np.abs(wall - solution[2])
            checks.append(
                dict(
                    load=name,
                    hz=hz,
                    reference_Bq=base[-2],
                    removed_Bq=test[-2],
                    relative_error_pct=100 * abs(test[-2] - base[-2]) / base[-2]
                    if base[-2]
                    else "",
                    residual_l1_pct_initial=100 * diff.sum() / initial.sum(),
                    dwell_max_s=np.max(abs(c[k + "_dwell"] - a[k][0])),
                    exposure_max_s=np.max(abs(c[k + "_exposure"] - a[k][1])),
                    discrete_l1_Bq=abs(wall - a[k][2]).sum(),
                    peak_balance_Bq=np.max(abs(trace[:, 7])),
                    rays_accepted=int(trace[:, 3].sum()),
                    rays_rejected=int(trace[:, 4].sum()),
                    faces_removed=int((wall < initial - 1e-6).sum()),
                )
            )
    if export_checks:
        write(folder / "contact.csv", checks)
    return np.array(exact), np.array(amounts), np.array(simulation)


def robot_frames(folder, a):
    inputs, responses, checks = [], [], []
    initial = a["initial"]
    for seed in SEEDS:
        eta = coefficients(seed, len(initial))
        for side in ("left", "right"):
            key = f"{side}_{seed}"
            tr = read(TRACES / f"{key}.npz")
            info = json.loads(tr["info"].item())
            if (
                not info["report"]["success"]
                or info["layout"] != "rooms"
                or info["setting"]["hz"] != 60
                or info["study"] != f"dock_transfer/{side}"
                or info["seed"] != seed
                or not info["setting"]["face_sampling"]
            ):
                raise ValueError("unexpected articulated trial " + key)
            np.testing.assert_allclose(eta, tr["efficiency"], rtol=0, atol=1e-14)
            np.testing.assert_array_equal(initial, tr["initial"])
            np.testing.assert_array_equal(a["sites"], tr["triangles"].mean(1))
            independent = a[key]
            inputs.append(inventory(initial, independent[2]))
            responses.append(inventory(initial, tr["remaining"], tr["treatment"][-1, 4]))
            checks.append(
                dict(
                    side=side,
                    seed=seed,
                    offset_cm=round((info["setting"]["dock_y"] - 0.8) * 100),
                    steps=len(tr["pad_frames"]),
                    reference_Bq=inputs[-1][-2],
                    removed_Bq=responses[-1][-2],
                    dwell_max_s=np.max(abs(independent[0] - tr["dwell"])),
                    exposure_max_s=np.max(abs(independent[1] - tr["exposure"])),
                    residual_l1_Bq=abs(independent[2] - tr["remaining"]).sum(),
                    peak_balance_Bq=np.max(abs(tr["treatment"][:, 5])),
                )
            )
    write(folder / "robot.csv", checks)
    return np.stack(inputs), np.stack(responses)


def rates(inventories, kernel):
    # Linear weighted sum in Bq x cps/Bq. Apply background and dead time
    # once, after all source objects and photon histories have contributed.
    u = inventories @ kernel + 2.0
    return u / (1.0 + 1e-6 * u)


def change(values, pairs):
    return values[:, pairs[:, 0]] - values[:, pairs[:, 1]]


def summarize(label, reference, estimates, results):
    for distance, band in RANGES.items():
        g = reference[..., band]
        goal = g.mean(0)
        for method, values in estimates.items():
            y = values[..., band]
            if y.shape[1:] != goal.shape:
                raise ValueError("case or detector axes disagree")
            loss = abs(y - goal).mean((1, 2))
            q1, med, q3 = np.quantile(loss, [0.25, 0.5, 0.75])
            results.append(
                dict(
                    outcome=label,
                    range=distance,
                    model=method,
                    unit="percentage_points" if label == "contrast_pct_points" else "cps",
                    states=len(goal),
                    probes=6,
                    streams=len(y),
                    matching_signs=int(np.sum(np.sign(np.median(y, axis=0)) == np.sign(goal)))
                    if label in ("early_minus_late", "left_minus_right")
                    else "",
                    g4_mean_abs=abs(goal).mean(),
                    q1_mae=q1,
                    median_mae=med,
                    q3_mae=q3,
                    min_mae=loss.min(),
                    max_mae=loss.max(),
                    mean_response_mae=abs(y.mean(0) - goal).mean(),
                )
            )


def halfwidth(v):
    return t.ppf(0.975, len(v) - 1) * v.std(0, ddof=1) / np.sqrt(len(v))


def details(label, reference, analog, estimates, ids, output):
    central = reference.mean(0)
    ordinary = analog.mean(0)
    width = halfwidth(reference)
    ordinary_width = halfwidth(analog)
    for zone, band in RANGES.items():
        for i, key in enumerate(ids):
            for p, k in enumerate(range(band.start, band.stop)):
                row = dict(
                    test=label,
                    case=key,
                    range=zone,
                    probe="ABCDEF"[p],
                    reference_cps=central[i, k],
                    halfwidth_cps=width[i, k],
                    analog_cps=ordinary[i, k],
                    analog_halfwidth_cps=ordinary_width[i, k],
                )
                for name, response in estimates.items():
                    row[name + "_cps"] = np.median(response[:, i, k])
                output.append(row)


def main(folder):
    a = read(folder / "analytic.npz")
    exact, scaled, simulated = compare_contacts(folder, a)
    robot, executed = robot_frames(folder, a)
    g = read(folder / "geant4.npz")
    ri = read(folder / "radinteract.npz")
    for key in ("sites", "xyz", "geometry"):
        np.testing.assert_array_equal(g[key], ri[key])
    np.testing.assert_array_equal(a["sites"], g["sites"][:-2])
    np.testing.assert_allclose(g["sites"][-2:], [[-4.6, 2.6, 0.02], [2.4, 0, 0.55]], atol=1e-6)
    for band, x in zip(RANGES.values(), [13.79, 11.1], strict=True):
        np.testing.assert_allclose(
            g["xyz"][band], [[x, y, z] for y in (0.56, 0.80, 1.04) for z in (0.98, 1.32)]
        )
    if (
        g["conditional"].shape != (8, 3978, 18)
        or g["analog"].shape != (8, 3978, 18)
        or ri["full"].shape != (30, 3978, 18)
        or ri["direct"].shape != (3978, 18)
    ):
        raise ValueError("missing histories or probes")
    np.testing.assert_array_equal(g["histories"], [2048, 2097152, 1048576])
    np.testing.assert_array_equal(ri["histories"], 32768)
    all_seeds = np.r_[g["seeds"].ravel(), ri["seeds"].ravel()]
    if len(np.unique(all_seeds)) != 54:
        raise ValueError("unexpected random seeds")
    for col in [g["conditional"], g["direct"], g["analog"], ri["direct"], ri["full"]]:
        if np.any(~np.isfinite(col)) or np.any(col < 0):
            raise ValueError("invalid transport weights")
    summary = []
    table = []
    # Fixed source inputs for the transport comparison, including zero removal.
    ref = rates(exact, g["conditional"])
    raw = rates(exact, g["analog"])
    full, direct = ri["full"], ri["direct"][None]
    same = {"direct": rates(exact, direct), "scatter": rates(exact, full)}
    summarize("fixed_map_rates", ref, same, summary)
    summarize("fixed_map_direct", rates(exact, g["direct"]), {"direct": same["direct"]}, summary)
    before = np.array([[i, 3] for i in range(len(exact)) if i != 3])
    summarize(
        "fixed_map_changes",
        change(ref, before),
        {k: change(v, before) for k, v in same.items()},
        summary,
    )
    estimates = dict(
        step=rates(simulated, full),
        step_direct=rates(simulated, direct),
        scaled=rates(scaled, full),
        scaled_direct=rates(scaled, direct),
        prescribed=rates(exact, full),
    )
    summarize("fixture_rates", ref, estimates, summary)
    details("fixture", ref, raw, estimates, list(INTERVALS), table)
    pair = np.array([[4, 5], [1, 2], [6, 7]])  # early minus late, widths 1, 2 and 3 s
    delta = {k: change(v, pair) for k, v in estimates.items()}
    truth = change(ref, pair)
    summarize("early_minus_late", truth, delta, summary)
    summarize("early_minus_late_analog", change(raw, pair), delta, summary)
    details("contrast", truth, change(raw, pair), delta, ["1s", "2s", "3s"], table)
    for i, seconds in enumerate((1, 2, 3)):
        summarize(
            f"contrast_{seconds}s",
            truth[:, i : i + 1],
            {k: y[:, i : i + 1] for k, y in delta.items()},
            summary,
        )
    # Normalize by the untouched pre-wipe rate from the same code and
    # stream. No after-state or Geant4 gains calibrate either simulator.
    relative = {k: 100 * delta[k] / y[:, 3:4, :] for k, y in estimates.items()}
    summarize("contrast_pct_points", 100 * truth / ref[:, 3:4, :], relative, summary)
    # A symmetric comparison within Geant4 using only analytic inputs.
    summarize(
        "map_only",
        truth.mean(0, keepdims=True),
        {"scaled_geant4": change(rates(scaled, g["conditional"]), pair).mean(0, keepdims=True)},
        summary,
    )
    # Independent replay of pose/load is conditional on simulated mechanics.
    # It cannot verify actual forces, constitutive law or detector calibration.
    pairs = np.arange(12).reshape(6, 2)
    rr = rates(robot, g["conditional"])
    ra = rates(robot, g["analog"])
    methods = dict(step=rates(executed, full), step_direct=rates(executed, direct))
    summarize("robot_rates", rr, methods, summary)
    motion = {k: change(v, pairs) for k, v in methods.items()}
    summarize("left_minus_right", change(rr, pairs), motion, summary)
    details("robot", change(rr, pairs), change(ra, pairs), motion, SEEDS, table)
    write(folder / "errors.csv", summary)
    write(folder / "readings.csv", table)
    # Short paired-source distributions underlying the figures and intervals.
    out = folder / "rates.part.npz"
    np.savez_compressed(
        out,
        fixture_g4=ref,
        fixture_analog=raw,
        **estimates,
        robot_g4=rr,
        robot_analog=ra,
        robot_step=methods["step"],
        robot_direct=methods["step_direct"],
        xyz=g["xyz"],
    )
    out.replace(folder / "rates.npz")
    for row in summary:
        if row["outcome"] in ("early_minus_late", "fixed_map_rates", "left_minus_right"):
            print(row["outcome"], row["range"], row["model"], f"{row['median_mae']:.5f} cps")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    main(p.parse_args().folder)
