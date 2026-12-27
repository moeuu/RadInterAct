"""Cross the eight saved contact histories with two installed shield positions.

All rates are in cps. Geant4 scores unit sources before contact histories
are applied. This reduction never feeds simulator outputs to the reference.
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from analytic_wipe import INTERVALS
from intervention_layouts import PLANNED, edge_probes, probes, receiver
from verify_readings import compare_contacts, halfwidth, inventory, match, rates, read, write

HERE = Path(__file__).resolve().parent
POSES = ("plan", "y20_a0")
LOADS = list(INTERVALS)
EARLY = [LOADS.index(k) for k in ("early1", "early", "early3")]
LATE = [LOADS.index(k) for k in ("late1", "late", "late3")]
ON, OFF = LOADS.index("continuous"), LOADS.index("unloaded")
XYZ = np.vstack((probes("rooms"), edge_probes()[6:]))
WALL = {"near": np.arange(6, 12), "far": np.arange(12, 18)}
SHADOW = {"edge": np.arange(20, 28), "center": np.array([0]), "outer": np.r_[18, 19, 28, 29]}


def kernels(folder, sites):
    """Keep the axes in stream, pose, emitter, detector order."""
    data = {name: [] for name in ("conditional", "analog", "full", "direct")}
    seeds, native = [], []
    for index, name in enumerate(POSES):
        g, r = (read(folder / name / f"{code}.npz") for code in ("geant4", "radinteract"))
        for key in ("xyz", "sites", "geometry"):
            np.testing.assert_array_equal(g[key], r[key])
        np.testing.assert_array_equal(g["xyz"], XYZ)
        np.testing.assert_array_equal(g["sites"][:-2], sites)
        np.testing.assert_allclose(g["sites"][-2:], [receiver("rooms"), [2.4, 0, 0.55]], atol=1e-6)
        with np.load(HERE / "intervention/basis" / f"{name}.npz") as old:
            expected = np.array(PLANNED)
            expected[1] += 0.2 * index
            np.testing.assert_allclose(old["pose"], expected, atol=1e-12)
            if str(g["geometry"]).split("probe ")[0] != str(old["geometry"]).split("probe ")[0]:
                raise ValueError(f"unexpected material geometry for {name}")
        np.testing.assert_array_equal(g["histories"], [2048, 2**21, 2**20])
        np.testing.assert_equal(r["histories"].item(), 32768)
        seeds.extend(g["seeds"].ravel())
        native.append(r["seeds"])
        for key, count in (("conditional", 8), ("analog", 8), ("full", 30), ("direct", 1)):
            col = g[key] if key in ("conditional", "analog") else r[key]
            if key == "direct":
                col = col[None]
            if col.shape != (count, 3978, 30) or not np.isfinite(col).all() or col.min() < 0:
                raise ValueError(f"invalid {name} {key} responses")
            data[key].append(col)
    np.testing.assert_array_equal(*native)
    if native[0].shape != (30, 3) or np.min(np.diff(np.sort(native[0].ravel()))) < len(sites):
        raise ValueError("overlapping native site or block seed ranges")
    if len(np.unique(np.r_[seeds, native[0].ravel()])) != 2 * 8 * 3 + 30 * 3:
        raise ValueError("reference seeds must be independent across positions and groups")
    return {key: np.stack(value, axis=1) for key, value in data.items()}


def common_amount(initial, exact):
    """Geant4 sensitivity only. Keep the smaller removal amount in each pair."""
    out = exact.copy()
    for pair in zip(EARLY, LATE, strict=True):
        common = min(exact[list(pair), -2])
        for i in pair:
            out[i] = match(initial, initial - exact[i, :-2], common)
        np.testing.assert_equal(out[pair[0], -2], out[pair[1], -2])
    return out


def contrast(r):
    # r dimensions: random stream, installed position, load history, detector.
    wipe = r[:, :, EARLY] - r[:, :, LATE]
    shield = r[:, 1] - r[:, 0]
    timing = shield[:, EARLY] - shield[:, LATE]
    np.testing.assert_allclose(timing, wipe[:, 1] - wipe[:, 0], atol=1e-11)
    return {
        "wipe": wipe.reshape(len(r), -1, r.shape[-1]),
        "shield": shield,
        "transfer": (shield[:, ON] - shield[:, OFF])[:, None],
        "timing": timing,
    }


def summarize(name, labels, zones, values, summary, points, *, xyz=XYZ):
    # The primary target applies dead time *after* averaging unit responses.
    # Batch differences are used only to estimate pointwise sampling uncertainty.
    target = values["g4"][0]
    width = halfwidth(values["batches"])
    estimates = {k: v for k, v in values.items() if k not in ("g4", "batches")}
    for area, idx in zones.items():
        ref = target[:, idx]
        ordinary = values["ordinary"][0][:, idx] if "ordinary" in values else None
        pos = np.maximum(ref, 0).sum(1)
        neg = np.maximum(-ref, 0).sum(1)
        # Even an oracle choosing the better sign for each condition incurs
        # at least this MAE if all detector changes have that sign or zero.
        bound = np.minimum(pos, neg).sum() / ref.size
        for model, prediction in estimates.items():
            pred = prediction[:, :, idx]
            loss = abs(pred - ref).mean((1, 2))
            q1, median, q3 = np.quantile(loss, [0.25, 0.50, 0.75])
            summary.append(
                dict(
                    contrast=name,
                    region=area,
                    model=model,
                    cells=ref.size,
                    streams=len(loss),
                    mean_abs_g4=abs(ref).mean(),
                    median_halfwidth=np.median(width[:, idx]),
                    same_sign_bound=bound,
                    mae_q1=q1,
                    mae_median=median,
                    mae_q3=q3,
                    mae_of_mean=abs(pred.mean(0) - ref).mean(),
                    mae_vs_ordinary=np.median(abs(pred - ordinary).mean((1, 2)))
                    if ordinary is not None
                    else "",
                    matching_signs=int((np.sign(np.median(pred, 0)) == np.sign(ref)).sum()),
                )
            )
        for case, label in enumerate(labels):
            for i, probe in enumerate(idx):
                points.append(
                    dict(
                        contrast=name,
                        case=label,
                        region=area,
                        probe="ABCDEF"[i] if area in WALL else f"{xyz[probe, 1]:.2f}",
                        g4=target[case, probe],
                        halfwidth=width[case, probe],
                        **{k: np.median(v[:, case, probe]) for k, v in estimates.items()},
                    )
                )


def transfer_terms(exact, response, data):
    """Separate the contributions before the nonlinear dead-time correction."""
    shift = response[:, 1] - response[:, 0]
    change = exact[ON] - exact[OFF]
    np.testing.assert_equal(change[-1], 0)
    wall = change[:-2] @ shift[:, :-2]
    collected = change[-2] * shift[:, -2]
    np.testing.assert_allclose(wall + collected, change @ shift, atol=1e-12)
    wall_hw, collected_hw = halfwidth(wall), halfwidth(collected)
    wall, collected = wall.mean(0), collected.mean(0)
    rows = []
    for j in np.r_[18:24, 0, 24:30]:
        row = dict(
            y_m=XYZ[j, 1],
            receiver=collected[j],
            receiver_halfwidth=collected_hw[j],
            wall=wall[j],
            wall_halfwidth=wall_hw[j],
            sum_before_deadtime=wall[j] + collected[j],
        )
        for i, label in ((OFF, "empty"), (ON, "loaded")):
            for pose, q in enumerate(("nominal", "shifted")):
                row[f"{label}_{q}_g4"] = data["g4"][0, pose, i, j]
        rows.append(row)
    return rows


def spatial_resolution(sites, initial, exact, response):
    """Reweight only Geant4. Give each strip its true analytical removal total."""
    y = sites[:, 1]
    removal = initial - exact[:, :-2]
    reference = contrast(rates(exact, response))
    rows = []
    for count in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 96):
        strip = np.floor((y - 0.44) / 0.72 * count).astype(int)
        totals = np.stack([np.bincount(strip, m, minlength=count) for m in removal])
        if (totals > totals[ON] + 1e-6).any():
            raise ValueError("infeasible transfer within strip")
        ratios = np.divide(totals, totals[ON], out=np.zeros_like(totals), where=totals[ON] > 0)
        approx = removal[ON] * ratios[:, strip]
        weights = np.stack([inventory(initial, initial - m) for m in approx])
        np.testing.assert_allclose(weights[:, -2], exact[:, -2], atol=1e-6, rtol=0)
        pred = contrast(rates(weights, response))
        for metric, regions in (("wipe", WALL), ("shield", SHADOW)):
            for name, idx in regions.items():
                ref = reference[metric][..., idx]
                est = pred[metric][..., idx]
                rows.append(
                    dict(
                        strips=count,
                        width_cm=72 / count,
                        contrast=metric,
                        region=name,
                        cells=ref.size,
                        mae_cps=abs(est - ref).mean(),
                        matching_signs=int(np.sum(np.sign(est) == np.sign(ref))),
                    )
                )
    return rows


def prescribed_transfers(sites, initial, k):
    """Prescribe source states using geometry alone, without a contact or removal law."""
    y, z = sites[:, 1:].T
    band = np.abs(z - 1.15) <= 0.085
    states = []
    for half in (y < 0.80, y >= 0.80):
        profile = np.where(band & half, initial, 0.0)
        states.append(match(initial, profile, 4e6))
    # Both have 16 MBq on the wall and the same 4 MBq in the receiver.
    states = np.stack(states)
    np.testing.assert_allclose(states[:, :-2].sum(1), 16e6)
    estimates = {
        "g4": rates(states, k["conditional"].mean(0, keepdims=True)),
        "batches": rates(states, k["conditional"]),
        "full": rates(states, k["full"]),
        "direct": rates(states, k["direct"]),
    }
    rows = []
    for label, zones, diff in (
        ("right-left_nominal", WALL, lambda v: v[:, 0, 1] - v[:, 0, 0]),
        ("right-left_shifted", WALL, lambda v: v[:, 1, 1] - v[:, 1, 0]),
        ("shift_left", SHADOW, lambda v: v[:, 1, 0] - v[:, 0, 0]),
        ("shift_right", SHADOW, lambda v: v[:, 1, 1] - v[:, 0, 1]),
        (
            "shift_right-left",
            SHADOW,
            lambda v: (v[:, 1, 1] - v[:, 0, 1]) - (v[:, 1, 0] - v[:, 0, 0]),
        ),
    ):
        delta = {code: diff(v) for code, v in estimates.items()}
        width = halfwidth(delta["batches"])
        for region, idx in zones.items():
            for i, j in enumerate(idx):
                rows.append(
                    dict(
                        contrast=label,
                        region=region,
                        probe="ABCDEF"[i] if region in WALL else f"{XYZ[j, 1]:.2f}",
                        g4=delta["g4"][0, j],
                        halfwidth=width[j],
                        full=np.median(delta["full"][:, j]),
                        direct=delta["direct"][0, j],
                    )
                )
    return rows


def recorded_plate(folder):
    """Separate 994-face robot example. Reuse only the paired high-budget streams."""
    states = read(folder / "placement_states.npz")
    output = []
    for seed in (317, 421, 557):
        ids = [
            states["key"].tolist().index(f"scatter_fit/{case}-count_feedback-{seed:05d}")
            for case in ("nominal", "shield_offset")
        ]
        for k in ("first_counter", "first_pose", "final", "extra"):
            np.testing.assert_array_equal(*states[k][ids])
        np.testing.assert_array_equal(states["extra"][ids], 0)
        results = []
        for s, idx in zip(("nominal", "offset"), ids, strict=True):
            a = read(folder / "intervention/basis" / f"{s}{seed}.npz")
            np.testing.assert_array_equal(states["pose"][idx], a["pose"])
            np.testing.assert_array_equal(edge_probes(), a["xyz"])
            np.testing.assert_array_equal(a["native_budget"], [4096] + [32768] * 6)
            if s == "nominal":
                initial, sites, seeds = a["initial"], a["site_xyz"], a["native_seeds"]
            else:
                np.testing.assert_array_equal(initial, a["initial"])
                np.testing.assert_array_equal(sites, a["site_xyz"])
                np.testing.assert_array_equal(seeds, a["native_seeds"])
            weights = inventory(initial, states["final"][idx])
            g = a["reference"][..., :3].sum(-1)
            results.append(
                {
                    "batches": rates(weights, g),
                    "g4": rates(weights, g.mean(0, keepdims=True)),
                    "full": rates(weights, a["native"][1:, ..., 1]),
                    "direct": rates(weights, a["native"][1:2, ..., 0]),
                }
            )
        delta = {k: results[1][k] - y for k, y in results[0].items()}
        output.append(delta)
    return {k: np.stack([v[k] for v in output], axis=1) for k in output[0]}


def recorded(folder):
    """The archived motion studies have different geometries. Keep them separate."""
    inputs = read(folder / "analytic.npz")
    labels = inputs["seeds"]
    weights = np.stack(
        [
            inventory(inputs["initial"], inputs[f"{side}_{seed}"][2])
            for seed in labels
            for side in ("left", "right")
        ]
    )
    g = read(folder / "geant4.npz")
    arms = read(folder / "rates.npz")
    np.testing.assert_array_equal(g["sites"][:-2], inputs["sites"])
    np.testing.assert_array_equal(g["xyz"], arms["xyz"])
    np.testing.assert_allclose(rates(weights, g["conditional"]), arms["robot_g4"], atol=1e-10)
    results = {
        "batches": arms["robot_g4"],
        "g4": rates(weights, g["conditional"].mean(0, keepdims=True)),
        "full": arms["robot_step"],
        "direct": arms["robot_direct"],
    }
    wipes = {k: v[:, ::2] - v[:, 1::2] for k, v in results.items()}
    stats, readings = [], []
    summarize("recorded_wipe", labels, WALL, wipes, stats, readings)
    zones = {k: np.where(idx == 0, 0, idx - 12) for k, idx in SHADOW.items()}
    # The archived shield transect starts at index 6, without the twelve wall probes.
    summarize(
        "recorded_shield",
        [317, 421, 557],
        zones,
        recorded_plate(folder.parent),
        stats,
        readings,
        xyz=edge_probes(),
    )
    return stats, readings


def main(folder, out=None):
    out = out or folder / "paired"
    inputs = read(folder / "analytic.npz")
    exact, fixed, simulated = compare_contacts(folder, inputs, export_checks=False)
    common = common_amount(inputs["initial"], exact)
    k = kernels(out, inputs["sites"])
    g = k["conditional"].mean(0, keepdims=True)
    data = {
        "g4": rates(exact, g),
        "batches": rates(exact, k["conditional"]),
        "ordinary": rates(exact, k["analog"].mean(0, keepdims=True)),
        "fixed_g4": rates(fixed, g),
        "equal_amount_g4": rates(common, g),
        "same_inputs": rates(exact, k["full"]),
        "fixed": rates(fixed, k["full"]),
        "direct": rates(simulated, k["direct"]),
        "full": rates(simulated, k["full"]),
    }
    # Move the direct shadow but keep scattered responses at the first pose.
    frozen = k["direct"] + (k["full"] - k["direct"])[:, :1]
    data["fixed_scatter"] = rates(simulated, frozen)
    comparisons = {name: contrast(r) for name, r in data.items()}
    stats, readings = [], []
    cases = [f"{q}_{w}s" for q in POSES for w in (1, 2, 3)]
    for metric, labels, regions in (
        ("wipe", cases, WALL),
        ("shield", LOADS, SHADOW),
        ("transfer", ["continuous-unloaded"], SHADOW),
        ("timing", ["1s", "2s", "3s"], {**WALL, **SHADOW}),
    ):
        values = {k: y[metric] for k, y in comparisons.items()}
        summarize(metric, labels, regions, values, stats, readings)
    write(out / "summary.csv", stats)
    write(out / "contrasts.csv", readings)
    write(out / "transfer.csv", transfer_terms(exact, k["conditional"], data))
    write(out / "resolution.csv", spatial_resolution(inputs["sites"], inputs["initial"], exact, g))
    write(out / "prescribed.csv", prescribed_transfers(inputs["sites"], inputs["initial"], k))
    stats, readings = recorded(folder)
    write(out / "recorded_summary.csv", stats)
    write(out / "recorded_contrasts.csv", readings)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("verification", type=Path, nargs="?", default=HERE / "verification")
    cli.add_argument("--paired", type=Path, help="directory containing plan/ and y20_a0/ responses")
    args = cli.parse_args()
    main(args.verification, args.paired)
