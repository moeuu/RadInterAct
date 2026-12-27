"""Reduce archived and new intervention data without running physics.

Rates are gross cps. Fold activity before electronics, take paired changes
inside each transport stream, then average streams. A trajectory reweighted
three ways is one motion, never three independent contact experiments.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from contact_sweeps import SEEDS, SUPPLEMENTS, tasks
from intervention_layouts import LAYOUTS, PLANNED, P, R, W, edge_probes, probes, receiver
from scatter_summary import BATCHES, interval, normalized_l1

HERE = Path(__file__).resolve().parent
DATA = HERE / "intervention"
MODELS = ("before", "prescribed", "matched", "contact", "discard")
DISTANCE = {"near": slice(6, 12), "far": slice(12, 18)}
MAPS = {"base": None, "low": (0.60, 1.04), "high": (1.00, 1.26)}
METHODS = ("direct", "online", "refined", "g4_direct", "g4")
DRUM = 50e6


def gross(source_cps):
    u = source_cps + 2.0
    return u / (1 + 1e-6 * u)


def weighted(x, fraction=0.30):
    return (1 - fraction) * x[..., R] + fraction * x[..., W]


def crossing(x):
    """No internal crossing if the two end points have equal signs."""
    y = np.full(x.shape[:-1], np.nan)
    return np.divide(-x[..., R], x[..., W] - x[..., R], out=y, where=x[..., W] * x[..., R] < 0)


def read(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def basis(name, *, data=DATA):
    raw = read(data / "basis" / (name + ".npz"))
    if int(raw["batches"]) != BATCHES or raw["native"].shape != (7, 996, 18, 2):
        raise ValueError("incomplete transport panel")
    if raw["reference"].shape != (6, 996, 18, 4):
        raise ValueError("unexpected reference dimensions")
    np.testing.assert_array_equal(raw["parts"], ["wall", "bin", "drum"])
    np.testing.assert_allclose(raw["initial"].sum(), 20e6)
    np.testing.assert_array_equal(raw["native_budget"], [4096] + [32768] * 6)
    moving = name in ("cross16", "cross24")
    edge = name not in (*LAYOUTS, "blocked") and not moving
    scene = "rooms" if edge or moving else name
    np.testing.assert_allclose(raw["xyz"], edge_probes() if edge else probes(scene))
    np.testing.assert_allclose(raw["site_xyz"][-2], receiver(scene))
    np.testing.assert_array_equal(raw["per_site"], [2048 if edge else 4096, 2097152, 1048576])
    if moving:
        np.testing.assert_allclose(
            raw["pose"], [11.7, 0.4 + 2.2 * int(name[5:]) / 24, 0, 1, 0, 0, 0]
        )
    elif not edge or name == "parked":
        with np.load(HERE / "live_states.npz") as f:
            np.testing.assert_array_equal(raw["pose"], f["initial_pose"][0])
    if not all(np.isfinite(raw[k]).all() and (raw[k] >= 0).all() for k in ("native", "reference")):
        raise ValueError("invalid response")
    return raw


def fold(raw, activities):
    # Activity shape: alternative states x emitting sites. Reference columns
    # 0, 1, 2 are additive. Column 3 is a separate analog estimate.
    g = raw["reference"]
    n = raw["native"]
    signals = {}
    for method, k in (
        ("direct", n[:1, ..., 0]),
        ("online", n[:1, ..., 1]),
        ("refined", n[1:, ..., 1]),
        ("g4_direct", g[..., 0]),
        ("g4", g[..., :3].sum(-1)),
        ("analog", g[..., 3]),
    ):
        signals[method] = gross(np.einsum("as,bsd->bad", activities, k))
    return signals


def distributions(raw):
    """Shift a hot spot within the existing irregular mesh. All retain 20 MBq."""
    yz = raw["site_xyz"][:994, 1:]
    original = raw["initial"]
    result = {"base": original}
    for label, center in MAPS.items():
        if center is None:
            continue
        z = (yz - center) / [0.08, 0.09]
        weights = original * (0.05 + np.exp(-0.5 * (z**2).sum(1)))
        result[label] = weights * (original.sum() / weights.sum())
    return result


def inventories(initial, survival):
    """Shared drum. Keep the receiver identical in the matched/contact contrast."""
    residual = initial * survival
    recovered = initial.sum() - residual.sum()
    proportional = initial * (residual.sum() / initial.sum())
    table = np.array(
        [
            np.r_[initial, 0, DRUM],
            np.r_[initial * 0.40, initial.sum() * 0.60, DRUM],
            np.r_[proportional, recovered, DRUM],
            np.r_[residual, recovered, DRUM],
            np.r_[residual, 0, DRUM],
        ]
    )
    np.testing.assert_allclose(table[:-1].sum(1), initial.sum() + DRUM, rtol=0, atol=1e-5)
    if (survival > 1).any() or (table < 0).any() or not np.isfinite(table).all():
        raise ValueError("invalid inventories")
    return table


def contact(raw, layout, motion, seed, *, data=DATA):
    path = data / "contacts" / f"{layout}_{motion}_{seed}.npz"
    trace = read(path)
    info = json.loads(str(trace["info"]))
    if (info["layout"], info["motion"], info["seed"]) != (layout, motion, seed):
        raise ValueError(f"wrong contact replay {path.name}")
    np.testing.assert_allclose(raw["initial"], trace["initial"], rtol=1e-10)
    np.testing.assert_allclose(raw["site_xyz"][:994], trace["centroids"], rtol=0, atol=2e-6)
    np.testing.assert_allclose(
        raw["site_xyz"][-1], trace["settled_before"][2, :3], rtol=0, atol=2e-6
    )
    survival = np.exp(-trace["kappa"] * trace["exposure"] * trace["efficiency"])
    np.testing.assert_allclose(trace["remaining"], trace["initial"] * survival, atol=1e-6)
    clock = trace["clock"]
    np.testing.assert_allclose(clock[:, 4:].sum(axis=1), 20e6, rtol=0, atol=1e-4)
    np.testing.assert_allclose(clock[-1, 6], 20e6 - trace["remaining"].sum(), atol=1e-5)
    if clock[-1, 5] > 1e-6:
        raise ValueError("pad still loaded at the evaluation endpoint")
    return info, survival, trace


def rates_frame(meta, results):
    """One row per detector. Form paired contrasts before averaging streams."""
    row = dict(meta)
    for method, batches in results.items():
        mean = batches.mean(0)
        for j, model in enumerate(MODELS):
            row[f"{method}_{model}"] = mean[j]
            if j:
                row[f"{method}_{model}_delta"] = mean[j] - mean[0]
    g = results["g4"]
    for j in range(BATCHES):
        row[f"g4_batch{j}"] = g[j, 3] - g[j, 0]
    for name, entries in (
        ("matched_minus_contact", g[:, 2] - g[:, 3]),
        ("discard_minus_contact", g[:, 4] - g[:, 3]),
        ("change", g[:, 3] - g[:, 0]),
    ):
        row[f"g4_{name}"], row[f"g4_{name}_half95"] = interval(entries)
    row["station"] = np.arange(18)
    row["range"] = np.repeat(["fixed", "near", "far"], 6)
    return pd.DataFrame(row)


def wipes(*, data=DATA):
    table, check = [], []
    for layout in (*LAYOUTS, "blocked"):
        raw = basis(layout, data=data)
        sources = distributions(raw)
        for scene, motion, seed in tasks():
            if scene != layout:
                continue
            info, survival, trace = contact(raw, layout, motion, seed, data=data)
            report = info["report"]
            active = trace["treatment"]
            good = active[:, 1] > 0
            if not np.isfinite(active).all() or np.any(
                good & ((active[:, 2] < 3) | (active[:, 3] > 65) | (active[:, 6] > 0.35))
            ):
                raise ValueError("inconsistent contact samples")
            main = motion not in SUPPLEMENTS
            for key, initial in sources.items():
                if not main and key != "base":
                    continue
                inventory = inventories(initial, survival)
                rates = fold(raw, inventory)
                meta = dict(
                    layout=layout,
                    motion=motion,
                    seed=seed,
                    source=key,
                    main=main,
                    completed=report["success"],
                    coverage=report["coverage_fraction"],
                    recovered_MBq=inventory[3, -2] / 1e6,
                    accepted_s=good.sum() / 60,
                    mean_speed=active[good, 6].mean() if good.any() else np.nan,
                    peak_force=report["peak_pad_normal_force_n"],
                    max_balance_Bq=np.abs(trace["clock"][:, 4:].sum(1) - 20e6).max(),
                )
                table.append(rates_frame(meta, rates))
                ch = dict(meta)
                for m in METHODS:
                    delta = rates[m][:, 3] - rates[m][:, 0]
                    mu = delta.mean(0)
                    ch[m + "_D"] = weighted(mu)
                    ch[m + "_cross"] = crossing(mu).item()
                    ch[m + "_R"] = mu[R]
                    ch[m + "_W"] = mu[W]
                    ch[m + "_P"] = mu[P]
                    if m.startswith("g4"):
                        ch[m + "_D_half"] = interval(weighted(delta))[1]
                        ch[m + "_D50_half"] = interval(weighted(delta, 0.50))[1]
                check.append(ch)
    cases = pd.DataFrame(check)
    if (
        len(cases) != 117
        or cases.main.sum() != 108
        or cases[["layout", "motion", "seed"]].drop_duplicates().shape[0] != 45
    ):
        raise ValueError("incomplete campaign")
    return pd.concat(table, ignore_index=True), cases


def wipe_errors(data):
    records = []
    for (main, layout, motion, dist), block in data.groupby(["main", "layout", "motion", "range"]):
        if dist == "fixed":
            continue
        r = block["g4_contact_delta"]
        for method in ("direct", "online", "refined", "g4"):
            for model in MODELS[1:4]:
                x = block[f"{method}_{model}_delta"]
                records.append(
                    dict(
                        main=main,
                        layout=layout,
                        motion=motion,
                        distance=dist,
                        method=method,
                        model=model,
                        n=len(r),
                        mae_cps=np.abs(x - r).mean(),
                        discrepancy=normalized_l1(x, r),
                    )
                )
    return pd.DataFrame(records)


def room_pairs():
    """Only 12 distinct pairs out of the 24 runs. Two shared initial states."""
    table = pd.read_csv(HERE / "live_transport.csv")
    archive = read(HERE / "live_states.npz")
    native = read(HERE / "live_solver.npz")
    g = read(HERE / "geant4_live.npz")
    np.testing.assert_array_equal(archive["key"], table["case"])
    np.testing.assert_array_equal(native["labels"], g["labels"])
    for k in ("initial_pose", "pose", "xyz", "final", "extra"):
        np.testing.assert_array_equal(archive[k], native[k])
        np.testing.assert_array_equal(g[k], native[k])
    coords = table[["initial_state", "final_state"]].values
    _, ix, ns = np.unique(coords, axis=0, return_index=True, return_counts=True)
    if len(ix) != 12 or not (ns == 2).all():
        raise ValueError("expected 12 distinct state pairs")
    ix.sort()
    a, b = coords[ix].T
    for first, last in zip(a, b, strict=True):
        i, j = np.flatnonzero((coords == [first, last]).all(1))
        np.testing.assert_array_equal(archive["archived"][i], archive["archived"][j])
    # Archived per-source rates include dead time but exclude background.
    # Transform to gross before differencing (the two rates share live time).
    signals = {
        "direct": gross(native["rates"][:, :, 0]),
        "online": ((2 + archive["archived"][ix]) / (1 + 2e-6))[None],
        "refined": gross(native["rates"][:, :, 1]),
        "g4_direct": gross(g["rates"][:, :, 0]),
        "g4": gross(g["rates"][:, :, 1]),
    }
    records = {}
    for method, u in signals.items():
        records[method] = u if method == "online" else np.stack([u[:, a], u[:, b]], axis=2)
    rows = {"case": archive["key"][ix], "initial": a, "final": b}
    for method, x in records.items():
        delta = x[:, :, 1] - x[:, :, 0]
        v = delta.mean(0)
        rows[method + "_cross"] = crossing(v)
        rows[method + "_R"] = v[:, R]
        rows[method + "_W"] = v[:, W]
        rows[method + "_D"] = weighted(v)
        if len(delta) > 1:
            rows[method + "_D_half"] = interval(weighted(delta))[1]
    return pd.DataFrame(rows), records


def placements(*, data=DATA):
    archive = read(HERE / "placement_states.npz")
    planned = basis("plan", data=data)
    np.testing.assert_array_equal(planned["pose"], PLANNED)
    table = []
    for seed in SEEDS:
        pairs = {}
        for group, record in (("nominal", "nominal"), ("offset", "shield_offset")):
            ix = archive["key"].tolist().index(f"scatter_fit/{record}-count_feedback-{seed:05d}")
            pairs[group] = ix
        for field in ("first_pose", "final", "extra"):
            np.testing.assert_array_equal(*archive[field][list(pairs.values())])
        i = pairs["nominal"]
        if archive["extra"][i, 3] != 0:
            raise ValueError("unmodeled extra source")
        wall = archive["final"][i]
        weights = np.r_[wall, 20e6 - wall.sum(), DRUM][None, :]
        plan = fold(planned, weights)
        poses = {k + str(seed): k for k in pairs}
        if seed == SEEDS[0]:
            for dy in (0, 20):
                for degree in (-30, -15, 0, 15, 30):
                    if dy != 0 or degree != 0:
                        poses[f"y{dy}_a{degree}"] = "control"
        nominal = basis(f"nominal{seed}", data=data)
        at_nominal = fold(nominal, weights)
        for label, group in poses.items():
            raw = nominal if group == "nominal" else basis(label, data=data)
            for k in ("site_xyz", "initial", "xyz"):
                np.testing.assert_array_equal(raw[k], planned[k])
            if group != "control":
                np.testing.assert_array_equal(raw["pose"], archive["pose"][pairs[group]])
            actual = fold(raw, weights)
            pose = raw["pose"]
            y = raw["xyz"][:, 1]
            part = np.full(18, "other", object)
            part[P] = "center"
            part[6:] = "fan"
            part[6:][np.abs(y[6:]) >= 0.88] = "outer"
            a = dict(
                name=label,
                seed=seed,
                group=group,
                station=np.arange(18),
                region=part,
                y=y,
                shift_y=pose[1] - PLANNED[1],
                distance_m=np.linalg.norm(pose[:3] - nominal["pose"][:3]),
                yaw_deg=2 * np.rad2deg(np.arctan2(pose[6], pose[3])),
            )
            for method in METHODS:
                a[method + "_plan"] = plan[method][:, 0].mean(0)
                a[method + "_placed"] = actual[method][:, 0].mean(0)
            a["g4_half"] = interval(actual["g4"][:, 0])[1]
            for j, batch in enumerate(actual["g4"]):
                a[f"g4_batch{j}"] = batch[0]
            for key, other in (("plan", plan), ("nominal", at_nominal)):
                a["vs_" + key], a["vs_" + key + "_half"] = interval(
                    actual["g4"][:, 0] - other["g4"][:, 0]
                )
            table.append(pd.DataFrame(a))
    return pd.concat(table, ignore_index=True)


def show_rooms():
    rows, x = room_pairs()
    v = x["g4"].mean(0)
    # Report source-rate errors over 14 unique states, counting each
    # of the two repeated initial states only once. Changes use 12 pairs.
    ids = rows[["initial", "final"]].to_numpy().reshape(-1)
    _, keep = np.unique(ids, return_index=True)

    def unique_source(y):
        return y.reshape(-1, 18)[keep] * (1 + 2e-6) - 2

    for method, b in x.items():
        mean = b.mean(0)
        print(
            method,
            "levels, changes, D range and crossings (%)",
            np.round(
                [
                    normalized_l1(unique_source(mean), unique_source(v)),
                    normalized_l1(np.diff(mean, axis=1), np.diff(v, axis=1)),
                    *rows[method + "_D"].agg(["min", "max"]),
                    *(100 * rows[method + "_cross"].agg(["min", "max"])),
                ],
                4,
            ),
        )
    print("Geant4 largest upper 95% bound at 30%", (rows.g4_D + rows.g4_D_half).max())


def stream_sensitivity(rates, *, data=DATA, reference="g4"):
    """One whole-panel comparison per additional online stream."""
    if reference not in ("g4", "analog"):
        raise ValueError("use conditional or ordinary Geant4 entries")
    extra = read(data / "online_streams.npz")
    if len(np.unique(extra["seeds"])) != 30 or int(extra["histories"]) != 4096:
        raise ValueError("incomplete online repeat")
    rows = []
    mismatches = {p: 0 for p in (0.10, 0.30, 0.50)}
    # Match all states by their names. Never use a detector reading to
    # reconstruct an inventory or change a trajectory.
    for scene in LAYOUTS:
        raw = basis(scene, data=data)
        maps = distributions(raw)
        subset = rates[(rates.layout == scene) & rates.main]
        for (motion, seed, key), g in subset.groupby(["motion", "seed", "source"]):
            _, survival, _ = contact(raw, scene, motion, seed, data=data)
            w = inventories(maps[key], survival)[:4]
            v = gross(np.einsum("as,bsd->bad", w, extra[scene]))
            truth = g.sort_values("station")[f"{reference}_contact_delta"].values
            for p in mismatches:
                predictions = weighted(v[:, 3] - v[:, 0], p)
                mismatches[p] += np.count_nonzero(
                    np.sign(predictions) != np.sign(weighted(truth, p))
                )
            error = np.abs(v[:, 1:] - v[:, :1] - truth)
            for dist, idx in DISTANCE.items():
                diff = error[:, :, idx].sum(-1)
                for stream, (f, m, c) in zip(extra["seeds"], diff, strict=True):
                    rows.append((stream, motion, dist, f, m, c, np.abs(truth[idx]).sum()))
    scores = pd.DataFrame(
        rows, columns=["stream", "motion", "range", "prescribed", "matched", "contact", "denom"]
    )
    sums = scores.groupby(["motion", "range", "stream"]).sum()
    percent = 100 * sums[["prescribed", "matched", "contact"]].div(sums.denom, axis=0)
    archive = read(HERE / "placement_states.npz")
    fan = slice(8, 16)
    edge = []
    for seed in SEEDS:
        idx = archive["key"].tolist().index(f"scatter_fit/shield_offset-count_feedback-{seed:05d}")
        w = archive["final"][idx]
        a = np.r_[w, 20e6 - w.sum(), DRUM]
        name = f"offset{seed}"
        ref = fold(basis(name, data=data), a[None, :])[reference][:, 0, fan].mean(0)
        edge.append(
            np.stack(
                [
                    np.abs(gross(np.einsum("s,bsd->bd", a, extra[label][:, :, fan])) - ref)
                    for label in ("plan", name)
                ]
            )
        )
    return percent, np.concatenate(edge, axis=2).mean(2), mismatches


def obstruction(*, data=DATA):
    """Hold the restricted wipe fixed. Remove the bracket from transport only."""
    extra = read(data / "online_streams.npz")
    blocked = basis("blocked", data=data)
    weights = []
    for s in SEEDS:
        _, survival, _ = contact(blocked, "blocked", "obstructed", s, data=data)
        weights.append(inventories(blocked["initial"], survival)[[0, 2, 3]])
    rows = []
    for name in ("rooms", "blocked"):
        scene = basis(name, data=data)
        for field in ("site_xyz", "xyz", "initial", "pose"):
            np.testing.assert_array_equal(blocked[field], scene[field])
        w = np.concatenate(weights)
        ref = fold(scene, w)["g4"].mean(0).reshape(3, 3, 18)
        online = gross(np.einsum("as,bsd->bad", w, extra[name])).reshape(-1, 3, 3, 18)
        for tag, group in DISTANCE.items():
            truth = ref[:, 2, group] - ref[:, 0, group]
            proportional = ref[:, 1, group] - ref[:, 0, group]
            err = online[:, :, 1:, group] - online[:, :, :1, group] - truth[None, :, None, :]
            pct = 100 * np.abs(err).sum((1, 3)) / np.abs(truth).sum()
            rows.append(
                dict(
                    bracket=name == "blocked",
                    distance=tag,
                    g4_matched=normalized_l1(proportional, truth),
                    matched=np.median(pct[:, 0]),
                    contact=np.median(pct[:, 1]),
                    lower=(pct[:, 1] < pct[:, 0]).sum(),
                )
            )
    return pd.DataFrame(rows)


def show_contacts():
    rates, cases = wipes()
    print("Trajectories, completion and coverage, recovered MBq")
    print(
        cases.query("source=='base'")
        .groupby("motion")
        .agg(
            n=("completed", "size"),
            ok=("completed", "sum"),
            coverage=("coverage", "median"),
            MBq=("recovered_MBq", "median"),
            speed_m_s=("mean_speed", "median"),
            max_imbalance_Bq=("max_balance_Bq", "max"),
        )
    )
    print("Rows with six detectors per range, change L (%)")
    subset = rates[rates.main & (rates.range != "fixed")]
    for group, data in subset.groupby("range"):
        print(group, len(data))
        for method in ("direct", "online", "refined", "g4"):
            print(
                method,
                [
                    (
                        k,
                        round(
                            normalized_l1(data[method + "_" + k + "_delta"], data.g4_contact_delta),
                            3,
                        ),
                    )
                    for k in MODELS[1:4]
                ],
            )
        g = data[[f"g4_batch{j}" for j in range(BATCHES)]].values
        z = np.abs(data.online_matched_delta.values[:, None] - g)
        d = z - np.abs(data.online_contact_delta.values[:, None] - g)
        print("Matched minus contact MAE vs each G4 batch (cps)", d.mean(0).round(3))
        print(
            "Geant4 change from redistributing the same residual (MAE cps)",
            np.abs(data.g4_matched_minus_contact).mean(),
        )
    panel = rates[(rates.main) & (rates.station.isin([R, W, P]))]
    print("Discard and transfer changes in cps (mean, conditional Geant4)")
    print(panel.groupby(["layout", "station"])[["g4_discard_delta", "g4_contact_delta"]].mean())
    for group, data in cases[cases.main].groupby("layout"):
        for p in (0.10, 0.30, 0.50):
            value = {m: (1 - p) * data[m + "_R"] + p * data[m + "_W"] for m in METHODS}

            print(
                group,
                len(data),
                p,
                "opposite direct / G4, online / G4",
                (value["direct"] * value["g4"] < 0).sum(),
                (value["online"] * value["g4"] < 0).sum(),
            )
        print(data[["direct_cross", "online_cross", "g4_cross"]].agg(["min", "max"]))
    values, edge, mismatches = stream_sensitivity(rates)
    print("Thirty additional online streams, fixed reference means")
    print(values.groupby(["motion", "range"]).agg(["min", "median", "max"]).round(3).to_string())
    print("Online signs differing from the Geant4 means", mismatches)
    better = values.contact < values.matched
    print("Count with smaller L", better.groupby(["motion", "range"]).sum())
    print(
        "Edge MAE plan and placed min, median, max (cps)",
        np.quantile(edge, [0, 0.5, 1], axis=1).round(3),
    )
    ordinary, ordinary_edge, signs = stream_sensitivity(rates, reference="analog")
    print("Ordinary Geant4 entries on the same showers, median L")
    print(ordinary.groupby(["motion", "range"]).median().round(3).to_string())
    better = ordinary.contact < ordinary.matched
    print("Count with smaller L", better.groupby(["motion", "range"]).sum())
    print("Edge MAE plan and placed (cps)", np.median(ordinary_edge, axis=1).round(3))
    print("Online signs differing from ordinary Geant4 entries", signs)
    print("Identical bracket-limited strokes, same coordinates, only photon paths change")
    print(obstruction().round(4).to_string(index=False))


def show_placements():
    table = placements()
    print("Geant4 offset vs nominal, center")
    print(
        table.query("group=='offset' and station==0")[
            ["name", "distance_m", "vs_nominal", "vs_nominal_half"]
        ].to_string(index=False)
    )
    for key, x in table[table.region != "other"].groupby(["group", "region"]):
        print(
            key,
            len(x),
            "MAE cps, plan/placed, each online then refined",
            np.round(
                [
                    (x[m + "_" + k] - x.g4_placed).abs().mean()
                    for m in ("online", "refined")
                    for k in ("plan", "placed")
                ],
                4,
            ),
        )
    edge = table.query("region=='fan' and group=='offset'")
    g = edge[[f"g4_batch{j}" for j in range(BATCHES)]].values
    reduction = (
        np.abs(edge.online_plan.values[:, None] - g)
        - np.abs(edge.online_placed.values[:, None] - g)
    ).mean(0)
    print("Edge MAE reduction vs each single G4 batch", reduction.round(4))
    park = basis("parked")
    nominal = read(HERE / "placement_states.npz")
    idx = nominal["key"].tolist().index("scatter_fit/nominal-count_feedback-00317")
    wall = nominal["final"][idx]
    activities = np.r_[wall, 20e6 - wall.sum(), DRUM][None, :]
    q = fold(park, activities)
    plan = fold(basis("plan"), activities)
    print(
        "Plan minus parked G4 rate at P, seed 317", interval(plan["g4"][:, 0, P] - q["g4"][:, 0, P])
    )


def off_axis(*, data=DATA):
    result = {}
    for step in (16, 24):
        x = basis(f"cross{step}", data=data)
        # Work monitor before dead time. No activity in the receiver.
        w = np.r_[x["initial"], 0, DRUM]
        g = x["reference"][:, :, R, :3]
        n = x["native"][:, :, R]
        result[step] = {
            "direct": n[..., 0] @ w,
            "online": n[0:1, :, 1] @ w,
            "refined": n[1:, :, 1] @ w,
            "g4": g.sum(-1) @ w,
            "g4_direct": g[..., 0] @ w,
        }
    np.testing.assert_array_equal(result[16]["direct"], result[24]["direct"])
    return result


def show_path():
    z = off_axis()
    for name, x in z[16].items():
        change = z[24][name] - x
        print(
            name,
            "R, change, relative %, half width",
            np.round(
                [
                    x.mean(),
                    change.mean(),
                    100 * change.mean() / x.mean(),
                    interval(change)[1] if len(change) == 6 else np.nan,
                ],
                4,
            ),
        )


if __name__ == "__main__":
    items = {
        "rooms": show_rooms,
        "wipes": show_contacts,
        "placement": show_placements,
        "path": show_path,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", nargs="?", choices=tuple(items) + ("all",), default="all")
    args = parser.parse_args()
    for name, fn in items.items():
        if args.section in ("all", name):
            fn()
