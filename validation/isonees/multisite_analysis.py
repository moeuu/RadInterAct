"""Report fixed-window changes and matched deviations without pooling sites.

Rows are repeated readings, not independent robot executions. Equal-weight
means are formed in the order detector, branch, initial configuration.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from multisite_layout import BRANCHES, DISTURBED_LANES, HISTORIES, MONITORS, SEEDS
from multisite_reference import BATCHES
from multisite_state import verify
from scipy.stats import t

CONTRASTS = {
    "wipe": ("initial", "stored"),
    "screen": ("stored", "shield"),
    "second": ("shield", "final"),
    "net": ("initial", "final"),
    "lift": ("initial", "held"),
    "delivery": ("held", "stored"),
}
REGIONS = {
    "all": MONITORS,
    "work": ("R", "R-", "R+"),
    "transect": MONITORS[5:],
    "edges": ("edge-", "edge+"),
    **{key: (key,) for key in MONITORS[:3]},
}
TRAPEZOID = np.r_[0.5, np.ones(19), 0.5] / 20
T95 = t.ppf(0.975, BATCHES - 1)


def rate(source):
    u = source + 2.0
    return u / (1 + 1e-6 * u)


def linear(gross):
    return gross / (1 - 1e-6 * gross) - 2.0


def average(seconds):
    return np.einsum("...td,t->...d", seconds, TRAPEZOID)


def halfwidth(values):
    return T95 * np.std(values, axis=0, ddof=1) / np.sqrt(BATCHES)


def reference_rates(g, analog=False):
    # The repeated pad coordinates were scored separately. All other
    # components are static across a window. Average reference kernels
    # before dead time, then integrate over the 20 s window.
    pad_index = [j for j, path in enumerate(g["paths"]) if path.endswith("/RetainedActivity")]
    group = g["scores"].copy()
    group[:, :, pad_index] = 0
    paths = group.sum(axis=2)[:, :, None, :, :] + g["pad"]
    sources = paths[..., 3] if analog else paths[..., :3].sum(axis=-1)
    if len(sources) != BATCHES or sources.shape[1:] != (len(g["labels"]), 21, group.shape[3]):
        raise ValueError("reference dimension mismatch")
    return average(rate(sources.mean(axis=0))), average(rate(sources))


def pooled_change(components, first, second, amounts):
    """Change in gross rate if the second load were put at the first emission point."""
    a, b = amounts
    if not (np.isfinite([a, b]).all() and a > 0 and b >= 0):
        raise ValueError("invalid cartridge activities")
    total = components.sum(axis=-2)
    return rate(total - components[..., second, :] + components[..., first, :] * (b / a)) - rate(
        total
    )


def compare_pair(a, b, windows):
    # One row per snapshot, but 21 samples per window in the live time series.
    for key in ("sources", "plate", "residual", "geometry", "live", "station", "readings"):
        n = windows * (21 if key == "readings" else 1)
        if min(len(a[key]), len(b[key])) < n or not np.array_equal(a[key][:n], b[key][:n]):
            return False
    return True


def load_trial(file, code, seed, branch):
    with np.load(file, allow_pickle=False) as arr:
        trial = dict(arr)
    meta = json.loads(trial["info"].item())
    if (
        meta["layout"]["code"],
        meta["seed"],
        meta["branch"],
        meta["layout"]["pilot"],
        meta["histories"],
        meta["disturbed_lanes"],
    ) != (code, seed, branch, False, HISTORIES, DISTURBED_LANES):
        raise ValueError("unexpected conditions")
    return trial, meta


def metrics(d, info):
    checks = verify(d, info)
    events = info["events"]
    endpoints = {w["stage"]: i for i, w in enumerate(info["windows"])}
    q = info["reports"]
    placed = info["placement"]
    result = dict(
        outcome=info["outcome"],
        windows=len(endpoints),
        n_faces=len(d["initial"]),
        time_s=info["duration"],
        mobile_m=info["mobile_m"],
        carrier_m=info["carrier_m"],
        mass_kg=info["mass"],
        dock_retries=sum(e[0] == "redock" for e in events),
        release_reached=placed.get("offset_reached"),
        placement_mm=(
            1000 * placed["placement_error_m"]
            if placed.get("placement_error_m") is not None
            else None
        ),
    )
    if info["outcome"] != "complete":
        last = events[-2] if events[-1][0] == "stopped" else events[-1]
        result["last_event"] = last[0]
        if last[0] == "base" and not last[4]:
            result["stop_reason"] = last[-1]
            # Preserve the measured angle beyond the three-decimal log
            # message. These are the final commanded poses on the two legs.
            wx, wy, _ = info["layout"]["receiver"]
            if info["outcome"] == "return" and last[2:4] == [-10.6, -1.1]:
                result["stop_heading_error_rad"] = abs(
                    last[5][2] - np.deg2rad(info["layout"]["yaw"])
                )
            if info["outcome"] == "carry" and np.allclose(last[2:4], [wx - 0.74, wy]):
                result["stop_heading_error_rad"] = abs(last[5][2])
    for j, rep in enumerate(q, 1):
        result.update(
            {
                f"coverage{j}": rep["coverage_fraction"],
                f"removed{j}_mbq": rep["removed_activity_bq"] / 1e6,
                f"contact{j}": rep["success"],
                f"force{j}_n": rep["mean_loaded_pad_force_n"],
            }
        )
    for label, i in endpoints.items():
        if label in ("shield", "final"):
            result[label + "_dy_mm"] = 1000 * (d["plate"][i, 1] - info["layout"]["target"][1])
    return dict(**result, **checks)


def analyze_set(folder, code, seed):
    with np.load(folder / "reference" / f"{code}_{seed}.npz", allow_pickle=False) as g:
        reference, batches = reference_rates(g)
        analog, _ = reference_rates(g, True)
        wall = g["paths"].tolist().index("/World/DeconWorkSurface")
        receiver = [j for j, key in enumerate(g["paths"]) if key.endswith("/StoredActivity")]
        if len(receiver) != 2:
            raise ValueError("missing storage sources")
        total_only = rate(
            (
                g["scores"][..., :3].sum((2, 4))
                - g["scores"][:, :, wall, :, :3].sum(-1)
                + g["wall_total_only"]
            ).mean(0)
        )
        labels = g["labels"].tolist()
        pos = g["probes"]
        paths = g["paths"].tolist()
        # Compare contributions at a common instant, before electronic losses.
        # The stored pad score averages over time. Use its midpoint like the
        # other emitters for this breakdown, never for the primary window rate.
        pad = [j for j, key in enumerate(paths) if key.endswith("/RetainedActivity")]
        other = [j for j in range(len(paths)) if j not in (wall, *pad, *receiver)]
        gscore = g["scores"][..., :3].sum(-1)
        group_rates = gscore.mean(0)
        pad_rates = g["pad"][:, :, 10, :, :3].sum(-1).mean(0)
        refseeds = g["seeds"]
        history = int(g["histories"].sum() * BATCHES)
    d0 = None
    visits, changes, comparisons, missions, variations = [], [], [], [], []
    nominal = {}
    for branch in BRANCHES:
        d, m = load_trial(folder / "missions" / f"{code}_{seed}_{branch}.npz", code, seed, branch)
        head = dict(site=code, seed=seed, branch=branch)
        if m["paths"] != paths:
            raise ValueError("source order")
        np.testing.assert_array_equal(d["probes"], pos)
        e = metrics(d, m)
        names = [w["stage"] for w in m["windows"]]
        shared = True
        if d0 is None:
            d0 = d
            first_names = names
        else:
            for key in ("initial", "efficiency", "triangles", "probes"):
                np.testing.assert_array_equal(d0[key], d[key])
            if len(d["commands"]) and len(d0["commands"]):
                np.testing.assert_array_equal(d0["commands"][0, 0], d["commands"][0, 0])
            if branch == "release":
                stages = ["initial", "held", "stored"]
                shared = first_names[:3] == names[:3] == stages and compare_pair(d0, d, 3)
                e["matched_preplacement"] = shared
            else:
                shared = first_names[:1] == names[:1] == ["initial"] and compare_pair(d0, d, 1)
                e["matched_initial"] = shared
        missions.append(dict(**head, **e))
        states = d["readings"].reshape(len(names), 21, -1)
        n = len(m["monitors"])
        live = average(states[:, :, 5 : 5 + n])
        direct = average(states[:, :, 6 + n : 6 + 2 * n])
        source = d["components"][:, :, :-1].sum(2)
        streams = rate(source)
        np.testing.assert_allclose(streams[:, 0], d["fresh"], atol=1e-8, rtol=1e-10)
        uniform = rate(source - d["components"][:, :, wall] + d["components"][:, :, -1])
        gidx = [labels.index(branch + "/" + name) for name in names]
        for j, label in enumerate(names):
            g = gidx[j]
            idx = np.r_[0, d["sizes"][j].cumsum()]
            cargo = np.array([rows[:, 3].sum() for rows in np.split(d["sources"][j], idx[1:-1])])
            native = d["components"][j, 0, :-1]
            pool = gpool = hw = [None] * n
            if label == "final":
                first, second = [
                    paths.index(f"/World/Cartridge{key}/StoredActivity") for key in "AB"
                ]
                mass = cargo[[first, second]]
                pool = pooled_change(native, first, second, mass)
                scored = gscore[:, g]
                gpool = pooled_change(scored.mean(0), first, second, mass)
                hw = halfwidth(pooled_change(scored, first, second, mass))
            for p, probe in enumerate(m["monitors"]):
                visits.append(
                    dict(
                        **head,
                        stage=label,
                        probe=probe,
                        wall_mbq=cargo[wall] / 1e6,
                        pad_mbq=cargo[pad].sum() / 1e6,
                        case_mbq=cargo[receiver].sum() / 1e6,
                        pooled_minus_separate_cps=pool[p],
                        g4_pooled_minus_separate_cps=gpool[p],
                        g4_pooled_halfwidth=hw[p],
                        mid_wall_cps=native[wall, p],
                        mid_pad_cps=native[pad, p].sum(),
                        mid_case_cps=native[receiver, p].sum(),
                        mid_other_cps=native[other, p].sum(),
                        g4_mid_wall_cps=group_rates[g, wall, p],
                        g4_mid_pad_cps=pad_rates[g, p],
                        g4_mid_case_cps=group_rates[g, receiver, p].sum(),
                        g4_mid_other_cps=group_rates[g, other, p].sum(),
                        counts=m["windows"][j]["counts"][p + 1],
                        live=live[j, p],
                        direct=direct[j, p],
                        midpoint=d["live"][j, p],
                        geant4=reference[g, p],
                        halfwidth=halfwidth(batches[:, g, p]),
                        analog=analog[g, p],
                        error=live[j, p] - reference[g, p],
                    )
                )
        for comparison, (start, stop) in CONTRASTS.items():
            if start not in names or stop not in names:
                continue
            a, b = names.index(start), names.index(stop)
            u, v = gidx[a], gidx[b]
            change = live[b] - live[a]
            transport = reference[v] - reference[u]
            batch = batches[:, v] - batches[:, u]
            half = halfwidth(batch)
            dchange = direct[b] - direct[a]
            correction = dchange * (live[a] / direct[a])
            frozen = rate(linear(direct[b]) + linear(live[a]) - linear(direct[a])) - live[a]
            if branch == "nominal":
                nominal[comparison] = (change, transport, batch)
            elif (
                shared
                and comparison in nominal
                and (branch, comparison) in [("contact", "wipe"), ("release", "screen")]
            ):
                rn, gn, bn = nominal[comparison]
                radius = halfwidth(batch - bn)
                for p, probe in enumerate(m["monitors"]):
                    ri, gt = change[p] - rn[p], transport[p] - gn[p]
                    comparisons.append(
                        dict(
                            **head,
                            comparison=comparison,
                            probe=probe,
                            nominal=rn[p],
                            disturbed=change[p],
                            live=ri,
                            geant4=gt,
                            halfwidth=radius[p],
                            resolved=abs(gt) > radius[p],
                            agree=ri * gt > 0,
                            error=ri - gt,
                        )
                    )
            # Static endpoints only. The additional native streams use the
            # window midpoint and thus cannot represent a moving loaded pad.
            if "held" not in (start, stop):
                rep = streams[b] - streams[a]
                receiver_change = (
                    rate(
                        source[a]
                        + d["components"][b][:, receiver].sum(axis=1)
                        - d["components"][a][:, receiver].sum(axis=1)
                    )
                    - streams[a]
                )
                for p, probe in enumerate(m["monitors"]):
                    for k in range(len(rep)):
                        variations.append(
                            dict(
                                **head,
                                comparison=comparison,
                                probe=probe,
                                stream=k,
                                delta=rep[k, p],
                                error=rep[k, p] - transport[p],
                            )
                        )
            for p, probe in enumerate(m["monitors"]):
                changes.append(
                    dict(
                        **head,
                        comparison=comparison,
                        probe=probe,
                        live=change[p],
                        geant4=transport[p],
                        halfwidth=half[p],
                        resolved=abs(transport[p]) > half[p],
                        agree=change[p] * transport[p] > 0,
                        error=change[p] - transport[p],
                        pre_error=live[a, p] - reference[u, p],
                        post_error=live[b, p] - reference[v, p],
                        direct_error=dchange[p] - transport[p],
                        gain_error=correction[p] - transport[p],
                        frozen_error=frozen[p] - transport[p],
                        proportional_error=(
                            uniform[b, 0, p] - uniform[a, 0, p] - transport[p]
                            if comparison == "wipe"
                            else None
                        ),
                        g4_proportional_error=(
                            total_only[v, p] - total_only[u, p] - transport[p]
                            if comparison == "wipe"
                            else None
                        ),
                        receiver_error=(
                            receiver_change[0, p] - transport[p] if comparison == "screen" else None
                        ),
                        analog_error=change[p] - (analog[v, p] - analog[u, p]),
                    )
                )
    print(
        code,
        seed,
        "histories",
        history,
        "max state discrepancy",
        max(row["fresh_cps"] for row in missions),
        "unsupported hits",
        sum(row["unsupported"] for row in missions),
        flush=True,
    )
    return (missions, visits, changes, comparisons, variations), refseeds, history


def balanced(group, columns):
    # One row per measure and (seed, branch, detector). Do not count
    # detectors, histories, or reused branches as independent samples.
    return group.groupby(["seed", "branch"])[columns].mean().groupby("seed").mean().mean()


def summarize(frame, variations=None):
    rows = []
    costs = [k for k in frame if k.endswith("error")]
    scored = frame.copy()
    scored["bias"] = scored["error"]
    scored["mean_abs_g4"] = abs(scored["geant4"])
    scored[costs] = scored[costs].abs()
    for (site, comparison), part in scored.groupby(["site", "comparison"], sort=False):
        regions = {**REGIONS, "S": ("S",), "T": ("T",)} if site == "F" else REGIONS
        for region, columns in regions.items():
            cells = part.loc[part.probe.isin(columns)]
            row = dict(
                site=site,
                comparison=comparison,
                region=region,
                n_init=cells.seed.nunique(),
                n_exec=len(cells) // len(columns),
                n_point=len(cells),
                resolved=int(cells.resolved.sum()),
                correct=int((cells.resolved & cells.agree).sum()),
                median_half=cells.halfwidth.median(),
                max_error=cells.error.max(),
            )
            if variations is not None:
                sample = variations[
                    (variations.site == site)
                    & (variations.comparison == comparison)
                    & variations.probe.isin(columns)
                ].copy()
                if len(sample):
                    sample["error"] = sample.error.abs()
                    mae = (
                        sample.groupby(["stream", "seed", "branch"])
                        .error.mean()
                        .groupby(["stream", "seed"])
                        .mean()
                        .groupby("stream")
                        .mean()
                    )
                    row.update(
                        zip(("q25", "median", "q75"), mae.quantile([0.25, 0.5, 0.75]), strict=True)
                    )
            fields = ["live", "geant4", "bias", "mean_abs_g4"] + costs
            stat = balanced(cells, fields)
            for key, value in stat.items():
                row[key.replace("error", "mae")] = value
            rows.append(row)
    return pd.DataFrame(rows)


def analyze(folder, pairs=None):
    tables = [[] for _ in range(5)]
    seeds = []
    histories = 0
    for code, group in SEEDS.items():
        for seed in group:
            if pairs and f"{code}_{seed}" not in pairs:
                continue
            values, used, n = analyze_set(folder, code, seed)
            seeds.extend(used.ravel())
            histories += n
            for data, rows in zip(tables, values, strict=True):
                data.extend(rows)
    if len(set(seeds)) != len(seeds):
        raise ValueError("reference stream reuse between source groups")
    missions, visits, changes, disturbed, variations = map(pd.DataFrame, tables)
    print("Geant4 primaries", histories)
    print(missions.groupby(["site", "outcome"]).size().to_string())
    print(
        "matched after collection",
        missions.query("branch=='release'").matched_preplacement.tolist(),
    )
    results = {
        "executions": missions,
        "rates": visits,
        "changes": changes,
        "disturbances": disturbed,
        "summary": summarize(changes, variations),
        "paired": summarize(disturbed),
    }
    if pairs:
        print(results["summary"].query("region=='all'").to_string(index=False))
        return results
    for title, table in results.items():
        part = folder / (title + ".part.csv")
        table.to_csv(part, index=False, float_format="%.10g")
        part.replace(folder / (title + ".csv"))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("pairs", nargs="*")
    args = ap.parse_args()
    analyze(args.folder, args.pairs)
