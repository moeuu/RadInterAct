"""Post hoc precision check at P for every completed pipe-gallery sequence.

Recompute only the two endpoints. Group by realized geometry and emitting
positions. Use a single 38 mm air probe, otherwise the same Geant4 transport,
source weights, background and dead time as the main comparison. All rows
sharing an initial state reuse the same batch, including in the site mean.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from intervention_transport import reference, save
from multisite_layout import MONITORS, SEEDS, layout
from multisite_reference import collect

BATCHES = 16
PROBE = MONITORS.index("P")


def histories(path, phase, displaced=False):
    if displaced:
        if path.endswith("/StoredActivity"):
            return 262_144
        return 256 if phase == "initial" and path.endswith("/DeconWorkSurface") else 128
    if path.endswith("/DeconWorkSurface"):
        return 4096 if phase == "initial" else 2048
    if path.endswith("/StoredActivity"):
        return 3_145_728
    if path.startswith("/World/Other"):
        return 1024
    raise ValueError(f"unexpected emitter in endpoint survey {path}")


def design(folder, displaced=False):
    jobs = {}
    labels = []
    for seed in SEEDS["B"]:
        items, rows, paths, _ = collect(folder / "missions", "B", seed)
        use = {}
        for r, name in enumerate(rows):
            branch, phase = name.split("/")
            if phase not in ("initial", "final") or branch + "/final" not in rows:
                continue
            use[r] = len(labels)
            labels.append(f"{seed}/{name}")
        for (path, geometry, key), (xyz, group, users) in items.items():
            for r, activity in users:
                if r not in use:
                    continue
                phase = rows[r].split("/")[1]
                n = histories(path, phase, displaced)
                job = jobs.setdefault((path, geometry, key, n), (xyz, group, []))
                job[2].append((use[r], activity))
    if not labels or len(set(labels)) != len(labels) or len(labels) % 2:
        raise ValueError("missing or duplicated endpoint in B")
    for a, b in zip(labels[::2], labels[1::2], strict=True):
        if a.replace("/initial", "/final") != b:
            raise ValueError("unpaired stages")
    return jobs, paths, labels


def run(folder, binary, workers, shift=0):
    tasks, paths, labels = design(folder, shift != 0)
    batches = 8 if shift else BATCHES
    start = {-1: 432_000_001, 0: 431_000_001, 1: 433_000_001}[shift]
    filename = {-1: "south", 0: "monitor", 1: "north"}[shift]
    scores = np.zeros((batches, len(labels), len(paths), 4))
    ids = np.full((len(labels), len(paths)), -1)
    seeds = start + 10007 * np.arange(len(tasks))[:, None] + 103 * np.arange(batches)
    counts = []
    p = layout("B").xyz[PROBE] + np.array([0, shift * 0.038, 0])
    with TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=workers) as pool:
        root = Path(tmp)
        pending = {}
        for i, ((_, geometry, _, n), (xyz, group, uses)) in enumerate(tasks.items()):
            geo = root / f"{i}.txt"
            other = [s for s in geometry.splitlines() if not s.startswith("probe ")]
            geo.write_text("\n".join(other) + "\nprobe " + " ".join(map(str, p)) + "\n")
            np.savetxt(root / f"{i}.tsv", np.c_[xyz, np.ones(len(xyz))], fmt="%.17g")
            counts.append(n * len(xyz))
            for r, _ in uses:
                if ids[r, group] != -1:
                    raise ValueError("duplicate emitter group")
                ids[r, group] = i
            for b in range(batches):
                job = pool.submit(
                    reference, binary, root, str(i), xyz, geo, seeds[i, b], n, probes_n=1
                )
                pending[job] = b, group, uses
        print(len(pending), "batches,", sum(counts) * batches, "photons", flush=True)
        for k, job in enumerate(as_completed(pending), 1):
            b, group, uses = pending[job]
            response = job.result()[:, 0]
            for r, a in uses:
                scores[b, r, group] = a @ response
            if k % batches == 0:
                print(k, "/", len(pending), flush=True)
    if (
        not np.isfinite(scores).all()
        or np.any(scores < 0)
        or np.any(scores[:, ids < 0] != 0)
        or np.any(scores[..., :3].sum((2, 3)) <= 0)
    ):
        raise ValueError("incomplete emitter record")
    save(
        folder / f"gallery_{filename}.npz",
        labels=labels,
        paths=paths,
        seeds=seeds,
        histories=counts,
        group_ids=ids,
        scores=scores,
        probe=p,
    )


def native(folder, selected=None):
    """Evaluate the same P, plus a one-radius displacement along either y direction.

    The two displaced virtual probes are a separate sensitivity calculation,
    never a replacement for P. The same streams follow the three branches
    of a given condition. Reproduce stream zero at P before changing seeds.
    """
    import json

    from multisite_layout import BRANCHES, HISTORIES, PHASES
    from multisite_precision import component_rates, replay_states

    probes = np.tile(layout("B").xyz[PROBE], (3, 1))
    dy = np.array([-0.038, 0.0, 0.038])
    probes[:, 1] += dy
    rows, labels = [], []
    # Matched streams at all probe positions, one range per declared emitter.
    with np.load(folder / "missions" / f"B_{SEEDS['B'][0]}_nominal.npz") as first:
        paths = json.loads(first["info"].item())["paths"]
    if len(paths) > 10:
        raise ValueError("source streams overlap the next replicate")
    seeds = (
        590_000_001
        + np.arange(3)[:, None, None] * 20_000_000
        + np.arange(BATCHES)[None, :, None] * 1_000_000
        + np.arange(len(paths))[None, None, :] * 100_000
    )
    if len(np.unique(seeds)) != seeds.size:
        raise ValueError("repeated stream")
    for i, seed in enumerate(SEEDS["B"]):
        if selected is not None and seed != selected:
            continue
        initial = None
        for branch in BRANCHES:
            file = folder / "missions" / f"B_{seed}_{branch}.npz"
            with np.load(file) as f:
                d = dict(f)
            m = json.loads(d["info"].item())
            if (m["layout"]["code"], m["seed"], m["branch"]) != ("B", seed, branch):
                raise ValueError("mismatched pipe-gallery trial")
            if m["paths"] != paths:
                raise ValueError("source order changed")
            if m["outcome"] != "complete":
                continue
            if tuple(w["stage"] for w in m["windows"]) != PHASES:
                raise ValueError("incomplete sequence")
            for k, _, transport, cfg, groups in replay_states(d, [(0, False), (4, False)]):
                ref = component_rates(transport, cfg, groups, probes, m["seeds"], HISTORIES)
                np.testing.assert_allclose(
                    ref[:, 1], d["components"][k, 0, :-1, PROBE], atol=1e-5, rtol=1e-6
                )
                if k == 0 and initial is not None:
                    np.testing.assert_array_equal(d["sources"][0], initial[0])
                    np.testing.assert_array_equal(d["geometry"][0], initial[1])
                    values = initial[2]
                else:
                    values = np.stack(
                        [
                            component_rates(transport, cfg, groups, probes, s, HISTORIES * 8)
                            for s in seeds[i]
                        ]
                    )
                    if k == 0:
                        initial = d["sources"][0], d["geometry"][0], values
                rows.append(values)
                labels.append(f"{seed}/{branch}/{PHASES[k]}")
                print("native", labels[-1], flush=True)
    if not labels or len(labels) % 2:
        raise ValueError("missing completed pairs")
    save(
        folder / ("gallery_native.npz" if selected is None else f"gallery_native_{selected}.npz"),
        labels=labels,
        probes=probes,
        seeds=seeds,
        scores=np.stack(rows, axis=1),
        histories=HISTORIES * 8,
    )


def merge_native(folder):
    """Assemble per-condition replays in the same order as a single-host run."""
    labels, scores, setup = [], [], {}
    for seed in SEEDS["B"]:
        with np.load(folder / f"gallery_native_{seed}.npz") as run:
            for key in ("probes", "seeds", "histories"):
                np.testing.assert_array_equal(setup.setdefault(key, run[key]), run[key])
            names = run["labels"].tolist()
            if not all(n.startswith(f"{seed}/") for n in names):
                raise ValueError("unexpected execution in gallery replay")
            labels.extend(names)
            scores.append(run["scores"])
    save(
        folder / "gallery_native.npz", labels=labels, scores=np.concatenate(scores, axis=1), **setup
    )


def net_intervals(folder):
    """Intervals for fixed configurations, with shared batch responses kept together."""
    import pandas as pd
    from multisite_analysis import balanced, reference_rates
    from scipy.stats import t

    changes = pd.read_csv(folder / "changes.csv").query("comparison == 'net'")
    for site in ("A", "F", "B", "C"):
        x = changes[changes.site == site]
        group = []
        for seed in x.seed.unique():
            with np.load(folder / "reference" / f"{site}_{seed}.npz") as g:
                np.testing.assert_array_equal(g["probes"], layout(site).xyz)
                labels = g["labels"].tolist()
                _, batch = reference_rates(g)
            pairs = []
            for name in x[x.seed == seed].branch.unique():
                pre, post = (labels.index(f"{name}/{state}") for state in ("initial", "final"))
                pairs.append(batch[:, post, :3] - batch[:, pre, :3])
            group.append(np.mean(pairs, axis=0))
        draws = np.mean(group, axis=0)
        hw = t.ppf(0.975, len(draws) - 1) * draws.std(0, ddof=1) / np.sqrt(len(draws))
        for j, p in enumerate(MONITORS[:3]):
            points = x[x.probe == p]
            values = balanced(points.assign(mae=abs(points.error)), ["live", "geant4", "mae"])
            yield dict(
                site=site,
                probe=p,
                completed=len(points),
                **values.to_dict(),
                geant4_halfwidth=hw[j],
            )


def summary(folder):
    """Separate source transport uncertainty from the spread of 20 s counts."""
    import pandas as pd
    from multisite_analysis import rate
    from scipy.stats import t

    print(pd.DataFrame(net_intervals(folder)).round(5).to_string(index=False))
    with (
        np.load(folder / "gallery_monitor.npz") as g,
        np.load(folder / "gallery_native.npz") as native,
    ):
        np.testing.assert_array_equal(g["labels"], native["labels"])
        np.testing.assert_array_equal(g["probe"], native["probes"][1])
        locations = native["probes"]
        labels = g["labels"]
        raw = g["scores"][..., :3].sum((2, 3))
        high = native["scores"].sum(2)
        pairs = g["labels"].tolist()[::2]
    if raw.shape != (BATCHES, len(labels)) or high.shape != (BATCHES, len(labels), 3):
        raise ValueError("incomplete gallery batches")
    names = [(int(s), b) for s, b, _ in (v.split("/") for v in pairs)]
    order = pd.MultiIndex.from_tuples(names, names=["seed", "branch"])
    changes = pd.read_csv(folder / "changes.csv").query(
        "site=='B' and probe=='P' and comparison=='net'"
    )
    station = pd.read_csv(folder / "rates.csv").query("site=='B' and probe=='P'")
    tab = changes.set_index(["seed", "branch"]).loc[order, ["live", "geant4", "halfwidth"]].copy()
    for k in ("initial", "final"):
        subset = station[station.stage == k].set_index(["seed", "branch"]).loc[order]
        tab[k] = subset.live
        tab[k + "_counts"] = subset.counts
        tab[k + "_direct"] = subset.direct
    np.testing.assert_allclose(tab.final - tab.initial, tab.live, atol=1e-7)
    tab["sd_20s_cps"] = np.sqrt((tab.initial + tab.final) / 20)
    tab["corrected"] = (tab.final_direct - tab.initial_direct) * tab.initial / tab.initial_direct
    np.testing.assert_allclose(
        tab.corrected - tab.geant4,
        changes.set_index(["seed", "branch"]).loc[order].gain_error,
        atol=1e-7,
    )
    # Seven additional streams were recorded in the main study. Pair the
    # initial and final responses before computing the sampling interval.
    # Both endpoints are static, unlike the survey with a load on the pad.
    primary = []
    for seed, branch in names:
        with np.load(folder / "missions" / f"B_{seed}_{branch}.npz") as d:
            np.testing.assert_array_equal(d["probes"][PROBE], locations[1])
            rates = rate(d["components"][[0, -1], :, :-1, PROBE].sum(axis=2))
        primary.append(rates[1] - rates[0])
    primary = np.array(primary)
    if primary.shape != (len(tab), 8):
        raise ValueError("incomplete primary streams")
    # The live estimate integrates 21 samples. The transport streams use the midpoint.
    tab["live_minus_midpoint"] = tab.live - primary[:, 0]
    tab["primary_positive"] = (primary > 0).sum(axis=1)
    tab["primary_negative"] = (primary < 0).sum(axis=1)
    tab["primary_mean"] = primary.mean(axis=1)
    tab["primary_hw"] = t.ppf(0.975, 7) * primary.std(axis=1, ddof=1) / np.sqrt(8)
    # One equal weight per initial condition; keep shared transport results
    # in the same batch before estimating the variance of that mean.
    weight = 1 / (
        tab.index.get_level_values("seed").nunique()
        * tab.groupby(level="seed").live.transform("size").to_numpy()
    )
    np.testing.assert_allclose(weight.sum(), 1)

    def summarize(raw, tag):
        data = rate(raw)
        contrast = data[:, 1::2] - data[:, ::2]
        central = rate(raw.mean(0))
        change = central[1::2] - central[::2]

        def interval(x):
            return x.std(axis=0, ddof=1) / np.sqrt(len(x)) * t.ppf(0.975, len(x) - 1)

        tab[tag] = change
        tab[tag + "_hw"] = interval(contrast)
        print(
            tag,
            "mean and MC half-width",
            weight @ change,
            interval(contrast @ weight),
            "resolved",
            int((abs(change) > interval(contrast)).sum()),
        )

    summarize(raw, "extra_g4")
    for j, name in enumerate(("ri_south", "ri_center", "ri_north")):
        summarize(high[:, :, j], name)
    for j, label in ((0, "south"), (2, "north")):
        path = folder / f"gallery_{label}.npz"
        if not path.is_file():
            continue
        with np.load(path) as alt:
            np.testing.assert_array_equal(alt["labels"], labels)
            np.testing.assert_array_equal(alt["probe"], locations[j])
            summarize(alt["scores"][..., :3].sum((2, 3)), "g4_" + label)
    tab["extra_resolved"] = abs(tab.extra_g4) > tab.extra_g4_hw
    tab["opposite_live"] = tab.extra_g4 * tab.live < 0
    for field in ("corrected", "live", "ri_center"):
        print(field, "MAE against additional Geant4", weight @ abs(tab[field] - tab.extra_g4))
    print(tab.round(4).to_string())
    tmp = folder / "gallery_summary.part.csv"
    tab.to_csv(tmp, float_format="%.10g")
    tmp.replace(folder / "gallery_summary.csv")


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("folder", type=Path)
    mode = arg.add_mutually_exclusive_group(required=True)
    mode.add_argument("--flight1", type=Path)
    mode.add_argument(
        "--displaced",
        type=Path,
        help="One-probe binary for two adjacent positions, evaluated separately",
    )
    mode.add_argument("--native", action="store_true")
    mode.add_argument("--merge-native", action="store_true")
    arg.add_argument("--jobs", type=int, default=10)
    mode.add_argument("--summary", action="store_true")
    arg.add_argument(
        "--seed",
        type=int,
        choices=SEEDS["B"],
        help="Replay a single condition on its original host",
    )
    args = arg.parse_args()
    if args.seed is not None and not args.native:
        arg.error("--seed requires --native")
    if args.merge_native:
        merge_native(args.folder)
    elif args.summary:
        summary(args.folder)
    elif args.displaced:
        for shift in (-1, 1):
            run(args.folder, args.displaced.resolve(), args.jobs, shift)
    elif args.native:
        native(args.folder, args.seed)
    else:
        run(args.folder, args.flight1.resolve(), args.jobs)
