"""Compare removal maps from new physical wipes at paired detector locations.

No ray hit is invented on replay. Changes in the mesh only require new
emission columns. Probe and receiver locations and material solids do not move.
"""

import json
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from intervention_summary import DISTANCE, basis, fold, inventories, read
from intervention_transport import geometry_text, native, reference, save, scene
from scipy.stats import t
from sweep_design import DOCK_TRIALS

SEEDS = (641, 719, 863)
PAIR_SEEDS = {k: SEEDS for k in ("matched", "dense", "dense_adjust", "face_matched", "face_fine")}
PAIR_SEEDS["dock_transfer"] = tuple(DOCK_TRIALS)


def build_grid(destination, grid, binary, jobs):
    dest = destination / f"columns_{grid}.npz"
    if dest.exists():
        return
    raw = basis("rooms")
    trial = read(
        destination / ("face_grid" if grid == 192 else "convergence") / f"grid{grid}_421.npz"
    )
    origins = trial["centroids"]
    k = {24: 13312, 96: 1024, 192: 256}[grid]
    with TemporaryDirectory() as td:
        work = Path(td)
        geo = work / "geo.txt"
        with scene("rooms", work) as (sim, _, _):
            assert geometry_text(sim, raw["xyz"]) == str(raw["geometry"])
            geo.write_text(str(raw["geometry"]))
            np.savetxt(work / "wall.tsv", np.c_[origins, np.ones(len(origins))], fmt="%.16g")
            seeds = 57285021 + grid * 10001 + np.arange(6) * 103

            def score(s):
                result = reference(binary, work, "wall", origins, geo, int(s), k)
                print("scored mesh", grid, s, flush=True)
                return result

            n = np.stack(
                [
                    native(sim, raw["xyz"], origins, int(s), int(h), 2)
                    for s, h in zip(raw["native_seeds"], raw["native_budget"], strict=True)
                ]
            )
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                g = np.stack(list(pool.map(score, seeds)))
        save(
            dest,
            site_xyz=np.vstack((origins, raw["site_xyz"][-2:])),
            initial=trial["initial"],
            reference=np.concatenate((g, raw["reference"][:, -2:]), axis=1),
            native=np.concatenate((n, raw["native"][:, -2:]), axis=1),
            per_site=k,
            reference_seeds=seeds,
            native_seeds=raw["native_seeds"],
            xyz=raw["xyz"],
        )


def common_grid(trace):
    # Integrate disjoint physical cells in a fixed frame for all four grids.
    idx = np.floor((trace["centroids"][:, 1:] - [0.44, 0.87]) / [0.03, 0.04]).astype(int)
    if np.any(idx < 0) or np.any(idx >= [24, 14]):
        raise ValueError("outside the common wall")
    return np.bincount(idx[:, 1] * 24 + idx[:, 0], weights=trace["remaining"], minlength=24 * 14)


def summarize(path):
    @lru_cache(None)
    def get(layout, n):
        if n == 48:
            return basis(layout)
        return read(path / f"columns_{n}.npz")

    contacts = []
    rows = []
    compare = {}
    refgrid = common_grid(read(path / "convergence" / "base_421.npz"))
    for panel in [
        "pilot",
        "calibrate",
        "matched",
        "convergence",
        "refine",
        "dense",
        "dense_adjust",
        "face_grid",
        "face_pilot",
        "face_matched",
        "face_fine",
        "dock_transfer",
    ]:
        for f in sorted((path / panel).glob("*.npz")):
            if ".part." in f.name:
                continue
            trace = read(f)
            info = json.loads(trace["info"].item())
            cfg = info["setting"]
            report = info["report"]
            name = cfg["name"]
            raw = get(info["layout"], cfg["cells"])
            np.testing.assert_allclose(raw["initial"], trace["initial"], rtol=1e-9, atol=1e-7)
            np.testing.assert_allclose(raw["site_xyz"][:-2], trace["centroids"], atol=1e-6)
            np.testing.assert_allclose(
                trace["remaining"],
                trace["initial"]
                * np.exp(-trace["kappa"] * trace["efficiency"] * trace["exposure"]),
                atol=1e-6,
            )
            result = fold(raw, inventories(trace["initial"], trace["remaining"] / trace["initial"]))
            mbq = (trace["initial"] - trace["remaining"]).sum() / 1e6
            np.testing.assert_allclose(trace["clock"][-1, 6], mbq * 1e6, atol=1e-6)
            delta = {m: x[:, 1:] - x[:, :1] for m, x in result.items()}
            tag = dict(panel=panel, case=name, seed=info["seed"], layout=info["layout"])
            row = dict(
                **tag,
                success=report["success"],
                reason=report["failure_reason"],
                mesh=cfg["cells"],
                dock_target_y=cfg["dock_y"],
                dock_actual_y=info["dock"][1],
                rays=None if cfg.get("face_sampling") else cfg["rays"],
                sampling="centroid" if cfg.get("face_sampling") else "pad",
                gap_mm=cfg["gap_mm"],
                hz=cfg["hz"],
                duration_s=(trace["clock"][-1, 0] - trace["clock"][0, 0]) / cfg["hz"],
                elapsed_s=info["wall_time_s"],
                coverage=report["coverage_fraction"],
                # Non-overlapping UV area. The slightly overlapping margins
                # on the visual triangles keep the raster free of cracks.
                cell_area_m2=0.72 * 0.56 / (2 * cfg["cells"] * (cfg["cells"] * 28 // 48)),
                treated_area_m2=np.count_nonzero(trace["exposure"] > 0)
                * 0.72
                * 0.56
                / (2 * cfg["cells"] * (cfg["cells"] * 28 // 48)),
                faces=len(trace["initial"]),
                removed_mbq=mbq,
                peak_n=trace["treatment"][:, 3].max(),
                residual_l1_mbq=np.abs(common_grid(trace) - refgrid).sum() / 1e6
                if cfg["fixed_efficiency"]
                else np.nan,
            )
            g4 = delta["g4"][:, 2]
            target = g4.mean(0)
            row.update(R=target[4], W=target[2], P=target[0])
            for where, i in DISTANCE.items():
                row[where + "_g4_cps"] = target[i].mean()
                for j, label in [(1, "proportional"), (2, "contact")]:
                    row[where + "_" + label + "_L"] = (
                        100
                        * np.abs(delta["online"][0, j, i] - target[i]).sum()
                        / np.abs(target[i]).sum()
                    )
            contacts.append(row)
            for i in range(18):
                rows.append(
                    dict(
                        **tag,
                        probe=i,
                        g4_before=result["g4"][:, 0, i].mean(),
                        g4_after=result["g4"][:, 3, i].mean(),
                        reference=target[i],
                        g4_half95=t.ppf(0.975, 5) * g4[:, i].std(ddof=1) / np.sqrt(6),
                        proportional=delta["online"][0, 1, i],
                        contact=delta["online"][0, 2, i],
                        refined=delta["refined"][:, 2, i].mean(),
                    )
                )
            if info["seed"] in PAIR_SEEDS.get(panel, ()):
                compare[panel, info["seed"], name] = (mbq, delta)
    pd.DataFrame(contacts).to_csv(path / "wipes.csv", index=False, float_format="%.10g")
    pd.DataFrame(rows).to_csv(path / "wipe_probes.csv", index=False, float_format="%.10g")
    diffs = []
    contrasts = []
    probe_positions = basis("rooms")["xyz"]
    # Compare the four commands on identical geometry. Keep the steel bracket
    # out of the equal-geometry denominator, with its own paired control.
    for panel, seeds in PAIR_SEEDS.items():
        for seed in seeds:
            for a, b in [
                *combinations(("left", "right", "center", "rapid"), 2),
                ("left", "bracket"),
            ]:
                if panel == "dense_adjust" and (a, b) != ("left", "right"):
                    continue
                first = "dense" if panel == "dense_adjust" else panel
                if (first, seed, a) not in compare or (panel, seed, b) not in compare:
                    continue
                (ma, x), (mb, y) = compare[first, seed, a], compare[panel, seed, b]
                pct = 200 * abs(ma - mb) / (ma + mb)
                for where, p in DISTANCE.items():
                    g = x["g4"][:, 2, p] - y["g4"][:, 2, p]
                    avg = g.mean(0)
                    ref = x["online"] - y["online"]
                    if (a, b) == ("left", "right"):
                        for offset, probe in enumerate(range(p.start, p.stop)):
                            contrasts.append(
                                dict(
                                    panel=panel,
                                    seed=seed,
                                    where=where,
                                    probe=probe,
                                    y_m=float(probe_positions[probe, 1]),
                                    z_m=float(probe_positions[probe, 2]),
                                    reference=avg[offset],
                                    half95=t.ppf(0.975, 5) * g[:, offset].std(ddof=1) / np.sqrt(6),
                                    proportional=ref[0, 1, probe],
                                    contact=ref[0, 2, probe],
                                )
                            )
                    diffs.append(
                        dict(
                            panel=panel,
                            seed=seed,
                            a=a,
                            b=b,
                            where=where,
                            mbq_a=ma,
                            mbq_b=mb,
                            diff_pct=pct,
                            matched=(pct <= 2 and b != "bracket"),
                            g4_mae=np.abs(avg).mean(),
                            max_cps=np.abs(avg).max(),
                            resolved=(
                                np.abs(avg)
                                > t.ppf(0.975, 5) * np.std(g, axis=0, ddof=1) / np.sqrt(6)
                            ).sum(),
                            proportional_mae=np.abs(ref[0, 1, p] - avg).mean(),
                            contact_mae=np.abs(ref[0, 2, p] - avg).mean(),
                            refined_mae=np.abs(
                                (x["refined"][:, 2, p] - y["refined"][:, 2, p]).mean(0) - avg
                            ).mean(),
                        )
                    )
    if contrasts:
        pd.DataFrame(contrasts).to_csv(
            path / "wipe_contrast.csv", index=False, float_format="%.10g"
        )
    df = pd.DataFrame(diffs)
    if len(df):
        df.to_csv(path / "wipe_pairs.csv", index=False, float_format="%.10g")
        print(df.query('a=="left" and b=="right"').round(5).to_string(index=False))
        print(
            df[df.matched]
            .groupby(["panel", "where"])[
                ["g4_mae", "proportional_mae", "contact_mae", "refined_mae"]
            ]
            .agg(["mean", "size"])
        )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument(
        "--build", type=Path, help="path to Geant4 last_flight to generate both auxiliary bases"
    )
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    if args.build:
        for n in [24, 96, 192] if (args.data / "face_grid/grid192_421.npz").exists() else [24, 96]:
            build_grid(args.data, n, args.build, args.jobs)
    else:
        summarize(args.data)
