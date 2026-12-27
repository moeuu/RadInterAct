"""Match Geant4 to every live detector timestamp, with no path interpolation.

Only air probes in a given job must be mutually disjoint. The binning
partitions measured poses; it never snaps, drops or averages detector points.
"""

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from intervention_summary import gross, read
from intervention_transport import G4_SCALE, HERE, geometry_text, save
from mobile_survey import BASELINE, ROUTES, TRANSFER
from robot_replay import WORLD, endpoint_scenes
from scipy.stats import t

from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

BATCHES = 6
HISTORIES = 131072


def groups(positions):
    # Greedy packing in blocks of 18. Visit clusters in spatial order to
    # avoid leaving a long tail of nearly coincident poses at the end.
    blocks = [[] for _ in range((len(positions) + 17) // 18)]
    for i in np.lexsort(positions.T):
        for block in sorted(blocks, key=len):
            if len(block) < 18 and (
                not block or np.min(np.linalg.norm(positions[block] - positions[i], axis=1)) > 0.077
            ):
                block.append(i)
                break
        else:
            blocks.append([i])
    np.testing.assert_array_equal(np.sort(np.concatenate(blocks)), np.arange(len(positions)))
    return blocks


def score(binary, sources, geometry, seed, n=HISTORIES, activity=70e6, count=18, paired=False):
    cmd = [str(binary), "final", str(seed), str(n), str(sources), str(geometry)]
    if paired:
        cmd.append("--paired")
    job = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    result = job.stdout
    if job.returncode or "G4Exception" in result or "overlap is detected" in result.lower():
        j = max(0, result.find("G4Exception") - 150)
        raise RuntimeError(f"{geometry} {result[j : j + 1150]} {result[-250:]}")
    a = np.array([r.split(",") for r in result.splitlines() if r.startswith("FLIGHT,")])
    if a.shape != (count, 20):
        raise ValueError(f"incomplete shower {a.shape}")
    np.testing.assert_array_equal(a[:, [1, 3, 4]].astype(int), np.tile([1121, seed, n], (count, 1)))
    np.testing.assert_array_equal(a[:, 5].astype(int), np.arange(count))
    # conditional direct + conditional scattered + analog secondaries
    d, s, h, ordinary = a[:, [16, 17, 11, 9]].astype(float).T
    rates = np.stack([d, d + s + h, ordinary], 1) * G4_SCALE * activity / n
    if np.any(rates < 0) or not np.isfinite(rates).all():
        raise ValueError("invalid photon tally")
    return gross(rates)


def reference(binary, directory, route, jobs, check=False):
    data = read(HERE / "live_states.npz")
    row = data["key"].tolist().index(TRANSFER.get(route, BASELINE))
    data = {k: v[[row]] for k, v in data.items()}
    root = directory / "routes"
    model = MultipleScatterModel(world_bounds_m=WORLD)
    out = root / (route + "_reference.npz")
    if out.exists():
        return
    pre = "loops3" if route in TRANSFER else route
    records = [read(root / (pre + "_before.npz")), read(root / (route + "_after.npz"))]
    if not all(v["success"] for v in records):
        raise ValueError("failed drive")
    same = np.array_equal(records[0]["poses"], records[1]["poses"])
    np.testing.assert_array_equal(records[0]["commands"], records[1]["commands"])
    plans = []
    with TemporaryDirectory() as td:
        folder = Path(td)
        for _, post, sim in endpoint_scenes(data, model, folder):
            key = int(post)
            rec = records[key]
            parent = route if post else pre
            assert (
                rec["key"] == TRANSFER.get(parent, BASELINE)
                and bool(rec["after"]) == post
                and rec["route"] == parent
            )
            np.testing.assert_allclose(rec["pose"], data["pose" if post else "initial_pose"][0])
            (wall,) = [s for s in sim.sources if s.prim_path == "/World/DeconWorkSurface"]
            np.testing.assert_allclose(wall.activity_bq, rec["residual"])
            positions = rec["scans"][:, 1:4]
            assert np.allclose(positions, rec["poses"][rec["scans"][:, 0].astype(int), 8:11])
            if route in TRANSFER and not post:
                base = read(root / "loops3_reference.npz")
                np.testing.assert_array_equal(base["before_xyzt"], rec["scans"][:, :4])
                np.testing.assert_allclose(
                    sum(item.total_activity_bq for item in sim.sources), 70e6
                )
                if float(data["extra"][0, 3]) != 0:
                    raise ValueError("different baseline inventory")
                rec["scores"] = base["before"]
                rec["seeds"] = base["before_seed"]
                continue
            blocks = groups(positions)
            src = np.vstack([np.c_[s.positions_m, s.activity_bq] for s in sim.sources])
            np.testing.assert_allclose(src[:, 3].sum(), 70e6, atol=1e-4)
            sources = folder / f"source{key}.tsv"
            np.savetxt(sources, src[src[:, 3] > 0], fmt="%.16g")
            base = geometry_text(sim, np.empty((0, 3)))
            rates = np.full((BATCHES, len(positions), 3), np.nan)
            seeds = np.zeros((BATCHES, len(blocks)), dtype=int)
            print(route, key, len(positions), "poses", len(blocks), "groups", same, flush=True)
            for k, ix in enumerate(blocks):
                geom = folder / f"geometry{key}_{k}.txt"
                xyz = list(positions[ix])
                xyz.extend([[-23.0 + 0.25 * j, 12.0, 6.0] for j in range(18 - len(ix))])
                geom.write_text(
                    base + "".join("probe " + " ".join(map(str, v)) + "\n" for v in xyz)
                )
                for b in range(BATCHES):
                    seed = (
                        62381129
                        + list(ROUTES).index(route) * 1000003
                        + 155993 * key
                        + 1009 * k
                        + 17 * b
                    )
                    seeds[b, k] = seed
                    plans.append((key, b, k, ix, (binary, sources, geom, seed)))
            rec["scores"] = rates
            rec["seeds"] = seeds
        if check:
            for q in (plans[0], plans[-1]):
                print(q[:3], score(*q[4], n=4096)[:2])
            return
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = {pool.submit(score, *args): (key, b, k, ix) for key, b, k, ix, args in plans}
            for j, f in enumerate(as_completed(futures)):
                key, b, k, ix = futures[f]
                records[key]["scores"][b, ix] = f.result()[: len(ix)]
                if not j % 25:
                    print(route, j + 1, len(plans), flush=True)
        if not all(np.isfinite(r["scores"]).all() for r in records):
            raise ValueError("missing reference clocks")
        save(
            out,
            before=records[0]["scores"],
            after=records[1]["scores"],
            before_seed=records[0]["seeds"],
            after_seed=records[1]["seeds"],
            same_trajectory=same,
            histories=HISTORIES,
            **{
                p + "_xyzt": r["scans"][:, :4]
                for p, r in zip(("before", "after"), records, strict=True)
            },
        )


def summary(directory):
    rows = []
    root = directory / "routes"
    for route in ROUTES:
        dest = root / (route + "_reference.npz")
        if not dest.is_file():
            continue
        ref = read(dest)
        values = []
        row = {"route": route, "same_trajectory": ref["same_trajectory"].item()}
        for phase in ("before", "after"):
            prefix = "loops3" if phase == "before" and route in TRANSFER else route
            record = read(root / (prefix + "_" + phase + ".npz"))
            scan = record["scans"]
            np.testing.assert_array_equal(scan[:, :4], ref[phase + "_xyzt"])
            sec = scan[:, 0] / 60
            base = np.trapezoid(scan[:, 4:6], sec, axis=0)
            g = np.trapezoid(ref[phase], sec, axis=1)
            row.update(
                {
                    phase + "_m": record["path_m"].item(),
                    phase + "_s": sec[-1],
                    phase + "_sampled": scan[-1, 10:14].sum(),
                    phase + "_expected": base[1],
                    phase + "_g4_counts": g[:, 1].mean(),
                    phase + "_responses": len(sec),
                }
            )
            values.append((base / sec[-1], g / sec[-1]))
        local = values[1][0] - values[0][0]
        delta = values[1][1] - values[0][1]
        half = t.ppf(0.975, BATCHES - 1) * delta[:, 1].std(ddof=1) / np.sqrt(BATCHES)
        row.update(
            direct_change=local[0],
            scatter_change=local[1],
            reference_change=delta[:, 1].mean(),
            reference_half95=half,
            resolved=bool(abs(delta[:, 1].mean()) > half),
            reference_direct_change=delta[:, 0].mean(),
            reference_analog_change=delta[:, 2].mean(),
        )
        from count_duration import probabilities
        from scipy.stats import binomtest

        if row["same_trajectory"] and row["before_s"] == row["after_s"]:
            s = row["before_s"]
            dec, inc, amb = probabilities(
                row["before_g4_counts"] / s, row["after_g4_counts"] / s, s
            )
            ok, wrong = (dec, inc) if row["reference_change"] < 0 else (inc, dec)
            a, b = int(row["before_sampled"]), int(row["after_sampled"])
            row.update(
                p_correct=ok,
                p_wrong=wrong,
                p_undecided=amb,
                observed_p=binomtest(b, a + b).pvalue if a + b else 1.0,
            )
        row.update(
            series="transfer"
            if route in TRANSFER
            else ("extra" if route.startswith("loops") else "initial"),
            intervention=TRANSFER.get(route, BASELINE),
            direct_agrees=bool(np.sign(local[0]) == np.sign(row["reference_change"])),
            scatter_agrees=bool(np.sign(local[1]) == np.sign(row["reference_change"])),
        )
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        df.to_csv(directory / "patrol.csv", index=False, float_format="%.10g")
        print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--binary", type=Path)
    p.add_argument("--route", choices=ROUTES)
    p.add_argument("--jobs", default=4, type=int)
    p.add_argument("--check", action="store_true")
    opt = p.parse_args()
    if opt.binary:
        reference(opt.binary, opt.directory, opt.route, opt.jobs, opt.check)
    else:
        summary(opt.directory)
