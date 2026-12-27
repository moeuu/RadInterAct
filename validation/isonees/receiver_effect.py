"""Effect of a closed receiver at the end of the near transport.

Leave the actual transfer, final link poses and lead bay in place. Add the
same six-piece case as the building study around the recorded waste point.
A separate model moves the activity to the mid-height of that case.
"""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from intervention_summary import basis, gross, read
from intervention_transport import native, save, scene
from intervention_transport import reference as per_site
from pad_shape import MON, SEEDS, frames, geometry, moving_scene, solids
from radcounter.isaac.robot.payloads import steel_case
from route_checks import score
from scipy.stats import t

MODELS = ("bay", "bay_case", "bay_case_midpoint")
BATCHES = 6
N = 131072


def receiver_parts(center):
    return [
        ("Case" + p.name, p.material, center + p.center, np.asarray(p.size) / 2, np.eye(3))
        for p in steel_case()
    ]


def combine(raw, repeat, weights):
    # Each launch site has a unit response. Average replicas of a single
    # point BEFORE multiplying by its measured activity or applying dead time.
    columns = np.stack([raw[..., 0], raw[..., :3].sum(-1), raw[..., 3]], -1)
    index = np.r_[0, repeat.cumsum()[:-1]]
    unit = np.add.reduceat(columns, index, axis=0) / repeat[:, None, None]
    return gross(np.einsum("is,sjk->ijk", weights, unit))


def evaluate(root, binary, jobs, stratified, stem):
    raw = basis("near")
    probes = raw["xyz"][MON]
    traces = [read(root / "carry" / f"near_{s}.npz") for s in SEEDS]
    positions, rotations = frames(traces[0])
    robot = list(solids(positions[-1], rotations[-1]))
    bottom = raw["site_xyz"][-2]
    center = bottom.copy()
    center[2] = 0.10
    case = receiver_parts(center)
    weights = []
    for trace in traces:
        np.testing.assert_array_equal(trace["body_poses"][-1], traces[0]["body_poses"][-1])
        wall, pad, bin_bq = trace["clock"][-1, 4:7]
        np.testing.assert_allclose([trace["remaining"].sum(), pad, wall + bin_bq], [wall, 0, 20e6])
        weights.append(np.r_[trace["remaining"], bin_bq, 50e6])
    weights = np.array(weights)
    columns = raw["site_xyz"]
    native_rates = []
    # Original paired samples and a separate fixed-budget, stratified run.
    seeds = 16111367 + np.arange(8) * 2617 if stratified else 9533031 + np.arange(BATCHES) * 1417
    repeat = np.r_[np.ones(len(columns) - 2, dtype=int), 3072, 256]
    budget = 262144 if stratified else 32768
    reference = np.empty((len(MODELS), len(SEEDS), len(seeds), len(MON), 3))
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        plans = []
        for k in range(len(MODELS)):
            solids_now = robot + case if k else robot
            path = folder / f"geometry{k}.txt"
            path.write_text(geometry(str(raw["geometry"]), solids_now, probes))
            origins = columns.copy()
            if k == 2:
                origins[-2] = center
            if stratified:
                points = np.repeat(origins, repeat, axis=0)
                np.savetxt(
                    folder / f"basis{k}.tsv", np.c_[points, np.ones(len(points))], fmt="%.16g"
                )
                for b, s in enumerate(seeds):
                    plans.append((k, slice(None), b, points, path, int(s)))
            else:
                for j, w in enumerate(weights):
                    source = folder / f"source{k}_{j}.tsv"
                    pts = np.c_[origins, w]
                    np.savetxt(source, pts[w > 0], fmt="%.16g")
                    for b, s in enumerate(seeds):
                        plans.append((k, j, b, source, path, int(s)))
            with scene("near", folder) as (base, _, _):
                sim, _ = moving_scene(base, solids_now)
                responses = []
                for seed in seeds:
                    groups = [origins[:-2], origins[-2:-1], origins[-1:]]
                    matrix = np.vstack(
                        [
                            native(sim, probes, x, int(seed + i * 113), budget, 1)
                            for i, x in enumerate(groups)
                        ]
                    )
                    responses.append(gross(np.einsum("is,sjl->ijl", weights, matrix)))
                native_rates.append(np.stack(responses, axis=1))

        def one(plan):
            k, j, b, source, path, seed = plan
            if stratified:
                raw = per_site(binary, folder, f"basis{k}", source, path, seed, 256, probes_n=3)
                return k, j, b, combine(raw, repeat, weights)
            return k, j, b, score(binary, source, path, seed, N, 70e6, len(probes), paired=True)

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for n, (k, j, b, x) in enumerate(pool.map(one, plans)):
                reference[k, j, b] = x
                if (n + 1) % len(seeds) == 0:
                    print("Receiver", n + 1, len(plans), flush=True)
    save(
        root / f"{stem}.npz",
        models=MODELS,
        seed=SEEDS,
        streams=seeds,
        simulator=native_rates,
        reference=reference,
        xyz=probes,
        center=center,
        original=bottom,
        histories=256 * repeat.sum() if stratified else N,
        native_budget=budget,
    )


def summarize(root, stem):
    data = read(root / f"{stem}.npz")
    batches = len(data["streams"])
    rows = []
    for k, mode in enumerate(data["models"]):
        previous = max(k - 1, 0)
        for j, seed in enumerate(data["seed"]):
            for i, probe in enumerate(("R", "W", "P")):
                row = dict(model=mode, seed=seed, probe=probe, compared_to=data["models"][previous])
                for method in ("simulator", "reference"):
                    x = data[method][:, j, :, i, 1]
                    delta = x[k] - x[previous]
                    row[method + "_direct_cps"] = data[method][k, j, :, i, 0].mean()
                    row[method + "_cps"] = x[k].mean()
                    row[method + "_change"] = delta.mean()
                    row[method + "_half95"] = (
                        t.ppf(0.975, batches - 1) * delta.std(ddof=1) / np.sqrt(batches)
                    )
                rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(root / f"{stem}.csv", index=False, float_format="%.10g")
    print(table.query('probe=="W"').round(4).to_string(index=False))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--binary", type=Path, help="flight3 binary for paired transports")
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument(
        "--stratified", action="store_true", help="Score fixed numbers of launches from each origin"
    )
    a = p.parse_args()
    stem = "receiver_stratified" if a.stratified else "receiver"
    if a.binary:
        evaluate(a.root, a.binary, a.jobs, a.stratified, stem)
    summarize(a.root, stem)
