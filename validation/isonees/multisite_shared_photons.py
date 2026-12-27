"""Sensitivity of small shielding changes to Geant4 sampling at paired poses.

Use the same primary draws at the parked and two settled poses. Sample
emitters in proportion to the fixed inventory. Keep this diagnostic separate
from the main stratified response estimates and their sign counts.
"""

import json
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from multisite_layout import SEEDS, layout, transport_group
from multisite_reference import BATCHES
from route_checks import score
from verify_readings import write

HISTORIES = 524_288


def run(folder, binaries, jobs):
    work = folder / "missions"
    labels = ("parked", "nominal", "offset")
    pending, rows = {}, []
    with TemporaryDirectory() as td, ThreadPoolExecutor(max_workers=jobs) as pool:
        for site, codes in SEEDS.items():
            cfg = layout(site)
            n = len(cfg.monitors)
            for seed in codes:
                name = f"{site}_{seed}"
                start = 340_000_001 + 10_000 * transport_group(site, seed, False)
                for part, (branch, step) in enumerate(
                    [("nominal", 2), ("nominal", 3), ("release", 3)]
                ):
                    with np.load(work / f"{name}_{branch}.npz") as d:
                        info = json.loads(d["info"].item())
                        expected = (site, seed, branch, "shield" if step == 3 else "stored")
                        if (
                            info["layout"]["code"],
                            info["seed"],
                            info["branch"],
                            info["windows"][step]["stage"],
                        ) != expected:
                            raise ValueError("mismatched placement record")
                        np.testing.assert_array_equal(d["probes"], cfg.xyz)
                        x = d["sources"][step]
                        x = x[x[:, 3] > 0]
                        geom = Path(td) / f"{name}_{part}.txt"
                        geom.write_text(str(d["geometry"][step]))
                    # Match the emitting site and direction, retaining the measured
                    # position of each seated cartridge at each survey midpoint.
                    if not part:
                        fixed = x
                    np.testing.assert_array_equal(x[:, 3], fixed[:, 3])
                    np.testing.assert_allclose(x[:, :3], fixed[:, :3], atol=1e-6, rtol=0)
                    src = geom.with_suffix(".tsv")
                    np.savetxt(src, x, fmt="%.17g")
                    for batch in range(BATCHES):
                        rng = start + 113 * batch
                        job = pool.submit(
                            score,
                            binaries[n],
                            src,
                            geom,
                            rng,
                            HISTORIES,
                            x[:, 3].sum(),
                            n,
                            paired=True,
                        )
                        pending[job] = (site, seed, rng, labels[part])
        for i, future in enumerate(as_completed(pending), 1):
            site, seed, rng, phase = pending[future]
            values = future.result()
            for j, probe in enumerate(layout(site).monitors):
                rows.append(
                    dict(
                        site=site,
                        seed=seed,
                        batch_seed=rng,
                        primaries=HISTORIES,
                        phase=phase,
                        probe=probe,
                        direct=values[j, 0],
                        rate=values[j, 1],
                    )
                )
            if i % (3 * BATCHES) == 0:
                print(i, "of", len(pending), "Geant4 batches", flush=True)
    rows.sort(key=lambda r: (r["site"], r["seed"], r["batch_seed"], r["phase"], r["probe"]))
    write(folder / "shared_photons.csv", rows)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("flight10", type=Path)
    cli.add_argument("flight12", type=Path)
    cli.add_argument("--jobs", type=int, default=12)
    args = cli.parse_args()
    run(args.folder, {10: args.flight10.resolve(), 12: args.flight12.resolve()}, args.jobs)
