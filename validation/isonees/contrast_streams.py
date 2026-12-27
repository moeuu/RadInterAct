"""Transport-stream sensitivity of a matched pair of physical contacts.

Reuse identical source columns across the two wipes. Average errors over
probes and physical draws within a stream, then summarize the 30 streams.
"""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from intervention_summary import DATA, DISTANCE, basis, fold, gross, inventories, read
from intervention_transport import geometry_text, native, save, scene, sites
from sweep_rates import PAIR_SEEDS


def fresh(directory):
    raw = basis("rooms")
    grids = read(directory / "columns_96.npz")
    with TemporaryDirectory() as tmp, scene("rooms", Path(tmp)) as (sim, wall, drum):
        groups = list(sites(wall, drum, "rooms").values())
        np.testing.assert_array_equal(np.vstack(groups), raw["site_xyz"])
        if geometry_text(sim, raw["xyz"]) != str(raw["geometry"]):
            raise ValueError("changed geometry")
        original = directory / "response_streams.npz"
        high_seeds = 9831109 + np.arange(30) * 2081
        if not original.exists():
            responses = [
                np.concatenate(
                    [native(sim, raw["xyz"], g, int(s), 32768, 1)[..., 1] for g in groups]
                )
                for s in high_seeds
            ]
            save(original, seeds=high_seeds, rooms=responses, histories=32768)
        # Move only the emission quadrature on the exposed planar surface.
        # Keep the identical drum and receiver columns for a given stream.
        np.testing.assert_array_equal(grids["site_xyz"][-2:], raw["site_xyz"][-2:])
        np.testing.assert_array_equal(grids["xyz"], raw["xyz"])
        for path in (DATA / "online_streams.npz", original):
            with np.load(path) as bank:
                seeds = bank["seeds"]
                budget = int(bank["histories"])
            goal = directory / f"fine_streams_{budget}.npz"
            if goal.exists():
                continue
            wall_response = []
            for k, s in enumerate(seeds):
                wall_response.append(
                    native(sim, grids["xyz"], grids["site_xyz"][:-2], int(s), budget, 1)[..., 1]
                )
                if k % 5 == 0:
                    print("fine", budget, k, flush=True)
            save(goal, seeds=seeds, wall=wall_response, histories=budget)


def run(directory):
    grids = {48: basis("rooms"), 96: read(directory / "columns_96.npz")}
    rows = []
    for file in (DATA / "online_streams.npz", directory / "response_streams.npz"):
        with np.load(file) as data:
            coarse = data["rooms"]
            streams = data["seeds"]
            budget = int(data["histories"])
        with np.load(directory / f"fine_streams_{budget}.npz") as fine:
            np.testing.assert_array_equal(streams, fine["seeds"])
            fine_origins = np.concatenate([fine["wall"], coarse[:, -2:]], axis=1)
        for right, seeds in PAIR_SEEDS.items():
            left = "dense" if right == "dense_adjust" else right
            mesh = 96 if right in ("face_fine", "dock_transfer") else 48
            responses = fine_origins if mesh == 96 else coarse
            basis_data = grids[mesh]
            if responses.shape != (30, len(basis_data["site_xyz"]), 18):
                raise ValueError("different stream set")
            if not all((directory / right / f"right_{seed}.npz").exists() for seed in seeds):
                continue
            for seed in seeds:
                angles = []
                targets = []
                for variant, name in [(left, "left"), (right, "right")]:
                    trace = read(directory / variant / f"{name}_{seed}.npz")
                    np.testing.assert_allclose(
                        trace["centroids"], basis_data["site_xyz"][:-2], atol=1e-6
                    )
                    x = trace["initial"]
                    np.testing.assert_allclose(x, basis_data["initial"])
                    inv = inventories(x, trace["remaining"] / x)
                    targets.append(fold(basis_data, inv)["g4"][:, 3])
                    angles.append(gross(np.einsum("is,bsj->bij", inv[2:4], responses)))
                ref = np.mean(targets[0] - targets[1], axis=0)
                errors = angles[0] - angles[1] - ref
                for where, sl in DISTANCE.items():
                    for stream, pair in zip(streams, errors, strict=True):
                        base, contact = np.abs(pair[:, sl]).mean(axis=1)
                        rows.append(
                            dict(
                                panel=right,
                                histories=budget,
                                where=where,
                                seed=seed,
                                stream=stream,
                                proportional=base,
                                contact=contact,
                            )
                        )
    frame = pd.DataFrame(rows)
    frame.to_csv(directory / "wipe_streams.csv", index=False, float_format="%.10g")
    means = frame.groupby(["panel", "histories", "where", "stream"])[
        ["proportional", "contact"]
    ].mean()
    means["win"] = (means["contact"] < means["proportional"]).astype(int)
    print(
        means.groupby(level=(0, 1, 2))
        .agg({"proportional": "median", "contact": ["median", "min", "max"], "win": "sum"})
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--build", action="store_true")
    args = p.parse_args()
    if args.build:
        fresh(args.directory)
    run(args.directory)
