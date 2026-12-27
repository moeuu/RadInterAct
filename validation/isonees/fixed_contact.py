"""Separate sampling error from motion in the planar contact experiment.

The controlled replay takes every transform, force, dwell clock and speed
from the 48 x 28 physical run. The projection is valid for exposed planar
deposits only. It is a diagnostic, never a collision or actuation path.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from intervention_summary import basis, fold, inventories, read
from intervention_transport import save
from radcounter.isaac.robot.dry_contact_tool import (
    PAD_MAX_FORCE_N,
    PAD_MIN_FORCE_N,
    PAD_PROBE_SETBACK_M,
    PAD_SURFACE_GAP_M,
)
from sweep_rates import common_grid

from radcounter.core.surface_decontamination import effective_contact_exposure_s


def rigid_contact(trace, sites):
    config = json.loads(trace["info"].item())
    if config["layout"] != "rooms" or not config["setting"]["fixed_efficiency"]:
        raise ValueError("fixed, unobstructed reference required")
    np.testing.assert_allclose(sites[:, 0], 14.39, atol=1e-6, rtol=0)
    times = trace["treatment"]
    dt = 1 / config["setting"]["hz"]
    threshold = float(trace["min_dwell_s"])
    dwell = np.zeros(len(sites))
    exposure = np.zeros(len(sites))
    for event, mat in zip(times, trace["pad_frames"], strict=True):
        _, _, force, total, _, _, speed = event
        if not (force >= PAD_MIN_FORCE_N and total <= PAD_MAX_FORCE_N and speed <= 0.35):
            continue
        if mat[2, 0] < np.cos(np.deg2rad(25.0)):
            continue
        local = (sites - mat[3, :3]) @ mat[:3, :3].T
        covered = np.flatnonzero(
            (np.abs(local[:, 0]) <= 0.085)
            & (np.abs(local[:, 1]) <= 0.065)
            & (local[:, 2] >= -PAD_PROBE_SETBACK_M)
            & (local[:, 2] <= PAD_SURFACE_GAP_M)
        )
        dwell[covered] += dt
        eligible = np.clip(dwell[covered] - threshold, 0.0, dt)
        exposure[covered] += eligible * effective_contact_exposure_s(dt, speed, 0.35) / dt
    return dwell, exposure


def run(folder):
    files = [folder / "face_grid" / f"grid{n}_421.npz" for n in (24, 48, 96, 192)]
    master = read(files[1])
    fields = {}
    results = []
    grids = []
    for file in files:
        tr = read(file)
        n = json.loads(tr["info"].item())["setting"]["cells"]
        np.testing.assert_array_equal(tr["targets"], master["targets"])
        np.testing.assert_allclose(tr["efficiency"], master["efficiency"][0], atol=1e-9)
        np.testing.assert_allclose(tr["triangles"].mean(axis=1), tr["centroids"])
        raw = basis("rooms") if n == 48 else read(folder / f"columns_{n}.npz")
        np.testing.assert_allclose(raw["site_xyz"][:-2], tr["centroids"], rtol=0, atol=1e-6)
        reference = tr["initial"]
        np.testing.assert_allclose(reference, raw["initial"])
        dwell, exposure = rigid_contact(master, tr["centroids"])
        projected = reference * np.exp(-exposure * tr["kappa"] * tr["efficiency"])
        fields[f"wall{n}"] = projected
        fields[f"dwell{n}"] = dwell
        for variant, w in [("physical", tr["remaining"]), ("frozen", projected)]:
            common = common_grid(dict(centroids=tr["centroids"], remaining=w))
            measured = fold(raw, inventories(reference, w / reference))
            g = measured["g4"][:, 3] - measured["g4"][:, 0]
            responses = (measured["refined"][:, 3] - measured["refined"][:, 0]).mean(0)
            grids.append(common)
            values = g.mean(0)
            results.append(
                dict(
                    mesh=n,
                    method=variant,
                    removed_mbq=(reference.sum() - w.sum()) / 1e6,
                    active_faces=len(w),
                    active_area_m2=len(w) * (0.72 / n) * (0.56 / (n * 28 / 48)) / 2,
                    qualified_area_m2=(w < reference - 1e-9).sum()
                    * (0.72 / n)
                    * (0.56 / (n * 28 / 48))
                    / 2,
                    near_delta_cps=values[6:12].mean(),
                    nearmae_cps=np.abs(values[6:12] - responses[6:12]).mean(),
                    R_delta_cps=values[4],
                )
            )
    end = grids[-1]
    for row, m in zip(results, grids, strict=True):
        row["residual_l1_to_frozen192_mbq"] = np.abs(m - end).sum() / 1e6
    table = pd.DataFrame(results)
    table.to_csv(folder / "fixed_contact.csv", index=False, float_format="%.10g")
    save(folder / "fixed_contact.npz", **fields)
    print(table.round(5).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)
