"""Assess the mobile detector's platform at the actual timestamps of a patrol.

The Nova Carter asset specifies inertia, not photon materials. This sensitivity
test preserves chassis mass and center, with two steel-equivalent layers and
aluminum uprights. Each independent Geant4 pair changes only this material.
"""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from count_duration import probabilities
from intervention_layouts import receiver
from intervention_summary import gross, read
from intervention_transport import geometry_text, native, save, scene
from mobile_survey import BASELINE
from pad_shape import geometry, moving_scene, set_parts
from route_checks import score
from scipy.spatial.transform import Rotation
from scipy.stats import t

MASS = 41.68  # kg on chassis_link in the Nova Carter USD, excluding separate wheel links
ROUTES = ("loops0", "corridor", "loops2", "loops3", "loops4")
N = 16384
BATCHES = 6


def platform(p, rotation):
    half = np.array([0.26, 0.19, MASS / (2 * 7850 * 0.52 * 0.38) / 2])
    # Chassis center of mass in the robot frame is (-.175, 0, .22).
    for name, z in [("Lower", 0.125), ("Upper", 0.315)]:
        yield name, "steel", p + rotation @ [-0.175, 0, z], half, rotation
    # Exposed part of the two supports up to the detector mount. No
    # duplicated material where a post would enter the chassis.
    for name, y in [("Left", 0.092), ("Right", -0.092)]:
        yield (
            name,
            "aluminum",
            p + rotation @ [0, y, 0.446],
            np.array([0.026, 0.012, 0.124]),
            rotation,
        )


def trajectory(z):
    clock = z["scans"][:, 0].astype(int)
    pose = z["poses"][clock]
    np.testing.assert_array_equal(pose[:, 0], clock)
    rotation = Rotation.from_quat(pose[:, [5, 6, 7, 4]]).as_matrix()
    xyz = pose[:, 1:4] + 0.72 * rotation[:, :, 2]
    np.testing.assert_allclose(xyz, z["scans"][:, 1:4], atol=1e-6, rtol=0)
    return pose[:, 1:4], rotation, z["scans"][:, 1:4]


def evaluate(root, route, post, binary, jobs, check=False):
    phase = "after" if post else "before"
    z = read(root / "routes" / f"{route}_{phase}.npz")
    if not z["success"] or z["key"] != BASELINE or bool(z["after"]) != post:
        raise ValueError("wrong patrol")
    points, frames, detectors = trajectory(z)
    n = len(points)
    ticks = z["scans"][:, 0]
    # A separate stream at every timestamp and stage. Within a pair match
    # the launch and transport streams across the two hardware assumptions.
    index = ROUTES.index(route) * 2 + int(post)
    seeds = 72019349 + 1031 * (np.arange(n)[:, None] + 1000 * index) + 17 * np.arange(BATCHES)
    live = np.zeros((n, 2, 2))
    g4 = np.zeros((n, BATCHES, 2, 3))
    dest = root / "routes" / f"{route}_chassis_{phase}.npz"
    subset = np.unique([0, int(np.argmax(z["scans"][:, 5])), n - 1]) if check else range(n)
    with TemporaryDirectory() as td, scene("rooms", Path(td), z["pose"]) as (base, wall, drum):
        folder = Path(td)
        groups = [drum.positions_m, wall.positions_m]
        weights = [drum.activity_bq, z["residual"]]
        if post:
            groups.append(receiver("rooms")[None, :])
            weights.append([wall.total_activity_bq - z["residual"].sum()])
        activity = np.concatenate(weights)
        np.testing.assert_allclose(activity.sum(), 70e6)
        src = folder / "inventory.tsv"
        emit = np.c_[np.vstack(groups), activity]
        np.savetxt(src, emit[activity > 0], fmt="%.16g")
        static = geometry_text(base, np.empty((0, 3)))
        sim, transforms = moving_scene(base, list(platform(points[0], frames[0])))
        plans = []
        for i in subset:
            parts = list(platform(points[i], frames[i]))
            set_parts(transforms, parts)
            sim.transport.synchronize_transforms()
            xyz = detectors[i : i + 1]
            files = []
            for k, engine in enumerate([base, sim]):
                result = np.vstack(
                    [native(engine, xyz, group, 96487, 4096, 1)[:, 0] for group in groups]
                )
                live[i, k] = gross(activity @ result)
                path = folder / f"geometry_{i}_{k}.txt"
                path.write_text(geometry(static, parts if k else [], xyz))
                files.append(path)
            if check:
                print(
                    route,
                    phase,
                    "tick",
                    ticks[i],
                    "online",
                    z["scans"][i, 4:6],
                    "replay",
                    live[i],
                    flush=True,
                )
            for j in range(1 if check else BATCHES):
                plans.append((i, j, files))
        np.testing.assert_allclose(live[subset, 0], z["scans"][subset, 4:6], atol=1e-4, rtol=1e-5)

        def pair(i, j, files):
            return (
                i,
                j,
                [
                    score(binary, src, geo, int(seeds[i, j]), N, 70e6, 1, paired=True)[0]
                    for geo in files
                ],
            )

        print(route, phase, len(plans), "pairs", flush=True)
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            tasks = [pool.submit(pair, *p) for p in plans]
            try:
                for step, f in enumerate(as_completed(tasks), 1):
                    i, j, out = f.result()
                    g4[i, j] = out
                    if step % 250 == 0 or step == len(tasks):
                        print(route, phase, step, len(tasks), flush=True)
            except Exception:
                for f in tasks:
                    f.cancel()
                raise
        if not check:
            save(
                dest,
                ticks=ticks,
                xyz=detectors,
                simulator=live,
                reference=g4,
                seeds=seeds,
                histories=N,
            )


def summary(root):
    rows = []
    for route in ROUTES:
        names = [root / "routes" / f"{route}_chassis_{phase}.npz" for phase in ["before", "after"]]
        if not all(p.exists() for p in names):
            continue
        a, b = map(read, names)
        np.testing.assert_array_equal(a["ticks"], b["ticks"])
        np.testing.assert_array_equal(a["xyz"], b["xyz"])
        seconds = a["ticks"] / 60

        def rates(z, key, seconds=seconds):
            return np.trapezoid(z[key], seconds, axis=0) / seconds[-1]

        x = np.stack([rates(z, "simulator") for z in (a, b)])
        y = np.stack([rates(z, "reference") for z in (a, b)])
        for k, material in enumerate(("bare", "chassis", "chassis_minus_bare")):
            live = x[:, k, :] if k < 2 else np.diff(x, axis=1)[:, 0, :]
            ref = y[:, :, k, :] if k < 2 else np.diff(y, axis=2)[:, :, 0, :]
            row = dict(
                route=route,
                model=material,
                positions=len(seconds),
                seconds=seconds[-1],
                histories=N,
                batches=BATCHES,
            )
            for j, name in enumerate(["direct", "total"]):
                delta = ref[1, :, j] - ref[0, :, j]
                row["native_" + name] = live[1, j] - live[0, j]
                row["g4_" + name] = delta.mean()
                row["g4_" + name + "_half95"] = (
                    t.ppf(0.975, BATCHES - 1) * delta.std(ddof=1) / np.sqrt(BATCHES)
                )
            for i, key in enumerate(("before", "after")):
                row["native_" + key] = live[i, 1]
                row["g4_" + key] = ref[i, :, 1].mean()
            if k < 2:
                # Integral of independent Poisson increments along each complete patrol.
                low, high, hold = probabilities(row["g4_before"], row["g4_after"], seconds[-1])
                row.update(p_decrease=low, p_increase=high, p_undecided=hold)
            rows.append(row)
    result = pd.DataFrame(rows)
    if len(result):
        result.to_csv(root / "patrol_chassis.csv", index=False, float_format="%.10g")
        print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--binary", type=Path, help="flight1 binary")
    p.add_argument("--route", choices=ROUTES)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.binary:
        if not args.route:
            p.error("--route required for transport")
        for post in (False, True):
            evaluate(args.folder, args.route, post, args.binary, args.jobs, args.check)
    else:
        summary(args.folder)
