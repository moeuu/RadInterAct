"""Condition Geant4 on measured state, not on any simulated count rates.

Use one stratum per emitting point (the last_flight --by-site tally). Fold
the inventory only after transport. Match repeated state inputs exactly within
a triplet, including the pose of every transported piece of the frame.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
from intervention_transport import reference, save
from multisite_layout import BRANCHES, PILOT, SEEDS, layout, transport_group

BATCHES = 8


def budget(path):
    if path == "/World/DeconWorkSurface":
        return 2048
    if path.startswith("/World/Other"):
        return 512
    if path.endswith("/RetainedActivity"):
        return 65536  # for EACH of the 21 recorded pad positions
    if path.endswith("/StoredActivity"):
        return 2097152
    raise ValueError(f"unexpected emitter {path}")


def without_handle(geometry):
    """Remove only the unique handle box, leaving the sheet, ties, feet and case."""
    rows = geometry.splitlines(keepends=True)
    matches = [
        k
        for k, line in enumerate(rows)
        if line.startswith("oriented_steel ")
        and np.allclose(
            [float(v) for v in line.split()[4:7]], [0.137, 0.015, 0.002], rtol=0, atol=1e-9
        )
    ]
    if len(matches) != 1:
        raise ValueError("expected exactly one handle")
    rows.pop(matches[0])
    return "".join(rows)


def screen_motion_m(track):
    """Largest displacement of any frame corner from the scored midpoint."""
    from itertools import product

    from multisite_state import angular

    poses = np.asarray(track)[:, -7:]
    if poses.shape != (21, 7) or not np.isfinite(poses).all():
        raise ValueError("invalid survey poses")
    from radcounter.isaac.robot.payloads import screen_parts
    from radcounter.isaac.robot.real_robots import RealRobotAssetConfig

    # Displacement under a rigid transform is convex within a solid box.
    # Evaluate each solid at its own eight vertices, including feet and handle.
    signs = np.array(list(product((-0.5, 0.5), repeat=3)))
    pieces = screen_parts(RealRobotAssetConfig().shield_grasp_offset_m)
    vertices = np.vstack([part.center + signs * part.size for part in pieces])
    world = np.stack([p[:3] + vertices @ angular(p[3:]).T for p in poses])
    return float(np.linalg.norm(world - world[10], axis=-1).max())


def collect(folder, code, seed, pilot=False, *, handle_check=False):
    if handle_check and (pilot or code != "F" or seed != SEEDS["F"][0]):
        raise ValueError("handle control is defined for the first A-remote set only")
    tasks, rows, probes = {}, [], layout(code, pilot).xyz
    baseline = None
    for branch in BRANCHES[:1] if pilot else BRANCHES:
        name = code + branch if pilot else f"{code}_{seed}_{branch}"
        with np.load(folder / (name + ".npz"), allow_pickle=False) as data:
            info = json.loads(data["info"].item())
            if (info["layout"]["code"], info["layout"]["pilot"], info["seed"], info["branch"]) != (
                code,
                pilot,
                seed,
                branch,
            ):
                raise ValueError("mismatched run identity")
            np.testing.assert_array_equal(probes, data["probes"])
            if baseline is None:
                baseline = data["initial"]
            np.testing.assert_array_equal(baseline, data["initial"])
            for w, sizes, sources, geometry, track in zip(
                info["windows"],
                data["sizes"],
                data["sources"],
                data["geometry"],
                data["readings"].reshape(len(info["windows"]), 21, -1),
                strict=True,
            ):
                if handle_check:
                    if branch == "contact" or w["stage"] != "shield":
                        continue
                    geometry = without_handle(geometry)
                # A quaternion component is not a distance. Active contact reports
                # keep the body awake. Check physical motion at the extremities
                # against 10 micrometres (1/40 of the foil thickness).
                drift = screen_motion_m(track)
                if w["stage"] != "stopped" and drift > 1.0e-5:
                    raise ValueError(f"moving shield in a static comparison: {drift:g} m")
                rows.append(f"{branch}/{w['stage']}")
                dets = [
                    line.split()[1:] for line in geometry.splitlines() if line.startswith("probe ")
                ]
                np.testing.assert_array_equal(np.array(dets, float), probes)
                if (
                    len(sources) != sizes.sum()
                    or (sources[:, 3] < 0).any()
                    or not np.isfinite(sources).all()
                ):
                    raise ValueError("invalid inventory")
                for group, (path, part) in enumerate(
                    zip(info["paths"], np.split(sources, sizes.cumsum()[:-1]), strict=True)
                ):
                    if not np.any(part[:, 3]):
                        continue
                    xyz = np.ascontiguousarray(part[:, :3])
                    if path.endswith("/RetainedActivity"):
                        xyz = np.ascontiguousarray(track[:, -10:-7])
                        np.testing.assert_allclose(xyz[10], part[0, :3], atol=1.0e-6, rtol=0)
                    key = path, str(geometry), xyz.tobytes()
                    if key not in tasks:
                        tasks[key] = (xyz, group, [])
                    tasks[key][2].append((len(rows) - 1, part[:, 3]))
    return tasks, rows, info["paths"], baseline


def evaluate(folder, out, binary, jobs, code, seed, pilot=False, *, handle_check=False):
    tasks, rows, paths, initial = collect(folder, code, seed, pilot, handle_check=handle_check)
    if handle_check and rows != ["nominal/shield", "release/shield"]:
        raise ValueError("both settled screen poses are required")
    # The diagnostic has a fresh range beyond the twelve study sets and four pilots.
    index = 16 if handle_check else transport_group(code, seed, pilot)
    batches = 1 if pilot else BATCHES
    start = monotonic()
    seeds = (
        310000001
        + index * 1_000_000
        + np.arange(len(tasks))[:, None] * 5003
        + np.arange(batches) * 113
    )
    if len(tasks) >= 190 or np.unique(seeds).size != seeds.size:
        raise ValueError("insufficient reference seed range")
    nprobe = len(layout(code, pilot).monitors)
    count = np.zeros(len(tasks), dtype=int)
    group_ids = np.full((len(rows), len(paths)), -1)
    scores = np.zeros((batches, len(rows), len(paths), nprobe, 4))
    pad = np.zeros((batches, len(rows), 21, nprobe, 4))
    # Additional inputs for a same-transport proportional-removal control.
    wall_total_only = np.zeros((batches, len(rows), nprobe))
    with TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=jobs) as pool:
        work = Path(tmp)
        pending = {}
        for i, ((path, geometry, _), (xyz, group, uses)) in enumerate(tasks.items()):
            geom = work / f"{i}.txt"
            geom.write_text(geometry)
            np.savetxt(work / f"{i}.tsv", np.c_[xyz, np.ones(len(xyz))], fmt="%.17g")
            per_point = budget(path)
            if pilot:
                per_point = max(128, per_point // 8)
            count[i] = len(xyz) * per_point
            for row, _ in uses:
                group_ids[row, group] = i
            for b in range(batches):
                job = pool.submit(
                    reference,
                    binary,
                    work,
                    str(i),
                    xyz,
                    geom,
                    int(seeds[i, b]),
                    per_point,
                    probes_n=nprobe,
                )
                pending[job] = (b, i, path, group, uses)
        for num, job in enumerate(as_completed(pending), 1):
            b, i, path, group, uses = pending[job]
            try:
                kernel = job.result()
            except Exception as error:
                for other in pending:
                    other.cancel()
                raise RuntimeError(f"failed {code} {seed}, group {i} {path}, batch {b}") from error
            for row, weights in uses:
                if path.endswith("/RetainedActivity"):
                    pad[b, row] = weights.item() * kernel
                    scores[b, row, group] = np.average(
                        pad[b, row], axis=0, weights=[0.5] + [1.0] * 19 + [0.5]
                    )
                else:
                    scores[b, row, group] = np.einsum("i,ijk->jk", weights, kernel)
                if path == "/World/DeconWorkSurface":
                    wall_total_only[b, row] = (initial * (weights.sum() / initial.sum())) @ (
                        kernel[:, :, :3].sum(-1)
                    )
            if num == len(pending) or num % 8 == 0:
                print(
                    f"{code} {seed} {num}/{len(pending)} batches, {monotonic() - start:.1f}s",
                    flush=True,
                )
    if not np.isfinite(scores).all() or not (scores[:, :, :, :, :3].sum((2, 4)) > 0).all():
        raise ValueError("incomplete conditional scores")
    save(
        out,
        labels=rows,
        paths=paths,
        scores=scores,
        pad=pad,
        seeds=seeds,
        histories=count,
        group_ids=group_ids,
        probes=layout(code, pilot).xyz,
        wall_total_only=wall_total_only,
        version="Geant4 "
        + subprocess.check_output(["geant4-config", "--version"], text=True).strip()
        + " FTFP_BERT EM option4 0.01 mm",
    )
    print(
        "DONE",
        code,
        seed,
        "states",
        len(rows),
        "histories",
        count.sum() * batches,
        "elapsed",
        round(monotonic() - start, 2),
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("binary", type=Path)
    ap.add_argument("code", choices=SEEDS)
    ap.add_argument("seed", type=int)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument(
        "--handle", action="store_true", help="A-remote post-placement poses with no steel handle"
    )
    ap.add_argument("--jobs", type=int, default=10)
    args = ap.parse_args()
    if args.seed not in ((PILOT,) if args.pilot else SEEDS[args.code]):
        ap.error("wrong phase or seed")
    filename = f"{args.code}_{args.seed}.npz"
    out = args.folder / "reference" / filename
    if args.handle:
        out = args.folder / "screen_handle_geant4.npz"
    out.parent.mkdir(exist_ok=True, parents=True)
    if out.exists():
        raise FileExistsError(out)
    evaluate(
        args.folder if args.pilot else args.folder / "missions",
        out,
        args.binary.resolve(),
        args.jobs,
        args.code,
        args.seed,
        args.pilot,
        handle_check=args.handle,
    )


if __name__ == "__main__":
    main()
