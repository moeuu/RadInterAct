"""Evaluate alternate contact maps from independently scored response columns.

The same intact Geant4 showers supply ordinary entries and a conditional
estimate. Each origin is sampled separately. No simulator transport weights
are passed to Geant4. Gross rate and electronics are applied after folding.
"""

from __future__ import annotations

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from facility_export import partition
from intervention_layouts import LAYOUTS, PLANNED, apply_layout, edge_probes, probes, receiver
from robot_replay import WORLD, endpoint_scenes

from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

HERE = Path(__file__).resolve().parent
BATCHES = 6
RADIUS = 0.038
LINE = 661.657
YIELD = 0.851
AREA = 75e-6
G4_SCALE = YIELD * AREA / (np.pi * RADIUS**2)


def placement_poses():
    """Archived placements (same wipe in each nominal/offset pair) plus controlled rotations."""
    poses = {"plan": np.array(PLANNED)}
    with np.load(HERE / "placement_states.npz", allow_pickle=False) as f:
        for seed in (317, 421, 557):
            rows = [
                f["key"].tolist().index(f"scatter_fit/{v}-count_feedback-{seed:05d}")
                for v in ("nominal", "shield_offset")
            ]
            for k in ("first_counter", "first_pose", "final", "extra"):
                np.testing.assert_array_equal(f[k][rows[0]], f[k][rows[1]])
            for name, idx in zip(("nominal", "offset"), rows, strict=True):
                poses[f"{name}{seed}"] = f["pose"][idx]
    # Prescribed sensitivity poses, not extra robot trials.
    for dy in (0.0, 0.20):
        for yaw in (-30.0, -15.0, 0.0, 15.0, 30.0):
            if not dy and not yaw:
                continue
            theta = np.deg2rad(yaw / 2)
            poses[f"y{int(100 * dy)}_a{int(yaw)}"] = np.r_[
                PLANNED[0], PLANNED[1] + dy, 0, np.cos(theta), 0, 0, np.sin(theta)
            ]
    return poses


@contextmanager
def scene(layout, work, pose=None):
    from pxr import Gf
    from radcounter.isaac.runtime.simulation import IsaacRadiationSimulation

    with np.load(HERE / "live_states.npz", allow_pickle=False) as archive:
        data = {k: v[:1] for k, v in archive.items()}
    iterator = endpoint_scenes(data, MultipleScatterModel(world_bounds_m=WORLD), work)
    try:
        _, _, original = next(iterator)
        stage = original.stage
        apply_layout(stage, layout)
        if pose is not None:
            body = stage.GetPrimAtPath("/World/LeadShield")
            body.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*pose[:3]))
            body.GetAttribute("xformOp:orient").Set(Gf.Quatd(pose[3], Gf.Vec3d(*pose[4:])))
        sim = IsaacRadiationSimulation(stage, original.configuration)
        (wall,) = (s for s in sim.sources if s.prim_path == "/World/DeconWorkSurface")
        (drum,) = (s for s in sim.sources if s.prim_path == "/World/HiddenContaminatedDrum")
        np.testing.assert_array_equal(wall.element_indices, np.arange(994))
        np.testing.assert_allclose([wall.total_activity_bq, drum.total_activity_bq], [20e6, 50e6])
        deposit = sim._world_position(stage.GetPrimAtPath("/World/DisposalZone"))
        np.testing.assert_allclose(deposit, receiver(layout))
        yield sim, wall, drum
    finally:
        iterator.close()


def geometry_text(sim, xyz):
    lines = ["world " + " ".join(map(str, WORLD[1]))]
    for kind, values in partition(sim.stage, sim.transport._geometry.values()):
        lines.append(kind + " " + " ".join(format(v, ".15g") for v in values))
    lines += ["probe " + " ".join(map(str, p)) for p in xyz]
    return "\n".join(lines) + "\n"


def sites(wall, drum, layout):
    return {"wall": wall.positions_m, "bin": receiver(layout)[None, :], "drum": drum.positions_m}


def reference(binary, folder, stem, origins, geometry, seed, per_site, *, probes_n=18):
    path = folder / f"{stem}.tsv"
    args = [
        str(binary),
        "final",
        str(seed),
        str(len(origins) * per_site),
        str(path),
        str(geometry),
        "--by-site",
    ]
    res = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if res.returncode or any(
        s in res.stdout for s in ("G4Exception", "overlap is detected", "Overlap is detected")
    ):
        failure = res.stdout.find("G4Exception")
        start = max(0, failure - 120)
        raise RuntimeError(
            f"{stem}: " + res.stdout[start : start + 1050] + " ... " + res.stdout[-400:]
        )
    records = [r.split(",")[1:] for r in res.stdout.splitlines() if r.startswith("BASIS,")]
    total = [r.split(",")[1:] for r in res.stdout.splitlines() if r.startswith("FLIGHT,")]
    x = np.asarray(records, dtype=float)
    if (
        x.shape != (len(origins) * probes_n, 9)
        or len(total) != probes_n
        or not np.isfinite(x).all()
    ):
        raise ValueError("incomplete Geant4 response")
    np.testing.assert_array_equal(x[:, :3], np.tile([1121, seed, per_site], (len(x), 1)))
    np.testing.assert_array_equal(x[:, 3], np.repeat(np.arange(len(origins)), probes_n))
    np.testing.assert_array_equal(x[:, 4], np.tile(np.arange(probes_n), len(origins)))
    data = x[:, 5:].reshape(len(origins), probes_n, 4)
    # Conditional direct and scattered entries, first legs of secondaries,
    # and analog scores must reconstruct the original 18 aggregate tallies.
    np.testing.assert_allclose(
        data.sum(0), np.array(total)[:, [15, 16, 10, 8]].astype(float), rtol=2e-10, atol=1e-10
    )
    if (data < 0).any():
        raise ValueError("negative Geant4 score")
    return data * G4_SCALE / per_site


def native(sim, xyz, origins, seed, budget, workers):
    model = MultipleScatterModel(
        histories=budget, workers=workers, seed=int(seed), world_bounds_m=WORLD, cache_mib=0
    )
    detector = sim.configuration.detectors["gamma-counter"]
    return (
        np.stack(
            model.kernel(
                sim.transport,
                origins,
                xyz,
                [LINE],
                [YIELD],
                detector,
                sim.configuration.minimum_distance_m,
            )
        )
        .sum(-1)
        .transpose(1, 2, 0)
    )


def save(path, **kw):
    part = path.with_suffix(".part.npz")
    np.savez_compressed(part, **kw)
    part.replace(path)


def repeat_online(directory, workers=2):
    """Vary the history stream at the online budget, keeping outcomes fixed.

    The 108 maps share sensitivity columns. Use the same stream across all
    states within a replicate, preserving their dependence. Store only the
    total response, as the uncollided term is deterministic.
    """
    seeds = 9211009 + np.arange(30) * 2003
    path = directory / "online_streams.npz"
    stored = {}
    if path.exists():
        with np.load(path) as previous:
            stored = dict(previous)
        np.testing.assert_array_equal(stored["seeds"], seeds[: len(stored["seeds"])])
        if int(stored["histories"]) != 4096:
            raise ValueError("inconsistent repeat budget")
    columns = {}
    for name in (*LAYOUTS, "blocked", "plan", "offset317", "offset421", "offset557"):
        edge = name not in (*LAYOUTS, "blocked")
        layout = "rooms" if edge else name
        with np.load(directory / "basis" / (name + ".npz")) as src, TemporaryDirectory() as work:
            pose = src["pose"] if edge else None
            with scene(layout, Path(work), pose) as (sim, wall, drum):
                if geometry_text(sim, src["xyz"]) != str(src["geometry"]):
                    raise ValueError("different geometry in online repeat")
                groups = list(sites(wall, drum, layout).values())
                np.testing.assert_array_equal(np.vstack(groups), src["site_xyz"])
                old = stored.get(name, np.empty((0, len(src["site_xyz"]), len(src["xyz"]))))
                columns[name] = np.array(
                    [*old]
                    + [
                        np.concatenate(
                            [native(sim, src["xyz"], x, s, 4096, workers)[..., 1] for x in groups]
                        )
                        for s in seeds[len(old) :]
                    ]
                )
        print("Online", name, flush=True)
    save(path, seeds=seeds, histories=4096, **columns)


def run(args):
    from contextlib import ExitStack

    args.output.mkdir(exist_ok=True, parents=True)
    panels = {key: (key, None) for key in LAYOUTS}
    panels.update({k: ("rooms", v) for k, v in placement_poses().items()})
    panels["blocked"] = ("blocked", None)
    # The same straight crossing as plate_motion.py, outside the direct
    # shadow at R. Append controls after the original random stream indices.
    for step in (16, 24):
        y = np.linspace(0.4, 2.6, 25)[step]
        panels[f"cross{step}"] = ("rooms", np.array([11.7, y, 0, 1, 0, 0, 0]))
    with np.load(HERE / "live_states.npz") as states:
        parked = states["initial_pose"][0]
    panels["parked"] = ("rooms", parked)
    with ExitStack() as stack:
        tmp = Path(stack.enter_context(TemporaryDirectory()))
        jobs = {}
        tasks = []
        for m, (name, (layout, pose)) in enumerate(panels.items()):
            edge = pose is not None and not name.startswith("cross")
            panel = "blocked" if layout == "blocked" else "placement" if edge else "wipe"
            if name.startswith("cross") or name == "parked":
                panel = "path"
            if args.panel != panel:
                continue
            if (
                args.check
                and panel == "placement"
                and name not in ("plan", "nominal317", "offset317", "y20_a30")
            ):
                continue
            root = tmp / name
            root.mkdir()
            sim, wall, drum = stack.enter_context(scene(layout, root, pose))
            xyz = edge_probes() if edge else probes(layout)
            geo = root / "geometry.txt"
            geo.write_text(geometry_text(sim, xyz))
            site = sites(wall, drum, layout)
            dest = args.output / f"{name}.npz"
            src_pose = parked if pose is None else pose
            desc = dict(
                geometry=geo.read_text(),
                xyz=xyz,
                initial=wall.activity_bq,
                pose=src_pose,
                site_xyz=np.vstack(list(site.values())),
                parts=list(site.keys()),
            )
            if dest.exists():
                with np.load(dest) as f:
                    for k, v in desc.items():
                        np.testing.assert_array_equal(f[k], v)
                    if int(f["batches"]) != (1 if args.check else BATCHES):
                        raise ValueError("wrong run")
                continue
            sets = {}
            for k, (group, x) in enumerate(site.items()):
                np.savetxt(root / f"{group}.tsv", np.c_[x, np.ones(len(x))], fmt="%.16g")
                # Histories per origin, fixed before inspecting outcomes.
                per = (
                    (2048 if edge else 4096)
                    if group == "wall"
                    else (2097152 if group == "bin" else 1048576)
                )
                if args.check:
                    per = 128 if group == "wall" else 2048
                sets[group] = dict(h=per, results={})
                for i in range(1 if args.check else BATCHES):
                    seed = 510000011 + 1000003 * m + 10007 * i + 503 * k
                    tasks.append(
                        (name, group, i, seed, (args.binary, root, group, x, geo, seed, per))
                    )
            jobs[name] = (sim, site, sets, desc, dest)
            print("Prepared", name, len(sim.transport.geometry_paths), flush=True)
        if not jobs:
            return
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = {
                pool.submit(reference, *job): (name, group, i, seed)
                for name, group, i, seed, job in tasks
            }
            for fut in as_completed(futures):
                name, group, i, seed = futures[fut]
                sim, site, sets, desc, dest = jobs[name]
                try:
                    sets[group]["results"][i] = (seed, fut.result())
                except Exception:
                    for other in futures:
                        other.cancel()
                    raise
                print("G4", name, group, i, flush=True)
                n = 1 if args.check else BATCHES
                if any(len(v["results"]) != n for v in sets.values()):
                    continue
                seeds = []
                values = []
                for value in sets.values():
                    fields = [value["results"][j] for j in range(n)]
                    seeds.append([a for a, _ in fields])
                    values.append(np.stack([v for _, v in fields]))
                streams = np.array([96487] + [7201151 + k * 1009 for k in range(n)])
                budgets = [4096] + [4096 if args.check else 32768] * n
                model = np.array(
                    [
                        np.concatenate(
                            [native(sim, desc["xyz"], x, s, h, args.workers) for x in site.values()]
                        )
                        for s, h in zip(streams, budgets, strict=True)
                    ]
                )
                if not np.isfinite(model).all() or (model < 0).any():
                    raise ValueError("invalid model")
                save(
                    dest,
                    **desc,
                    batches=n,
                    per_site=[v["h"] for v in sets.values()],
                    reference_seeds=seeds,
                    reference=np.concatenate(values, axis=1),
                    native=model,
                    native_seeds=streams,
                    native_budget=budgets,
                )
                print("Finished", name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--panel", choices=["wipe", "placement", "blocked", "path"], required=True)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--check", action="store_true")
    run(p.parse_args())
