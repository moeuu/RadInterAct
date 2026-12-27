"""Paired runtime benchmark during a moving-shield edit in the four-room USD scene.

Interpolate 24 poses between the original nominal endpoints. Reuse histories
and receiver scores only where the edited geometry cannot change them.
Both paths see identical geometry and random streams.
This is a kernel benchmark, excluding the robot, renderer and geometry commit.
"""

import argparse
import csv
import itertools
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from cohort_comparison import archive
from robot_replay import endpoint_scenes
from scatter_summary import SEEDS


def fixture(assembly):
    data, _, _ = archive()
    if assembly:
        # Benchmark the same translation sequence with multipart equipment.
        # Only the initial scene is needed. The case has a moving point emitter.
        data = {k: v[:1] for k, v in data.items()}
        data["initial_pose"] = np.array([[4.8, 2.8, 0.0, 1.0, 0, 0, 0]])
        data["initial_cargo"] = np.array([[[2.4, 0, 0.5, 1, 0, 0, 0], [0, 3, 0.65, 1, 0, 0, 0]]])
        data["cargo"] = data["initial_cargo"]
    return data


def shadow_cost(work, workers):
    """Isolate the moving frame crossing the view from the wall to the room center."""
    from pxr import Gf

    from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

    model = MultipleScatterModel(uncollided_only=True, workers=workers)
    stages = endpoint_scenes(fixture("frame"), model, work)
    _, _, sim = next(stages)
    body = sim.stage.GetPrimAtPath("/World/LeadShield").GetAttribute("xformOp:translate")
    detector = sim.configuration.detectors["gamma-counter"]
    positions = np.asarray([d.position_m for d in sim.detectors])
    (wall,) = (source for source in sim.sources if source.source_type == "surface")
    if len(positions) != 6 or len(wall.positions_m) != 994:
        raise ValueError("expected six probes viewing the irregular wall")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["step", "x_m", "y_m", "workers", "wall_ms", "cpu_ms", *[f"rate_{i}_cps" for i in range(6)]]
    )
    # Omit two warm-up poses. No detector locations, source samples or
    # directional accuracy settings change across implementations.
    for i, p in enumerate(np.linspace([3.10, 0.22, 0], [3.20, 0.33, 0], 26)):
        body.Set(Gf.Vec3d(*p))
        sim.synchronize()
        start, cpu = time.perf_counter(), time.process_time()
        direct, _ = model.kernel(
            sim.transport, wall.positions_m, positions, [661.657], [0.851], detector, 0.05
        )
        rates = wall.activity_bq @ direct.sum(-1)
        elapsed, used = time.perf_counter() - start, time.process_time() - cpu
        if i >= 2:
            writer.writerow([i - 1, p[0], p[1], workers, 1000 * elapsed, 1000 * used, *rates])
    stages.close()


def run(work, workers, histories, crossing=False, assembly=None):
    from pxr import Gf

    from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

    data = fixture(assembly)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "seed",
            "step",
            "workers",
            "histories",
            "full_s",
            "reuse_s",
            "reused_apertures",
            "total_apertures",
            "reused_blocks",
            "total_blocks",
            "cache_bytes",
            "work_monitor_cps",
            "max_abs_delta_cps",
            *(["assembly", "moving_meshes", "ungrouped_s"] if assembly else []),
        ]
    )
    target = np.array((11.7, 2.6, 0.0)) if crossing else data["pose"][0, :3]
    if assembly == "carrier":
        target = np.array([-4.6, 2.6, 0.50])
    orders = tuple(itertools.permutations(range(3 if assembly else 2)))
    for k, seed in enumerate(SEEDS):
        models = [
            MultipleScatterModel(histories=histories, workers=workers, seed=seed, cache_mib=size)
            for size in ((0, 96, 96) if assembly else (0, 96))
        ]
        iterator = endpoint_scenes(data, models[1], work)
        _, _, sim = next(iterator)
        name = "HiddenContaminatedDrum" if assembly == "carrier" else "LeadShield"
        body = sim.stage.GetPrimAtPath("/World/" + name).GetAttribute("xformOp:translate")
        if crossing:
            # Sweep continuously across the bundle of rays from the wall
            # to R, rather than assuming a remote plate is representative.
            body.Set(Gf.Vec3d(11.7, 0.4, 0.0))
            sim.transport.synchronize_transforms()
        detector = sim.configuration.detectors["gamma-counter"]
        xyz = np.asarray([d.position_m for d in sim.detectors])
        (work_index,) = np.flatnonzero(np.all(np.isclose(xyz, [11.1, 1.65, 0.8]), axis=1))
        if len(sim.transport.geometry_paths) != (110 if assembly else 74) or len(xyz) != 6:
            raise ValueError("wrong facility fixture")
        count = sum(len(s.positions_m) for s in sim.sources) * len(xyz)

        def measure(model, sim=sim, xyz=xyz, detector=detector):
            totals = np.zeros((2, len(xyz), 4))
            start = time.perf_counter()
            for src in sim.sources:
                response = model.kernel(
                    sim.transport, src.positions_m, xyz, [661.657], [0.851], detector, 0.05
                )
                totals += np.einsum("s,tsdb->tdb", src.activity_bq, response)
            return totals, time.perf_counter() - start

        for model in models:
            measure(model)
        previous = models[1].statistics
        for step, pose in enumerate(np.linspace(body.Get(), target, 25)[1:], 1):
            body.Set(Gf.Vec3d(*pose))
            changed = sim.synchronize()
            if not changed:
                raise ValueError("rigid edit not committed")
            if assembly == "carrier":
                (moved,) = (s for s in sim.sources if s.prim_path.endswith("/" + name))
                np.testing.assert_allclose(moved.positions_m[0], pose)
            edit = sim.transport.latest_photon_edit
            ungrouped = (*edit[:2], tuple(sim.transport._ray_cache_changes[-1]))
            results = {}
            for index in orders[(step + k) % len(orders)]:
                # Same meshes and seed. Only the edit rejection bounds differ.
                sim.transport.latest_photon_edit = ungrouped if index == 2 else edit
                results[index] = measure(models[index])
            sim.transport.latest_photon_edit = edit
            a, b = results[0], results[1]
            difference = 0.0
            for values, _ in results.values():
                difference = max(difference, abs(a[0] - values).max())
                np.testing.assert_allclose(a[0], values, atol=1e-12, rtol=1e-12)
            current = models[1].statistics
            writer.writerow(
                [
                    seed,
                    step,
                    workers,
                    histories,
                    round(a[1], 7),
                    round(b[1], 7),
                    current["reused_apertures"] - previous["reused_apertures"],
                    count,
                    current["reused_blocks"] - previous["reused_blocks"],
                    current["blocks"] - previous["blocks"],
                    current["cached_bytes"],
                    float(b[0][1, work_index].sum()),
                    difference,
                    *([assembly, len(changed), round(results[2][1], 7)] if assembly else []),
                ]
            )
            previous = current
        sys.stdout.flush()
        iterator.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--histories", type=int, default=4096)
    scene = parser.add_mutually_exclusive_group()
    scene.add_argument("--crossing", action="store_true", help="move across the wall-to-R paths")
    scene.add_argument("--assembly", choices=["frame", "carrier"])
    scene.add_argument("--aperture", action="store_true", help="measure direct partial-shadow cost")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        if args.aperture:
            shadow_cost(Path(directory), args.workers)
        else:
            run(Path(directory), args.workers, args.histories, args.crossing, args.assembly)
