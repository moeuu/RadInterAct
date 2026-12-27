"""Weak-field accuracy at the three fixed geometries in run_scatter_reference --weak."""

import argparse
import csv
import sys
import time

import numpy as np
from scatter_benchmark import BOUNDS, SCORES, response, room, score, source_points
from slab_scatter import thick_geometry

from radcounter.core.models.config import EmissionCone
from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

# The top of the store subtends different angles at the two heights.
# The plate cone is centered on the detector array.
CONES = {
    "slab": EmissionCone(axis_world=(1, 0, 0), half_angle_deg=30),
    "store": EmissionCone(axis_world=(0, 0, 1), half_angle_deg=48),
    "raised": EmissionCone(axis_world=(0, 0, 1), half_angle_deg=65),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, default=12)
    parser.add_argument("--histories", type=int, default=524288)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rayleigh-samples", type=int, default=0)
    parser.add_argument("--first-seed", type=int, default=37_000_019)
    parser.add_argument(
        "--bias", type=float, help="override the slab-only first-flight mixture for all cases"
    )
    parser.add_argument("--cases", nargs="+", default=["slab", "store", "raised"])
    parser.add_argument(
        "--profiles", action="store_true", help="one row per solve with all 18 spatial scores"
    )
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument(
        "--focus",
        action="store_true",
        help="sample a mixture with the geometry-specific emission cone",
    )
    comparison.add_argument(
        "--paired",
        action="store_true",
        help="alternate the reference and cone order and record the spatial means",
    )
    args = parser.parse_args()
    if min(args.batches, args.histories, args.workers) < 1:
        parser.error("positive budget required")
    single = response()
    slab = thick_geometry()
    closed, poses = room("covered")
    out = csv.writer(sys.stdout, lineterminator="\n")
    if args.profiles:
        out.writerow(
            [
                "source",
                "seed",
                "histories",
                "first_flight_bias",
                "cone_half_angle_deg",
                "cone_fraction",
                "rayleigh_samples",
                "cpu_s",
                *[f"score_{j}" for j in range(18)],
            ]
        )
    elif args.paired:
        out.writerow(
            [
                "source",
                "seed",
                "histories",
                "first_flight_bias",
                "cone_half_angle_deg",
                "cone_fraction",
                *(["rayleigh_samples"] if args.rayleigh_samples else []),
                "mean_per_million",
                "collisions",
                "cpu_s",
            ]
        )
    else:
        out.writerow(
            [
                "source",
                "seed",
                "histories",
                "station",
                *SCORES,
                "collisions",
                "wall_s",
                "cpu_s",
                "first_flight_bias",
                *(["rayleigh_samples"] if args.rayleigh_samples else []),
                *(["cone_half_angle_deg", "cone_fraction"] if args.focus else []),
            ]
        )
    for b in range(args.batches):
        for name in args.cases:
            if name == "slab":
                scene, probes, bounds = slab
                sites, weights = np.zeros((1, 3)), np.ones(1)
            else:
                scene, probes, bounds = closed, poses, BOUNDS
                sites, weights = source_points(name, None)
            seed = args.first_seed + 1013 * b + ("slab", "store", "raised").index(name)
            order = (False, True) if b % 2 == 0 else (True, False)
            for focus in order if args.paired else (args.focus,):
                model = MultipleScatterModel(
                    seed=seed,
                    histories=args.histories,
                    workers=args.workers,
                    probe_radius_m=0.038,
                    world_bounds_m=bounds,
                    first_flight_bias=(0.4 if name == "slab" else 0.0)
                    if args.bias is None
                    else args.bias,
                    importance_cone=CONES[name] if focus else None,
                    rayleigh_samples=args.rayleigh_samples,
                    cache_mib=0,
                )
                now, cpu = time.perf_counter(), time.process_time()
                rows = score(model, scene, sites, probes, weights, single)
                wall, cpu = time.perf_counter() - now, time.process_time() - cpu
                if args.paired or args.profiles:
                    profile = rows[:, 1:5].sum(1) if name == "slab" else rows[:, -2:].sum(1)
                    cone = model.importance_cone
                    out.writerow(
                        [
                            name,
                            seed,
                            args.histories,
                            model.first_flight_bias,
                            cone.half_angle_deg if cone else 0,
                            cone.mixture_fraction if cone else 0,
                            *(
                                [args.rayleigh_samples, cpu, *profile]
                                if args.profiles
                                else [
                                    *([args.rayleigh_samples] if args.rayleigh_samples else []),
                                    profile.mean(),
                                    model.statistics["collisions"],
                                    cpu,
                                ]
                            ),
                        ]
                    )
                    continue
                for j, row in enumerate(rows):
                    out.writerow(
                        [
                            name,
                            seed,
                            args.histories,
                            j,
                            *[f"{v:.12g}" for v in row],
                            model.statistics["collisions"],
                            f"{wall:.6f}",
                            f"{cpu:.6f}",
                            model.first_flight_bias,
                            *([args.rayleigh_samples] if args.rayleigh_samples else []),
                            *(
                                [CONES[name].half_angle_deg, CONES[name].mixture_fraction]
                                if args.focus
                                else []
                            ),
                        ]
                    )
            sys.stdout.flush()


if __name__ == "__main__":
    main()
