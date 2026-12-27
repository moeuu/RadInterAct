"""Time and score the public RadInterAct solver on the Geant4 transfer fixture.

Pipe stdout to CSV. Each row gives one station in one independent replicate,
in entries per million emitted photons or area-weighted equivalents. Timing
includes launch, all terminals and the linear combination of emitting sites.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import trimesh

from radcounter.core.models.radiation import DetectorSpec, MaterialSpec
from radcounter.core.radiation.embree_native import EmbreeTransportBackend, RadiationTriangleMesh
from radcounter.core.radiation.materials import MaterialTable
from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE.parents[1] / "configs/scenarios/vertical_slice.runtime.json").read_text())
BOUNDS = ((-18, -8, -6), (18, 8, 6))
RADIUS_M = 0.038
ENERGY = 661.657
AREA = np.pi * RADIUS_M**2
NORM = 75e-6
SCORES = ["uncollided", "below80", "from80", "from300", "from600", "area0", "area2"]
STATES = [(p, s) for p in ("open", "covered") for s in ("wall", "store", "raised")]


def response():
    """Score the same four entry bands and two nonzero synthetic bins as C++."""
    detector = DetectorSpec("counter", **CONFIG["detectors"]["gamma-counter"])
    # Adjacent knots give a step at each half-open band edge.
    edges = np.array([80.0, 300.0, 600.0])
    energy = np.sort(np.r_[5.0, np.nextafter(edges, 0), edges, ENERGY])
    bands = np.eye(4)[np.searchsorted(edges, energy, side="right")]
    areas = np.array([detector.effective_area_m2_at(e) if e >= 80 else np.zeros(4) for e in energy])
    if areas[:, [1, 3]].any() or areas[-1, 2] != NORM:
        raise ValueError("reference assumes synthetic bins 0 and 2 with a 75 mm^2 peak area")
    weights = np.column_stack((bands, areas[:, [0, 2]] / NORM))
    return DetectorSpec("entry", np.arange(7), energy, AREA * weights, np.zeros(6))


def backend(meshes):
    materials = MaterialTable(
        tuple(
            MaterialSpec(name, values["energy_keV"], values["mu_m_inv"])
            for name, values in CONFIG["materials"].items()
        )
    )
    transport = EmbreeTransportBackend()
    # Both components are returned by one operator with the same air and
    # solid cross sections. The primary-only control is its zero-collision term.
    transport.build_scene(meshes, materials)
    return transport


def room(port):
    meshes, probes = [], []
    for line in (HERE / "transfer_geometry.txt").read_text().splitlines():
        kind, *values = line.split()
        coords = np.array(values, dtype=float)
        if kind == "probe":
            probes.append(coords)
            continue
        if kind == "cover":
            if port == "open":
                continue
            kind = "lead"
        lo, hi = coords[::2], coords[1::2]
        solid = trimesh.creation.box(extents=hi - lo)
        solid.apply_translation((hi + lo) / 2)
        meshes.append(RadiationTriangleMesh(solid.vertices, solid.faces, kind))
    if len(probes) != 18 or port not in ("open", "covered"):
        raise ValueError("invalid transfer geometry")
    return backend(meshes), np.array(probes)


def source_points(name, wall):
    if name == "wall":
        return np.ascontiguousarray(wall[:, :3]), wall[:, 3] / wall[:, 3].sum()
    if name not in ("store", "raised"):
        raise ValueError(name)
    return np.array([[-4.6, 2.6, 0.70 if name == "raised" else 0.02]]), np.ones(1)


def score(model, scene, origins, targets, fractions, spec):
    direct, total = model.kernel(scene, origins, targets, [ENERGY], [1.0], spec)
    return (
        np.column_stack(
            (
                np.einsum("s,sd->d", fractions, direct[:, :, :4].sum(axis=2)),
                np.einsum("s,sdb->db", fractions, total),
            )
        )
        * 1e6
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wall", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batches", type=int, default=6)
    parser.add_argument("--histories", type=int, nargs="+", default=[4096, 32768])
    args = parser.parse_args()
    if min(args.batches, args.workers, *args.histories) < 1:
        parser.error("positive budgets, workers and batches required")
    wall = np.loadtxt(args.wall)
    if wall.shape != (854, 4) or not np.isfinite(wall).all() or (wall[:, 3] <= 0).any():
        raise ValueError("expected the 854 active transfer sites")
    spec = response()
    scenes = {p: room(p) for p in ("open", "covered")}
    # Physics and mesh setup are outside transport timing in both codes.
    scene, targets = scenes["open"]
    MultipleScatterModel(histories=8, world_bounds_m=BOUNDS).kernel(
        scene, wall[:1, :3], targets[:1], [ENERGY], [1.0], spec
    )
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "port",
            "source",
            "seed",
            "requested",
            "histories",
            "collisions",
            "station",
            *SCORES,
            "workers",
            "wall_s",
            "cpu_s",
        ]
    )
    for requested in args.histories:
        for i in range(args.batches):
            for number, (port, name) in enumerate(STATES):
                scene, targets = scenes[port]
                sites, weights = source_points(name, wall)
                seed = 2_900_023 + 50_021 * number + 1013 * i
                model = MultipleScatterModel(
                    histories=requested,
                    workers=args.workers,
                    seed=seed,
                    probe_radius_m=RADIUS_M,
                    world_bounds_m=BOUNDS,
                )
                start, cpu_start = time.perf_counter(), time.process_time()
                values = score(model, scene, sites, targets, weights, spec)
                elapsed = time.perf_counter() - start
                cpu = time.process_time() - cpu_start
                effort = model.statistics
                for j, row in enumerate(values):
                    writer.writerow(
                        [
                            port,
                            name,
                            seed,
                            requested,
                            effort["histories"],
                            effort["collisions"],
                            j,
                            *(f"{v:.10g}" for v in row),
                            args.workers,
                            f"{elapsed:.8f}",
                            f"{cpu:.8f}",
                        ]
                    )
                sys.stdout.flush()


if __name__ == "__main__":
    main()
