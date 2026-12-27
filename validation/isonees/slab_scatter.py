"""Slab and distance control, independent of the transfer-room comparison.

The archived Geant4 11.3.2 runs used a 0.7 mm production range cut. They count
hit histories, whereas the new solver estimates photon entries. Keep this
sensitivity check separate from the matched Geant4 11.2.1 entry comparison.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def archived_runs():
    root = HERE.parents[1] / "artifacts/isonees2027"
    archive = json.loads((root / "photon-final/comparisons.json").read_text())
    for run in archive["comparisons"]:
        case = run["case"]
        if run["status"] != "success" or case["slab_material"] != "lead":
            raise ValueError("unexpected slab reference")
        yield (
            case["case_id"],
            case["distance_m"],
            1000 * case["slab_thickness_m"],
            case["slab_angle_deg"],
            run["spec"]["seed"],
            run,
        )
    thick = root / "photon-thick-boundary"
    for path in sorted((thick / "attempts").glob("*.json")):
        attempt = json.loads(path.read_text())
        key = attempt["spec"]["scenario_id"]
        if attempt["status"] != "success" or key != "lead_50mm_d1_a0":
            raise ValueError("unexpected thick boundary")
        run = json.loads((thick / "executions" / path.stem / "comparison.json").read_text())
        yield key, 1.0, 50.0, 0.0, attempt["spec"]["seed"], run


def extract(writer):
    writer.writerow(
        [
            "case",
            "range_m",
            "thickness_mm",
            "angle_deg",
            "seed",
            "direct_cps",
            "total_cps",
            "legacy_cps",
        ]
    )
    for key, d, depth, angle, seed, run in archived_runs():
        meta = run["reference"]["metadata"]
        if int(meta["geant4_version_number"]) != 1132 or int(meta["native_action_seed"]) != seed:
            raise ValueError(f"unexpected reference for {key}")
        metrics = run["metrics"]
        writer.writerow(
            [
                key,
                d,
                depth,
                angle,
                seed,
                metrics["reference_primary_rate_cps"],
                metrics["reference_total_rate_cps"],
                metrics["embree_primary_rate_cps"],
            ]
        )


def compare(writer, source):
    import trimesh
    from scatter_benchmark import backend, response, score

    from radcounter.core.radiation.embree_native import RadiationTriangleMesh
    from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

    with source.open() as f:
        cases = {r["case"]: r for r in csv.DictReader(f)}
    if len(cases) != 10:
        raise ValueError("nine main distance/slab cases and one thick boundary required")
    writer.writerow(["case", "seed", "histories", "direct_cps", "total_cps"])
    probe = response()
    for name, data in cases.items():
        d = float(data["range_m"])
        thickness = float(data["thickness_mm"]) * 0.001
        parts = []
        if thickness > 0:
            a = np.deg2rad(float(data["angle_deg"]))
            slab = trimesh.creation.box(extents=[thickness, 2, 2])
            slab.apply_transform(trimesh.transformations.rotation_matrix(a, [0, 0, 1]))
            slab.apply_translation([d / 2, 0, 0])
            parts.append(RadiationTriangleMesh(slab.vertices, slab.faces, "lead"))
        scene = backend(parts)
        for b in range(6):
            # Reuse each stream across slab thicknesses and angles.
            model = MultipleScatterModel(
                histories=131072,
                seed=8_103_011 + b * 1009,
                workers=2,
                probe_radius_m=0.038,
                world_bounds_m=((-20.5,) * 3, (20.5,) * 3),
            )
            raw = score(model, scene, np.zeros((1, 3)), np.array([[d, 0, 0]]), np.ones(1), probe)
            # One second at 10 MBq, 0.851 photons per decay.
            cps = raw[0] * 8.51
            writer.writerow(
                [name, model.seed, model.histories, f"{cps[0]:.9g}", f"{cps[1:5].sum():.9g}"]
            )
            sys.stdout.flush()


def thick_geometry():
    import trimesh
    from scatter_benchmark import backend

    from radcounter.core.radiation.embree_native import RadiationTriangleMesh

    world, block, *receivers = (HERE / "lead_geometry.txt").read_text().splitlines()
    bounds = np.array(world.split()[1:], dtype=float)
    corners = np.array(block.split()[1:], dtype=float).reshape(3, 2)
    slab = trimesh.creation.box(extents=corners[:, 1] - corners[:, 0])
    slab.apply_translation(corners.mean(axis=1))
    scene = backend([RadiationTriangleMesh(slab.vertices, slab.faces, "lead")])
    probes = np.array([r.split()[1:] for r in receivers], dtype=float)
    return scene, probes, (-bounds, bounds)


def thick_profile(writer):
    """Test the low-flux case on the same probe axis as the new Geant4 run."""
    from scatter_benchmark import SCORES, response, score

    from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

    scene, probes, bounds = thick_geometry()
    writer.writerow(["seed", "histories", "station", "range_m", *SCORES])
    detector = response()
    for b in range(6):
        model = MultipleScatterModel(
            histories=524288,
            seed=8_505_017 + b * 1009,
            workers=2,
            probe_radius_m=0.038,
            world_bounds_m=bounds,
        )
        values = score(model, scene, np.zeros((1, 3)), probes, np.ones(1), detector)
        for j, row in enumerate(values):
            writer.writerow(
                [model.seed, model.histories, j, probes[j, 0], *(f"{v:.10g}" for v in row)]
            )
        sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--extract", action="store_true")
    mode.add_argument("--archive", type=Path)
    mode.add_argument("--lead-profile", action="store_true")
    args = parser.parse_args()
    out = csv.writer(sys.stdout, lineterminator="\n")
    if args.extract:
        extract(out)
    elif args.lead_profile:
        thick_profile(out)
    else:
        compare(out, args.archive)
