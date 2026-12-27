"""Compute a synthetic detector trace from the recorded PhysX motion with RadInterAct."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import trimesh
from layout import DRUM, DURATION, FPS, HUBS, POSTS, SENSOR, SHELL
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "build/native/python"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from radcounter.core.models import DetectorSpec, EmissionLine, IsotopeSpec, PointSourceState
from radcounter.core.radiation import (
    EmbreeTransportBackend,
    MultipleScatterModel,
    RadiationForwardModel,
    RadiationTriangleMesh,
)
from radcounter.core.radiation.multiple_scatter import photon_materials


def geometry():
    def part(m, name, material):
        return RadiationTriangleMesh(m.vertices, m.faces, material, mesh_id=name)

    for name, position, size in SHELL + POSTS:
        m = trimesh.creation.box(extents=size)
        yield part(m.apply_translation(position), name, "concrete")
    drum = trimesh.creation.annulus(r_min=0.2865, r_max=0.288, height=0.885, sections=64)
    orientation = trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])
    drum.apply_transform(orientation).apply_translation(DRUM)
    yield part(drum, "WallOfDrum", "steel")
    for side in (-1, 1):
        cap = trimesh.creation.cylinder(0.288, 0.0015, sections=64)
        end = np.add(DRUM, (side * 0.44325, 0, 0))
        cap.apply_transform(orientation).apply_translation(end)
        yield part(cap, f"DrumEnd{side}", "steel")


def track(poses):
    if poses.shape != (DURATION * FPS + 1, len(HUBS) + 1, 7) or not np.isfinite(poses).all():
        raise ValueError("Expected a complete finite track of seven bodies in metres and xyzw")
    spin = Rotation.from_quat(poses[:, 0, 3:])
    return poses[:, 0, :3] + spin.apply(SENSOR)


def sample(poses):
    detector_path = track(poses)
    scene = EmbreeTransportBackend()
    scene.build_scene(list(geometry()), photon_materials())
    probe = DetectorSpec(
        "Pod",
        [0, 800],
        [80, 300, 661.657],
        np.array([[180], [110], [75]]) * 1e-6,
        [2.0],
        dead_time_s=1e-6,
    )
    isotope = IsotopeSpec("Cs-137", (EmissionLine(661.657, 0.851),))
    source = PointSourceState(
        source_id="Test",
        position_world_m=np.array(DRUM),
        isotope_id=isotope.isotope_id,
        activity_bq=5e6,
    )
    model = MultipleScatterModel(
        histories=32768, workers=3, seed=6701, world_bounds_m=((-12, -3, -1), (12, 3, 5))
    )
    solver = RadiationForwardModel(scene, buildup_model=model)
    # A fixed sampling stream lets neighbouring detector positions share photon histories.
    rates = []
    for start in range(0, len(detector_path), 48):
        batch = detector_path[start : start + 48]
        measurement = solver.predict_point_count_rate(
            batch, [source], {isotope.isotope_id: isotope}, probe
        )
        rates.extend(measurement.count_rate_cps_per_bin.sum(axis=1))
    rates = np.array(rates)
    if not np.isfinite(rates).all() or rates.min() < 0:
        raise RuntimeError("Invalid detector trace")
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(poses[:, 0, :2], axis=0), axis=1))]
    for second in range(DURATION):
        span = slice(second * FPS, (second + 1) * FPS + 1)
        yield (
            second,
            second + 1,
            round(distance[(second + 1) * FPS], 3),
            round(float(np.trapezoid(rates[span], dx=1 / FPS)), 3),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(sample(np.load(args.drive, allow_pickle=False)))
    with args.output.open("w", newline="") as dst:
        writer = csv.writer(dst, lineterminator="\n")
        writer.writerow(["start_s", "end_s", "distance_m", "expected_cps"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
