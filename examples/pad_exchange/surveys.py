"""Estimate fixed-probe surveys at recorded poses. No feedback to either robot."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "build/native/python"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from radcounter.core.models import DetectorSpec
from radcounter.core.radiation import (
    EmbreeTransportBackend,
    MultipleScatterModel,
    RadiationTriangleMesh,
)
from radcounter.core.radiation.multiple_scatter import photon_materials

PROBES = np.array([[13.79, 0.80, 1.15], [2.35, 0.94, 1.06], [-1.55, 1.01, 0.8]])
SEED = 6701


def obstacles(parts, poses, scene):
    for j,o in enumerate(parts):
        path = o["path"]
        if not path.startswith(("/World/Plant/", "/World/DisposalStorage/", "/World/LeadShield/")):
            continue
        m = np.array(o["matrix"])
        if o["owner"] != "/":
            m = poses[o["owner"]] @ m
        if "transport" not in o:
            raise ValueError("re-export the stage to include its radiation materials")
        material = o["transport"]
        if not material:
            continue
        if o["type"]=="Mesh":
            key = str(j)
            if not np.all(scene[key+"f"]==3):
                raise ValueError(f"expected triangular collision geometry at {path}")
            solid = trimesh.Trimesh(scene[key+"v"], scene[key+"i"].reshape(-1,3), process=False)
        elif o["type"] == "Cube":
            solid = trimesh.creation.box([o["size"]] * 3)
        elif o["type"] == "Cylinder":
            solid = trimesh.creation.cylinder(o["radius"], o["height"], sections=48)
            if o["axis"] != "Z":
                axis = [0, 1, 0] if o["axis"] == "X" else [1, 0, 0]
                solid.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, axis))
        else:
            raise ValueError(path)
        solid.apply_transform(m)
        yield RadiationTriangleMesh(solid.vertices, solid.faces, material, mesh_id=path)


def observations(motion, scene):
    root = Path(__file__).resolve().parents[2]
    cfg = json.loads((root / "configs/scenarios/vertical_slice.runtime.json").read_text())
    probe = DetectorSpec("gamma-counter", **cfg["detectors"]["gamma-counter"])
    parts = json.loads(scene["objects"].item())
    n = next(str(j) for j, part in enumerate(parts) if part["path"] == str(scene["surface"]))
    centers = scene[n + "v"][scene[n + "i"].reshape(-1, 3)].mean(1)
    positions = {k: v for v, k in json.loads(motion["events"].item())}
    track = motion["track"]
    inventory = motion["inventory"]
    surface = motion["surface"]
    stages = [
        ("initial", "survey"),
        ("held", "withdraw"),
        ("stored", "travel to rack"),
        ("shield", "placed"),
        ("final", "complete"),
    ]
    rng = np.random.default_rng(SEED)
    for stage, event in stages:
        tick = (
            positions[event]
            if event != "withdraw"
            else next(t for t, k in json.loads(motion["events"].item()) if k == event)
        )
        sample = min((tick + 1) // 2, len(track) - 1)
        poses = dict(zip(motion["paths"], track[sample].transpose(0, 2, 1), strict=True))
        transform = np.asarray(parts[int(n)]["matrix"])
        owner = parts[int(n)]["owner"]
        if owner != "/":
            transform = poses[owner] @ transform
        emitters = centers @ transform[:3,:3].T + transform[:3,3]
        wall = surface[np.searchsorted(motion["ticks"], sample * 2, side="right") - 1]
        total, p1, p2, a, b = inventory[sample]
        if abs(wall.sum() - total) > 1e-4 or abs(total + p1 + p2 + a + b - 20e6) > 1e-4:
            raise ValueError("Stored and residual activities disagree")
        backend = EmbreeTransportBackend()
        backend.build_scene(list(obstacles(parts, poses, scene)), photon_materials())
        rate = np.full(3, np.sum(probe.background_cps_per_bin))
        groups = [(emitters, wall)]
        for name, amount in [("CartridgeA", p1 + a), ("CartridgeB", p2 + b)]:
            pos = poses["/World/" + name] @ np.array([0, 0, -0.020, 1])
            groups.append((pos[:3][None, :], np.array([amount])))
        for j, part in enumerate(parts):
            key = str(j)
            if key+"bq" not in scene:
                continue
            points = scene[key+"v"][scene[key+"i"].reshape(-1,3)].mean(1)
            m = np.asarray(part["matrix"])
            if part["owner"]!="/":
                m = poses[part["owner"]] @ m
            groups.append((points @ m[:3,:3].T + m[:3,3], scene[key+"bq"]))
        for j, (sources, weights) in enumerate(groups):
            if weights.sum() == 0:
                continue
            model = MultipleScatterModel(
                histories=32768,
                seed=SEED + 100000 * j,
                workers=3,
                world_bounds_m=((-28.0, -25.0, -6.0), (28.0, 25.0, 6.0)),
            )
            _, counts = model.kernel(backend, sources, PROBES, [661.657], [0.851], probe, 0.05)
            rate += weights @ counts.sum(-1)
        rate /= 1 + probe.dead_time_s * rate
        if not np.isfinite(rate).all():
            raise ValueError("Invalid count rates")
        yield [
            stage,
            20,
            *(round(num / 1e6, 6) for num in (total, p1 + p2, a + b)),
            *np.round(rate, 5),
            *rng.poisson(rate * 20),
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", type=Path, default=Path("motion.npz"))
    parser.add_argument("--scene", type=Path, default=Path("scene.npz"))
    parser.add_argument("--out", type=Path, default=Path("surveys.csv"))
    args = parser.parse_args()
    with (
        np.load(args.motion, allow_pickle=False) as m,
        np.load(args.scene, allow_pickle=False) as s,
    ):
        rows = list(observations(m, s))
    with args.out.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "stage",
                "window_s",
                "wall_MBq",
                "pad_MBq",
                "case_MBq",
                "R_cps",
                "W_cps",
                "P_cps",
                "R_counts",
                "W_counts",
                "P_counts",
            ]
        )
        writer.writerows(rows)


if __name__ == "__main__":
    main()
