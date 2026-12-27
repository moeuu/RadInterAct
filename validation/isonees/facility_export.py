"""Export tagged USD volumes and all sources for a Geant4 endpoint test.

Partition touching CAD boxes into non-overlapping Geant4 daughters. The lead
floor displaces concrete. Subtract steel blocks from the intersecting equipment prisms.
No RadInterAct detector scores or trajectories enter the reference calculation.
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np
from robot_replay import WORLD, endpoint_scenes


def exclude(block, obstacle):
    """Split a rectangular solid into at most six blocks outside the intersection."""
    lo, hi = block.copy()
    start = np.maximum(lo, obstacle[0])
    stop = np.minimum(hi, obstacle[1])
    if np.any(stop <= start):
        yield block
        return
    for axis in range(3):
        if lo[axis] < start[axis]:
            edge = hi.copy()
            edge[axis] = start[axis]
            yield np.array((lo, edge))
            lo[axis] = start[axis]
        if stop[axis] < hi[axis]:
            edge = lo.copy()
            edge[axis] = stop[axis]
            yield np.array((edge, hi))
            hi[axis] = stop[axis]


def partition(stage, records, origin=None):
    from pxr import UsdGeom

    boxes = {"concrete": [], "lead": [], "steel": []}
    prisms = []
    plates = []
    equipment = []
    portable = stage.GetPrimAtPath("/World/DisposalStorage/WipeReceiver").IsValid()
    origin = np.zeros(3) if origin is None else np.asarray(origin)
    for obj in records:
        # Use transformed vertices. Cache bounds include roundoff padding.
        material = obj.material_signature[0]
        prim = stage.GetPrimAtPath(obj.prim_path)
        rotation = obj.world_transform[:3, :3]
        points = obj.local_vertices @ rotation.T + obj.world_transform[:3, 3] - origin
        lower, upper = points.min(axis=0), points.max(axis=0)
        bounds = np.round([lower, upper], 6)
        # A mass-matched sheet may be tested in the original storage geometry.
        sheet = obj.prim_path.startswith(("/World/LeadShield/", "/World/SecondSheet/")) and bool(
            stage.GetPrimAtPath("/World/LeadShield/TopTie")
            or stage.GetPrimAtPath("/World/LeadShield/Deck")
        )
        body = (
            sheet
            or portable
            and obj.prim_path.startswith(
                (
                    "/World/LeadShield/",
                    "/World/MovableObstacle/",
                    "/World/HiddenContaminatedDrum/",
                    "/World/DisposalStorage/WipeReceiver/",
                )
            )
        )
        if obj.prim_path == "/World/Plant/ServiceWall" and material == "steel":
            body = True
        if body or not np.allclose(rotation, np.diag(rotation.diagonal()), atol=1e-13):
            allowed = ("lead", "steel") if body else ("lead",)
            if material not in allowed or not prim.IsA(UsdGeom.Cube):
                raise ValueError(f"unhandled rotation: {obj.prim_path}")
            scale = np.linalg.norm(rotation, axis=0)
            axes = rotation / scale
            np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=1e-9)
            np.testing.assert_allclose(np.linalg.det(axes), 1.0, atol=1e-9)
            half = np.ptp(obj.local_vertices, axis=0) * scale / 2
            if body:
                # Recover the dimensions of the butt joints on the authored
                # grid. USD scale ops use single precision, positions use double.
                size = half.round(7)
                np.testing.assert_allclose(half, size, atol=3e-8, rtol=0)
                axes_extent = np.abs(axes) @ size
                center = (lower + upper) / 2
                equipment.append(
                    (
                        np.stack([center - axes_extent, center + axes_extent]),
                        material,
                        np.r_[center, size, axes.T.ravel()],
                    )
                )
                continue
            plates.append((bounds, np.r_[0.5 * (lower + upper), half, axes.T.ravel()]))
            continue
        if prim.IsA(UsdGeom.Cube):
            boxes[material].append(bounds)
        elif prim.IsA(UsdGeom.Mesh) and obj.prim_path == "/World/Plant/Floor":
            # A closed, unscaled cuboid mesh lets the wheels cross the large slab.
            # Only export it as a box if the actual eight vertices and twelve
            # triangles are exactly on its six boundary planes.
            if len(points) != 8 or len(obj.local_triangles) != 12 or not np.all(
                (points == lower) | (points == upper)
            ) or len(np.unique(points, axis=0)) != 8:
                raise ValueError("floor is not a closed box")
            if not (np.ptp(points[np.asarray(obj.local_triangles)], axis=1) == 0).any(1).all():
                raise ValueError("floor triangle outside boundary planes")
            boxes[material].append(bounds)
        elif prim.IsA(UsdGeom.Cylinder) and material == "steel":
            axis = "XYZ".index(str(prim.GetAttribute("axis").Get()))
            sides = (len(points) - 2) // 2
            radial = np.delete(bounds[1] - bounds[0], axis)
            if sides != 64 or not np.isclose(*radial):
                raise ValueError("expected a circular 64-sided prism")
            prisms.append((axis, bounds))
        else:
            raise ValueError(f"unexpected fixture component: {obj.prim_path}")
    occupied, steel = [], []
    foot_cuts = [[] for _ in equipment]
    for material in ("lead", "steel", "concrete"):
        for box in boxes[material]:
            parts = [box]
            for other in occupied:
                parts = [part for candidate in parts for part in exclude(candidate, other)]
            for part in parts:
                cutters = []
                for j, (body, medium, placement) in enumerate(equipment):
                    overlap = np.minimum(body[1], part[1]) - np.maximum(body[0], part[0])
                    if np.all(overlap > 1e-11):
                        # Resting feet can penetrate the floor by a small
                        # solver tolerance. The denser material wins in both codes.
                        if (
                            material not in ("lead", "concrete")
                            or medium != "steel"
                            or overlap[2] > 0.0001
                        ):
                            raise ValueError(
                                f"unexpected payload intersection {material} {overlap}"
                            )
                        if material == "lead":
                            foot_cuts[j].append(part.T.ravel())
                        else:
                            cutters.append(placement)
                if cutters:
                    yield (
                        "trimmed_concrete",
                        np.concatenate([part.T.ravel(), [len(cutters)], *cutters]),
                    )
                else:
                    yield material, part.T.ravel()
                if material == "steel":
                    steel.append(part)
            occupied.append(box)
    for bounds, placement in plates:
        # Never replace a tilted shield by its axis-aligned bounding box.
        # The free-standing plate must not require a Boolean cut in other parts.
        for other in occupied + [b for _, b in prisms]:
            if np.all(np.minimum(other[1], bounds[1]) > np.maximum(other[0], bounds[0])):
                raise ValueError("oriented shield is not isolated from fixture volumes")
        yield "oriented_lead", placement
        occupied.append(bounds)
    for (_, medium, placement), cuts in zip(equipment, foot_cuts, strict=True):
        if cuts:
            yield "trimmed_steel", np.concatenate([placement, [len(cuts)], *cuts])
        else:
            yield "oriented_" + medium, placement
    # The only intersecting cylinder pairs in this fixture are cylinder-box
    # pairs of the same material. Record the actual cutters, in metres.
    for axis, bounds in prisms:

        def overlaps(other, bounds=bounds):
            return np.all(np.minimum(other[1], bounds[1]) > np.maximum(other[0], bounds[0]))

        for m in ("concrete", "lead"):
            for b in boxes[m]:
                if overlaps(b):
                    raise ValueError(f"equipment cylinder {bounds} intersects {m} {b}")
        if any(overlaps(b) for _, b in prisms if b is not bounds):
            raise ValueError("unexpected cylinder overlap")
        cutters = [box.T.ravel() for box in steel if overlaps(box)]
        yield "prism", np.concatenate(([axis], bounds.T.ravel(), [len(cutters)], *cutters))


def state_indices(data):
    """First occurrence of each distinct physical state in archive order."""
    groups = {}
    for phase, inputs in (
        ("initial", ("extra", "xyz") + (("initial_pose",) if "initial_pose" in data else ())),
        ("final", ("extra", "xyz", "pose", "final")),
    ):
        if "cargo" in data:
            inputs += ("initial_cargo" if phase == "initial" else "cargo",)
        seen = {}
        ids = []
        for i in range(len(data["key"])):
            state = tuple(data[k][i].tobytes() for k in inputs)
            ids.append(seen.setdefault(state, i))
        groups[phase] = np.array(ids)
    return groups


def export(directory, phase, sim, xyz, *, extra_bq=0, world=WORLD):
    portable = sim.stage.GetPrimAtPath("/World/DisposalStorage/WipeReceiver").IsValid()
    if len(sim.transport.geometry_paths) != (110 if portable else 74):
        raise ValueError("unexpected tagged fixture geometry")
    sources = np.vstack([np.column_stack((s.positions_m, s.activity_bq)) for s in sim.sources])
    np.testing.assert_allclose(sources[:, 3].sum(), 70e6 + extra_bq, rtol=1e-12)
    origin = np.mean(world, axis=0)
    sources[:, :3] -= origin
    directory.mkdir(exist_ok=True, parents=True)
    # An interrupted partition must not look like a completed geometry on resume.
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        table, geometry = Path(tmp) / f"{phase}.tsv", Path(tmp) / f"{phase}.txt"
        np.savetxt(table, sources[sources[:, 3] > 0], fmt="%.15g")
        with geometry.open("w") as f:
            print("world", *(np.asarray(world[1]) - origin), file=f)
            for name, values in partition(sim.stage, sim.transport._geometry.values(), origin):
                print(name, *(format(v, ".16g" if portable else ".12g") for v in values), file=f)
            for probe in xyz - origin:
                print("probe", *probe, file=f)
        table.replace(directory / table.name)
        geometry.replace(directory / geometry.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cohort", action="store_true", help="all recorded endpoint states")
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    with np.load(args.inputs, allow_pickle=False) as f, tempfile.TemporaryDirectory() as tmp:
        selected = (
            np.ones(len(f["key"]), dtype=bool)
            if args.cohort
            else (f["key"] == "nominal-count_feedback-00317")
        )
        if selected.sum() != (24 if args.cohort else 1):
            raise ValueError("incomplete count-group states")
        data = {k: f[k][selected] for k in f}
        groups = state_indices(data)
        for j, post, sim in endpoint_scenes(data, None, Path(tmp)):
            phase = "final" if post else "initial"
            if j == groups[phase][j]:
                directory = args.directory / f"{j:02d}" if args.cohort else args.directory
                export(directory, phase, sim, data["xyz"][j], extra_bq=data["extra"][j, 3])


if __name__ == "__main__":
    main()
