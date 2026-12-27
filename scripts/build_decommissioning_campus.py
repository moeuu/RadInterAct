"""Build a repeatable, irregular plant campus for large-scene robot trials."""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from radcounter.core.environment.models import EnvironmentStreamingConfig
from radcounter.core.environment.streaming import EnvironmentStreamingIndex, LargeEnvironmentBuilder

SEED = 11
ROAD_Y_M = (-14.0, -3.0)
LOW_GRIP_X_M = (13.0, 19.0)
CONCRETE_FRICTION = (0.85, 0.70)
PLATE_FRICTION = (0.075, 0.055)
ROAD_CLEARANCE_M = 0.88
HALL_X_M = (61.5, 145.5)
HALL_Y_M = (-33.0, 20.0)
HALL_WALL_THICKNESS_M = 0.46
FLOOR_COLOR = (0.36, 0.40, 0.43)
WALL_COLOR = (0.51, 0.57, 0.60)
PIPE_COLOR = (0.34, 0.43, 0.45)

HALL_DIVIDERS = (
    ("ProcessPartition", 87.0, ((-26.0, -20.0), (3.5, 10.4))),
    ("ServicePartition", 115.0, ((-16.0, -10.0), (11.0, 17.3))),
)

# West faces with a clear approach and a height reachable by the installed arm.
TREATMENT_WALLS = (
    ("ProcessPartition_2", HALL_DIVIDERS[0][1], (13.0, 16.0)),
    ("ServicePartition_0", HALL_DIVIDERS[1][1], (-26.0, -22.0)),
    ("ExitWall_1", HALL_X_M[1], (11.5, 15.0)),
)

HALL_EQUIPMENT = (
    ("WashLine", (67.5, -1.0, 1.0), (5.0, 8.4, 2.0), 7, "steel"),
    ("SplashScreen", (77.5, 7.5, 1.3), (8.0, 0.40, 2.6), 0, "concrete"),
    ("PumpSkid", (73.4, -14.8, 0.9), (3.4, 3.6, 1.8), -20, "steel"),
    ("ReturnCrate", (80.5, -8.7, 0.7), (2.1, 3.1, 1.4), 18, "steel"),
    ("ProcessIsland", (97.4, -5.8, 1.65), (8.5, 10.3, 3.3), -15, "steel"),
    ("ShieldRack", (97.0, -22.5, 0.75), (4.0, 2.3, 1.5), -20, "concrete"),
    ("VentShield", (101.7, -20.4, 1.36), (0.52, 6.0, 2.72), 0, "concrete"),
    ("MaintenanceScreen", (107.1, 5.5, 1.55), (0.45, 13.0, 3.1), 0, "concrete"),
    ("HeatExchanger", (124.5, 4.4, 1.75), (6.1, 8.4, 3.5), 12, "steel"),
    ("MotorCrate", (130.0, -13.8, 1.05), (3.6, 4.0, 2.1), -31, "steel"),
    ("Compressor", (136.0, -0.8, 1.5), (4.5, 5.5, 3.0), 19, "steel"),
    ("ServiceBaffle", (133.7, 8.5, 1.4), (7.2, 0.45, 2.8), 0, "concrete"),
)

HALL_TANKS = (
    ("RinseTank", (66.9, 11.6), 1.65, 4.2),
    ("BufferTank", (95.7, 12.5), 2.2, 4.8),
    ("FilterVessel", (108.4, -14.7), 1.35, 2.6),
    ("CoolingTank", (130.3, 15.6), 1.6, 3.4),
)

# Pipe center, axial length along Y, outside radius, and wall thickness.
HALL_PIPES = (
    ("RinseReturn", (74.9, 1.9, 2.34), 7.8, 0.26, 0.016),
    ("ShieldedVent", (103.3, -20.4, 2.14), 7.4, 0.29, 0.022),
    ("TransferHeader", (128.1, 9.4, 3.04), 7.1, 0.32, 0.021),
)


@dataclass(frozen=True, slots=True)
class FloorFeature:
    name: str
    center_xy_m: tuple[float, float]
    size_xy_m: tuple[float, float]
    height_m: float
    heading_deg: float
    material: str
    bevel_xy_m: tuple[float, float] = (0.0, 0.0)
    blocks_route: bool = False


HALL_FLOOR_FEATURES = (
    FloorFeature("DoorThreshold", (62.8, -8.5), (0.62, 8.6), 0.012, 0, "steel", (0.23, 0.10)),
    FloorFeature("CableCover", (65.45, -8.3), (2.55, 5.2), 0.054, -9, "steel", (0.94, 0.72)),
    FloorFeature("DrainCover", (72.5, -9.6), (2.1, 0.92), 0.022, -14, "steel",
                 (0.41, 0.22), True),
    FloorFeature("BrokenSlab", (68.7, -7.65), (1.35, 2.2), 0.064, 19, "concrete",
                 (0.14, 0.32), True),
    FloorFeature("SlabFragment", (69.55, -6.25), (1.12, 0.72), 0.113, -27, "concrete",
                 (0.20, 0.10), True),
    FloorFeature("RaisedServicePlate", (108.1, -21.1), (2.7, 2.6), 0.043, 11, "steel",
                 (0.78, 0.62)),
    FloorFeature("SpalledPlinth", (123.2, -8.4), (2.3, 1.3), 0.185, -13, "concrete",
                 (0.31, 0.21), True),
    FloorFeature("TemporaryCableRamp", (138.6, -10.3), (2.70, 4.5), 0.057, 24, "steel",
                 (1.02, 0.74)),
)

# Each area has a different footprint, density, and combination of equipment.
DISTRICTS = (
    ("WestUtilities", (-13, 39, 2, 66), 9),
    ("Processing", (41, 131, 7, 77), 16),
    ("Cooling", (131, 210, 18, 74), 10),
    ("EastServices", (212, 269, 0, 77), 10),
    ("Receiving", (-13, 53, -61, -21), 7),
    ("WasteHandling", (54, 175, -62, -20), 15),
    ("EquipmentStorage", (180, 269, -61, -20), 11),
)

# Center, size and heading of permanent colliders along the transit road.
ROAD_OBSTACLES = (
    ("NorthCurb", (39.5, -2.92, 0.21), (42, 0.18, 0.42), 0, "concrete"),
    ("SouthCurb", (39.5, -14.08, 0.21), (42, 0.18, 0.42), 0, "concrete"),
    ("ScaffoldFooting", (25.7, -6.58, 0.70), (3.4, 7.0, 1.4), 9, "concrete"),
    ("CableReelCrate", (33.3, -9.6, 0.75), (1.55, 1.85, 1.5), -24, "steel"),
    ("WasteContainer", (38.9, -11.45, 1.15), (5.4, 4.7, 2.3), -7, "steel"),
    ("EquipmentSkid", (47.9, -6.65, 0.85), (3.4, 6.5, 1.7), 11, "steel"),
    ("StoredShield", (54.6, -12.50, 0.85), (1.1, 1.8, 1.7), -29, "concrete"),
    ("PalletBox", (57.2, -5.3, 0.42), (1.6, 1.1, 0.84), 28, "steel"),
)


@dataclass(frozen=True, slots=True)
class TreatmentSpot:
    name: str
    center_m: tuple[float, float, float]
    activity_bq: float
    host: str


def campus_treatment_spots(seed: int) -> tuple[TreatmentSpot, ...]:
    """Sample deposits on the actual divider and perimeter walls."""

    rng = np.random.default_rng(np.random.SeedSequence((seed, 1)))
    return tuple(
        TreatmentSpot(
            f"Spot{number:02d}",
            (x - HALL_WALL_THICKNESS_M / 2 - 0.010,
             float(rng.uniform(*y_range)), float(rng.uniform(0.96, 1.18))),
            float(rng.uniform(14e6, 26e6)),
            f"Walls/{wall}",
        )
        for number, (wall, x, y_range) in enumerate(TREATMENT_WALLS, start=1)
    )


def campus_meshes(seed: int) -> tuple[list[SimpleNamespace], dict[str, int]]:
    import trimesh

    rng = np.random.default_rng(seed)
    meshes = []
    floor = trimesh.creation.box()
    vessel = trimesh.creation.icosphere(subdivisions=4)
    vent = trimesh.creation.cylinder(radius=1.0, height=1.0, sections=48)

    def add(name, shape, center, size, rotation, material="concrete"):
        vertices = shape.vertices * np.asarray(size)
        vertices[:, :2] = vertices[:, :2] @ rotation.T
        meshes.append(SimpleNamespace(
            name=name,
            vertices=vertices + np.asarray(center),
            faces=shape.faces,
            metadata={"material_id": material, "radiation_enabled": True, "collision": True},
        ))

    for x in range(-16, 272, 16):
        for y in range(-64, 80, 16):
            add(f"Ground_{x}_{y}", floor, (x + 8, y + 8, -0.22), (16, 16, 0.24), np.eye(2))

    buildings = vessels = 0
    # The streamed district geometry must leave the authored hall and its entrances clear.
    reserved = [(
        np.asarray((HALL_X_M[0] - 1.0, HALL_Y_M[0] - 1.0)),
        np.asarray((HALL_X_M[1] + 1.0, HALL_Y_M[1] + 1.0)),
    )]
    for name, (x0, x1, y0, y1), count in DISTRICTS:
        placed = 0
        for _ in range(count * 180):
            if placed == count:
                break
            length, width = rng.uniform((8.0, 6.5), (16.0, 11.0))
            height = float(rng.uniform(2.4, 5.9))
            angle = math.radians(float(rng.choice((-28, -12, 0, 0, 17, 36, 90))))
            cosine, sine = math.cos(angle), math.sin(angle)
            rotation = np.array(((cosine, -sine), (sine, cosine)))
            radius = np.abs(rotation) @ (np.array((length, width)) / 2 + 0.75)
            center = rng.uniform((x0, y0), (x1, y1))
            lower, upper = center - radius, center + radius
            if np.any(lower < (x0, y0)) or np.any(upper > (x1, y1)):
                continue
            if any(np.all(lower < end) and np.all(start < upper) for start, end in reserved):
                continue
            reserved.append((lower, upper))
            label = f"{name}_{placed:02d}"

            def location(x, y, z, rotation=rotation, center=center):
                return (*((rotation @ (x, y)) + center), z)

            add(label + "Foundation", floor, location(0, 0, 0.02),
                (length, width, 0.24), rotation)
            add(label + "RearWall", floor, location(0, width / 2, height / 2),
                (length, 0.24, height), rotation)
            side = float(rng.choice((-1, 1)))
            add(label + "SideWall", floor, location(side * length / 2, width * 0.13, height / 2),
                (0.23, width * 0.74, height), rotation)
            if rng.random() < 0.33:
                add(label + "Roof", floor, location(0, width * 0.24, height),
                    (length, width * 0.56, 0.18), rotation, "steel")

            stations = rng.choice(6, size=int(rng.integers(4, 7)), replace=False)
            for station in stations:
                x = (station % 3 - 1) * length * 0.28
                y = (station // 3 - 0.5) * width * 0.45
                rx, ry = rng.uniform((0.45, 0.45), (1.10, 1.10))
                rz = float(rng.uniform(1.1, 4.7))
                part = f"{label}_Tank{station}"
                add(part + "Mount", floor, location(x, y, 0.33),
                    (2 * rx, 2 * ry, 0.42), rotation, "steel")
                add(part, vessel, location(x, y, rz + 0.55), (rx, ry, rz), rotation, "steel")
                add(part + "Vent", vent, location(x, y, 2 * rz + 0.60),
                    (0.16, 0.16, 0.34), rotation, "steel")
                vessels += 1
            placed += 1
            buildings += 1
    return meshes, {"process_buildings": buildings, "vessels": vessels}


def _collision_box(stage, path, center, size, heading, material_id, color):
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    shape = UsdGeom.Cube.Define(stage, path)
    shape.CreateSizeAttr(1.0)
    shape.CreateExtentAttr([Gf.Vec3f(-0.5), Gf.Vec3f(0.5)])
    shape.ClearXformOpOrder()
    shape.AddTranslateOp().Set(Gf.Vec3d(*center))
    shape.AddRotateZOp().Set(heading)
    shape.AddScaleOp().Set(Gf.Vec3f(*size))
    shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    prim = shape.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    prim.CreateAttribute("rad:material:id", Sdf.ValueTypeNames.String).Set(material_id)
    return prim


def _collision_mesh(stage, path, vertices, triangles, material_id, color):
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, Vt

    shape = UsdGeom.Mesh.Define(stage, path)
    shape.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    shape.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices.astype(np.float32)))
    shape.CreateFaceVertexCountsAttr([3] * len(triangles))
    shape.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(triangles.ravel().astype(np.int32)))
    shape.CreateExtentAttr([Gf.Vec3f(*vertices.min(axis=0)), Gf.Vec3f(*vertices.max(axis=0))])
    shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    prim = shape.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(UsdPhysics.Tokens.none)
    prim.CreateAttribute("rad:material:id", Sdf.ValueTypeNames.String).Set(material_id)
    return prim


def _rotation_xy(heading_deg: float) -> np.ndarray:
    angle = math.radians(heading_deg)
    c, s = math.cos(angle), math.sin(angle)
    return np.asarray(((c, -s), (s, c)))


def _author_floor_features(stage, hall: str) -> None:
    import trimesh
    from pxr import Sdf

    corners = np.asarray(((-1, -1), (1, -1), (1, 1), (-1, 1)))
    for feature in HALL_FLOOR_FEATURES:
        path = f"{hall}/FloorFeatures/{feature.name}"
        color = (0.26, 0.31, 0.33) if feature.material == "steel" else (0.54, 0.51, 0.45)
        half_size = np.asarray(feature.size_xy_m) / 2
        profile = np.vstack((corners * half_size, corners * (half_size - feature.bevel_xy_m)))
        vertices = np.column_stack((
            profile @ _rotation_xy(feature.heading_deg).T + feature.center_xy_m,
            np.repeat((0.0, feature.height_m), 4),
        ))
        solid = trimesh.convex.convex_hull(vertices)
        prim = _collision_mesh(stage, path, solid.vertices, solid.faces, feature.material, color)
        if feature.blocks_route:
            prim.CreateAttribute("rad:navigation:lowObstacle", Sdf.ValueTypeNames.Bool).Set(True)


def _author_pipes(stage, hall: str) -> None:
    import trimesh

    for name, (x, y, z), length, radius, thickness in HALL_PIPES:
        path = f"{hall}/Pipes/{name}"
        pipe = trimesh.creation.annulus(radius - thickness, radius, height=length, sections=64)
        _collision_mesh(stage, path + "/Shell", pipe.vertices[:, (1, 2, 0)] + (x, y, z),
                        pipe.faces, "steel", PIPE_COLOR)
        for end, sign in (("South", -1), ("North", 1)):
            flange_y = y + sign * (length - 0.19) / 2
            flange = trimesh.creation.annulus(radius, radius + 0.075, height=0.12, sections=64)
            _collision_mesh(stage, f"{path}/{end}Flange",
                            flange.vertices[:, (1, 2, 0)] + (x, flange_y, z),
                            flange.faces, "steel", (0.22, 0.29, 0.30))
            support_height = z - radius - 0.075
            _collision_box(stage, f"{path}/{end}Support", (x, flange_y, support_height / 2),
                           (0.30, 0.30, support_height), 0, "steel", (0.26, 0.32, 0.33))


def _author_waste_storage(stage, hall: str) -> None:
    from pxr import Gf, Sdf, UsdGeom

    storage = f"{hall}/Equipment/WasteStorage"
    x, y, z = 92.2, 15.9, 0.65
    thickness = 0.16
    for axis, pieces, spans in (
        (2, ("Floor", "Lid"), (2.1, 1.6, 1.3)),
        (0, ("West", "East"), (2.1, 1.6, 1.3 - 2 * thickness)),
        (1, ("South", "North"), (2.1 - 2 * thickness, 1.6, 1.3 - 2 * thickness)),
    ):
        size = np.asarray(spans)
        offset = (size[axis] - thickness) / 2
        size[axis] = thickness
        for name, sign in zip(pieces, (-1, 1), strict=True):
            center = np.asarray((x, y, z))
            center[axis] += sign * offset
            _collision_box(stage, f"{storage}/{name}", center, size, 0, "concrete",
                           (0.45, 0.43, 0.37))
    zone = UsdGeom.Xform.Define(stage, "/World/DisposalZone")
    zone.AddTranslateOp().Set(Gf.Vec3d(x, y, z))
    for name, value in (
        ("rad:role", "disposal_zone"),
        ("rad:disposal:acceptsClass", "contaminated_waste"),
        ("rad:disposal:disposition", "shielded_storage"),
        ("rad:disposal:storagePrimPath", storage),
    ):
        zone.GetPrim().CreateAttribute(name, Sdf.ValueTypeNames.String).Set(value)


def _floor(stage, path, x_bounds, y_bounds, friction, material_id, color) -> None:
    from pxr import UsdPhysics, UsdShade

    slab = _collision_box(
        stage, path, (sum(x_bounds) / 2, sum(y_bounds) / 2, -0.12),
        (x_bounds[1] - x_bounds[0], y_bounds[1] - y_bounds[0], 0.24),
        0, material_id, color,
    )
    material = UsdShade.Material.Define(stage, path + "/FloorMaterial")
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(friction[0])
    physics.CreateDynamicFrictionAttr(friction[1])
    UsdShade.MaterialBindingAPI.Apply(slab).Bind(material, materialPurpose="physics")


def author_transit_road(stage, root_path: str) -> None:
    road_color = (0.36, 0.40, 0.43)
    for name, lo, hi, friction, material_id, color in (
        ("WestSlab", -16.0, LOW_GRIP_X_M[0], CONCRETE_FRICTION, "concrete", road_color),
        ("LowGripPlate", *LOW_GRIP_X_M, PLATE_FRICTION, "steel", (0.25, 0.42, 0.49)),
        ("EastSlab", LOW_GRIP_X_M[1], HALL_X_M[0], CONCRETE_FRICTION, "concrete", road_color),
        ("ExitSlab", HALL_X_M[1], 272.0, CONCRETE_FRICTION, "concrete", road_color),
    ):
        _floor(stage, f"{root_path}/Road/{name}", (lo, hi), ROAD_Y_M, friction, material_id, color)
    for name, center, size, heading, material_id in ROAD_OBSTACLES:
        color = (0.67, 0.58, 0.38) if material_id == "concrete" else (0.40, 0.47, 0.34)
        _collision_box(stage, f"{root_path}/TransitObstacles/{name}",
                       center, size, heading, material_id, color)


def author_work_hall(stage, root_path: str) -> None:
    """Build three connected rooms whose alternate routes use physical portals."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    hall = f"{root_path}/WorkHall"
    _floor(stage, hall + "/Floor", HALL_X_M, HALL_Y_M,
           CONCRETE_FRICTION, "concrete", FLOOR_COLOR)
    gates = (
        ("EntranceWall", HALL_X_M[0], (ROAD_Y_M,)),
        *HALL_DIVIDERS,
        ("ExitWall", HALL_X_M[1], (ROAD_Y_M,)),
    )
    for name, x, openings in gates:
        edges = (HALL_Y_M[0], *(edge for opening in openings for edge in opening), HALL_Y_M[1])
        for index, (lo, hi) in enumerate(zip(edges[::2], edges[1::2], strict=True)):
            _collision_box(stage, f"{hall}/Walls/{name}_{index}", (x, (lo + hi) / 2, 1.65),
                           (HALL_WALL_THICKNESS_M, hi - lo, 3.3), 0, "concrete", WALL_COLOR)
    for name, y in zip(("South", "North"), HALL_Y_M, strict=True):
        _collision_box(stage, f"{hall}/Walls/{name}", (sum(HALL_X_M) / 2, y, 1.65),
                       (HALL_X_M[1] - HALL_X_M[0] + HALL_WALL_THICKNESS_M,
                        HALL_WALL_THICKNESS_M, 3.3), 0, "concrete", WALL_COLOR)

    for name, center, size, heading, material_id in HALL_EQUIPMENT:
        color = (0.63, 0.57, 0.39) if material_id == "concrete" else (0.27, 0.43, 0.52)
        _collision_box(stage, f"{hall}/Equipment/{name}", center, size, heading, material_id, color)
    for name, (x, y), radius, height in HALL_TANKS:
        tank = UsdGeom.Cylinder.Define(stage, f"{hall}/Equipment/{name}")
        tank.CreateRadiusAttr(radius)
        tank.CreateHeightAttr(height)
        tank.CreateAxisAttr(UsdGeom.Tokens.z)
        tank.CreateExtentAttr([Gf.Vec3f(-radius, -radius, -height / 2),
                               Gf.Vec3f(radius, radius, height / 2)])
        tank.ClearXformOpOrder()
        tank.AddTranslateOp().Set(Gf.Vec3d(x, y, height / 2))
        tank.CreateDisplayColorAttr([Gf.Vec3f(0.33, 0.53, 0.57)])
        prim = tank.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        prim.CreateAttribute("rad:material:id", Sdf.ValueTypeNames.String).Set("steel")
    _author_floor_features(stage, hall)
    _author_pipes(stage, hall)
    _author_waste_storage(stage, hall)


def author_campus_treatment_spots(stage, root_path: str, directory: Path, seed: int) -> list[dict]:
    from pxr import Sdf
    from radcounter.isaac.robot import (
        author_wall_contamination,
        create_decontamination_activity_map,
    )

    from radcounter.core.surface_decontamination import irregular_deposition_field

    root = Path(__file__).resolve().parents[1]
    treatment = root / "configs/decontamination/concrete_surface.synthetic.yaml"
    records = []
    rng = np.random.default_rng(np.random.SeedSequence((seed, 2)))
    for spot in campus_treatment_spots(seed):
        host_path = f"{root_path}/WorkHall/{spot.host}"
        path = f"{root_path}/TreatmentSpots/{spot.name}/Contamination"
        field = irregular_deposition_field(rng=rng).reshape(28, 48)
        activity = create_decontamination_activity_map(
            directory / "activity" / f"{spot.name}.npz", total_activity_bq=spot.activity_bq,
            deposition_field=field,
        )
        author_wall_contamination(
            stage, path, spot.center_m, activity, treatment, deposition_field=field,
            host_color=WALL_COLOR,
        )
        stage.GetPrimAtPath(path).CreateRelationship("rad:source:host").AddTarget(Sdf.Path(host_path))
        records.append({
            "name": spot.name,
            "surface_path": path,
            "host_path": host_path,
            "center_m": spot.center_m,
            "activity_bq": spot.activity_bq,
        })
    return records


def author_campus_background_sources(
    stage, root_path: str, directory: Path, seed: int
) -> list[dict]:
    """Cluster deposition on spill paths, equipment, and shielded or elevated surfaces."""
    from pxr import Sdf
    from radcounter.isaac.robot import author_surface_deposit, create_decontamination_activity_map

    from radcounter.core.surface_decontamination import irregular_deposition_field

    rng = np.random.default_rng(np.random.SeedSequence((seed, 3)))
    records = []

    def deposit(name, host, kind, surface_points, size, color, activity_bounds_mbq):
        path = f"{root_path}/Deposits/{name}"
        field = irregular_deposition_field(26, 18, rng=rng).reshape(18, 26)
        activity_bq = float(rng.uniform(*activity_bounds_mbq)) * 1e6
        activity = create_decontamination_activity_map(
            directory / "activity" / f"{name}.npz", total_activity_bq=activity_bq,
            deposition_field=field,
        )
        prim = author_surface_deposit(stage, path, surface_points, size, field, activity, color)
        host_path = f"{root_path}/{host}"
        prim.CreateRelationship("rad:source:host").AddTarget(Sdf.Path(host_path))
        records.append({
            "name": name, "kind": kind, "surface_path": path, "host_path": host_path,
            "center_m": surface_points(np.zeros((1, 2)))[0].tolist(), "activity_bq": activity_bq,
        })

    def planar(name, host, kind, center, u, normal, size, color, activity_bounds_mbq):
        v = np.cross(u, normal)

        def points(uv):
            return center + uv[:, :1] * u + uv[:, 1:] * v

        deposit(name, host, kind, points, size, color, activity_bounds_mbq)

    # Wet equipment leaves elongated, intermittent deposits. The vent spill hugs
    # the service side of a concrete screen, out of direct view from the west.
    up = np.asarray((0.0, 0.0, 1.0))
    for name, origin, heading, spacing, count, activity in (
        ("WashRunoff", (69.6, -10.15), -19, 1.35, 4, (0.8, 7.0)),
        ("VentRunoff", (102.9, -22.25), 76, 1.16, 3, (3.0, 13.0)),
        ("TransferRunoff", (132.2, 6.7), -56, 1.65, 3, (0.5, 4.0)),
    ):
        along, sideways = _rotation_xy(heading).T
        for index in range(count):
            xy = origin + along * (index * spacing + rng.uniform(-0.17, 0.17))
            xy += sideways * rng.uniform(-0.22, 0.22)
            size = (float(rng.uniform(0.58, 1.40)), float(rng.uniform(0.33, 0.96)))
            planar(f"{name}{index + 1:02d}", "WorkHall/Floor", "runoff", np.asarray((*xy, 0.003)),
                   np.asarray((*along, 0.0)), up, size, FLOOR_COLOR, activity)

    equipment = {spec[0]: spec[1:] for spec in HALL_EQUIPMENT}
    # Side fields use a local equipment frame, including the angle of the skid.
    for name, face, intensity in (
        ("WashLine", "top", (4.0, 12.0)), ("PumpSkid", "west", (2.0, 7.0)),
        ("ReturnCrate", "top", (0.4, 2.1)), ("VentShield", "east", (8.0, 18.0)),
        ("ProcessIsland", "west", (0.9, 7.0)), ("MaintenanceScreen", "east", (0.7, 6.0)),
        ("HeatExchanger", "top", (4.0, 15.0)), ("MotorCrate", "west", (0.5, 3.5)),
    ):
        center, dimensions, heading, material = equipment[name]
        axis_x, axis_y = np.column_stack((_rotation_xy(heading).T, np.zeros(2)))
        if face == "top":
            normal, u = up, axis_x
            extent_u, extent_v, depth = dimensions
        else:
            sign = 1 if face == "east" else -1
            normal, u = axis_x * sign, -axis_y * sign
            depth, extent_u, extent_v = dimensions
        size = (extent_u * float(rng.uniform(0.26, 0.51)),
                extent_v * float(rng.uniform(0.25, 0.48)))
        center = np.asarray(center) + normal * (depth / 2 + 0.003)
        center += u * rng.uniform(-0.19, 0.19) * extent_u
        center += np.cross(u, normal) * rng.uniform(-0.18, 0.18) * extent_v
        color = (0.63, 0.57, 0.39) if material == "concrete" else (0.27, 0.43, 0.52)
        planar(name + "Deposit", f"WorkHall/Equipment/{name}", "equipment_face", center, u, normal,
               size, color, intensity)

    for feature in HALL_FLOOR_FEATURES:
        if feature.name not in {"DrainCover", "RaisedServicePlate"}:
            continue
        u = np.asarray((*_rotation_xy(feature.heading_deg)[:, 0], 0.0))
        flat_x, flat_y = np.asarray(feature.size_xy_m) - 2 * np.asarray(feature.bevel_xy_m)
        xy = np.asarray(feature.center_xy_m) + u[:2] * rng.uniform(-0.22, 0.22)
        planar(feature.name + "Residue", f"WorkHall/FloorFeatures/{feature.name}", "floor_cover",
               np.asarray((*xy, feature.height_m + 0.003)), u, up,
               (flat_x * 0.54, flat_y * 0.57),
               (0.26, 0.31, 0.33), (0.7, 5.0))

    for name, (x, y, z), length, radius, _ in HALL_PIPES:
        angle = rng.uniform(0.45, 2.55)
        offset_y = rng.uniform(-0.21, 0.21) * length
        shell_radius = radius + 0.003

        def shell_points(uv, center=(x, y + offset_y, z), r=shell_radius, theta_center=angle):
            theta = theta_center - uv[:, 1] / r
            return np.column_stack((r * np.cos(theta), uv[:, 0], r * np.sin(theta))) + center

        size = (float(rng.uniform(0.82, 1.92)), float(rng.uniform(1.55, 2.65) * radius))
        deposit(name + "Deposit", f"WorkHall/Pipes/{name}/Shell", "pipe_surface",
                shell_points, size, PIPE_COLOR,
                (5.0, 22.0) if name == "ShieldedVent" else (0.9, 9.0))

    for name, slab, xy, heading in (
        ("ReceivingTrack", "EastSlab", (31.7, -11.3), -5),
        ("WasteContainerTrack", "EastSlab", (43.0, -12.15), 24),
        ("ExitTransferTrack", "ExitSlab", (150.0, -7.6), -17),
    ):
        xy = np.asarray(xy) + rng.uniform((-0.30, -0.18), (0.30, 0.18))
        u = np.asarray((*_rotation_xy(heading)[:, 0], 0.0))
        planar(name, f"Road/{slab}", "wheel_track", np.asarray((*xy, 0.003)), u, up,
               (float(rng.uniform(1.4, 2.8)), 0.38), FLOOR_COLOR, (0.3, 3.0))
    return records


def build_campus(output_dir: Path, seed: int = SEED) -> tuple[Path, dict[str, object]]:
    from pxr import Usd
    from radcounter.isaac.usd.large_environment import LargeEnvironmentUsdWriter

    meshes, counts = campus_meshes(seed)
    config = EnvironmentStreamingConfig(
        enabled=True, tile_size_m=16, physics_radius_m=6.5, visual_radius_m=166,
        lod_distances_m=(15, 38, 70), lod_vertex_cluster_m=(0, 0.14, 0.40, 0.95),
        unload_hysteresis_m=10, max_loaded_tiles=286, max_loaded_triangles=380_000,
        max_changes_per_update=6, update_interval_frames=3,
    )
    scene = SimpleNamespace(
        id="decommissioning-campus", source_digest=f"campus-{seed}", meshes=meshes
    )
    index_path = LargeEnvironmentBuilder().build(scene, config, output_dir)
    stage_path = LargeEnvironmentUsdWriter().write(index_path, output_dir / "campus.usda")
    stage = Usd.Stage.Open(str(stage_path), load=Usd.Stage.LoadNone)
    author_transit_road(stage, "/World/Environment")
    author_work_hall(stage, "/World/Environment")
    spots = author_campus_treatment_spots(stage, "/World/Environment", output_dir, seed)
    background = author_campus_background_sources(stage, "/World/Environment", output_dir, seed)
    stage.GetRootLayer().Save()
    index = EnvironmentStreamingIndex.load(index_path)
    return stage_path, {
        "site_extent_m": (288, 144), **counts, "layout_seed": seed,
        "tile_count": len(index.tiles),
        "full_detail_triangles": sum(tile.lod(0).triangle_count for tile in index.tiles),
        "streaming": config.model_dump(mode="json"),
        "work_hall": {
            "bounds_xy_m": ((HALL_X_M[0], HALL_Y_M[0]), (HALL_X_M[1], HALL_Y_M[1])),
            "partitions": HALL_DIVIDERS,
            "equipment_count": len(HALL_EQUIPMENT) + len(HALL_TANKS),
            "pipe_count": len(HALL_PIPES),
            "floor_features": [asdict(feature) for feature in HALL_FLOOR_FEATURES],
        },
        "treatment_spots": spots,
        "background_sources": background,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    stage, stats = build_campus(args.output_dir, args.seed)
    print(stage)
    print(stats)


if __name__ == "__main__":
    main()
