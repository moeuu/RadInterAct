"""Ridgeback wheel geometry and velocity commands for a floating PhysX chassis."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

WHEEL_RADIUS_M = 0.0759
WHEEL_HALF_LENGTH_M = 0.319
WHEEL_HALF_TRACK_M = (0.472 + 0.079) / 2.0
ROLLER_COUNT = 12
ROCKER_TRAVEL_DEG = 5.0
ROLLER_CENTER_M = 0.0645
ROLLER_HALF_LENGTH_M = 0.049
WHEEL_MASS_KG = 2.3
WHEEL_AXLE_INERTIA_KG_M2 = 0.0066424
RIDGEBACK_LINEAR_SPEED_M_S = 1.1
WHEEL_MAX_SPEED_RAD_S = RIDGEBACK_LINEAR_SPEED_M_S / WHEEL_RADIUS_M
WHEEL_MAX_EFFORT_NM = 18.0
UNDERTRAY_CENTRE_M = 0.135
UNDERTRAY_HEIGHT_M = 0.229


@dataclass(frozen=True, slots=True)
class Wheel:
    name: str
    x_m: float
    y_m: float
    handedness: int

    @property
    def drive_name(self) -> str:
        return self.name + "Drive"


WHEELS = (
    Wheel("FrontLeft", WHEEL_HALF_LENGTH_M, WHEEL_HALF_TRACK_M, 1),
    Wheel("FrontRight", WHEEL_HALF_LENGTH_M, -WHEEL_HALF_TRACK_M, -1),
    Wheel("RearLeft", -WHEEL_HALF_LENGTH_M, WHEEL_HALF_TRACK_M, -1),
    Wheel("RearRight", -WHEEL_HALF_LENGTH_M, -WHEEL_HALF_TRACK_M, 1),
)
WHEEL_DRIVE_NAMES = tuple(wheel.drive_name for wheel in WHEELS)
WHEEL_KINEMATICS = np.asarray(
    [(1.0, -w.handedness, -(w.y_m + w.handedness * w.x_m)) for w in WHEELS]
) / WHEEL_RADIUS_M
_WHEEL_ODOMETRY = np.linalg.pinv(WHEEL_KINEMATICS)


def mecanum_joint_velocities(body_twist: np.ndarray) -> np.ndarray:
    """Map body-frame vx, vy and yaw rate to the four hub commands in rad/s."""

    rates = WHEEL_KINEMATICS @ body_twist
    scale = max(1.0, float(np.max(np.abs(rates))) / WHEEL_MAX_SPEED_RAD_S)
    return rates / scale


def mecanum_wheel_odometry(wheel_rates: np.ndarray) -> np.ndarray:
    """Infer a no-slip body twist from measured hub joint velocities."""

    return _WHEEL_ODOMETRY @ wheel_rates


def roller_mount(index: int, handedness: int) -> tuple[np.ndarray, np.ndarray]:
    """Position and direction of a passive roller axle in the hub frame."""

    theta = math.tau * index / ROLLER_COUNT
    radial = np.asarray((math.sin(theta), 0.0, -math.cos(theta)))
    tangent = np.asarray((-math.cos(theta), 0.0, -math.sin(theta)))
    axle = (np.asarray((0.0, 1.0, 0.0)) + handedness * tangent) / math.sqrt(2.0)
    return ROLLER_CENTER_M * radial, axle


def roller_vertices() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a crowned roller around local X with the Ridgeback tread envelope."""

    sides = 12
    axial = np.linspace(-ROLLER_HALF_LENGTH_M, ROLLER_HALF_LENGTH_M, 7)
    theta = np.arange(sides) * (math.tau / sides)
    # Along a 45-degree roller, axial position has an equal tangential offset.
    # Crown the tread so there is little change in radius at roller hand-off.
    crown = np.sqrt(WHEEL_RADIUS_M**2 - 0.5 * axial**2) - ROLLER_CENTER_M
    crown[[0, -1]] *= 0.58
    vertices = np.stack(
        (np.broadcast_to(axial[:, None], (len(axial), sides)),
         crown[:, None] * np.cos(theta), crown[:, None] * np.sin(theta)),
        axis=-1,
    ).reshape(-1, 3)
    faces = [tuple(range(sides - 1, -1, -1))]
    for ring in range(len(axial) - 1):
        for index in range(sides):
            left = ring * sides + index
            right = ring * sides + (index + 1) % sides
            faces.append((left, right, right + sides, left + sides))
    faces.append(tuple(range((len(axial) - 1) * sides, len(axial) * sides)))
    counts = np.fromiter((len(face) for face in faces), dtype=np.int32)
    indices = np.fromiter((index for face in faces for index in face), dtype=np.int32)
    return vertices, counts, indices


def align_side_panels(stage: Any, chassis: Any) -> None:
    """Keep imported visual side skins above the moving chassis' underside."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    bottom = UNDERTRAY_CENTRE_M - UNDERTRAY_HEIGHT_M / 2
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    for index in (1, 2):
        panel = stage.GetPrimAtPath(f"{chassis.GetPath()}/visuals/mesh_{index}")
        if not panel or not panel.IsA(UsdGeom.Mesh) or panel.HasAPI(UsdPhysics.CollisionAPI):
            continue
        offset = panel.GetAttribute("xformOp:translate")
        if not offset or not offset.HasAuthoredValueOpinion():
            continue
        box = bounds.ComputeRelativeBound(panel, chassis).ComputeAlignedRange()
        lift = bottom - box.GetMin()[2]
        if lift > 1e-6:
            # Author only the placement of the visual in the active USD layer.
            # The imported collision hull, wheel axes and mass properties stay unchanged.
            offset.Set(offset.Get() + Gf.Vec3d(0, 0, lift))


def author_ridgeback_wheels(stage: Any, root_path: str) -> None:
    """Replace the imported fixed chassis carriage with grounded wheel mechanisms."""

    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade, Vt

    chassis_path = root_path + "/base_link"
    chassis = stage.GetPrimAtPath(chassis_path)
    if not chassis.HasAPI(UsdPhysics.RigidBodyAPI):
        raise ValueError("the Ridgeback asset requires its base_link rigid body")
    for name in ("world", "dummy_base_x", "dummy_base_y"):
        stage.GetPrimAtPath(root_path + "/" + name).SetActive(False)
    imported_root = stage.GetPrimAtPath(root_path)
    imported_root.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    imported_root.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
    UsdPhysics.ArticulationRootAPI.Apply(chassis)
    articulation = PhysxSchema.PhysxArticulationAPI.Apply(chassis)
    articulation.CreateEnabledSelfCollisionsAttr(False)
    articulation.CreateSolverPositionIterationCountAttr(24)
    articulation.CreateSolverVelocityIterationCountAttr(4)

    # The imported collision hull includes the fixed wheel shapes. Use chassis
    # clearances here and let the four real hubs and their rollers support it.
    stage.GetPrimAtPath(chassis_path + "/collisions").SetActive(False)
    for index in (0, 3, 4, 5, 6):
        legacy = stage.GetPrimAtPath(f"{chassis_path}/visuals/mesh_{index}")
        if legacy:
            UsdGeom.Imageable(legacy).MakeInvisible()
    align_side_panels(stage, chassis)
    for name, center, size in (
        ("Undertray", (0.0, 0.0, UNDERTRAY_CENTRE_M), (0.90, 0.438, UNDERTRAY_HEIGHT_M)),
        ("Bumper", (0.0, 0.0, 0.215), (0.932, 0.785, 0.107)),
    ):
        hull = UsdGeom.Cube.Define(stage, chassis_path + "/" + name)
        hull.CreateSizeAttr(1.0)
        hull.AddTranslateOp().Set(Gf.Vec3d(*center))
        hull.AddScaleOp().Set(Gf.Vec3f(*size))
        hull.CreateDisplayColorAttr([Gf.Vec3f(0.13, 0.15, 0.16)])
        UsdPhysics.CollisionAPI.Apply(hull.GetPrim())

    wheel_root = root_path + "/Mecanum"
    UsdGeom.Xform.Define(stage, wheel_root)
    material = UsdShade.Material.Define(stage, wheel_root + "/TreadMaterial")
    tyre = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    tyre.CreateStaticFrictionAttr(0.95)
    tyre.CreateDynamicFrictionAttr(0.80)
    tyre.CreateRestitutionAttr(0.0)
    tread_physics = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
    tread_physics.CreateFrictionCombineModeAttr("min")
    tread_physics.CreateCompliantContactStiffnessAttr(160_000.0)
    tread_physics.CreateCompliantContactDampingAttr(850.0)

    def body(path, position, mass_kg, inertia, rotation=None):
        link = UsdGeom.Xform.Define(stage, path)
        link.AddTranslateOp().Set(Gf.Vec3d(*position))
        if rotation is not None:
            link.AddOrientOp().Set(rotation)
        prim = link.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        mass = UsdPhysics.MassAPI.Apply(prim)
        mass.CreateMassAttr(mass_kg)
        mass.CreateCenterOfMassAttr(Gf.Vec3f(0))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
        return prim

    def revolute(name, parent, child, parent_offset, axis, parent_rotation=None):
        joint = UsdPhysics.RevoluteJoint.Define(stage, wheel_root + "/" + name)
        joint.CreateBody0Rel().SetTargets([parent])
        joint.CreateBody1Rel().SetTargets([child])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*parent_offset))
        if parent_rotation is not None:
            joint.CreateLocalRot0Attr(parent_rotation)
        joint.CreateAxisAttr(axis)
        return joint

    # Each front side rides on the manufacturer's transverse oscillating beam.
    # Rear wheel carriers are fixed to the chassis.
    rocker = body(
        wheel_root + "/FrontRocker", (WHEEL_HALF_LENGTH_M, 0, WHEEL_RADIUS_M),
        10.267, (0.43, 0.029, 0.413),
    )
    rocker_joint = revolute(
        "FrontRockerPivot", chassis.GetPath(), rocker.GetPath(),
        (WHEEL_HALF_LENGTH_M, 0.0, WHEEL_RADIUS_M), "X",
    )
    rocker_joint.CreateLowerLimitAttr(-ROCKER_TRAVEL_DEG)
    rocker_joint.CreateUpperLimitAttr(ROCKER_TRAVEL_DEG)
    rocker_damper = UsdPhysics.DriveAPI.Apply(rocker_joint.GetPrim(), "angular")
    rocker_damper.CreateStiffnessAttr(0.0)
    rocker_damper.CreateDampingAttr(0.35)

    vertices, counts, indices = roller_vertices()
    points = Vt.Vec3fArray.FromNumpy(vertices.astype(np.float32))
    counts = Vt.IntArray.FromNumpy(counts)
    indices = Vt.IntArray.FromNumpy(indices)
    # Approximate the roller inertia as a solid cylinder and retain the wheel's
    # specified mass and polar inertia after distributing mass out to the tread.
    hub_mass = 1.35
    roller_mass = (WHEEL_MASS_KG - hub_mass) / ROLLER_COUNT
    roller_radius = WHEEL_RADIUS_M - ROLLER_CENTER_M
    roller_axial_inertia = 0.5 * roller_mass * roller_radius**2
    roller_cross_inertia = (
        roller_mass * (3 * roller_radius**2 + (2 * ROLLER_HALF_LENGTH_M) ** 2) / 12
    )
    hub_axle_inertia = WHEEL_AXLE_INERTIA_KG_M2 - ROLLER_COUNT * (
        0.5 * (roller_axial_inertia + roller_cross_inertia) + roller_mass * ROLLER_CENTER_M**2
    )
    for wheel in WHEELS:
        center = np.array((wheel.x_m, wheel.y_m, WHEEL_RADIUS_M))
        hub = body(wheel_root + "/" + wheel.name, center, hub_mass,
                   (0.0016, hub_axle_inertia, 0.0016))
        front = wheel.x_m > 0
        anchor = (0.0, wheel.y_m, 0.0) if front else center
        joint = revolute(
            wheel.drive_name, rocker.GetPath() if front else chassis.GetPath(),
            hub.GetPath(), anchor, "Y",
        )
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(6.0)
        drive.CreateDampingAttr(0.32)
        drive.CreateMaxForceAttr(WHEEL_MAX_EFFORT_NM)
        drive.CreateTargetVelocityAttr(0.0)
        PhysxSchema.PhysxJointAPI.Apply(joint.GetPrim()).CreateMaxJointVelocityAttr(
            math.degrees(WHEEL_MAX_SPEED_RAD_S * 1.15)
        )

        rim = UsdGeom.Cylinder.Define(stage, str(hub.GetPath()) + "/Hub")
        rim.CreateRadiusAttr(0.050)
        rim.CreateHeightAttr(0.068)
        rim.CreateAxisAttr("Y")
        rim.CreateDisplayColorAttr([Gf.Vec3f(0.24, 0.28, 0.30)])
        for index in range(ROLLER_COUNT):
            offset, axle = roller_mount(index, wheel.handedness)
            orientation = Gf.Rotation(Gf.Vec3d(1.0, 0.0, 0.0), Gf.Vec3d(*axle)).GetQuat()
            orientation = Gf.Quatf(orientation)
            roller_name = wheel.name + f"Roller{index:02d}"
            roller = body(
                wheel_root + "/" + roller_name, center + offset, roller_mass,
                (roller_axial_inertia, roller_cross_inertia, roller_cross_inertia), orientation,
            )
            revolute(
                roller_name + "Axle", hub.GetPath(), roller.GetPath(), offset, "X", orientation
            )
            tread = UsdGeom.Mesh.Define(stage, str(roller.GetPath()) + "/Tread")
            tread.CreatePointsAttr(points)
            tread.CreateFaceVertexCountsAttr(counts)
            tread.CreateFaceVertexIndicesAttr(indices)
            tread.CreateSubdivisionSchemeAttr("none")
            tread.CreateDisplayColorAttr([Gf.Vec3f(0.09, 0.105, 0.12)])
            UsdPhysics.CollisionAPI.Apply(tread.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(tread.GetPrim()).CreateApproximationAttr("convexHull")
            UsdShade.MaterialBindingAPI.Apply(tread.GetPrim()).Bind(
                material, materialPurpose="physics"
            )
            collision = PhysxSchema.PhysxCollisionAPI.Apply(tread.GetPrim())
            collision.CreateContactOffsetAttr(0.0025)
            collision.CreateRestOffsetAttr(0.0)
