"""Compliant wiping pad and its PhysX contact measurement."""

from __future__ import annotations

from typing import Any

import numpy as np

PAD_COLLIDER_RELATION = "rad:decon:padCollider"
PAD_FACE_OFFSET_M = 0.232
PAD_JOINT_NAME = "PadCompressionJoint"
PAD_STROKE_M = 0.025
PAD_MIN_FORCE_N = 3.0
PAD_TARGET_FORCE_N = 18.0
PAD_MAX_FORCE_N = 65.0
PAD_RELIEF_FORCE_N = 38.0
PAD_RELIEF_COMPRESSION_M = 0.015
PAD_NOMINAL_COMPRESSION_M = 0.002
PAD_CONTACT_APPROACH_SPEED_M_S = 0.035
# Short Cartesian increments bound curvature from interpolating arm joints.
PAD_SCAN_SEGMENT_M = 0.050
PAD_RECOVERY_INCREMENT_M = 0.002
PAD_PROBE_SETBACK_M = 0.018
PAD_SURFACE_GAP_M = 0.006


def pad_depth_offset_m(
    previous: float, target_force_n: float, total_force_n: float, compression_m: float,
    *, target_in_reach: bool = False,
) -> float:
    """Update the normal position relative to the commanded scan surface.

    A pressure-relief retreat must not leave the tool in free space for the
    rest of the raster. With no load, recover to nominal depth first. Advancing
    further requires contact on the intended surface or a fresh face probe.
    A foreign load can only reduce depth. Contact credit is gated separately.
    """
    if total_force_n <= 0:
        if previous < 0 and compression_m <= 0.001:
            return min(0.0, previous + PAD_RECOVERY_INCREMENT_M)
        if not target_in_reach or compression_m > 0.001:
            return previous
    error_n = PAD_TARGET_FORCE_N - total_force_n
    if total_force_n > target_force_n:
        error_n = min(0.0, error_n)
    correction = max(-0.0015, min(0.0015, error_n / 6000.0))
    return max(-0.025, min(0.004, previous + correction))


def bind_compliant_pad(stage: Any, tool: Any, pad: Any, hand: Any) -> None:
    """Mount the pad cartridge on an axial spring with real mass and travel."""

    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade

    xform = UsdGeom.Xformable(tool)
    world_pose = UsdGeom.XformCache().GetLocalToWorldTransform(tool)
    xform.MakeMatrixXform().Set(world_pose)
    xform.SetResetXformStack(True)
    UsdPhysics.RigidBodyAPI.Apply(tool).CreateRigidBodyEnabledAttr(True)
    cartridge_mass = UsdPhysics.MassAPI.Apply(tool)
    cartridge_mass.CreateMassAttr(0.35)
    cartridge_mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, -0.025))
    cartridge_mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.0007, 0.0011, 0.0017))
    joint_path = tool.GetPath().GetParentPath().AppendChild(PAD_JOINT_NAME)
    slider = UsdPhysics.PrismaticJoint.Define(stage, joint_path)
    slider.CreateBody0Rel().SetTargets([hand.GetPath()])
    slider.CreateBody1Rel().SetTargets([tool.GetPath()])
    slider.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, PAD_FACE_OFFSET_M))
    slider.CreateAxisAttr("Z")
    slider.CreateLowerLimitAttr(-PAD_STROKE_M)
    slider.CreateUpperLimitAttr(0.0)
    spring = UsdPhysics.DriveAPI.Apply(slider.GetPrim(), "linear")
    spring.CreateTypeAttr("force")
    spring.CreateStiffnessAttr(2_800.0)
    spring.CreateDampingAttr(26.0)
    spring.CreateTargetPositionAttr(0.0)
    spring.CreateMaxForceAttr(45.0)

    material = UsdShade.Material.Define(stage, str(tool.GetPath()) + "/PadMaterial")
    friction = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    friction.CreateStaticFrictionAttr(0.4)
    friction.CreateDynamicFrictionAttr(0.3)
    compliance = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
    compliance.CreateCompliantContactStiffnessAttr(1_200.0)
    compliance.CreateCompliantContactDampingAttr(12.0)
    UsdShade.MaterialBindingAPI.Apply(pad).Bind(material, materialPurpose="physics")
    PhysxSchema.PhysxCollisionAPI.Apply(pad).CreateContactOffsetAttr(0.002)
    PhysxSchema.PhysxContactReportAPI.Apply(tool).CreateThresholdAttr(0.0)
    tool.CreateRelationship(PAD_COLLIDER_RELATION).SetTargets([pad.GetPath()])


def pad_collision(stage: Any, tool: Any) -> Any | None:
    """Return an authored pad collider, including one disabled during tool exchange."""

    from pxr import UsdPhysics

    relation = tool.GetRelationship(PAD_COLLIDER_RELATION)
    if not relation:
        return None
    paths = relation.GetTargets()
    if len(paths) != 1:
        raise ValueError("a compliant wiping tool requires exactly one pad collider")
    collision = UsdPhysics.CollisionAPI(stage.GetPrimAtPath(paths[0]))
    if not collision:
        raise ValueError(f"wiping pad collider is missing: {paths[0]}")
    return collision


def pad_normal_forces_n(
    headers: Any, contacts: Any, pad_id: int, surface_id: int, axis: np.ndarray, dt_s: float
) -> tuple[float, float]:
    """Read surface and total axial loads from this step's normal impulses."""

    surface_impulse = 0.0
    total_impulse = 0.0
    for pair in headers:
        if pad_id not in (pair.collider0, pair.collider1):
            continue
        first = pair.contact_data_offset
        impulse = 0.0
        for index in range(first, first + pair.num_contact_data):
            contact = contacts[index]
            normal = np.asarray(contact.normal, dtype=np.float64)
            impulse += abs(float(np.dot(contact.impulse, normal) * np.dot(normal, axis)))
        if surface_id in (pair.collider0, pair.collider1):
            surface_impulse += impulse
        total_impulse += impulse
    return surface_impulse / dt_s, total_impulse / dt_s


class PhysxPadContact:
    """Read only the declared pad collider from the current PhysX step."""

    def __init__(self, collider_path: Any, surface_path: str) -> None:
        import omni.physx
        from pxr import PhysicsSchemaTools, Sdf

        self.collider_path = str(collider_path)
        self.pad_id = PhysicsSchemaTools.sdfPathToInt(collider_path)
        self.surface_id = PhysicsSchemaTools.sdfPathToInt(Sdf.Path(surface_path))
        self._physics = omni.physx.get_physx_simulation_interface()

    def normal_forces_n(self, axis: np.ndarray, dt_s: float) -> tuple[float, float]:
        headers, contacts = self._physics.get_contact_report()
        return pad_normal_forces_n(headers, contacts, self.pad_id, self.surface_id, axis, dt_s)
