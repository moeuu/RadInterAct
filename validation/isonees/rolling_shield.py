"""Ground-supported panels, with a chassis coupling and passive wheel contacts.

The deck and Pb sheet contribute to shielding. The brackets, tyres and fork
hardware have inertial mass only. The load never attaches to the gripper.
"""

import numpy as np
from radcounter.isaac.robot.payloads import BoxPart

START = (-3.41, 0.71, 0.0)
BASE = (-4.31, 0.71, 0.0)
KINDS = ("casters", "trolley")


def assembly(kind):
    if kind not in KINDS:
        raise ValueError(kind)
    t = 0.010 if kind == "casters" else 0.05
    return (
        BoxPart("Plate", "lead", (0, 0, 0.55), (t, 0.44, 0.70)),
        BoxPart("Deck", "steel", (0, 0, 0.195), (0.50, 0.55, 0.010)),
        BoxPart("Drawbar", "steel", (-0.332, 0, 0.188), (0.164, 0.055, 0.014)),
    )


def wheels(stage, body, kind, start=START):
    from pxr import Gf, UsdGeom, UsdPhysics
    from radcounter.isaac.robot.payloads import set_inertia
    from radcounter.isaac.robot.real_robots import _author_box_parts

    panel = stage.GetPrimAtPath(body)
    for child in list(panel.GetChildren()):
        stage.RemovePrim(child.GetPath())
    parts = assembly(kind)
    mass = set_inertia(UsdPhysics.MassAPI(panel), parts)
    _author_box_parts(stage, body, parts)
    panel.GetAttribute("rad:shield:thicknessM").Set(parts[0].size[0])
    root = "/World/RollingGear"

    def pivot(p, a, b, r, axis):
        j = UsdPhysics.RevoluteJoint.Define(stage, p)
        j.CreateBody0Rel().SetTargets([a])
        j.CreateBody1Rel().SetTargets([b])
        j.CreateLocalPos0Attr(Gf.Vec3f(*r))
        j.CreateAxisAttr(axis)
        j.CreateExcludeFromArticulationAttr(True)
        return j

    def rigid(p, r, m, inertia):
        obj = UsdGeom.Xform.Define(stage, p)
        obj.AddTranslateOp().Set(Gf.Vec3d(*(np.array(start) + r)))
        UsdPhysics.RigidBodyAPI.Apply(obj.GetPrim())
        rb = UsdPhysics.MassAPI.Apply(obj.GetPrim())
        rb.CreateMassAttr(m)
        rb.CreateCenterOfMassAttr(Gf.Vec3f(0))
        rb.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))

    for i, (x, y) in enumerate([(x, y) for x in (-0.174, 0.174) for y in (-0.220, 0.220)]):
        p = f"{root}/Wheel{i}"
        anchor = (x, y, 0.075)
        parent = body
        offset = anchor
        if x > 0 or kind == "casters":
            parent = f"{root}/Fork{i}"
            offset = (-0.031, 0, -0.093)
            origin = (x + 0.031, y, 0.168)
            rigid(parent, origin, 0.35, (0.0012, 0.0012, 0.00045))
            mass += 0.35
            pivot(parent + "Swivel", body, parent, origin, "Z")
            obj = UsdGeom.Cube.Define(stage, parent + "/Yoke")
            obj.CreateSizeAttr(1.0)
            obj.AddScaleOp().Set(Gf.Vec3d(0.05, 0.025, 0.045))
        rigid(p, anchor, 1.2, (0.00193, 0.003375, 0.00193))
        mass += 1.2
        wheel = UsdGeom.Cylinder.Define(stage, p + "/Tread")
        wheel.CreateRadiusAttr(0.075)
        wheel.CreateHeightAttr(0.045)
        wheel.CreateAxisAttr("Y")
        wheel.CreateDisplayColorAttr([Gf.Vec3f(0.09, 0.09, 0.1)])
        UsdPhysics.CollisionAPI.Apply(wheel.GetPrim())
        pivot(p + "Axle", parent, p, offset, "Y")
    return mass


def push(stage, rover, stepper, cfg, goal, notes):
    from pxr import Gf, UsdGeom, UsdPhysics
    from radcounter.isaac.robot.real_robots import ArticulatedTaskReport, _world_pose

    if not rover.stow_arm().success:
        return ArticulatedTaskReport("failed", False, 0, "arm stow failed")
    p, q = _world_pose(stage, cfg.shield_path)
    car = stage.GetPrimAtPath(cfg.countermeasure_articulation)
    cart = stage.GetPrimAtPath(cfg.shield_path)
    cache = UsdGeom.XformCache()
    a, b = [cache.GetLocalToWorldTransform(obj) for obj in (car, cart)]
    # Align the coupling point in BOTH current local frames; no pose reset.
    tip = Gf.Vec3d(-0.414, 0, 0.188)
    on_base = a.GetInverse().Transform(b.Transform(tip))
    if np.linalg.norm(np.asarray(on_base) - [0.486, 0, 0.188]) > 0.04:
        return ArticulatedTaskReport("failed", False, 0, "tow coupling out of range")
    joint = UsdPhysics.FixedJoint.Define(stage, "/World/RollingGear/Hitch")
    joint.CreateBody0Rel().SetTargets([car.GetPath()])
    joint.CreateBody1Rel().SetTargets([cart.GetPath()])
    joint.CreateLocalPos0Attr(Gf.Vec3f(on_base))
    joint.CreateLocalPos1Attr(Gf.Vec3f(tip))
    angle = a.ExtractRotationQuat().GetInverse() * b.ExtractRotationQuat()
    joint.CreateLocalRot0Attr(Gf.Quatf(angle))
    joint.CreateExcludeFromArticulationAttr(True)
    goal = np.asarray(goal)
    dest = rover.base_pose()[:2] + goal[:2] - p[:2]
    ok = rover.move_base((dest[0], dest[1], 0.0), keep_heading=True)
    for _ in range(45):
        stepper.step()
    for i in range(4):
        axle = stage.GetPrimAtPath(f"/World/RollingGear/Wheel{i}Axle")
        brake = UsdPhysics.DriveAPI.Apply(axle, "angular")
        brake.CreateTargetVelocityAttr(0.0)
        brake.CreateDampingAttr(2.0)
        brake.CreateMaxForceAttr(12.0)
    stage.RemovePrim("/World/RollingGear/Hitch")
    for _ in range(50):
        stepper.step()
    final, _ = _world_pose(stage, cfg.shield_path)
    err = np.linalg.norm(final - goal)
    notes.append(
        ["push", ok, p.tolist(), final.tolist(), float(err), rover.last_base_failure_reason]
    )
    success = bool(ok and err <= 0.05)
    return ArticulatedTaskReport(
        "complete" if success else "failed",
        success,
        rover.last_base_motion_steps,
        "grounded delivery" if success else f"drive {ok}, final error {err:.4f}",
        phases=("couple", "drive", "brake", "uncouple"),
    )
