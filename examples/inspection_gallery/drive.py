"""Run a six-wheel vehicle on PhysX joints and sample the seven rigid transforms."""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layout import DRUM, DURATION, FPS, HUBS, HZ, LIGHT_GAIN, POSTS, RADIUS, SHELL, START, target


def inspection_view(stage):
    from omni.kit.viewport.utility import get_active_viewport
    from pxr import Gf, UsdGeom

    camera = UsdGeom.Camera.Define(stage, "/World/InspectionView")
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.025, 80))
    camera.CreateHorizontalApertureAttr(36.0)
    camera.CreateFocalLengthAttr(24.0)
    transform = camera.MakeMatrixXform()
    viewport = get_active_viewport()
    viewport.set_active_camera(camera.GetPath())

    def follow(position):
        point = Gf.Vec3d(*position)
        matrix = Gf.Matrix4d().SetLookAt(
            point + Gf.Vec3d(1.62, -1.27, 0.55), point + Gf.Vec3d(0, 0, 0.19), Gf.Vec3d(0, 0, 1)
        )
        transform.Set(matrix.GetInverse())

    return follow


def drive(stage, world, args):
    from omni.physx import get_physx_interface
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    if args.scene:
        if not args.scene.is_file():
            raise FileNotFoundError(args.scene)
        UsdGeom.Xform.Define(stage, "/World").GetPrim().GetReferences().AddReference(
            str(args.scene.resolve())
        )
        # Blender exports radiometric powers. Use a fixed exposure conversion for RTX.
        for item in Usd.PrimRange(stage.GetPrimAtPath("/World")):
            if item.GetTypeName() in {"RectLight", "SphereLight"}:
                intensity = item.GetAttribute("inputs:intensity")
                intensity.Set(intensity.Get() * args.light_gain)
        for path in ["Gallery", "Rover"] + [f"Wheel{i}" for i in range(len(HUBS))]:
            if not stage.GetPrimAtPath("/World/" + path).IsValid():
                raise RuntimeError(f"Visual root missing: {path}")

    def box(path, pos, dimensions):
        obj = UsdGeom.Cube.Define(stage, path)
        obj.CreateSizeAttr(1)
        obj.AddTranslateOp().Set(Gf.Vec3d(*pos))
        obj.AddScaleOp().Set(Gf.Vec3f(*dimensions))
        UsdPhysics.CollisionAPI.Apply(obj.GetPrim())
        if args.scene:
            obj.MakeInvisible()
        return obj

    def cylinder(path, pos, axis, radius, width):
        obj = UsdGeom.Cylinder.Define(stage, path)
        obj.CreateAxisAttr(axis)
        obj.CreateHeightAttr(width)
        obj.CreateRadiusAttr(radius)
        obj.AddTranslateOp().Set(Gf.Vec3d(*pos))
        UsdPhysics.CollisionAPI.Apply(obj.GetPrim())
        if args.scene:
            obj.MakeInvisible()
        return obj

    def body(path, pos, weight, inertia):
        p = UsdGeom.Xform.Define(stage, path)
        p.AddTranslateOp().Set(Gf.Vec3d(*pos))
        p.AddOrientOp().Set(Gf.Quatf(1))
        UsdPhysics.RigidBodyAPI.Apply(p.GetPrim())
        m = UsdPhysics.MassAPI.Apply(p.GetPrim())
        m.CreateMassAttr(weight)
        m.CreateCenterOfMassAttr(Gf.Vec3f(0))
        m.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))

    for name, pos, size in SHELL + POSTS:
        box("/World/Static/" + name, pos, size)
    cylinder("/World/Static/Drum", DRUM, "X", 0.302, 0.9)
    chassis = "/World/Rover"
    body(chassis, START, 38, (1.12, 2.85, 3.1))
    box(chassis + "/Hull", (0, 0, 0), (0.86, 0.397, 0.214))
    paths = [chassis]
    drives = []
    for i, offset in enumerate(HUBS):
        path = f"/World/Wheel{i}"
        paths.append(path)
        body(path, np.add(START, offset), 2.6, (0.014, 0.023, 0.014))
        cylinder(path + "/Tyre", (0, 0, 0), "Y", RADIUS, 0.116)
        joint = UsdPhysics.RevoluteJoint.Define(stage, f"/World/Motor{i}")
        joint.CreateBody0Rel().SetTargets([chassis])
        joint.CreateBody1Rel().SetTargets([path])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*offset))
        joint.CreateAxisAttr("Y")
        motor = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
        motor.CreateTypeAttr("force")
        motor.CreateDampingAttr(1.1)
        motor.CreateStiffnessAttr(0)
        motor.CreateMaxForceAttr(5.5)
        drives.append(motor.CreateTargetVelocityAttr(0))

    follow = inspection_view(stage) if args.gui or args.preview or args.record else None
    if follow:
        follow(START)
    world.reset()
    physics = get_physx_interface()
    samples = []
    for step in range(HZ * DURATION + 1):
        velocity = math.degrees(target(step / HZ) / RADIUS)
        for motor in drives:
            motor.Set(velocity)
        # Advance exactly one physics tick even with a slower GUI render clock.
        world.step(render=False)
        if step % (HZ // FPS):
            continue
        row = []
        for path in paths:
            state = physics.get_rigidbody_transformation(path)
            if not state.get("ret_val", True):
                raise RuntimeError(f"Missing rigid body {path}")
            row.append([*state["position"], *state["rotation"]])
        samples.append(row)
        if follow:
            follow(row[0][:3])
        if args.gui and not args.record:
            world.render()
        capture = None
        if args.record and step < HZ * DURATION:
            capture = args.record / f"{len(samples) - 1:04d}.png"
        elif args.preview and step == 12 * HZ:
            capture = args.preview
        if capture:
            from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

            for _ in range(32 if step == 0 or args.preview else 2):
                world.render()
            capture_viewport_to_file(get_active_viewport(), file_path=str(capture.resolve()))
            for _ in range(100):
                world.render()
                if capture.is_file() and capture.stat().st_size:
                    break
            else:
                raise RuntimeError("Viewport capture did not finish")
    return np.asarray(samples, dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scene", type=Path, help="Visual assembly from render.py --export")
    frames = parser.add_mutually_exclusive_group()
    frames.add_argument(
        "--record", type=Path, help="Capture the native RTX view to a new directory"
    )
    frames.add_argument("--preview", type=Path, help="Capture the native RTX view at 12 s")
    parser.add_argument("--light-gain", type=float, default=LIGHT_GAIN)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--width", type=int, default=1920, help="RTX viewport width in pixels")
    args = parser.parse_args()
    if args.width < 320 or args.width % 32:
        parser.error("choose a 16:9 output width divisible by 32")
    if args.record:
        args.record.mkdir(parents=True, exist_ok=False)
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": not args.gui,
            "width": args.width,
            "height": args.width * 9 // 16,
            "anti_aliasing": 3,
            "disable_viewport_updates": not (args.gui or args.preview or args.record),
            "enable_crashreporter": False,
            "limit_cpu_threads": 6,
        }
    )
    try:
        import omni.usd
        from isaacsim.core.api import World

        world = World(physics_dt=1 / HZ, rendering_dt=1 / FPS, stage_units_in_meters=1)
        poses = drive(omni.usd.get_context().get_stage(), world, args)
        print("Path from/to", poses[0, 0], poses[-1, 0], flush=True)
        if not np.isfinite(poses).all() or poses[-1, 0, 0] - START[0] < 7:
            raise RuntimeError("Rover did not complete the survey")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.output, poses)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    app.close()


if __name__ == "__main__":
    main()
