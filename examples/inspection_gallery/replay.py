"""Package a portable USD replay with simulated poses and the five camera shots."""

from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
from layout import FPS, HUBS, LIGHT_GAIN
from mathutils import Quaternion
from pxr import Gf, Sdf, Usd, UsdGeom, UsdUtils


def package(poses, camera_at):
    if not Path("gallery.usdc").is_file():
        raise FileNotFoundError("Run render.py --export first")
    with TemporaryDirectory(dir=".") as folder:
        path = str(Path(folder).resolve() / "replay.usdc")
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        stage.SetFramesPerSecond(FPS)
        stage.SetTimeCodesPerSecond(FPS)
        stage.SetStartTimeCode(0)
        stage.SetEndTimeCode(len(poses) - 1)
        root = UsdGeom.Xform.Define(stage, "/World").GetPrim()
        stage.SetDefaultPrim(root)
        root.GetReferences().AddReference("../gallery.usdc")
        for prim in stage.Traverse():
            if prim.GetTypeName() in {"RectLight", "SphereLight"}:
                intensity = prim.GetAttribute("inputs:intensity")
                intensity.Set(intensity.Get() * LIGHT_GAIN)
        tracks = []
        for name in ["Rover"] + [f"Wheel{i}" for i in range(len(HUBS))]:
            body = UsdGeom.Xformable(stage.GetPrimAtPath("/World/" + name))
            body.ClearXformOpOrder()
            tracks.append((body.AddTranslateOp(), body.AddOrientOp()))
        view = UsdGeom.Camera.Define(stage, "/World/InspectionView")
        view.CreateHorizontalApertureAttr(36.0)
        view.CreateVerticalApertureAttr(20.25)
        view.CreateClippingRangeAttr(Gf.Vec2f(0.016, 80))
        lens = view.CreateFocalLengthAttr()
        aim = view.MakeMatrixXform()
        body = bpy.data.objects.new("Body", None)
        body.rotation_mode = "QUATERNION"
        camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Inspection"))
        for frame, row in enumerate(poses):
            for (translate, orient), pose in zip(tracks, row, strict=True):
                translate.Set(Gf.Vec3d(*pose[:3]), frame)
                orient.Set(Gf.Quatf(pose[6], *pose[3:6]), frame)
            body.location = row[0, :3]
            body.rotation_quaternion = Quaternion((row[0, 6], *row[0, 3:6]))
            camera_at(camera, body, frame)
            lens.Set(camera.data.lens, frame)
            rotation = Gf.Rotation(Gf.Quatd(*camera.rotation_euler.to_quaternion()))
            matrix = Gf.Matrix4d().SetRotate(rotation)
            matrix.SetTranslateOnly(Gf.Vec3d(*camera.location))
            aim.Set(matrix, frame)
        stage.GetRootLayer().Save()
        dest = str(Path("inspection.usdz").resolve())
        if not UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(path), dest):
            raise RuntimeError("Failed to write inspection.usdz")
        check = Usd.Stage.Open(dest)
        if check.GetPrimAtPath("/World/Rover").GetAttribute(
            "xformOp:translate"
        ).GetNumTimeSamples() != len(poses):
            raise RuntimeError("Incomplete motion in USDZ")
