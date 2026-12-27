"""USD pose and environment bounds used by operator monitoring.

These helpers need USD but no GUI/renderer, permitting numerical regression
checks of the same coordinates displayed in the viewport.
"""

from __future__ import annotations

import numpy as np


def robot_world_snapshot(stage, robot, *, bounds_cache=None, xform_cache=None):
    """Track a physical base frame while bounding the complete robot hierarchy."""
    from pxr import Gf, Usd, UsdGeom

    root = stage.GetPrimAtPath(robot.prim_path)
    if not root or not root.IsValid():
        return None
    pose_path = robot.pose_prim_path or robot.prim_path
    pose = stage.GetPrimAtPath(pose_path)
    if not pose or not pose.IsValid():
        raise ValueError(f"missing robot tracking frame: {pose_path}")
    transforms = xform_cache or UsdGeom.XformCache(Usd.TimeCode.Default())
    transform = transforms.GetLocalToWorldTransform(pose)
    position = np.asarray(transform.ExtractTranslation(), dtype=float)
    forward = np.asarray(transform.TransformDir(Gf.Vec3d(1, 0, 0)), dtype=float)
    if not np.all(np.isfinite(position)) or not np.all(np.isfinite(forward)):
        raise ValueError(f"nonfinite robot tracking frame: {pose_path}")
    cache = bounds_cache or UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    bounds = cache.ComputeWorldBound(root).ComputeAlignedRange()
    lower, upper = np.asarray(bounds.GetMin()), np.asarray(bounds.GetMax())
    if bounds.IsEmpty() or not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
        lower, upper = (
            position - np.asarray((0.35, 0.35, 0.05)),
            position + np.asarray((0.35, 0.35, 0.75)),
        )
    return {
        "robot_id": robot.robot_id,
        "display_name": robot.display_name,
        "prim_path": robot.prim_path,
        "pose_prim_path": pose_path,
        "color_rgba": robot.color_rgba,
        "position_m": tuple(map(float, position)),
        "forward_m": tuple(map(float, forward)),
        "lower_m": tuple(map(float, lower)),
        "upper_m": tuple(map(float, upper)),
    }


def environment_world_bounds(stage):
    """Frame all authored facility sections, without cropping to the original cell."""
    from pxr import Usd, UsdGeom

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    bounds = []
    for path in ("/World/Environment", "/World/RemoteDeconFacility"):
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            continue
        value = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        lower, upper = np.asarray(value.GetMin()), np.asarray(value.GetMax())
        if not value.IsEmpty() and np.all(np.isfinite(lower)) and np.all(np.isfinite(upper)):
            bounds.append((lower, upper))
    if bounds:
        return np.min([value[0] for value in bounds], axis=0), np.max(
            [value[1] for value in bounds], axis=0
        )
    root = stage.GetPrimAtPath("/World")
    if root and root.IsValid():
        value = cache.ComputeWorldBound(root).ComputeAlignedRange()
        lower, upper = np.asarray(value.GetMin()), np.asarray(value.GetMax())
        if not value.IsEmpty() and np.all(np.isfinite(lower)) and np.all(np.isfinite(upper)):
            return lower, upper
    return None
