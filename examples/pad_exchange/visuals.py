"""Collect the actual visible stage geometry in the rigid frames used for replay."""

import json
from pathlib import Path

import numpy as np


def export(stage, bodies, surface, output="scene.npz"):
    from pxr import Usd, UsdGeom, UsdShade

    cache = UsdGeom.XformCache()
    objects = []
    arrays = {}
    print("Collecting visuals", flush=True)
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World"), Usd.TraverseInstanceProxies()):
        kind = prim.GetTypeName()
        if kind not in {"Cube", "Mesh", "Cylinder", "Sphere", "Capsule", "Cone"}:
            continue
        image = UsdGeom.Imageable(prim)
        if image.ComputeVisibility() == "invisible" or image.ComputePurpose() in {"guide", "proxy"}:
            continue
        path = str(prim.GetPath())
        parent = prim
        transform = cache.GetLocalToWorldTransform(prim)
        while not parent.IsPseudoRoot() and str(parent.GetPath()) not in bodies:
            parent = parent.GetParent()
        body = str(parent.GetPath())
        if body != "/":
            transform *= cache.GetLocalToWorldTransform(parent).GetInverse()
        name = str(len(objects))
        color = UsdGeom.Gprim(prim).GetDisplayColorAttr().Get()
        binding = UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterialPath()
        data = dict(
            path=path,
            type=kind,
            owner=body,
            matrix=np.array(transform).T.tolist(),
            color=list(color[0]) if color else None,
            material=str(binding) if binding else "",
            transport=prim.GetAttribute("rad:material:id").Get()
            if prim.HasAttribute("rad:material:id")
            else None,
        )
        if kind == "Mesh":
            mesh = UsdGeom.Mesh(prim)
            points = mesh.GetPointsAttr().Get()
            faces = mesh.GetFaceVertexCountsAttr().Get()
            if not points or not faces:
                continue
            arrays[name + "v"] = np.asarray(points, np.float32)
            arrays[name + "f"] = np.asarray(faces, np.int32)
            arrays[name + "i"] = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), np.int32)
            data["reverse"] = mesh.GetOrientationAttr().Get() == "leftHanded"
            if path == surface:
                arrays["color"] = np.asarray(color)
            elif path.startswith("/World/Other") and prim.HasAttribute("rad:source:activityMapUri"):
                if prim.GetAttribute("rad:source:isotopeId").Get() != "Cs-137":
                    raise ValueError(f"unsupported replay isotope for {path}")
                uri = Path(prim.GetAttribute("rad:source:activityMapUri").Get())
                if not uri.is_absolute():
                    uri = Path(stage.GetRootLayer().realPath).parent / uri
                arrays[name + "rgb"] = np.asarray(color)
                with np.load(uri, allow_pickle=False) as field:
                    ids = field["triangle_indices"]
                    weights = field["activity_bq"]
                    if (
                        not np.array_equal(np.sort(ids), np.arange(len(faces)))
                        or weights.shape != ids.shape
                        or (weights < 0).any()
                        or not np.isfinite(weights).all()
                    ):
                        raise ValueError(f"emitting triangles do not match {path}")
                    arrays[name + "bq"] = weights[np.argsort(ids)]
        else:
            for key in ["size", "radius", "height", "axis"]:
                attr = prim.GetAttribute(key)
                if attr:
                    data[key] = attr.Get()
        objects.append(data)
    np.savez_compressed(output, objects=json.dumps(objects), surface=surface, **arrays)


class Recorder:
    """Read-only scene and pose recorder for high-resolution replay of a GUI execution."""

    def __init__(self, folder, stage, world, tool, label):
        from omni.kit.viewport.utility import get_active_viewport
        from pxr import UsdPhysics

        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        if (self.folder / "motion.npz").exists():
            raise FileExistsError(self.folder / "motion.npz")
        self.stage, self.world, self.tool = stage, world, tool
        self.camera = get_active_viewport()
        self.label = label
        self.paths = [
            str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)
        ]
        self.bodies = [stage.GetPrimAtPath(p) for p in self.paths]
        export(stage, self.paths, tool.surface_path, self.folder / "scene.npz")
        (
            self.events,
            self.track,
            self.frames,
            self.views,
            self.ticks,
            self.surface,
            self.inventory,
        ) = ([] for _ in range(7))
        self.start = int(world.current_time_step_index)
        self.mark("start")

    def mark(self, name):
        tick = int(self.world.current_time_step_index)
        self.events.append([tick - self.start, name])
        print("SHOT", tick, name, flush=True)

    def sample(self, final=False):
        from pxr import UsdGeom

        tick = int(self.world.current_time_step_index) - self.start
        if (self.frames and self.frames[-1] == tick) or (tick % 2 and not final):
            return
        cache = UsdGeom.XformCache()
        matrix = cache.GetLocalToWorldTransform
        camera = UsdGeom.Camera(self.stage.GetPrimAtPath(self.camera.camera_path))
        if not camera:
            raise RuntimeError("no active perspective camera for replay")
        lens = float(camera.GetFocalLengthAttr().Get())
        aperture = float(camera.GetHorizontalApertureAttr().Get())
        self.views.append([*np.array(matrix(camera.GetPrim())).ravel(), lens, aperture])
        self.frames.append(tick)
        self.track.append(np.array([matrix(body) for body in self.bodies], dtype=np.float32))
        wall = self.tool.activity_bq
        amounts = [wall.sum()]
        if self.tool.exchange is not None:
            amounts.extend(self.tool.exchange.inventory())
        if not self.inventory or amounts[0] != self.inventory[-1][0]:
            self.ticks.append(tick)
            self.surface.append(wall.copy())
        self.inventory.append(amounts)

    def save(self):
        self.sample(final=True)
        if len(self.frames) < 2 or not np.all(np.diff(self.frames) > 0):
            raise ValueError("invalid physics timeline")
        temp = self.folder / "motion.part.npz"
        np.savez_compressed(
            temp,
            label=self.label,
            paths=self.paths,
            track=self.track,
            frames=self.frames,
            first_tick=self.start,
            views=self.views,
            events=json.dumps(self.events),
            ticks=self.ticks,
            surface=self.surface,
            inventory=self.inventory,
        )
        temp.replace(self.folder / "motion.npz")
