"""Collect the actual visible stage geometry in the rigid frames used for replay."""

import json

import numpy as np


def export(stage, bodies, surface):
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
        else:
            for key in ["size", "radius", "height", "axis"]:
                attr = prim.GetAttribute(key)
                if attr:
                    data[key] = attr.Get()
        objects.append(data)
    np.savez_compressed("scene.npz", objects=json.dumps(objects), surface=surface, **arrays)
