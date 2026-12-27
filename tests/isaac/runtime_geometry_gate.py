"""Isaac USD/Embree primitive synchronization and fail-closed geometry gate."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "source/extensions/radcounter.isaac")]


def _tag(prim: object, sdf: object, material_id: str = "lead") -> None:
    prim.CreateAttribute("rad:material:id", sdf.ValueTypeNames.String, custom=True).Set(material_id)


def main() -> int:
    from pxr import Gf, Sdf, Usd, UsdGeom
    from radcounter.isaac.runtime.simulation import NativeStageTransport, RuntimeConfiguration

    stage = Usd.Stage.CreateInMemory()
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    sphere = UsdGeom.Sphere.Define(stage, "/World/Sphere")
    sphere.CreateRadiusAttr(1.0)
    _tag(sphere.GetPrim(), Sdf)
    cylinder = UsdGeom.Cylinder.Define(stage, "/World/Cylinder")
    cylinder.CreateRadiusAttr(1.0)
    cylinder.CreateHeightAttr(2.0)
    cylinder.AddTranslateOp().Set(Gf.Vec3d(0.0, 3.0, 0.0))
    _tag(cylinder.GetPrim(), Sdf)

    container = UsdGeom.Xform.Define(stage, "/World/Container")
    container_prim = container.GetPrim()
    _tag(container_prim, Sdf)
    container_prim.CreateAttribute(
        "rad:material:containerOnly", Sdf.ValueTypeNames.Bool, custom=True
    ).Set(True)
    child = UsdGeom.Cube.Define(stage, "/World/Container/Child")
    child.CreateSizeAttr(0.5)
    child.AddTranslateOp().Set(Gf.Vec3d(0.0, -3.0, 0.0))
    _tag(child.GetPrim(), Sdf)

    configuration = RuntimeConfiguration(
        materials={
            "lead": (np.asarray((100.0, 1000.0)), np.asarray((2.0, 1.0))),
            "iron": (np.asarray((100.0, 1000.0)), np.asarray((1.0, 0.5))),
        },
        isotopes={},
        detectors={},
        duration_s=1.0,
        minimum_distance_m=0.01,
        seed=1,
    )
    transport = NativeStageTransport(stage, configuration)
    assert set(transport.geometry_paths) == {
        "/World/Sphere",
        "/World/Cylinder",
        "/World/Container/Child",
    }
    origins = np.asarray(((-2.0, 0.0, 0.0), (-2.0, 3.0, 0.0), (0.0, 0.0, 0.0)))
    targets = np.asarray(((2.0, 0.0, 0.0), (2.0, 3.0, 0.0), (2.0, 0.0, 0.0)))
    paths = transport.path_lengths(origins, targets)
    np.testing.assert_allclose(paths[:, 0], (2.0, 2.0, 1.0), atol=4.0e-4)

    sphere.GetRadiusAttr().Set(0.5)
    changed = transport.synchronize_transforms()
    assert changed == ("/World/Sphere",)
    assert transport.statistics["traced_rays"] == 3
    resized = transport.path_lengths(origins, targets)
    np.testing.assert_allclose(resized[:, 0], (1.0, 2.0, 0.5), atol=4.0e-4)
    np.testing.assert_array_equal(resized[:, 1], 0.0)
    assert transport.statistics["selectively_patched_rays"] == 2

    cylinder_path = "/World/Cylinder"
    cylinder_mesh = transport._local_meshes[cylinder_path]
    cylinder_material = cylinder.GetPrim().GetAttribute("rad:material:id")
    cylinder_material.Set("iron")
    assert transport.synchronize_transforms() == (cylinder_path,)
    np.testing.assert_allclose(transport.path_lengths(origins, targets)[1], (0.0, 2.0), atol=4e-4)
    assert transport._local_meshes[cylinder_path] is cylinder_mesh
    cylinder_material.Set("lead")
    assert transport.synchronize_transforms() == (cylinder_path,)

    sphere_mesh = transport._local_meshes["/World/Sphere"]
    sphere.AddScaleOp().Set(Gf.Vec3f(2.0, 1.0, 0.5))
    changed = transport.synchronize_transforms()
    assert changed == ("/World/Sphere",)
    scaled = transport.path_lengths(
        np.asarray(((-2.0, 0.0, 0.0),)), np.asarray(((2.0, 0.0, 0.0),))
    )[0, 0]
    assert np.isclose(scaled, 2.0, atol=5.0e-4)
    assert transport._local_meshes["/World/Sphere"] is sphere_mesh

    # A batch older than the retained bounds must still reflect geometry edits.
    move_sphere = sphere.AddTranslateOp()
    for tick in range(21):
        move_sphere.Set(Gf.Vec3d(0.0, 10.0 + tick, 0.0))
        assert transport.synchronize_transforms() == ("/World/Sphere",)
    np.testing.assert_allclose(
        transport.path_lengths(origins, targets)[:, 0], (0.0, 2.0, 0.0), atol=4.0e-4
    )

    holder = UsdGeom.Xform.Define(stage, "/World/Survey")
    variants = holder.GetPrim().GetVariantSets().AddVariantSet("layout")
    mesh_path = "/World/Survey/Surface"
    for layout, offset in (("near", 0.0), ("far", 5.0)):
        variants.AddVariant(layout)
        variants.SetVariantSelection(layout)
        with variants.GetVariantEditContext():
            mesh = UsdGeom.Mesh.Define(stage, mesh_path)
            mesh.CreatePointsAttr([(0, 6 + offset, 0), (0, 8 + offset, 0), (0, 7 + offset, 1)])
            mesh.CreateFaceVertexCountsAttr([3])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
            _tag(mesh.GetPrim(), Sdf)
            mesh.GetPrim().CreateAttribute("rad:material:mode", Sdf.ValueTypeNames.String).Set(
                "thin_sheet"
            )
            mesh.GetPrim().CreateAttribute(
                "rad:material:thicknessM", Sdf.ValueTypeNames.Double
            ).Set(0.25)
    crossing = np.asarray([[-2.0, 7.0, 0.25]]), np.asarray([[2.0, 7.0, 0.25]])
    assert transport.synchronize_transforms() == (mesh_path,)
    assert transport.path_lengths(*crossing)[0, 0] == 0.0
    variants.SetVariantSelection("near")
    assert transport.synchronize_transforms() == (mesh_path,)
    assert transport.path_lengths(*crossing)[0, 0] == 0.25
    vertices, triangles = transport._local_meshes[mesh_path]
    assert vertices.dtype == np.float32 and triangles.dtype == np.uint32
    assert transport._local_meshes["/World/Sphere"] is sphere_mesh

    thickness = mesh.GetPrim().GetAttribute("rad:material:thicknessM")
    with variants.GetVariantEditContext():
        thickness.Set(0.4)
    assert transport.synchronize_transforms() == (mesh_path,)
    assert np.isclose(transport.path_lengths(*crossing)[0, 0], 0.4)
    assert transport._local_meshes[mesh_path][0] is vertices

    mesh.GetFaceVertexIndicesAttr().Set([0, 1, 3])
    try:
        transport.synchronize_transforms()
    except ValueError as error:
        assert "out-of-range face index" in str(error)
    else:
        raise AssertionError("invalid edited mesh topology did not fail closed")
    mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2])
    mesh.GetPointsAttr().Set([(0, 11, 0), (0, 13, 0), (0, 12, 1)])
    assert transport.synchronize_transforms() == (mesh_path,)
    assert transport.path_lengths(*crossing)[0, 0] == 0.0

    cone = UsdGeom.Cone.Define(stage, "/World/UnsupportedCone")
    _tag(cone.GetPrim(), Sdf)
    lod = cone.GetPrim().CreateAttribute("rad:stream:lod", Sdf.ValueTypeNames.Int)
    lod.Set(1)
    assert transport.synchronize_transforms() == ()
    lod.Set(0)
    try:
        transport.synchronize_transforms()
    except ValueError as error:
        assert "unsupported USD type" in str(error)
    else:
        raise AssertionError("tagged unsupported geometry did not fail closed")
    assert "/World/UnsupportedCone" not in transport.geometry_paths

    print(
        json.dumps(
            {
                "geometry_paths": transport.geometry_paths,
                "sphere_path_m": scaled,
                "unsupported_geometry_rejected": True,
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
