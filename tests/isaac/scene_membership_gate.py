"""Exercise real USD notice invalidation without a renderer or a GPU context."""

from pxr import Sdf, Usd, UsdGeom
from radcounter.isaac.runtime.scene_prim_index import RadiationPrimIndex

stage = Usd.Stage.CreateInMemory()
root = UsdGeom.Xform.Define(stage, "/World")
for index in range(1000):
    UsdGeom.Xform.Define(stage, f"/World/Robot/Part{index}")
plate = UsdGeom.Cube.Define(stage, "/World/Plate")
plate.GetPrim().CreateAttribute("rad:material:id", Sdf.ValueTypeNames.String).Set("lead")
translate = plate.AddTranslateOp()
source = UsdGeom.Xform.Define(stage, "/World/Source").GetPrim()
source.CreateAttribute("rad:role", Sdf.ValueTypeNames.String).Set("source")
index = RadiationPrimIndex(stage)
assert len(index.prims("geometry")) == 1
assert len(index.prims("sources")) == 1  # Missing source type must still be validated by the host.
for tick in range(60):
    translate.Set((float(tick), 0.0, 0.0))
    assert len(index.prims("geometry")) == 1
plate.GetPrim().CreateAttribute("rad:stream:diagnostic", Sdf.ValueTypeNames.Int).Set(1)
assert len(index.prims("geometry")) == 1
assert index.rebuild_count == 1, index.rebuild_count
detector = UsdGeom.Xform.Define(stage, "/World/Detector").GetPrim()
detector.CreateAttribute("rad:role", Sdf.ValueTypeNames.String).Set("detector")
assert len(index.prims("detectors")) == 1
source.CreateAttribute("rad:role", Sdf.ValueTypeNames.String).Set("decoration")
assert len(index.prims("sources")) == 0
source.CreateAttribute("rad:source:type", Sdf.ValueTypeNames.String).Set("point")
assert len(index.prims("sources")) == 1
source.SetActive(False)
assert len(index.prims("sources")) == 0
plate.GetPrim().RemoveProperty("rad:material:id")
assert len(index.prims("geometry")) == 0
index.close()
print("USD membership index: motion stays cached; schema/composition edits invalidate correctly")
