"""Exercise reflected, rotated and touching visible USD material geometry."""

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom
from radcounter.isaac.runtime.simulation import NativeStageTransport, RuntimeConfiguration

stage = Usd.Stage.CreateInMemory()
parent = UsdGeom.Xform.Define(stage, "/World/Pair")
placement = parent.AddTransformOp()
for name, half_x, x in (("iron", 0.2, 0.0), ("lead", 0.3, 0.5)):
    cube = UsdGeom.Cube.Define(stage, f"/World/Pair/{name}")
    cube.AddTranslateOp().Set(Gf.Vec3d(x, 0, 0))
    cube.AddScaleOp().Set(Gf.Vec3f(half_x, 0.5, 0.5))
    cube.GetPrim().CreateAttribute("rad:material:id", Sdf.ValueTypeNames.String).Set(name)
config = RuntimeConfiguration(
    {name: (np.asarray([100.0, 1000.0]), np.ones(2)) for name in ("iron", "lead")},
    {},
    {},
    1.0,
    0.01,
    1,
)
transport = NativeStageTransport(stage, config)
for angle in (0.2, 1.7, 2.8):
    transform = np.eye(4)
    cosine, sine = np.cos(angle), np.sin(angle)
    transform[:3, :3] = np.asarray([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]]) @ np.diag(
        [-1.0, 1, 1]
    )
    transform[:3, 3] = [1.1, -0.3, 0.5]
    placement.Set(Gf.Matrix4d(*map(float, transform.T.ravel())))
    assert len(transport.synchronize_transforms()) == 2
    start = np.asarray([[-1.0, 0, 0]]) @ transform[:3, :3].T + transform[:3, 3]
    end = np.asarray([[1.0, 0, 0]]) @ transform[:3, :3].T + transform[:3, 3]
    np.testing.assert_allclose(
        transport.trace_path_lengths(start, end).lengths_m, [[0.4, 0.6]], atol=3e-6, rtol=1e-5
    )
    internal_start = np.asarray([[0.0, 0, 0], [0.4, 0, 0]])
    internal_end = np.asarray([[0.1, 0, 0], [0.6, 0, 0]])
    internal_start = internal_start @ transform[:3, :3].T + transform[:3, 3]
    internal_end = internal_end @ transform[:3, :3].T + transform[:3, 3]
    np.testing.assert_allclose(
        transport.trace_path_lengths(internal_start, internal_end).lengths_m,
        [[0.1, 0], [0, 0.2]],
        atol=3e-6,
    )
assert transport._prim_index.rebuild_count == 1
print("Visible USD material gate: affine instances, internal segments and live updates passed")
