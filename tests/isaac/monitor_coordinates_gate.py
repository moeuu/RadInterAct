"""Check actual moving USD child frames and the full facility overview extent."""

import numpy as np
from pxr import Gf, Usd, UsdGeom
from radcounter.isaac.ui.monitor_state import environment_world_bounds, robot_world_snapshot

from radcounter.core.robot_monitoring import MonitorRobot

stage = Usd.Stage.CreateInMemory()
UsdGeom.Xform.Define(stage, "/World/Robot")
base = UsdGeom.Xform.Define(stage, "/World/Robot/MovingBase")
translation = base.AddTranslateOp()
rotation = base.AddRotateZOp()
UsdGeom.Cube.Define(stage, "/World/Robot/MovingBase/Body").CreateSizeAttr(1.0)
robot = MonitorRobot("test", "Test", "/World/Robot", (1, 1, 1, 1), "/World/Robot/MovingBase")
for x in (0.0, 2.0, 8.0):
    translation.Set(Gf.Vec3d(x, 1, 0))
    rotation.Set(90.0)
    snapshot = robot_world_snapshot(stage, robot)
    np.testing.assert_allclose(snapshot["position_m"], [x, 1, 0], atol=1e-12)
    np.testing.assert_allclose(snapshot["forward_m"], [0, 1, 0], atol=1e-12)
    assert snapshot["lower_m"][0] <= x <= snapshot["upper_m"][0]
for name, center in (("Environment", 0.0), ("RemoteDeconFacility", 12.0)):
    cube = UsdGeom.Cube.Define(stage, f"/World/{name}/Room")
    cube.CreateSizeAttr(4.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(center, 0, 0))
lower, upper = environment_world_bounds(stage)
np.testing.assert_allclose(lower, [-2, -2, -2])
np.testing.assert_allclose(upper, [14, 2, 2])
print("USD monitor: moving base pose, heading, bounds and multi-room overview passed")
