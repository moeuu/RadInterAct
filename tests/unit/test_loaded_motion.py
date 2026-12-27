import math
import sys
from pathlib import Path

import numpy as np
import pytest

import radcounter

EXTENSION = Path(__file__).resolve().parents[2] / "source/extensions/radcounter.isaac"
if str(EXTENSION) not in sys.path:
    sys.path.insert(0, str(EXTENSION))
extension_namespace = str(EXTENSION / "radcounter")
if extension_namespace not in radcounter.__path__:
    radcounter.__path__.append(extension_namespace)


def _sweep(*, turns=(), fixed=()):
    from radcounter.isaac.planning.loaded_motion import LoadedSweep

    turns = np.asarray(turns).reshape(-1, 2, 2)
    fixed = np.asarray(fixed).reshape(-1, 2, 2)
    return LoadedSweep(turns[:, 0], turns[:, 1], fixed[:, 0], fixed[:, 1], 1.20)


def test_loaded_route_turns_for_a_long_clear_span_between_narrow_ends():
    from radcounter.isaac.planning.loaded_motion import plan_loaded_legs

    sweep = _sweep(turns=(((-1, -0.5), (1, 1)), ((-1, 7), (1, 8.5))))
    legs = plan_loaded_legs(sweep, np.zeros(2), ((0, 8, 0),), 0.0, 0.0)

    assert [leg.mode for leg in legs] == [
        "hold_heading", "forward", "restore_yaw", "hold_heading",
    ]
    assert legs[1].start_xy_m == pytest.approx((0, 1.1))
    assert legs[1].target_xy_m == pytest.approx((0, 6.9))
    assert legs[1].final_yaw_rad == pytest.approx(math.pi / 2)
    assert legs[2].start_xy_m == legs[2].target_xy_m == legs[1].target_xy_m
    assert legs[-1].final_yaw_rad == 0.0


def test_loaded_route_keeps_the_current_orientation_between_clear_legs():
    from radcounter.isaac.planning.loaded_motion import plan_loaded_legs

    legs = plan_loaded_legs(_sweep(), np.zeros(2), ((0, 4), (-3, 4)), 0.0, 0.0)

    assert [leg.mode for leg in legs] == ["forward", "forward", "placement_yaw"]
    assert legs[0].final_yaw_rad == pytest.approx(math.pi / 2)
    assert legs[1].final_yaw_rad == pytest.approx(math.pi)
    assert legs[-1].start_xy_m == (-3, 4)


def test_loaded_route_faces_both_clear_spans_on_either_side_of_a_constriction():
    from radcounter.isaac.planning.loaded_motion import plan_loaded_legs

    sweep = _sweep(turns=(((-1, 4), (1, 5)),))
    legs = plan_loaded_legs(sweep, np.zeros(2), ((0, 10),), 0.0, 0.0)

    assert [leg.mode for leg in legs] == [
        "forward", "restore_yaw", "hold_heading", "forward", "placement_yaw",
    ]
    assert legs[0].target_xy_m == pytest.approx((0.0, 3.9))
    assert legs[3].start_xy_m == pytest.approx((0.0, 5.1))


def test_loaded_route_holds_heading_when_the_pivot_does_not_fit():
    from radcounter.isaac.planning.loaded_motion import LEVEL_CARRY, plan_loaded_legs

    sweep = _sweep(turns=(((-1, -1), (1, 9)),))
    legs = plan_loaded_legs(sweep, np.zeros(2), ((0, 8),), 0.0, 0.0)

    assert len(legs) == 1
    assert legs[0].mode == "hold_heading"
    assert legs[0].final_yaw_rad == 0.0
    trimmed = plan_loaded_legs(sweep, np.zeros(2), ((0, 8),), 0.01, 0.0)
    assert [leg.mode for leg in trimmed] == ["hold_heading", "trim_yaw"]
    trimmed = plan_loaded_legs(sweep, np.zeros(2), ((0, 8),), 0.052, 0.0, LEVEL_CARRY)
    assert [leg.mode for leg in trimmed] == ["hold_heading", "trim_yaw"]
    with pytest.raises(ValueError, match="placement_yaw is blocked"):
        plan_loaded_legs(sweep, np.zeros(2), ((0, 8),), 0.0, math.pi / 2)


def test_loaded_route_rejects_an_obstacle_in_the_middle_of_translation():
    from radcounter.isaac.planning.loaded_motion import plan_loaded_legs

    wall = ((-0.2, 3.999), (0.2, 4.001))
    sweep = _sweep(turns=(wall,), fixed=(wall,))
    with pytest.raises(ValueError, match="translation corridor is blocked"):
        plan_loaded_legs(sweep, np.zeros(2), ((0, 8),), 0.0, 0.0)


def test_live_sweep_includes_raised_cargo_and_distinguishes_shallow_floor_features():
    pytest.importorskip("pxr.Usd")
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    from radcounter.isaac.planning.loaded_motion import LEVEL_CARRY, capture_loaded_sweep

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/Rover")

    def cube(path, center, half_extent):
        shape = UsdGeom.Cube.Define(stage, path)
        shape.AddTranslateOp().Set(Gf.Vec3d(*center))
        shape.AddScaleOp().Set(Gf.Vec3f(*half_extent))
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        return shape.GetPrim()

    cube("/Rover/Body", (0.0, 0.0, 0.3), (0.5, 0.4, 0.315))
    cube("/Case", (0.65, 0.0, 0.65), (0.2, 0.3, 0.24))
    cube("/Floor", (0.0, 0.0, -0.2), (20, 20, 0.2))
    cube("/Ramp", (3.0, 0.0, 0.025), (0.2, 2, 0.025))
    cube("/OverheadBar", (6.0, 0.0, 0.87), (0.1, 2, 0.05))
    broken = cube("/BrokenSlab", (10.0, 0.0, 0.02), (0.2, 2, 0.02))
    broken.CreateAttribute("rad:navigation:lowObstacle", Sdf.ValueTypeNames.Bool).Set(True)

    sweep = capture_loaded_sweep(stage, "/Rover", "/Case", np.array([0, 0, 0.2]), 0.0)

    assert sweep.radius_m > 1.0
    assert sweep.can_turn(np.zeros(2))
    assert sweep.can_hold_heading(np.zeros(2), np.array([4, 0]))
    assert not sweep.can_turn(np.array([3, 0]))
    assert not sweep.can_hold_heading(np.array([4, 0]), np.array([7, 0]))
    assert not sweep.can_hold_heading(np.array([8, 0]), np.array([11, 0]))
    level = capture_loaded_sweep(stage, "/Rover", "/Case", np.array([0, 0, 0.2]), 0.0, LEVEL_CARRY)
    assert level.can_hold_heading(np.zeros(2), np.array([1, 0]))
    assert not level.can_hold_heading(np.zeros(2), np.array([4, 0]))


def test_fixed_corridor_lets_clear_parts_pass_an_inside_corner():
    from radcounter.isaac.planning.loaded_motion import LEVEL_CARRY, LoadedSweep, _fixed_corridors

    parts = np.array([
        [[-0.5, -0.4, 0], [0.5, 0.4, 0.4]],
        [[0.55, 0.45, 0.2], [0.95, 0.95, 1.0]],
    ])
    corner = np.array([[[-0.7, 0.70, 0], [-0.3, 0.90, 1.4]]])
    lower, upper = _fixed_corridors(corner, parts, np.zeros(3), LEVEL_CARRY)
    sweep = LoadedSweep(np.array([[-1, -1]]), np.array([[1, 1]]), lower, upper, 1.2)

    assert not sweep.can_turn(np.zeros(2))
    assert sweep.can_hold_heading(np.array([0.0, -1.0]), np.zeros(2))


def test_loaded_route_turns_before_entering_a_constrained_placement_point():
    from radcounter.isaac.planning.loaded_motion import LoadedSweep, plan_loaded_legs

    sweep = LoadedSweep(
        rotation_lower=np.array([[-0.25, 6.0]]),
        rotation_upper=np.array([[2.4, 10.0]]),
        fixed_lower=np.empty((0, 2)),
        fixed_upper=np.empty((0, 2)),
        radius_m=1.2,
        obstacles=np.array([[[0.95, 7.2, 0.0], [1.2, 8.8, 1.0]]]),
        parts=np.array([[[0.2, -0.3, 0.0], [0.54, 0.3, 1.0]]]),
        base_position=np.zeros(3),
    )
    legs = plan_loaded_legs(sweep, np.zeros(2), ((0.0, 8.0),), 0.0, math.pi)

    assert [leg.mode for leg in legs] == ["forward", "placement_yaw", "hold_heading"]
    assert legs[1].target_xy_m == pytest.approx((0.0, 5.9))
    assert legs[2].target_xy_m == (0.0, 8.0)
    assert legs[2].final_yaw_rad == pytest.approx(math.pi)


def test_loaded_detour_preserves_pose_and_checks_the_whole_payload_corridor():
    from radcounter.isaac.planning.loaded_motion import LEVEL_CARRY, loaded_detour, plan_loaded_legs

    # An unladen route passes close to an inside corner. The actual hanging
    # plate makes this centerline unsafe, but the middle of the doorway fits.
    fixed = (((1.0, -0.23), (3.0, 5)), ((1.0, -5.0), (3.0, -0.64)))
    sweep = _sweep(turns=(((-1, -6), (5, 6)),), fixed=fixed)
    start = np.array([0.0, 0.0])
    route = ((1.6, -0.2, 0), (4.0, 0.0, 0))
    with pytest.raises(ValueError, match="blocked"):
        plan_loaded_legs(sweep, start, route, 0.0, 0.0, LEVEL_CARRY)
    path = loaded_detour(sweep, start, route)
    legs = plan_loaded_legs(sweep, start, path, 0.0, 0.0, LEVEL_CARRY)
    assert 2 <= len(legs) <= 5
    assert legs[-1].target_xy_m == (4.0, 0.0)
    assert all(leg.final_yaw_rad == 0.0 for leg in legs)
    for leg in legs:
        assert sweep.can_hold_heading(np.array(leg.start_xy_m), np.array(leg.target_xy_m))


def test_loaded_detour_rejects_thin_closed_barrier_or_blocked_endpoint():
    from radcounter.isaac.planning.loaded_motion import loaded_detour

    wall = _sweep(fixed=(((1.003, -20.0), (1.004, 20.0)),))
    with pytest.raises(ValueError, match="no clear loaded corridor"):
        loaded_detour(wall, np.zeros(2), ((2.0, 0.0),))
    with pytest.raises(ValueError, match="obstructed"):
        loaded_detour(wall, np.zeros(2), ((1.0035, 0.0),))
    with pytest.raises(ValueError, match="obstructed"):
        loaded_detour(wall, np.array([1.0035, 0.0]), ((2.0, 0.0),))


def test_floor_and_wall_in_same_building_mesh_allow_only_the_clear_loaded_route():
    pytest.importorskip("pxr.Usd")
    from pxr import Usd, UsdGeom, UsdPhysics
    from radcounter.isaac.planning.loaded_motion import LEVEL_CARRY, capture_loaded_sweep

    stage = Usd.Stage.CreateInMemory()
    for key, position in [("/Base", (0, 0, 0.25)), ("/Load", (0.65, 0, 0.6))]:
        part = UsdGeom.Cube.Define(stage, key)
        part.CreateSizeAttr(0.4)
        part.AddTranslateOp().Set(position)
        UsdPhysics.CollisionAPI.Apply(part.GetPrim())
    building = UsdGeom.Mesh.Define(stage, "/Structure")
    # The wall is at world x=3. The two floor triangles span the entire room.
    building.AddTranslateOp().Set((-1.0, 0, 0))
    building.CreatePointsAttr([
        (-4, -5, 0), (4, -5, 0), (4, 5, 0), (-4, 5, 0), (4, 5, 5), (4, -5, 5)
    ])
    building.CreateFaceVertexCountsAttr([3] * 4)
    building.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3, 1, 5, 4, 1, 4, 2])
    UsdPhysics.CollisionAPI.Apply(building.GetPrim())
    approx = UsdPhysics.MeshCollisionAPI.Apply(building.GetPrim()).CreateApproximationAttr("none")

    def sweep():
        return capture_loaded_sweep(stage, "/Base", "/Load", np.zeros(3), 0.0, LEVEL_CARRY)

    path = sweep()
    assert path.can_turn(np.zeros(2))
    assert path.can_hold_heading(np.zeros(2), np.array([1.8, 0.0]))
    assert not path.can_hold_heading(np.zeros(2), np.array([2.2, 0.0]))
    approx.Set("convexHull")
    assert not sweep().can_turn(np.zeros(2))
