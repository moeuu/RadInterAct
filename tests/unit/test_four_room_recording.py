"""Recording checks that can run without a display or a physics installation."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "validation/isonees"))


def test_contact_speed_accounts_for_rotation_and_ignores_normal_motion():
    from wheel_observer import contact_speeds

    # R=1 cm, rolling at 20 cm/s. Locking the roller leaves full slip.
    p = np.zeros((2, 3))
    n = np.array([[0.0, 0.0, 1.0]] * 2)
    twist = np.array([[0.2, 0.0, 0.01, 0.0, 20.0, 0.0], [0.2, 0.0, -0.02, 0.0, 0.0, 0.0]])
    np.testing.assert_allclose(contact_speeds(p, n, 0.01 * n, twist), [0.0, 0.2], atol=1e-12)


def test_material_point_stays_on_a_fixed_floor_or_moves_with_a_locked_axle():
    from wheel_observer import material_speeds

    # A rotation about y exactly compensates the tangential displacement of
    # the chosen material point on the first axle. The second axle is locked.
    theta = 0.1
    step = 0.01 * np.sin(theta)
    current = np.tile([0, 0, 0.01, 0, 0, 0, 1.0], (2, 1))
    previous = current.copy()
    previous[:, 0] -= step
    previous[0, 4] = -np.sin(theta / 2)
    previous[0, 6] = np.cos(theta / 2)
    n = np.tile([0.0, 0.0, 1.0], (2, 1))
    np.testing.assert_allclose(
        material_speeds(np.zeros_like(n), n, previous, current), [0.0, 60 * step], atol=1.0e-9
    )


def test_evaluation_cannot_bridge_a_gap_or_pickup():
    from four_room_motion import blocks

    ticks = np.array([0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12])
    np.testing.assert_array_equal(
        blocks(ticks, ticks != 3, 2), [[0, 1, 2], [4, 5, 6], [7, 8, 9], [9, 10, 11]]
    )
    assert blocks(ticks, np.zeros(len(ticks), bool), 2).shape == (0, 3)


def test_camera_index_detects_the_front_right_direction_and_missing_marks():
    from four_room_motion import recovery_angle

    rgb = np.zeros((164, 164, 3), np.uint8)
    rgb[76:88, 76:88, :] = 170
    assert np.isnan(recovery_angle(rgb))
    rgb[78:86, 110:134] = [218, 181, 55]
    assert recovery_angle(rgb) == pytest.approx(np.pi / 2)
    assert recovery_angle(rgb[:, ::-1]) == pytest.approx(-np.pi / 2)


def test_signed_motion_detects_reversed_drive_despite_same_commands():
    from four_room_motion import check_motion
    from radcounter.isaac.robot.mecanum import WHEEL_KINEMATICS

    tick = np.arange(121)
    q = np.zeros((len(tick), 18))
    q[:, 0] = tick
    q[:, 1] = 1
    q[:, 2] = np.minimum(tick, 60) * 0.2 / 60
    q[:, 4] = np.maximum(0, tick - 60) * 0.2 / 60
    q[:, 5] = 0.2
    q[:60, 12] = 0.2
    q[60:, 14] = 0.2
    angles = np.zeros((len(tick), 52))
    angles[:, :4] = q[:, 2:5] @ WHEEL_KINEMATICS.T
    ground = np.zeros((len(tick), 17))
    ground[:, 0] = tick
    ground[:, 1::4] = 1
    data = dict(wheels=q, joint_angles=angles, traction=ground, hub_z=ground[:, :5])
    check = check_motion(data)
    assert check["translation_windows"] == check["four_hubs_forward"] == 2
    assert check["hubs_in_turn_pattern"] == check["pivot_windows"] == 2
    assert check["travel_error_p95_mm"] < 1e-6
    angles[:, :4] *= -1
    mismatch = check_motion(data)
    assert mismatch["translation_opposite"] == mismatch["pivot_opposite"] == 2
    ground[:, 1:] = 0
    with pytest.raises(ValueError, match="missing wheel contact"):
        check_motion(data)


def test_lateral_rolling_shortfall_and_sampled_load_use_different_clocks():
    from four_room_motion import check_motion
    from radcounter.isaac.robot.mecanum import WHEEL_KINEMATICS

    # Two 0.5 s windows at a 60 Hz readout. The last contact impulse
    # covers only 1/240 s and each wheel supports 120 N.
    tick = np.arange(61)
    q = np.zeros((len(tick), 18))
    q[:, 0], q[:, 1] = tick, 1
    q[:, 3] = tick / 60 * 0.04
    angles = np.zeros((len(tick), 52))
    angles[:, :4] = (q[:, 2:5] / 0.8) @ WHEEL_KINEMATICS.T
    ground = np.zeros((len(tick), 17))
    ground[:, 0], ground[:, 1::4] = tick, 120 / 240
    data = dict(wheels=q, joint_angles=angles, traction=ground, hub_z=ground[:, :5])
    result = check_motion(data, hz=240)
    assert result["lateral_windows"] == result["hubs_in_lateral_pattern"] == 2
    assert result["pivot_windows"] == result["advancing_windows"] == 0
    assert result["displacement"]["lateral_m"]["shortfall_fraction"] == pytest.approx(0.2)
    np.testing.assert_allclose(result["mean_load_n"], 120)


def test_command_step_counts_one_tick_even_with_four_physics_substeps():
    from types import SimpleNamespace

    from loaded_timestep import CommandClock

    class Stepper:
        def __init__(self):
            self.world = SimpleNamespace(current_time_step_index=17)

        def step(self, *, render):
            assert not render
            self.world.current_time_step_index += 1

    stepper = Stepper()
    clock = CommandClock(stepper, 4)
    clock.step(render=True)
    assert stepper.world.current_time_step_index == 21
    assert clock.current_time_step_index == 1


def test_field_sections_pass_through_actual_monitors():
    from four_room_fields import NLEFT, PITCH, grid
    from multisite_layout import layout

    samples, marks = grid()
    for i, (x, z) in enumerate(marks):
        j = NLEFT if i == 0 else 0
        reconstructed = (
            samples[0, j]
            + (x - j - 0.5) * (samples[0, j + 1] - samples[0, j])
            + [0, 0, (z - 0.5) * PITCH]
        )
        np.testing.assert_allclose(reconstructed, layout("F").xyz[i], atol=1e-12)


def test_screen_aim_in_a_doorway_is_clear():
    from four_room_view import SightLines
    from radcounter.isaac.robot.real_robots import decommissioning_facility_layout

    watch = SightLines(decommissioning_facility_layout())
    row = np.zeros(20)
    row[4:10] = [15.5, 7.95, np.pi, 14.65, 7.95, 0.22]
    key, eye, aim, lens, clear, cut = watch.frame(row, 3, "loaded")
    assert clear and cut and key == "east"
    assert np.linalg.norm(eye - aim) > 2 and lens > 0
    assert not watch.frame(row, 3, "loaded")[-1]
    assert not watch.clear(np.array([15.5, 6.5, 1.0]), [aim])


def test_placed_screen_never_reverts_to_pickup_when_feet_touch_down():
    from four_room_view import phase_name

    row = np.zeros(20)
    row[4] = 19.65
    assert "Pick up" in phase_name(3, "pickup", row, False)
    assert "Carry" in phase_name(3, "pickup", row, True)
    row[4] = -0.46
    assert "Position" in phase_name(3, "loaded", row, True)
    assert "release" in phase_name(3, "loaded", row, False)
    assert "Measure after" in phase_name(3, "shield", row, False)
    assert "Measure" in phase_name(1, "held", row, False)
    assert "Measure" in phase_name(2, "stored", row, False)
    assert phase_name(5, "stopped", row, False) == "Stopped"


def test_live_readout_uses_angle_changes_with_correct_wrap_and_duration():
    from four_room_view import DisplayRates

    rate = DisplayRates()
    for i in range(12):
        time = i / 30
        heading = (3.1 + 0.4 * time + np.pi) % (2 * np.pi) - np.pi
        angles = (3.1 + np.array([16.0, -16.0, 1.0, -1.0]) * time + np.pi) % (2 * np.pi) - np.pi
        values = rate.update(100 + 2 * i, [0, 0, heading], angles)
        if i:
            np.testing.assert_allclose(
                values, [16.0, -16.0, 1.0, -1.0, 0, 0, np.degrees(0.4)], atol=1e-10
            )
        else:
            np.testing.assert_array_equal(values, 0)


def test_visual_panel_alignment_respects_colliders_and_tilt():
    pytest.importorskip("pxr.Usd")
    from pxr import Usd, UsdGeom, UsdPhysics
    from radcounter.isaac.robot.mecanum import align_side_panels
    from wheel_observer import panel_clearance, panel_vertices

    stage = Usd.Stage.CreateInMemory()
    chassis = UsdGeom.Xform.Define(stage, "/Chassis").GetPrim()
    for i, y in enumerate((0.35, -0.35), 1):
        mesh = UsdGeom.Mesh.Define(stage, f"/Chassis/visuals/mesh_{i}")
        mesh.CreatePointsAttr([(-0.2, y, 0.005), (0.2, y, 0.005), (0, y, 0.22)])
        mesh.AddTranslateOp().Set((0, 0, 0))
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    original = panel_vertices(stage, "/Chassis")
    for _ in range(2):
        align_side_panels(stage, chassis)
    panels = panel_vertices(stage, "/Chassis")
    np.testing.assert_allclose(panels[0][:, :2], original[0][:, :2])
    np.testing.assert_allclose(panels[0][:, 2].min(), 0.0205)
    np.testing.assert_array_equal(panels[1], original[1])
    a = np.deg2rad(1.0)
    relative = [0.0, 0.0, -0.002, np.sin(a / 2), 0.0, 0.0, np.cos(a / 2)]
    z = panel_clearance(panels, relative)
    expected = [
        0.35 * np.sin(a) + 0.0205 * np.cos(a) - 0.002,
        -0.35 * np.sin(a) + 0.005 * np.cos(a) - 0.002,
    ]
    np.testing.assert_allclose(z, expected, atol=1e-8)
