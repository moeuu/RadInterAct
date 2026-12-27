"""Geometric and counting invariants for the three-site comparison."""

import sys
from pathlib import Path

import numpy as np
import pytest

import radcounter

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "validation/isonees"))
extension = str(root / "source/extensions/radcounter.isaac/radcounter")
if extension not in radcounter.__path__:
    radcounter.__path__.append(extension)
from multisite_layout import MONITORS, PILOT, SEEDS, layout, rotation  # noqa: E402
from multisite_state import contact_check, point_in_footprint, screen_error  # noqa: E402


def test_monitor_coordinates_precede_execution():
    assert len({PILOT, *sum(SEEDS.values(), ())}) == 13
    for code in SEEDS:
        site = layout(code)
        w = np.r_[site.receiver[:2], .425]
        probes = site.xyz
        assert probes.shape == (len(site.monitors), 3)
        delta = probes[:, None] - probes[None, :]
        assert np.min(np.linalg.norm(delta, axis=2) + np.eye(len(probes))) > 0.076
        screen = (w + (probes[5:10] - w) / 1.7 - site.target) @ rotation(site.sheet_yaw)
        np.testing.assert_allclose(screen[:, 0], 0, atol=1e-12)
        np.testing.assert_allclose(screen[:, 1], [-0.33, -0.22, 0, 0.22, 0.33])
        np.testing.assert_allclose(screen[:, 2], 0.55)
        if code in ("B", "C"):
            assert site.protected != layout(code, True).protected


def test_remote_pickup_preserves_primary_probes_and_separates_streams():
    from multisite_layout import transport_group

    full = layout("F")
    assert full.monitors == MONITORS + ("S", "T")
    np.testing.assert_array_equal(full.xyz[:10], layout("A").xyz)
    assert 17 < full.rack[0] < 22 and 5 < full.rack[1] < 10
    slots = [
        transport_group(code, seed, seed == PILOT)
        for code, seeds in SEEDS.items()
        for seed in (*seeds, PILOT)
    ]
    assert sorted(slots) == list(range(16))


def test_each_room_requires_a_visit_and_a_lifted_load_for_the_carry_record():
    from multisite_state import room_use

    p = np.zeros((8, 20))
    p[:, 4:6] = [(20, 8), (19, 8), (16, 8), (11, 8), (11, 4), (11, 1), (3, 0), (1, 0)]
    p[:, 7:9] = p[:, 4:6]
    obs = np.zeros((5, 21, 40))
    obs[:, :, 1:3] = (10, 6.3)
    # One sample outside the room means the entire window was not stationary there.
    obs[0, 0, 1:3] = (11.2, 4.2)
    result = room_use(p, obs)
    assert result["chassis_rooms"] == 4
    assert result["screen_route"] == ""
    assert result["survey_windows_in_service"] == 4
    p[1:-1, 9] = 0.2
    result = room_use(p, obs)
    assert result["screen_route"] == "4>3>2>1"
    assert result["loaded_m"] > 0


def test_loaded_path_rechecks_each_heading_and_stops_if_the_door_is_blocked():
    from dataclasses import dataclass

    from multisite_mission import carry_from_staging

    @dataclass
    class Report:
        success: bool
        steps: int = 1
        message: str = "check"
        phases: tuple = ()
        loaded_legs: tuple = ()

    checked = []

    def execute(points, yaw):
        checked.append((points, yaw))
        return Report(success=len(checked) < 3)

    result = carry_from_staging(execute, (-0.46, 0.94, 0), 0, lambda *_: None)
    assert not result.success and result.steps == len(checked) == 3
    np.testing.assert_allclose([yaw for _, yaw in checked], [np.pi, -np.pi / 2, np.pi])


def test_protected_apertures_straddle_pipe_and_clear_doorway_edge():
    pipe = layout("B")
    w, p = np.array(pipe.receiver)[:2], np.array(pipe.protected)[:2]
    line = p - w
    riser = np.array([-17.90, 3.31]) - w
    along = line @ riser / (line @ line)
    distance = np.linalg.norm(riser - along * line)
    assert 0 < along < 1
    assert distance - 0.038 * along < 0.125 < distance + 0.038 * along
    tank = layout("C")
    x, y, _ = tank.receiver
    px, py, _ = tank.protected
    for y_plane in (2.05 - 0.12, 2.05 + 0.12):
        for edge_x in (px - 0.038, px + 0.038):
            for edge_y in (py - 0.038, py + 0.038):
                x_plane = x + (edge_x - x) * (y_plane - y) / (edge_y - y)
                assert -20 < x_plane < -15.8


def test_curved_surface_support_uses_hit_depth():
    tri = np.array([[-0.002, -0.002, 0.004], [0.003, -0.002, 0.005], [0, 0.003, 0.007]])
    test = np.array([tri, tri + [0, 0, 0.002], tri + [0.12, 0, 0]])
    np.testing.assert_array_equal(point_in_footprint(test, 17), [True, False, False])


def test_shield_exports_resolved_rotation_and_local_center():
    row = "oriented_lead 3 2.0002 0.55 0.0002 0.22 0.35 0 1 0 -1 0 0 0 0 1"
    q = np.sqrt(0.5)
    pose = np.array([3, 2, 0, q, 0, 0, q])
    assert screen_error(pose, row) < 1e-12
    assert screen_error(pose, row.replace("2.0002", "2")) == pytest.approx(0.0002)


def test_handle_control_retains_the_tie_and_rejects_an_ambiguous_box():
    from multisite_reference import without_handle

    handle = "oriented_steel 0.36 0.94 0.59 0.137 0.015 0.002 1 0 0 0 1 0 0 0 1\n"
    tie = handle.replace("0.137 0.015 0.002", "0.003 0.208 0.0025")
    assert without_handle(tie + handle + "probe 1 1 1\n") == tie + "probe 1 1 1\n"
    for geometry in (tie, handle + handle):
        with pytest.raises(ValueError, match="exactly one"):
            without_handle(geometry)


def test_repeated_ray_hits_cannot_accelerate_removal():
    tri = np.array([[[-0.005, -0.005, 0], [0.005, -0.005, 0], [0, 0.005, 0]]])
    a = np.zeros((25, 13))
    a[:, 0], a[:, 5], a[:, 9:11], a[:, 12] = np.arange(25), 1, 18, 1
    a[12:, 0] += 600
    data = dict(
        contacts=a,
        triangles=tri,
        hits=np.zeros(25, int),
        initial=np.array([1.0]),
        residual=np.array([[1.0], [np.exp(-0.9 / 60)]]),
        stamp=[20, 625],
        efficiency=np.array([1.0]),
    )
    info = dict(kappa=0.9, minimum_dwell=0.4, rays=17)
    assert contact_check(data, info)["residual_l1_bq"] < 1e-12
    a[0, 12] = 2
    data["hits"] = np.zeros(26, int)
    with pytest.raises(ValueError, match="duplicate credit"):
        contact_check(data, info)


def test_pad_positions_are_integrated_after_dead_time_once_each():
    from multisite_analysis import BATCHES, rate, reference_rates

    shape = (BATCHES, 1, 21, len(MONITORS), 4)
    points = np.zeros(shape)
    points[:, :, (0, -1), :, 0] = 1.0e5
    source = np.zeros((BATCHES, 1, 2, len(MONITORS), 4))
    source[:, :, 0, :, 0] = 5000
    source[:, :, 1, :, 0] = 20
    data = dict(scores=source, pad=points, labels=["held"], paths=["/X/RetainedActivity", "wall"])
    estimate, batch = reference_rates(data)
    expected = (19 * rate(20) + rate(100020)) / 20
    np.testing.assert_allclose(estimate, expected)
    np.testing.assert_allclose(batch, expected)
    assert not np.isclose(expected, rate(5020))
    assert source[0, 0, 0, 0, 0] == 5000


def test_matched_initial_conditions_keep_equal_weight_after_a_failed_branch():
    import pandas as pd
    from multisite_analysis import balanced

    values = pd.DataFrame(
        dict(
            seed=[10, 10, 10, 20],
            branch=["nominal", "release", "contact", "nominal"],
            error=[1, 2, 3, 0],
        )
    )
    assert balanced(values, ["error"])["error"] == 1


def test_pairing_compares_all_samples_before_the_intervention():
    from multisite_analysis import compare_pair

    keys = ("sources", "plate", "residual", "geometry", "live", "station")
    trial = {name: np.zeros(5) for name in keys}
    trial["readings"] = np.zeros((105, 4))
    other = {name: rows.copy() for name, rows in trial.items()}
    # A difference in the fourth window is an outcome of placement.
    other["readings"][63, 1] = 2
    assert compare_pair(trial, other, 3)
    other["readings"][62, 1] = 2
    assert not compare_pair(trial, other, 3)
    assert compare_pair(trial, other, 1)
    other["readings"][20, 1] = 2
    assert not compare_pair(trial, other, 1)


def test_sight_line_avoids_wall_without_altering_target():
    from service_view import clear_offset
    eye = np.array([1., 2., 1.])
    target = np.zeros(3)
    box = np.array([[[.25,.25,-1],[3.,3.,2.]]])
    np.testing.assert_array_equal(clear_offset(target,eye,box),[-1.,2.,1.])
    np.testing.assert_array_equal(target,np.zeros(3))


def test_window_motion_uses_rotated_corners_and_handles_quaternion_sign():
    from multisite_reference import screen_motion_m
    poses = np.tile(np.array([2.,1.,0.,1.,0.,0.,0.]),(21,1))
    poses[1::2,3:] *= -1
    assert screen_motion_m(poses) < 1e-10
    poses[5,-1] += .01
    assert screen_motion_m(poses) > .003


def test_pooled_inventory_uses_two_responses_and_applies_dead_time_last():
    from multisite_analysis import pooled_change, rate
    # The 2 Bq first load contributes 4 and 8 cps. The second load has 1 Bq.
    signals = np.array([[4., 8.], [7., 1.], [2., 1.]])
    expected = rate(np.array([8.,13.])) - rate(np.array([13.,10.]))
    np.testing.assert_allclose(pooled_change(signals, 0, 1, [2.,1.]), expected)
    np.testing.assert_allclose(pooled_change(np.stack([signals]*2), 0, 1, [2.,1.]),
                               np.stack([expected]*2))


def test_displacement_uses_physical_frame_vertices():
    from multisite_reference import screen_motion_m

    # A small rotation about y moves the upper sheet edge furthest.
    # The handle extends further in x but ends below the top of the frame.
    theta = 1.1e-5
    poses = np.tile([0., 0., 0., 1., 0., 0., 0.], (21, 1))
    poses[1, [3,5]] = np.cos(theta/2), np.sin(theta/2)
    radius = np.hypot(.9, .006)
    np.testing.assert_allclose(screen_motion_m(poses), 2*radius*np.sin(theta/2), rtol=1e-8)
    poses[1, 0] = .00003
    assert screen_motion_m(poses) > 1e-5
