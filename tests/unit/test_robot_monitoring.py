from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from radcounter.core.robot_monitoring import (
    action_route_points,
    action_target_point,
    activity_estimate_text,
    archived_observations,
    chassis_sight_points,
    count_decision_text,
    count_result_text,
    fit_overview_camera,
    frame_navigation,
    load_in_profile,
    observed_counter_text,
    operator_focal_limit,
    padded_square_bounds,
    photon_model_text,
    progress_from_remaining,
    project_minimap_point,
    robots_for_selection,
    select_visible_camera,
    target_name,
    travel_camera_pose,
    travel_view_recovered,
    upcoming_route,
    viewport_route,
    work_camera_pose,
)
from radcounter.core.system_profiles import resolve_system_selection


def test_photon_label_shows_only_common_public_settings():
    model = SimpleNamespace(model_name="multiple_scatter", histories=4096)
    config = SimpleNamespace(
        buildup_model=model,
        detectors={"meter": SimpleNamespace(energy_bin_edges_keV=[100, 2000])},
        isotopes={"Co-60": ()},
    )
    label = photon_model_text(config)
    assert "Co-60" in label and "100 keV" in label and "4,096" in label
    config.detectors["second"] = SimpleNamespace(energy_bin_edges_keV=[70, 2000])
    config.isotopes["Cs-137"] = ()
    label = photon_model_text(config)
    assert "keV" not in label and "Co-60" not in label and "Cs-137" not in label


def test_work_path_uses_actual_wrist_heights_and_clears_completed_strokes():
    path = ((1, 0, 0.8), (1, 0.6, 0.8), (1, 0.6, 0.9), (1, 0, 0.9))
    for view in ("overview", "work", "free"):
        assert viewport_route(None, path, view, "approaching", 0.0) == path
        assert viewport_route(None, path, view, "decontaminating", 0.5) == path[1:]
        assert not viewport_route(None, path, view, "decontaminating", 1.0)
        for phase in ("retreating", "complete", "failed", "partial"):
            assert not viewport_route(None, path, view, phase, 0.2)
    ground = ((0.0, 0, 0), (1.0, 0, 0))
    assert viewport_route(None, ground, "overview", "navigating", 0.0) == (
        (0.0, 0, 0.18),
        (1.0, 0, 0.18),
    )


def test_activity_label_reads_only_public_estimates_and_uses_correct_basis_order():
    truth = {"surface_activity_bq": 17e6, "waste_activity_bq": 3e6}
    assert not activity_estimate_text(truth)
    fit = dict(
        **truth,
        basis_ids=["/World/DecontaminationWaste", "/World/DeconWorkSurface"],
        source_strength_bq=[12.43e6, 8e6],
        activity_standard_deviation_bq=[0.44e6, 0.35e6],
    )
    text = activity_estimate_text(fit)
    assert "Wall  8.00 ± 0.35" in text and "Wipes  12.43 ± 0.44" in text
    assert "±" not in activity_estimate_text(dict(fit, activity_standard_deviation_bq=None))
    assert not activity_estimate_text(dict(fit, source_strength_bq=[1]))
    assert not activity_estimate_text(dict(fit, source_strength_bq=[1, np.nan]))
    expanded = {
        "basis_ids": [*fit["basis_ids"], "/Candidates/LoadingBay"],
        "source_strength_bq": [*fit["source_strength_bq"], 50100000.0],
        "max_abs_pearson_residual": 1.73,
    }
    assert "Bay  50.10" in activity_estimate_text(expanded)
    assert "Max |Pearson residual| 1.7" in activity_estimate_text(expanded)
    expanded["basis_ids"][-1] = "/Candidates/SampleCase"
    expanded.update(fit_precision="local_poisson", max_abs_fit_correlation=0.98)
    text = activity_estimate_text(expanded)
    assert "Case  50.10" in text and "Linked estimates" in text
    combined = activity_estimate_text(dict(expanded, fit_windows=4))
    assert "4 windows" in combined and "Last peak 1.7" in combined
    expanded.update(fit_precision="unresolved", activity_standard_deviation_bq=None)
    assert "cannot be separated" in activity_estimate_text(expanded)
    assert "50.10" not in activity_estimate_text(expanded)


def test_close_up_route_keeps_corners_and_omits_past_legs():
    route = ((0, 0, 0), (2, 0, 0), (2, 0, 0), (2, 7, 0))
    assert upcoming_route((1, 0, 0), route) == ((1.75, 0, 0), (2, 0, 0), (2, 3.75, 0))
    assert upcoming_route((2, 6.9, 0), route) == ()
    assert upcoming_route((-3, 0, 0), route) == ()
    assert upcoming_route((0, 0, 0), route[1:3]) == ()


def test_target_name_separates_public_equipment_from_fixture_ids():
    path = "/World/HiddenContaminatedDrum"
    assert target_name(path) == "Drum"
    assert target_name(path, "Sample carrier") == "Sample carrier"
    assert target_name("/World/DeconWorkSurface", "Cs-137 source") == "Wall treatment area"
    assert target_name("/World/StationB") == "StationB"


def test_monitor_lists_reference_and_decommissioning_robots() -> None:
    reference = robots_for_selection(resolve_system_selection(profile_id="fukushima-packbot"))
    assert [(robot.robot_id, robot.display_name, robot.prim_path) for robot in reference] == [
        ("packbot", "PackBot", "/World/Robots/PackBot"),
        ("elios3", "Elios 3", "/World/Robots/Elios3"),
    ]
    decommissioning = robots_for_selection(resolve_system_selection(profile_id="vertical-slice"))
    assert [robot.robot_id for robot in decommissioning] == ["countermeasure", "measurement"]
    assert [robot.pose_prim_path for robot in decommissioning] == [
        "/World/CountermeasureRobot/base_link",
        "/World/MeasurementRobot/chassis_link",
    ]
    assert len({robot.color_rgba for robot in reference}) == 2


def test_monitor_combines_planner_routes_and_target() -> None:
    action = SimpleNamespace(
        parameters={
            "pickup_base_route_m": [[0.0, 0.0, 0.0], [1.0, 2.0, 0.0]],
            "placement_base_route_m": [[1.0, 2.0, 0.0], [3.0, 4.0, 0.0]],
        },
        target_pose_world=np.asarray(
            [
                [1.0, 0.0, 0.0, 4.0],
                [0.0, 1.0, 0.0, 5.0],
                [0.0, 0.0, 1.0, 6.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
    )
    assert action_route_points(action) == (
        (0.0, 0.0, 0.0),
        (1.0, 2.0, 0.0),
        (3.0, 4.0, 0.0),
    )
    assert action_target_point(action) == (4.0, 5.0, 6.0)


def test_minimap_projection_uses_padded_square_and_inverts_world_y() -> None:
    lower, upper = padded_square_bounds((-2.0, -1.0), (2.0, 1.0), padding_fraction=0.0)
    assert lower == (-2.0, -2.0)
    assert upper == (2.0, 2.0)
    assert project_minimap_point((0.0, 0.0, 0.0), lower, upper) == pytest.approx((0.0, 0.0, 0.0))
    assert project_minimap_point((2.0, 2.0, 0.0), lower, upper) == pytest.approx((0.9, -0.9, 0.0))


def test_progress_from_remaining_is_bounded() -> None:
    assert progress_from_remaining(7.5, 10.0) == pytest.approx(0.25)
    assert progress_from_remaining(-1.0, 10.0) == 1.0
    assert progress_from_remaining(12.0, 10.0) == 0.0


@pytest.mark.parametrize("aspect", [0.6, 1.0, 16 / 9, 2.8])
def test_overview_fits_all_facility_corners_at_any_viewport_aspect(aspect):
    lower, upper = np.asarray((-5, -4, 0)), np.asarray((16, 7, 4))
    eye, target = fit_overview_camera(lower, upper, horizontal_fov_rad=0.82, aspect_ratio=aspect)
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.asarray((1, 0, 0))
    upward = np.cross(right, forward)
    corners = np.asarray(np.meshgrid(*zip(lower, upper, strict=True), indexing="ij"))
    relative = corners.reshape(3, -1).T - eye
    depth = relative @ forward
    assert np.all(depth > 0)
    assert np.max(np.abs(relative @ right) / depth) < np.tan(0.82 / 2)
    assert np.max(np.abs(relative @ upward) / depth) < np.tan(0.82 / 2) / aspect


def test_operator_camera_avoids_wall_from_the_side():
    def visible(origin, target):
        # A wall at x=-1, height 3 m, blocks the original trailing camera.
        if origin[0] < -1 < target[0]:
            fraction = (-1 - origin[0]) / (target[0] - origin[0])
            return bool(origin[2] + fraction * (target[2] - origin[2]) > 3)
        return True

    focus = np.asarray([[0.0, 0.0, 0.6]])
    eye, target, index, clear = select_visible_camera((-3, 0, 2), focus[0], focus, visible)
    assert clear and index > 0 and eye[2] <= 2.1
    assert visible(eye, focus[0])
    np.testing.assert_array_equal(target, focus[0])
    _, _, retained, _ = select_visible_camera(
        (0, 0, 2), focus[0], focus, visible, minimum_viewpoint=index
    )
    assert retained == index


def test_preferred_view_needs_sustained_clear_travel_through_a_door():
    origin = None
    for x in np.linspace(10.23, 10.01, 50):
        origin, recovered = travel_view_recovered(origin, (x, -1.1, 0), True)
        assert not recovered
    origin, recovered = travel_view_recovered(origin, (10, -1.11, 0), False)
    assert origin is None and not recovered
    origin, recovered = travel_view_recovered(origin, (9.7, -1.11, 0), True)
    assert not recovered
    _, recovered = travel_view_recovered(origin, (9.7, -1.48, 0), True)
    assert recovered


def test_blocked_view_switches_to_the_nearest_clear_side():
    focus = np.array([[0, 0, 0.6]])
    a = (-3, 0, 2)

    def visible(origin, _):
        return bool(abs(origin[1]) > 1.0)

    eye, _, _, clear = select_visible_camera(
        a, focus[0], focus, visible, previous_eye=np.array([-1.8, 2.6, 2.0]),
    )
    assert clear and eye[1] > 2
    # An obstructed view must be dropped even when it was just selected.
    eye, _, _, clear = select_visible_camera(
        a, focus[0], focus, lambda p, _: bool(p[1] < -1),
        minimum_viewpoint=2, previous_eye=eye,
    )
    assert clear and eye[1] < -1


def test_travel_camera_looks_along_a_lateral_route_and_opens_up_at_a_bend():
    position = np.zeros(3)
    chassis_heading = np.array((1.0, 0.0, 0.0))
    target = (0.0, 3.0, 0.0)
    straight_eye, straight_aim = travel_camera_pose(position, chassis_heading, target, ())
    bend_eye, bend_aim = travel_camera_pose(
        position, chassis_heading, target, (tuple(position), target, (4.0, 3.0, 0.0))
    )

    assert straight_eye[1] < 0.0 < straight_aim[1]
    assert abs(straight_eye[2] - straight_aim[2]) < np.linalg.norm(straight_eye[:2])
    assert np.linalg.norm(bend_eye) > np.linalg.norm(straight_eye)
    assert bend_aim[0] > straight_aim[0]


@pytest.mark.parametrize("aspect", [4 / 3, 16 / 9, 2.3])
def test_operator_camera_fits_wheels_and_arm_even_at_wide_aspect(aspect):
    lower, upper = (-0.56, -0.49, -0.01), (0.68, 0.48, 1.64)
    eye, aim = travel_camera_pose((0, 0, 0), (1, 0, 0), (5, 0, 0), ())
    focal = operator_focal_limit(eye, aim, lower, upper, aperture_mm=20.955, aspect_ratio=aspect)
    f = aim - eye
    f /= np.linalg.norm(f)
    side = np.cross(f, [0, 0, 1])
    side /= np.linalg.norm(side)
    up = np.cross(side, f)
    corners = np.array(np.meshgrid(*zip(lower, upper, strict=True))).reshape(3, -1).T - eye
    vertical = 2 * focal * aspect * (corners @ up) / (20.955 * (corners @ f))
    assert vertical.min() >= -0.82001 and vertical.max() <= 0.64001
    if aspect >= 16 / 9:
        assert focal < 24
    assert (
        operator_focal_limit(
            (0, 0, 0), (1, 0, 0), lower, upper, aperture_mm=20.955, aspect_ratio=aspect
        )
        is None
    )


def test_camera_rejects_view_with_clear_center_and_occluded_wheels():
    pose = (-3, 0, 1.5)
    focus = chassis_sight_points((0, 0, 0), (1, 0, 0), (-0.5, -0.4, 0), (0.5, 0.4, 1.5))
    assert max(abs(p[0]) for p in focus) > 0.46
    assert max(abs(p[1]) for p in focus) > 0.37
    assert max(p[2] for p in focus[1:]) < 0.18

    def visible(eye, point):
        return bool(eye[0] > -2.5 or point[1] <= 0.1)

    assert visible(pose, focus[0])
    assert not all(visible(pose, p) for p in focus)
    eye, _, index, clear = select_visible_camera(pose, focus[0], focus, visible)
    assert clear and index != 0 and all(visible(eye, p) for p in focus)


def test_perspective_guidance_keeps_the_first_visible_leg_inside_the_image():
    # A shifted camera looking down -Z with an image half-height of 0.5 at z=-2.
    view = np.eye(4)
    view[3, 0] = -1
    a, b, c = (1, 0, -2), (1, -1, -2), (1.25, 0, -2)
    segment, target = frame_navigation((a, b, c), b, view, 0.5, 2)
    assert target is None
    np.testing.assert_allclose(segment, [a, (1, -0.5, -2)])
    # Both original endpoints outside, including one behind the camera.
    segment, target = frame_navigation(((1, 0, 1), (5, 0, -2)), a, view, 0.5, 2)
    assert not segment and target == a
    segment, target = frame_navigation(((-1, 0, -2), (3, 0, -2)), (1, 0.45, -2), view, 0.5, 2)
    np.testing.assert_allclose(segment, [(0, 0, -2), (2, 0, -2)])
    assert target is None  # label anchor above the frame
    assert frame_navigation((a, c), c, view, 0.5, 2) == ((a, c), c)


def test_carry_camera_separates_payload_but_preserves_the_only_clear_view():
    base = np.array([3.9, 1.8, 0.60])
    load = base + [0.97, 0.05, 0.20]
    rear = base + [-2.8, -0.08, 0.95]

    def prefer(origin):
        return load_in_profile(origin, base, load)

    assert not prefer(rear)
    clear, _, index, ok = select_visible_camera(
        rear, base, (base, load), lambda *_: True, prefer=prefer,
    )
    assert ok and index and prefer(clear)
    eye, _, index, ok = select_visible_camera(
        rear, base, (base, load), lambda origin, _: bool(np.array_equal(origin, rear)),
        minimum_viewpoint=index, prefer=prefer,
    )
    assert ok and index == 0 and np.array_equal(eye, rear)
    path = ((3.9, 1.8, 0.04), (4.13, 0.27, 0.04))
    for phase in ("loaded_forward", "loaded_hold_heading"):
        assert viewport_route(base, path, "follow", phase, 0) == viewport_route(
            base, path, "follow", "navigating", 0
        )
        assert viewport_route(base, path, "follow", phase, 0)


def test_counter_strip_uses_same_complete_public_window_and_keeps_zero_counts():
    base = {
        "duration_s": 2.0,
        "completed_sim_s": 20.0,
        "expected_counts_by_component": {"truth": 97531},
    }
    rows = [
        dict(base, detector_path="/World/DetectorStations/Protected", counts=12),
        dict(base, detector_path="/World/DetectorStations/NorthWest", counts=0),
        dict(
            base, detector_id="/World/DetectorStations/RemoteDeconRoom", counts_per_bin=[1, 8, 2, 4]
        ),
        dict(base, detector_path="old", counts=3456, completed_sim_s=17.0),
        dict(base, detector_path="unfinished", counts=6789, completed_sim_s=21.0, complete=False),
    ]
    text = observed_counter_text(rows)
    assert "20.0 s" in text and "7.50 cps" in text and "0 counts" in text
    assert text.index("Work area R") < text.index("Storage W")
    assert text.index("Storage W") < text.index("Protected P")
    assert "12 counts     6.00 cps" in text
    assert all(word not in text for word in ("97531", "3,456", "6,789", "truth", "unfinished"))
    assert not observed_counter_text([rows[-1]])


def test_counter_details_follow_verification_and_discard_previous_station_values():
    rows = [
        dict(detector_path="/World/RemoteDeconRoom", duration_s=2, completed_sim_s=3, counts=66),
        dict(detector_path="/World/RemoteDeconRoom", duration_s=2, completed_sim_s=5, counts=18),
        dict(detector_path="/World/NorthWest", duration_s=2, completed_sim_s=5, counts=367),
        dict(detector_path="/World/Extra", duration_s=2, completed_sim_s=5, counts=0),
        dict(detector_path="/World/X", duration_s=2, completed_sim_s=7, counts=5, complete=False),
    ]
    brief = observed_counter_text(rows)
    full = observed_counter_text(rows, all_detectors=True)
    for text in (brief, full):
        assert "t = 5.0 s" in text and "18 counts" in text and "183.50 cps" in text
        assert "66 counts" not in text and "5 counts" not in text
    assert "Extra" not in brief and "Extra     0 counts" in full
    live = rows[1:4]
    partial = [dict(rows[1], completed_sim_s=8)]
    assert archived_observations(dict(measurement=live, verification=partial)) == live
    snapshots = [dict(r, completed_sim_s=None) for r in live]
    verified = [dict(r, counts=0) for r in snapshots]
    assert archived_observations(dict(measurement=snapshots, verification=verified)) == verified
    assert archived_observations(dict(measurement=live, verification=verified)) == live


def test_decision_label_keeps_the_ratio_and_planned_position_separate_from_truth():
    decision = dict(
        slot=2, selected_operation="shield", observed_total_rate_ratio=0.42,
        latest_counts=210, initial_counts=500, remaining_total_rate_threshold=0.8,
        shield_focus="/World/DecontaminationWaste", planned_shield_xy_m=[-1.558, 0.911],
        measured_shield_xy_m=[-1.4,0.8],
    )
    text = count_decision_text(decision)
    assert "ratio 0.420" in text
    assert "Protect P from recovered wipes" in text and "(-1.56, 0.91)" in text
    assert "-1.40" not in text
    decision["shield_focus"] = "/World/Hidden"
    assert "Hidden" not in count_decision_text(decision)
    assert "planned" not in count_decision_text(decision)
    decision.update(policy_id="count_feedback", slot=3, selected_operation="decontaminate")
    assert "Shield already placed" in count_decision_text(decision)
    decision.update(slot=2)
    assert "Shield already placed" not in count_decision_text(decision)


def test_final_count_panel_keeps_protection_and_storage_beside_the_work_target():
    def window(values, end):
        return [
            dict(
                detector_path="/World/DetectorStations/" + name,
                duration_s=20.0, started_sim_s=end - 20, completed_sim_s=end,
                counts=count, expected_rate_cps=97531.0,
            )
            for name, count in zip(
                ("RemoteDeconRoom", "NorthWest", "Protected"), values, strict=True
            )
        ]

    before = window([717, 44, 39], 20)
    after = window([138, 909, 67], 492)[::-1]
    text = count_result_text(before, after, 0.8)
    assert "Observed R ratio 0.192 · target 0.80 met" in text
    assert "joint 95% limits (counting only)" in text
    assert "717 to 138 counts    0.19  [0.13, 0.27]" in text
    assert "W    44 to 909 counts    20.66  [12.85, 34.82]" in text
    assert "P    39 to 67 counts    1.72  [0.80, 3.75]" in text
    assert "97531" not in text
    before[0]["counts"] = 0
    assert "zero baseline" in count_result_text(before, after, 0.8)
    after[0]["complete"] = False
    assert "no matching complete windows" in count_result_text(before, after, 0.8)


def test_final_count_panel_compares_rates_at_different_exposures():
    def measurement(n, t):
        path = "/World/DetectorStations/RemoteDeconRoom"
        return [dict(detector_path=path, counts=n, duration_s=t)]

    # Halving a count by shortening the acquisition does not meet the target.
    text = count_result_text(measurement(100, 20), measurement(50, 10), 0.8)
    assert "Observed R ratio 1.000 · target 0.80 missed" in text
    assert "W    " not in text and "P    " not in text
    final = count_result_text(measurement(100, 20), measurement(0, 20), 0.8)
    assert "0.00  [0.00, " in final
    exact = count_result_text(measurement(28, 20), measurement(21, 20), 0.75)
    assert "target 0.75 met" in exact
    stricter = count_result_text(measurement(28, 20), measurement(21, 20), 0.749)
    assert "target 0.749 missed" in stricter
    near = count_result_text(measurement(1001, 20), measurement(751, 20), 0.75)
    assert "0.75025 · target 0.75 missed" in near
    before = count_result_text(measurement(999, 20), measurement(749, 20), 0.75)
    assert "0.74975 · target 0.75 met" in before


def test_work_camera_keeps_the_wall_and_vehicle_in_an_oblique_view():
    eye, aim = work_camera_pose((0, 0, 0), (1, 0, 0), (0.75, 0, 1.15))
    assert eye[0] < 0.0 < aim[0] < 0.75
    assert abs(eye[1]) > 1.0
    assert eye[2] - aim[2] < abs(eye[1])


def test_operator_camera_uses_a_close_view_under_a_ceiling_and_recovers():
    preferred = np.asarray((-3.0, 0.0, 2.0))
    focus = np.asarray(((0.0, 0.0, 0.55),))

    def inside_corridor(origin, _target):
        return bool(origin[2] < 0.95 and abs(origin[0]) <= 1.0 and abs(origin[1]) <= 1.0)

    close, _, latched, clear = select_visible_camera(preferred, focus[0], focus, inside_corridor)
    assert clear and latched > 3 and close[2] < 0.95
    _, _, retained, clear = select_visible_camera(
        preferred, focus[0], focus, inside_corridor, minimum_viewpoint=latched
    )
    assert clear and retained == latched
    recovered, _, index, clear = select_visible_camera(
        preferred,
        focus[0],
        focus,
        lambda origin, _target: bool(np.array_equal(origin, preferred)),
        minimum_viewpoint=latched,
    )
    assert clear and index == 0
    np.testing.assert_array_equal(recovered, preferred)


def test_isaac_monitor_declares_all_operator_views_and_single_viewport_policy() -> None:
    root = Path(__file__).resolve().parents[2]
    monitor = (
        root / "source/extensions/radcounter.isaac/radcounter/isaac/ui/robot_monitor.py"
    ).read_text(encoding="utf-8")
    dashboard = (
        root / "source/extensions/radcounter.isaac/radcounter/isaac/ui/dashboard.py"
    ).read_text(encoding="utf-8")

    assert "ACTIVE ROBOT" in monitor
    assert "BUILDING OVERVIEW" in monitor
    assert 'self._activate_camera("follow")' in monitor
    assert 'self._activate_camera("onboard")' in monitor
    assert 'self._activate_camera("work")' in monitor
    assert 'phase in {"approaching", "decontaminating"}' in monitor
    assert "and not self._work_view_triggered" in monitor
    assert '"single_rendered_viewport": True' in monitor
    assert "MONITOR_UPDATE_HZ = 12.0" in (root / "radcounter/core/robot_monitoring.py").read_text(
        encoding="utf-8"
    )
    assert '"Follow"' in dashboard
    assert "self._robot_monitor.follow_robot" in dashboard
    assert '"Onboard"' in dashboard
    assert "self._robot_monitor.onboard_robot" in dashboard
    assert "update_countermeasure_progress" in dashboard
    assert "with ui.ScrollingFrame(" in dashboard
    runner = (root / "scripts/run_gui_validation.py").read_text(encoding="utf-8")
    assert '"--robot-monitor-smoke-test"' in runner
    assert "def _exercise_robot_monitor" in runner
    assert 'manual_cancel["camera_mode"] != "free"' in runner
    assert "do not inject an unselected" in runner


def test_close_up_beacons_do_not_draw_a_box_across_the_moving_arm():
    from radcounter.core.robot_monitoring import scene_beacons

    snapshots = ({"robot_id": "treatment"}, {"robot_id": "survey"})
    for mode in ("overview", "free"):
        assert scene_beacons(snapshots, "treatment", mode) == snapshots
    for mode in ("follow", "work", "onboard"):
        assert scene_beacons(snapshots, "treatment", mode) == (snapshots[1],)
        assert scene_beacons(snapshots, None, mode) == snapshots
    assert len(snapshots) == 2


def test_close_camera_checks_projection_as_well_as_visibility():
    # A ray from inside the combined robot/load envelope would be clear,
    # although such a view cannot contain the raised plate or base.
    focus = np.array([[0.0, 0.0, 0.6], [0.99, 0.0, 0.46]])
    lower, upper = (-0.5, -0.45, 0.0), (1.1, 0.45, 1.85)

    def framed(eye, aim):
        limit = operator_focal_limit(
            eye, aim, lower, upper, aperture_mm=20.955, aspect_ratio=16 / 9
        )
        return limit is not None and limit >= 6.0

    eye, aim, index, ok = select_visible_camera(
        (0.85, 0.0, 0.58), focus[0], focus, lambda *_: True, framed=framed
    )
    assert ok and index and framed(eye, aim)
    assert eye[2] > 1.0
    _, _, _, ok = select_visible_camera(eye, aim, focus, lambda *_: True, framed=lambda *_: False)
    assert not ok
