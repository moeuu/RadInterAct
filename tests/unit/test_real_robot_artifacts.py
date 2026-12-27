import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import radcounter

ROOT = Path(__file__).resolve().parents[2]
EXTENSION = ROOT / "source/extensions/radcounter.isaac"
if str(EXTENSION) not in sys.path:
    sys.path.insert(0, str(EXTENSION))
extension_namespace = str(EXTENSION / "radcounter")
if extension_namespace not in radcounter.__path__:
    radcounter.__path__.append(extension_namespace)


def test_loaded_wipe_speed_controls_preserve_the_contact_and_approach_limits():
    from radcounter.isaac.robot.real_robots import _wipe_steps

    assert _wipe_steps(0.05, 0.20, 0.10) == 30
    assert _wipe_steps(0.05, 0.09, 0.045) == 67
    assert _wipe_steps(0.05, 0.32, 0.16) == 24
    assert _wipe_steps(0.05, 0.035, 0.16) == 161
    assert _wipe_steps(0.05, 0.2, None) == 75
    for invalid in (0, -0.1, float("nan")):
        with pytest.raises(ValueError):
            _wipe_steps(0.05, 0.20, invalid)


def test_real_robot_assets_and_motion_gate_are_declared() -> None:
    root = Path(__file__).resolve().parents[2]
    module = root / "source/extensions/radcounter.isaac/radcounter/isaac/robot/real_robots.py"
    runner = root / "scripts/run_real_robot_validation.py"
    gate = root / "tests/isaac/real_robot_gate.py"
    object_gate = root / "tests/isaac/articulated_object_gate.py"
    assert module.is_file()
    assert runner.is_file()
    assert gate.is_file()
    assert object_gate.is_file()
    source = module.read_text(encoding="utf-8")
    assert "RidgebackFranka/ridgeback_franka.usd" in source
    assert "NVIDIA/NovaCarter/nova_carter.usd" in source
    assert "ArticulationAction" in source
    assert "ContactDrivenDecontaminator" not in source
    assert "FixedJoint.Define" in source


@pytest.mark.parametrize("pause_step", (None, 300))
def test_ridgeback_waits_for_arrival_and_parks_when_playback_stops(monkeypatch, pause_step) -> None:
    from radcounter.isaac.robot.real_robots import RidgebackFrankaController

    arrival_step = 720
    frame = 0
    parked = []

    def step(_callback, number):
        nonlocal frame
        assert number <= arrival_step
        frame = number

    timeline = SimpleNamespace(is_playing=lambda: pause_step is None or frame < pause_step)
    monkeypatch.setitem(
        sys.modules, "omni.timeline", SimpleNamespace(get_timeline_interface=lambda: timeline)
    )
    robot = SimpleNamespace(
        base_pose=lambda: np.asarray((frame / arrival_step, 0.0, 0.0)),
        robot=SimpleNamespace(
            handles_initialized=True,
            get_linear_velocity=lambda: (0.05 if frame < arrival_step else 0.0, 0.0, 0.0),
            get_angular_velocity=lambda: np.zeros(3),
            get_joint_velocities=lambda: np.zeros(4),
        ),
        controller=SimpleNamespace(switch_dof_control_mode=lambda *_args: None),
        _wheel_indices=np.arange(4),
        _drive_wheels=lambda _velocity: None,
        _step=step,
        _emit_progress=lambda **_event: None,
        stop_base=lambda: parked.append(frame),
    )

    reached = RidgebackFrankaController.move_base(robot, (1.0, 0.0, 0.0))

    assert reached == (pause_step is None)
    assert robot.last_base_motion_steps == (pause_step or arrival_step)
    assert parked == [frame]


def test_wheel_commands_that_produce_no_chassis_progress_brake_the_robot(monkeypatch) -> None:
    from radcounter.isaac.robot.real_robots import RidgebackFrankaController

    timeline = SimpleNamespace(is_playing=lambda: True)
    monkeypatch.setitem(
        sys.modules, "omni.timeline", SimpleNamespace(get_timeline_interface=lambda: timeline)
    )
    events = []
    controller = SimpleNamespace(
        base_pose=lambda: np.zeros(3),
        robot=SimpleNamespace(
            handles_initialized=True,
            get_linear_velocity=lambda: np.zeros(3),
            get_angular_velocity=lambda: np.zeros(3),
            get_joint_velocities=lambda: np.zeros(4),
        ),
        controller=SimpleNamespace(switch_dof_control_mode=lambda *_args: None),
        _wheel_indices=np.arange(4),
        _drive_wheels=lambda _velocity: None,
        _step=lambda *_args: None,
        _emit_progress=lambda **event: events.append(event["phase"]),
        stop_base=lambda: events.append("parked"),
    )
    assert not RidgebackFrankaController.move_base(controller, (1.0, 0.0, 0.0))
    assert events[-2:] == ["navigation_stalled", "parked"]
    assert "1.000 m position error" in controller.last_base_failure_reason


@pytest.mark.parametrize(
    ("keep_heading", "goal_xy", "loaded"),
    ((False, (0.0, 1.25), False), (True, (0.0, 1.25), False), (True, (1.5, 1.25), True)),
)
def test_ridgeback_faces_long_route_and_limits_heading_preserving_motion(
    monkeypatch, keep_heading, goal_xy, loaded
) -> None:
    from radcounter.isaac.robot.mecanum import mecanum_joint_velocities
    from radcounter.isaac.robot.real_robots import (
        RIDGEBACK_LATERAL_SPEED_M_S,
        RidgebackFrankaController,
    )

    timeline = SimpleNamespace(is_playing=lambda: True)
    monkeypatch.setitem(
        sys.modules, "omni.timeline", SimpleNamespace(get_timeline_interface=lambda: timeline)
    )
    pose = np.zeros(3)
    linear = np.zeros(3)
    angular = np.zeros(3)
    body_twist = np.zeros(3)
    moving_commands = []

    def drive(command):
        body_twist[:] = command
        if np.linalg.norm(command[:2]) > 0.10:
            moving_commands.append((pose[2], command.copy()))

    def step(_callback, frame):
        assert frame < 1600
        cosine, sine = math.cos(pose[2]), math.sin(pose[2])
        linear[:2] = np.asarray(((cosine, -sine), (sine, cosine))) @ body_twist[:2]
        angular[2] = body_twist[2]
        pose[:2] += linear[:2] / 60
        pose[2] += angular[2] / 60

    robot = SimpleNamespace(
        base_pose=lambda: pose.copy(),
        robot=SimpleNamespace(
            handles_initialized=True,
            get_linear_velocity=lambda: linear,
            get_angular_velocity=lambda: angular,
            get_joint_velocities=lambda: mecanum_joint_velocities(body_twist),
        ),
        controller=SimpleNamespace(switch_dof_control_mode=lambda *_args: None),
        _wheel_indices=np.arange(4),
        _drive_wheels=drive,
        _step=step,
        _emit_progress=lambda **_event: None,
        _grasped_object_path="/World/Case" if loaded else None,
        stop_base=lambda: None,
    )
    assert RidgebackFrankaController.move_base(
        robot, (*goal_xy, 0.0), tolerance=0.05, keep_heading=keep_heading,
        _loaded_guard=(lambda _pose: None) if loaded else None,
    )
    assert np.linalg.norm(pose[:2] - goal_xy) <= 0.05
    assert abs(pose[2]) <= 0.05
    assert moving_commands
    if keep_heading:
        assert all(abs(yaw) < 0.05 for yaw, _ in moving_commands)
        peak_lateral = max(abs(twist[1]) for _, twist in moving_commands)
        assert peak_lateral <= RIDGEBACK_LATERAL_SPEED_M_S + 1e-12
        for _, twist in moving_commands:
            # Lateral limits may slow the diagonal command and preserve its direction.
            assert twist[0] * goal_xy[1] == pytest.approx(twist[1] * goal_xy[0], abs=1e-6)
    else:
        assert all(abs(yaw - math.pi / 2) < 0.30 for yaw, _ in moving_commands)
        assert max(abs(twist[1]) for _, twist in moving_commands) < 1e-6


def test_mecanum_wheel_commands_preserve_translation_and_rotation() -> None:
    from radcounter.isaac.robot.mecanum import (
        WHEEL_MAX_SPEED_RAD_S,
        WHEEL_RADIUS_M,
        WHEELS,
        mecanum_joint_velocities,
        mecanum_wheel_odometry,
        roller_mount,
    )

    for twist, signs in (
        ((0.5, 0, 0), (1, 1, 1, 1)),
        ((0, 0.5, 0), (-1, 1, 1, -1)),
        ((0, 0, 0.5), (-1, 1, -1, 1)),
    ):
        rates = mecanum_joint_velocities(np.asarray(twist))
        np.testing.assert_array_equal(np.sign(rates), signs)
        np.testing.assert_allclose(mecanum_wheel_odometry(rates), twist, atol=1.0e-12)
        # At the bottom contact the free roller can remove the velocity
        # perpendicular to its axle. Its axial component must already vanish.
        vx, vy, yaw_rate = twist
        for wheel, rate in zip(WHEELS, rates, strict=True):
            _, axle = roller_mount(0, wheel.handedness)
            contact_velocity = (
                vx - wheel.y_m * yaw_rate - WHEEL_RADIUS_M * rate,
                vy + wheel.x_m * yaw_rate,
                0.0,
            )
            assert np.dot(axle, contact_velocity) == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(
        mecanum_joint_velocities(np.asarray((0.5, 0, 0))), 0.5 / WHEEL_RADIUS_M
    )
    rates = mecanum_joint_velocities(np.asarray((5.0, 1.0, 0.2)))
    np.testing.assert_allclose(np.max(np.abs(rates)), WHEEL_MAX_SPEED_RAD_S)


def test_mecanum_rollers_clear_each_other_at_any_free_rotation() -> None:
    from radcounter.isaac.robot.mecanum import (
        ROLLER_CENTER_M,
        ROLLER_COUNT,
        WHEEL_RADIUS_M,
        roller_mount,
        roller_vertices,
    )

    vertices, _, _ = roller_vertices()
    radial_extent = float(np.max(np.linalg.norm(vertices[:, 1:], axis=1)))
    np.testing.assert_allclose(ROLLER_CENTER_M + radial_extent, WHEEL_RADIUS_M)
    for handedness in (-1, 1):
        center, axis = roller_mount(0, handedness)
        for index in range(1, ROLLER_COUNT):
            other_center, other_axis = roller_mount(index, handedness)
            perpendicular = np.cross(axis, other_axis)
            axis_distance = abs(np.dot(other_center - center, perpendicular)) / np.linalg.norm(
                perpendicular
            )
            assert axis_distance > 2 * radial_extent


def test_articulated_dry_treatment_requires_a_load_sensed_pad() -> None:
    from radcounter.isaac.robot.real_robots import RidgebackFrankaController

    treatment = SimpleNamespace(treatment_method="dry_contact", pad_contact=None)
    with pytest.raises(RuntimeError, match="load-sensed pad collider"):
        RidgebackFrankaController.execute_decontamination(
            SimpleNamespace(), treatment, ((1.0, 0.0, 0.5),)
        )


def test_pad_load_is_specific_to_the_pad_and_visible_treatment_mesh() -> None:
    from radcounter.isaac.robot.dry_contact_tool import pad_normal_forces_n

    def pair(first, second, offset):
        return SimpleNamespace(
            collider0=first, collider1=second, contact_data_offset=offset, num_contact_data=1
        )

    contacts = [
        SimpleNamespace(normal=(-1.0, 0.0, 0.0), impulse=(-0.1, 0.5, 0.0)),
        SimpleNamespace(normal=(1.0, 0.0, 0.0), impulse=(0.2, 0.0, 0.0)),
        SimpleNamespace(normal=(1.0, 0.0, 0.0), impulse=(0.8, 0.0, 0.0)),
    ]
    pad, visible_mesh, wall, finger = 1, 2, 3, 4
    headers = [pair(visible_mesh, pad, 0), pair(pad, wall, 1), pair(finger, visible_mesh, 2)]
    axis = np.asarray((1.0, 0.0, 0.0))
    measured = pad_normal_forces_n(headers, contacts, pad, visible_mesh, axis, 0.02)
    np.testing.assert_allclose(measured, (5.0, 15.0))
    assert pad_normal_forces_n([], [], pad, visible_mesh, axis, 0.02) == (0.0, 0.0)


def test_unloaded_pad_recovers_after_relief_without_pressing_on_a_foreign_object() -> None:
    from radcounter.isaac.robot.dry_contact_tool import pad_depth_offset_m

    # Two relief moves previously left the face about 11 mm clear for
    # the rest of a six-lane sweep despite accurate arm waypoints.
    depth = -0.012
    for _ in range(8):
        new = pad_depth_offset_m(depth, 0.0, 0.0, 0.0)
        assert depth <= new <= min(0, depth + 0.002 + 1e-12)
        depth = new
    assert depth == 0.0
    assert pad_depth_offset_m(-0.01, 0.0, 0.0, 0.005) == -0.01
    assert pad_depth_offset_m(-0.01, 0.0, 10.0, 0.0) == -0.01
    assert pad_depth_offset_m(0.0, 0.0, 35.0, 0.0) < 0
    assert pad_depth_offset_m(0.0, 7.0, 7.0, 0.003) > 0
    assert pad_depth_offset_m(0, 0, 0, 0) == 0
    assert pad_depth_offset_m(0, 0, 0, 0.003, target_in_reach=True) == 0
    assert pad_depth_offset_m(0, 0, 0, 0, target_in_reach=True) == 0.0015
    assert pad_depth_offset_m(0, 1.8, 1.8, 0.001) == 0.0015
    assert pad_depth_offset_m(0.003, 1.8, 1.8, 0.001) == 0.004
    assert pad_depth_offset_m(0, 7, 10, 0.003, target_in_reach=True) == 0


def test_handling_declares_empty_wipe_receiver_without_changing_inventory():
    usd = pytest.importorskip("pxr.Usd")
    geom = pytest.importorskip("pxr.UsdGeom")
    sdf = pytest.importorskip("pxr.Sdf")
    from radcounter.isaac.robot.decontamination import ContactDrivenDecontaminator

    stage = usd.Stage.CreateInMemory()
    wall = geom.Xform.Define(stage, "/World/Wall").GetPrim()
    wall.CreateAttribute("rad:source:isotopeId", sdf.ValueTypeNames.String).Set("Cs-137")
    geom.Xform.Define(stage, "/World/Wipes").AddTranslateOp().Set((-4.6, 3.38, 0.1))
    tool = ContactDrivenDecontaminator.__new__(ContactDrivenDecontaminator)
    tool.stage = stage
    tool.config = SimpleNamespace(transfer_mode="transfer_to_waste", waste_source_path="/World/W")
    tool.surface_path = "/World/Wall"
    tool._wipe_receiver = "/World/Wipes"
    tool._waste_disposal = SimpleNamespace(storage_prim_path="/World/Store")
    tool.prepare_wipe_receiver()
    waste = stage.GetPrimAtPath("/World/W")
    assert waste.GetAttribute("rad:source:activityBq").Get() == 0.0
    assert waste.GetAttribute("rad:source:hiddenFromEstimator").Get() is False
    np.testing.assert_allclose(waste.GetAttribute("xformOp:translate").Get(), [-4.6, 3.38, 0.1])
    tool._transfer_to_waste(120)
    tool.prepare_wipe_receiver()
    assert waste.GetAttribute("rad:source:activityBq").Get() == 120.0


def test_pad_holds_and_moves_source_until_it_enters_receiver():
    usd = pytest.importorskip("pxr.Usd")
    geom = pytest.importorskip("pxr.UsdGeom")
    sdf = pytest.importorskip("pxr.Sdf")
    from radcounter.isaac.robot.decontamination import (
        ContactDrivenDecontaminator,
        DecontaminationConfig,
    )

    stage = usd.Stage.CreateInMemory()
    geom.Xform.Define(stage, "/World/Store")
    geom.Cube.Define(stage, "/World/Zone").AddScaleOp().Set((0.8, 1.2, 0.02))
    shift = geom.Xform.Define(stage, "/World/Pad").AddTranslateOp()
    shift.Set((2.0, 0, 0.8))
    wall = geom.Xform.Define(stage, "/World/Wall").GetPrim()
    wall.CreateAttribute("rad:source:isotopeId", sdf.ValueTypeNames.String).Set("Cs-137")
    tool = ContactDrivenDecontaminator.__new__(ContactDrivenDecontaminator)
    tool.stage = stage
    tool.config = DecontaminationConfig(transfer_mode="carry_to_waste")
    tool.surface_path, tool.tool_path = "/World/Wall", "/World/Pad"
    tool._wipe_receiver = None
    tool._waste_disposal = SimpleNamespace(
        storage_prim_path="/World/Store", zone_path="/World/Zone"
    )
    tool.prepare_wipe_receiver()
    pad = stage.GetPrimAtPath(tool.pad_source_path)
    waste = stage.GetPrimAtPath(tool.config.waste_source_path)
    tool._credit_pad(80.0)
    tool._credit_pad(40.0)
    tool.prepare_wipe_receiver()
    assert pad.GetAttribute("rad:source:hiddenFromEstimator").Get()
    with pytest.raises(ValueError, match="outside receiver"):
        tool.deposit_idealized_pad()
    assert waste.GetAttribute("rad:source:activityBq").Get() == 0
    assert pad.GetAttribute("rad:source:activityBq").Get() == 120.0
    shift.Set((0.7, 0.1, 0.8))
    np.testing.assert_allclose(
        geom.XformCache().GetLocalToWorldTransform(pad).ExtractTranslation(), (0.7, 0.1, 0.78)
    )
    assert tool.deposit_idealized_pad() == 120.0
    assert tool.deposit_idealized_pad() == 0.0
    assert waste.GetAttribute("rad:source:activityBq").Get() == 120.0
    assert pad.GetAttribute("rad:source:activityBq").Get() == 0.0


def test_only_a_front_facing_wall_can_guide_load_recovery():
    from radcounter.isaac.robot.decontamination import ContactDrivenDecontaminator

    hit = {"hit": True, "collision": "/wall", "normal": [-1, 0, 0]}
    tool = SimpleNamespace(
        surface_path="/wall",
        config=SimpleNamespace(max_normal_angle_deg=25),
        _tool_samples=lambda: ((), np.zeros(3), np.array([1, 0, 0])),
        _pad_footprint_hit=lambda center, axis: hit,
    )
    assert ContactDrivenDecontaminator.pad_target_in_reach(tool)
    hit["normal"] = [0, 0, 1]
    assert not ContactDrivenDecontaminator.pad_target_in_reach(tool)
    hit.update(normal=[-1, 0, 0], collision="/foreign")
    assert not ContactDrivenDecontaminator.pad_target_in_reach(tool)
    hit.clear()
    assert not ContactDrivenDecontaminator.pad_target_in_reach(tool)


@pytest.mark.parametrize("release_ok", [True, False])
def test_contact_scan_subdivides_strokes_and_relaxes_a_compressed_pad(
    monkeypatch, release_ok
) -> None:
    from radcounter.isaac.robot import real_robots
    from radcounter.isaac.robot.dry_contact_tool import PAD_JOINT_NAME, PAD_SCAN_SEGMENT_M

    pos = np.zeros(3)
    scan_targets = []
    compression = iter((0.020,))

    def move_hand(target, _orientation, *, callback=None, contact_axis_world=None, **_kwargs):
        pos[:] = target
        if contact_axis_world is not None:
            scan_targets.append(pos.copy())
        if callback is not None:
            callback(1.0 / 60.0, 1)
            if contact_axis_world is None and not release_ok:
                return SimpleNamespace(success=False, position_error_m=0.05)
        return SimpleNamespace(success=True, position_error_m=0.0)

    contact = SimpleNamespace(
        accepted_contacts=1,
        rejected_contacts=0,
        removed_activity_bq=1.0,
        treated_triangle_indices=(0,),
        dwell_qualified_triangle_indices=(0,),
        dwell_pending_triangle_indices=(),
        activity_balance_error_bq=0.0,
        pad_normal_force_n=18.0,
        pad_total_force_n=18.0,
        pad_overloaded=False,
    )
    surface = SimpleNamespace(
        pad_contact=True,
        triangle_indices=(0,),
        activity_bq=np.array((100.0,)),
        minimum_tool_dwell_s=0.4,
        flush=lambda: None,
    )

    def tick(_dt_s, _step):
        loaded = pos[0] > 0.965
        contact.accepted_contacts = int(loaded)
        contact.removed_activity_bq = float(loaded)
        contact.pad_normal_force_n = 18.0 if loaded else 0.0
        contact.pad_total_force_n = contact.pad_normal_force_n
        surface.activity_bq[0] -= contact.removed_activity_bq
        return contact

    surface.tick = tick
    robot = SimpleNamespace(
        stage=None,
        config=SimpleNamespace(decon_tool_path="/Pad"),
        trace=[],
        dof_names=(PAD_JOINT_NAME,),
        move_hand=move_hand,
        hold=lambda _frames, callback: callback(1.0 / 60.0, 1),
        set_decon_tool_visible=lambda *_args, **_kwargs: None,
        end_effector_position=lambda: pos,
        _positions=lambda: np.array((-next(compression, 0.005),)),
        _transition=lambda _mode: None,
        _emit_progress=lambda **_event: None,
    )
    monkeypatch.setattr(real_robots, "_world_pose", lambda *_args: (pos.copy(), None))

    report = real_robots.RidgebackFrankaController.execute_decontamination(
        robot,
        surface,
        ((1.0, 0.0, 1.0), (1.0, 0.31, 1.0)),
        approach_offset_m=(-0.08, 0.0, 0.0),
        author_trace_patches=False,
    )

    targets = np.asarray(scan_targets)
    if not release_ok:
        assert not report.success and report.retreat_succeeded
        assert "pressure-relief pose" in report.failure_reason
        assert len(targets) == 1
        return
    assert report.success and report.retreat_succeeded
    assert report.pad_relief_moves == 1
    assert np.max(np.diff(targets[:, 1])) <= PAD_SCAN_SEGMENT_M
    assert targets[-1, 1] == 0.31
    assert targets[1, 0] < targets[0, 0]
    np.testing.assert_allclose(targets[:, 2], 1.0)


def test_high_wall_video_places_independent_h100_rover_and_uses_live_source_activity() -> None:
    source = (ROOT / "scripts/isaac_surface_decon_validation.py").read_text(encoding="utf-8")
    assert 'MEASUREMENT_ROBOT_PATH = "/World/H100MeasurementRover"' in source
    assert "create_h100_measurement_robot" in source
    assert '"rad:measurement:independentPlatform"' in source
    assert '"rad:detector:directionality"' in source
    assert '"omnidirectional"' in source
    assert "zip(grid.centers_world_m, grid.activity_bq, strict=True)" in source
    assert "_h100_cell_contributions" in source
    assert "cell_contributions = _h100_cell_contributions(grid)" in source
    assert "_measure_h100(h100_model, cell_contributions, frame_index)" in source
    assert "contribution_weighted_sample_without_replacement" in source
    assert "visualized_cell_indices" in source
    assert "visualized_cell_fluence_fraction" in source
    assert '"rad:visualization:sourceCellIndex"' in source
    assert '"rad:visualization:cellFluenceRateM2S"' in source
    assert "_write_h100_telemetry" in source
    assert "expected_count_rate_cps" in source
    assert "subtitles=filename=" in source
    assert "Style: Number,DejaVu Sans Mono" in source
    assert "hud_update_frames = max(1, int(round(fps / 5.0)))" in source
    assert "for frame_index in range(0, len(telemetry), hud_update_frames)" in source
    assert "create_radiation_visualization" in source
    assert "_update_radiation_visualization" in source
    assert '("rad:visualization:transportCoupled", Sdf.ValueTypeNames.Bool, True)' in source
    assert '("rad:visualization:affectsDetectorResponse", Sdf.ValueTypeNames.Bool, False)' in source
    assert "contribution_weighted_gamma_paths" in source
    assert "visible_radiation_paths" in source
    assert "fluence_fraction**0.78" in source


def test_fukushima_video_uses_imported_cad_articulated_robots_and_coupled_h100_paths() -> None:
    source = (ROOT / "scripts/isaac_fukushima_decon_video.py").read_text(encoding="utf-8")
    assert '"fukushima-daiichi"' in source
    assert "prepare_environment_stage" in source
    assert "RidgebackFrankaController" in source
    assert "NovaCarterController" in source
    assert "ContactDrivenDecontaminator" in source
    assert "IncidentParticleFluence" in source
    assert "contribution_weighted_sample_without_replacement" in source
    assert '"rad:visualization:transportCoupled", Sdf.ValueTypeNames.Bool, True' in source
    assert '"rad:visualization:affectsDetectorResponse", Sdf.ValueTypeNames.Bool, False' in source
    assert "source_x - 0.90" in source
    assert "set_work_area_cutaway" in source
    assert "author_robot_voxel_view" in source
    assert '"robot_bounding_voxels"' in source
    assert "set_environment_overview_transparency" in source
    assert '"environment_voxelized": False' in source
    assert '"rad:visualization:overviewXRayProjection"' in source
    assert "overview_camera_eye_m=overview" in source
    assert "_structure_surface_voxel_centers" not in source
    assert "UsdGeom.PointInstancer.Define" not in source
    assert '"rad:visualization:affectsPhysics", Sdf.ValueTypeNames.Bool, False' in source
    assert '"rad:visualization:affectsTransport", Sdf.ValueTypeNames.Bool, False' in source
    assert '"rad:visualization:affectsTreatment", Sdf.ValueTypeNames.Bool, False' in source
    assert "update_robot_voxel_beacons" in source
    assert 'f"/Optics/{lens_name}Bezel"' in source
    assert 'root_path + "/CarryHandle/Grip"' in source
    assert '"rad:detector:nominalDimensionsM"' in source
    assert 'VIEW_DETECTOR_JA = "H100' in source
    assert 'path = "/World/CADAlignedRobotSupport"' in source
    assert "self.view_mode = VIEW_OVERHEAD_JA" in source
    assert "self.view_mode = VIEW_INTERIOR_JA" in source
    assert '"completion",' in source
    assert "02_fukushima_environment_transparent_initial.png" in source
    assert "04_fukushima_environment_transparent_final.png" in source
    assert '"initial_and_final_transparent_environment_overviews_recorded"' in source
    assert '"robot_voxel_boxes_recorded_without_environment_voxelization"' in source
    assert '"color_preserving_transparent_cad"' in source
    assert '"original_material_bindings_preserved": True' in source
    assert '"original_color_inputs_preserved": True' in source
    assert "CAMERA_TRANSITION_SETTLE_STEPS = 6" in source
    assert "self.skipped_transition_steps += 1" in source
    assert "EMBED_LOCATOR_IN_VIDEO = False" in source
    assert '"locator_inset_not_embedded_in_video"' in source
    assert "overlay=x=" not in source
    assert "0.40 <= overhead_fraction <= 0.72" in source
    assert "MAX_VIDEO_RADIATION_PATHS = 8" in source
    assert '"opaque_stable_lines_no_animated_photons"' in source
    assert "set_radiation_visualization_visible(self.stage, visible=False)" in source
    assert "render_paths=False" in source
    assert "visuals.photon_points_attr.Set([])" in source
    assert "update_seconds = 0.50" in source
    assert "Style: Detector,Noto Sans Mono CJK JP,28" in source
    assert "H100 COUNT RATE" in source
    assert "DECONTAMINATION_DWELL_SECONDS = 4.0" in source
    assert "DECONTAMINATION_PASSES = 2" in source
    assert "for pass_index in range(DECONTAMINATION_PASSES)" in source
    assert 'director.set_phase("surface verification")' in source
    assert "CAD OVERVIEW  /  WORK AREA: LOWER CUT FACE" in source
    assert "prominent H100 count-rate HUD" in source


def test_physics_reports_are_explicitly_classified_as_robot_execution() -> None:
    from radcounter.isaac.robot import (
        ArticulatedTaskReport,
        PhysicsActionReport,
        RobotExecutionState,
    )

    from radcounter.core.experiments import EvidenceClass

    physics = PhysicsActionReport(RobotExecutionState.COMPLETE, True, 1, "done")
    articulated = ArticulatedTaskReport("complete", True, 1, "done")
    assert physics.evidence_class is EvidenceClass.PHYSICAL_ROBOT_EXECUTION
    assert articulated.evidence_class is EvidenceClass.PHYSICAL_ROBOT_EXECUTION


def test_robot_configs_select_real_isaac_controllers() -> None:
    root = Path(__file__).resolve().parents[2]
    countermeasure = yaml.safe_load(
        (root / "configs/robots/countermeasure_robot.yaml").read_text(encoding="utf-8")
    )
    measurement = yaml.safe_load(
        (root / "configs/robots/measurement_robot.yaml").read_text(encoding="utf-8")
    )
    assert countermeasure["reference_model_id"] == "clearpath-ridgeback-franka"
    assert countermeasure["controller"] == "ridgeback_franka_lula_ik"
    assert countermeasure["arm_dofs"] == 7
    assert countermeasure["geometry_fidelity"] == "manufacturer_asset"
    assert measurement["reference_model_id"] == "nvidia-nova-carter"
    assert measurement["controller"] == "nova_carter_differential_wheels"
    assert measurement["wheel_dof_names"] == ["joint_wheel_left", "joint_wheel_right"]


def test_gui_validation_uses_articulated_motion_without_tool_teleport() -> None:
    root = Path(__file__).resolve().parents[2]
    source = (root / "scripts/run_gui_validation.py").read_text(encoding="utf-8")
    assert "RidgebackFrankaController" in source
    assert "NovaCarterController" in source
    assert "create_decontamination_activity_map" in source
    assert "_position_contact_tool" not in source
    assert "IsaacPhysicsRobotController" not in source

    controller = (
        root / "source/extensions/radcounter.isaac/radcounter/isaac/robot/real_robots.py"
    ).read_text(encoding="utf-8")
    assert "_author_remote_decon_facility" in controller
    assert "CorridorNorthWall" in controller
    assert "DeconRoomEastWall" in controller
    assert "Cs-137 wall-mounted planar contamination source" in controller
    assert "irregular_deposition_field" in controller
    assert "gaussian_lobes_correlated_roughness_holes_satellite_droplets" in controller
    assert "z_rows = np.linspace" in controller
    assert "float(np.max(np.abs(footprint[:, 1])))" in controller
    assert "float(np.max(np.abs(footprint[:, 0])))" in controller
    assert "required_coverage_fraction = 0.35" in controller
    assert "max_waypoint_speed_m_s = 0.20" in controller
    assert "compute_inverse_kinematics" in controller
    assert "def execute_pick_and_place" in controller
    assert "SetTargets([Sdf.Path(self.config.panda_hand_path)])" in controller
    assert "def execute_surface_decontamination" in controller
    assert "progress_callback" in controller
    assert "OperationProgressCallback" in controller
    assert 'phase="decontaminating"' in controller
    assert "coverage_fraction=len(triangles)" in controller
    assert "path_m=planned_path" in controller
    assert "def return_home" in controller
    assert "def navigate_route" in controller
    assert "initial_distance_m / 0.25 * 60.0" in controller
    assert "destination_grasp = destination_root + grasp_offset" in controller
    assert "yaw_delta = placement_yaw - pickup_yaw" not in controller
    assert controller.count("self.set_gripper(0.016)") == 2
    assert "shield_grasp_offset_m: tuple[float, float, float] = (-0.24, 0.0, 0.59)" in controller
    assert "handle_outer_x = cfg.shield_grasp_offset_m[0] - 0.04" in controller
    assert "(0.0, -0.50, 0.25)" in controller
    assert 'object_path + "/ManipulatorHandleStem"' in controller
    assert '"lift_clearance"' in controller
    assert '"lift_transport"' in controller
    assert "retract_xy = pickup_base[:2] - grasp_position[:2]" in controller
    assert "grasp_position + retract_world" in controller
    assert "self._release_object(restore_collisions=False)" in controller
    release_index = controller.index("self._release_object(restore_collisions=False)")
    retract_index = controller.index("self.move_hand(preplace)", release_index)
    restore_index = controller.index("self._restore_grasp_collisions()", retract_index)
    assert release_index < retract_index < restore_index

    rules = (root / "docs/decontamination-authoring-rules.md").read_text(encoding="utf-8")
    assert "Gaussian lobes plus correlated sinusoidal roughness" in rules
    assert "continuous boustrophedon/serpentine raster" in rules
    assert "Sample the full physical pad footprint densely enough" in rules
    assert "ray count is spatial sampling density, not elapsed time" in rules
    assert "no treatment exposure or" in rules
    assert "dwell-qualified faces" in rules
    assert "planned sweep" in rules
    assert "same irregular activity-bearing mesh" in rules
    assert "Never show a regular rectangular coverage proxy" in rules
    assert "residual**2.40" in rules
    assert "rad:decon:hostDisplayColor" in rules
    assert "np.linspace(-0.085, 0.085, 9)" in source
    assert '"rad:decon:hostDisplayColor"' in controller

    contact_model = (
        root / "source/extensions/radcounter.isaac/radcounter/isaac/robot/decontamination.py"
    ).read_text(encoding="utf-8")
    assert "effective_contact_exposure_s" in contact_model
    assert "verified_contact_dwell_s" in contact_model
    assert "eligible_contact_s" in contact_model
    assert "def _update_surface_visuals" in contact_model
    assert "def residual_activity_visualization" in contact_model
    assert "np.power(residual, 2.40)" in contact_model
    assert "np.where(residual < 0.10, 0.0" in contact_model
    assert "count / footprint_count" not in contact_model
    assert "implementation, regression tests" in (root / "AGENTS.md").read_text(encoding="utf-8")

    workflow = (
        root / "source/extensions/radcounter.isaac/radcounter/isaac/workflow/services.py"
    ).read_text(encoding="utf-8")
    assert '"motion_audit": _motion_audit(report)' in workflow
    assert "collateral_motion_audit" in workflow
    assert '"pickup_base_route_m"' in (
        root / "source/extensions/radcounter.isaac/radcounter/isaac/planning/scene_candidates.py"
    ).read_text(encoding="utf-8")
    assert '"base_route_m"' in (
        root / "source/extensions/radcounter.isaac/radcounter/isaac/planning/scene_candidates.py"
    ).read_text(encoding="utf-8")
    assert "carried_object_path" in (
        root / "source/extensions/radcounter.isaac/radcounter/isaac/planning/scene_candidates.py"
    ).read_text(encoding="utf-8")
    assert "live_candidates = generator.generate_measurement_actions(belief)" in source
    assert "generator.probe.invalidate_collision_cache()" in source
    assert "object_end_effector_offset_m" not in source
    assert '"rad:manipulation:baseStandOffM"' in controller
    assert '"rad:manipulation:parkingOffsetM"' in controller
    assert '"rad:manipulation:placementReference"' in controller
    planner_source = (
        root / "source/extensions/radcounter.isaac/radcounter/isaac/planning/scene_candidates.py"
    ).read_text(encoding="utf-8")
    assert "yaws = (math.pi, 0.0, math.pi / 2.0, -math.pi / 2.0)" in planner_source
    assert "for removal_pickup_yaw in yaws" in planner_source
    assert "removal_grasp = removal_root + grasp_from_root" in planner_source
    assert "removal_grasp_offset" not in planner_source
    assert "create_decontamination_activity_map(activity_path)" in (
        root / "scripts/run_real_robot_validation.py"
    ).read_text(encoding="utf-8")


def test_residual_activity_visualization_is_monotonic_and_reveals_partial_cleaning() -> None:
    from radcounter.isaac.robot import residual_activity_visualization

    residual = np.asarray((1.0, 0.80, 0.50, 0.10, 0.09, 0.0), dtype=np.float64)
    color_mix, opacity = residual_activity_visualization(residual)

    assert np.all(np.diff(color_mix) <= 0.0)
    assert np.all(np.diff(opacity) <= 0.0)
    assert color_mix[1] < residual[1]
    assert opacity[1] < 0.80
    assert opacity[3] > 0.0
    np.testing.assert_array_equal(opacity[4:], (0.0, 0.0))


def test_complex_decommissioning_facility_manifest_is_deterministic_and_clear() -> None:
    from radcounter.isaac.robot.real_robots import (
        RealRobotAssetConfig,
        decommissioning_facility_layout,
        facility_route_clearance_m,
    )

    layout = decommissioning_facility_layout()
    assert layout == decommissioning_facility_layout()
    assert layout.layout_id == "four_room_decommissioning_cell_v1"

    room_ids = {room.room_id for room in layout.rooms}
    assert room_ids == {
        "original_cell",
        "remote_decon_room",
        "reactor_service_room",
        "shield_staging_room",
    }
    assert len(layout.corridors) >= 3
    connected = {"original_cell"}
    while True:
        expanded = (
            connected
            | {
                corridor.to_room_id
                for corridor in layout.corridors
                if corridor.from_room_id in connected
            }
            | {
                corridor.from_room_id
                for corridor in layout.corridors
                if corridor.to_room_id in connected
            }
        )
        if expanded == connected:
            break
        connected = expanded
    assert connected == room_ids

    assert len(layout.equipment_ids) >= 10
    assert len(layout.equipment_ids) == len(set(layout.equipment_ids))
    assert {primitive.shape for primitive in layout.primitives} >= {"cube", "cylinder"}
    assert all(
        primitive.room_id in room_ids
        for primitive in layout.primitives
        if primitive.equipment_id is not None
    )

    route_ids = {route.route_id for route in layout.reserved_routes}
    assert route_ids == {
        "primary_decon_route",
        "staging_room_service_route",
        "primary_shield_25_service_route",
        "primary_shield_65_service_route",
    }
    for route_id in route_ids:
        assert facility_route_clearance_m(layout, route_id) >= 0.65
    primary_route = next(
        route for route in layout.reserved_routes if route.route_id == "primary_decon_route"
    )
    config = RealRobotAssetConfig()
    assert np.allclose(
        primary_route.waypoints_m[-1][:2],
        (config.decon_workbench_center_m[0] - 0.90, config.decon_workbench_center_m[1]),
    )

    staging_room = next(room for room in layout.rooms if room.room_id == "shield_staging_room")
    shield_position = np.asarray(layout.secondary_shield_position_m)
    room_lower = np.asarray(staging_room.center_m) - np.asarray(staging_room.half_extent_m)
    room_upper = np.asarray(staging_room.center_m) + np.asarray(staging_room.half_extent_m)
    assert np.all(shield_position[:2] > room_lower[:2])
    assert np.all(shield_position[:2] < room_upper[:2])
    assert layout.secondary_shield_path == "/World/StagingLeadShield"
    assert layout.secondary_shield_path != config.shield_path

    primitive_paths = {primitive.path for primitive in layout.primitives}
    assert {
        "ShieldServiceAlcoveFloor",
        "ShieldServiceAlcoveWestWall",
        "DeconRoomWestWallSouthJamb",
        "DeconRoomWestWallNorth",
    } <= primitive_paths


def test_primary_shield_25_and_65_routes_use_the_west_handle_service_side() -> None:
    from radcounter.isaac.planning.scene_candidates import (
        IsaacActionCandidateGenerator,
    )
    from radcounter.isaac.robot.real_robots import (
        RealRobotAssetConfig,
        decommissioning_facility_layout,
        facility_route_clearance_m,
    )

    layout = decommissioning_facility_layout()
    route_by_id = {route.route_id: route for route in layout.reserved_routes}
    generator = object.__new__(IsaacActionCandidateGenerator)
    generator.config = SimpleNamespace(end_effector_offset_m=(0.72, 0.0, 0.0))
    shield_config = RealRobotAssetConfig()
    public_source = np.asarray((14.39, 0.5700749954, 0.45))
    protected = np.asarray((0.0, 0.0, 0.45))
    root_from_center = np.asarray((0.05, 0.0, -0.45))

    for percentage, fraction in ((25, 0.25), (65, 0.65)):
        target_root = public_source + fraction * (protected - public_source)
        target_root += root_from_center
        target_grasp = target_root + np.asarray(shield_config.shield_grasp_offset_m)
        placement_base = generator._base_for_end_effector(
            target_grasp,
            robot_z=0.28,
            yaw_rad=0.0,
        )
        route_id = f"primary_shield_{percentage}_service_route"
        route_endpoint = np.asarray(route_by_id[route_id].waypoints_m[-1])

        assert np.allclose(route_endpoint, placement_base, atol=1.0e-9)
        assert np.isclose(target_root[0] - placement_base[0], 0.96)
        assert np.isclose(target_root[1], placement_base[1])
        assert placement_base[0] < target_grasp[0] < target_root[0]
        assert facility_route_clearance_m(layout, route_id) >= 0.65


def test_complex_facility_authoring_declares_auditable_metadata() -> None:
    source = (
        ROOT / "source/extensions/radcounter.isaac/radcounter/isaac/robot/real_robots.py"
    ).read_text(encoding="utf-8")

    for attribute_name in (
        "rad:facility:layoutId",
        "rad:facility:roomCount",
        "rad:facility:corridorCount",
        "rad:facility:equipmentCount",
        "rad:facility:obstacleCount",
        "rad:facility:reservedRouteIds",
        "rad:facility:equipmentType",
    ):
        assert attribute_name in source
    assert "same_visible_irregular_collision_activity_mesh" in source
    assert "def _author_staging_lead_shield" in source
    assert source.count("CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.10))") >= 2
    assert source.count("half_scale=(0.18, 0.30, 0.035)") >= 2
    assert '"rad:shield:inventoryId"' in source
    assert '"staging-shield-02"' in source
    assert "if cfg.include_validation_facility else None" in source
    assert '"/World/RemoteDeconFacility"' in source
    assert '"/World/DetectorStations/RemoteDeconRoom"' in source
    assert "if legacy_surface.IsValid():" in source
    assert "Optional relocation/disposal" in source

    planner_source = (
        ROOT / "source/extensions/radcounter.isaac/radcounter/isaac/planning/scene_candidates.py"
    ).read_text(encoding="utf-8")
    assert "for placement_yaw in (0.0,):" in planner_source
    assert "overlaps the chassis and payload at release" in planner_source


def test_carried_shield_route_avoids_drum_swept_volume() -> None:
    from radcounter.isaac.planning.scene_candidates import IsaacSceneFeasibilityProbe

    probe = object.__new__(IsaacSceneFeasibilityProbe)
    probe.config = SimpleNamespace(
        countermeasure_robot_path="/World/CountermeasureRobot",
        measurement_robot_path="/World/MeasurementRobot",
        mobile_clearance_m=0.42,
    )
    probe._collision_bounds = lambda: (  # type: ignore[method-assign]
        (
            "/World/HiddenContaminatedDrum/Drum",
            np.asarray((2.08, -0.32, 0.05)),
            np.asarray((2.72, 0.32, 1.05)),
        ),
    )
    probe.bounds = lambda path: (  # type: ignore[method-assign]
        np.asarray((4.42, 2.0, 0.0)),
        np.asarray((5.18, 3.6, 1.8)),
    )
    pickup_base = np.asarray((3.6, 2.8, 0.015))
    placement_base = np.asarray((-0.7667, -0.325, 0.015))

    base_only = probe.plan_mobile_route(
        pickup_base,
        placement_base,
        excluded_paths=("/World/LeadShield",),
    )
    carrying = probe.plan_mobile_route(
        pickup_base,
        placement_base,
        excluded_paths=("/World/LeadShield",),
        carried_object_path="/World/LeadShield",
        carried_base_position_m=pickup_base,
    )

    assert base_only is not None and len(base_only) == 1
    assert carrying is not None and len(carrying) >= 2
    assert not np.allclose(carrying[0], placement_base)


def test_route_bounds_filter_preserves_endpoint_margin_and_ground_height() -> None:
    from radcounter.isaac.planning.scene_candidates import IsaacSceneFeasibilityProbe

    lower = np.asarray(((0.0, -1.0, 0.32), (20.0, 20.0, 0.0)))
    upper = np.asarray(((1.0, 1.0, 0.4), (22.0, 22.0, 1.0)))
    start = np.asarray((0.5, 0.0, 0.0))
    clear = np.asarray((2.0, 0.0, 0.0))
    across = np.asarray((-2.0, 0.0, 0.0))
    inside = np.asarray((0.7, 0.0, 0.0))
    available = IsaacSceneFeasibilityProbe._segment_available

    assert available(start, clear, lower, upper)
    assert available(clear, start, lower, upper)
    assert not available(across, clear, lower, upper)
    assert not available(start, inside, lower, upper)
    near_left_face = np.asarray((0.01, 0.0, 0.0))
    assert available(near_left_face, across, lower, upper)
    assert available(across, near_left_face, lower, upper)
    assert not available(near_left_face, clear, lower, upper)
    assert not available(clear, near_left_face, lower, upper)

    corner_lower = np.asarray(((0.17, 0.17, 0.0),))
    corner_upper = np.asarray(((0.22, 0.22, 1.0),))
    assert not available(np.zeros(3), np.asarray((0.48, 0.48, 0.0)), corner_lower, corner_upper)


def test_ground_route_detours_around_an_obstacle_below_the_chassis_top() -> None:
    from radcounter.isaac.planning.scene_candidates import (
        IsaacSceneFeasibilityProbe,
        SceneCandidateConfig,
    )

    probe = IsaacSceneFeasibilityProbe(None, SceneCandidateConfig())
    probe._collision_bounds = lambda: (  # type: ignore[method-assign]
        ("/World/LowBarrier", np.asarray((0.0, -0.5, 0.0)), np.asarray((0.25, 0.5, 0.25))),
    )
    route = probe.plan_mobile_route(np.asarray((-1.0, 0.0, 0.0)), np.asarray((1.0, 0.0, 0.0)))
    assert route is not None and len(route) > 1
    assert max(abs(waypoint[1]) for waypoint in route) > 0.5


def test_detours_are_reused_only_for_matching_obstacles_in_one_planning_pass(monkeypatch):
    from radcounter.isaac.planning.scene_candidates import (
        IsaacSceneFeasibilityProbe,
        SceneCandidateConfig,
    )

    probe = IsaacSceneFeasibilityProbe(None, SceneCandidateConfig())
    lower = np.array([0.0, -0.20, 0.0])
    upper = np.array([0.20, 0.50, 1.0])
    monkeypatch.setattr(probe, "_collision_bounds", lambda: (("/Barrier", lower, upper),))
    count = 0
    plan = probe._detour

    def counted(*args):
        nonlocal count
        count += 1
        return plan(*args)

    monkeypatch.setattr(probe, "_detour", counted)
    start, end = np.array([-1.0, 0, 0]), np.array([1.0, 0, 0])
    probe.invalidate_collision_cache()
    first = probe.plan_mobile_route(start, end)
    assert first[0][1] < 0
    first[0][1] = 99
    assert probe.plan_mobile_route(start, end)[0][1] < 0
    assert count == 1
    lower[1] = -0.85
    assert probe.plan_mobile_route(start, end)[0][1] > 0
    assert count == 2
    probe.invalidate_collision_cache()
    assert probe.plan_mobile_route(start, end)[0][1] > 0
    assert count == 3


def test_route_nodes_keep_first_near_corner_and_plane_clearance():
    from radcounter.isaac.planning.scene_candidates import IsaacSceneFeasibilityProbe

    start = np.array([-1.0, 0, 0])
    end = np.array([2.0, 0, 0])
    lower = np.array([[0.0000002, 0, 0], [-0.0000003, 0, 0], [0.5, 0.5, 2.0]])
    upper = lower + [1, 1, 1]
    nodes = IsaacSceneFeasibilityProbe._route_nodes(
        start, end, lower, upper, 0.32, lower[:2, :2], upper[:2, :2]
    )
    # Two nearly coincident corners straddle a grid-cell boundary. The
    # elevated box supplies additional candidates but does not obstruct the plane.
    expected = [start, end]
    for lo, hi in zip(lower, upper, strict=True):
        for x in (lo[0] - 0.04, hi[0] + 0.04):
            for y in (lo[1] - 0.04, hi[1] + 0.04):
                p = np.array([x, y, 0.32])
                if np.any(np.all((p >= lower) & (p <= upper), axis=1)):
                    continue
                if all(np.linalg.norm(p[:2] - q[:2]) >= 1e-6 for q in expected):
                    expected.append(p)
    np.testing.assert_array_equal(nodes, expected)


def test_manipulation_base_endpoint_cannot_overlap_unrelated_prop() -> None:
    from radcounter.isaac.planning.scene_candidates import IsaacSceneFeasibilityProbe

    probe = object.__new__(IsaacSceneFeasibilityProbe)
    probe.config = SimpleNamespace(
        countermeasure_robot_path="/World/CountermeasureRobot",
        measurement_robot_path="/World/MeasurementRobot",
        mobile_clearance_m=0.42,
    )
    probe._collision_bounds = lambda: (  # type: ignore[method-assign]
        (
            "/World/HiddenContaminatedDrum/Drum",
            np.asarray((2.08, -0.32, 0.05)),
            np.asarray((2.72, 0.32, 1.05)),
        ),
    )

    assert not probe.mobile_base_pose_available(
        np.asarray((2.215, -0.26, 0.015)),
        excluded_paths=("/World/LeadShield",),
    )
    assert probe.mobile_base_pose_available(
        np.asarray((3.895, -0.26, 0.015)),
        excluded_paths=("/World/LeadShield",),
    )


def test_curated_cad_spawn_can_ignore_only_the_compound_environment_aabb() -> None:
    from radcounter.isaac.planning.scene_candidates import IsaacSceneFeasibilityProbe

    probe = object.__new__(IsaacSceneFeasibilityProbe)
    probe.config = SimpleNamespace(
        countermeasure_robot_path="/World/CountermeasureRobot",
        measurement_robot_path="/World/MeasurementRobot",
        mobile_clearance_m=0.55,
        ignored_collision_paths=("/World/Environment",),
    )
    probe._collision_bounds = lambda: (  # type: ignore[method-assign]
        (
            "/World/Environment/Building/Mesh",
            np.asarray((-25.0, -25.0, -2.0)),
            np.asarray((2.2, 25.0, 58.0)),
        ),
    )
    probe.bounds = lambda path: None  # type: ignore[method-assign]

    start = np.asarray((0.0, -1.0, 0.0))
    target = np.asarray((1.2, -0.55, 0.0))
    route = probe.plan_mobile_route(
        start,
        target,
        moving_robot_path="/World/CountermeasureRobot",
    )

    assert route is not None
    assert np.allclose(route[-1], target)
    assert probe.mobile_base_pose_available(target)


def test_measurement_route_treats_countermeasure_robot_as_obstacle() -> None:
    from radcounter.isaac.planning.scene_candidates import IsaacSceneFeasibilityProbe

    probe = object.__new__(IsaacSceneFeasibilityProbe)
    probe.config = SimpleNamespace(
        countermeasure_robot_path="/World/CountermeasureRobot",
        measurement_robot_path="/World/MeasurementRobot",
        mobile_clearance_m=0.55,
    )
    probe._collision_bounds = lambda: ()  # type: ignore[method-assign]
    probe.bounds = lambda path: (  # type: ignore[method-assign]
        (
            np.asarray((0.65, -1.45, 0.0)),
            np.asarray((1.75, -0.55, 1.1)),
        )
        if path == "/World/CountermeasureRobot"
        else None
    )
    start = np.asarray((-3.2, 2.4, 0.0))
    target = np.asarray((3.2, -2.4, 0.8))

    route = probe.plan_mobile_route(
        start,
        target,
        moving_robot_path="/World/MeasurementRobot",
    )

    assert route is not None and len(route) >= 2
    assert not np.allclose(route[0], target)


def test_pickup_route_does_not_cross_target_object() -> None:
    from radcounter.isaac.planning.scene_candidates import IsaacSceneFeasibilityProbe

    probe = object.__new__(IsaacSceneFeasibilityProbe)
    probe.config = SimpleNamespace(
        countermeasure_robot_path="/World/CountermeasureRobot",
        measurement_robot_path="/World/MeasurementRobot",
        mobile_clearance_m=0.55,
    )
    probe._collision_bounds = lambda: (  # type: ignore[method-assign]
        (
            "/World/HiddenContaminatedDrum/Drum",
            np.asarray((2.08, -0.32, 0.05)),
            np.asarray((2.72, 0.32, 1.05)),
        ),
    )
    probe.bounds = lambda path: None  # type: ignore[method-assign]
    start = np.asarray((3.8, 0.0, 0.28))
    pickup_base = np.asarray((1.5, -0.38, 0.28))

    route = probe.plan_mobile_route(
        start,
        pickup_base,
        moving_robot_path="/World/CountermeasureRobot",
    )

    assert route is not None and len(route) >= 2
    assert not np.allclose(route[0], pickup_base)


def test_opposite_side_removal_base_preserves_object_standoff() -> None:
    from radcounter.isaac.planning.scene_candidates import (
        IsaacActionCandidateGenerator,
    )

    generator = object.__new__(IsaacActionCandidateGenerator)
    generator.config = SimpleNamespace(end_effector_offset_m=(0.90, 0.0, 0.0))
    grasp = np.asarray((2.4, -0.5, 0.8))

    base = generator._base_for_end_effector(
        grasp,
        robot_z=0.28,
        yaw_rad=np.pi,
        offset_m=(0.90, 0.0, 0.0),
    )

    assert np.allclose(base, np.asarray((3.3, -0.5, 0.28)))
    assert np.isclose(np.linalg.norm(base[:2] - grasp[:2]), 0.90)


def test_free_corner_visibility_matches_continuous_segment_check():
    from radcounter.isaac.planning.scene_candidates import IsaacSceneFeasibilityProbe

    cls = IsaacSceneFeasibilityProbe
    rng = np.random.default_rng(431)
    lower = rng.uniform(-1.4, 1.4, (23, 2))
    upper = lower + rng.uniform(0.02, 0.42, (23, 2))
    lo = np.column_stack((lower, np.zeros(len(lower))))
    hi = np.column_stack((upper, np.ones(len(lower))))
    corners = rng.uniform(-2, 2, (95, 2))
    # Include parallel edges, an exact corner graze and the zero-length case.
    corners = np.vstack((corners, [-2, lower[0, 1]], [2, lower[0, 1]], [0, -2], [0, 2]))
    free = ~np.any(
        np.all((corners[:, None] >= lower) & (corners[:, None] <= upper), axis=2), axis=1
    )
    corners = corners[free]
    for origin in corners[-12:]:
        check = [
            cls._segment_available(np.r_[origin, 0.4], np.r_[other, 0.4], lo, hi)
            for other in corners
        ]
        np.testing.assert_array_equal(
            cls._clear_corner_edges(origin, corners, lower, upper), check
        )


@pytest.mark.parametrize("slipping", [False, True])
def test_loaded_lateral_arrival_recovers_stiction_but_stops_on_slip(monkeypatch, slipping):
    from radcounter.isaac.planning.loaded_motion import LEVEL_CARRY
    from radcounter.isaac.robot.mecanum import mecanum_joint_velocities
    from radcounter.isaac.robot.real_robots import RidgebackFrankaController

    timeline = SimpleNamespace(is_playing=lambda: True)
    monkeypatch.setitem(
        sys.modules, "omni.timeline", SimpleNamespace(get_timeline_interface=lambda: timeline)
    )
    pose = np.zeros(3)
    speed = np.zeros(3)
    command = np.zeros(3)
    trace = []
    observed = []
    phases = []

    def drive(twist):
        command[:] = twist
        trace.append(twist[1])

    def observe(loaded, position, requested, hubs, measured, yaw, odometry):
        assert loaded
        observed.append((requested.copy(), measured.copy(), odometry.copy()))
        # A recorder cannot steer the simulated platform by mutating a sample.
        position.fill(777)
        requested.fill(777)

    def step(_callback, frame):
        assert frame < 700
        speed[:] = command if not slipping and abs(command[1]) > 0.112 else 0
        pose[:] += speed / 60

    robot = SimpleNamespace(
        base_pose=lambda: pose.copy(),
        robot=SimpleNamespace(
            handles_initialized=True,
            get_linear_velocity=lambda: speed,
            get_angular_velocity=lambda: np.zeros(3),
            get_joint_velocities=lambda: mecanum_joint_velocities(command if slipping else speed),
        ),
        controller=SimpleNamespace(switch_dof_control_mode=lambda *_args: None),
        _wheel_indices=np.arange(4),
        _drive_wheels=drive,
        _step=step,
        _emit_progress=lambda **event: phases.append(event["phase"]),
        trace=["loaded_hold_heading"],
        _grasped_object_path="/World/LeadShield",
        wheel_observer=observe,
        stop_base=lambda: None,
    )
    reached = RidgebackFrankaController.move_base(
        robot, (0, -0.038, 0), tolerance=LEVEL_CARRY.arrival_tolerance,
        keep_heading=True, _loaded_guard=lambda _pose: None,
        _loaded_limits=LEVEL_CARRY, _loaded_centerline_start=np.zeros(2),
    )
    assert reached != slipping
    assert phases[0] == "loaded_hold_heading" and "navigating" not in phases
    np.testing.assert_array_equal([o[0][1] for o in observed], trace)
    assert len(observed) == robot.last_base_motion_steps
    assert np.max(np.abs(trace)) <= 0.15
    if slipping:
        assert "stalled" in robot.last_base_failure_reason
        assert np.max(np.abs(trace)) < 0.1
    else:
        assert abs(pose[1] + 0.038) <= LEVEL_CARRY.arrival_tolerance


@pytest.mark.parametrize("slipping", [False, True])
def test_docking_turn_breaks_stiction_without_crediting_wheel_slip(monkeypatch, slipping):
    from radcounter.isaac.robot.mecanum import mecanum_joint_velocities
    from radcounter.isaac.robot.real_robots import RidgebackFrankaController

    timeline = SimpleNamespace(is_playing=lambda: True)
    monkeypatch.setitem(
        sys.modules, "omni.timeline", SimpleNamespace(get_timeline_interface=lambda: timeline)
    )
    pose = np.array([0.0, 0.0, 0.026])
    motion = np.zeros(3)
    command = np.zeros(3)
    turns = []

    def drive(twist):
        command[:] = twist
        turns.append(twist[2])

    def step(_callback, frame):
        assert frame < 3000
        motion[:] = command if not slipping and abs(command[2]) > 0.095 else 0
        pose[2] += motion[2] / 60

    robot = SimpleNamespace(
        base_pose=lambda: pose.copy(),
        robot=SimpleNamespace(
            handles_initialized=True,
            get_linear_velocity=lambda: np.zeros(3),
            get_angular_velocity=lambda: motion,
            get_joint_velocities=lambda: mecanum_joint_velocities(command if slipping else motion),
        ),
        controller=SimpleNamespace(switch_dof_control_mode=lambda *_args: None),
        _wheel_indices=np.arange(4),
        _drive_wheels=drive,
        _step=step,
        _emit_progress=lambda **event: None,
        stop_base=lambda: None,
    )
    reached = RidgebackFrankaController.move_base(robot, (0, 0, 0), tolerance=0.025)
    assert reached != slipping
    if slipping:
        assert "stalled" in robot.last_base_failure_reason
        assert max(np.abs(turns)) < 0.095
    else:
        assert abs(pose[2]) < 0.025
        assert max(np.abs(turns)) > 0.095


def test_top_approach_uses_live_ik_without_moving_the_grasp_or_lowering_clearance():
    from radcounter.isaac.robot.real_robots import handle_approach

    grip = np.array([2.4, -0.5, 0.75])
    for sign in (-1, 1):
        base = grip[:2] + [sign * 0.94, 0.0]

        def reachable(point, base=base):
            return np.linalg.norm(point[:2] - base) < 0.90 or point[2] <= 0.84

        path = handle_approach(grip, base, 0.14, reachable)
        assert len(path) == 2
        np.testing.assert_allclose(path[0], [2.4 + sign * 0.14, -0.50, 0.89])
        np.testing.assert_allclose(path[1], [2.4, -0.50, 0.83])
        np.testing.assert_array_equal(grip, [2.4, -0.5, 0.75])
        for solved in (True, False):
            high, = handle_approach(grip, base, 0.16, lambda _p, ok=solved: ok)
            np.testing.assert_allclose(high, [2.4, -0.5, 0.91])


def test_lula_uses_shared_articulation_limits_and_bounded_arm_moves():
    from xml.etree import ElementTree

    from radcounter.isaac.robot.arm_kinematics import arm_fraction, arm_steps, constrained_urdf

    xml = """<robot name="fixture">
        <joint type="revolute" name="j6">
            <limit lower="-0.0175" upper="3.7525" velocity="2.61" effort="12"/>
        </joint>
        <joint type="revolute" name="j4">
            <limit lower="-3.0718" upper="-0.0698" velocity="2.175" effort="87"/>
        </joint>
    </robot>"""
    physical = [
        dict(hasLimits=True, lower=-3.0, upper=0.08, maxVelocity=3.0, maxEffort=50.0),
        dict(hasLimits=True, lower=-0.08, upper=3.0, maxVelocity=2.1, maxEffort=720.0),
    ]
    output, efforts = constrained_urdf(xml, physical, {"j4": 0, "j6": 1})
    np.testing.assert_array_equal(efforts, [50.0, 12.0])
    root = ElementTree.fromstring(output)
    limits = {
        j.get("name"): [float(j.find("limit").get(k)) for k in ("lower", "upper", "velocity")]
        for j in root.findall("joint")
    }
    assert limits == {"j6": [-0.0175, 3.0, 2.1], "j4": [-3.0, -0.0698, 2.175]}
    physical[1]["upper"] = -1.0
    with pytest.raises(ValueError, match="incompatible"):
        constrained_urdf(xml, physical, {"j6": 1})
    delta = np.array([1.0, -2.0])
    speed = np.array([2.175, 2.1])
    for accel, jerk in [(15.0, 7500.0), (0.8, 7500.0), (15.0, 30.0)]:
        n = arm_steps(delta, speed, accel, jerk, 1 / 60)
        x = np.linspace(0.0, 1.0, n + 1)
        samples = arm_fraction(x)[:, None] * delta
        np.testing.assert_array_equal(samples[-1], delta)
        for order, limit in enumerate((speed, accel, jerk), 1):
            assert np.all(abs(np.diff(samples, n=order, axis=0)) * 60**order <= limit)


def test_loaded_turn_holds_the_pivot_under_lateral_wheel_drift(monkeypatch):
    from radcounter.isaac.planning.loaded_motion import TERRAIN_CARRY
    from radcounter.isaac.robot.mecanum import mecanum_joint_velocities
    from radcounter.isaac.robot.real_robots import RidgebackFrankaController

    timeline = SimpleNamespace(is_playing=lambda: True)
    monkeypatch.setitem(
        sys.modules, "omni.timeline", SimpleNamespace(get_timeline_interface=lambda: timeline)
    )
    pose = np.zeros(3)
    cmd = np.zeros(3)
    linear = np.zeros(3)
    yaw = np.zeros(3)
    turn_radii = []

    def step(_callback, frame):
        assert frame < 1500
        c, s = math.cos(pose[2]), math.sin(pose[2])
        linear[:2] = np.array([[c, -s], [s, c]]) @ cmd[:2]
        yaw[2] = cmd[2]
        if abs(cmd[2]) > 0.15:
            # A 180° turn without a position loop drifts about 12 cm.
            linear[1] -= 0.015
            turn_radii.append(np.linalg.norm(pose[:2]))
        pose[:2] += linear[:2] / 60
        pose[2] += yaw[2] / 60

    rover = SimpleNamespace(
        base_pose=lambda: pose.copy(),
        robot=SimpleNamespace(
            handles_initialized=True,
            get_linear_velocity=lambda: linear,
            get_angular_velocity=lambda: yaw,
            get_joint_velocities=lambda: mecanum_joint_velocities(cmd),
        ),
        controller=SimpleNamespace(switch_dof_control_mode=lambda *_args: None),
        _wheel_indices=np.arange(4),
        _drive_wheels=lambda x: np.copyto(cmd, x),
        _step=step,
        _emit_progress=lambda **_: None,
        _grasped_object_path="/World/Carrier",
        stop_base=lambda: None,
    )
    ok = RidgebackFrankaController.move_base(
        rover,
        (-1, 0, math.pi),
        tolerance=TERRAIN_CARRY.arrival_tolerance,
        _loaded_limits=TERRAIN_CARRY,
        _loaded_centerline_start=np.zeros(2),
        _loaded_guard=lambda p: "off path" if abs(p[1]) > TERRAIN_CARRY.cross_track_m else None,
    )
    assert ok and max(turn_radii) < 0.02
    assert np.linalg.norm(pose[:2] - [-1, 0]) <= TERRAIN_CARRY.arrival_tolerance
