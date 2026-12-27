"""Fresh load-gated Isaac trials. Run once per layout, motion and seed.

Keep the source layout out of the motion policy. All source locations
are the same visible triangle centroids. Alternate activity weights can
then be scored from the actual per-triangle exposures, without simulating
new contacts or inferring missing exposure from the observation itself.
"""

from __future__ import annotations

import argparse
import json
import traceback
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from intervention_layouts import LAYOUTS, apply_layout, receiver
from sweep_design import Setting, select

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (317, 421, 557)
DOCK_Y = (0.785, 0.8, 0.815)
MOTIONS = ("full", "limited", "interrupted")
SUPPLEMENTS = ("slow", "fast", "obstructed")
SPEED_LIMIT = {"slow": 0.09, "fast": 0.32}
MEAN_LIMIT = {"slow": 0.045, "fast": 0.16}
WALL = (14.39, 0.80, 1.15)


def tasks():
    for layout in LAYOUTS:
        for motion in MOTIONS:
            for seed in SEEDS:
                yield layout, motion, seed
    for motion in SUPPLEMENTS:
        for seed in SEEDS:
            yield "blocked" if motion == "obstructed" else "rooms", motion, seed


def attempt(app, folder, args):
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleArticulation
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from radcounter.isaac.robot import (
        ContactDrivenDecontaminator,
        DecontaminationConfig,
        RealRobotAssetConfig,
        RidgebackFrankaController,
        add_real_robot_references,
        create_decontamination_activity_map,
        enable_real_robot_extensions,
    )
    from radcounter.isaac.robot.mecanum import author_ridgeback_wheels
    from radcounter.isaac.robot.real_robots import (
        _world_pose,
        author_dry_contact_wiping_tool,
        author_intervention_environment,
    )
    from radcounter.isaac.runtime.simulation import IsaacRadiationSimulation

    from scripts.run_gui_validation import _GuiStepper

    def note(*a):
        print("SWEEP", *a, flush=True)

    setup = select(args.study, args.seed) if args.study else Setting()
    if args.study:
        # Each Kit process runs one setting and then exits.
        from radcounter.isaac.robot import decontamination

        decontamination.PAD_SURFACE_GAP_M = setup.gap_mm / 1000
    enable_real_robot_extensions()
    for _ in range(20):
        app.update()
    ctx = omni.usd.get_context()
    # Removing an enclosing wall from an empty session layer would leave
    # its root-layer collider intact. Use the same isolated root as transport.
    fixture = folder / "facility.usda"
    fixture.write_bytes((ROOT / "assets/environments/radcounter_vertical_slice.usda").read_bytes())
    if not ctx.open_stage(str(fixture)):
        raise RuntimeError("missing four-room fixture")
    for _ in range(20):
        app.update()
    stage = ctx.get_stage()
    stage.SetEditTarget(stage.GetRootLayer())
    y = setup.dock_y if args.study else DOCK_Y[SEEDS.index(args.seed)]
    cfg = RealRobotAssetConfig(
        countermeasure_spawn_m=(12.94, y, 0.0),
        decon_workbench_center_m=WALL,
        shield_initial_position_m=(4.8, 2.8, 0.0),
    )
    assets = add_real_robot_references(
        stage, config=cfg, include_measurement=False, assets_root=args.asset_root
    )
    for _ in range(100):
        app.update()
    if not stage.GetPrimAtPath(cfg.panda_hand_path):
        raise RuntimeError(f"missing Franka hand in {assets}")
    path = create_decontamination_activity_map(folder / "panel.npz")
    author_intervention_environment(
        stage, path, ROOT / "configs/decontamination/concrete_surface.synthetic.yaml", config=cfg
    )
    if args.study and args.study.startswith("mixed/"):
        import mixed_deposits

        mixed_deposits.setup(stage, folder, setup.name)
    if setup.cells != 48:
        from radcounter.isaac.robot.real_robots import author_wall_contamination

        field = setup.grid()
        create_decontamination_activity_map(path, deposition_field=field)
        stage.RemovePrim(cfg.decon_surface_path)
        author_wall_contamination(
            stage,
            cfg.decon_surface_path,
            WALL,
            path,
            ROOT / "configs/decontamination/concrete_surface.synthetic.yaml",
            deposition_field=field,
        )
    apply_layout(stage, args.layout)
    # This experiment changes activity only. Keep the other radiological
    # bodies at their transport poses, including the initial drum height.
    paths = [cfg.shield_path, "/World/MovableObstacle", "/World/HiddenContaminatedDrum"]
    with np.load(ROOT / "validation/isonees/live_states.npz") as f:
        pose = f["initial_pose"][0]
    plate = stage.GetPrimAtPath(cfg.shield_path)
    plate.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*pose[:3]))
    UsdGeom.Xformable(plate).AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
        Gf.Quatd(pose[3], Gf.Vec3d(*pose[4:]))
    )
    for prop in paths:
        UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(prop)).CreateKinematicEnabledAttr(True)
    if args.layout == "open" and stage.GetPrimAtPath("/World/Environment/WallNorth"):
        raise RuntimeError("root-layer partition still present")
    author_ridgeback_wheels(stage, cfg.countermeasure_root)
    author_dry_contact_wiping_tool(stage, cfg)
    if setup.recovery == "traction":
        mat = UsdPhysics.MaterialAPI(
            stage.GetPrimAtPath(cfg.countermeasure_root + "/Mecanum/TreadMaterial")
        )
        mat.GetStaticFrictionAttr().Set(0.18)
        mat.GetDynamicFrictionAttr().Set(0.14)
    for _ in range(45):
        app.update()
    world = World(stage_units_in_meters=1.0, physics_dt=1 / setup.hz, rendering_dt=1 / 60)
    robot = world.scene.add(SingleArticulation(cfg.countermeasure_articulation, name="wipe_rover"))
    world.reset()
    substeps = setup.hz // 60
    np.testing.assert_allclose(world.get_physics_dt(), 1 / setup.hz, rtol=1e-5)
    for _ in range(90 * substeps):
        world.step(render=False)

    class ControlClock(_GuiStepper):
        def step(self, *, render=False):
            for _ in range(substeps):
                self.microstep()

        def microstep(self):
            super().step(render=False)

    stepper = ControlClock(app, 0.0, world)
    stepper.physics_only = True

    class Sweep(RidgebackFrankaController):
        def _step(self, callback, frame):
            # Keep the position controller at 60 Hz. Measure the actual
            # impulses, contact time and removal on every PhysX substep.
            if substeps == 1:
                return super()._step(callback, frame)
            for _ in range(substeps):
                self.stepper.microstep()
                self._observe_arm()
                if callback is not None:
                    callback(1 / setup.hz, frame)

        def execute_decontamination(self, handler, hand_waypoints_m, **kw):
            way = np.array(hand_waypoints_m)
            assert way.shape == (12, 3)
            if args.motion == "limited":
                # Re-scan the accessible side without changing the surface.
                way[:, 1] = np.minimum(way[:, 1], 0.74)
            if args.motion == "obstructed":
                bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
                edge = bounds.ComputeWorldBound(stage.GetPrimAtPath("/World/ServiceBracket"))
                way[:, 1] = np.minimum(way[:, 1], edge.ComputeAlignedRange().GetMin()[1] - 0.15)
            if args.motion == "interrupted":
                way = way[:6]  # command withdrawal after lane three
            kw["max_waypoint_speed_m_s"] = SPEED_LIMIT.get(args.motion, 0.20)
            kw["loaded_traverse_m_s"] = MEAN_LIMIT.get(args.motion, 0.10)
            if args.study:
                if getattr(self, "retry", False):
                    # Return from the upper end on the second pass.
                    last = Setting(hi=0.85 if setup.recovery == "bracket" else 1.020225)
                    way = last.path(way)[::-1].copy()
                else:
                    way = setup.path(way)
                    if setup.recovery == "withdraw":
                        way = way[:4]
                kw["max_waypoint_speed_m_s"] = 2 * setup.mean
                kw["loaded_traverse_m_s"] = setup.mean
            self.commanded = way.copy()
            return super().execute_decontamination(handler, way.tolist(), **kw)

    if args.study and args.study.startswith("mixed/"):
        return mixed_deposits.experiment(
            args,
            stage,
            world,
            stepper,
            RidgebackFrankaController(stage, stepper, config=cfg, articulation=robot),
            cfg,
        )
    rover = Sweep(stage, stepper, config=cfg, articulation=robot)
    note("start", rover.base_pose())
    if not rover.stow_arm().success:
        raise RuntimeError("unable to stow before docking")
    slip = {}
    if setup.recovery == "traction":
        from sweep_design import wheel_trial

        slip = wheel_trial(rover, robot, stepper)
        note("low traction", slip)
    dock = rover.navigate_to((13.64, y), 0.0, tolerance_m=0.025, keep_heading=True)
    note("dock", dock.success, rover.base_pose())
    if not dock.success:
        raise RuntimeError("failed docking: " + dock.message)
    parked = rover.base_pose().copy()

    def objects():
        return np.array([np.concatenate(_world_pose(stage, p)) for p in paths])

    before = objects()
    np.testing.assert_allclose(before[0], pose, atol=2e-6)
    np.testing.assert_allclose(before[2, :3], [2.4, 0, 0.55], atol=2e-6)
    sample = []
    active = []
    transfers = []

    pad_frames = []

    class LogContact(ContactDrivenDecontaminator):
        def _tool_samples(self):
            if not setup.face_sampling:
                return super()._tool_samples()
            from sweep_design import projected_footprint

            tool = stage.GetPrimAtPath(self.tool_path)
            self.frame = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(tool))
            return projected_footprint(centroids, self.frame)

        def tick(self, dt_s, simulation_step):
            previous = self.activity_bq.copy() if args.carry else None
            center = self._previous_center
            result = super().tick(dt_s, simulation_step)
            if setup.face_sampling:
                pad_frames.append(self.frame.copy())
            speed = 0.0 if center is None else np.linalg.norm(self._previous_center - center) / dt_s
            if previous is not None:
                # Retain the sparse actual transfer history for the moving
                # pad comparison, independent of the detector response.
                moved = previous - self.activity_bq
                when = int(world.current_time_step_index)
                transfers.extend((when, k, moved[k]) for k in np.flatnonzero(moved))
            active.append(
                (
                    int(world.current_time_step_index),
                    result.accepted_contacts,
                    result.pad_normal_force_n,
                    result.pad_total_force_n,
                    result.cumulative_removed_activity_bq,
                    result.activity_balance_error_bq,
                    speed,
                )
            )
            return result

    handler = LogContact(
        stage,
        cfg.decon_tool_path,
        cfg.decon_surface_path,
        DecontaminationConfig(
            footprint_points_local_m=tuple(
                (float(u), float(v), 0.0)
                for u in np.linspace(-0.085, 0.085, setup.rays)
                for v in np.linspace(-0.065, 0.065, setup.rays)
            ),
            treatment_axis_local=(0.0, 0.0, 1.0),
            max_contact_distance_m=0.045,
            max_surface_speed_m_s=0.35,
            transfer_mode="carry_to_waste" if args.carry else "transfer_to_waste",
            random_seed=args.seed,
        ),
    )
    handler.prepare_wipe_receiver()
    assert handler.pad_contact is not None
    if setup.fixed_efficiency:
        # The spatial draw of a per-face coefficient would otherwise change
        # with the discretization; hold this synthetic parameter constant.
        handler.truth_efficiency[:] = handler.treatment_model.dry_contact.efficiency_mean
    np.testing.assert_array_equal(
        handler.triangle_indices, np.arange(2 * np.count_nonzero(setup.grid()))
    )
    panel = UsdGeom.Mesh.Get(stage, cfg.decon_surface_path)
    vertices = np.asarray(panel.GetPointsAttr().Get(), dtype=float)
    faces = np.asarray(panel.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    # These vertices are authored in world coordinates.
    np.testing.assert_allclose(
        np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(panel.GetPrim())),
        np.eye(4),
        atol=1e-9,
    )
    centroids = vertices[faces].mean(1)
    initial = handler.activity_bq.copy()
    waste = stage.GetPrimAtPath(handler.config.waste_source_path)
    np.testing.assert_allclose(
        IsaacRadiationSimulation._world_position(waste), receiver(args.layout)
    )
    pad = stage.GetPrimAtPath(handler.pad_source_path) if args.carry else None

    bodies = [
        cfg.countermeasure_articulation,
        *[cfg.countermeasure_root + f"/panda_link{i}" for i in range(8)],
        cfg.panda_hand_path,
        cfg.decon_tool_path,
    ]
    poses = []

    def record():
        # Called before the NEXT step, after the preceding contact callback.
        i = int(world.current_time_step_index)
        if sample and sample[-1][0] == i:
            sample.pop()
            if setup.pose_trace:
                poses.pop()
        if setup.pose_trace:
            poses.append([np.concatenate(_world_pose(stage, path)) for path in bodies])
        p = IsaacRadiationSimulation._world_position(
            pad or stage.GetPrimAtPath(cfg.decon_tool_path)
        )
        stored = float(waste.GetAttribute("rad:source:activityBq").Get())
        held = float(pad.GetAttribute("rad:source:activityBq").Get()) if pad else 0.0
        wall = float(handler.activity_bq.sum())
        if min(held, stored, wall) < 0 or abs(held + stored + wall - initial.sum()) > 1e-4:
            raise RuntimeError("wall, pad, receiver do not conserve activity")
        sample.append((i, *p, wall, held, stored))
        if view:
            show()

    view = None
    camera = {}

    def show(final=False):
        if view:
            step = int(world.current_time_step_index)
            view.capture(
                (
                    step,
                    float(handler.activity_bq.sum()),
                    float(waste.GetAttribute("rad:source:activityBq").Get()),
                ),
                survey.obs,
                final=final,
            )

    recovery = {}
    survey = None
    if setup.recovery:
        from sweep_design import RecoverySurvey

        survey = RecoverySurvey(stage, handler, stepper, world, args.layout, args.seed)
        if args.movie:
            from mission_view import RecoveryView

            # The tool is already mounted during the initial survey. Keep
            # its physical pad and its visual geometry enabled together.
            rover.set_decon_tool_visible(True)
            view = RecoveryView(world, survey.sim, args.movie, "withdraw")
            view.track("Baseline measurement", "before")
            stepper.before_step = show
        baseline = survey.measure("baseline")
        if view:
            view.track("First wipe   /   tool withdraws after two lanes", "pass")
        recovery = dict(odometry=slip, observations=survey.obs)
    stepper.before_step = record
    started = perf_counter()
    report = rover.execute_surface_decontamination(handler, 1.5)
    elapsed = perf_counter() - started
    record()
    note(
        "treatment",
        report.success,
        report.failure_reason,
        report.coverage_fraction,
        report.removed_activity_bq,
        rover.base_pose(),
    )
    milestones = {"start": sample[0][0], "withdrawn": sample[-1][0]}
    attempts = []
    residuals = []
    if survey is not None and not args.carry:
        attempts.append(asdict(report))
        residuals.append(handler.activity_bq.copy())
        if view:
            view.track("Re-measure the wall", "check")
        measured = survey.measure("first")
        recovery["triggered"] = bool(measured[0] > 0.6 * baseline[0])
        if recovery["triggered"]:
            if view:
                view.track("Count exceeds target   /   second wipe", "retry")
            rover.retry = True
            report = rover.execute_surface_decontamination(handler, 1.5)
            attempts.append(asdict(report))
            residuals.append(handler.activity_bq.copy())
            if view:
                view.track("Verification measurement", "verify")
            measured = survey.measure("second")
        recovery["observed_target"] = bool(measured[0] <= 0.6 * baseline[0])
        record()
        if view:
            view.track(
                "Target reached" if recovery["observed_target"] else "Count still high", "end"
            )
            show(final=True)
            camera = view.finish()
    deposited = False
    if args.carry and report.success:
        # Back off with the pad withdrawn before folding the arm to turn.
        for x, yy, yaw, hold in [(13.01, y, 0.0, True), (12.90, -1.0, np.pi, False)]:
            move = rover.navigate_to((x, yy), yaw, tolerance_m=0.028, keep_heading=hold)
            note("travel", move.success, rover.base_pose(), move.message)
            if not move.success:
                raise RuntimeError("pad delivery: " + move.message)
            if hold and not rover.stow_arm().success:
                raise RuntimeError("cannot stow loaded pad")
        milestones["arrived"] = int(world.current_time_step_index)
        q = np.sqrt(0.5)
        # The IK target is the wrist, not the active point on the pad.
        # Aim inside the opening with clearance for the tracking tolerance.
        for x in (12.40, 12.15):
            move = rover.move_hand(np.array([x, -1.0, 0.98]), (q, 0.0, -q, 0.0), tolerance_m=0.022)
            note(
                "over receiver",
                move.success,
                move.position_error_m,
                IsaacRadiationSimulation._world_position(pad),
            )
            if not move.success:
                raise RuntimeError("arm failed to enter storage")
            if setup.recovery == "drop" and x == 12.40:
                try:
                    handler.deposit_idealized_pad()
                except ValueError as exc:
                    if "outside receiver" not in str(exc):
                        raise
                    recovery["rejected"] = str(exc)
                    recovery["rejected_tick"] = int(world.current_time_step_index)
                    survey.measure("failed_release")
                else:
                    raise ValueError("release unexpectedly accepted during failure contrast")
        record()
        delivered = handler.deposit_idealized_pad()
        np.testing.assert_allclose(delivered, report.removed_activity_bq)
        milestones["released"] = int(world.current_time_step_index)
        deposited = True
        if survey is not None:
            survey.measure("after_release")
        for _ in range(120):
            stepper.step()
        record()
    stepper.before_step = None
    after = objects()
    collateral = np.linalg.norm(after[:, :3] - before[:, :3], axis=1)
    if max(collateral) > 0.01:
        raise RuntimeError("unintended object displacement")
    trace = np.array(sample)
    if not np.isfinite(trace).all() or not np.all(np.diff(trace[:, 0]) == 1):
        raise ValueError("incomplete physics clock")
    if args.carry:
        inventory = np.zeros_like(initial)
        for _, k, amount in transfers:
            inventory[k] += amount
        np.testing.assert_allclose(inventory, initial - handler.activity_bq, atol=1e-6)
    kappa = handler.treatment_model.dry_contact.rate_constant_s_inv
    np.testing.assert_allclose(
        handler.activity_bq,
        initial * np.exp(-kappa * handler.truth_efficiency * handler.exposure),
        atol=1e-5,
        rtol=1e-9,
    )
    info = dict(
        recovery=recovery,
        attempts=attempts,
        study=args.study,
        setting=asdict(setup) if args.study else None,
        wall_time_s=elapsed,
        layout=args.layout,
        motion=args.motion,
        seed=args.seed,
        command_limit=2 * setup.mean if args.study else SPEED_LIMIT.get(args.motion, 0.20),
        mean_limit=setup.mean if args.study else MEAN_LIMIT.get(args.motion, 0.10),
        deposited=deposited,
        ms=milestones,
        robot=assets["countermeasure_usd"].split("/Isaac/")[-1],
        report=asdict(report),
        dock=parked.tolist(),
        collateral_m=collateral.tolist(),
    )
    result = dict(
        info=json.dumps(info, default=lambda x: x.item(), allow_nan=False),
        initial=initial,
        centroids=centroids,
        remaining=handler.activity_bq,
        exposure=handler.exposure,
        efficiency=handler.truth_efficiency,
        kappa=kappa,
        dwell=handler.verified_contact_dwell_s,
        treatment=np.asarray(active).reshape(-1, 7),
        transfers=np.asarray(transfers, dtype=float).reshape(-1, 3),
        clock=trace,
        targets=rover.commanded,
        settled_before=before,
        settled_after=after,
        **camera,
    )
    if setup.face_sampling:
        result.update(
            pad_frames=np.array(pad_frames),
            triangles=vertices[faces],
            min_dwell_s=handler.minimum_tool_dwell_s,
        )
    if residuals:
        result.update(residuals=np.stack(residuals))
    if setup.pose_trace:
        result.update(body_poses=np.asarray(poses), bodies=bodies)
    part = args.output.with_suffix(".part.npz")
    np.savez_compressed(part, **result)
    part.replace(args.output)
    note("saved", args.output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--layout", choices=(*LAYOUTS, "blocked"), required=True)
    p.add_argument("--motion", choices=(*MOTIONS, *SUPPLEMENTS), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--study", help="Opt-in physical contrast. See sweep_design.py")
    p.add_argument("--asset-root")
    p.add_argument("--carry", action="store_true")
    p.add_argument("--movie", type=Path, help="Record the live interrupted-wipe demonstration")
    args = p.parse_args()
    if args.movie and (args.study != "recovery/withdraw" or args.layout != "rooms" or args.carry):
        p.error("the recorded rework comparison uses recovery/withdraw in rooms")
    if args.carry and args.layout != "near":
        p.error("the delivery route needs the near receiver")
    if args.study:
        select(args.study, args.seed)
    elif (args.layout, args.motion, args.seed) not in tasks():
        p.error("undeclared combination")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": not bool(args.movie),
            "width": 1280,
            "height": 720,
            "window_width": 1540,
            "window_height": 950,
            "enable_crashreporter": False,
            "disable_viewport_updates": not bool(args.movie),
            "limit_cpu_threads": 4,
            "extra_args": [
                "--/app/audio/enabled=false",
                "--/log/file=" + str(args.output.with_suffix(".kit.log")),
            ]
            if args.study
            else ["--/app/audio/enabled=false"],
        }
    )
    try:
        with TemporaryDirectory() as work:
            attempt(app, Path(work), args)
    except Exception:
        # Kit shutdown can terminate the interpreter before Python emits
        # an uncaught exception. Keep the failed operation visible.
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
