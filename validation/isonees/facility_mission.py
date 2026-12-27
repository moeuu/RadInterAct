"""Two wheel-driven robots in independent service sites.

The imported building stays intact in collision and radiation. Two constructed
sites change the work surface, routes and equipment. No four-room walls are
inserted into the CAD. The cases use a position-gated ideal release.
"""

from __future__ import annotations

import argparse
import json
import traceback
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from intervention_transport import HERE, save

from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

ROOT = HERE.parents[1]
WALL = (-8.293, 0.0, 1.15)
STATION = (-11.8, 2.2, 0.1)
PLATE = (-14.6, 5.3, 0.0)
POST = (-13.4, 2.2, 0)
TREAT = ROOT / "configs/decontamination/concrete_surface.synthetic.yaml"
WORLD = ((-28.0, -30.0, -8.0), (28.0, 30.0, 65.0))


def make_shell(path, site, layout=None):
    from pxr import Sdf, Usd, UsdGeom, UsdLux, UsdPhysics
    from radcounter.isaac.robot.real_robots import _cube, _cylinder

    sd = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(sd, "/World")
    sd.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageUpAxis(sd, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(sd, 1.0)
    physics = UsdPhysics.Scene.Define(sd, "/World/PhysicsScene")
    physics.CreateGravityDirectionAttr((0, 0, -1))
    physics.CreateGravityMagnitudeAttr(9.81)
    UsdLux.DomeLight.Define(sd, "/World/Light").CreateIntensityAttr(1200.0)

    def solid(name, c, h, mat="concrete", axis=None):
        opts = dict(translate=c, color=(0.33, 0.41, 0.47) if mat == "steel" else (0.48, 0.5, 0.51))
        key = "/World/Plant/" + name
        if axis is None:
            obj = _cube(sd, key, half_scale=h, **opts)
        else:
            obj = _cylinder(sd, key, half_extent=h, axis=axis, **opts)
        for k, v in [("id", mat), ("mode", "solid")]:
            obj.CreateAttribute("rad:material:" + k, Sdf.ValueTypeNames.String).Set(v)

        return obj

    if layout and layout.code in ("A", "F"):
        layout.plant(sd, solid)
        sd.GetRootLayer().Save()
        return

    # Use the same closed triangle surface for wheel contact and radiation.
    # A 28 x 44 m nonuniformly scaled box gave up to 76 mm of spurious
    # wheel penetration in the first turn. Keep its exact physical dimensions.
    ground = UsdGeom.Mesh.Define(sd, "/World/Plant/Floor")
    ground.CreatePointsAttr(
        [(x, y, z) for z in (-0.4, 0.0) for x, y in ((-24, -22), (4, -22), (4, 22), (-24, 22))]
    )
    ground.CreateFaceVertexCountsAttr([3] * 12)
    ground.CreateFaceVertexIndicesAttr(
        [
            i
            for a, b, c, d in [
                (0, 3, 2, 1),
                (4, 5, 6, 7),
                (0, 1, 5, 4),
                (1, 2, 6, 5),
                (2, 3, 7, 6),
                (3, 0, 4, 7),
            ]
            for i in (a, b, c, a, c, d)
        ]
    )
    ground.CreateSubdivisionSchemeAttr("none")
    ground.CreateDisplayColorAttr([(0.48, 0.5, 0.51)])
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim()).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(ground.GetPrim()).CreateApproximationAttr("none")
    for k, v in (("id", "concrete"), ("mode", "solid")):
        ground.GetPrim().CreateAttribute("rad:material:" + k, Sdf.ValueTypeNames.String).Set(v)
    solid("West", (-23.0, 0, 2.0), (0.2, 20.0, 2.0))
    solid("North", (-10, 20, 2), (13, 0.2, 2))
    solid("South", (-10, -20, 2), (13, 0.2, 2))
    if layout:
        layout.plant(sd, solid)
    elif site == "gallery":
        solid("ServiceWall", (WALL[0] + 0.133, 0, 1.6), (0.13, 6.5, 1.6))
        for k, y in enumerate([-12.0, -9.0, -6.0, 6.0, 9.0, 12.0]):
            for i, x in enumerate([-18.35, -14.45]):
                solid(f"Pillar{k}_{i}", (x, y, 1.55), (0.24, 0.24, 1.55), "steel", "Z")
            solid(f"Overhead{k}", (-16.4, y, 2.75), (2.18, 0.18, 0.18), "steel", "X")
        for j, y in enumerate((-10.0, 7.8)):
            solid(f"Threshold{j}", (-16.4, y, 0.008), (1.68, 0.11, 0.008), "steel")
        solid("ValveRack", (-12, 9, 1.05), (1.0, 3.0, 1.05), "steel")
        solid("Pump", (-11, -8, 0.85), (1.0, 1.0, 0.85), "steel", "Z")
        solid("Bay", (-17.0, 3.3, 1.0), (0.6, 0.4, 1.0), "steel")
        for i, x in enumerate((-5.0, -8.0, -11.0)):
            solid(f"Bypass{i}", (x, -18.0, 1.0), (0.8, 0.45, 1.0), "steel")
    if site in ("vessel", "flat"):
        # Paired control. Preserve the central stand-off, envelope, material
        # and all other equipment. Only the target tank and deposit differ.
        solid(
            "Tank",
            (WALL[0] + 1.404, 0, 1.9),
            (1.4, 1.4, 1.9),
            "steel",
            "Z" if site == "vessel" else None,
        )
        for k, (x, y, r) in enumerate(
            [(-12, -10, 1.5), (-19, 5, 1.25), (-11, 10, 1.45), (-19, -8, 1.8), (-7.0, 6.6, 1.05)]
        ):
            solid(f"Vessel{k}", (x, y, 1.9), (r, r, 1.9), "steel", "Z")
        for k, y in enumerate((-5.5, 8.0, 11.0, 14.5)):
            solid(f"Pipe{k}", (-14.4, y, 3.1), (5.0, 0.22, 0.22), "steel", "X")
        solid("ControlBay", (-9.0, -5, 1.5), (0.12, 2.5, 1.5))
    sd.GetRootLayer().Save()


def preview_looks(stage, root):
    from pxr import Gf, Sdf, UsdShade

    if not stage.GetPrimAtPath(root + "/Looks"):
        return
    for name, rgb, metal in [
        ("backtire_m", (0.034, 0.037, 0.043), 0.0),
        ("Iron", (0.21, 0.22, 0.23), 0.7),
        ("Gold", (0.65, 0.36, 0.083), 0.7),
        ("logo_NVIDIA", (0.17, 0.19, 0.21), 0.0),
    ]:
        path = root + "/Looks/" + name
        prim = stage.GetPrimAtPath(path)
        if not prim:
            continue
        missing = False
        for child in prim.GetChildren():
            for attr in child.GetAttributes():
                if attr.GetTypeName() == Sdf.ValueTypeNames.Asset:
                    entry = attr.Get()
                    if (
                        entry
                        and str(entry.path).endswith((".png", "Gold.mdl", "Iron.mdl"))
                        and not entry.resolvedPath
                    ):
                        missing = True
        if not missing:
            continue
        # The two wheel visuals instance this material layer separately.
        # Only their visual nodes are expanded, never the wheel colliders.
        visual = stage.GetPrimAtPath(root)
        if visual.IsInstance():
            visual.SetInstanceable(False)
            prim = stage.GetPrimAtPath(path)
        for child in list(prim.GetChildren()):
            child.SetActive(False)
        for attr in prim.GetAttributes():
            if attr.GetName().startswith("outputs:mdl:"):
                attr.SetConnections([])
        shader = UsdShade.Shader.Define(stage, path + "/LocalPreview")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.68)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
        UsdShade.Material(prim).CreateSurfaceOutput().ConnectToSource(
            shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        )


def prepare(app, args, folder):
    import omni.usd
    from pxr import UsdGeom
    from radcounter.isaac.robot.real_robots import (
        RealRobotAssetConfig,
        add_real_robot_references,
        author_real_robot_task_scene,
        author_surface_deposit,
        author_wall_contamination,
        author_wipe_station,
        create_decontamination_activity_map,
        enable_real_robot_extensions,
    )

    from radcounter.core.surface_decontamination import irregular_deposition_field
    from radcounter.core.system_profiles import resolve_system_selection

    enable_real_robot_extensions()
    for _ in range(20):
        app.update()
    layout = getattr(args, "layout", None)
    profile = resolve_system_selection(profile_id="fukushima-packbot")
    if args.site == "building":
        if not args.building or not args.building.is_file():
            raise FileNotFoundError("converted CAD required")
        file = args.building
    else:
        file = folder / "plant.usda"
        make_shell(file, args.site, layout)
    ctx = omni.usd.get_context()
    if not ctx.open_stage(str(file)):
        raise RuntimeError("stage unavailable")
    for _ in range(24):
        app.update()
    stage = ctx.get_stage()
    # Only this in-memory session receives mobile equipment and sources.
    stage.SetEditTarget(stage.GetSessionLayer())
    bench = getattr(args, "benchmark", False)
    cfg = RealRobotAssetConfig(
        countermeasure_spawn_m=(-16.7, -5.7, 0.0) if bench else (-4.0, -16.0, 0.0),
        measurement_spawn_m=(-16.48, -4.4, 0.0) if bench else (-5.0, 16.0, 0.0),
        decon_workbench_center_m=WALL,
        shield_initial_position_m=PLATE,
        include_validation_facility=False,
        lightweight_screen=True,
    )
    if layout:
        cfg = replace(
            cfg,
            countermeasure_spawn_m=layout.rover,
            measurement_spawn_m=layout.car,
            decon_workbench_center_m=layout.wall,
            shield_initial_position_m=layout.rack,
        )
    add_real_robot_references(
        stage, config=cfg, include_measurement=True, assets_root=args.asset_root
    )
    if bench or getattr(args, "movie", None):
        # Keep all edits confined to this session. The small lab installation
        # lacks two vendor MDLs and five robot decal / tire images.
        for suffix in ("", "/wheel_left/visual", "/wheel_right/visual"):
            preview_looks(stage, cfg.measurement_root + suffix)
    for _ in range(100):
        app.update()
    path = create_decontamination_activity_map(folder / "map.npz")
    author_real_robot_task_scene(stage, path, TREAT, config=cfg)
    author_wipe_station(stage, profile)
    # Retain all six walls in the surveys. The top slides aside at release.
    # The logical gate is the clear section of the *actual* 0.8-mm steel case.
    zone = stage.GetPrimAtPath("/World/DisposalZone")
    zone.RemoveProperty("rad:disposal:wipeReceiver")
    zone.SetTypeName("Cube")
    UsdGeom.Cube(zone).CreateSizeAttr(0.1784)
    UsdGeom.Imageable(zone).MakeInvisible()
    if layout:
        layout.equip(stage, cfg, path, TREAT, args.seed)
    elif args.site == "vessel":
        from pxr import Sdf

        if getattr(args, "fixed_strokes", False):
            # Copy only the command limits from the flat geometry before
            # replacing it with the *only* visible and collidable deposit.
            flat = UsdGeom.Mesh(stage.GetPrimAtPath(cfg.decon_surface_path))
            args.command_bounds = np.asarray(flat.GetExtentAttr().Get(), dtype=float)

        def curved(uv):
            theta = uv[:, 0] / 1.4
            return np.c_[
                WALL[0] + 1.4 * (1 - np.cos(theta)), 1.4 * np.sin(theta), WALL[2] + uv[:, 1]
            ]

        stage.RemovePrim(cfg.decon_surface_path)
        field = irregular_deposition_field().reshape(28, 48)
        p = author_surface_deposit(
            stage,
            cfg.decon_surface_path,
            curved,
            (0.72, 0.56),
            field,
            path,
            (0.32, 0.36, 0.4),
            treatment_model_path=TREAT,
        )
        p.CreateAttribute("rad:decon:surfaceOrientation", Sdf.ValueTypeNames.String).Set(
            "vertical_x"
        )
    if args.site == "gallery":
        for j, y in enumerate((-2.6, 4.4)):
            field = irregular_deposition_field(rng=np.random.default_rng(32459 + j)).reshape(28, 48)
            data = create_decontamination_activity_map(
                folder / f"other{j}.npz", total_activity_bq=(3 + j) * 1e6, deposition_field=field
            )
            author_wall_contamination(
                stage,
                f"/World/Other{j}",
                (WALL[0], y, 0.95 + j * 0.38),
                data,
                TREAT,
                deposition_field=field,
            )
    if args.site == "building":
        from scripts.run_gui_validation import _light_imported_work_area

        _light_imported_work_area(stage, profile)
    for _ in range(52):
        app.update()
    return cfg, stage


def setup(app, args, folder, *, controller=None, tool=None, exchange=None):
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleArticulation
    from isaacsim.robot.wheeled_robots.robots import WheeledRobot
    from radcounter.isaac.robot import (
        ContactDrivenDecontaminator,
        DecontaminationConfig,
        NovaCarterController,
        RidgebackFrankaController,
    )
    from radcounter.isaac.runtime.simulation import RuntimeConfiguration

    from scripts.run_gui_validation import _GuiStepper

    cfg, stage = prepare(app, args, folder)
    if exchange is not None:
        exchange.author(stage, cfg)
    if getattr(args, "wheel_reports", False):
        from wheel_observer import enable_reports

        enable_reports(stage, cfg.countermeasure_articulation)
    world = World(stage_units_in_meters=1.0, physics_dt=1 / 60, rendering_dt=1 / 60)
    arm = world.scene.add(SingleArticulation(cfg.countermeasure_articulation, name="service"))
    car = world.scene.add(
        WheeledRobot(
            prim_path=cfg.measurement_articulation,
            name="patrol",
            wheel_dof_names=list(NovaCarterController.wheel_names),
        )
    )
    world.reset()
    for _ in range(100):
        world.step(render=False)
    step = _GuiStepper(app, 0.0, world)
    step.physics_only = True
    rover = (controller or RidgebackFrankaController)(stage, step, config=cfg, articulation=arm)
    carter = NovaCarterController(stage, step, config=cfg, articulation=car)
    carter.set_initial_pose(cfg.measurement_spawn_m)
    handler = (tool or ContactDrivenDecontaminator)(
        stage,
        cfg.decon_tool_path if exchange is None else exchange.pads[0],
        cfg.decon_surface_path,
        DecontaminationConfig(
            footprint_points_local_m=tuple(
                (float(u), float(v), 0.0)
                for u in np.linspace(-0.085, 0.085, args.rays)
                for v in np.linspace(-0.065, 0.065, args.rays)
            ),
            treatment_axis_local=(0.0, 0.0, 1.0),
            max_contact_distance_m=0.045,
            max_surface_speed_m_s=0.35,
            transfer_mode="carry_to_waste",
            random_seed=args.seed,
        ),
    )
    handler.prepare_wipe_receiver()
    if exchange is not None:
        exchange.connect(handler, rover)
    cfg_data = RuntimeConfiguration.from_json(
        ROOT / "configs/scenarios/vertical_slice.runtime.json"
    )
    return cfg, stage, world, step, rover, carter, handler, cfg_data


def run(app, args, folder):
    from pxr import Gf
    from radcounter.isaac.robot.real_robots import _world_pose
    from radcounter.isaac.runtime.simulation import IsaacRadiationSimulation

    cfg, stage, world, step, rover, carter, handler, cfg_data = setup(app, args, folder)
    model = MultipleScatterModel(histories=4096, seed=96487, workers=2, world_bounds_m=WORLD)
    sim = IsaacRadiationSimulation(stage, replace(cfg_data, buildup_model=model))
    solids = sim.transport._geometry.values()
    faces = sum(len(r.local_triangles) for r in solids)
    if args.site == "building" and faces < 2310913:
        raise ValueError("missing resident CAD")
    events = []
    poses = []
    measurements = []
    path = []
    stages = []
    status = "ready"
    rng = np.random.default_rng(50111 + args.seed)
    started = perf_counter()
    endpoints = ((-9.5, -1.8, 1.15), (-11.8, 2.2, 1.1), (-15.0, 2.2, 0.8))
    held = stage.GetPrimAtPath(handler.pad_source_path)
    case = stage.GetPrimAtPath(handler.config.waste_source_path)

    view = None
    if args.movie:
        from mission_view import MissionView

        view = MissionView(world, sim, args.movie, args.site)

    def shot(description, angle):
        if view:
            view.track(description, angle)

    def note(name, *details):
        nonlocal status
        status = name
        events.append([name, int(world.current_time_step_index), *details])
        print("MISSION", events[-1], flush=True)

    def record():
        tick = int(world.current_time_step_index)
        move = _world_pose(stage, cfg.measurement_articulation)[0]
        screen, q = _world_pose(stage, cfg.shield_path)
        pose = rover.base_pose()
        pad = _world_pose(stage, handler.pad_source_path)[0]
        inventory = [
            handler.activity_bq.sum(),
            held.GetAttribute("rad:source:activityBq").Get(),
            case.GetAttribute("rad:source:activityBq").Get(),
        ]
        if abs(sum(inventory) - 20e6) > 1e-4:
            raise ValueError("unbalanced transfer")
        if poses and poses[-1][0] == tick:
            poses.pop()
        poses.append([tick, *move, *pose, *screen, *q, *pad, *inventory])
        if view:
            view.capture(poses[-1], measurements)

    def sample():
        handler.flush()
        sim.synchronize()
        mobile = sim._world_position(stage.GetPrimAtPath(cfg.detector_path))
        xyz = np.vstack((mobile, endpoints))
        before = perf_counter()
        snap = sim.fixed_response_snapshot(xyz)
        elapsed = perf_counter() - before
        f = snap.source_cps
        return f + 2 * (1 - 1e-6 * f) / (1 + 2e-6), mobile, elapsed

    def survey(name):
        shot(
            *dict(
                before=("Baseline measurement", "mobile"),
                wiped=("Survey with loaded pad", "wipe"),
                collected=("Recovery survey", "release"),
                shielded=("Shield verification", "screen"),
                after=("Final measurement", "mobile"),
            )[name]
        )
        note(name)
        live = []
        for i in range(21):
            if i:
                for _ in range(60):
                    step.step()
            rate, xyz, elapsed = sample()
            live.append(rate)
            path.append([world.current_time_step_index, *xyz, *rate, elapsed])
        expected = np.sum(live, axis=0) - 0.5 * (live[0] + live[-1])
        measured = rng.poisson(expected)
        measurements.append(dict(stage=name, counts=measured.tolist(), expected=expected.tolist()))
        print("COUNTER", measurements[-1], flush=True)
        stages.append(handler.activity_bq.copy())

    def detect_drive(points):
        def timed():
            record()
            if world.current_time_step_index % 30 == 0:
                rate, xyz, elapsed = sample()
                path.append([world.current_time_step_index, *xyz, *rate, elapsed])

        step.before_step = timed
        for xy in points:
            motion = carter.navigate_to(xy)
            note("survey_drive", xy, motion.success, list(motion.final_position_m))
            if not motion.success:
                return False
        step.before_step = record
        return True

    def drive(points):
        for i, (x, y, yaw) in enumerate(points):
            # Use the ordinary transit tolerance, reserving 25 mm for the
            # actual manipulation pose. Final docking is along the normal.
            moved = rover.navigate_to(
                (x, y),
                yaw,
                tolerance_m=0.025 if i == len(points) - 1 and yaw is not None else 0.075,
            )
            note("transport", x, y, moved.success, rover.base_pose().tolist(), moved.message)
            if not moved.success:
                return False
        return True

    def mission():
        note("start", args.site, faces)
        if not rover.stow_arm().success:
            return "stow"
        aisle = [(-13.0, 15.7), (-16.32, 12.7), (-16.35, 4.7)]
        if args.site == "gallery":
            # Round the service bay before descending the narrow aisle.
            aisle.append((-15.40, 4.43))
        if not detect_drive([*aisle, (-15.7, 0.35), (-10.1, 0.35)]):
            return "survey"
        survey("before")
        shot("Clear the service route", "mobile")
        if not detect_drive([(-13.2, 0.2), (-16.4, -2.9)]):
            return "clear"
        shot("Approach the wall", "travel")
        if not drive(
            [
                (-12.0, -15.65, None),
                (-16.35, -12.2, None),
                (-16.35, -5.0, None),
                (-14.3, -1.25, None),
                (-10.6, -1.1, 0.0),
                (-9.74, 0.0, 0.0),
                (-9.043, 0.0, 0.0),
            ]
        ):
            return "docking"
        shot("Wipe the contaminated surface", "wipe")
        note("wiping")
        bounds = getattr(args, "command_bounds", None)
        # Supplying bounds reverses the lane order in the controller. The
        # second reversal restores the original bottom-to-top six passes.
        report = rover.execute_surface_decontamination(
            handler, 1.5, raster_bounds_world_m=bounds, reverse_raster=bounds is not None
        )
        note(
            "withdraw",
            bool(report.success),
            report.coverage_fraction,
            report.removed_activity_bq,
            report.failure_reason,
        )
        survey("wiped")
        if not report.success:
            return "contact"
        shot("Transport the loaded pad", "travel")
        if not rover.navigate_to((-9.8, 0), 0.0, keep_heading=True).success:
            return "backoff"
        if not rover.stow_arm().success:
            return "stow_loaded"
        # Finish the loaded approach along the receiver normal instead of
        # requiring the last pivot to settle exactly over the release pose.
        if not drive(
            [(-10.65, 0.25, None), (-13.48, 0.35, None), (-13.48, 2.2, 0.0), (-12.71, 2.2, 0.0)]
        ):
            return "carry"
        shot("Transfer to the receiver", "release")
        lid = stage.GetPrimAtPath("/World/DisposalStorage/WipeReceiver/CapA")
        offset = lid.GetAttribute("xformOp:translate")
        closed = offset.Get()
        offset.Set(closed + Gf.Vec3d(0, 0.24, 0))
        for x in (-12.18, -11.93):
            move = rover.move_hand(
                np.array([x, 2.2, 0.96]), (np.sqrt(0.5), 0, np.sqrt(0.5), 0), tolerance_m=0.02
            )
            note(
                "release_approach",
                move.success,
                _world_pose(stage, handler.pad_source_path)[0].tolist(),
            )
            if not move.success:
                return "wrist"
        try:
            deposited = handler.deposit_idealized_pad()
        except ValueError as exc:
            note("gate", str(exc))
            return "transfer"
        offset.Set(closed)
        note("deposited", deposited)
        survey("collected")
        shot("Approach the shield", "travel")
        if not rover.stow_arm().success:
            return "stow_empty"
        if not drive([(-13.5, 3.25, None), (-15.55, 3.95, None)]):
            return "staging"
        target = np.array(POST)
        pickup = np.asarray(PLATE) + [-0.96, 0, 0]
        dest = target + [-0.96, 0, 0]
        shot("Carry and place the lead sheet", "screen")
        placed = rover.execute_pick_and_place(
            cfg.shield_path,
            pickup,
            dest,
            pickup_base_yaw_rad=0.0,
            placement_base_yaw_rad=0.0,
            target_root_position_m=target,
        )
        note("placed", placed.success, placed.placement_error_m, placed.message)
        survey("shielded")
        if not placed.success:
            return "shield"
        shot("Back away from the shield", "screen")
        # Clear the released frame along the achieved heading instead of
        # turning to face a waypoint behind the robot, then turning back.
        x, y, heading = rover.base_pose()
        reverse = np.array([x, y]) - 1.04 * np.array([np.cos(heading), np.sin(heading)])
        leave = rover.navigate_to(reverse, float(heading), keep_heading=True, tolerance_m=0.025)
        note("reverse", leave.success, rover.base_pose().tolist(), leave.message)
        if not leave.success:
            return "retreat"
        shot("Return to the inspection point", "mobile")
        if not detect_drive([(-13.2, 0.2), (-10.1, 0.35)]):
            return "return"
        survey("after")
        return "complete"

    step.before_step = record
    record()
    try:
        outcome = mission()
        record()
        if view:
            shot(
                "Survey complete" if outcome == "complete" else "Stopped during " + outcome,
                view.state,
            )
            view.capture(poses[-1], measurements, final=True)
    finally:
        step.before_step = None
        camera = view.finish() if view else {}
    p = np.asarray(poses)
    if not np.isfinite(p).all() or not np.all(np.diff(p[:, 0]) == 1):
        raise ValueError("motion tracking error")

    def distance(k):
        return float(np.linalg.norm(np.diff(p[:, k : k + 2], axis=0), axis=1).sum())

    info = dict(
        site=args.site,
        seed=args.seed,
        rays=args.rays,
        fixed_strokes=args.fixed_strokes,
        command_bounds=args.command_bounds.tolist() if args.fixed_strokes else None,
        events=events,
        measurements=measurements,
        outcome=outcome,
        mobile_m=distance(1),
        carrier_m=distance(4),
        faces=faces,
        elapsed_s=perf_counter() - started,
    )
    save(
        args.output,
        info=json.dumps(info, default=lambda a: a.item(), allow_nan=False),
        poses=p,
        response=np.asarray(path),
        residuals=np.asarray(stages),
        initial=handler.initial_activity_bq,
        **camera,
    )
    print("END", outcome, info["mobile_m"], info["carrier_m"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("site", choices=["building", "gallery", "vessel", "flat"])
    p.add_argument("output", type=Path)
    p.add_argument("--asset-root", required=True)
    p.add_argument("--movie", type=Path, help="Record the GUI on the dedicated X11 display")
    p.add_argument("--building", type=Path)
    p.add_argument("--seed", type=int, default=317)
    p.add_argument("--rays", type=int, default=17)
    p.add_argument(
        "--fixed-strokes",
        action="store_true",
        help="Use the flat tank command bounds on the curved tank",
    )
    args = p.parse_args()
    if args.fixed_strokes and args.site != "vessel":
        p.error("fixed strokes target the vessel")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    from isaacsim import SimulationApp

    app = SimulationApp(
        dict(
            headless=not bool(args.movie),
            disable_viewport_updates=not bool(args.movie),
            width=1280,
            height=720,
            window_width=1540,
            window_height=950,
            limit_cpu_threads=4,
            enable_crashreporter=False,
            extra_args=[
                "--/app/audio/enabled=false",
                "--/log/file=" + str(args.output.with_suffix(".kit.log")),
            ],
        )
    )
    try:
        with TemporaryDirectory() as td:
            run(app, args, Path(td))
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
