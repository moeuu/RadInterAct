"""Articulated placement branches. Preserve pose histories and failed attempts.

Use a real pickup, route, release and withdrawal for each branch. The 50 mm
benchmark with 2.2 kg simulated mass is only the historical control.
"""

from __future__ import annotations

import argparse
import json
import traceback
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rolling_shield
from intervention_transport import HERE, save
from radcounter.isaac.robot.payloads import BoxPart, mass_properties, screen_parts

ROOT = HERE.parents[1]
HOME = (4.8, 2.8, 0.0)
TARGETS = {
    "park": HOME,
    "store": (-1.56, 0.91, 0.0),
    "wall": (5.0865, 0.27334, 0.0),
    "close": (-0.87, 0.52, 0.0),
    "edge": (-1.56, 1.26, 0.0),
}
GRASP = (-0.24, 0.0, 0.59)
SECOND = "/World/SecondSheet"


def add_sheet(stage, source):
    """A separate rigid frame, cut from the same stock and grasped separately."""
    from pxr import Gf, Sdf

    layer = stage.GetEditTarget().GetLayer()
    if stage.GetPrimAtPath(SECOND) or not Sdf.CopySpec(layer, source, layer, SECOND):
        raise ValueError("cannot create a second frame")
    panel = stage.GetPrimAtPath(SECOND)
    panel.GetAttribute("xformOp:translate").Set(Gf.Vec3d(4.8, 1.55, 0.0))
    return panel


def parts(kind):
    if kind in rolling_shield.KINDS:
        return rolling_shield.assembly(kind)
    pieces = list(screen_parts(GRASP))
    if kind == "foil":
        return tuple(pieces)
    if kind == "small":
        # The same carrier and feet, with a thicker patch over the tie.
        pieces[0] = BoxPart("Plate", "lead", (0.00125, 0, 0.55), (0.0025, 0.24, 0.26))
        return tuple(pieces)
    if kind == "twin":
        # Two lead facings on one frame with a 0.2 mm air gap.
        pieces[0] = BoxPart("Plate", "lead", (0.000125, 0, 0.55), (0.00025, 0.44, 0.70))
        pieces.append(BoxPart("Layer", "lead", (0.000575, 0, 0.55), (0.00025, 0.44, 0.70)))
        # Short peripheral steel clips retain the second layer.
        for sign in [-1, 1]:
            pieces.append(
                BoxPart(
                    f"Clip{sign + 1}", "steel", (0.00035, 0.221 * sign, 0.55), (0.0007, 0.002, 0.70)
                )
            )
        return tuple(pieces)
    raise ValueError(kind)


def configure(stage, cfg, kind):
    from pxr import UsdPhysics
    from radcounter.isaac.robot.payloads import set_inertia
    from radcounter.isaac.robot.real_robots import _author_box_parts

    panel = stage.GetPrimAtPath(cfg.shield_path)
    if kind in ("small", "twin"):
        body = parts(kind)
        stage.RemovePrim(cfg.shield_path + "/Plate")
        _author_box_parts(
            stage,
            cfg.shield_path,
            [p for p in body if p.name in ("Plate", "Layer") or p.name.startswith("Clip")],
        )
        set_inertia(UsdPhysics.MassAPI(panel), body)
        panel.GetAttribute("rad:shield:thicknessM").Set(
            sum(p.size[0] for p in body if p.material == "lead")
        )
    mass = UsdPhysics.MassAPI(panel).GetMassAttr().Get()
    if kind != "benchmark":
        np.testing.assert_allclose(mass, mass_properties(parts(kind))[0], rtol=1e-6)
    return float(mass)


def report_payload(path, args, trace, stats, report, retreat, notes, mass):
    t = np.array(trace)
    if not np.isfinite(t).all() or not np.all(np.diff(t[:, 0]) == 1):
        raise ValueError("non-finite or incomplete handling trace")
    # tick, xy/yaw, payload xyz+wxyz, held, wheel vx/vy/omega estimates
    displacement = np.diff(t[:, 1:3], axis=0)
    yaw = t[:-1, 3]
    world = np.stack(
        [
            np.cos(yaw) * t[:-1, 12] - np.sin(yaw) * t[:-1, 13],
            np.sin(yaw) * t[:-1, 12] + np.cos(yaw) * t[:-1, 13],
        ],
        1,
    )
    travel = np.linalg.norm(displacement, axis=1)
    underway = travel > 0.0005
    err = np.linalg.norm(60 * displacement - world, axis=1)
    up = 1 - 2 * (t[:, 8] ** 2 + t[:, 9] ** 2)
    dx = np.linalg.norm(t[-1, 4:7] - TARGETS["store" if args.recover else args.goal])
    data = dict(
        goal=args.goal,
        kind=args.kind,
        aligned=args.aligned,
        axial=args.axial,
        seed=args.seed,
        notes=notes,
        mass_kg=mass,
        placed=bool(report.success if report else args.goal == "park"),
        phases=list(report.phases if report else []),
        reason=report.message if report else "parked",
        distance_m=travel.sum(),
        seconds=(t[-1, 0] - t[0, 0]) / 60,
        retreat=bool(retreat),
        reached=bool(dx <= 0.05 and up[-1] > 0.98 and not t[-1, 11]),
        grasp_error_m=report.grasp_distance_m if report else None,
        placement_error_m=dx,
        final_up=up[-1],
        min_up=up.min(),
        tilt_deg=np.rad2deg(np.arccos(np.clip(up.min(), -1, 1))),
        wheel_disagreement_p95_m_s=np.quantile(err[underway], 0.95) if underway.any() else 0.0,
        telemetry=asdict(stats.summary()),
    )
    if args.sequence:
        second_up = 1 - 2 * (t[:, 19] ** 2 + t[:, 20] ** 2)
        secondary = np.linalg.norm(t[-1, 15:18] - TARGETS["store"])
        data.update(
            second_error_m=secondary,
            second_min_up=second_up.min(),
            second_position=t[-1, 15:18].tolist(),
            second_target="store",
            reached=bool(data["reached"] and secondary <= 0.05 and second_up[-1] > 0.98),
        )
    print(
        "HANDLED",
        data["kind"],
        data["goal"],
        data["placed"],
        data["reached"],
        data["reason"],
        data["placement_error_m"],
        data["retreat"],
        data["seconds"],
        flush=True,
    )
    save(path, trace=t, info=json.dumps(data, allow_nan=False, default=lambda x: x.item()))


def execute(app, folder, args):
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleArticulation
    from pxr import UsdPhysics
    from radcounter.isaac.robot.mecanum import author_ridgeback_wheels, mecanum_wheel_odometry
    from radcounter.isaac.robot.physx_telemetry import PhysxManipulationTelemetry
    from radcounter.isaac.robot.real_robots import (
        RealRobotAssetConfig,
        RidgebackFrankaController,
        _world_pose,
        add_real_robot_references,
        author_dry_contact_wiping_tool,
        author_intervention_environment,
        create_decontamination_activity_map,
        enable_real_robot_extensions,
    )

    from scripts.run_gui_validation import _GuiStepper

    enable_real_robot_extensions()
    for _ in range(20):
        app.update()
    ctx = omni.usd.get_context()
    file = folder / "facility.usda"
    file.write_bytes((ROOT / "assets/environments/radcounter_vertical_slice.usda").read_bytes())
    if not ctx.open_stage(str(file)):
        raise RuntimeError("No facility")
    for _ in range(24):
        app.update()
    stage = ctx.get_stage()
    stage.SetEditTarget(stage.GetRootLayer())
    rolling = args.kind in rolling_shield.KINDS
    if args.aligned and not rolling:
        raise ValueError("alignment applies to rolling assemblies")
    base, payload = rolling_shield.BASE, rolling_shield.START
    if args.aligned:
        base, payload = (base[0], 0.892, 0.0), (payload[0], 0.892, 0.0)
    cfg = RealRobotAssetConfig(
        countermeasure_spawn_m=base if rolling else (3.4, 2.35, 0.0),
        shield_initial_position_m=payload if rolling else HOME,
        lightweight_screen=args.kind != "benchmark",
    )
    add_real_robot_references(
        stage, config=cfg, include_measurement=False, assets_root=args.asset_root
    )
    for _ in range(70):
        app.update()
    author_intervention_environment(
        stage,
        create_decontamination_activity_map(folder / "wall.npz"),
        ROOT / "configs/decontamination/concrete_surface.synthetic.yaml",
        config=cfg,
    )
    mass = (
        rolling_shield.wheels(stage, cfg.shield_path, args.kind, payload)
        if rolling
        else configure(stage, cfg, args.kind)
    )
    if args.sequence:
        if (args.kind, args.goal) != ("foil", "close") or args.recover:
            raise ValueError("sequence requires foil close")
        other = add_sheet(stage, cfg.shield_path)
        np.testing.assert_allclose(UsdPhysics.MassAPI(other).GetMassAttr().Get(), mass)
    for name in ("/World/MovableObstacle", "/World/HiddenContaminatedDrum"):
        UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(name)).CreateKinematicEnabledAttr(True)
    author_ridgeback_wheels(stage, cfg.countermeasure_root)
    author_dry_contact_wiping_tool(stage, cfg)
    for _ in range(40):
        app.update()
    world = World(stage_units_in_meters=1.0, physics_dt=1 / 60, rendering_dt=1 / 60)
    robot = world.scene.add(SingleArticulation(cfg.countermeasure_articulation, name="carrier"))
    world.reset()
    for _ in range(90):
        world.step(render=False)
    stepper = _GuiStepper(app, 0.0, world)
    stepper.physics_only = True
    rover = RidgebackFrankaController(stage, stepper, config=cfg, articulation=robot)
    stats = PhysxManipulationTelemetry(robot, joint_names=rover.arm_joint_names)
    trace = []
    notes = []

    def record():
        stats.sample()
        tick = int(world.current_time_step_index)
        p, q = _world_pose(stage, cfg.shield_path)
        rates = np.asarray(robot.get_joint_velocities())[rover._wheel_indices]
        trace.append(
            [
                tick,
                *rover.base_pose(),
                *p,
                *q,
                int(rover._grasped_object_path is not None),
                *mecanum_wheel_odometry(rates),
            ]
        )

        if args.sequence:
            trace[-1].extend(np.concatenate(_world_pose(stage, SECOND)))

    stepper.before_step = record

    def deliver(target, path=cfg.shield_path):
        p, _ = _world_pose(stage, path)
        pickup = p + [-0.96, 0, 0]
        goal = np.array(TARGETS[target])
        dest = goal + [-0.96, 0, 0]
        route = []
        if p[0] > 2 and goal[0] < 0:
            route.append((1.24, 1.76, 0))
        route.append(dest)
        return_route = [(-1.92, 1.86, 0.0), (1.24, 1.77, 0.0), pickup] if path == SECOND else None
        result = rover.execute_pick_and_place(
            path,
            pickup,
            dest,
            pickup_base_route_m=return_route,
            pickup_base_yaw_rad=0.0,
            placement_base_yaw_rad=0.0,
            target_root_position_m=goal,
            placement_base_route_m=route,
        )
        notes.append([target, result.message, int(world.current_time_step_index)])
        print("PLACEMENT", target, result.success, result.message, flush=True)
        return result

    if args.recover:
        from dataclasses import replace

        from intervention_layouts import probes, receiver
        from radcounter.isaac.runtime.simulation import (
            IsaacRadiationSimulation,
            RuntimeConfiguration,
        )
        from robot_replay import WORLD, point

        from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

        if (args.kind, args.goal) != ("benchmark", "edge"):
            raise ValueError("expected a displaced plate")
        with np.load(HERE / "placement_states.npz") as f:
            residual = f["final"][
                f["key"].tolist().index("scatter_fit/nominal-count_feedback-00317")
            ]
        config = RuntimeConfiguration.from_json(
            ROOT / "configs/scenarios/vertical_slice.runtime.json"
        )
        sim = IsaacRadiationSimulation(
            stage,
            replace(
                config,
                buildup_model=MultipleScatterModel(
                    histories=4096, seed=96487, world_bounds_m=WORLD, workers=2
                ),
            ),
        )
        sim.sources = tuple(
            replace(s, activity_bq=residual) if s.prim_path == cfg.decon_surface_path else s
            for s in sim.sources
        ) + (point("DecontaminationWaste", receiver("rooms"), 20e6 - residual.sum()),)
        rng = np.random.default_rng(129741 + args.seed)

        def measure(label):
            predictions = []
            for i in range(21):
                if i:
                    for _ in range(60):
                        stepper.step()
                sim.transport.synchronize_transforms()
                f = np.asarray(sim.fixed_response_snapshot(probes("rooms")[[0, 4, 2]]).source_cps)
                predictions.append(f + 2 * (1 - 1e-6 * f) / (1 + 2e-6))
            expected = np.sum(predictions, axis=0) - 0.5 * (predictions[0] + predictions[-1])
            obs = rng.poisson(expected)
            notes.append(
                [
                    label,
                    obs.tolist(),
                    expected.tolist(),
                    int(world.current_time_step_index),
                    _world_pose(stage, cfg.shield_path)[0].tolist(),
                ]
            )
            print("RESURVEY", notes[-1], flush=True)
            return int(obs[0])

        before = measure("before")
    report = None
    retreat = True
    if args.goal != "park":
        if rolling:
            report = rolling_shield.push(stage, rover, stepper, cfg, TARGETS[args.goal], notes)
        else:
            report = deliver(args.goal)
            if args.sequence and report.success:
                pose = rover.base_pose()
                out = rover.navigate_to(pose[:2] - [0.31, 0], float(pose[2]), keep_heading=True)
                notes.append(["first_release", out.message, int(world.current_time_step_index)])
                if out.success:
                    for _ in range(120):
                        stepper.step()
                    report = deliver("store", SECOND)
                else:
                    report = out
            if args.recover:
                measured = measure("offset")
                if measured > 0.75 * before and report.success:
                    report = deliver("store")
                    measure("corrected")
        if report.success:
            pose = rover.base_pose()
            yaw = float(pose[2]) if args.axial else 0.0
            target = pose[:2] - 0.28 * np.array([np.cos(yaw), np.sin(yaw)])
            motion = rover.navigate_to(target, yaw, keep_heading=True)
            retreat = motion.success
            notes.append(["withdrawal", list(pose), list(rover.base_pose()), motion.message])
        else:
            retreat = False
    for _ in range(120):
        stepper.step()
    record()
    stepper.before_step = None
    report_payload(args.output, args, trace, stats, report, retreat, notes, mass)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "kind", choices=["benchmark", "foil", "small", "twin", *rolling_shield.KINDS]
    )
    parser.add_argument("goal", choices=TARGETS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=317)
    parser.add_argument("--recover", action="store_true")
    parser.add_argument(
        "--axial", action="store_true", help="Keep the measured yaw when reversing after rework"
    )
    parser.add_argument(
        "--sequence", action="store_true", help="Deploy two 0.4 mm sheets in separate deliveries"
    )
    parser.add_argument("--aligned", action="store_true")
    parser.add_argument("--asset-root", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    from isaacsim import SimulationApp

    app = SimulationApp(
        dict(
            headless=True,
            enable_crashreporter=False,
            disable_viewport_updates=True,
            limit_cpu_threads=4,
            extra_args=[
                "--/app/audio/enabled=false",
                "--/log/file=" + str(args.output.with_suffix(".kit.log")),
            ],
        )
    )
    try:
        with TemporaryDirectory() as tmp:
            execute(app, Path(tmp), args)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
