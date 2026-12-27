"""Drive Nova Carter over identical commands in two archived intervention states.

No interpolated paths. Log 60 Hz poses and sample the mounted detector at
4 Hz including turns and settling. Counts integrate the changing gross rate.
"""

import argparse
import traceback
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from intervention_transport import HERE, save
from robot_replay import WORLD, point

from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

ROOT = HERE.parents[1]
ENTRY = [(-3.0, -1.5), (4.0, -1.5), (10.95, -1.5)]
WASTE = [(-3.0, 0.25), (-3.0, 2.3), (-3.0, 3.1), (-2.4, 2.4), (-3.0, 1.4), (-3.0, -1.5)]
WALL = [(12.9, -0.7), (13.5, 0.2), (13.5, 2.1), (12.5, 1.75), (12.5, -0.5), (11.0, -1.45)]
FAR = [
    (11.15, 0.8),
    (11.15, 4.35),
    (11.15, 7.95),
    (13.7, 7.95),
    (18.6, 7.95),
    (19.9, 7.95),
    (18.4, 7.95),
    (13.5, 7.95),
    (11.15, 7.95),
    (11.15, 4.2),
    (11.15, 0.7),
]
ROUTES = {
    "work": ENTRY + WALL + WALL,
    "waste": ENTRY[:1] + WASTE + WASTE + ENTRY[1:] + [(11.1, 1.65)],
    "four": ENTRY[:1] + WASTE + ENTRY[1:] + WALL + FAR,
    "detour": ENTRY[:1]
    + WASTE
    + [(1.0, -1.5), (1.0, 0.35), (2.0, 1.25), (3.6, 1.25), (4.5, -0.15), (4.95, -1.5)]
    + ENTRY[2:]
    + WALL,
    "corridor": ENTRY[:1] + WASTE + ENTRY[1:] + WALL,
    # Exploratory family. Hold the wall inspection fixed and repeat only the waste loop.
    **{f"loops{n}": ENTRY[:1] + n * WASTE + ENTRY[1:] + WALL for n in (0, 2, 3, 4)},
}


BASELINE = "nominal-count_feedback-00317"
# Freeze the three-pass route before evaluating the six remaining interventions
# with the same initial scene. The geometry and inventory of that initial drive
# are shared, never counted as six independent baseline observations.
TRANSFER = {
    f"repeat_{kind}_{seed}": f"{kind}-count_feedback-{seed:05d}"
    for kind in ("nominal", "low_efficiency", "shield_offset")
    for seed in (421, 557)
}
ROUTES.update({key: ROUTES["loops3"] for key in TRANSFER})


def drive(app, folder, args):
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.robot.wheeled_robots.robots import WheeledRobot
    from pxr import Gf, UsdGeom, UsdPhysics
    from radcounter.isaac.robot.real_robots import (
        NovaCarterController,
        RealRobotAssetConfig,
        _world_pose,
        add_real_robot_references,
        author_real_robot_task_scene,
        create_decontamination_activity_map,
        enable_real_robot_extensions,
    )
    from radcounter.isaac.runtime.simulation import (
        DetectorLocation,
        IsaacRadiationSimulation,
        RuntimeConfiguration,
    )

    from scripts.run_gui_validation import _GuiStepper

    enable_real_robot_extensions()
    for _ in range(15):
        app.update()
    ctx = omni.usd.get_context()
    layer = folder / "facility.usda"
    layer.write_bytes((ROOT / "assets/environments/radcounter_vertical_slice.usda").read_bytes())
    if not ctx.open_stage(str(layer)):
        raise RuntimeError("failed to load intervention cell")
    for _ in range(20):
        app.update()
    stage = ctx.get_stage()
    stage.SetEditTarget(stage.GetRootLayer())
    key = TRANSFER.get(args.route, BASELINE)
    if args.route in TRANSFER and not args.after:
        raise ValueError("repeated comparisons share loops3_before")
    with np.load(HERE / "live_states.npz") as states:
        row = states["key"].tolist().index(key)
        np.testing.assert_equal(states["extra"][row, 3], 0.0)
        final = states["final"][row]
        pose = states["pose" if args.after else "initial_pose"][row]
    cfg = RealRobotAssetConfig(
        countermeasure_spawn_m=(0.0, -3.0, 0.0), shield_initial_position_m=(4.8, 2.8, 0.0)
    )
    add_real_robot_references(stage, config=cfg, assets_root=args.asset_root)
    for _ in range(55):
        app.update()
    path = create_decontamination_activity_map(folder / "wall.npz")
    author_real_robot_task_scene(
        stage, path, ROOT / "configs/decontamination/concrete_surface.synthetic.yaml", config=cfg
    )
    stage.RemovePrim(cfg.countermeasure_root)
    plate = stage.GetPrimAtPath(cfg.shield_path)
    plate.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*pose[:3]))
    UsdGeom.Xformable(plate).AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
        Gf.Quatd(pose[3], Gf.Vec3d(*pose[4:]))
    )
    for name in [cfg.shield_path, "/World/MovableObstacle", "/World/HiddenContaminatedDrum"]:
        UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(name)).CreateKinematicEnabledAttr(True)
    for _ in range(35):
        app.update()
    world = World(stage_units_in_meters=1.0, physics_dt=1 / 60, rendering_dt=1 / 60)
    carter = world.scene.add(
        WheeledRobot(
            prim_path=cfg.measurement_articulation,
            name="survey_carter",
            wheel_dof_names=list(NovaCarterController.wheel_names),
        )
    )
    world.reset()
    for _ in range(90):
        world.step(render=False)
    stepper = _GuiStepper(app, 0.0, world)
    stepper.physics_only = True
    robot = NovaCarterController(stage, stepper, config=cfg, articulation=carter)
    robot.set_initial_pose(cfg.measurement_spawn_m)
    detector = cfg.detector_path
    model = MultipleScatterModel(histories=4096, seed=96487, workers=2, world_bounds_m=WORLD)
    runtime = RuntimeConfiguration.from_json(ROOT / "configs/scenarios/vertical_slice.runtime.json")
    sim = IsaacRadiationSimulation(stage, replace(runtime, buildup_model=model))
    if args.after:
        (wall,) = [s for s in sim.sources if s.prim_path == cfg.decon_surface_path]
        assert np.all(final <= wall.activity_bq + 1e-6)
        sim.sources = tuple(
            replace(s, activity_bq=final) if s is wall else s for s in sim.sources
        ) + (
            point(
                "DecontaminationWaste",
                sim._world_position(stage.GetPrimAtPath("/World/DisposalZone")),
                wall.total_activity_bq - final.sum(),
            ),
        )
    np.testing.assert_allclose(sum(s.total_activity_bq for s in sim.sources), 70e6, atol=1e-5)
    if len(sim.transport.geometry_paths) != 74:
        raise ValueError(f"unexpected photon geometry {len(sim.transport.geometry_paths)}")
    samples, scans, commands, legs = [], [], [], []
    origin = world.current_time_step_index
    counts = np.zeros(4, dtype=np.int64)
    rng = np.random.default_rng(912041 + 2 * list(ROUTES).index(args.route) + int(args.after))

    def capture(force=False):
        tick = world.current_time_step_index - origin
        p, q = _world_pose(stage, cfg.measurement_articulation)
        xyz = sim._world_position(stage.GetPrimAtPath(detector))
        samples.append([tick, *p, *q, *xyz])
        if (tick % 15 and not force) or (scans and scans[-1][0] == tick):
            return
        sim.detectors = (DetectorLocation(detector, "gamma-counter", xyz),)
        start = perf_counter()
        rates = sim.expected_spectrum_components(detector_paths=[detector])[detector]
        elapsed = perf_counter() - start
        total = rates.total_cps_per_bin
        raw = rates.primary_cps_per_bin.sum() / rates.live_fraction + 2
        direct = raw / (1 + raw * 1e-6)
        if scans:
            prev = scans[-1]
            counts[:] += rng.poisson((total + prev[6:10]) * (tick - prev[0]) / 120)
        scans.append([tick, *xyz, direct, total.sum(), *total, *counts, elapsed])

    stepper.before_step = capture
    success = True
    for target in ROUTES[args.route][1:]:
        result = robot.navigate_to(target, tolerance_m=0.105)
        commands.append(target)
        legs.append(
            [world.current_time_step_index - origin, int(result.success), *result.final_position_m]
        )
        print("PATROL", args.route, args.after, legs[-1], target, flush=True)
        if not result.success:
            success = False
            break
    stepper.before_step = None
    capture(True)
    samples = np.array(samples)
    scans = np.array(scans)
    if not np.all(np.isfinite(scans)) or not np.all(np.diff(samples[:, 0]) == 1):
        raise ValueError("non-finite detector or missed physics tick")
    if np.max(np.diff(scans[:, 0])) > 15 or scans[0, 0] != 0 or scans[-1, 0] != samples[-1, 0]:
        raise ValueError("measurement clock mismatch")
    np.testing.assert_allclose(scans[:, 1:4], samples[scans[:, 0].astype(int), 8:11])
    np.testing.assert_allclose(scans[:, 5], scans[:, 6:10].sum(1))
    distance = np.linalg.norm(np.diff(samples[:, 1:3], axis=0), axis=1).sum()
    print("PATROL COMPLETE", success, distance, scans[-1, 0] / 60, counts.sum())
    save(
        args.output,
        route=args.route,
        key=key,
        after=args.after,
        success=success,
        poses=samples,
        scans=scans,
        commands=commands,
        legs=legs,
        path_m=distance,
        pose=pose,
        residual=final if args.after else wall_initial(sim, cfg),
    )


def wall_initial(sim, cfg):
    return next(s.activity_bq for s in sim.sources if s.prim_path == cfg.decon_surface_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=ROUTES)
    parser.add_argument("output", type=Path)
    parser.add_argument("--asset-root", required=True)
    parser.add_argument("--after", action="store_true")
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
        with TemporaryDirectory() as folder:
            drive(app, Path(folder), args)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
