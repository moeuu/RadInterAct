"""Four-room robot mission with a mechanical pad exchange station."""

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def viewer(stage, world, cfg):
    from four_room_view import OFFSETS, room_section
    from omni.kit.viewport.utility import get_active_viewport
    from pxr import Gf, UsdGeom

    view = UsdGeom.Camera.Define(stage, "/World/PadExchangeView")
    view.CreateClippingRangeAttr(Gf.Vec2f(0.025, 60))
    view.CreateHorizontalApertureAttr(36.0)
    view.CreateFocalLengthAttr(25.0)
    transform = view.MakeMatrixXform()
    viewport = get_active_viewport()
    viewport.set_active_camera(view.GetPath())

    def draw(event, cache):
        if event in {
            "open",
            "lower",
            "unlatch",
            "release",
            "stored",
            "close",
            "align",
            "grip",
            "latch",
            "ready",
        }:
            target, eye = (2.097, 0.94, 0.662), (3.18, -0.54, 1.793)
        else:
            path = (
                cfg.measurement_articulation
                if event == "survey"
                else cfg.countermeasure_articulation
            )
            position = cache.GetLocalToWorldTransform(
                stage.GetPrimAtPath(path)
            ).ExtractTranslation()
            x, y = position[0], position[1]
            target = np.array([x, y, 0.57])
            eye = target + OFFSETS[room_section(x, y)]
        matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
        transform.Set(matrix.GetInverse())
        world.render()

    return draw


def run(app, args, folder):
    from facility_mission import setup
    from multisite_layout import layout
    from multisite_mission import carry_from_staging
    from pxr import UsdGeom, UsdPhysics
    from radcounter.isaac.robot import RidgebackFrankaController
    from radcounter.isaac.robot.pad_exchange import ExchangeStation

    class Service(RidgebackFrankaController):
        def _navigate_loaded_route(self, route, placement_yaw_rad):
            return carry_from_staging(
                super()._navigate_loaded_route,
                route[-1],
                placement_yaw_rad,
                lambda *items: print("PROGRESS", items, flush=True),
            )

    args.site = "F"
    args.seed = 6701
    args.layout = layout("F")
    args.rays = 17
    args.movie = None
    args.benchmark = True
    if args.bench:
        args.layout = replace(args.layout, rover=(1.63, 0.94, 0))
    station = ExchangeStation(args.layout.receiver)
    if args.geometry_only:
        from facility_mission import prepare

        cfg, stage = prepare(app, args, folder)
        station.author(stage, cfg)
    else:
        cfg, stage, world, step, rover, patrol, handler, _ = setup(
            app, args, folder, controller=Service, exchange=station
        )

    events = []

    def event(name):
        events.append([world.current_time_step_index - start, name])
        print(
            f"{events[-1][0]/60:.2f} s   {name}",
            flush=True,
        )

    station.notify = event
    paths = [p.GetPath().pathString for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if args.geometry_only or args.bench:
        from visuals import export

        export(stage, paths, cfg.decon_surface_path)
        print("Geometry exported")
        if args.geometry_only:
            return
    start = world.current_time_step_index
    roots = [stage.GetPrimAtPath(p) for p in paths]
    track = []
    activity = []
    states = []
    first = np.sum(handler.initial_activity_bq)
    draw = viewer(stage, world, cfg) if args.gui else None

    def record():
        tick = world.current_time_step_index - start
        if tick % 2:
            return
        cache = UsdGeom.XformCache()
        if draw:
            draw(events[-1][1], cache)
        track.append(np.array([cache.GetLocalToWorldTransform(p) for p in roots], dtype=np.float32))

        def bq(path):
            prim = stage.GetPrimAtPath(path)
            return prim.GetAttribute("rad:source:activityBq").Get() if prim else 0.0

        inventory = [
            handler.activity_bq.sum(),
            *[bq(c + "/RetainedActivity") for c in station.pads],
            *[bq(c + "/StoredActivity") for c in station.pads],
        ]
        if (
            not np.isfinite(inventory).all()
            or min(inventory) < 0
            or abs(sum(inventory) - first) > 1e-4
        ):
            raise RuntimeError(f"Activity imbalance at {tick}: {inventory}")
        states.append(inventory)
        if not activity or inventory[0] != states[-2][0]:
            activity.append((tick, handler.activity_bq.copy()))

    step.before_step = record

    def save(name):
        np.savez_compressed(
            name,
            paths=paths,
            track=np.array(track),
            events=json.dumps(events),
            deposits=json.dumps(station.events),
            inventory=states,
            ticks=[e[0] for e in activity],
            surface=[e[1] for e in activity],
        )

    try:
        event("reset")
        station.grip()
        if not rover.stow_arm().success:
            raise RuntimeError("Initial arm stow failed")
        event("stow")
        if args.bench:
            station.store()
            station.load_clean()
            station.store()
        else:

            def drive(route, reverse=False):
                for x, y, yaw in route:
                    motion = rover.navigate_to(
                        (x, y),
                        yaw,
                        keep_heading=reverse,
                        tolerance_m=0.025 if yaw is not None else 0.075,
                    )
                    print("PROGRESS", x, y, yaw, rover.base_pose(), motion.success)
                    if not motion.success:
                        raise RuntimeError(motion.message)

            def stow():
                if not rover.stow_arm().success:
                    raise RuntimeError("Failed to stow the arm")

            def to_wall():
                drive(
                    [
                        (5.1, -1.5, None),
                        (6.55, -1.50, None),
                        (10.25, -1.50, None),
                        (12.0, -0.62, 0.0),
                        (12.93, 0.8, 0.0),
                        (13.64, 0.8, 0.0),
                    ]
                )

            def wipe(number):
                event("wipe" + str(number))
                mesh = UsdGeom.Mesh(stage.GetPrimAtPath(cfg.decon_surface_path))
                pts = np.asarray(mesh.GetPointsAttr().Get())
                report = rover.execute_surface_decontamination(
                    handler,
                    1.5,
                    raster_bounds_world_m=np.stack((pts.min(0), pts.max(0))),
                    reverse_raster=True,
                )
                print(
                    "PROGRESS wipe",
                    report.success,
                    report.removed_activity_bq,
                    report.coverage_fraction,
                    report.failure_reason,
                    flush=True,
                )
                if not report.success or report.removed_activity_bq <= 0:
                    raise RuntimeError("No successful contact treatment")
                event("withdraw")
                drive([(12.87, 0.8, 0.0)], True)
                stow()
                event("return")
                drive(
                    [
                        (12.05, -1.45, None),
                        (9.9, -1.5, None),
                        (5.45, -1.5, None),
                        (3.2, -1.50, None),
                    ]
                )
                if number == 1:
                    drive([(0.67, -0.91, None), (0.67, 0.94, 0.0), (1.61, 0.94, 0.0)])
                else:
                    drive([(1.61, -0.46, 0.0), (1.61, 0.94, 0.0)])
                station.store()
                stow()

            event("survey")
            for point in [
                (12.12, -0.85),
                (12.60, 0.75),
                (11.20, 2.25),
                (11.20, 6.20),
                (9.87, 5.95),
            ]:
                if not patrol.navigate_to(point).success:
                    raise RuntimeError("Survey navigation failed")
            event("to wall")
            to_wall()
            wipe(1)
            event("travel to rack")
            drive(
                [
                    (1.0, -0.75, None),
                    (3.2, -1.50, None),
                    (6.5, -1.5, None),
                    (11.2, -1.5, None),
                    (11.2, 2.7, None),
                    (11.2, 7.95, None),
                    (15.6, 7.95, None),
                    (18.7, 7.95, 0.0),
                ]
            )
            event("screen")
            sx, sy, _ = args.layout.rack
            gx, gy, _ = args.layout.target
            placed = rover.execute_pick_and_place(
                cfg.shield_path,
                (sx - 0.96, sy, 0),
                (gx - 0.96, gy, 0),
                pickup_base_yaw_rad=0.0,
                placement_base_yaw_rad=0.0,
                target_root_position_m=args.layout.target,
            )
            if not placed.success:
                raise RuntimeError(placed.message)
            event("placed")
            x, y, a = rover.base_pose()
            drive([(x - 1.04 * np.cos(a), y - 1.04 * np.sin(a), a)], True)
            stow()
            drive([(-1.43, -1.48, None), (1.61, -0.46, 0.0), (1.61, 0.94, 0.0)])
            station.load_clean()
            stow()
            event("leave rack")
            drive([(1.6, -1.48, 0.0)])
            to_wall()
            wipe(2)
        event("complete")
    except Exception:
        if track:
            save("interrupted.npz")
        raise
    save("motion.npz")
    print("complete", station.events, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gui", action="store_true", help="Show the live Isaac Sim viewport")
    parser.add_argument(
        "--bench", action="store_true", help="Local two-cartridge mechanical test with no wiping"
    )
    parser.add_argument("--geometry-only", action="store_true")
    parser.add_argument("--asset-root", default=os.environ.get("ISAAC_ASSETS"))
    parser.add_argument("--output-directory", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    args.output_directory.mkdir(parents=True, exist_ok=True)
    if args.asset_root:
        args.asset_root = str(Path(args.asset_root).resolve())
    os.chdir(args.output_directory)
    for name in ("motion.npz", "interrupted.npz", "scene.npz"):
        if Path(name).exists() and (
            (name == "scene.npz" and (args.geometry_only or args.bench))
            or (name != "scene.npz" and not args.geometry_only)
        ):
            parser.error(f"{name} exists. Choose a new working directory.")
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [
        str(root),
        str(root / "source/extensions/radcounter.isaac"),
        str(root / "build/native/python"),
        str(root / "validation/isonees"),
    ]
    from isaacsim import SimulationApp

    with TemporaryDirectory() as td:
        app = SimulationApp(
            dict(
                headless=not args.gui,
                disable_viewport_updates=not args.gui,
                limit_cpu_threads=5,
                enable_crashreporter=False,
                extra_args=["--/app/audio/enabled=false", "--/log/file=" + td + "/kit.log"],
            )
        )
        try:
            run(app, args, Path(td))
        except Exception:
            import traceback

            traceback.print_exc()
            app.close(exit_code=1)
            raise
        else:
            app.close()


if __name__ == "__main__":
    main()
