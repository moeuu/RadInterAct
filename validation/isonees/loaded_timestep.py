"""Sensitivity of loaded motion to the PhysX timestep on the four-room route.

Start near the screen with the survey vehicle parked in room 3. Keep the
same grasp, path guards, route, arm control and wheel controller at 60 Hz.
Only while driving with the screen raised, take 1, 2 or 4 physical steps
per command. This check does not execute or count any radiation surveys.
"""

from __future__ import annotations

import argparse
import json
import traceback
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from facility_mission import setup
from intervention_transport import save
from multisite_layout import PILOT, layout
from multisite_mission import carry_from_staging
from wheel_observer import WheelObserver


class CommandClock:
    """One controller interval always spans 1/60 s, including brake ticks."""

    def __init__(self, stepper, substeps):
        self.stepper, self.factor = stepper, substeps
        self.current_time_step_index = 0

    def step(self, *, render=False):
        before = int(self.stepper.world.current_time_step_index)
        for _ in range(self.factor):
            self.stepper.step(render=False)
        if int(self.stepper.world.current_time_step_index) - before != self.factor:
            raise ValueError("physics clock did not advance by one control interval")
        self.current_time_step_index += 1


def carry(app, args, folder):
    from radcounter.isaac.robot import RidgebackFrankaController
    from radcounter.isaac.robot.real_robots import _world_pose

    # Starting from the same declared poses is independent of the wipe.
    args.layout = site = replace(layout("F", True), rover=(18.7, 7.95, 0.0), car=(9.9, 5.95, 0.0))
    args.site, args.seed, args.rays, args.wheel_reports = "F", PILOT, 17, True
    timeline = []
    observation = {}
    notes = []

    class Trial(RidgebackFrankaController):
        def _navigate_loaded_route(self, route, placement_yaw_rad):
            start_tick = int(world.current_time_step_index)
            command = CommandClock(step, args.hz // 60)
            world.set_simulation_dt(physics_dt=1 / args.hz, rendering_dt=1 / 60)
            np.testing.assert_allclose(world.get_physics_dt(), 1 / args.hz, rtol=1e-5)
            observer = WheelObserver(stage, command, self, cfg.countermeasure_articulation)
            self.stepper = command

            def note(event, points, yaw, ok, reason):
                notes.append([command.current_time_step_index, points, yaw, ok, reason])
                print(notes[-1], flush=True)

            def record():
                if (world.current_time_step_index - start_tick) % command.factor == 0:
                    timeline.append(
                        [
                            command.current_time_step_index,
                            *self.base_pose(),
                            *np.concatenate(_world_pose(stage, cfg.shield_path)),
                        ]
                    )

            try:
                step.before_step = record
                return carry_from_staging(
                    super()._navigate_loaded_route, route[-1], placement_yaw_rad, note
                )
            finally:
                step.before_step = None
                self.stepper = step
                self.wheel_observer = None
                observation.update(observer.arrays())
                world.set_simulation_dt(physics_dt=1 / 60, rendering_dt=1 / 60)

    cfg, stage, world, step, rover, *_ = setup(app, args, folder, controller=Trial)
    if not rover.stow_arm().success:
        raise RuntimeError("initial stow failed")
    screen = stage.GetPrimAtPath(cfg.shield_path).GetAttribute("physics:mass").Get()
    dest = site.target
    report = rover.execute_pick_and_place(
        cfg.shield_path,
        (site.rack[0] - 0.96, site.rack[1], 0.0),
        (dest[0] - 0.96, dest[1], 0.0),
        pickup_base_yaw_rad=0.0,
        placement_base_yaw_rad=0.0,
        target_root_position_m=dest,
    )
    meta = dict(
        hz=args.hz,
        commands_hz=60,
        scene=site.code,
        seed=PILOT,
        start=site.rover,
        survey=site.car,
        mass=screen,
        notes=notes,
        placed=report.success,
        error_m=report.placement_error_m,
        reason=report.message,
    )
    save(
        args.out,
        info=json.dumps(meta, allow_nan=False, default=lambda p: p.item()),
        trajectory=np.asarray(timeline),
        **observation,
    )
    print("END", args.hz, report.success, report.message, len(timeline), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("hz", type=int, choices=(60, 120, 240))
    cli.add_argument("out", type=Path)
    cli.add_argument("--asset-root", required=True)
    opts = cli.parse_args()
    if opts.out.exists():
        cli.error("choose an unused output path")
    from isaacsim import SimulationApp

    with TemporaryDirectory() as tmp:
        app = SimulationApp(
            dict(
                headless=True,
                disable_viewport_updates=True,
                limit_cpu_threads=3,
                enable_crashreporter=False,
                extra_args=["--/app/audio/enabled=false", "--/log/file=" + tmp + "/kit.log"],
            )
        )
        try:
            carry(app, opts, Path(tmp))
        except Exception:
            traceback.print_exc()
            raise
        finally:
            app.close()
