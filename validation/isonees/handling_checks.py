"""Short commissioning runs for the service key, release and physical storage."""

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def run(app, args, directory):
    from facility_mission import setup
    from multisite_layout import layout
    from omni.kit.viewport.utility import get_active_viewport
    from pxr import Gf, UsdGeom
    from radcounter.isaac.robot import RidgebackFrankaController

    if args.fault == "blocked":
        return blocked_storage(app, args, directory)

    recorder = None

    class Rig(RidgebackFrankaController):
        def _close_on_key(self, object_path):
            if args.fault == "offset":
                result = self.move_hand(
                    self.end_effector_position() + [0, 0.012, 0], tolerance_m=0.004
                )
                if not result.success:
                    raise ValueError("failed to produce the off-center grasp")
            return super()._close_on_key(object_path)

        def _release_object(self):
            super()._release_object()
            if args.fault == "tip":
                import carb
                import omni.physx
                from pxr import PhysicsSchemaTools, UsdUtils

                actor = PhysicsSchemaTools.sdfPathToInt(cfg.shield_path)
                sid = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
                point = UsdGeom.XformCache().GetLocalToWorldTransform(plate).ExtractTranslation()
                omni.physx.get_physx_simulation_interface().apply_force_at_pos(
                    sid,
                    actor,
                    carb.Float3(4.0, 0.0, 0.0),
                    carb.Float3(point[0], point[1], 0.80),
                    "Impulse",
                )

        def set_gripper(self, finger_position_m, *, steps=45):
            if args.fault == "open" and finger_position_m < 0.02:
                finger_position_m = 0.035
            if args.fault == "one_jaw" and finger_position_m < 0.02:
                from isaacsim.core.utils.types import ArticulationAction

                idx = np.array([self.indices[n] for n in self.finger_joint_names], dtype=np.int32)
                for k in range(steps):
                    target = 0.035 + (0.013 - 0.035) * self._smoothstep((k + 1) / steps)
                    self.controller.apply_action(
                        ArticulationAction(
                            joint_positions=np.asarray([target, 0.035]), joint_indices=idx
                        )
                    )
                    self._step(None, k)
                return float(sum(self._positions()[idx]))
            return super().set_gripper(finger_position_m, steps=steps)

        def _transition(self, state):
            if recorder:
                recorder.mark(state)
            print("PHASE", state, world.current_time_step_index, flush=True)
            super()._transition(state)
            if args.fault == "drop" and state.startswith("loaded_") and self._grasped_object_path:
                # Lose the latch and open both jaws. Gravity determines the landing pose.
                stage.RemovePrim(self._grasp_joint_path)
                self.set_gripper(0.035, steps=24)
                self.hold(72)

        def _attach_object(self, path):
            print("GRIP", self.last_grip, flush=True)
            return super()._attach_object(path)

    args.site = "F"
    args.layout = replace(layout("F"), rover=(18.70, 7.95, 0.0))
    args.seed, args.rays, args.movie, args.benchmark = 6701, 17, None, True
    cfg, stage, world, step, arm, _, tool, _ = setup(app, args, directory, controller=Rig)
    camera = UsdGeom.Camera.Define(stage, "/World/TestCamera")
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 60))
    camera.CreateHorizontalApertureAttr(36.0)
    camera.CreateFocalLengthAttr(32.0)
    transform = camera.MakeMatrixXform()
    get_active_viewport().set_active_camera(camera.GetPath())
    if args.record_scene:
        from examples.pad_exchange.visuals import Recorder

        recorder = Recorder(args.record_scene, stage, world, tool, args.fault)
    plate = stage.GetPrimAtPath(cfg.shield_path)
    records = []

    def record():
        get = UsdGeom.XformCache().GetLocalToWorldTransform
        pos = get(plate).ExtractTranslation()
        k = world.current_time_step_index
        handle = stage.GetPrimAtPath(cfg.shield_path + "/Handle")
        active = bool(handle.GetAttribute("physics:collisionEnabled").Get())
        records.append([k, *pos, bool(stage.GetPrimAtPath(arm._grasp_joint_path)), active])
        if k % 3 == 0:
            eye, at = Gf.Vec3d(20.63, 5.8, 1.25), Gf.Vec3d(19.96, 7.95, 0.56)
            if 556 <= k < 746:
                at = get(stage.GetPrimAtPath(cfg.shield_grasp_path)).ExtractTranslation()
                eye = at + Gf.Vec3d(-0.26, -0.012, -0.046)
            transform.Set(Gf.Matrix4d().SetLookAt(eye, at, Gf.Vec3d(0, 0, 1)).GetInverse())
            world.render()
        if recorder:
            recorder.sample()

    step.before_step = record
    result = arm.execute_pick_and_place(
        cfg.shield_path,
        (19.69, 7.95, 0),
        (18.70, 7.95, 0),
        pickup_base_yaw_rad=0.0,
        placement_base_yaw_rad=0.0,
        target_root_position_m=(19.66, 7.95, 0),
    )
    if recorder:
        recorder.save()
    tracks = np.asarray(records)
    out = dict(
        fault=args.fault,
        success=result.success,
        message=result.message,
        payload_held=result.payload_held,
        final_height_m=float(tracks[-1, 3]),
        grip=arm.last_grip,
        settlement=arm.last_settlement,
        attached_steps=int(tracks[:, 4].sum()),
        max_height_m=float(tracks[:, 3].max()),
        collision_enabled=bool(tracks[:, 5].all()),
        placement_error_m=result.placement_error_m if result.success else None,
    )
    print("RESULT", out, flush=True)
    args.output.write_text(json.dumps(out, allow_nan=False))
    assert out["collision_enabled"]
    if args.fault in ("open", "offset", "one_jaw"):
        assert not result.success and not out["attached_steps"]
    elif args.fault == "drop":
        assert not result.success and not result.payload_held and out["attached_steps"]
        assert "lost" in result.message and out["max_height_m"] - out["final_height_m"] > 0.15
    elif args.fault == "tip":
        assert not result.success and out["attached_steps"] and not out["settlement"]["stable"]
    else:
        assert result.success and out["max_height_m"] > 0.15


def blocked_storage(app, args, directory):
    from facility_mission import setup
    from multisite_layout import layout
    from radcounter.isaac.robot.pad_exchange import ExchangeStation
    from radcounter.isaac.robot.real_robots import _cube
    from service_view import service_view

    class BlockedBay(ExchangeStation):
        def author(self, stage, cfg):
            super().author(stage, cfg)
            _cube(
                stage,
                "/World/Block",
                translate=(*self.center, 0.44),
                half_scale=(0.108, 0.086, 0.035),
                color=(0.8, 0.1, 0.06),
            )

    args.site = "F"
    args.layout = replace(layout("F"), rover=(1.63, 0.94, 0.0))
    args.seed, args.rays, args.movie, args.benchmark = 6701, 17, None, True
    station = BlockedBay(args.layout.receiver)
    cfg, stage, world, step, arm, _, tool, _ = setup(app, args, directory, exchange=station)
    view = service_view(stage, world, cfg, args.layout, station)
    recorder = None
    if args.record_scene:
        from examples.pad_exchange.visuals import Recorder

        recorder = Recorder(args.record_scene, stage, world, tool, args.fault)

    def record():
        view(world.current_time_step_index, "lower", False)
        if recorder:
            recorder.sample()

    step.before_step = record

    def notify(event):
        if recorder:
            recorder.mark(event)
        print("PHASE", event, world.current_time_step_index, flush=True)

    station.notify = notify
    station.grip()
    assert arm.stow_arm().success
    # Independent test load, not removed from the wall.
    tool._credit_pad(500000.0)
    try:
        station.store()
    except RuntimeError as error:
        if recorder:
            recorder.mark("rejected")
            recorder.save()
        result = dict(
            fault="blocked",
            message=str(error),
            amounts_bq=station.inventory().tolist(),
            latched=station.attached(),
            deposits=station.events,
        )
        print("RESULT", result, flush=True)
        args.output.write_text(json.dumps(result, allow_nan=False))
        assert "not seated" in str(error) and not station.attached() and not station.events
        np.testing.assert_equal(station.inventory(), [500000.0, 0.0, 0.0, 0.0])
        return
    raise AssertionError("unsupported deposit accepted")


def main():
    from isaacsim import SimulationApp

    p = argparse.ArgumentParser()
    p.add_argument("--record-scene", type=Path)
    p.add_argument(
        "fault", choices=("nominal", "open", "offset", "tip", "blocked", "one_jaw", "drop")
    )
    p.add_argument("--asset-root", default=os.getenv("ISAAC_ASSETS"))
    p.add_argument("--output", type=Path, default=Path("out.json"))
    args = p.parse_args()
    with TemporaryDirectory() as d:
        app = SimulationApp(
            dict(
                headless=False,
                disable_viewport_updates=False,
                limit_cpu_threads=4,
                enable_crashreporter=False,
                extra_args=[
                    "--/app/audio/enabled=false",
                    "--/log/file=" + str(Path(d) / "kit.log"),
                ],
            )
        )
        try:
            run(app, args, Path(d))
        except Exception:
            import traceback

            traceback.print_exc()
            app.close(exit_code=1)
            raise
        app.close()


if __name__ == "__main__":
    main()
