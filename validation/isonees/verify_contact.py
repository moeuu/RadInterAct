"""Controlled kinematic test of the contact update using CPU PhysX queries.

Inputs are pad poses and normal loads, not commands to an articulated robot.
The wall is the same active USD mesh used by the robot study. This driver
does not compute the independent time integrals or run photon transport.
"""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sweep_design import Setting, projected_footprint

ROOT = Path(__file__).resolve().parents[2]
CENTER = (14.39, 0.8, 1.15)
CLOCKS = (60, 120, 240)
# The pad moves from 0.44 to 1.16 m over eight seconds. The interval
# denotes a subthreshold load. The fourth case is a negative control.
WINDOWS = {"continuous": (0, 0), "early": (1, 3), "late": (5, 7), "unloaded": (0, 8)}


DURATION_WINDOWS = {
    "early1": (1.5, 2.5),
    "late1": (5.5, 6.5),
    "early3": (0.5, 3.5),
    "late3": (4.5, 7.5),
}


def start_kit(tmp):
    import isaacsim
    import kit_app

    root = Path(isaacsim.__file__).parent
    app = kit_app.KitApp()
    app.startup(
        [
            str(root / "kit/apps/omni.app.empty.kit"),
            "--no-window",
            "--ext-folder",
            str(root / "extscache"),
            "--enable",
            "omni.physx",
            "--/app/exts/registryEnabled=false",
            "--/app/settings/persistent=false",
            "--/app/enableStdoutOutput=false",
            "--/plugins/carb.tasking.plugin/threadCount=3",
            f"--/log/file={tmp / 'kit.log'}",
        ]
    )
    app.update()
    return app


class LoadInput:
    """Supply only the specified force channel. No pad collider is simulated."""

    collider_path = "/World/PadFrame"

    def normal_forces_n(self, axis, dt_s):
        return self.load, self.load


def stage_fixture(tmp):
    from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics
    from radcounter.isaac.robot.real_robots import (
        author_wall_contamination,
        create_decontamination_activity_map,
    )

    usda = tmp / "scene.usda"
    usda.write_bytes((ROOT / "assets/environments/radcounter_vertical_slice.usda").read_bytes())
    stage = Usd.Stage.Open(str(usda))
    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    physics = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    physics.CreateEnableGPUDynamicsAttr(False)
    physics.CreateBroadphaseTypeAttr("MBP")
    wall_path = "/World/DeconWorkSurface"
    field = Setting(cells=96).grid()
    path = create_decontamination_activity_map(tmp / "wall.npz", deposition_field=field)
    author_wall_contamination(
        stage,
        wall_path,
        CENTER,
        path,
        ROOT / "configs/decontamination/concrete_surface.synthetic.yaml",
        deposition_field=field,
    )
    surface = UsdGeom.Mesh.Get(stage, wall_path)
    pts = np.array(surface.GetPointsAttr().Get(), dtype=float)
    ids = np.array(surface.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    triangles = pts[ids]
    UsdGeom.Xform.Define(stage, LoadInput.collider_path)
    with np.load(ROOT / "validation/isonees/extension/dock_transfer/left_1103.npz") as raw:
        np.testing.assert_array_equal(triangles, raw["triangles"])
        with np.load(path) as activity:
            np.testing.assert_array_equal(activity["activity_bq"], raw["initial"])
    return stage, wall_path, triangles


def run(tmp, destination, windows, frequencies):
    import omni.physx
    from pxr import UsdGeom, UsdUtils
    from radcounter.isaac.robot.decontamination import (
        ContactDrivenDecontaminator,
        DecontaminationConfig,
    )

    stage, wall_path, triangles = stage_fixture(tmp)
    centers = triangles.mean(axis=1)
    cache = UsdUtils.StageCache.Get()
    sid = cache.Insert(stage)
    physics = omni.physx.get_physx_simulation_interface()
    if not physics.attach_stage(sid.ToLongInt()):
        raise RuntimeError("CPU scene could not be attached")

    class PrescribedPass(ContactDrivenDecontaminator):
        def _tool_samples(self):
            return projected_footprint(centers, self.frame)

    try:
        physics.simulate(1 / 60, 0)
        physics.fetch_results()
        results = {"sites": centers, "clocks": frequencies, "names": list(windows)}
        for hz in frequencies:
            for name, (a, b) in windows.items():
                # Re-open the unmodified initial activity sidecar each time.
                # The runtime never flushes a result over this fixture.
                tool = PrescribedPass(
                    stage,
                    LoadInput.collider_path,
                    wall_path,
                    DecontaminationConfig(
                        treatment_axis_local=(0, 0, 1),
                        max_contact_distance_m=0.045,
                        max_surface_speed_m_s=0.35,
                        transfer_mode="transfer_to_waste",
                    ),
                )
                tool.pad_contact = LoadInput()
                tool.prepare_wipe_receiver()
                bin_prim = stage.GetPrimAtPath(tool.config.waste_source_path)
                bin_bq = bin_prim.GetAttribute("rad:source:activityBq")
                bin_bq.Set(0.0)
                xyz = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(bin_prim))[3, :3]
                np.testing.assert_allclose(xyz, [-4.6, 2.6, 0.02], atol=1e-6)
                np.testing.assert_allclose(tool.activity_bq.sum(), 20e6)
                results["initial"] = tool.activity_bq.copy()
                tool.truth_efficiency[:] = tool.treatment_model.dry_contact.efficiency_mean
                tool.frame = np.eye(4)
                tool.frame[:3, :3] = [[0, 0, 1], [0, -1, 0], [1, 0, 0]]
                tool.frame[3, :3] = [14.39, 0.44, 1.15]
                t = (np.arange(hz * 8) + 0.5) / hz
                load = np.where((t >= a) & (t < b), 2.0, 18.0)
                # Prime velocity estimation one tick before the first midpoint.
                tool.frame[3, 1] = 0.44 - 0.045 / hz
                tool.pad_contact.load = 0.0
                tool.tick(1 / hz, 0)
                clocks = []
                for step, (time, force) in enumerate(zip(t, load, strict=True), 1):
                    tool.frame[3, 1] = 0.44 + 0.09 * time
                    tool.pad_contact.load = float(force)
                    res = tool.tick(1 / hz, step)
                    clocks.append(
                        (
                            time,
                            tool.frame[3, 1],
                            force,
                            res.accepted_contacts,
                            res.rejected_contacts,
                            res.removed_activity_bq,
                            bin_bq.Get(),
                            res.activity_balance_error_bq,
                        )
                    )
                trace = np.array(clocks)
                if (
                    not np.isfinite(trace).all()
                    or np.any(trace[load < 3, 3:4])
                    or np.any(trace[load < 3, 5])
                ):
                    raise ValueError("invalid load accounting")
                if name == "unloaded":
                    np.testing.assert_array_equal(tool.activity_bq, tool.initial_activity_bq)
                elif not np.any(tool.exposure > 0.0):
                    raise ValueError("no eligible contact")
                np.testing.assert_allclose(
                    tool.activity_bq.sum() + bin_bq.Get(), 20e6, rtol=0, atol=1e-5
                )
                key = f"{name}_{hz}_"
                results[key + "trace"] = trace
                results[key + "dwell"] = tool.verified_contact_dwell_s.copy()
                results[key + "exposure"] = tool.exposure.copy()
                results[key + "remaining"] = tool.activity_bq.copy()
                print(f"PASS {name} at {hz} Hz, receiver {bin_bq.Get():.5f} Bq", flush=True)
        partial = destination.with_suffix(".part.npz")
        np.savez_compressed(partial, **results)
        partial.replace(destination)
    finally:
        physics.detach_stage()
        cache.Erase(sid)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--durations", action="store_true", help="additional pulse widths at 60 Hz")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as scratch:
        tmp = Path(scratch)
        app = start_kit(tmp)
        try:
            if args.durations:
                run(tmp, args.out / "duration.npz", DURATION_WINDOWS, (60,))
            else:
                run(tmp, args.out / "contact.npz", WINDOWS, CLOCKS)
        finally:
            app.shutdown()
