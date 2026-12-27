"""Physical contrast and convergence experiments on the original irregular deposit.

Trial settings are independent of measured activity. All lengths in metres,
frequencies in Hz and speeds in m/s. Run a single case or print the series.
"""

import argparse
from dataclasses import dataclass, replace

import numpy as np

# Hold out both robot approach and efficiency in the final transfer test.
# Apply the locked 96 x 56 centroid commands to every offset, even if
# the pair misses the 2% band. The offset changes the base, not the target.
DOCK_TRIALS = {1103: 0.75, 1109: 0.77, 1117: 0.79, 1123: 0.81, 1129: 0.83, 1151: 0.85}


@dataclass(frozen=True)
class Setting:
    name: str = "original"
    lo: float = 0.504775
    hi: float = 1.020225
    mean: float = 0.10
    cells: int = 48
    rays: int = 9
    gap_mm: float = 6.0
    hz: int = 60
    fixed_efficiency: bool = False
    pose_trace: bool = False
    face_sampling: bool = False
    dock_y: float = 0.8
    recovery: str = ""

    def grid(self):
        """Conserve each parent's activity under subdivision or block aggregation."""
        from radcounter.core.surface_decontamination import irregular_deposition_field

        field = irregular_deposition_field().reshape(28, 48)
        if self.cells == 24:
            return field.reshape(14, 2, 24, 2).sum((1, 3))
        if self.cells in (96, 192):
            n = self.cells // 48
            return np.repeat(np.repeat(field, n, axis=0), n, axis=1) / (n * n)
        if self.cells != 48:
            raise ValueError("Unsupported surface")
        return field

    def path(self, way):
        # Retain the same six lane centers for every resolution and control.
        # Clip only the physical extents of the strokes, never the active surface.
        way[:, 1] = np.where(np.isin(np.arange(12) % 4, [0, 3]), self.lo, self.hi)
        way[:, 2] = np.repeat(np.linspace(1.0347, 1.2853, 6), 2)
        return way


def cases(panel):
    if panel == "pilot":
        return [
            Setting("left", hi=0.85, mean=0.08),
            Setting("right", lo=0.744, mean=0.08),
            Setting("center", lo=0.67, hi=0.92, mean=0.09),
            Setting("rapid", mean=0.16),
            Setting("bracket", hi=0.85, mean=0.08),
        ]
    if panel == "calibrate":
        return [
            Setting("left", hi=0.85, mean=0.070),
            Setting("center", lo=0.67, hi=0.92, mean=0.070),
            Setting("bracket", hi=0.85, mean=0.070),
        ]
    if panel == "matched":
        # Set solely from the 317 pilots. Matched phase uses unseen draws,
        # and retains every pair irrespective of its delivered inventory.
        return [
            Setting("left", hi=0.85, mean=0.07),
            Setting("right", lo=0.744, mean=0.078),
            Setting("center", lo=0.67, hi=0.92, mean=0.063),
            Setting("rapid", mean=0.16),
            Setting("bracket", hi=0.85, mean=0.07),
        ]
    if panel == "convergence":
        common = Setting("base", hi=0.85, fixed_efficiency=True)
        return [
            common,
            *(replace(common, name=f"rays{n}", rays=n) for n in (5, 17, 33)),
            *(replace(common, name=f"gap{n}", gap_mm=n) for n in (2, 4, 8)),
            *(replace(common, name=f"hz{n}", hz=n) for n in (120, 240)),
            *(replace(common, name=f"grid{n}", cells=n) for n in (24, 96)),
            *(
                replace(common, name=f"grid{n}_rays{r}", cells=n, rays=r)
                for n, r in [(24, 17), (24, 33), (96, 17), (96, 33)]
            ),
        ]
    if panel == "refine":
        common = Setting("base", hi=0.85, fixed_efficiency=True)
        return [
            replace(common, name=f"grid{n}_rays{r}", cells=n, rays=r)
            for n, r in [(48, 49), (48, 65), (96, 49), (96, 65)]
        ]
    if panel == "dense_adjust":
        # Pilot 317 on the fine footprint left 2.31% more in the bin on
        # rightward access. Change only the requested right-hand speed.
        return [Setting("right", lo=0.744, mean=0.082, rays=33)]
    if panel == "dense":
        return [replace(setting, rays=33) for setting in cases("matched")]
    if panel == "face_grid":
        return [
            Setting(f"grid{n}", cells=n, hi=0.85, fixed_efficiency=True, face_sampling=True)
            for n in (48, 24, 96, 192)
        ]
    if panel in ("face_pilot", "face_matched", "face_fine"):
        return [
            # The 317 face-centroid pilot at 0.078 m/s gave 13.103 vs
            # 12.832 MBq. Freeze the same new command on both meshes.
            replace(
                command,
                face_sampling=True,
                cells=96 if panel == "face_fine" else 48,
                mean=0.084 if command.name == "right" and panel != "face_pilot" else command.mean,
            )
            for command in cases("matched")
            if panel == "face_pilot" or command.name in ("left", "right")
        ]
    if panel == "dock_transfer":
        return cases("face_fine")
    if panel == "mixed":
        from mixed_deposits import CASES

        return [Setting(name, rays=17) for name in CASES]
    if panel == "recovery":
        return [
            Setting("withdraw", recovery="withdraw"),
            Setting("bracket", hi=0.74, recovery="bracket"),
            Setting("traction", recovery="traction"),
            Setting("drop", pose_trace=True, recovery="drop"),
        ]
    if panel == "carry":
        return [Setting("near", pose_trace=True)]
    raise ValueError(panel)


def select(spec, seed=None):
    panel, name = spec.split("/")
    setting = next(c for c in cases(panel) if c.name == name)
    if panel == "dock_transfer":
        return replace(setting, dock_y=DOCK_TRIALS[seed])
    return setting


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel")
    a = p.parse_args()
    for setup in cases(a.panel):
        print(setup.name)


def wheel_trial(rover, robot, stepper):
    """An odometry-only approach on low-grip rollers. Never teleport the dock."""
    from radcounter.isaac.robot.mecanum import mecanum_wheel_odometry

    begin = rover.base_pose().copy()
    odom = 0.0
    for j in rover._wheel_indices:
        rover.controller.switch_dof_control_mode(int(j), "velocity")
    while odom < 0.68:
        rover._drive_wheels(np.array([0.52, 0.0, 0.0]))
        stepper.step()
        speed = mecanum_wheel_odometry(
            np.asarray(robot.get_joint_velocities())[rover._wheel_indices]
        )
        if not np.isfinite(speed).all() or speed[0] <= 0:
            raise RuntimeError("no forward wheel rotation")
        odom += speed[0] / 60
    rover.stop_base()
    for _ in range(30):
        stepper.step()
    return dict(
        odom_m=odom,
        actual_m=float(rover.base_pose()[0] - begin[0]),
        stopped=rover.base_pose().tolist(),
    )


class RecoverySurvey:
    """Physical 20 s exposures. Keep the contact map private."""

    def __init__(self, stage, handler, stepper, world, layout, seed):
        from dataclasses import replace

        from intervention_layouts import probes
        from radcounter.isaac.runtime.simulation import (
            IsaacRadiationSimulation,
            RuntimeConfiguration,
        )
        from robot_replay import PROJECT, WORLD

        from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

        cfg = RuntimeConfiguration.from_json(
            PROJECT / "configs/scenarios/vertical_slice.runtime.json"
        )
        model = MultipleScatterModel(histories=4096, seed=96487, workers=2, world_bounds_m=WORLD)
        self.sim = IsaacRadiationSimulation(stage, replace(cfg, buildup_model=model))
        self.handler = handler
        self.stepper = stepper
        self.world = world
        self.rng = np.random.default_rng(seed + 365111)
        self.xyz = probes(layout)[[4, 2, 0]]
        self.obs = []

    def measure(self, phase):
        self.handler.flush()
        tick = int(self.world.current_time_step_index)
        rates = []
        for i in range(21):
            if i:
                for _ in range(60):
                    self.stepper.step()
            self.sim.synchronize()
            snap = self.sim.fixed_response_snapshot(self.xyz)
            # Recombine source F with electronic live-time-adjusted background.
            f = np.asarray(snap.source_cps)
            rates.append(f + 2 * (1 - 1e-6 * f) / (1 + 2e-6))
        end = int(self.world.current_time_step_index)
        if end - tick != 1200:
            raise ValueError("recovery window incomplete")
        expected = np.sum(rates, axis=0) - 0.5 * (rates[0] + rates[-1])
        counts = self.rng.poisson(expected)
        self.obs.append(
            dict(
                phase=phase, begin=tick, end=end, counts=counts.tolist(), expected=expected.tolist()
            )
        )
        print("RESURVEY", self.obs[-1], flush=True)
        return counts


def projected_footprint(centroids, transform):
    """A ray through each face centroid inside the working rectangle.

    Only the geometry defines the sampling points. PhysX still checks the
    first hit, face index, load, gap, normal and speed on the physical tick.
    The transform maps pad-local row vectors to world metres.
    """
    center = transform[3, :3]
    frame = transform[:3, :3]
    axis = frame[2] / np.linalg.norm(frame[2])
    delta = centroids - center
    inside = (np.abs(delta @ frame[0]) <= 0.085) & (np.abs(delta @ frame[1]) <= 0.065)
    origins = centroids[inside] - (delta[inside] @ axis)[:, None] * axis
    return origins, center.copy(), axis
