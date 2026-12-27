"""Fixed layouts, named probes and physical inputs for the paired site study.

Coordinates are metres. Commissioning is isolated from the evaluation cases.
The screen transect is constructed from the design, never from a released pose.
"""

from dataclasses import dataclass, replace

import numpy as np

BRANCHES = ("nominal", "contact", "release")
SEEDS = {"A": (6353, 6379, 6421), "B": (6521, 6551, 6577), "C": (6607, 6653, 6689)}
SEEDS["F"] = (6701, 6737, 6791)
PILOT = 6037
MONITORS = ("R", "W", "P", "R-", "R+", "outside-", "edge-", "inside", "edge+", "outside+")
PHASES = ("initial", "held", "stored", "shield", "final")
WORLD = ((-28.0, -25.0, -6.0), (28.0, 25.0, 6.0))
HISTORIES = 32768
OFFSET = 0.095
GAP = 0.006
DISTURBED_LANES = 2


def transport_group(code, seed, pilot):
    # Keep A/B/C and their pilots in the originally assigned ranges.
    if code == "F":
        return 15 if pilot else 12 + SEEDS[code].index(seed)
    return 9 + "ABC".index(code) if pilot else 3 * "ABC".index(code) + SEEDS[code].index(seed)


def rotation(degrees):
    c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


@dataclass(frozen=True)
class Layout:
    code: str
    pilot: bool
    wall: tuple
    yaw: float
    receiver: tuple
    target: tuple
    rack: tuple
    sheet_yaw: float
    protected: tuple
    rover: tuple
    car: tuple

    @property
    def monitors(self):
        return MONITORS + (("S", "T") if self.code == "F" else ())

    @property
    def xyz(self):
        w = np.array(self.receiver)
        # First seated pad face rests on the 405 mm tray, facing down.
        emitter = np.r_[w[:2], 0.425]
        face = np.array(self.wall)
        n, t, _ = rotation(self.yaw).T
        side = rotation(self.sheet_yaw)[:, 1]
        lateral = {"A": 0.0, "B": -0.12, "C": 0.10, "F": 0.0}[self.code]
        # Project two outside points, two edges and a central point from
        # the emitter through the planned foil onto the same image plane.
        center = np.array(self.target) + [0, 0, 0.55]
        extra = [(10.05, 6.55, 0.8), (19.55, 8.6, 0.8)] if self.code == "F" else []
        return np.array(
            [
                face - 0.60 * n + lateral * t,
                w + [0, 0, 0.96],
                self.protected,
                face - 0.60 * n - 0.30 * t,
                face - 0.60 * n + 0.30 * t,
            ]
            + [emitter + 1.7 * (center + y * side - emitter) for y in (-0.33, -0.22, 0, 0.22, 0.33)]
            + extra
        )

    def plant(self, stage, solid):
        from pxr import UsdGeom

        if self.code in ("A", "F"):
            from radcounter.isaac.robot.real_robots import decommissioning_facility_layout

            # Reuse the room envelope, connections and installed equipment,
            # replacing service-cell props with the common mobile equipment.
            solid("ServiceFloor", (0, 0, -0.1), (6, 4, 0.1))
            solid("West", (-6, 0, 1.5), (0.10, 4, 1.5))
            for k, y in enumerate([-4, 4]):
                solid(f"End{k}", (0, y, 1.5), (6, 0.10, 1.5))
            for item in decommissioning_facility_layout().primitives:
                solid(
                    item.path,
                    item.center_m,
                    item.half_extent_m,
                    "steel" if item.category == "equipment" else "concrete",
                    item.axis if item.shape == "cylinder" else None,
                )
            return
        solid("East", (3, 0, 2), (0.2, 20, 2))
        if self.code == "B":
            # A bent access route to an oblique work face. The inspection
            # station is behind the riser, with a partially obscured aperture.
            center = np.array(self.wall) + 0.133 * rotation(self.yaw)[:, 0]
            wall = solid("ServiceWall", (*center[:2], 1.60), (0.13, 4.7, 1.6), "steel")
            UsdGeom.Xformable(wall).AddRotateZOp().Set(self.yaw)
            ops = UsdGeom.Xformable(wall).GetOrderedXformOps()
            UsdGeom.Xformable(wall).SetXformOpOrder([ops[0], ops[-1], *ops[1:-1]])
            for k, y in enumerate((-12.3, -9.0, -6.4, 8.0, 11.7, 14.1)):
                for j, x in enumerate((-18.4, -14.4)):
                    solid(f"Post{k}_{j}", (x, y, 1.4), (0.19, 0.19, 1.4), "steel", "Z")
                solid(f"Bridge{k}", (-16.4, y, 3.1), (2.45, 0.16, 0.16), "steel", "X")
            for j, y in enumerate((-8.15, 10.7)):
                solid(f"Sill{j}", (-16.4, y, 0.008), (1.74, 0.11, 0.008), "steel")
            solid("Rack", (-12.55, -9.82, 1.05), (1.12, 3.7, 1.05), "steel")
            solid("NorthBank", (-12, 12.1, 1.4), (1, 4.9, 1.4), "steel")
            solid("Corner", (-18.7, -3.75, 1.25), (0.35, 1.65, 1.25))
            solid("Bypass", (-16.43, -4.7, 2.8), (2.35, 0.22, 0.22), "steel", "X")
            solid("WestWall", (-19.5, 0, 1.6), (0.16, 15, 1.6))
            # At x=-17.90 the south edge of the riser grazes the path to P.
            solid(
                "Riser",
                (-17.90, 3.44 if self.pilot else 3.31, 1.7),
                (0.125, 0.125, 1.7),
                "steel",
                "Z",
            )
            if not self.pilot:
                solid("ServiceCabinet", (-18.95, 4.8, 1.1), (0.35, 0.68, 1.1), "steel")
        else:
            # Actual 1.4 m-radius tank with a separate, screened recovery bay.
            solid("Tank", (self.wall[0] + 1.404, 0, 1.9), (1.4, 1.4, 1.9), "steel", "Z")
            for k, (x, y, r) in enumerate(
                [(-11, -6.4, 1.4), (-21.1, -7.1, 1.45), (-6.5, 5.4, 1.2), (-7.7, -3.8, 0.7)]
            ):
                solid(f"Tank{k}", (x, y, 1.85), (r, r, 1.85), "steel", "Z")
            solid("Access", (-11.0, 5.7, 1.8), (0.12, 3.65, 1.8))
            solid("NorthBay", (-15.45, 9.35, 1.8), (4.57, 0.12, 1.8))
            solid("WestBay", (-20, 5.7, 1.8), (0.12, 3.65, 1.8))
            solid("DoorWest", (-17.9, 2.05, 1.8), (2.1, 0.12, 1.8))
            solid("DoorEast", (-11.95, 2.05, 1.8), (0.95, 0.12, 1.8))
            solid("Spine", (-19, -2.2, 1.6), (0.12, 4.2, 1.6))
            if not self.pilot:
                solid("ReturnPipe", (-18.85, 5.2, 2.9), (0.23, 2.6, 0.23), "steel", "Y")
                solid("PumpCabinet", (-18.9, 6.55, 0.95), (0.6, 1.1, 0.95), "steel")

    def equip(self, stage, cfg, path, treatment, seed):
        from pxr import Gf, Sdf, UsdGeom
        from radcounter.isaac.robot.real_robots import (
            author_surface_deposit,
            create_decontamination_activity_map,
        )

        from radcounter.core.surface_decontamination import irregular_deposition_field

        for name, point in [
            ("DisposalZone", self.receiver),
            ("DisposalStorage/WipeReceiver", self.receiver),
            ("DetectorStations/WallMonitor", self.xyz[0]),
            ("DetectorStations/RecoveryMonitor", self.xyz[1]),
        ]:
            stage.GetPrimAtPath("/World/" + name).GetAttribute("xformOp:translate").Set(
                Gf.Vec3d(*point)
            )
        if self.sheet_yaw:
            UsdGeom.Xformable(stage.GetPrimAtPath(cfg.shield_path)).AddRotateZOp().Set(
                self.sheet_yaw
            )
        stage.RemovePrim(cfg.decon_surface_path)

        def deposit(key, file, rng_seed, bq, dy, dz):
            field = irregular_deposition_field(rng=np.random.default_rng(rng_seed)).reshape(28, 48)
            create_decontamination_activity_map(file, total_activity_bq=bq, deposition_field=field)

            def surface(uv):
                t, z = uv[:, 0] + dy, uv[:, 1] + dz
                if self.code == "C":
                    return (
                        np.array(self.wall)
                        + np.c_[1.4 * (1 - np.cos(t / 1.4)), 1.4 * np.sin(t / 1.4), z]
                    )
                return np.array(self.wall) + np.c_[np.zeros_like(t), t, z] @ rotation(self.yaw).T

            obj = author_surface_deposit(
                stage,
                key,
                surface,
                (0.72, 0.56),
                field,
                file,
                (0.42, 0.46, 0.52),
                treatment_model_path=treatment,
            )
            obj.CreateAttribute("rad:decon:surfaceOrientation", Sdf.ValueTypeNames.String).Set(
                "vertical_x"
            )

        deposit(cfg.decon_surface_path, path, seed, 20e6, 0, 0)
        if self.code == "B":
            for i, y in enumerate((-2.3, 2.4) if self.pilot else (-3.1, 1.95)):
                deposit(
                    f"/World/Other{i}",
                    path.parent / f"other{i}.npz",
                    4891 + i,
                    (3 + i) * 1e6,
                    y,
                    -0.17 if i else 0.32,
                )
        if self.code == "C":
            deposit(
                "/World/Other0",
                path.parent / "other0.npz",
                4933,
                5e6,
                1.4 if self.pilot else 1.85,
                0.40,
            )


def layout(code, pilot=False):
    if code == "F":
        return replace(layout("A", pilot), code=code, rack=(20.65, 7.95, 0.0))
    if code == "A":
        return Layout(
            code,
            pilot,
            (14.39, 0.8, 1.15),
            0,
            (2.35, 0.94, 0.1),
            (0.50, 0.94, 0),
            (-0.65, 2.88, 0),
            0,
            (-1.55, 1.01, 0.8),
            (4.5, -1.5, 0),
            (10.75, -1.4, 0),
        )
    if code == "B":
        return Layout(
            code,
            pilot,
            (-8.293, 0.0, 1.15),
            18.0,
            (-11.65, 2.35, 0.1),
            (-13.55, 2.35, 0),
            (-14.95, 5.35, 0),
            0,
            (-18.58, 3.55 if pilot else 3.28, 0.90),
            (-16.38, -11.48, 0.0),
            (-16.42, 13.45, 0),
        )
    if code == "C":
        return Layout(
            code,
            pilot,
            (-8.293, 0.0, 1.15),
            0,
            (-12.75, 5, 0.1),
            (-14.60, 5, 0),
            (-15.95, 7.7, 0),
            12,
            (-17.25, 0.7, 0.90) if pilot else (-18.2, 0.15, 0.90),
            (-16.4, -6.4, 0.0),
            (-13.85, -1.95, 0),
        )
    raise ValueError(code)
