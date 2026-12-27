"""Prespecified material scenes and probes for the contact and placement study.

All coordinates are in metres in the validation USD world. Leave the task wall,
its visible emission mesh, the drum and the parked mobile plate in place.
Only use the changed facility layouts for the fixed-path treatment study.
"""

from __future__ import annotations

import numpy as np

LAYOUTS = ("open", "rooms", "pipes", "near")
R, W, P = 4, 2, 0
NEAR_WALL = slice(6, 12)
PLANNED = (-1.56, 0.91, 0.0, 1.0, 0.0, 0.0, 0.0)
STORE = (-4.6, 2.6, 0.02)
LOCAL_STORE = (11.3, -1.0, 0.02)


def receiver(layout):
    if layout not in (*LAYOUTS, "blocked"):
        raise ValueError(layout)
    return np.array(LOCAL_STORE if layout == "near" else STORE)


def apply_layout(stage, layout):
    from pxr import Gf, Sdf
    from radcounter.isaac.robot.real_robots import _cube, _cylinder

    receiver(layout)
    if layout == "blocked":
        # Visible collision obstacle projecting from the edge of the
        # work area. Its upstream face sets the raster clearance.
        bracket = _cube(
            stage,
            "/World/ServiceBracket",
            translate=(14.23, 1.10, 1.15),
            half_scale=(0.13, 0.10, 0.43),
            color=(0.76, 0.46, 0.12),
        )
        for prop, val in (("id", "steel"), ("mode", "solid")):
            bracket.CreateAttribute("rad:material:" + prop, Sdf.ValueTypeNames.String).Set(val)
    if layout == "open":
        # An unpartitioned hall with the backing wall, floor, open receiver
        # and the original three pieces of movable equipment. Keep all floor
        # slabs including the work area. There is no phantom panel source.
        for p in (
            "/World/RemoteDeconFacility/Equipment",
            "/World/StagingLeadShield",
            "/World/Environment/WallWest",
            "/World/Environment/WallNorth",
            "/World/Environment/WallSouth",
        ):
            stage.RemovePrim(p)
        for prim in list(stage.GetPrimAtPath("/World/RemoteDeconFacility").GetChildren()):
            name = prim.GetName()
            if name != "DeconRoomEastWall" and not name.endswith("Floor"):
                stage.RemovePrim(prim.GetPath())
        for name in ("WestWall", "SouthWall", "NorthWall"):
            stage.RemovePrim("/World/DisposalStorage/" + name)
    if layout == "near":
        for name, z in (("DisposalZone", 0.02), ("DisposalStorage", 0.0)):
            stage.GetPrimAtPath("/World/" + name).GetAttribute("xformOp:translate").Set(
                Gf.Vec3d(*LOCAL_STORE[:2], z)
            )
    if layout == "pipes":
        # A service aisle bounded by steel equipment, with two overhead
        # pipe runs and four vertical pipes. Keep clear of probe volumes.
        root = "/World/ServiceAisle"
        stage.DefinePrim(root, "Xform")
        color = (0.25, 0.35, 0.43)

        def tag(obj):
            for prop, val in (("id", "steel"), ("mode", "solid")):
                obj.CreateAttribute(
                    "rad:material:" + prop, Sdf.ValueTypeNames.String, custom=True
                ).Set(val)

        for i, (pos, half) in enumerate(
            [
                ((11.9, 2.81, 1.05), (1.55, 0.20, 1.05)),
                ((11.8, -0.65, 0.86), (0.86, 0.20, 0.86)),
                ((3.6, 0.90, 1.0), (0.20, 1.12, 1.0)),
                ((-1.43, -1.62, 0.92), (1.13, 0.19, 0.92)),
                ((-2.94, 1.07, 0.81), (0.21, 0.56, 0.81)),
                ((8.0, -0.77, 1.35), (1.4, 0.12, 1.35)),
                ((8.0, -2.23, 1.35), (1.4, 0.12, 1.35)),
            ]
        ):
            tag(_cube(stage, f"{root}/Cabinet{i}", translate=pos, half_scale=half, color=color))
        for i, (x, y) in enumerate(((10.4, 2.35), (12.78, 2.2), (11.92, -0.25), (12.88, -0.23))):
            tag(
                _cylinder(
                    stage,
                    f"{root}/Pipe{i}",
                    translate=(x, y, 1.21),
                    half_extent=(0.12, 0.12, 1.2),
                    axis="Z",
                    color=color,
                )
            )
        for i, y in enumerate((0.17, 1.43)):
            tag(
                _cylinder(
                    stage,
                    f"{root}/Header{i}",
                    translate=(12.1, y, 2.69),
                    half_extent=(1.94, 0.14, 0.14),
                    axis="X",
                    color=color,
                )
            )


def probes(layout):
    # The six evaluation probes at each range have identical y,z offsets.
    # They are transparent numerical monitors; no robot station is added.
    wx, wy, _ = receiver(layout)
    result = [
        [0, 0, 0.8],
        [-3.2, -2.4, 0.8],
        [wx + 1.4, wy - 0.2, 0.8],
        [3.2, -2.4, 0.8],
        [11.1, 1.65, 0.8],
        [-4.1, -2.5, 0.72],
    ]
    result.extend(
        [x, y, z] for x in (13.79, 11.10) for y in (0.56, 0.8, 1.04) for z in (0.98, 1.32)
    )
    return np.array(result)


def edge_probes():
    # Fan across the shadow of the lead plate as seen from the receiver.
    # P is at y=0. The outer pair stays outside the direct shadow.
    xyz = probes("rooms")
    xyz[6:] = [
        (0, y, 0.8)
        for y in (-1.3, -0.88, -0.56, -0.42, -0.30, -0.16, 0.16, 0.30, 0.42, 0.56, 0.88, 1.3)
    ]
    return xyz
