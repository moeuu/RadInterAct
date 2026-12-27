"""Rigid payloads. The same boxes determine mass, collision and material paths."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

DENSITY_KG_M3 = {"lead": 11350.0, "steel": 7850.0}
FOIL_M = 0.0004
XYZ = tuple[float, float, float]


class BoxPart(NamedTuple):
    name: str
    material: str
    center: XYZ
    size: XYZ

    @property
    def mass_kg(self) -> float:
        return float(np.prod(self.size) * DENSITY_KG_M3[self.material])


def screen_parts(grasp: XYZ) -> tuple[BoxPart, ...]:
    """A lead facing, two steel feet and uprights, two ties and a handle.

    Full dimensions in metres. The frame lies on the west side of the foil.
    Butt joints share a face and have no overlapping material volume.
    """
    end = grasp[0] - 0.04
    if end >= -0.006 or abs(grasp[1]) > 0.19 or not 0.21 <= grasp[2] <= 0.88:
        raise ValueError("handle must join the middle tie on the west side")
    parts = [
        BoxPart("Plate", "lead", (FOIL_M / 2, 0, 0.55), (FOIL_M, 0.44, 0.70)),
        BoxPart("TopTie", "steel", (-0.003, 0, 0.8975), (0.006, 0.416, 0.005)),
        BoxPart("GripTie", "steel", (-0.003, 0, grasp[2]), (0.006, 0.416, 0.005)),
        BoxPart("Handle", "steel", ((end - 0.006) / 2, *grasp[1:]), (-0.006 - end, 0.030, 0.004)),
    ]
    for side, y in (("Left", 0.210), ("Right", -0.210)):
        parts.append(BoxPart(side + "Foot", "steel", (0, y, 0.0015), (0.36, 0.020, 0.003)))
        parts.append(BoxPart(side + "Post", "steel", (-0.003, y, 0.4515), (0.006, 0.004, 0.897)))
    return tuple(parts)


def mass_properties(parts: tuple[BoxPart, ...]):
    """Total mass, center and inertia tensor about the center in screen axes."""
    mass = np.array([part.mass_kg for part in parts])
    centers = np.array([part.center for part in parts])
    center = np.average(centers, weights=mass, axis=0)
    inertia = np.zeros((3, 3))
    for part, m, delta in zip(parts, mass, centers - center, strict=True):
        squared = np.square(part.size)
        inertia += m * np.diag((squared.sum() - squared) / 12)
        inertia += m * (np.dot(delta, delta) * np.eye(3) - np.outer(delta, delta))
    return float(mass.sum()), center, inertia


def set_inertia(mass_api, parts: tuple[BoxPart, ...]) -> float:
    """Give PhysX the principal moments and a right-handed frame, returning mass in kg."""
    from pxr import Gf

    mass, center, inertia = mass_properties(parts)
    moments, axes = np.linalg.eigh(inertia)
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1
    # Gf uses row vectors. Each row is one principal direction in body axes.
    rotation = Gf.Matrix3d(*axes.T.ravel().tolist()).ExtractRotation().GetQuat()
    mass_api.CreateMassAttr(mass)
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*center.tolist()))
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*moments.tolist()))
    mass_api.CreatePrincipalAxesAttr(Gf.Quatf(rotation))
    return mass


def steel_case() -> tuple[BoxPart, ...]:
    """Closed 180 × 180 × 200 mm case with a clear interior and 0.8 mm walls."""
    t = 0.0008
    width = 0.18
    height = 0.20
    parts = []
    for suffix, sgn in (("A", 1), ("B", -1)):
        xy = sgn * (width - t) / 2
        z = sgn * (height - t) / 2
        parts.extend(
            (
                BoxPart("End" + suffix, "steel", (xy, 0, 0), (t, width, height - 2 * t)),
                BoxPart("Side" + suffix, "steel", (0, xy, 0), (width - 2 * t, t, height - 2 * t)),
                BoxPart("Cap" + suffix, "steel", (0, 0, z), (width, width, t)),
            )
        )
    return tuple(parts)


def top_handle(lower: float, grasp_z: float) -> tuple[BoxPart, ...]:
    """Center the grasp line above the load. The fingers close across y."""
    upper = grasp_z - 0.003
    return (
        BoxPart("ManipulatorHandle", "steel", (0, 0, grasp_z), (0.16, 0.03, 0.006)),
        *(
            BoxPart(
                side + "GripPost",
                "steel",
                (x, 0, (lower + upper) / 2),
                (0.006, 0.010, upper - lower),
            )
            for side, x in (("Front", 0.070), ("Back", -0.070))
        ),
    )


def carrier_parts() -> tuple[BoxPart, ...]:
    """A closed sample case on four legs. The point emitter is inside the void."""
    parts = [*steel_case(), *top_handle(0.1, 0.25)]
    for side, y in (("Left", 0.084), ("Right", -0.084)):
        parts.append(BoxPart(side + "Foot", "steel", (0, y, -0.498), (0.30, 0.020, 0.004)))
        for end, x in (("Front", 0.077), ("Back", -0.077)):
            parts.append(
                BoxPart(side + end + "Post", "steel", (x, y, -0.298), (0.006, 0.006, 0.396))
            )
    return tuple(parts)


def barrier_parts() -> tuple[BoxPart, ...]:
    """Portable striped barrier with feet and a handle above the top rail."""
    parts = [
        *top_handle(0, 0.12),
        BoxPart("GripBase", "steel", (0, 0, -0.0025), (0.16, 0.012, 0.005)),
    ]
    for side, y in (("Left", 0.336), ("Right", -0.336)):
        parts.extend(
            (
                BoxPart(side + "Foot", "steel", (0, y, -0.648), (0.36, 0.020, 0.004)),
                BoxPart(side + "Post", "steel", (0, y, -0.3255), (0.008, 0.008, 0.641)),
            )
        )
    for i, z in enumerate((-0.03, -0.24, -0.45)):
        parts.append(BoxPart(f"Rail{i}", "steel", (0, 0, z), (0.0013, 0.664, 0.05)))
    return tuple(parts)
