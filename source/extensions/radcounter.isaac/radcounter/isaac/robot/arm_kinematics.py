"""Keep the arm's IK and interpolation inside the loaded articulation's limits."""

from __future__ import annotations

import math
from xml.etree import ElementTree

import numpy as np


def constrained_urdf(xml, properties, indices):
    """Intersect named revolute limits in radians without editing either asset.

    In the Ridgeback/Franka asset joints 4 and 6 have tighter stops than the
    stand-alone Panda used by the bundled Lula description. Clipping a command
    at the drive would no longer realize the solved end-effector pose.
    """
    root = ElementTree.fromstring(xml)
    efforts = []
    for name, index in indices.items():
        joint = root.find(f"joint[@name='{name}']")
        if joint is None or joint.get("type") != "revolute" or joint.find("limit") is None:
            raise ValueError(f"missing revolute limits for {name}")
        limit = joint.find("limit")
        row = properties[index]
        lo, hi = float(limit.attrib["lower"]), float(limit.attrib["upper"])
        if row["hasLimits"]:
            if math.isnan(row["lower"]) or math.isnan(row["upper"]):
                raise ValueError(f"invalid PhysX limits for {name}")
            lo, hi = max(lo, float(row["lower"])), min(hi, float(row["upper"]))
        speed = min(float(row["maxVelocity"]), float(limit.attrib["velocity"]))
        effort = min(float(row["maxEffort"]), float(limit.attrib["effort"]))
        if not (
            math.isfinite(lo)
            and math.isfinite(hi)
            and lo < hi
            and math.isfinite(speed)
            and speed > 0
            and math.isfinite(effort)
            and effort > 0
        ):
            raise ValueError(f"incompatible joint limits for {name}")
        limit.attrib.update(lower=str(lo), upper=str(hi), velocity=str(speed), effort=str(effort))
        efforts.append(effort)
    return ElementTree.tostring(root, encoding="unicode"), np.asarray(efforts)


def arm_fraction(u):
    """Rest-to-rest interpolation with zero endpoint speed and acceleration."""
    return u**3 * (10 + u * (6 * u - 15))


def arm_steps(delta_rad, speed, acceleration, jerk, dt_s):
    """Duration from the maxima of the first three quintic derivatives."""
    span = np.abs(delta_rad)
    duration = max(
        np.max(1.875 * span / speed),
        np.sqrt(np.max((10 / math.sqrt(3)) * span / acceleration)),
        np.cbrt(np.max(60 * span / jerk)),
    )
    return math.ceil(duration / dt_s)
