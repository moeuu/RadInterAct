"""Measured predicates for the service latch and for unloaded, supported objects."""

from __future__ import annotations

import math
from collections import deque

import numpy as np


def engagement(opening, width, distance, forces):
    """Require a fitted, centered jaw pair bearing on the same service key."""
    f = np.asarray(forces, dtype=float)
    return bool(
        0.0 < width <= 0.08 and 0.0 <= distance <= 0.012
        and width - 0.004 <= opening <= width + 0.001
        and f.ndim == 2 and f.shape[1] == 2 and len(f) >= 3
        and np.isfinite(f).all() and np.all(f[-3:] >= 0.5)
    )


def quiet_and_upright(positions, orientations, support, *, upright=True):
    """60 Hz poses, scalar-first quaternions and contact impulses over the last 0.2 s."""
    x, q = np.asarray(positions), np.asarray(orientations)
    if len(x) < 13 or not all(support[-12:]) or not np.isfinite(x).all():
        return False
    if not np.allclose(np.linalg.norm(q, axis=1), 1, atol=1e-4):
        return False
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    return bool(
        np.linalg.norm(np.diff(x, axis=0), axis=1).max() < 0.00035
        and np.min(np.abs((q[1:] * q[:-1]).sum(axis=1))) > math.cos(0.0015)
        and (
            not upright or np.all(1 - 2 * (q[:, 1:3] ** 2).sum(axis=1) > math.cos(math.radians(3)))
        )
    )


def enable_contact_reporting(prim):
    # Offline USD geometry exports have no live solver or PhysX API.
    try:
        from pxr import PhysxSchema
    except ImportError:
        return

    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
    # Sleeping bodies do not produce the per-step impulses used for support checks.
    PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateSleepThresholdAttr(0.0)


def path_id(path):
    from pxr import PhysicsSchemaTools, Sdf

    return PhysicsSchemaTools.sdfPathToInt(Sdf.Path(path))


def contact_data():
    import omni.physx

    return omni.physx.get_physx_simulation_interface().get_contact_report()


class KeyContact:
    def __init__(self, hand, handle):
        self.fingers = tuple(path_id(hand.rsplit("/", 1)[0] + "/panda_" + side + "finger")
                             for side in ("left", "right"))
        self.handle = path_id(handle)
        self.samples = deque(maxlen=8)

    def read(self):
        headers, points = contact_data()
        forces = [0., 0.]
        for h in headers:
            if self.handle not in (h.collider0, h.collider1):
                continue
            for side, actor in enumerate(self.fingers):
                if actor in (h.actor0, h.actor1):
                    for k in range(
                        h.contact_data_offset, h.contact_data_offset + h.num_contact_data
                    ):
                        c = points[k]
                        forces[side] += abs(float(np.dot(c.impulse, c.normal))) * 60.
        self.samples.append(forces)
        return forces


def supported_by(actor_id, floor_ids=(), excluded=()):
    headers, points = contact_data()
    for h in headers:
        if actor_id not in (h.actor0, h.actor1):
            continue
        other = h.collider1 if h.actor0 == actor_id else h.collider0
        if other in excluded or (floor_ids and other not in floor_ids):
            continue
        for j in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
            point = points[j]
            if abs(point.normal[2]) > 0.85 and abs(point.impulse[2]) > 1e-4:
                return True
    return False
