"""Synchronized wheel, chassis and roller observations for the Isaac GUI run."""

from __future__ import annotations

import numpy as np
from radcounter.isaac.robot.mecanum import ROLLER_COUNT, WHEELS

NAMES = tuple(w.name for w in WHEELS)
ROLLERS = tuple(f"{w}Roller{i:02d}" for w in NAMES for i in range(ROLLER_COUNT))


def enable_reports(stage, chassis):
    """Report roller contacts without changing any collider, drive or material."""
    from pxr import PhysxSchema

    root = chassis.rsplit("/", 1)[0] + "/Mecanum/"
    for name in ROLLERS:
        prim = stage.GetPrimAtPath(root + name)
        if not prim:
            raise ValueError(f"missing roller {name}")
        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)


def contact_speeds(points, normals, centers, twist):
    """Tangential speed of the roller material point relative to the fixed floor."""
    v = twist[:, :3] + np.cross(twist[:, 3:], points - centers)
    tangent = v - normals * (v * normals).sum(1, keepdims=True)
    return np.linalg.norm(tangent, axis=1)


def material_speeds(points, normals, previous, current):
    """Displacement per step of the roller material at today's contacts.

    Use the contact on the current rigid roller to locate that same material
    point one physics tick earlier. The static floor has zero velocity.
    """

    def rotate(q, vector):
        xyz, w = q[:, :3], q[:, 3:]
        return vector + 2.0 * np.cross(xyz, np.cross(xyz, vector) + w * vector)

    # PhysX encodes link rotations as xyzw. Conjugate for the inverse.
    local = rotate(current[:, 3:] * [-1, -1, -1, 1], points - current[:, :3])
    prev = previous[:, :3] + rotate(previous[:, 3:], local)
    v = (points - prev) * 60
    return np.linalg.norm(v - (v * normals).sum(axis=1, keepdims=True) * normals, axis=1)


def panel_vertices(stage, chassis):
    """Imported side skins in the moving base frame. Neither is a collider."""
    from pxr import UsdGeom

    cache = UsdGeom.XformCache()
    local = []
    for i in (1, 2):
        prim = stage.GetPrimAtPath(f"{chassis}/visuals/mesh_{i}")
        transform, _ = cache.ComputeRelativeTransform(prim, stage.GetPrimAtPath(chassis))
        v = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
        local.append((np.c_[v, np.ones(len(v))] @ np.asarray(transform))[:, :3])
    return local


def panel_clearance(points, transform):
    """Lowest visual vertex above the z = 0 floor. PhysX returns (x,y,z,w)."""
    x, y, z, w = transform[3:]
    world_up = np.array([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)])
    return [transform[2] + np.min(v @ world_up) for v in points]


class WheelObserver:
    """Read the completed physics tick, before the next motor command."""

    def __init__(self, stage, world, rover, chassis):
        import omni.physx
        from pxr import PhysicsSchemaTools, Sdf

        self.world, self.robot = world, rover.robot
        self.physics = omni.physx.get_physx_simulation_interface()
        self.view = self.robot._articulation_view
        self.joints = [
            rover.dof_names.index(name)
            for name in [w.drive_name for w in WHEELS] + [k + "Axle" for k in ROLLERS]
        ]
        root = chassis.rsplit("/", 1)[0] + "/Mecanum/"
        self.panel = panel_vertices(stage, chassis)
        self.base = self.view.body_names.index(chassis.rsplit("/", 1)[-1])
        self.clearances = []
        self.previous = None
        self.displacements = []
        self.links = [self.view.body_names.index(k) for k in ROLLERS]
        self.hubs = [self.view.body_names.index(k) for k in NAMES]
        self.rollers = {
            PhysicsSchemaTools.sdfPathToInt(Sdf.Path(root + k + "/Tread")): i
            for i, k in enumerate(ROLLERS)
        }
        self.floor = {
            PhysicsSchemaTools.sdfPathToInt(p.GetPath())
            for p in stage.Traverse()
            if str(p.GetPath()).startswith("/World/Plant/") and p.GetName().endswith("Floor")
        }
        self.samples, self.angles, self.contact = [], [], []
        self.heights, self.details = [], []
        rover.wheel_observer = self.observe

    def observe(self, loaded, pose, target, rates, measured, omega, inferred):
        tick = int(self.world.current_time_step_index)
        self.samples.append(
            [tick, int(loaded), *pose, *target, *rates, *measured, omega, *inferred]
        )
        self.angles.append(np.asarray(self.robot.get_joint_positions())[self.joints])
        # A contact report is available only for the completed physical step.
        # Solver impulses weight multiple contact points within the same tick.
        if not loaded:
            return
        data = self.view._physics_view
        transforms = data.get_link_transforms()[0]
        centers = transforms[:, :3]
        self.clearances.append([tick, *panel_clearance(self.panel, transforms[self.base])])
        self.heights.append([tick, *centers[self.hubs, 2]])
        heads, values = self.physics.get_contact_report()
        ids, points, normals, impulse, distance = [], [], [], [], []
        for h in heads:
            a, b = h.collider0, h.collider1
            if b in self.rollers:
                a, b = b, a
            if a not in self.rollers or b not in self.floor:
                continue
            for j in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                c = values[j]
                normal = np.asarray(c.normal, float)
                strength = abs(np.dot(normal, c.impulse))
                if strength > 0 and abs(normal[2]) > 0.99:
                    ids.append(self.rollers[a])
                    points.append(tuple(c.position))
                    normals.append(normal)
                    impulse.append(strength)
                    distance.append(c.separation)
        out = np.zeros((4, 4))
        if ids:
            links = np.asarray(self.links)[ids]
            speed = contact_speeds(
                np.asarray(points),
                np.asarray(normals),
                centers[links],
                data.get_link_velocities()[0, links],
            )
            groups = np.asarray(ids) // ROLLER_COUNT
            weights = np.asarray(impulse)
            if self.previous is not None and self.previous[0] == tick - 1:
                speeds = material_speeds(
                    np.asarray(points),
                    np.asarray(normals),
                    self.previous[1][links],
                    transforms[links],
                )
                self.displacements.append([tick, np.average(speeds, weights=weights)])
            np.add.at(out[:, 0], groups, weights)
            np.add.at(out[:, 1], groups, weights * speed)
            np.minimum.at(out[:, 2], groups, distance)
            np.add.at(out[:, 3], groups, 1)
            # Independent short-window checks can use the contact points themselves.
            if tick % 30 == 0:
                self.details.extend(
                    [tick, i, w, d, v, *p]
                    for i, w, d, v, p in zip(ids, impulse, distance, speed, points, strict=True)
                )
        self.contact.append([tick, *out.ravel()])
        self.previous = (tick, transforms.copy())

    def arrays(self):
        return dict(
            wheels=np.asarray(self.samples),
            joint_angles=np.asarray(self.angles),
            hub_z=np.asarray(self.heights),
            panel_z=np.asarray(self.clearances),
            traction=np.asarray(self.contact),
            patch_motion=np.asarray(self.displacements),
            patches=np.asarray(self.details),
        )
