"""A two-bay, driven-lid station and independently simulated wipe cartridges."""

from __future__ import annotations

import numpy as np

from .dry_contact_tool import PAD_COLLIDER_RELATION, PAD_FACE_OFFSET_M
from .payloads import BoxPart, set_inertia

COVER = BoxPart("Cover", "steel", (0.0, 0.0, 0.0), (0.32, 0.605, 0.018))
# The face is the local origin. The pad, backing and coupling lie behind it.
HALF = np.array([0.095, 0.075, 0.077])
CLEAR = np.array([0.140, 0.130])
STROKE = 0.36
FLOOR = 0.405
RIM = 0.630
SEAT_STEPS = 18
BLUE = (0.035, 0.265, 0.32)
STEEL = (0.26, 0.32, 0.34)
YELLOW = (0.94, 0.49, 0.043)


def bounds(p, rotation):
    """Axis-aligned extents of the entire rotated cartridge envelope."""
    middle = np.asarray(p) - rotation[:, 2] * HALF[2]
    extent = abs(rotation) @ HALF
    return middle - extent, middle + extent


def inside(p, rotation, center):
    low, high = bounds(p, rotation)
    return bool(
        np.all(low[:2] >= center - CLEAR)
        and np.all(high[:2] <= center + CLEAR)
        and FLOOR - 0.003 <= low[2] <= FLOOR + 0.004
        and high[2] < RIM - 0.004
    )


def aligned(p, rotation, goal):
    """A keyed, downward coupling tolerates at most 4 mm and 2 degrees."""
    return bool(
        np.linalg.norm(np.asarray(p) - goal) <= 0.004
        and np.trace(rotation @ np.diag([-1.0, 1.0, -1.0])) >= 1 + 2 * np.cos(np.deg2rad(2))
    )


def seating_run(previous, *, support, contained, released, open_lid, translation, angle):
    if (
        support
        and contained
        and released
        and open_lid
        and 0 <= translation < 0.0004
        and 0 <= angle < 0.003
    ):
        return previous + 1
    return 0


class ExchangeStation:
    """Slots face the approaching mobile base. The clean cradle is on its right."""

    def __init__(self, receiver, notify=None):
        self.center = np.asarray(receiver[:2], dtype=float)
        self.slots = [self.center, self.center + [0, 0.306]]
        self.clean = self.center + [-0.042, -0.325]
        self.pads = ["/World/CartridgeA", "/World/CartridgeB"]
        self.path = "/World/DisposalStorage/WipeReceiver"
        self.notify = notify or (lambda event: None)
        self.index = 0
        self.latched = True
        self.seated_ticks = 0
        self.events = []

    @property
    def closed(self):
        return np.r_[self.center + [0.0, 0.153], RIM + 0.017]

    def fixed_parts(self):
        parts = []

        def box(name, p, dims, color=STEEL):
            parts.append((BoxPart(name, "steel", tuple(p), tuple(dims)), color))

        x, y = self.center

        for i, (u, v) in enumerate(self.slots):
            box(f"Floor{i}", (u, v, FLOOR - 0.032), (0.304, 0.284, 0.064), BLUE)

            for sign, suffix in ((1, "Plus"), (-1, "Minus")):
                h = RIM - FLOOR
                box(
                    f"Side{i}" + suffix,
                    (u + sign * 0.146, v, FLOOR + h / 2),
                    (0.012, 0.284, h),
                    BLUE,
                )
                box(
                    f"End{i}" + suffix, (u, v + sign * 0.136, FLOOR + h / 2), (0.28, 0.012, h), BLUE
                )
            for j, s in enumerate((-1, 1)):
                box(
                    f"Stand{i}_{j}",
                    (u + 0.089 * s, v, (FLOOR - 0.064) / 2),
                    (0.044, 0.244, FLOOR - 0.064),
                )
        box("Cradle", (*self.clean, RIM - 0.015), (0.272, 0.235, 0.030))
        box("Pedestal", (*self.clean, (RIM - 0.03) / 2), (0.11, 0.14, RIM - 0.03))
        for j, cy in enumerate((y - 0.165, y + 0.471)):
            box(f"Rail{j}", (x + 0.171, cy, RIM + 0.002), (0.679, 0.021, 0.046))

        return parts

    def author(self, stage, cfg):
        """Build the station before physics starts. Keep the sprung wrist DOF."""
        from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade

        from .real_robots import _cube

        self.stage = stage
        for prim in stage.Traverse():
            if prim.IsA(UsdPhysics.Scene):
                PhysxSchema.PhysxSceneAPI.Apply(prim).CreateEnableCCDAttr(True)
        self.mount = cfg.decon_tool_path
        wrist = self.mount.rsplit("/", 1)[0]
        for obj in (
            self.path,
            wrist + "/MountingFlange",
            wrist + "/LoadCellHousing",
            self.mount + "/PadCassette",
            self.mount + "/Pad",
        ):
            stage.RemovePrim(obj)
        coupler = stage.GetPrimAtPath(self.mount)
        coupler.RemoveProperty(PAD_COLLIDER_RELATION)
        UsdPhysics.MassAPI(coupler).GetMassAttr().Set(0.10)
        root = UsdGeom.Xform.Define(stage, self.path)
        # Receiver coordinates are world coordinates, even below translated storage.
        root.SetResetXformStack(True)
        zone = stage.GetPrimAtPath("/World/DisposalZone")
        if zone:
            # Public destination for a prospective wipe, never read source truth.
            for i, slot in enumerate(self.slots):
                name = self.path + "/Bay" + str(i)
                UsdGeom.Xform.Define(stage, name).AddTranslateOp().Set(
                    Gf.Vec3d(*slot, FLOOR + 0.020)
                )
            zone.CreateAttribute("rad:disposal:wipeReceiver", Sdf.ValueTypeNames.String).Set(
                self.path + "/Bay0"
            )

        def block(path, p, dims, color, material=None):
            prim = _cube(stage, path, translate=p, half_scale=np.array(dims) * 0.5, color=color)
            shape = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            shape.CreateContactOffsetAttr(0.0015)
            shape.CreateRestOffsetAttr(0.0)
            if material:
                for key, value in (("id", material), ("mode", "solid")):
                    prim.CreateAttribute("rad:material:" + key, Sdf.ValueTypeNames.String).Set(
                        value
                    )
            return prim

        def box(name, p, dims, color=STEEL):
            return block(self.path + "/" + name, p, dims, color, "steel")

        self.bases = []
        for part, color in self.fixed_parts():
            obj = box(part.name, part.center, part.size, color)
            if part.name.startswith("Floor"):
                self.bases.append(obj.GetPath())
        lid = UsdGeom.Xform.Define(stage, self.path + "/Slide")
        lid.AddTranslateOp().Set(Gf.Vec3d(*self.closed))
        block(str(lid.GetPath()) + "/Cover", COVER.center, COVER.size, YELLOW, COVER.material)
        UsdPhysics.RigidBodyAPI.Apply(lid.GetPrim())
        set_inertia(UsdPhysics.MassAPI.Apply(lid.GetPrim()), (COVER,))
        slide = UsdPhysics.PrismaticJoint.Define(stage, self.path + "/Guide")
        slide.CreateBody1Rel().SetTargets([lid.GetPath()])
        slide.CreateLocalPos0Attr(Gf.Vec3f(*self.closed))
        slide.CreateAxisAttr("X")
        slide.CreateLowerLimitAttr(0)
        slide.CreateUpperLimitAttr(STROKE)
        motor = UsdPhysics.DriveAPI.Apply(slide.GetPrim(), "linear")
        motor.CreateTypeAttr("force")
        motor.CreateStiffnessAttr(4800.0)
        motor.CreateDampingAttr(720.0)
        motor.CreateMaxForceAttr(220.0)
        self.target = motor.CreateTargetPositionAttr(0.0)
        self.joints = []
        for i, path in enumerate(self.pads):
            obj = UsdGeom.Xform.Define(stage, path)
            if i:
                obj.AddTranslateOp().Set(Gf.Vec3d(*self.clean, RIM + 0.001))
                obj.AddOrientOp().Set(Gf.Quatf(0.0, 0.0, 1.0, 0.0))
            else:
                obj.MakeMatrixXform().Set(UsdGeom.XformCache().GetLocalToWorldTransform(coupler))
            prim = obj.GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(prim)
            mass = UsdPhysics.MassAPI.Apply(prim)
            mass.CreateMassAttr(0.25)
            mass.CreateCenterOfMassAttr(Gf.Vec3f(0, 0, -0.034))
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.00078, 0.0011, 0.00135))
            phys = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            phys.CreateSleepThresholdAttr(0.0)
            phys.CreateEnableCCDAttr(True)
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
            face = block(path + "/Pad", (0, 0, -0.011), (0.190, 0.15, 0.022), (0.025, 0.57, 0.56))
            material = UsdShade.Material(stage.GetPrimAtPath(self.mount + "/PadMaterial"))
            UsdShade.MaterialBindingAPI.Apply(face).Bind(material, materialPurpose="physics")
            block(path + "/Back", (0, 0, -0.037), (0.190, 0.15, 0.030), (0.18, 0.25, 0.29))
            block(path + "/Socket", (0, 0, -0.084), (0.056, 0.048, 0.064), YELLOW)
            block(path + "/Key", (0, 0, -0.135), (0.026, 0.04, 0.038), STEEL)
            prim.CreateRelationship(PAD_COLLIDER_RELATION).SetTargets([face.GetPath()])
            # Both source frames remain on the physical body. Only the ownership changes.
            stored = UsdGeom.Xform.Define(stage, path + "/StoredActivity")
            stored.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.02))
            isotope = (
                stage.GetPrimAtPath(cfg.decon_surface_path)
                .GetAttribute("rad:source:isotopeId")
                .Get()
            )
            for key, kind, value in (
                ("role", "String", "source"),
                ("source:type", "String", "point"),
                ("source:isotopeId", "String", isotope),
                ("source:activityBq", "Double", 0.0),
                ("source:enabled", "Bool", True),
                ("source:hiddenFromEstimator", "Bool", False),
            ):
                stored.GetPrim().CreateAttribute(
                    "rad:" + key, getattr(Sdf.ValueTypeNames, kind)
                ).Set(value)
            # Allocate both emitters before the runtime creates source-specific streams.
            retained = UsdGeom.Xform.Define(stage, path + "/RetainedActivity")
            retained.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.02))
            for attr in stored.GetPrim().GetAttributes():
                if attr.GetName().startswith("rad:"):
                    retained.GetPrim().CreateAttribute(attr.GetName(), attr.GetTypeName()).Set(
                        attr.Get()
                    )
            self.joints.append(path + "/Latch")
        self.lock(0)

    def lock(self, index):
        from pxr import UsdPhysics

        joint = UsdPhysics.FixedJoint.Define(self.stage, self.joints[index])
        joint.CreateBody0Rel().SetTargets([self.mount])
        joint.CreateBody1Rel().SetTargets([self.pads[index]])
        joint.CreateExcludeFromArticulationAttr(True)
        if index:
            # Preserve the residual alignment of the real coupling. A joint
            # between two nominal origins could snap the pad off the rack.
            from pxr import Gf, UsdGeom

            cache = UsdGeom.XformCache()
            local = cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(self.pads[index]))
            local *= cache.GetLocalToWorldTransform(
                self.stage.GetPrimAtPath(self.mount)
            ).GetInverse()
            joint.CreateLocalPos0Attr(Gf.Vec3f(local.ExtractTranslation()))
            joint.CreateLocalRot0Attr(Gf.Quatf(local.ExtractRotationQuat()))

    def attached(self):
        return self.index < len(self.joints) and bool(
            self.stage.GetPrimAtPath(self.joints[self.index])
        )

    def connect(self, handler, rover):
        import omni.physx
        from pxr import PhysicsSchemaTools

        self.handler = handler
        handler.exchange = self
        self.rover = rover
        rover.exchange = self
        self.phys = omni.physx.get_physx_simulation_interface()
        self.ids = [
            {
                PhysicsSchemaTools.sdfPathToInt(base),
                PhysicsSchemaTools.sdfPathToInt(self.stage.GetPrimAtPath(p + "/Pad").GetPath()),
            }
            for base, p in zip(self.bases, self.pads, strict=True)
        ]

    def pose(self, path):
        from pxr import UsdGeom

        transform = UsdGeom.XformCache().GetLocalToWorldTransform(self.stage.GetPrimAtPath(path))
        return np.array(transform.ExtractTranslation()), np.array(
            transform.ExtractRotationMatrix()
        ).T

    def lid(self):
        return float(self.pose(self.path + "/Slide")[0][0] - self.closed[0])

    def step(self):
        self.rover._step(None, 0)

    def move_cover(self, opening):
        goal = STROKE if opening else 0.0
        start = self.lid()
        self.notify("open" if opening else "close")
        for t in np.linspace(0.0, 1.0, 85):
            self.target.Set(start + (goal - start) * t * t * (3 - 2 * t))
            self.step()
        stable = 0
        last = self.lid()
        for _ in range(120):
            self.step()
            now = self.lid()
            stable = stable + 1 if abs(now - goal) < 0.001 and abs(now - last) < 0.0002 else 0
            if stable >= 6:
                return
            last = now
        raise RuntimeError(f"Cover missed its stop: {self.lid()}")

    def move(self, xy, height, steps=70):
        # The Lula right_gripper frame is 100 mm along the hand axis.
        # Repeat IK against the settled mobile base, using the measured coupling
        # error. A successful IK call alone never authorizes a release.
        target = np.r_[xy, height]
        goal = target + [0, 0, PAD_FACE_OFFSET_M - 0.100]
        for attempt in range(3):
            report = self.rover.move_hand(
                goal,
                interpolation_steps=steps if attempt == 0 else 30,
                tolerance_m=0.004,
                settle_steps=36,
                contact_precision=True,
            )
            for _ in range(12):
                self.step()
            actual, r = self.pose(self.mount)
            delta = target - actual
            if report.success and aligned(actual, r, target):
                return
            if report.steps == 0 or np.linalg.norm(delta) > 0.025:
                break
            # A chassis offset is handled by the new IK base. Correct the
            # remaining flange-to-tool offset using actual joint feedback.
            goal = self.rover.end_effector_position() + delta
        raise RuntimeError(f"Unreachable exchange pose {target}: {actual}, {report}")

    def supported(self):
        headers, contacts = self.phys.get_contact_report()
        for pair in headers:
            if {pair.collider0, pair.collider1} == self.ids[self.index]:
                for j in range(
                    pair.contact_data_offset, pair.contact_data_offset + pair.num_contact_data
                ):
                    if abs(contacts[j].impulse[2]) > 0.0001:
                        return True
        return False

    def require_seated(self, path):
        if (
            self.index >= len(self.pads)
            or path != self.pads[self.index]
            or self.latched
            or self.attached()
            or self.lid() < STROKE - 0.002
            or self.seated_ticks < SEAT_STEPS
            or not inside(*self.pose(path), self.slots[self.index])
        ):
            raise ValueError("cartridge not settled in the open assigned bay")

    def inventory(self):
        """Two held and two stored amounts, in Bq, independent of the active tool."""
        return np.array(
            [
                self.stage.GetPrimAtPath(path + "/" + state)
                .GetAttribute("rad:source:activityBq")
                .Get()
                for state in ("RetainedActivity", "StoredActivity")
                for path in self.pads
            ],
            dtype=float,
        )

    def commit(self):
        self.seated_ticks = 0
        self.index += 1
        if self.index < len(self.slots) and hasattr(self, "stage"):
            zone = self.stage.GetPrimAtPath("/World/DisposalZone")
            if zone:
                zone.GetAttribute("rad:disposal:wipeReceiver").Set(
                    self.path + "/Bay" + str(self.index)
                )

    def store(self):
        if self.index >= len(self.pads):
            raise ValueError("both bays are occupied")
        path = self.pads[self.index]
        xy = self.slots[self.index]
        if not self.latched or not self.attached() or path != self.handler.tool_path:
            raise ValueError("no matching loaded cartridge")
        self.move_cover(True)
        self.notify("lower")
        self.move(xy, RIM + 0.095, 100)
        self.move(xy, RIM + 0.014, 65)
        self.notify("unlatch")
        if self.rover.set_gripper(0.035, steps=24) < 0.064:
            raise RuntimeError("Fingers did not clear the cartridge")
        p, r = self.pose(path)
        if not aligned(p, r, np.r_[xy, RIM + 0.014]) or self.lid() < STROKE - 0.002:
            raise RuntimeError(f"release alignment: {p}, {r}, lid={self.lid()}")
        self.notify("release")
        self.stage.RemovePrim(self.joints[self.index])
        self.latched = False
        self.seated_ticks = 0
        first_hit = None
        for tick in range(180):
            self.step()
            prev, axis = p, r
            p, r = self.pose(path)
            hit = self.supported()
            if hit and first_hit is None:
                first_hit = tick + 1
            self.seated_ticks = seating_run(
                self.seated_ticks,
                support=hit,
                contained=inside(p, r, xy),
                released=not self.attached(),
                open_lid=self.lid() >= STROKE - 0.002,
                translation=np.linalg.norm(prev - p),
                angle=np.arccos(np.clip((np.trace(axis.T @ r) - 1) / 2, -1, 1)),
            )
            if self.seated_ticks >= SEAT_STEPS:
                break
        else:
            raise RuntimeError(f"cartridge not seated: {p}, first support={first_hit}")
        amount = self.handler.deposit_pad()
        self.events.append(
            dict(first_contact=first_hit, settled=tick + 1, bq=amount, position=p.tolist())
        )
        self.notify("stored")
        self.move(xy, RIM + 0.095, 60)
        self.move_cover(False)
        return amount

    def visit(self, *, from_wall=False):
        """Drive along the catalogued delivery route. No inventory edits in transit."""
        x, y = self.center

        def drive(points, reverse=False):
            for u, v, yaw in points:
                leg = self.rover.navigate_to(
                    (u, v),
                    yaw,
                    keep_heading=reverse,
                    tolerance_m=0.025 if yaw is not None else 0.075,
                )
                if leg.success:
                    continue
                actual = self.rover.base_pose()
                if (
                    reverse
                    or yaw is None
                    or "stalled" not in leg.message
                    or np.linalg.norm(actual[:2] - [u, v]) > 0.06
                    or abs(actual[2] - yaw) > 0.12
                ):
                    raise RuntimeError(leg.message)
                # A wheel stall in the last few mm warrants one measured
                # redock. No relaxed terminal tolerances or pose writes.
                self.notify("redock")
                back = (u - 0.18 * np.cos(yaw), v - 0.18 * np.sin(yaw), yaw)
                drive([back, (u, v, yaw)], reverse=True)

        if from_wall:
            surface = self.rover.config.decon_workbench_center_m
            # Back straight away from the surface before attempting any pivot.
            drive([(surface[0] - 1.52, surface[1], None)], True)
        if not self.rover.stow_arm().success:
            raise RuntimeError("cannot stow for receiver transit")
        if np.linalg.norm(self.rover.base_pose()[:2] - [x - 0.74, y]) < 0.03:
            drive([(x - 0.74, y, 0.0)])
            return
        if x > 0 and self.rover.base_pose()[0] > 6:
            drive(
                [(12.05, -1.45, None), (9.90, -1.50, None), (5.45, -1.50, None), (3.2, -1.50, None)]
            )
        elif x < 0 and self.rover.base_pose()[0] > x:
            drive(
                [
                    (x + 1.15, 0.25, None),
                    (x - 1.68, 0.35, None),
                    (x - 1.68, y, 0.0),
                    (x - 0.74, y, 0.0),
                ]
            )
            return
        if x > 0:
            # Make the final pivot west of the service drum. An approach from
            # the south swings the folded wrist and cartridge into the drum.
            drive([(x - 2.0, -1.5, None), (x - 2.0, y, 0.0), (x - 0.74, y, 0.0)])
        else:
            drive([(x - 0.74, y - 1.4, 0.0), (x - 0.74, y, 0.0)])

    def deliver(self, *, from_wall):
        self.notify("carry")
        self.visit(from_wall=from_wall)
        deposited = self.store()
        if not self.rover.stow_arm().success:
            raise RuntimeError("withdrawal failed after deposit")
        return deposited

    def ensure_loaded(self):
        if not self.latched:
            if self.index != 1:
                raise RuntimeError("No clean cartridge available")
            self.visit()
            self.load_clean()
        self.grip()

    def grip(self):
        opening = self.rover.set_gripper(0.020, steps=30)
        if not 0.037 <= opening <= 0.044:
            raise RuntimeError(f"Cartridge grip missed the keyed coupling: {opening}")

    def load_clean(self):
        if self.index != 1 or self.latched:
            raise ValueError("clean cartridge unavailable")
        self.notify("align")
        path = self.pads[1]
        self.move(self.clean, RIM + 0.095, 90)
        self.move(self.clean, RIM + 0.001, 70)
        p, r = self.pose(path)
        a, ar = self.pose(self.mount)
        if not aligned(a, ar, p) or not aligned(p, r, np.r_[self.clean, RIM]):
            raise RuntimeError(f"coupling missed: {a}, {p}, {ar}, {r}")
        self.notify("grip")
        self.grip()
        p, r = self.pose(path)
        a, ar = self.pose(self.mount)
        if not aligned(a, ar, p) or not aligned(p, r, np.r_[self.clean, RIM]):
            raise RuntimeError("spare moved during grip")
        self.lock(1)
        self.notify("latch")
        for _ in range(10):
            self.step()
        self.move(self.clean, RIM + 0.095, 70)
        p, r = self.pose(path)
        a, ar = self.pose(self.mount)
        if p[2] < RIM + 0.08 or not aligned(p, r, a):
            raise RuntimeError("cartridge failed lift check")
        self.latched = True
        self.handler.mount_pad(path)
        self.notify("ready")
