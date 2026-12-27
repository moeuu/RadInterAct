"""Dual-camera Isaac GUI for the four-room mission, captured from its X11 window.

The right-hand camera sees a paint index attached to the actual right-front
hub. All annotation is display-only. The 60 Hz trajectory, controller and
20 s measurements are unchanged. No recorded poses drive the vehicles.
"""

from __future__ import annotations

import os
import subprocess
from collections import deque
from math import cos, sin

import numpy as np
from multisite_state import rooms
from wheel_observer import WheelObserver

WIDTH, HEIGHT = 1856, 1044
BLUE = 0xFFECC17F
AMBER = 0xFF65C7F8
TEXT = 0xFFF5F5F2
MUTED = 0xFFBDB7AF
STAGES = dict(
    initial="Initial survey",
    held="First wipe",
    stored="First delivery",
    shield="Screen placed",
    final="Second delivery",
    stopped="Stopped",
)


class DisplayRates:
    """Compute dashboard rates from actual angular and base displacements.

    The camera still shows the raw motion. A trailing 0.20 s readout is
    stable under individual roller hand-offs. Do not filter controller
    inputs, the underlying 60 Hz observations or the image sequence.
    """

    def __init__(self):
        self.history = deque(maxlen=7)

    def update(self, tick, pose, angles):
        self.history.append((tick, np.array(pose), np.array(angles)))
        start, prev, _ = self.history[0]
        if tick == start:
            return np.zeros(7)
        elapsed = (tick - start) / 60.0
        if elapsed > 0.20:
            raise RuntimeError("missed a display tick")
        # Max hub speed can exceed pi radians over 0.20 s. Sum the
        # unwrapped increments between frames rather than wrapping the total.
        turn = np.diff([p[2] for p in self.history], axis=0)
        shaft = np.arctan2(np.sin(turn), np.cos(turn)).sum(axis=0)
        dx, dy, da = pose - prev
        da = np.arctan2(np.sin(da), np.cos(da))
        heading = prev[2] + da / 2
        c, s = cos(heading), sin(heading)
        return np.r_[shaft, c * dx + s * dy, -s * dx + c * dy, np.degrees(da)] / elapsed


def display_geometry(stage, chassis, layout):
    """Color existing geometry and add non-colliding visual marks at floor level."""
    from pxr import Gf, UsdGeom, UsdLux
    from radcounter.isaac.robot.mecanum import WHEELS

    root = chassis.rsplit("/", 1)[0] + "/Mecanum/"
    for w in WHEELS:
        s = np.sign(w.y_m)
        mark = UsdGeom.Cube.Define(stage, root + w.name + "/Paint")
        mark.CreateSizeAttr(1)
        mark.AddTranslateOp().Set(Gf.Vec3d(0.0, s * 0.0341, 0.031))
        mark.AddScaleOp().Set(Gf.Vec3f(0.009, 0.00015, 0.032))
        mark.CreateDisplayColorAttr([Gf.Vec3f(1, 0.72, 0.15)])
        disk = UsdGeom.Cylinder.Define(stage, root + w.name + "/Axle")
        disk.CreateAxisAttr("Y")
        disk.CreateRadiusAttr(0.012)
        disk.CreateHeightAttr(0.001)
        disk.AddTranslateOp().Set(Gf.Vec3d(0.0, s * 0.0343, 0.0))
        disk.CreateDisplayColorAttr([Gf.Vec3f(0.47, 0.47, 0.45)])
    key = UsdLux.DistantLight.Define(stage, "/Key")
    key.CreateAngleAttr(9.0)
    key.CreateIntensityAttr(470)
    key.AddRotateXYZOp().Set(Gf.Vec3f(29, -22, -24))
    spot = UsdLux.SphereLight.Define(stage, "/WheelInspector")
    spot.CreateRadiusAttr(0.017)
    spot.CreateIntensityAttr(33000.0)
    spot.CreateSpecularAttr(0.0)
    extents = []

    def color(name, rgb):
        item = stage.GetPrimAtPath("/World/Plant/" + name)
        UsdGeom.Gprim(item).CreateDisplayColorAttr().Set([Gf.Vec3f(*rgb)])

    for part in layout.primitives:
        if part.category == "equipment":
            color(part.path, part.color)
        elif part.category == "wall":
            color(part.path, (0.385, 0.415, 0.435))
        if part.category == "floor":
            color(part.path, (0.22, 0.24, 0.25))
            extents.append((part.center_m, part.half_extent_m))
    color("ServiceFloor", (0.22, 0.24, 0.25))
    extents.append(((0, 0, 0), (6, 4, 0)))
    marks = []
    for center, half in extents:
        for axis in (0, 1):
            left, right = center[axis] - half[axis], center[axis] + half[axis]
            for val in np.arange(np.ceil(left), right):
                mid = np.array(center, float)
                mid[axis], mid[2] = val, 0.00015
                dx, dy = (0.003, half[1]) if axis == 0 else (half[0], 0.003)
                marks.extend(
                    (mid + [x, y, 0]).tolist()
                    for x, y in [(-dx, -dy), (dx, -dy), (dx, dy), (-dx, dy)]
                )
    surface = UsdGeom.Mesh.Define(stage, "/FloorReferences")
    surface.CreatePointsAttr(marks)
    surface.CreateFaceVertexIndicesAttr(list(range(len(marks))))
    surface.CreateFaceVertexCountsAttr([4] * (len(marks) // 4))
    surface.CreateSubdivisionSchemeAttr("none")
    surface.CreateDisplayColorAttr([Gf.Vec3f(0.13, 0.145, 0.157)])
    return spot.AddTranslateOp()


def room_section(x, y):
    if y > 5.45:
        return "rack" if x > 18.4 else "east" if x > 12.4 else "bay"
    if y > 1.58:
        return "north"
    if x > 12.45:
        return "wall"
    if x > 10.5:
        return "cell"
    return "west" if x > 4.2 else "case"


# Fixed offsets referenced to the world to show a pivot against the floor.
# A corridor calls for a steeper view while keeping the wheel in close-up.
OFFSETS = {
    "rack": (-0.7, -2.1, 1.47),
    "east": (1.16, -0.78, 2.12),
    "bay": (-0.72, 1.43, 1.62),
    "north": (-0.73, 1.07, 2.18),
    "wall": (-1.9, -1.68, 1.20),
    "cell": (1.6, 1.64, 1.39),
    "west": (1.16, 0.79, 2.10),
    "case": (1.36, 1.97, 1.18),
}


def framing(row, phase, event):
    """Preferred world-fixed eye offset and look-at for the current action."""
    x, y = row[4:6]
    survey = phase == 0
    if survey:
        x, y = row[1:3]
    target = np.array([x, y, 0.55])
    key = room_section(x, y)
    offset = OFFSETS[key]
    lens = 15.8
    if phase in (1, 4) and event in ("wipe", "withdraw", "held"):
        return "pad", np.array([14.11, 0.8, 1.03]), (-1.10, -1.43, 0.48), 19.0
    if phase in (2, 4) and x > 13.48:
        return "pad", np.array([14.11, 0.8, 1.03]), (-1.10, -1.43, 0.48), 19.0
    if phase in (2, 4, 5) and 0.35 < x < 2.0 and y > 0.24:
        target = np.array([(x + 2.35) / 2, (y + 0.94) / 2, 0.62])
        return "handoff", target, (0.35, -2.10, 1.04), 17.3
    if phase == 3 and x > 18.4:
        target[:2] += (np.array(row[7:9]) - target[:2]) * 0.32
        if event == "pickup" and row[9] < 0.05:
            return "grip", np.array([20.03, 7.95, 0.57]), (-0.46, -2.08, 0.80), 16.1
    if phase == 3 and row[9] > 0.05 and x <= 18.4:
        target[:2] += (np.array(row[7:9]) - target[:2]) * 0.26
    if phase in (3, 4) and x < 0.55 and y > -0.05:
        return "place", np.array([0.02, 0.94, 0.58]), (-0.55, -2.32, 0.91), 17.4
    if phase == 3 and x < 1.45 and y <= -0.05 and row[9] > 0.05:
        key, offset = "west-turn", (-2.15, -0.88, 1.43)
    if survey:
        target[2] = 0.48
        lens = 17.0
        if key == "bay":
            offset = (1.06, 1.62, 1.12)
    return key, target, offset, lens


class SightLines:
    """Conservative sight-line tests against the fixed room solids."""

    def __init__(self, layout):
        blocks = [(p.center_m, p.half_extent_m) for p in layout.primitives if p.category != "floor"]
        blocks.extend(
            [
                ((-6, 0, 1.5), (0.1, 4, 1.5)),
                ((0, -4, 1.5), (6, 0.1, 1.5)),
                ((0, 4, 1.5), (6, 0.1, 1.5)),
            ]
        )
        center, half = np.asarray(blocks).transpose(1, 0, 2)
        self.lo = center - half - 0.035
        self.hi = center + half + 0.035
        self.previous = None

    def clear(self, eye, points):
        ray = np.asarray(points)[:, None, :] - eye
        inv = 1.0 / np.where(abs(ray) < 1e-10, 1e-10, ray)
        a = (self.lo - eye) * inv
        b = (self.hi - eye) * inv
        near = np.maximum(np.minimum(a, b).max(2), 0)
        far = np.minimum(np.maximum(a, b).min(2), 1)
        return not (near <= far).any()

    def frame(self, row, phase, event):
        key, target, offset, lens = framing(row, phase, event)
        if key == "pad":
            points = [target, [14.34, 0.58, 1.31], [14.34, 1.02, 0.97]]
        else:
            x, y = row[1:3] if phase == 0 else row[4:6]
            points = [target, [x, y, 1.22], [x, y, 0.17]]
            h = row[6]
            r = np.array([[cos(h), sin(h)], [-sin(h), cos(h)]])
            for i in (-0.39, 0.39):
                for j in (-0.29, 0.29):
                    points.append([*(np.array([x, y]) + [i, j] @ r), 0.14])
            if phase == 3 and (row[9] > 0.05 or key in ("grip", "place")):
                points.extend([[*row[7:9], row[9] + z] for z in (0.05, 0.97)])
        choices = [offset, (-offset[0], -offset[1], offset[2])]
        choices.extend(
            (
                (-0.70, -1.3, 1.9),
                (1.2, 0.73, 2.04),
                (-1.2, 0.7, 2.05),
                (0.66, -0.63, 2.2),
                (-0.46, 0.45, 2.38),
                (0.12, 0.06, 2.64),
            )
        )
        if self.previous and self.previous[0] == key:
            choices.insert(0, self.previous[1])
        for candidate in choices:
            if self.clear(target + candidate, points):
                break
        ok = self.clear(target + candidate, points)
        cut = self.previous != (key, candidate)
        self.previous = key, candidate
        return key, target + candidate, target, lens, ok, cut


class FloorPlan:
    """Plot actual body poses, never the goal positions or the assumed route."""

    def __init__(self, layout):
        from PIL import Image, ImageDraw, ImageFont

        self.image = Image.new("RGBA", (416, 224), "#191d22")
        draw = ImageDraw.Draw(self.image)

        def rectangle(center, half, color):
            x, y = self.xy(center)
            a, b = np.array(half[:2]) * 14.0
            draw.rectangle((x - a, y - b, x + a, y + b), fill=color)

        for room in (*layout.rooms, *layout.corridors):
            rectangle(room.center_m, room.half_extent_m, "#39444e")
        for p in layout.primitives:
            if p.category == "equipment":
                rectangle(p.center_m, p.half_extent_m, "#5c6b74")
        for i, xy in enumerate([(-4, 2.3), (13, 2.3), (10.4, 9), (20.5, 6.1)], 1):
            draw.text(
                self.xy(xy),
                f"{i}",
                font=ImageFont.truetype("DejaVuSans-Bold.ttf", 19),
                fill="#f1f2f4",
                anchor="mm",
            )
        self.last = None

    @staticmethod
    def xy(point):
        return int(round(96 + 14 * point[0])), int(round(154 - 14 * point[1]))

    def update(self, row):
        from PIL import ImageDraw

        x, y = self.xy(row[4:6])
        if self.last and self.last != (x, y):
            ImageDraw.Draw(self.image).line([self.last, (x, y)], fill="#d8a156", width=2)
        self.last = (x, y)
        img = self.image.copy()
        d = ImageDraw.Draw(img)
        sx, sy = self.xy(row[1:3])
        d.ellipse((sx - 5, sy - 5, sx + 5, sy + 5), fill="#8bccf3", outline="#22272c")
        bx, by = self.xy(row[7:9])
        d.rectangle((bx - 3, by - 3, bx + 3, by + 3), fill="#f7f6f4")
        head = row[6]
        d.polygon(
            [(x + 10 * cos(head + a), y - 10 * sin(head + a)) for a in (0, 2.47, -2.47)],
            fill="#ffcb61",
            outline="#1b232a",
        )
        return np.array(img, dtype=np.uint8).reshape(-1)


def phase_name(k, event, row, loaded):
    if event == "stopped":
        return "Stopped"
    if k == 0:
        return "Measure in room 3" if event == "initial" else "Survey vehicle to room 3"
    if k == 1:
        if event == "held":
            return "Measure with the load on the pad"
        return "Wipe the wall" if event in ("wipe", "withdraw") else "Approach the wall"
    if k == 2:
        if event == "stored":
            return "Measure after first delivery"
        return "Transfer to case" if row[4] < 2.0 else "Carry the loaded pad"
    if k == 3:
        if event in ("place", "shield"):
            return "Measure after placement"
        # Once a loaded leg has ended, a low screen denotes set-down.
        # Only the completed placement event starts the next survey.
        if loaded or event == "loaded":
            if row[4] < 0.6:
                return "Position the screen" if loaded else "Set down and release the screen"
            return "Carry the screen"
        return "Pick up the screen" if event == "pickup" else "Collect screen in room 4"
    if k == 4:
        if event == "wipe":
            return "Wipe the wall again"
        if row[-2] > 0:
            return "Return the pad to the case"
        return "Take the final reading" if event == "final" else "Return to the wall"
    return "Sequence complete"


def make_camera(stage, path, lens):
    from pxr import UsdGeom

    camera = UsdGeom.Camera.Define(stage, path)
    camera.CreateFocalLengthAttr(lens)
    camera.CreateClippingRangeAttr((0.02, 190.0))
    return camera.MakeMatrixXform(), camera.GetFocalLengthAttr()


def aim(xform, pos, target):
    from pxr import Gf

    m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*pos), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
    xform.Set(m.GetInverse())


class FourRoomView:
    def __init__(self, cfg, stage, world, rover, movie, seed):
        import omni.ui as ui
        from omni.kit.viewport.utility import get_active_viewport
        from omni.kit.widget.viewport import ViewportWidget
        from radcounter.isaac.robot.real_robots import decommissioning_facility_layout

        self.stage, self.world, self.rover, self.path = stage, world, rover, movie
        self.start = int(world.current_time_step_index)
        self.rows, self.states, self.labels = [], [], []
        self.display_rates = DisplayRates()
        self.last = None
        self.rects = None
        self.process = None
        self.observer = WheelObserver(stage, world, rover, cfg.countermeasure_articulation)
        layout = decommissioning_facility_layout()
        self.light = display_geometry(stage, cfg.countermeasure_articulation, layout)
        self.eyes = SightLines(layout)
        self.floor = FloorPlan(layout)
        self.main, self.lens = make_camera(stage, "/MainShot", 16.0)
        self.hub, _ = make_camera(stage, "/HubShot", 11.4)
        self.vp = get_active_viewport()
        self.vp.updates_enabled = False
        flags = (
            ui.WINDOW_FLAGS_NO_TITLE_BAR
            | ui.WINDOW_FLAGS_NO_RESIZE
            | ui.WINDOW_FLAGS_NO_MOVE
            | ui.WINDOW_FLAGS_NO_SCROLLBAR
            | ui.WINDOW_FLAGS_NO_SCROLL_WITH_MOUSE
        )
        self.win = ui.Window(
            "RadInterAct in Isaac Sim", width=WIDTH + 8, height=HEIGHT + 8, flags=flags
        )
        self.win.position_x = 22
        self.win.position_y = 64
        self.win.frame.set_style({"Window": {"background_color": 0xFF201E1B}})
        self.map_image = ui.ByteImageProvider()

        def text(label, size=22, color=TEXT, **kw):
            return ui.Label(label, style={"font_size": size, "color": color}, **kw)

        def space(h):
            ui.Spacer(height=h)

        def rule():
            ui.Rectangle(height=1, style={"background_color": 0xFF534E48})

        with self.win.frame, ui.ZStack():
            ui.Rectangle(style={"background_color": 0xFF23201D})
            with ui.HStack(spacing=0):
                ui.Spacer(width=8)
                with ui.VStack(width=1408, spacing=0):
                    with ui.HStack(height=62):
                        ui.Spacer(width=12)
                        text("RadInterAct", 27, width=178)
                        self.location = text("", 23, BLUE, width=230)
                        self.title = text("", 24)
                        text("Sim. time", 19, MUTED, width=104)
                        self.clock = text("", 24, width=142)
                    self.scene_frame = ui.Frame(width=1408, height=792)
                    with self.scene_frame:
                        self.scene_widget = ViewportWidget(
                            camera_path="/MainShot", resolution=(1408, 792)
                        )
                    space(12)
                    with ui.HStack(height=40):
                        ui.Spacer(width=14)
                        text("Fixed detectors", 22, MUTED, width=300)
                        self.status = text("", 21, BLUE, width=822)
                        text("Counts per 20 s", 20, MUTED)
                    rule()
                    with ui.HStack(height=94):
                        self.counts = []
                        for name in [
                            "R    Wall",
                            "W    Case",
                            "P    Monitor",
                            "S    Equipment",
                            "T    Storage",
                        ]:
                            with ui.HStack():
                                ui.Spacer(width=15)
                                with ui.VStack():
                                    text(name, 19, MUTED, height=40)
                                    self.counts.append(text("-", 31, height=42))
                    with ui.HStack(height=28):
                        ui.Spacer(width=14)
                        text(
                            f"Four-room facility     /     A-remote     /     Run {seed}"
                            "     /     Nominal operation",
                            18,
                            MUTED,
                        )
                        text("Isaac Sim    60 Hz", 18, MUTED, width=190)
                ui.Spacer(width=16)
                with ui.VStack(spacing=0, width=416):
                    text("Service robot   /   right front wheel", 22, height=62)
                    self.wheel_frame = ui.Frame(width=416, height=234)
                    with self.wheel_frame:
                        self.wheel_widget = ViewportWidget(
                            camera_path="/HubShot", resolution=(832, 468)
                        )
                    space(10)
                    text("Hub speeds (rad/s)     0.20 s means", 20, MUTED, height=40)
                    self.rates = []
                    for pair in ("Front", "Rear"):
                        with ui.HStack(height=41):
                            text(pair, 20, width=90)
                            for side in ("L", "R"):
                                text(side, 18, MUTED, width=30)
                                self.rates.append(text("", 22, width=128))
                    space(12)
                    rule()
                    text("Base motion     0.20 s means", 18, MUTED, height=30)
                    self.speeds = []
                    for name, unit in (("Forward", "m/s"), ("Lateral", "m/s"), ("Turn", "deg/s")):
                        with ui.HStack(height=34):
                            text(name, 20, MUTED, width=177)
                            self.speeds.append(text("", 22, width=125))
                            text(unit, 20, MUTED)
                    space(10)
                    rule()
                    text("Floor plan", 22, height=47)
                    ui.ImageWithProvider(self.map_image, width=416, height=224)
                    with ui.HStack(height=48):
                        text("Service", 18, AMBER)
                        text("Survey", 18, BLUE)
                        text("Screen", 18)
                    rule()
                    space(12)
                    text("Screen height above floor", 20, MUTED, height=38)
                    self.height = text("", 28, height=50)
        self.window_count = -1

    def paint(self, row, windows, event):
        from pxr import Gf

        tick = int(row[0])
        k = len(windows)
        if windows and windows[-1]["stage"] == "stopped":
            event = "stopped"
        self.clock.text = f"{(tick - self.start) / 60:7.2f} s"
        label = rooms(np.array(row[1:3] if k == 0 else row[4:6]))
        self.location.text = f"Room {label}" if label else "Passage"
        self.title.text = phase_name(k, event, row, row[9] > 0.05)
        self.labels.append(self.title.text)
        if self.window_count != k:
            self.window_count = k
            if k:
                latest = windows[-1]
                self.status.text = "Last complete survey     /     " + STAGES[latest["stage"]]
                for widget, index in zip(self.counts, (1, 2, 3, 11, 12), strict=True):
                    widget.text = f"{latest['counts'][index]:,}"
            else:
                self.status.text = "Awaiting the first 20 s survey"
        key, eye, target, lens, ok, cut = self.eyes.frame(row, k, event)
        self.lens.Set(lens)
        aim(self.main, eye, target)
        x, y, h = row[4:7]
        c, s = cos(h), sin(h)

        def side(a, b, z):
            return (x + c * a - s * b, y + s * a + c * b, z)

        # Stay inside the corridor between our side skin and the parked
        # survey robot, including its front casters on the southbound leg.
        aim(self.hub, side(0.365, -0.469, 0.100), side(0.319, -0.301, 0.074))
        self.light.Set(Gf.Vec3d(*side(0.370, -0.435, 0.112)))
        angles = np.asarray(self.rover.robot.get_joint_positions())[self.observer.joints[:4]]
        motion = self.display_rates.update(tick, row[4:7], angles)
        for u, r in zip(self.rates, motion[:4], strict=True):
            u.text = f"{r:+.2f}" if abs(r) >= 0.005 else "0.00"
        for u, r in zip(self.speeds, motion[4:], strict=True):
            u.text = f"{r:+.3f}" if abs(r) >= 0.0005 else "0.000"
        self.height.text = f"{max(0, row[9]):.3f} m"
        self.map_image.set_data_array(self.floor.update(row), [416, 224])
        # The nested viewport textures reach the X11 window two draws after
        # the camera and articulation update. Hold the same physics tick.
        for _ in range(12 if self.last is None else (4 if cut or event == "done" else 3)):
            self.world.render()
        if int(self.world.current_time_step_index) != tick:
            raise RuntimeError("window redraw advanced simulation")
        return key, eye, target, ok

    def capture(self, row, windows, event):
        from PIL import ImageGrab

        tick = int(row[0])
        if event != "done" and ((tick - self.start) % 2 or self.last == tick):
            return
        key, eye, target, ok = self.paint(row, windows, event)
        if self.process is None:
            self.rects = np.asarray(
                [
                    [
                        int(u.screen_position_x),
                        int(u.screen_position_y),
                        int(u.computed_width),
                        int(u.computed_height),
                    ]
                    for u in (self.win.frame, self.scene_frame, self.wheel_frame)
                ]
            )
            print("GUI", self.rects.tolist(), flush=True)
            self.process = subprocess.Popen(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-n",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"{WIDTH}x{HEIGHT}",
                    "-framerate",
                    "30",
                    "-i",
                    "pipe:0",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "4",
                    "-crf",
                    "15",
                    "-preset",
                    "veryfast",
                    "-g",
                    "60",
                    "-bf",
                    "2",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(self.path),
                ],
                stdin=subprocess.PIPE,
            )
        left, top = self.rects[0, :2]
        pixels = ImageGrab.grab(
            bbox=(left, top, left + WIDTH, top + HEIGHT), xdisplay=os.environ["DISPLAY"]
        )
        if pixels.mode != "RGB" or pixels.size != (WIDTH, HEIGHT):
            raise ValueError("unexpected GUI size")
        self.process.stdin.write(pixels.tobytes())
        self.rows.append([*row, *eye, *target, int(ok)])
        self.states.append(key)
        self.last = tick
        if len(self.rows) % 900 == 1:
            print("FRAME", len(self.rows), tick, key, ok, flush=True)

    def finish(self):
        self.win.visible = False
        self.vp.updates_enabled = True
        if self.process:
            self.process.stdin.close()
            if self.process.wait() != 0:
                raise RuntimeError("recording did not finish")
        return dict(
            camera=np.asarray(self.rows),
            views=self.states,
            labels=self.labels,
            rects=self.rects,
            **self.observer.arrays(),
        )
