"""Record the live two-robot Isaac window without advancing its physics clock.

Use an isolated 1600 x 1000 X11 display with a 1540 x 950 Kit window.
The crop contains the viewport and the monitor directly under it. All
measurements are completed 20 s windows, never truth-fed predictions.
"""

from __future__ import annotations

import os
import subprocess

import numpy as np

from radcounter.core.robot_monitoring import select_visible_camera


class MissionView:
    stride = 12
    fps = 24
    headings = (
        "Wall (MBq)",
        "On pad (MBq)",
        "In case (MBq)",
        "Mobile",
        "Wall",
        "Case",
        "Protected",
    )

    def __init__(self, world, sim, path, site):
        import omni.ui as ui
        from omni.kit.viewport.utility import get_active_viewport
        from pxr import UsdGeom, UsdLux

        self.world = world
        self.sim = sim
        self.start = int(world.current_time_step_index)
        self.last = None
        self.frames = []
        self.shots = []
        self.state = None
        self.track("Initial survey", "mobile")
        camera = UsdGeom.Camera.Define(sim.stage, "/MissionView")
        camera.CreateFocalLengthAttr(18.0)
        camera.CreateClippingRangeAttr((0.04, 200.0))
        self.xform = UsdGeom.Xformable(camera).MakeMatrixXform()
        viewport = get_active_viewport()
        if not viewport:
            raise RuntimeError("active viewport required")
        viewport.set_texture_resolution((1280, 720))
        viewport.set_active_camera("/MissionView")
        self.light = None
        if site in ("building", "withdraw"):
            lamp = UsdLux.SphereLight.Define(sim.stage, "/InspectionLight")
            lamp.CreateRadiusAttr(0.24)
            lamp.CreateIntensityAttr(26500.0 if site == "building" else 15500.0)
            self.light = UsdGeom.Xformable(lamp).AddTranslateOp()
        self.panel = ui.Window(
            "Detector log",
            width=1024,
            height=166,
            flags=ui.WINDOW_FLAGS_NO_TITLE_BAR
            | ui.WINDOW_FLAGS_NO_RESIZE
            | ui.WINDOW_FLAGS_NO_MOVE,
        )
        self.panel.position_x = 48
        self.panel.position_y = 636
        self.values = []
        place = {
            "building": "Fukushima Daiichi CAD",
            "flat": "Flat tank",
            "gallery": "Service gallery",
            "vessel": "Cylindrical tank",
            "withdraw": "Interrupted wipe",
        }[site]
        with self.panel.frame, ui.VStack(spacing=4):
            ui.Spacer(height=4)
            with ui.HStack(height=26):
                ui.Spacer(width=15)
                ui.Label(place, width=235, style={"font_size": 19})
                self.task = ui.Label("", width=470, style={"font_size": 19, "color": 0xFFD6E99C})
                self.clock = ui.Label("", style={"font_size": 17})
            with ui.HStack(height=58):
                ui.Spacer(width=15)
                for name in self.headings:
                    with ui.VStack(spacing=2):
                        ui.Label(name, height=22, style={"font_size": 16, "color": 0xFFDADADA})
                        self.values.append(ui.Label("-", height=31, style={"font_size": 23}))
            self.readout = ui.Label("", height=25, style={"font_size": 16})
        self.process = subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-n",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                "1024x768",
                "-framerate",
                str(self.fps),
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-preset",
                "veryfast",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(path),
            ],
            stdin=subprocess.PIPE,
        )

    def track(self, description, shot):
        if self.state != shot:
            self.viewpoint = 0
        self.state = shot
        self.title = description

    def update_fields(self, row, measurements):
        for widget, v in zip(self.values[:3], row[-3:], strict=True):
            widget.text = f"{v / 1e6:.2f}"
        if measurements:
            latest = measurements[-1]
            for widget, v in zip(self.values[3:], latest["counts"], strict=True):
                widget.text = f"{v:,}"
            self.readout.text = (
                "    Target inventory at left.    Last 20 s count window at right   /   "
                + dict(
                    before="Before work",
                    wiped="After wipe",
                    collected="After transfer",
                    shielded="After shielding",
                    after="Final survey",
                )[latest["stage"]]
            )
        else:
            self.readout.text = (
                "    Target inventory at left.    Waiting for the first complete 20 s count window."
            )

    def aim(self, row):
        target = np.array([row[4], row[5], 0.66])
        offset = np.array([-1.75, -2.35, 1.10])
        if self.state == "mobile":
            target = np.array([row[1], row[2], 0.54])
            offset = np.array([-1.5, -2.05, 1.16])
        if self.state == "wipe":
            target = np.array([-8.525, 0.0, 1.08])
            offset = np.array([-0.87, -1.14, 0.46])
        if self.state == "release":
            target = np.array([-12.06, 2.2, 0.62])
            offset = np.array([-0.4, -1.78, 0.96])
        if self.state == "screen":
            target[:2] = 0.5 * (target[:2] + row[7:9])
            offset = np.array([-1.28, -2.44, 1.09])

        return target, offset

    def capture(self, row, measurements, final=False):
        from PIL import ImageGrab
        from pxr import Gf

        tick = int(row[0])
        if not final and ((tick - self.start) % self.stride or self.last == tick):
            return
        self.last = tick
        self.task.text = self.title
        speed = self.fps * self.stride / 60
        self.clock.text = f"Sim. {(tick - self.start) / 60:6.1f} s     /     {speed:g}x playback"
        self.update_fields(row, measurements)
        target, offset = self.aim(row)

        def visible(eye, point):
            result = self.sim.transport.trace_path_lengths(np.array([eye]), np.array([point]))
            return bool(result.lengths_m.sum() <= 1.0e-4)

        eye, aim, self.viewpoint, ok = select_visible_camera(
            target + offset, target, [target], visible, minimum_viewpoint=self.viewpoint
        )
        camera = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*aim), Gf.Vec3d(0, 0, 1))
        self.xform.Set(camera.GetInverse())
        if self.light is not None:
            self.light.Set(Gf.Vec3d(*(eye + [0.0, 0.0, 0.12])))
        warm = 16 if not self.frames else (3 if final or self.state != self.shots[-1] else 1)
        for _ in range(warm):
            self.world.render()
        if int(self.world.current_time_step_index) != tick:
            raise ValueError("camera advanced physics")
        pixels = ImageGrab.grab(bbox=(48, 32, 1072, 800), xdisplay=os.environ["DISPLAY"])
        if pixels.mode != "RGB" or pixels.size != (1024, 768):
            raise ValueError("X11 capture geometry")
        self.process.stdin.write(pixels.tobytes())
        self.frames.append([tick, *eye, *aim, *target, int(ok), self.viewpoint])
        self.shots.append(self.state)
        if final:
            # Hold the completed survey for two seconds without simulating extra counts.
            for _ in range(self.fps * 2):
                self.process.stdin.write(pixels.tobytes())

    def finish(self):
        self.process.stdin.close()
        if self.process.wait():
            raise RuntimeError("window recording failed")
        self.panel.visible = False
        return dict(camera=np.array(self.frames), shots=np.array(self.shots))


class RecoveryView(MissionView):
    """Show only the completed public count window to explain the retry."""

    headings = (
        "Wall (MBq)",
        "Stored (MBq)",
        "Baseline",
        "Target (max)",
        "Wall counts",
        "Case counts",
        "Protected",
    )

    def aim(self, row):
        return np.array([14.165, 0.8, 1.10]), np.array([-1.09, -1.22, 0.47])

    def update_fields(self, row, measurements):
        _, wall, stored = row
        self.values[0].text = f"{wall / 1e6:.2f}"
        self.values[1].text = f"{stored / 1e6:.2f}"
        if not measurements:
            self.readout.text = (
                "    Measuring the wall for 20 s. "
                "The controller will compare later readings to 60% of this count."
            )
            return
        threshold = int(0.6 * measurements[0]["counts"][0])
        latest = measurements[-1]
        shown = [measurements[0]["counts"][0], threshold, *latest["counts"]]
        for widget, v in zip(self.values[2:], shown, strict=True):
            widget.text = f"{v:,}"
        label = {
            "baseline": "Before work",
            "first": "After interrupted pass",
            "second": "After second pass",
        }[latest["phase"]]
        self.readout.text = (
            f"    Last 20 s count window   /   {label}       |       "
            f"Repeat once if the wall count exceeds {threshold:,}."
        )
