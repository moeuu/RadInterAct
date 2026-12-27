"""Path-traced replay of the 60 Hz four-room service mission in Blender 4.5."""

import argparse
import json
import sys
from math import pi, sin
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inspection_gallery"))
import geometry as g
from render import engine

FPS = 24
BASE = "/World/CountermeasureRobot/base_link"
SURVEY = "/World/MeasurementRobot/chassis_link"
HAND = "/World/CountermeasureRobot/panda_hand"
SCREEN = "/World/LeadShield"
PAD = "/World/CartridgeA"
SLIDE = "/World/DisposalStorage/WipeReceiver/Slide"


def finish(part):
    path = part["path"]
    name = path.split("/")[-1]
    if path.startswith("/World/Plant/"):
        if "Floor" in name:
            return "deck"
        if "Wall" in name or name in {"West", "End0", "End1"}:
            return "cement"
        if "Drum" in name:
            return "oxide"
        if "Pipe" in name:
            return "worn"
        return "zinc"
    if "Cartridge" in path:
        return {"Pad": "foam", "Socket": "amber", "Key": "steel", "Back": "gunmetal"}[name]
    if "WipeReceiver" in path:
        if name == "Cover":
            return "enamel"
        if name.startswith(("End", "Side", "Floor")):
            return "case"
        return "steel"
    if "/LeadShield/" in path:
        if name == "Handle":
            return "enamel"
        return "lead" if name == "Plate" else "gunmetal"
    if "/MeasurementRobot/" in path:
        if name in ("top_body", "Case"):
            return "paint"
        if name in ("skirt", "Lenses"):
            return "gunmetal"
        return "black"
    if "Mecanum" in path:
        return "silver" if name == "Hub" else "tread"
    if name.startswith("panda_"):
        return "gunmetal" if "finger" in name or name.endswith(("link0", "link7")) else "ivory"
    if "yellow" in part["material"]:
        return "enamel"
    return "gunmetal" if name in {"Bumper", "Undertray"} else "black"


def build(archive, bodies):
    objects = json.loads(archive["objects"].item())
    for name in ["/", *bodies]:
        g.root(name)
    surface = None
    for j, part in enumerate(objects):
        path = part["path"]
        name = path.rsplit("/", 1)[-1]
        owner = part["owner"]
        g.parent = owner
        m = Matrix(part["matrix"])
        center, q, scale = m.decompose()
        key = finish(part)
        if part["type"] == "Cube":
            size = part["size"] * scale
            bevel = min(0.004, min(size) * 0.1)
            g.box(center, size, key, bevel, q.to_matrix())
        elif part["type"] == "Cylinder":
            axis = "XYZ".index(part["axis"])
            g.cyl(
                center,
                q @ (g.X, g.Y, g.Z)[axis],
                part["radius"] * scale[(axis + 1) % 3],
                part["height"] * scale[axis],
                key,
                36,
            )
        elif part["type"] == "Mesh":
            token = str(j)
            pts = archive[token + "v"]
            lengths = archive[token + "f"]
            indices = archive[token + "i"]
            mesh = bpy.data.meshes.new(name)
            mesh.vertices.add(len(pts))
            mesh.vertices.foreach_set("co", pts.reshape(-1))
            mesh.loops.add(len(indices))
            mesh.loops.foreach_set("vertex_index", indices)
            mesh.polygons.add(len(lengths))
            mesh.polygons.foreach_set("loop_start", np.cumsum(lengths, dtype=np.int32) - lengths)
            mesh.update(calc_edges=True)
            if part["reverse"]:
                mesh.flip_normals()
            obj = bpy.data.objects.new(name, mesh)
            bpy.context.collection.objects.link(obj)
            obj.parent = g.ROOTS[owner]
            obj.matrix_local = m
            if path == str(archive["surface"]):
                obj.visible_shadow = False
                surface = paint(mesh, archive["color"])
            else:
                mesh.materials.append(g.MATERIALS[key][0])
                if "panda" in path or name == "Tread":
                    mesh.polygons.foreach_set("use_smooth", np.ones(len(lengths), dtype=bool))
    if surface is None:
        raise RuntimeError("No activity-bearing surface")
    return surface


def paint(mesh, colors):
    # The actual contact triangles and the live per-triangle inventory.
    material = bpy.data.materials.new("Activity")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    data = mesh.color_attributes.new(name="Deposit", type="FLOAT_COLOR", domain="CORNER")
    ids = np.repeat(np.arange(len(mesh.polygons)), [len(f.vertices) for f in mesh.polygons])
    attribute = nodes.new("ShaderNodeVertexColor")
    attribute.layer_name = "Deposit"
    shader = nodes.get("Principled BSDF")
    shader.inputs["Roughness"].default_value = 0.8
    links.new(attribute.outputs["Color"], shader.inputs["Base Color"])
    links.new(attribute.outputs["Alpha"], shader.inputs["Alpha"])
    mesh.materials.append(material)

    def update(activity, initial):
        frac = np.clip(activity / initial, 0, 1)
        alpha = np.where(frac < 0.10, 0, np.maximum(0.12, np.clip((frac - 0.1) / 0.9, 0, 1) ** 2.2))
        tint = (colors - [0.42, 0.46, 0.52]) * (frac**2.4)[:, None] + [0.42, 0.46, 0.52]
        rgba = np.column_stack([tint, alpha]).astype(np.float32)
        data.data.foreach_set("color", rgba[ids].ravel())
        mesh.update()

    return update


def details():
    from gallery import cabinet, flange

    for x, y in (
        (-0.98, 3.65),
        (0.02, 3.65),
        (3.1, 3.65),
        (4.08, 3.65),
        (13.1, 3.15),
        (19.28, 9.63),
        (18.33, 9.63),
        (-3.94, 3.65),
        (5.25, -3.65),
    ):
        cabinet(x, y, "AUX")
    for x0, x1, y, sign in (
        (-5.88, 5.87, 3.88, -1),
        (-5.84, 5.78, -3.87, 1),
        (17.12, 21.86, 9.88, -1),
        (9.65, 14.35, -2.38, 1),
        (9.68, 14.20, 3.38, -1),
    ):
        w = x1 - x0
        for z, col, r in [(2.32, "silver", 0.068), (2.57, "worn", 0.105), (2.77, "green", 0.045)]:
            line_y = y + sign * 0.224
            g.rod((x0, line_y, z), (x1, line_y, z), r, col, 32)
            for x in np.arange(x0 + 0.54, x1 - 0.2, 1.51):
                g.cyl((x, line_y, z), g.X, r + 0.009, 0.052, "zinc", 24)
            flange((x0 + w * 0.58, line_y, z), g.X, r)
        if y == 3.38:
            continue
        g.box((x0 + w / 2, y, 0.178), (w, 0.074, 0.356), "kerb")
        for h in (0.72, 0.81):
            g.rod((x0, y + sign * 0.055, h), (x1, y + sign * 0.055, h), 0.019, "steel")
        for x in np.arange(x0 + 0.53, x1 - 0.2, 1.63):
            g.box((x, y + sign * 0.22, 2.185), (0.057, 0.43, 0.065), "gunmetal")
            g.box((x, y + sign * 0.032, 1.546), (0.045, 0.085, 2.83), "steel")
        for x in np.arange(x0 + 0.42, x1 - 0.22, 2.56):
            g.box((x, y + sign * 0.082, 1.30), (0.42, 0.133, 0.59), "steel")
            g.box((x, y + sign * 0.158, 1.30), (0.37, 0.049, 0.56), "paint")
            g.box((x, y + sign * 0.185, 1.31), (0.26, 0.01, 0.14), "amber")
            g.label("HV", (x, y + sign * 0.193, 1.32), 0.115, sign * g.Y)
    for x, y in ((1.32, 3.51), (1.96, 3.51), (4.99, 3.5), (-2.33, 3.47), (20.92, 9.21)):
        g.rod((x, y, 0.10), (x, y, 2.55), 0.096, "worn", 32)
        g.cyl((x, y, 0.077), g.Z, 0.158, 0.15, "green")
        for z in (0.21, 0.45, 1.97, 2.38):
            g.cyl((x, y, z), g.Z, 0.107, 0.067, "gunmetal", 24)
        flange((x, y, 0.57), g.Z, 0.096)
        g.cyl((x, y - 0.083, 1.25), g.Y, 0.073, 0.246, "green")
        g.ring((x, y - 0.215, 1.25), g.Y, 0.15, 0.012, "wheel")
        for j in range(4):
            a = j * pi / 2
            g.rod(
                (x, y - 0.215, 1.25),
                (x + 0.15 * sin(a), y - 0.215, 1.25 + 0.15 * np.cos(a)),
                0.009,
                "wheel",
            )
    # Removable nonstructural coatings and equipment markings.
    for x, y, tag in ((14.36, 1.65, "02"), (21.86, 7.77, "04"), (5.864, 1.41, "01")):
        g.box((x, y, 1.667), (0.04, 0.437, 0.27), "green")
        g.label(tag, (x - 0.027, y, 1.67), 0.34, -g.X, "chalk")
        for j in range(5):
            g.box(
                (x, y - 0.28 + j * 0.14, 0.423), (0.012, 0.082, 0.26), "amber", 0, g.rot(-0.38, "X")
            )
    for x, y in ((2.8, 2.16), (12.72, 3.08), (18.98, 9.32)):
        g.box((x, y, 2.68), (1.85, 0.125, 0.165), "zinc")
        g.box((x, y, 2.598), (1.73, 0.112, 0.02), "strip")
    # A recessed steel kick plate and a cable conduit flank the work patch.
    g.box((14.375, 0.75, 0.241), (0.038, 5.25, 0.476), "kerb")
    for h in (0.56, 0.625):
        g.rod((14.33, -2.21, h), (14.33, 3.25, h), 0.019, "zinc")
    for y in (-0.14, 1.891):
        g.rod((14.328, y, 0.66), (14.328, y, 2.05), 0.026, "zinc")
        for h in (0.74, 1.91):
            g.cyl((14.328, y, h), g.Z, 0.037, 0.034, "gunmetal")


def dressing():
    # Visual fasteners, service conduits and working lights. No collision or gamma role.
    g.parent = "/"
    for x, y, length, width in [
        (0, 0, 11.8, 7.8),
        (12.0, 0.5, 4.8, 5.8),
        (11.0, 7.5, 6.8, 4.8),
        (19.5, 7.5, 4.8, 4.8),
        (7.8, -1.5, 3.5, 1.8),
        (11.2, 4.25, 1.82, 1.5),
        (15.8, 8.0, 2.5, 1.8),
    ]:
        g.box((x, y, 3.045), (length + 0.21, width + 0.21, 0.11), "cast")
        for i in range(1, int(length / 1.45) + 1):
            g.box((x - length / 2 + i * 1.4, y, 0.0004), (0.007, width, 0.0008), "zinc", 0)
        for j in range(1, int(width / 1.45) + 1):
            g.box((x, y - width / 2 + j * 1.4, 0.0004), (length, 0.007, 0.0008), "zinc", 0)
        for sign in [-1, 1]:
            z = 2.64
            g.rod(
                (x - length / 2, y + sign * (width / 2 - 0.16), z),
                (x + length / 2, y + sign * (width / 2 - 0.16), z),
                0.064,
                "steel",
            )
        for dx in [-0.26, 0.26] if length > 4 else [0]:
            u = x + length * dx
            for dy in [-0.24, 0.24] if width > 3 else [0]:
                v = y + width * dy
                g.box((u, v, 2.95), (1.30, 0.285, 0.065), "black")
                g.box((u, v, 2.904), (1.24, 0.234, 0.045), "lamp")
                g.light((u, v, 2.856), "AREA", (0.86, 0.92, 1.0), 74, (1.15, 0.29))
    for x, y, d in [(1.98, 0.94, 0.93), (13.75, 0.8, 1.04), (20.2, 7.95, 0.85)]:
        g.light((x - 1.12, y - 0.72, 2.50), "AREA", (1, 0.89, 0.74), 86, (1.12, 0.64), (x, y, d))
        g.light(
            (x + 0.27, y + 1.42, 2.19), "AREA", (0.63, 0.85, 1), 69, (1.26, 0.69), (x - 0.16, y, d)
        )
    for wall, y0, y1 in [(14.39, -2.33, 3.3), (5.87, -0.31, 3.71), (21.87, 5.25, 9.77)]:
        for h, r in [(2.15, 0.082), (2.36, 0.052), (2.50, 0.032)]:
            g.rod((wall - 0.13, y0, h), (wall - 0.13, y1, h), r, "silver")
            for y in np.arange(y0 + 0.25, y1, 0.89):
                g.cyl((wall - 0.13, y, h), g.Y, r + 0.008, 0.044, "gunmetal")
        for v in (y0 + 0.9, y1 - 0.6):
            g.rod((wall - 0.14, v, 0.04), (wall - 0.14, v, 2.61), 0.085, "worn")
            for h in (0.23, 1.2, 1.79, 2.05):
                g.cyl((wall - 0.14, v, h), g.Z, 0.105, 0.054, "steel")
            g.cyl((wall - 0.18, v, 0.86), g.X, 0.06, 0.20, "green")
            g.ring((wall - 0.31, v, 0.86), g.X, 0.14, 0.014, "wheel")
            for a in range(3):
                g.rod(
                    (wall - 0.31, v, 0.86),
                    (
                        wall - 0.31,
                        v + 0.14 * sin(a * 2 * pi / 3),
                        0.86 + 0.14 * np.cos(a * 2 * pi / 3),
                    ),
                    0.01,
                    "wheel",
                )
    details()
    for x, y in ((2.35, 0.94), (14.39, 0.80), (20.65, 7.95)):
        for b in (-1, 1):
            for k in range(7):
                g.box((x - 1.1 + 0.24 * k, y + b * 0.75, 0.0018), (0.19, 0.035, 0.003), "amber", 0)
    for y in (0.94, 1.246):
        for s in (-1, 1):
            for h in (0.425, 0.608):
                for dy in (-0.09, 0.09):
                    g.cyl((2.35 + s * 0.154, y + dy, h), g.X, 0.007, 0.009, "silver", 6)
        g.box((2.196, y, 0.521), (0.005, 0.153, 0.065), "chalk", 0.001)
        g.label("A1" if y == 0.94 else "A2", (2.192, y, 0.521), 0.071, -g.X)
    g.parent = SLIDE
    for x in (-0.125, 0.125):
        for y in (-0.26, 0.26):
            g.cyl((x, y, 0.0094), g.Z, 0.007, 0.003, "gunmetal", 8)
    g.box((0, 0, 0.0098), (0.119, 0.255, 0.0015), "gunmetal")
    for j in range(-3, 4):
        g.box((0, j * 0.034, 0.0108), (0.102, 0.014, 0.001), "amber", 0, g.rot(-0.21, "Z"))
    for name in (PAD, "/World/CartridgeB"):
        g.parent = name
        for x in (-0.071, 0.071):
            for y in (-0.055, 0.055):
                g.cyl((x, y, -0.052), g.Z, 0.0055, 0.003, "silver", 8)
        g.cyl((0, 0, -0.058), g.Z, 0.044, 0.013, "steel", 32)
    g.parent = BASE
    for x in (-0.426, 0.426):
        for y in (-0.349, 0.349):
            g.cyl((x, y, 0.281), g.Z, 0.011, 0.006, "steel", 6)
    for s in (-1, 1):
        g.box((0, s * 0.398, 0.141), (0.335, 0.003, 0.042), "gunmetal")
        g.label("RI   /   SURFACE", (0, s * 0.401, 0.141), 0.038, s * g.Y, "chalk")
        for x in (-0.222, 0.222):
            for h in (0.037, 0.215):
                g.cyl((x, s * 0.398, h), g.Y, 0.009, 0.006, "silver", 6)
        for y in (-0.29, 0.29):
            g.box((s * 0.466, y, 0.21), (0.008, 0.13, 0.039), "black")
            g.box((s * 0.472, y, 0.21), (0.004, 0.105, 0.02), "red" if s < 0 else "strip")
    g.parent = SCREEN
    for y in (-0.193, 0.193):
        for h in (0.22, 0.875):
            g.cyl((-0.004, y, h), g.X, 0.006, 0.003, "silver", 8)
    for y in (-0.21, 0.21):
        for x in (-0.14, 0.14):
            g.cyl((x, y, 0.004), g.Z, 0.004, 0.003, "steel", 8)


class Replay:
    def __init__(self, path):
        a = np.load(path, allow_pickle=False)
        self.track = a["track"].transpose(0, 1, 3, 2)
        self.names = a["paths"].tolist()
        self.surface = a["surface"]
        self.ticks = a["ticks"]
        self.events = {}
        for step, name in json.loads(a["events"].item()):
            self.events.setdefault(name, []).append(step / 60)
        self.end = (len(self.track) - 1) / 30

    def before(self, t):
        return min(len(self.track) - 1, max(0, int(t * 30)))

    def position(self, name):
        return self.track[:, self.names.index(name), :3, 3]

    def shot(self, camera, time, view, paint_faces):
        i = self.before(time)
        mix = max(0, min(1, time * 30 - i))
        j = min(len(self.track) - 1, i + 1)
        if not hasattr(self, "visible"):
            self.visible = {}
            for name in self.names:
                self.visible[name] = None
        for owner, start, end in zip(self.names, self.track[i], self.track[j], strict=True):
            # The survey rover parks in room three, outside the work shots.
            show = view == "survey" or not owner.startswith("/World/MeasurementRobot/")
            if self.visible[owner] != show:
                for obj in g.ROOTS[owner].children:
                    obj.hide_render = not show
                self.visible[owner] = show
            if not show:
                continue
            g.ROOTS[owner].matrix_world = Matrix(start).lerp(Matrix(end), mix)
        row = np.searchsorted(self.ticks, time * 60, side="right") - 1
        paint_faces(self.surface[max(0, row)], self.surface[0])
        base = g.ROOTS[BASE].location.copy()
        detector = g.ROOTS[SURVEY].location.copy()
        plate = g.ROOTS[SCREEN].location.copy()
        if view == "station":
            eye = (2.98, -0.68, 1.58)
            aim = (2.08, 0.935, 0.658)
            lens = 30
        elif view == "bay":
            eye = (2.737, 0.507, 1.643)
            aim = (2.362, 0.973, 0.615)
            lens = 41
        elif view == "second":
            eye = (2.60, 1.98, 1.76)
            aim = (2.214, 1.107, 0.65)
            lens = 36
        elif view == "spare":
            eye = (2.955, -0.245, 1.145)
            aim = (2.192, 0.675, 0.745)
            lens = 38
        elif view == "wipe":
            eye = (13.47, -0.75, 1.51)
            aim = (14.12, 0.83, 1.064)
            lens = 41
        elif view == "wall":
            eye = (12.46, -1.23, 1.292)
            aim = (13.805, 0.842, 0.716)
            lens = 34
        elif view == "pickup":
            eye = (20.97, 6.13, 1.14)
            aim = (20.184, 7.97, 0.615)
            lens = 29
        elif view == "turn":
            eye = (18.78, 6.023, 1.48)
            aim = base.lerp(plate, 0.47) + g.Z * 0.51
            lens = 24
        elif view == "crossing":
            eye = base + Vector((-1.41, -1.936, 0.703))
            aim = base.lerp(plate, 0.51) + g.Z * 0.542
            lens = 29
        elif view == "entry":
            eye = base + Vector((-2.18, -0.86, 0.76))
            aim = base + Vector((0, 0, 0.560))
            lens = 28
        elif view == "survey":
            eye = detector + Vector((-0.82, 1.66, 0.864))
            aim = detector + Vector((-0.135, 0.03, 0.478))
            lens = 28
        elif view == "shield":
            eye = (0.985, -1.184, 1.253)
            aim = (-0.079, 0.945, 0.656)
            lens = 29
        else:
            raise ValueError(view)
        camera.data.lens = lens
        camera.location = eye
        camera.rotation_euler = (Vector(aim) - Vector(eye)).to_track_quat("-Z", "Y").to_euler()


def timeline(replay):
    # Sampling changes playback speed only. Keep both drops and the coupling at 1x.
    e = replay.events
    frames = []

    def cut(view, start, end, duration):
        if not 0 <= start < end <= replay.end:
            raise ValueError(f"Invalid {view} interval {start}..{end}")
        times = np.linspace(start, end, round(duration * FPS), endpoint=False)
        frames.extend((t, view) for t in times)

    def pass_x(position, after):
        xs = replay.position(BASE)[:, 0]
        times = np.arange(len(xs)) / 30
        return times[(times > after) & (xs < position)][0]

    activity = e["wipe1"][0]
    cut("survey", e["survey"][0] + 2, e["survey"][0] + 10, 3)
    cut("wall", activity + 1, activity + 9, 2)
    cut("wipe", activity + 9, e["withdraw"][0] - 1, 4)
    entry = pass_x(5.94, e["return"][0])
    cut("entry", entry, entry + 7, 2)
    opened = e["open"][0]
    released = e["release"][0]
    shut = e["close"][0]
    cut("station", opened - 0.25, released - 1.5, 3)
    cut("bay", released - 1.5, released + 1, 2.5)
    cut("station", released + 1, shut + 1.6, 2.5)
    dz = replay.position(SCREEN)[:, 2]
    lift = np.nonzero(dz > 0.04)[0][0] / 30
    cut("pickup", lift - 4, lift + 2, 3)
    cut("turn", lift + 6, lift + 23, 4)
    corridor = pass_x(4.92, lift)
    cut("crossing", corridor, corridor + 12, 3)
    tip = e["placed"][0]
    cut("shield", tip - 13, tip, 4)
    latch = e["latch"][0]
    cut("spare", latch - 2, latch + 2, 4)
    cut("wipe", e["wipe2"][0] + 5, e["withdraw"][1] - 1, 3)
    second = e["release"][1]
    cut("station", e["open"][1] - 0.1, second - 1, 2)
    cut("second", second - 1, second + 1.5, 2.5)
    cut("station", second + 1.5, e["close"][1] + 1.7, 2)
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=Path("scene.npz"))
    parser.add_argument("--motion", type=Path, default=Path("motion.npz"))
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--output", type=Path, default=Path("film"))
    parser.add_argument("--inspect", nargs="+", help="Simulation second and view, e.g. 20.4/bay")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    replay = Replay(args.motion)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    engine(scene, args)
    scene.cycles.max_bounces = 3
    scene.render.image_settings.compression = 2
    scene.view_settings.exposure = -0.61
    g.materials()
    g.material("ivory", (0.84, 0.828, 0.775), 0.14, 0.26)
    g.material("case", (0.046, 0.308, 0.35), 0.38, 0.39)
    g.material("foam", (0.036, 0.52, 0.52), 0, 0.74)
    g.material("lead", (0.29, 0.34, 0.365), 0.55, 0.39)
    with np.load(args.scene, allow_pickle=False) as assets:
        paint_faces = build(assets, replay.names)
    dressing()
    g.flush()
    camera = bpy.data.objects.new("Inspection", bpy.data.cameras.new("Inspection"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.data.clip_start = 0.016
    args.output.mkdir(exist_ok=True, parents=True)
    if args.inspect:
        frames = [(float(t), view) for item in args.inspect for t, view in [item.split("/")]]
    else:
        frames = timeline(replay)
    for frame in range(args.start, args.end or len(frames)):
        t, view = frames[frame]
        replay.shot(camera, t, view, paint_faces)
        scene.render.filepath = str((args.output / f"{frame:04d}.png").resolve())
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
