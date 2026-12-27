"""Path trace a recorded mission, retaining its visible geometry and camera poses."""

import argparse
import json
import sys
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
    if path.startswith(("/World/Environment/", "/World/Building/")):
        if part.get("transport") == "steel":
            return "liner"
        return "deck" if "floor" in path.lower() else "cement"
    if path.startswith(("/World/Plant/", "/World/RemoteDeconFacility/")):
        if "Floor" in name:
            return "deck"
        if "Tank" in name or name == "ServiceWall" or "Bridge" in name:
            return "liner"
        if (
            part.get("transport") == "concrete"
            or "Wall" in name
            or name in {"West", "End0", "End1"}
        ):
            return "cement"
        if "Drum" in name:
            return "oxide"
        if "Pipe" in name:
            return "worn"
        return "zinc"
    if path == "/World/Block":
        return "wire"
    if "Cartridge" in path:
        return {"Pad": "foam", "Socket": "amber", "Key": "steel", "Back": "gunmetal"}[name]
    if "WipeReceiver" in path:
        if name == "Cover":
            return "enamel"
        if name.startswith(("End", "Side", "Floor")):
            return "case"
        return "steel"
    if "/LeadShield/" in path or "/StagingLeadShield/" in path:
        if name == "Handle":
            return "enamel"
        return "lead" if name == "Plate" else "gunmetal"
    if "/MeasurementRobot/" in path:
        if name == "GammaDetector":
            return "enamel"
        if name in ("top_body", "Case"):
            return "paint"
        if name in ("skirt", "Lenses"):
            return "gunmetal"
        return "black"
    if "Mecanum" in path:
        return "silver" if name == "Hub" else "tread"
    if name.startswith("panda_"):
        return "ivory"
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
            g.box(center, size, key, 0, q.to_matrix())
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
            elif token + "bq" in archive:
                paint(mesh, archive[token + "rgb"])(archive[token + "bq"], archive[token + "bq"])
            else:
                mat, scale = g.MATERIALS[key]
                mesh.materials.append(mat)
                if any(n.type == "TEX_IMAGE" for n in mat.node_tree.nodes):
                    # Texture coordinates only. Preserve the CAD mesh, including its boundaries.
                    world = pts @ np.asarray(m)[:3, :3].T + np.asarray(m)[:3, 3]
                    corners = np.cumsum(lengths) - lengths
                    verts = world[indices]
                    normal = np.cross(
                        verts[corners + 1] - verts[corners], verts[corners + 2] - verts[corners]
                    )
                    major = np.repeat(np.abs(normal).argmax(axis=1), lengths)
                    uv = np.take_along_axis(verts, (major[:, None] + [1, 2]) % 3, axis=1) / scale
                    mesh.uv_layers.new(name="UVMap").data.foreach_set(
                        "uv", uv.astype(np.float32).ravel()
                    )
                if "panda" in path or name == "Tread":
                    mesh.polygons.foreach_set("use_smooth", np.ones(len(lengths), dtype=bool))
        else:
            raise ValueError(f"unhandled visible primitive at {path} ({part['type']})")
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
        frac = np.clip(
            np.divide(
                activity, initial, out=np.zeros_like(initial, dtype=float), where=initial > 0
            ),
            0,
            1,
        )
        alpha = np.where(frac < 0.10, 0, np.maximum(0.12, np.clip((frac - 0.1) / 0.9, 0, 1) ** 2.2))
        tint = (colors - [0.42, 0.46, 0.52]) * (frac**2.4)[:, None] + [0.42, 0.46, 0.52]
        rgba = np.column_stack([tint, alpha]).astype(np.float32)
        data.data.foreach_set("color", rgba[ids].ravel())
        mesh.update()

    return update


def lighting(replay):
    """Illuminate the actual work areas. No props, emissive meshes or model edits."""
    g.parent = "/"
    path = replay.position(BASE)
    xy = np.unique(np.round(path[:, :2] / 4), axis=0) * 4
    if SURVEY in replay.names:
        survey = replay.position(SURVEY)[:, :2]
        if np.linalg.norm(np.ptp(survey, axis=0)) > 0.1:
            cells = np.unique(np.round(survey / 4), axis=0) * 4
            unlit = np.linalg.norm(cells[:, None] - xy[None], axis=-1).min(axis=1) > 5.7
            xy = np.vstack([xy, cells[unlit]])
    for i, (x, y) in enumerate(xy):
        g.light(
            (x + 0.4, y + 0.35, 2.68),
            "AREA",
            (0.96, 0.975, 1) if i % 3 else (1, 0.91, 0.78),
            280,
            (1.6, 0.44),
        )


class Replay:
    def __init__(self, path):
        a = np.load(path, allow_pickle=False)
        self.track = a["track"].transpose(0, 1, 3, 2)
        self.names = a["paths"].tolist()
        self.surface = a["surface"]
        self.ticks = a["ticks"]
        self.frames = a.get("frames")
        if self.frames is not None:
            self.views = a["views"]
            if len(self.frames) != len(self.track) or self.views.shape != (len(self.frames), 18):
                raise ValueError("pose/camera timeline mismatch")
        self.events = {}
        for step, name in json.loads(a["events"].item()):
            self.events.setdefault(name, []).append(step / 60)
        self.end = (len(self.track) - 1) / 30

    def recorded(self, camera, i, paint_faces):
        if self.frames is None or not 0 <= i < len(self.frames):
            raise IndexError(i)
        for name, matrix in zip(self.names, self.track[i], strict=True):
            g.ROOTS[name].matrix_world = Matrix(matrix)
        view = self.views[i]
        camera.matrix_world = Matrix(view[:16].reshape(4, 4).T)
        camera.data.lens, camera.data.sensor_width = view[16:]
        at = np.searchsorted(self.ticks, self.frames[i], side="right") - 1
        if at < 0:
            raise ValueError("camera frame precedes first surface")
        paint_faces(self.surface[at], self.surface[0])

    def before(self, t):
        return min(len(self.track) - 1, max(0, int(t * 30)))

    def position(self, name):
        return self.track[:, self.names.index(name), :3, 3]

    def shot(self, camera, time, view, paint_faces):
        i = self.before(time)
        mix = max(0, min(1, time * 30 - i))
        j = min(len(self.track) - 1, i + 1)
        for owner, start, end in zip(self.names, self.track[i], self.track[j], strict=True):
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
    parser.add_argument("--frames", type=Path, help="Recorded sample indices, one per output frame")
    parser.add_argument("--jpeg", action="store_true")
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
    scene.world.color = (0.32, 0.345, 0.38)
    lighting(replay)
    g.flush()
    camera = bpy.data.objects.new("Inspection", bpy.data.cameras.new("Inspection"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.data.clip_start = 0.016
    args.output.mkdir(exist_ok=True, parents=True)
    ext = "png"
    if args.jpeg:
        scene.render.image_settings.file_format = "JPEG"
        scene.render.image_settings.quality = 97
        ext = "jpg"
    if args.frames:
        frames = np.loadtxt(args.frames, dtype=np.int64, ndmin=1)
    elif replay.frames is not None:
        frames = range(len(replay.frames))
    elif args.inspect:
        frames = [(float(t), view) for item in args.inspect for t, view in [item.split("/")]]
    else:
        frames = timeline(replay)
    for frame in range(args.start, args.end or len(frames)):
        if replay.frames is not None or args.frames:
            replay.recorded(camera, frames[frame], paint_faces)
        else:
            t, view = frames[frame]
            replay.shot(camera, t, view, paint_faces)
        scene.render.filepath = str((args.output / f"{frame:04d}.{ext}").resolve())
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
