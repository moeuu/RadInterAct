"""Render the recorded rigid-body poses or export the registered visual assembly."""

import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gallery
import geometry
import rover
from layout import DURATION, FPS, HUBS, START


def engine(scene, args):
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for mode in ("OPTIX", "CUDA", "HIP", "METAL"):
        try:
            prefs.compute_device_type = mode
            prefs.refresh_devices()
        except (TypeError, RuntimeError):
            continue
        if any(d.type == mode for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == mode
            scene.cycles.device = "GPU"
            break
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.width * 9 // 16
    scene.render.resolution_percentage = 100
    scene.render.fps = FPS
    scene.render.use_persistent_data = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.compression = 12
    scene.cycles.samples = args.samples
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.use_denoising = True
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.seed = 7
    if scene.cycles.device == "GPU" and prefs.compute_device_type == "OPTIX":
        scene.cycles.denoiser = "OPTIX"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 0.32
    scene.world = bpy.data.worlds.new("Interior")
    scene.world.color = (0.005, 0.006, 0.008)


def set_pose(roots, row):
    for ob, pose in zip(roots, row, strict=True):
        ob.rotation_mode = "QUATERNION"
        ob.location = pose[:3]
        ob.rotation_quaternion = Quaternion((pose[6], *pose[3:6]))


def camera_at(camera, body, frame):
    t = frame / FPS
    p = body.location
    if t < 5:
        eye = Vector((-2.30 + 0.09 * t, -1.48, 0.50 + 0.053 * t))
        aim = p + Vector((0.07, 0, 0.23 - 0.022 * t))
        lens = 26
    elif t < 10:
        eye = p + body.rotation_quaternion @ Vector((0.254, 0.048, 0.554))
        aim = eye + body.rotation_quaternion @ Vector((2.6, 0.69, -0.43))
        lens = 18
    elif t < 14.5:
        eye = Vector((0.80 - 0.21 * (t - 10), -1.59, 0.77 + 0.045 * (t - 10)))
        aim = Vector((-0.09, 0.25, 0.309))
        lens = 22
    elif t < 19.5:
        eye = p + Vector((1.48 - 0.137 * (t - 14.5), 1.1, 0.108))
        aim = p + Vector((0.0, 0, 0.193))
        lens = 23
    else:
        eye = p + Vector((-1.74 - 0.255 * (t - 19.5), 0.49, 0.87 + 0.117 * (t - 19.5)))
        aim = p + Vector((0.69, 0, 0.14))
        lens = 23
    camera.data.lens = lens
    camera.location = eye
    camera.rotation_euler = (aim - eye).to_track_quat("-Z", "Y").to_euler()


def wireframe(scene):
    """Show the evaluated triangles, distinguishing the moving rigid bodies."""
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0
    scene.cycles.use_denoising = False
    materials = {}
    for name, color in {
        "Gallery": (0.30, 0.64, 0.70),
        "Rover": (1, 0.53, 0.08),
        "Wheel": (1, 0.86, 0.24),
    }.items():
        mat = bpy.data.materials.new("Mesh " + name)
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        link = mat.node_tree.links.new
        line = nodes.new("ShaderNodeWireframe")
        line.use_pixel_size = True
        line.inputs["Size"].default_value = 0.72
        mix = nodes.new("ShaderNodeMixRGB")
        mix.inputs[1].default_value = (0.003, 0.017, 0.024, 1)
        mix.inputs[2].default_value = (*color, 1)
        link(line.outputs[0], mix.inputs[0])
        shader = nodes.new("ShaderNodeEmission")
        link(mix.outputs[0], shader.inputs[0])
        link(shader.outputs[0], nodes["Material Output"].inputs[0])
        materials[name] = mat
    for obj in scene.objects:
        if obj.type in {"MESH", "FONT"}:
            owner = obj.parent.name
            obj.data.materials[0] = materials["Wheel" if owner.startswith("Wheel") else owner]


def motion():
    poses = np.load("drive.npy", allow_pickle=False)
    if poses.shape != (DURATION * FPS + 1, len(HUBS) + 1, 7) or not np.isfinite(poses).all():
        raise ValueError("Incomplete drive.npy")
    if np.linalg.norm(poses[0, 0, :3] - START) > 0.025:
        raise ValueError("Wrong survey start")
    return poses


def sign_text(path):
    labels = {"power": "AUX", "voltage": "HV", "access": "STAFF", "rover": "RI"}
    if path:
        overrides = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(overrides, dict) or not overrides.keys() <= labels.keys():
            raise ValueError("Supply a JSON object with power, voltage, access or rover keys")
        if not all(isinstance(text, str) and text.strip() for text in overrides.values()):
            raise ValueError("Each sign must have a text label")
        labels.update(overrides)
    return labels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--signs", type=Path, help="Override short sign labels with a UTF-8 JSON file")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--samples", type=int, default=12)
    p.add_argument("--frames", nargs="+", type=int)
    p.add_argument("--output", type=Path, default=Path("frames"))
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--export", action="store_true")
    modes.add_argument("--wireframe", action="store_true")
    modes.add_argument(
        "--replay",
        action="store_true",
        help="Pack a time-sampled USDZ from gallery.usdc and drive.npy",
    )
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=DURATION * FPS)
    args = p.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    if args.replay:
        from replay import package

        package(motion(), camera_at)
        return
    signs = sign_text(args.signs)
    geometry.materials()
    gallery.build(signs)
    rover.build(signs["rover"])
    geometry.flush()
    roots = [geometry.ROOTS["Rover"]] + [geometry.ROOTS[f"Wheel{i}"] for i in range(len(HUBS))]
    if args.export:
        # Visual part origins are their rigid body frames. No recorded pose is baked in.
        bpy.ops.wm.usd_export(
            filepath=str(Path.cwd() / "gallery.usdc"),
            root_prim_path="/World",
            export_cameras=False,
            generate_materialx_network=False,
            export_textures=True,
            relative_paths=True,
            export_animation=False,
        )
        return
    poses = motion()
    engine(scene, args)
    if args.wireframe:
        wireframe(scene)
    camera = bpy.data.objects.new("Inspection", bpy.data.cameras.new("Inspection"))
    scene.collection.objects.link(camera)
    camera.data.clip_start = 0.016
    scene.camera = camera
    args.output.mkdir(parents=True, exist_ok=True)
    for frame in args.frames or range(args.start, args.end):
        set_pose(roots, poses[frame])
        camera_at(camera, roots[0], frame)
        scene.render.filepath = str((args.output / f"{frame:04d}.png").resolve())
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
