"""Small batch mesh builder for the gallery and the rover (Blender 4.5)."""

from collections import defaultdict
from math import cos, pi, sin, tau
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))
MATERIALS = {}
DATA = defaultdict(lambda: [[], [], []])
ROOTS = {}
parent = "Gallery"


def root(name):
    global parent
    parent = name
    obj = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(obj)
    ROOTS[name] = obj
    return obj


def material(name, color, metallic=0.0, roughness=0.5, texture=None, scale=1, glow=0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.diffuse_color = (*color, 1)
    nodes = mat.node_tree.nodes
    link = mat.node_tree.links.new
    shader = nodes.get("Principled BSDF")
    props = shader.inputs
    props["Base Color"].default_value = (*color, 1)
    props["Metallic"].default_value = metallic
    props["Roughness"].default_value = roughness
    if glow:
        props["Emission Color"].default_value = (*color, 1)
        props["Emission Strength"].default_value = glow
    if texture:

        def tex(key):
            node = nodes.new("ShaderNodeTexImage")
            node.image = bpy.data.images.load(
                str(Path.cwd() / f"maps/{texture}_{key}_2k.jpg"), check_existing=True
            )
            if key != "diff":
                node.image.colorspace_settings.name = "Non-Color"
            return node.outputs[0]

        diffuse = tex("diff")
        if tuple(color) != (1, 1, 1):
            tint = nodes.new("ShaderNodeMixRGB")
            tint.blend_type = "MULTIPLY"
            tint.inputs[0].default_value = 1
            tint.inputs[2].default_value = (*color, 1)
            link(diffuse, tint.inputs[1])
            diffuse = tint.outputs[0]
        link(diffuse, props["Base Color"])
        normal = nodes.new("ShaderNodeNormalMap")
        normal.inputs[0].default_value = 0.85
        link(tex("nor_gl"), normal.inputs["Color"])
        link(normal.outputs[0], props["Normal"])
        if roughness == 0:
            link(tex("rough"), props["Roughness"])
    elif not glow:
        # Slightly varied finish, with a separate, finer relief scale.
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 14.0
        noise.inputs["Detail"].default_value = 5
        noise.inputs["Roughness"].default_value = 0.72
        coord = nodes.new("ShaderNodeTexCoord")
        link(coord.outputs["Object"], noise.inputs[0])
        mix = nodes.new("ShaderNodeMixRGB")
        mix.inputs[1].default_value = (*[roughness * 0.66] * 3, 1)
        mix.inputs[2].default_value = (*[min(1, roughness * 1.45)] * 3, 1)
        link(noise.outputs[0], mix.inputs[0])
        link(mix.outputs[0], props["Roughness"])
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Distance"].default_value = 0.0009
        bump.inputs["Strength"].default_value = 0.32
        link(noise.outputs[0], bump.inputs["Height"])
        link(bump.outputs[0], props["Normal"])
        if name not in {"lens", "ink", "black"}:
            grain = nodes.new("ShaderNodeTexNoise")
            grain.inputs["Scale"].default_value = 3.5
            grain.inputs["Detail"].default_value = 7.5
            grain.inputs["Roughness"].default_value = 0.79
            link(coord.outputs["Object"], grain.inputs[0])
            patina = nodes.new("ShaderNodeValToRGB")
            stops = patina.color_ramp.elements
            stops[0].position = 0.309
            stops[0].color = (0.041, 0.034, 0.024, 1)
            stops[1].position = 0.382
            stops[1].color = (*[c * 0.47 for c in color], 1)
            stops.new(0.596).color = (*color, 1)
            link(grain.outputs[0], patina.inputs[0])
            link(patina.outputs[0], props["Base Color"])
    MATERIALS[name] = (mat, scale)


def materials():
    material("cement", (1, 1, 1), 0, 0, "concrete_wall_008", 3.7)
    material("cast", (1, 1, 1), 0, 0, "concrete_layers_02", 3)
    material("kerb", (0.36, 0.48, 0.55), 0, 0.62, "concrete_layers_02", 1.8)
    material("deck", (0.75, 0.8, 0.83), 0, 0.58, "concrete_layers_02", 3)
    material("stone", (0.84, 0.84, 0.81), 0, 0.89, "concrete_floor_01", 1.5)
    material("liner", (1, 1, 1), 0.62, 0.4, "metal_plate_02", 2.95)
    material("oxide", (1, 1, 1), 0.36, 0, "rusty_metal_04", 1.7)
    material("worn", (1, 1, 1), 0.35, 0, "rusty_metal_02", 2.1)
    material("paint", (0.355, 0.39, 0.385), 0.24, 0.43)
    material("chalk", (0.54, 0.53, 0.46), 0.15, 0.51)
    material("silver", (0.54, 0.56, 0.55), 0.83, 0.33)
    material("steel", (0.27, 0.31, 0.335), 0.79, 0.39)
    material("gunmetal", (0.094, 0.105, 0.108), 0.75, 0.38)
    material("zinc", (0.27, 0.30, 0.265), 0.48, 0.47)
    material("box", (0.23, 0.3, 0.29), 0.28, 0.54)
    material("black", (0.013, 0.019, 0.022), 0.22, 0.5)
    material("tread", (0.051, 0.052, 0.049), 0, 0.73)
    material("amber", (0.84, 0.416, 0.022), 0.24, 0.38)
    material("enamel", (0.92, 0.53, 0.025), 0.27, 0.31)
    material("wire", (0.35, 0.076, 0.023), 0.23, 0.5)
    material("wheel", (0.37, 0.036, 0.014), 0.32, 0.41)
    material("green", (0.029, 0.19, 0.15), 0.3, 0.46)
    material("lens", (0.011, 0.041, 0.068), 0.55, 0.09)
    material("lamp", (0.76, 0.88, 1), 0, 0.22, glow=8)
    material("strip", (0.98, 0.91, 0.75), 0, 0.32, glow=5)
    material("on", (0.054, 0.83, 0.52), 0, 0.25, glow=3)
    material("red", (1, 0.046, 0.002), 0, 0.24, glow=4)
    material("ink", (0.018, 0.021, 0.019), 0, 0.65)


def group(key, bevel, smooth=False):
    return DATA[(parent, key, bevel, smooth)]


def box(c, dims, mat, bevel=0.003, rot=None):
    center = Vector(c)
    vertices, faces, uv = group(mat, bevel)
    base = len(vertices)
    pts = [
        Vector((x * dims[0] / 2, y * dims[1] / 2, z * dims[2] / 2))
        for z in (-1, 1)
        for y in (-1, 1)
        for x in (-1, 1)
    ]
    vertices.extend(center + (rot @ p if rot else p) for p in pts)
    for ids, i, j in [
        ((0, 2, 3, 1), 0, 1),
        ((4, 5, 7, 6), 0, 1),
        ((0, 1, 5, 4), 0, 2),
        ((2, 6, 7, 3), 0, 2),
        ((0, 4, 6, 2), 1, 2),
        ((1, 3, 7, 5), 1, 2),
    ]:
        faces.append(tuple(base + k for k in ids))
        uv.extend((pts[k][i] + center[i], pts[k][j] + center[j]) for k in ids)


def tube(path, r, mat, n=14, caps=True):
    points = [Vector(p) for p in path]
    v, f, uv = group(mat, 0, True)
    off = len(v)
    u = None
    d = 0.0
    ring = [(cos(tau * j / n), sin(tau * j / n)) for j in range(n)]
    closed = not caps and (points[0] - points[-1]).length < 1e-6
    for i, p in enumerate(points):
        if closed and i in (0, len(points) - 1):
            axis = (points[1] - points[-2]).normalized()
        else:
            axis = (points[min(i + 1, len(points) - 1)] - points[max(i - 1, 0)]).normalized()
        if u is None:
            u = (axis.cross(X if abs(axis.x) < 0.9 else Z)).normalized()
        else:
            u = (u - axis * axis.dot(u)).normalized()
        w = axis.cross(u)
        v.extend(p + r * (a * u + b * w) for a, b in ring)
        if i == 0:
            continue
        h = (points[i] - points[i - 1]).length
        b = off + n * (i - 1)
        for k in range(n):
            j = (k + 1) % n
            f.append((b + k, b + j, b + n + j, b + n + k))
            a1, a2 = r * tau * k / n, r * tau * (k + 1) / n
            uv.extend(((a1, d), (a2, d), (a2, d + h), (a1, d + h)))
        d += h
    if caps:
        f.extend(
            (
                tuple(off + k for k in reversed(range(n))),
                tuple(off + (len(points) - 1) * n + k for k in range(n)),
            )
        )
        uv.extend((a * r, b * r) for a, b in reversed(ring))
        uv.extend((a * r, b * r) for a, b in ring)


def rod(a, b, r, mat, n=16):
    tube([a, b], r, mat, n)


def cyl(c, axis, r, length, mat, n=24):
    p = Vector(c)
    a = Vector(axis).normalized() * (length / 2)
    rod(p - a, p + a, r, mat, n)


def ring(c, axis, r, wire, mat, n=40):
    p = Vector(c)
    a = Vector(axis).normalized()
    u = a.cross(X if abs(a.x) < 0.9 else Z).normalized()
    v = a.cross(u)
    tube(
        [p + r * (cos(i * tau / n) * u + sin(i * tau / n) * v) for i in range(n + 1)],
        wire,
        mat,
        8,
        False,
    )


def arc(c, u, v, r, mat, pipe, start=0, stop=pi / 2, n=12):
    tube(
        [
            Vector(c) + r * (u * cos(t) + v * sin(t))
            for t in [start + (stop - start) * i / n for i in range(n + 1)]
        ],
        pipe,
        mat,
        20,
        False,
    )


def light(c, kind, color, power, size, aim=None, cone=1.3):
    lamp = bpy.data.lights.new(kind, kind)
    lamp.energy = power
    lamp.color = color
    if kind == "AREA":
        lamp.shape = "RECTANGLE"
        lamp.size, lamp.size_y = size
    else:
        lamp.shadow_soft_size = size
    if kind == "SPOT":
        lamp.spot_size = cone
        lamp.spot_blend = 0.75
    o = bpy.data.objects.new(kind, lamp)
    bpy.context.collection.objects.link(o)
    o.parent = ROOTS[parent]
    o.location = c
    if aim:
        o.rotation_euler = (Vector(aim) - Vector(c)).to_track_quat("-Z", "Y").to_euler()
    return o


def label(txt, c, h, normal, mat="ink"):
    curve = bpy.data.curves.new("Type", "FONT")
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
    if font.exists():
        curve.font = bpy.data.fonts.load(str(font), check_existing=True)
    curve.body = txt
    curve.size = h
    curve.align_x = "CENTER"
    curve.align_y = "CENTER"
    obj = bpy.data.objects.new("Sign", curve)
    bpy.context.collection.objects.link(obj)
    obj.parent = ROOTS[parent]
    obj.location = c
    obj.rotation_euler = (
        pi / 2,
        0,
        {(0, -1): 0, (0, 1): pi, (-1, 0): -pi / 2, (1, 0): pi / 2}[tuple(normal)[:2]],
    )
    curve.materials.append(MATERIALS[mat][0])


def flush():
    for (owner, key, width, smooth), (points, faces, uv) in DATA.items():
        mat, scale = MATERIALS[key]
        name = owner + "_" + key
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(points, [], faces)
        mesh.materials.append(mat)
        mesh.update()
        if smooth:
            mesh.polygons.foreach_set("use_smooth", [len(pol) == 4 for pol in faces])
        if key in {"deck", "kerb", "cement", "liner", "stone", "worn", "cast", "oxide"}:
            layer = mesh.uv_layers.new(name="UVMap")
            layer.data.foreach_set("uv", [x / scale for p in uv for x in p])
        ob = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(ob)
        ob.parent = ROOTS[owner]
        if width:
            edge = ob.modifiers.new("Rolled edges", "BEVEL")
            edge.width = width
            edge.segments = 2
            edge.harden_normals = True
    DATA.clear()


def rot(angle, axis):
    return Matrix.Rotation(angle, 3, axis)
