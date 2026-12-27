"""An original service gallery with worn floor plates and overhead pipework."""

from math import cos, pi, sin, tau
from random import Random

from geometry import X, Y, Z, arc, box, cyl, group, label, light, ring, rod, root, rot, tube
from layout import BAYS, DRUM, POSTS, SHELL
from mathutils import Vector


def flange(p, axis, r):
    p = Vector(p)
    for side in (-1, 1):
        cyl(p + side * 0.018 * axis, axis, r * 1.30, 0.031, "steel", 32)
    cyl(p, axis, r * 1.26, 0.007, "black", 32)
    u = axis.cross(Y if axis != Y else X)
    v = axis.cross(u)
    for j in range(8):
        a = j * tau / 8
        cyl(p + r * 1.13 * (cos(a) * u + sin(a) * v), axis, 0.009, 0.085, "silver", 6)


def valve(x, y, z, r):
    p = Vector((x, y, z))
    side = -1 if y > 0 else 1
    normal = Y * side
    cyl(p, Z, 1.48 * r, 2 * r, "green")
    for k in (-1, 1):
        flange(p + Z * k * r * 1.44, Z, r)
    cyl(p + normal * 0.12, normal, 0.088, 0.23, "green")
    cyl(p + normal * 0.265, normal, 0.018, 0.19, "silver")
    c = p + normal * 0.362
    ring(c, Y, 0.153, 0.015, "wheel")
    for a in (0, pi / 3, 2 * pi / 3):
        span = (X * cos(a) + Z * sin(a)) * 0.152
        rod(c - span, c + span, 0.009, "wheel", 10)
    cyl(c, normal, 0.032, 0.05, "wheel", 10)
    cyl(c + 0.03 * normal, normal, 0.015, 0.012, "silver", 6)


def manifold():
    for i, (x, y, h, r, paint) in enumerate(
        [
            (-7.6, 1.86, 3.04, 0.13, "paint"),
            (-5.02, 1.98, 2.86, 0.085, "worn"),
            (-2.13, 1.90, 2.97, 0.11, "chalk"),
            (-1.61, 1.98, 3.54, 0.081, "green"),
            (3.28, 1.89, 3.13, 0.124, "paint"),
            (3.87, 1.99, 3.69, 0.08, "worn"),
            (6.41, 1.86, 2.87, 0.122, "paint"),
            (7.02, 2.01, 3.16, 0.087, "green"),
            (-3.78, -1.95, 3.49, 0.138, "paint"),
            (1.65, -1.92, 3.27, 0.107, "worn"),
            (4.71, -1.84, 3.03, 0.14, "paint"),
            (8.08, -1.93, 3.51, 0.128, "chalk"),
        ]
    ):
        sign = 1 if y > 0 else -1
        elbow = 2 * r
        c = Vector((x, y, h - elbow))
        rod((x, y, -0.04), c, r, paint, 32)
        arc(c - Y * sign * elbow, Y * sign, Z, elbow, paint, r)
        rod((x, y - sign * elbow, h), (x, y - sign * 1.12, h), r, paint, 32)
        arc((x, y - sign * 1.12, h + elbow), -Z, -sign * Y, elbow, paint, r)
        rod(
            (x, y - sign * (1.12 + elbow), h + elbow),
            (x, y - sign * (1.12 + elbow), 4.52),
            r,
            paint,
            32,
        )
        flange((x, y, 0.15), Z, r)
        flange((x, y, 2.42), Z, r)
        for z in (0.36, 0.4, 2.1):
            cyl((x, y, z), Z, r + 0.003, 0.022, "silver" if z < 2 else "amber")
        if i % 3 != 1:
            valve(x, y, 1.04 + 0.34 * (i % 2), r)
        else:
            for z in (1.04, 1.55):
                box((x, y + sign * 0.22, z), (0.09, 0.46, 0.07), "gunmetal")
                cyl((x, y, z), Z, r + 0.012, 0.05, "steel")
    # Supply pipes and stainless bands following the length of the hall.
    for i, (y, z, r, mat) in enumerate(
        [
            (1.8, 3.84, 0.245, "zinc"),
            (1.29, 3.99, 0.114, "green"),
            (0.87, 3.95, 0.106, "silver"),
            (0.46, 3.79, 0.067, "wheel"),
            (-1.94, 3.86, 0.196, "paint"),
            (-1.29, 3.91, 0.131, "worn"),
            (-1.43, 2.72, 0.045, "green"),
            (-1.85, 2.51, 0.057, "wire"),
        ]
    ):
        cyl((0, y, z), X, r, 21.1, mat, 36)
        for j in range(-6, 7):
            cyl((j * 1.66 + i * 0.046, y, z), X, r + 0.004, 0.038, "silver")
        for x in (-6.62, -0.9, 5.05):
            flange((x + 0.28 * (i % 2), y, z), X, r)
    # Cable trays, droppers and four exposed cable runs.
    for z, y in [(2.69, 1.55), (2.93, -1.59)]:
        for s in (-1, 1):
            box((0, y + s * 0.235, z), (21, 0.019, 0.107), "zinc")
        for j in range(-54, 55):
            box((j * 0.19, y, z - 0.042), (0.029, 0.46, 0.014), "steel", 0.001)
        for j in range(6):
            wire = "wire" if j == 1 else "black"
            tube(
                [
                    (
                        x * 0.13,
                        y + (j - 2.6) * 0.063 + 0.018 * sin(3 * j + x * 0.17),
                        z + 0.011 * sin(0.13 * x) + 0.012,
                    )
                    for x in range(-81, 82)
                ],
                0.022 + (j % 3) * 0.004,
                wire,
                10,
            )
        for x in BAYS:
            box((x, y, z - 0.105), (0.068, 0.64, 0.077), "gunmetal")
            for s in (-1, 1):
                cyl((x, y + s * 0.29, (z + 4.4) / 2), Z, 0.012, 4.62 - z, "zinc", 10)
            box((x, 0, 4.28), (0.13, 4.92, 0.14), "paint")
    for a, b, y, z, f in [
        (-4.6, -1.87, 1.66, 2.65, 0.38),
        (-1.72, 2.24, -1.5, 2.91, 0.47),
        (3.68, 7.06, 1.73, 2.68, 0.32),
        (-4.7, -3.26, -1.76, 2.94, 0.82),
    ]:
        for j in range(3):
            tube(
                [
                    (
                        a + (b - a) * i / 30,
                        y + j * 0.031 - 0.115 * sin(pi * i / 30),
                        z - (f + 0.036 * j) * sin(pi * i / 30),
                    )
                    for i in range(31)
                ],
                0.013,
                "wire" if j == 0 else "black",
                9,
            )


def service_lines():
    for i in range(3):
        z = 2.33 - 0.086 * i
        x = 0.938 + 0.085 * i
        y = 2.036 - 0.038 * i
        rod((-2.42, y, z), (x - 0.18, y, z), 0.028, "silver")
        arc((x - 0.18, y, z - 0.18), Z, X, 0.18, "silver", 0.028)
        rod((x, y, z - 0.18), (x, y, 1.043), 0.028, "silver")
        cyl((x, y, 1.031), Z, 0.04, 0.045, "gunmetal")
        for offset in (-2.22, -1.45, -0.6, 0.50):
            cyl((offset, y, z), X, 0.034, 0.031, "zinc")
    for j in range(5):
        x = -2.66 + 0.049 * j
        tube(
            [
                (x, 2.025, 2.68),
                (x, 2.006, 2.44),
                (x, 2.005, 1.66),
                (x + 0.04, 2.012, 1.56),
                (x + 0.16, 2.012, 1.53),
                (x + 0.25, 2.18, 1.53),
                (x + 0.25, 2.45, 1.53),
            ],
            0.014,
            "black",
            10,
        )
    for x, y in ((5.85, 1.67), (-6.05, -1.64)):
        sign = 1 if y > 0 else -1
        box((x, y, 1.218), (0.481, 0.546, 2.472), "zinc", 0.01)
        for h in (0.13, 0.85, 1.69, 2.41):
            box((x, y, h), (0.53, 0.583, 0.04), "silver")
        box(
            (x, y - sign * 0.209, 2.57), (0.48, 0.565, 0.74), "paint", 0.008, rot(-0.74 * sign, "X")
        )
        box((x, y - sign * 0.798, 2.815), (0.479, 1.09, 0.493), "zinc", 0.008)
        for d in (0.57, 1.22):
            box((x, y - sign * d, 2.82), (0.51, 0.026, 0.53), "silver")
        for j in range(12):
            box((x, y - sign * 0.276, 0.101 + 0.043 * j), (0.405, 0.012, 0.024), "gunmetal", 0.003)
    for x in (-4.21, 0.2, 4.36):
        light((x, -1.66, 1.29), "AREA", (0.71, 0.82, 1), 19, (1.65, 0.56), (x, 0, 0.37))
    light((2.41, 1.38, 1.9), "AREA", (1, 0.89, 0.72), 24, (1.62, 0.58), (1.35, 0, 0.24))


def overhead():
    for i in range(-5, 6):
        x = 1.91 * i
        box((x, -0.43, 3.46), (1.906, 0.93, 0.455), "paint", 0.009)
        box((x - 0.948, -0.43, 3.46), (0.044, 0.994, 0.51), "zinc")
        for j in range(1, 6):
            box((x - 0.955 + j * 0.315, -0.43, 3.23), (0.013, 0.89, 0.016), "silver")
        for dy in (-0.43, 0.43):
            cyl((x - 0.935, -0.43 + dy, 3.975), Z, 0.012, 1.057, "steel", 10)
            cyl((x - 0.949, -0.43 + dy, 3.19), Z, 0.016, 0.04, "silver", 6)
    for x in (-8.35, -4.1, -0.54, 3.76, 7.21):
        for end in (-0.47, 0.47):
            rod((x + end, 0.27, 3.20), (x + end, 0.27, 4.34), 0.008, "steel", 10)
        box((x, 0.27, 3.145), (1.25, 0.25, 0.11), "steel", 0.011)
        lit = True
        for dy in (-0.053, 0.053):
            cyl((x, 0.27 + dy, 3.085), X, 0.024, 1.18, "strip" if lit else "chalk")
        if lit:
            tint = (0.65, 0.83, 1) if x < 0 else (1, 0.78, 0.5)
            light((x, 0.27, 3.036), "AREA", tint, 38 if x != -4.1 else 19, (1.16, 0.19))
    for x in (-8.2, -3.9, 1.82, 6.7):
        box((x, -2.36, 1.96), (0.83, 0.145, 0.13), "black")
        box((x, -2.28, 1.958), (0.76, 0.04, 0.091), "lamp", 0.009)
        light((x, -2.22, 1.95), "AREA", (0.52, 0.74, 1), 9, (0.75, 0.09), (x, -0.6, 0.86))


def cabinet(x, y, power_label):
    sy = 1 if y > 0 else -1
    front = y - sy * 0.209
    box((x, y, 1.1), (0.93, 0.395, 2.17), "gunmetal", 0.012)
    for j in (-1, 1):
        xp = x + 0.23 * j
        box((xp, front, 1.11), (0.447, 0.05, 2.06), "box", 0.009)
        box((xp, front - sy * 0.03, 1.69), (0.347, 0.023, 0.071), "chalk")
        label(
            power_label + "   " + str(20 + int(abs(x) * 3) + j),
            (xp, front - sy * 0.044, 1.69),
            0.046,
            -sy * Y,
        )
        for k in range(6):
            box(
                (xp - 0.046 + 0.018 * k, front - sy * 0.068, 1.502),
                (0.002, 0.004, 0.012),
                "black",
                0,
            )
        box(
            (xp + 0.008, front - sy * 0.069, 1.477), (0.006, 0.005, 0.059), "ink", 0, rot(0.31, "Y")
        )
        box((xp, front - sy * 0.031, 1.475), (0.159, 0.052, 0.127), "black")
        box((xp, front - sy * 0.061, 1.475), (0.136, 0.01, 0.093), "chalk", 0.001)
        for i in range(3):
            col = ("on", "red", "black")[i] if j > 0 else "black"
            cyl((xp + (i - 1) * 0.084, front - sy * 0.038, 1.247), Y, 0.018, 0.035, col)
        for k in range(9):
            box(
                (xp, front - sy * 0.033, 0.27 + 0.028 * k), (0.312, 0.013, 0.013), "gunmetal", 0.002
            )
        box((xp - 0.16 * j, front - sy * 0.047, 0.98), (0.026, 0.055, 0.152), "silver", 0.006)
        for z in (0.29, 0.96, 1.87):
            cyl((xp + 0.218 * j, front - sy * 0.026, z), Z, 0.014, 0.079, "steel", 10)
    for j in range(4):
        cyl((x + (j - 2) * 0.15, y, 2.39), Z, 0.035, 0.46, "black")


def ladder(x):
    for side in (-1, 1):
        xx = x + side * 0.28
        cyl((xx, 1.94, 2.23), Z, 0.029, 4.46, "zinc")
        for h in (0.22, 1.8, 3.55):
            box((xx, 2.19, h), (0.06, 0.51, 0.055), "zinc")
    for i in range(14):
        rod(
            (x - 0.28, 1.94, 0.24 + 0.31 * i),
            (x + 0.28, 1.94, 0.24 + 0.31 * i),
            0.017,
            "amber" if i % 3 == 1 else "steel",
            14,
        )
    for z in (2.02, 2.8, 3.58, 4.36):
        arc((x, 1.94, z), X, -Y, 0.44, "zinc", 0.023, 0, pi, 24)
        for j in (-1, 1):
            rod((x + j * 0.44, 1.94, z), (x + j * 0.27, 1.94, z), 0.023, "zinc", 10)
    for i in range(1, 6):
        a = pi * i / 6
        cyl((x + 0.44 * cos(a), 1.94 - 0.44 * sin(a), 3.18), Z, 0.012, 2.36, "zinc", 10)


def drum(c, axis):
    p = Vector(c)
    cyl(p, axis, 0.288, 0.885, "oxide", 64)
    for offset in (-0.44, -0.151, 0.151, 0.44):
        ring(p + axis * offset, axis, 0.291, 0.011, "oxide", 54)
    for s in (-1, 1):
        cyl(p + s * 0.444 * axis, axis, 0.281, 0.009, "worn", 48)
        cyl(p + s * 0.454 * axis + 0.2 * Y, axis, 0.032, 0.012, "gunmetal", 12)


def shard(x, y, r, rng):
    mat = rng.choice(("stone", "cast", "deck", "kerb", "chalk"))
    pts, faces, uv = group(mat, 0.001)
    offset = len(pts)
    n = rng.randrange(4, 8)
    h = 0.32 * r
    a = rng.uniform(0, pi)
    corners = [
        (r * rng.uniform(0.5, 1) * cos(tau * i / n), r * rng.uniform(0.34, 0.78) * sin(tau * i / n))
        for i in range(n)
    ]
    for z in (-0.004, h):
        for xx, yy in corners:
            v = rot(a, "Z") @ Vector(
                (xx + rng.uniform(-0.1, 0.1) * r, yy, z * rng.uniform(0.75, 1.4))
            )
            pts.append(Vector((x, y, -0.02)) + v)
    for i in range(n):
        j = (i + 1) % n
        faces.append((offset + i, offset + j, offset + j + n, offset + i + n))
    faces.extend(
        (tuple(range(offset + n - 1, offset - 1, -1)), tuple(range(offset + n, offset + 2 * n)))
    )
    for face in faces[-n - 2 :]:
        uv.extend((pts[k].x + pts[k].z, pts[k].y) for k in face)


def rubble():
    rng = Random(171)
    for x, y, n in [
        (-1.21, 1.73, 95),
        (0.91, 1.13, 103),
        (-3.7, -1.24, 47),
        (4.4, 1.5, 162),
        (7.9, -1.07, 65),
        (-5.2, 1.9, 80),
        (-0.76, -1.78, 60),
    ]:
        for _ in range(n):
            px = rng.gauss(x, 0.47)
            py = rng.gauss(y, 0.29)
            if abs(py) < 0.78 or abs(py) > 2.2:
                continue
            r = 0.011 + 0.118 * rng.random() ** 3
            if abs(px - DRUM[0]) > 0.47 or abs(py - DRUM[1]) > 0.2:
                shard(px, py, r, rng)
    for _ in range(360):
        x, y = rng.uniform(-7, 7), rng.uniform(-2, 2)
        if abs(y) < 0.80:
            continue
        r = rng.uniform(0.002, 0.032)
        box((x, y, -0.016), (r * 1.5, r, 0.014), "stone", 0.002, rot(x * 19, "Z"))
    for j in range(4):
        tube(
            [
                (
                    -9 + i * 0.15,
                    -1.42 + 0.28 * cos(i * 0.15 + j * 0.33) + 0.08 * sin(i * 0.61) + j * 0.059,
                    0.001 + 0.003 * sin(i * 0.165 + j * 0.35) ** 10,
                )
                for i in range(130)
            ],
            0.021,
            "wire" if j == 0 else "black",
            10,
        )
    for i in range(4):
        ring((2.64, 1.49, 0.025 + 0.028 * i), Z, 0.366 + i * 0.016, 0.018, "black", 44)


def build(signs):
    root("Gallery")
    for name, center, size in SHELL:
        if name == "Deck":
            box((0, 0, -0.13), size, "deck")
        else:
            box(center, size, "cement")
    for i in range(-6, 7):
        x = i * 1.63
        box((x, 0, -0.012), (1.626, 1.57, 0.024), "liner", 0.003)
        for y in (-0.734, 0.734):
            for dx in (-0.765, 0.765):
                cyl((x + dx, y, 0.0006), Z, 0.023, 0.003, "gunmetal", 14)
                cyl((x + dx, y, 0.002), Z, 0.012, 0.003, "steel", 6)
    for s in (-1, 1):
        box((0, s * 2.435, 0.33), (21, 0.052, 0.70), "kerb")
        for h in (0.78, 0.93, 2.19):
            cyl((0, s * 2.31, h), X, 0.022, 21.1, "steel", 14)
        for j in range(-12, 13):
            box((j * 0.82, s * 0.84, -0.018), (0.694, 0.031, 0.004), "amber", 0)
        for j in range(-7, 8):
            box((j * 1.31, s * 2.38, 1.52), (0.06, 0.105, 1.74), "zinc")
    for _, pos, size in POSTS:
        x, y, _ = pos
        box(pos, size, "cast", 0.01)
        box((x, y, 0.332), (0.408, 0.34, 0.72), "kerb")
        sy = 1 if y > 0 else -1
        box((x, y - sy * 0.165, 1.00), (0.35, 0.018, 0.51), "amber")
        for k in range(4):
            box(
                (x, y - sy * 0.178, 0.827 + 0.115 * k),
                (0.34, 0.008, 0.057),
                "ink",
                0.001,
                rot(-0.32, "Y"),
            )
    manifold()
    service_lines()
    overhead()
    for x in (-6.9, -5.03, -1.73, -0.765, 3.45, 6.4, 7.37):
        cabinet(x, -2.205, signs["power"])
    cabinet(-3.93, 2.198, signs["power"])
    cabinet(7.99, 2.198, signs["power"])
    ladder(1.29)
    ladder(-6.79)
    for x in (-4.27, -0.12, 4.72):
        box((x, 2.37, 1.64), (0.59, 0.112, 0.49), "zinc")
        box((x, 2.306, 1.64), (0.556, 0.026, 0.453), "paint")
        box((x, 2.283, 1.64), (0.353, 0.01, 0.116), "amber")
        label(signs["voltage"], (x, 2.275, 1.64), 0.12, -Y)
        for j in (-0.18, -0.12, 0.11, 0.18):
            rod((x + j, 2.363, 0.21), (x + j, 2.363, 1.4), 0.021, "black")
        for h in (0.44, 0.87, 1.295):
            box((x, 2.36, h), (0.54, 0.095, 0.027), "steel")
    for x, txt in ((-2.8, "B-02"), (2.16, "B-03"), (5.49, "B-04")):
        box((x, 2.128, 1.843), (0.362, 0.024, 0.244), "green")
        label(txt, (x, 2.111, 1.855), 0.181, -Y, "chalk")
    drum(DRUM, X)
    drum((4.93, 1.256, 0.43), Z)
    drum((-6.74, -1.27, 0.43), Z)
    # Steel portals with fluorescent tubes and a cable duct crossing at the far end.
    for x in (-8.96, 6.97, 9.53):
        for y in (-1.52, 1.52):
            box((x, y, 1.48), (0.21, 0.175, 2.99), "worn")
            for dx in (-0.109, 0.109):
                box((x + dx, y, 1.48), (0.024, 0.257, 3.04), "paint")
        box((x, 0, 2.95), (0.242, 3.36, 0.28), "worn")
    for x in (-10.45, 10.45):
        side = 1 if x < 0 else -1
        for y in (-0.51, 0.51):
            box((x, y, 1.284), (0.18, 1.013, 2.6), "box")
            box((x + 0.091 * side, y, 1.714), (0.039, 0.35, 0.64), "gunmetal")
            box((x + 0.114 * side, y, 1.714), (0.015, 0.29, 0.58), "lens")
            box((x + 0.162 * side, y, 1.05), (0.13, 0.29, 0.037), "silver")
        box((x, 0, 2.75), (0.18, 0.54, 0.2), "on")
        label("←  EXIT", (x + side * 0.093, 0, 2.75), 0.159, X * side)
        box((x + side * 0.096, 0.51, 1.374), (0.009, 0.355, 0.141), "amber")
        label(signs["access"], (x + side * 0.103, 0.51, 1.374), 0.094, X * side)
        for y in (-0.875, 0.875):
            for z in (0.262, 1.068, 2):
                cyl((x + side * 0.121, y, z), Z, 0.03, 0.164, "steel")
        for y in (-0.51, 0.51):
            box((x + side * 0.093, y, 0.26), (0.011, 0.98, 0.48), "liner")
        light(
            (x + side * 0.32, 0, 2.64),
            "AREA",
            (0.17, 0.91, 0.68),
            14,
            (0.85, 0.16),
            (x + side * 1.5, 0, 0),
        )
    for x in (-7.5, 5.95):
        light((x, 1.5, 2.05), "AREA", (0.88, 0.95, 1), 45, (0.49, 0.55), (x - 0.73, -0.5, 1))
    rubble()
