"""Survey rover. The chassis and wheel roots match the seven PhysX bodies."""

from math import cos, sin, tau

from geometry import X, Y, Z, box, cyl, label, light, ring, rod, root, rot, tube
from layout import HUBS, RADIUS, SENSOR
from mathutils import Vector


def wheel(index, side):
    root(f"Wheel{index}")
    cyl((0, 0, 0), Y, RADIUS - 0.009, 0.104, "tread", 64)
    for s in [-1, 1]:
        ring((0, 0.047 * s, 0), Y, 0.105, 0.012, "tread", 48)
        ring((0, 0.053 * s, 0), Y, 0.082, 0.004, "black")
    for i in range(30):
        a = tau * i / 30
        for s in (-1, 1):
            angle = a + s * 0.027
            u = Vector((sin(angle), 0, cos(angle)))
            box(
                u * 0.1215 + Y * s * 0.028,
                (0.016, 0.055, 0.014),
                "tread",
                0.002,
                rot(angle, "Y") @ rot(0.28 * s, "Z"),
            )
    face = side * Y
    cyl(0.056 * face, Y, 0.075, 0.014, "gunmetal", 40)
    ring(0.06 * face, Y, 0.074, 0.004, "silver")
    cyl(0.066 * face, Y, 0.047, 0.014, "zinc")
    cyl(0.073 * face, Y, 0.032, 0.01, "gunmetal")
    for i in range(6):
        a = tau * i / 6
        u = Vector((sin(a), 0, cos(a)))
        cyl(face * 0.073 + u * 0.04, Y, 0.005, 0.009, "silver", 6)
        cyl(face * 0.063 + u * 0.058, Y, 0.009, 0.005, "black", 12)
    box((0, side * 0.066, 0.057), (0.009, 0.004, 0.026), "amber", 0.0005)


def build(vehicle_label):
    root("Rover")
    box((0, 0, -0.036), (0.848, 0.4, 0.158), "gunmetal", 0.019)
    box((0, 0, 0.059), (0.83, 0.414, 0.104), "enamel", 0.013)
    box((0, 0, 0.12), (0.805, 0.408, 0.022), "black", 0.007)
    box((0, 0, 0.137), (0.78, 0.394, 0.018), "zinc", 0.005)
    for s in (-1, 1):
        for x in (-0.30, 0, 0.30):
            cyl((x, 0.213 * s, -0.1), Y, 0.049, 0.06, "gunmetal")
            box((x, 0.221 * s, -0.028), (0.062, 0.04, 0.15), "black", 0.009)
        box((0, 0.256 * s, 0.074), (0.884, 0.121, 0.021), "black", 0.006)
        box((0, 0.261 * s, 0.093), (0.893, 0.13, 0.022), "amber", 0.007)
        for x in (-0.35, -0.13, 0.13, 0.35):
            box((x, 0.27 * s, 0.112), (0.017, 0.108, 0.015), "silver", 0.002)
            cyl((x, 0.31 * s, 0.113), Z, 0.008, 0.014, "black", 6)
        for i in range(6):
            box((-0.236 + i * 0.021, 0.208 * s, 0.049), (0.012, 0.008, 0.045), "black", 0.002)
        for x in (-0.354, 0.344):
            rod((x, s * 0.153, 0.157), (x, s * 0.153, 0.204), 0.01, "black")
            rod((x, s * 0.153, 0.2), (x, s * 0.238, 0.2), 0.01, "black")
            rod((x, s * 0.238, 0.2), (x, s * 0.238, 0.105), 0.01, "black")
        # Field headlamps, grilles, tow eyes and tail markers.
        box((0.421, 0.139 * s, 0.006), (0.06, 0.089, 0.088), "gunmetal", 0.008)
        for j in range(3):
            for k in range(3):
                c = Vector((0.454, 0.139 * s + (j - 1) * 0.022, 0.007 + (k - 1) * 0.02))
                cyl(c, X, 0.01, 0.009, "silver")
                cyl(c + 0.005 * X, X, 0.007, 0.007, "lamp")
        light(
            (0.477, 0.139 * s, 0.008),
            "SPOT",
            (0.78, 0.89, 1),
            78,
            0.04,
            (2.1, 0.89 * s, -0.36),
            1.18,
        )
        ring((0.443, 0.087 * s, -0.066), Y, 0.032, 0.008, "steel")
        box((-0.425, s * 0.157, 0.007), (0.056, 0.067, 0.037), "black", 0.005)
        box((-0.455, s * 0.157, 0.007), (0.009, 0.052, 0.019), "red", 0.004)
        for x in (-0.23, 0.27):
            cyl((x, 0.174 * s, 0.149), Z, 0.006, 0.009, "silver", 6)
        box((-0.20, s * 0.175, 0.19), (0.123, 0.042, 0.10), "black", 0.006)
        box((-0.196, s * 0.2, 0.211), (0.127, 0.013, 0.019), "silver", 0.002)
    for x in (-0.446, 0.442):
        box((x, 0, -0.082), (0.06, 0.417, 0.054), "tread", 0.01)
        for y in (-0.173, 0, 0.173):
            cyl((x + (0.031 if x > 0 else -0.031), y, -0.085), X, 0.009, 0.011, "zinc", 6)
    for j in range(5):
        box((0.417, 0, j * 0.017 - 0.029), (0.012, 0.13, 0.009), "black", 0.001)
    # Watertight equipment enclosure and a cylindrical detector pod.
    box((-0.161, -0.054, 0.21), (0.337, 0.192, 0.13), "enamel", 0.016)
    box((-0.161, -0.054, 0.265), (0.354, 0.198, 0.016), "gunmetal", 0.005)
    box((-0.161, -0.054, 0.284), (0.346, 0.19, 0.021), "amber", 0.006)
    for x in (-0.293, -0.074):
        box((x, -0.053, 0.298), (0.016, 0.166, 0.008), "zinc", 0.003)
    box((-0.19, 0.11, 0.161), (0.316, 0.138, 0.03), "black", 0.004)
    cyl(SENSOR, X, 0.059, 0.288, "chalk", 36)
    for dx in (-0.141, -0.088, 0.088, 0.141):
        cyl(Vector(SENSOR) + X * dx, X, 0.064, 0.022, "gunmetal")
    box((-0.146, -0.179, 0.211), (0.179, 0.005, 0.077), "chalk", 0.001)
    label("RI  /  06", (-0.146, -0.183, 0.211), 0.048, -Y)
    for side in (-1, 1):
        box((0.15, 0.313 * side, 0.04), (0.202, 0.028, 0.049), "gunmetal", 0.005)
        label(vehicle_label + "  /  06", (0.15, 0.329 * side, 0.04), 0.036, Y * side, "chalk")
        for i in range(9):
            x = -0.36 + 0.091 * i
            cyl((x, 0.28 * side, 0.107), Z, 0.007, 0.008, "steel", 6)
            cyl((x, 0.28 * side, 0.111), Z, 0.003, 0.002, "black", 6)
            if i == 4:
                continue
            box((x, side * 0.111, -0.133), (0.028, 0.06, 0.028), "black", 0.006)
    for a in (-0.13, -0.078):
        tube(
            [
                (-0.08, a, 0.29),
                (-0.08, a, 0.32),
                (-0.016, a, 0.348),
                (0.028, a, 0.328),
                (0.075, a, 0.19),
            ],
            0.006,
            "wire" if a == -0.13 else "black",
            10,
        )
    for y in (-0.133, 0.146):
        cyl((-0.373, y, 0.178), Z, 0.015, 0.061, "black")
        rod((-0.373, y, 0.2), (-0.405, y, 0.574), 0.003, "black", 10)
    # Mast, pan bearing, sensor cables and optical head.
    cyl((0.145, 0, 0.187), Z, 0.11, 0.085, "gunmetal", 40)
    cyl((0.145, 0, 0.217), Z, 0.115, 0.02, "amber", 40)
    cyl((0.145, 0, 0.34), Z, 0.055, 0.239, "zinc", 32)
    for h in (0.245, 0.46):
        cyl((0.145, 0, h), Z, 0.067, 0.031, "black")
    for s in (-1, 1):
        rod((0.129, 0.044 * s, 0.256), (0.129, 0.097 * s, 0.439), 0.014, "black")
        box((0.143, s * 0.115, 0.511), (0.085, 0.02, 0.14), "amber", 0.006)
        cyl((0.143, 0.127 * s, 0.55), Y, 0.034, 0.028, "black")
        cyl((0.143, 0.144 * s, 0.55), Y, 0.017, 0.013, "silver", 8)
    box((0.145, 0, 0.465), (0.101, 0.24, 0.024), "amber", 0.004)
    box((0.147, 0, 0.552), (0.148, 0.198, 0.107), "gunmetal", 0.018)
    box((0.149, 0, 0.608), (0.186, 0.212, 0.017), "enamel", 0.007)
    for j in (-1, 1):
        c = Vector((0.225, j * 0.048, 0.554))
        cyl(c, X, 0.042, 0.024, "black")
        ring(c + X * 0.014, X, 0.032, 0.003, "steel")
        cyl(c + X * 0.018, X, 0.027, 0.014, "lens")
    cyl((0.218, 0, 0.586), X, 0.004, 0.015, "on")
    light((0.244, 0.118, 0.566), "SPOT", (0.76, 0.86, 1), 125, 0.05, (2.4, 1.72, 0.12), 1.23)
    for s in (-1, 1):
        for x in (0.119, 0.168):
            cyl((x, 0.145 * s, 0.549), Y, 0.006, 0.012, "zinc", 6)
        for i in range(4):
            box((0.103 + i * 0.022, 0.095 * s, 0.563), (0.012, 0.006, 0.045), "black", 0.001)
    for i in (-1, 1):
        box((0.40, i * 0.166, 0.079), (0.059, 0.03, 0.016), "silver", 0.002)
    for z in (0.264, 0.42):
        ring((0.145, 0, z), Z, 0.056, 0.006, "gunmetal")
    tube(
        [
            (0.1, 0, 0.55),
            (0.033, 0, 0.55),
            (-0.019, 0, 0.50),
            (0.021, 0, 0.425),
            (0.067, 0, 0.401),
            (0.133, 0, 0.363),
        ],
        0.012,
        "black",
        12,
    )
    box((-0.329, -0.08, 0.32), (0.063, 0.076, 0.051), "black", 0.008)
    cyl((-0.329, -0.08, 0.355), Z, 0.021, 0.039, "red")
    for i, (_, y, _) in enumerate(HUBS):
        wheel(i, 1 if y > 0 else -1)
