"""Metric layout of an illustrative indoor inspection. Z up, travel along +X."""

FPS = 24
HZ = 120
DURATION = 24
LIGHT_GAIN = 850.0
START = (-4.75, -0.09, 0.235)
RADIUS = 0.129
HUBS = tuple((x, y, -0.10) for y in (0.266, -0.266) for x in (0.302, 0.0, -0.302))
SENSOR = (-0.19, 0.10, 0.235)
DRUM = (0.32, 1.23, 0.282)
# Proxies for the main structures. Track plates share the floor collision plane.
SHELL = [
    ("Deck", (0, 0, -0.11), (22, 5.6, 0.22)),
    ("North", (0, 2.58, 2.25), (22, 0.26, 4.5)),
    ("South", (0, -2.58, 2.25), (22, 0.26, 4.5)),
    ("Soffit", (0, 0, 4.61), (22, 5.5, 0.22)),
    ("End", (10.65, 0, 2.25), (0.25, 5.4, 4.5)),
    ("Start", (-10.65, 0, 2.25), (0.25, 5.4, 4.5)),
]
BAYS = (-9.4, -5.75, -2.8, 2.16, 5.49, 8.88)
POSTS = [
    (f"Pier{i}_{side}", (x, s * 2.30, 2.25), (0.39, 0.32, 4.5))
    for i, x in enumerate(BAYS)
    for side, s in [("N", 1), ("S", -1)]
]


def target(t):
    """Drive, stop briefly by the drum to sample, then depart. Units are m/s."""

    def ramp(a, b):
        u = min(1, max(0, (t - a) / (b - a)))
        return u * u * (3 - 2 * u)

    return 0.48 * (ramp(0.5, 2) - ramp(10.3, 11.5) + ramp(13.2, 14.4) - ramp(22.2, 23.6))
