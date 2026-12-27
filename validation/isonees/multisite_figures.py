"""Draw paper panels from fixed inputs and recorded results. No transport is run."""

# Percent formatting leaves nested TikZ groups literal.
# ruff: noqa: UP031

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from multisite_layout import SEEDS, layout, rotation

HEADER = r"""% Plotted by validation/isonees/multisite_figures.py. Distances from recorded poses.
\begin{figure*}[t]
\centering
\begin{tikzpicture}[x=1mm,y=1mm,inner sep=.45mm,font=\sffamily\footnotesize,
    title/.style={font=\sffamily\small\bfseries},thinrule/.style={draw=black!22,line width=0.3pt}]
"""


def panel(out, file, lines, caption, label):
    lines.extend(
        [
            r"\end{tikzpicture}",
            r"\caption{" + caption + "}",
            r"\label{fig:" + label + "}",
            r"\end{figure*}",
        ]
    )
    (out / file).write_text(HEADER + "\n".join(lines) + "\n")


def coord(p):
    return "(%.3f,%.3f)" % tuple(p[:2])


def node(lines, x, y, text, style=""):
    lines.append(r"\node[%s] at %s {%s};" % (style, coord((x, y)), text))


def segments(points):
    return "--".join(coord(p) for p in points)


def trial(folder, code, branch="nominal"):
    name = f"{code}_{SEEDS[code][0]}_{branch}.npz"
    with np.load(folder / "missions" / name, allow_pickle=False) as d:
        return dict(d)


def fixtures(geom):
    """Top projection of structure, without the floor or ceiling pipes."""
    for line in geom.splitlines():
        name, *values = line.split()
        v = np.array(values, float)
        if name == "oriented_steel" and v[4] > 2.0:
            corners = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * v[3:5]
            yield "steel", corners @ v[6:].reshape(3, 3)[:2, :2] + v[:2]
        if name not in ("concrete", "steel", "prism"):
            continue
        prism = name == "prism"
        b = v[1:7] if prism else v[:6]
        x, z, y, w, bottom, top = b
        if top <= 0 or bottom > 2.5:
            continue
        if prism and v[0] == 2:
            theta = 2 * np.pi * np.arange(64) / 64
            yield (
                "steel",
                np.c_[
                    np.cos(theta) * (z - x) / 2 + (x + z) / 2,
                    np.sin(theta) * (w - y) / 2 + (y + w) / 2,
                ],
            )
        else:
            yield (
                "concrete" if name == "concrete" else "steel",
                np.array([[x, y], [z, y], [z, w], [x, w]]),
            )


def simplify(line, threshold=0.04):
    """Polyline simplification for display only, in metres."""
    if len(line) <= 2:
        return line
    d = line[-1] - line[0]
    x = np.clip(((line - line[0]) @ d) / max(1.0e-20, d @ d), 0, 1)
    err = np.linalg.norm(line - line[0] - x[:, None] * d, axis=1)
    i = int(err.argmax())
    if err[i] <= threshold:
        return line[[0, -1]]
    return np.vstack([simplify(line[: i + 1], threshold)[:-1], simplify(line[i:], threshold)])


def facilities(folder, out):
    lines = []
    scale = 2.65
    stopped = False
    for code, title, x0, x1, west, north, height, label_offsets in [
        (
            "F",
            "Four rooms, remote pickup",
            0.3,
            78.3,
            -6.8,
            10.7,
            41.4,
            [(5, 1), (1, 6), (-6, 0), (-10, 0), (1, -5.5)],
        ),
        ("B", "Pipe gallery", 82.0, 128.0, -21, 14.4, 72.0, [(6, -3), (3, 6), (3.4, 5.5)]),
        (
            "C",
            "Vessel and recovery bay",
            131.7,
            185.3,
            -22.31,
            10,
            50.0,
            [(4, -5.6), (0, 6), (-5, -3)],
        ),
    ]:
        d = trial(folder, code)
        cfg = layout(code)
        poses = d["poses"]

        def xy(points, x0=x0, west=west, north=north):
            return np.array([x0, 72.0]) + scale * (np.asarray(points)[..., :2] - [west, north])

        node(
            lines, (x0 + x1) / 2, 75.4, ("A" if code == "F" else code) + r"\quad " + title, "title"
        )
        a, b = coord((x0, 72.0 - height)), coord((x1, 72))
        lines.append(r"\begin{scope}\clip %s rectangle %s;" % (a, b))
        lines.append(r"\fill[black!2] %s rectangle %s;" % (a, b))
        for material, poly in fixtures(d["geometry"][0]):
            color = "gray!84!black" if material == "concrete" else "blue!9!gray!40"
            lines.append(
                r"\filldraw[draw=black!52,fill=%s,line width=.25pt] %s--cycle;"
                % (color, segments(xy(poly)))
            )
        lines.append(
            r"\draw[black!75,densely dotted,line width=.6pt] %s--%s;"
            % (coord(xy(cfg.receiver)), coord(xy(cfg.protected)))
        )
        for offset, style in [
            (1, "RIgreen,dashed,line width=.55pt"),
            (4, "RInative,line width=.7pt"),
        ]:
            trail = simplify(poses[:, offset : offset + 2])
            lines.append(r"\draw[%s] %s;" % (style, segments(xy(trail))))
        raised = poses[:, 9] > 0.05
        if np.count_nonzero(raised) > 1:
            plate = poses[raised, 7:9]
            path = xy(simplify(plate))
            lines.append(
                r"\draw[draw=RIsource!75!black,line width=1.05pt,-{Stealth[length=1.6mm]}] %s;"
                % segments(path)
            )
            if code == "F":
                for near in ((15.5, 7.95), (11.1, 4.25), (7.8, -1.5)):
                    index = np.linalg.norm(plate - near, axis=1).argmin()
                    dx = plate[index + 1] - plate[index - 1]
                    mid = xy(plate[index])
                    arrow = 1.1 * dx / np.linalg.norm(dx)
                    lines.append(
                        r"\draw[RIsource!75!black,line width=.9pt,"
                        r"-{Stealth[length=1.8mm,width=1.55mm]}] %s--%s;"
                        % (coord(mid - arrow), coord(mid + arrow))
                    )
                node(lines, 9.5, 36.6, "Room 1")
                for pos, edge, text in [
                    ((65.5, 41.0), (57.0, 41.0), "Room 2"),
                    ((29.7, 66.5), (37.9, 66.5), "Room 3"),
                    ((69.7, 53.0), (69.7, 56.9), "Room 4"),
                ]:
                    lines.append(
                        r"\draw[black!65,line width=.3pt] %s--%s;" % (coord(pos), coord(edge))
                    )
                    node(lines, *pos, text, "fill=black!2")
        if json.loads(d["info"].item())["outcome"] != "complete":
            stopped = True
            p = xy(poses[-1, 4:6])
            lines.append(
                r"\draw[RIreference,line width=.75pt] %s--%s %s--%s;"
                % tuple(coord(p + t) for t in ([-0.9, -0.9], [0.9, 0.9], [-0.9, 0.9], [0.9, -0.9]))
            )
        for _key, src in zip(
            json.loads(d["info"].item())["paths"],
            np.split(d["sources"][0], d["sizes"][0].cumsum()[:-1]),
            strict=True,
        ):
            if len(src) > 1:
                at = xy(src[:, :2])
                order = np.argsort((at - at.mean(0)) @ rotation(cfg.yaw)[:2, 1])
                lines.append(
                    r"\draw[RIsource,line width=1.9pt,line cap=round] %s--%s;"
                    % (coord(at[order[0]]), coord(at[order[-1]]))
                )
        for pose, style in [(cfg.rack, "RIreference!57"), (cfg.target, "RIreference")]:
            c = xy(pose)
            u = rotation(cfg.sheet_yaw)[:2, 1]
            lines.append(
                r"\draw[%s,line width=1.8pt] %s--%s;"
                % (style, coord(c - u * 1.5), coord(c + u * 1.5))
            )
        named = "RWPST" if code == "F" else "RWP"
        ids = [list(cfg.monitors).index(name) for name in named]
        for point, label, offset in zip(xy(d["probes"][ids]), named, label_offsets, strict=True):
            lines.append(
                r"\draw[black!75,line width=.3pt] %s--%s;" % (coord(point), coord(point + offset))
            )
            lines.append(
                r"\filldraw[draw=white,fill=black,line width=.4pt] %s circle (.73mm);"
                % coord(point)
            )
            node(
                lines,
                *(point + offset),
                label,
                "font=\\sffamily\\footnotesize\\bfseries,fill=white,inner sep=.18mm",
            )
        lines.append(r"\end{scope}\draw[thinrule] %s rectangle %s;" % (a, b))
    for x, y, style, what in [
        (1, 24, "RInative,line width=.9pt", "Service robot"),
        (40.7, 24, "RIgreen,dashed,line width=.8pt", "Survey robot"),
        (1, 17.4, "RIsource,line width=2pt", "Surface deposit"),
        (
            40.7,
            17.4,
            r"RIsource!75!black,line width=1.05pt,-{Stealth[length=1.6mm]}",
            "Raised screen",
        ),
    ]:
        lines.append(r"\draw[%s] %s--%s;" % (style, coord((x, y)), coord((x + 6, y))))
        node(lines, x + 7.7, y, what, "anchor=west")
    for x, name, desc in [(2, "R", "Work"), (24, "W", "Collection"), (55, "P", "Monitor")]:
        node(lines, x, 9.5, r"\textbf{%s}  %s" % (name, desc), "anchor=west")
    node(lines, 2, 3.5, r"\textbf{S}  Equipment room", "anchor=west")
    node(lines, 40.7, 3.5, r"\textbf{T}  Storage room", "anchor=west")
    lines += [r"\draw[|-|,line width=.65pt] (133,15)--(146.25,15);"]
    node(lines, 148, 15, "5 m", "anchor=west")
    node(lines, 133, 8.7, "Common scale", "anchor=west")
    lines.append(r"\draw[-{Stealth[length=1.6mm]},line width=.54pt] (171,8)--(180,8);")
    lines.append(r"\draw[-{Stealth[length=1.6mm]},line width=.54pt] (171,8)--(171,17);")
    node(lines, 182.3, 8, "$x$")
    node(lines, 171, 19.2, "$y$")
    panel(
        out,
        "facilities.tex",
        lines,
        r"First baseline runs. In A the robot carries the screen from room 4 through 3 and 2 to 1. "
        r"Black and gray bars mark target and pickup. "
        r"Dotted lines join the first bay to P." + (r" A cross marks a stop." if stopped else ""),
        "facilities",
    )


def dot(lines, x, y, color, hollow=False):
    if hollow:
        lines.append(
            r"\draw[draw=%s,fill=white,line width=.62pt] %s rectangle %s;"
            % (color, coord((x - 0.74, y - 0.74)), coord((x + 0.74, y + 0.74)))
        )
    else:
        lines.append(r"\fill[%s] %s circle (.82mm);" % (color, coord((x, y))))


def remote_changes(folder, comparison):
    data = pd.read_csv(folder / "changes.csv")
    return data.loc[
        (data.site == "F") & (data.seed == SEEDS["F"][0]) & (data.comparison == comparison)
    ].set_index(["branch", "probe"])


def wipe(folder, out):
    frame = remote_changes(folder, "wipe")
    work = frame.loc[[(branch, p) for branch in ("nominal", "contact") for p in ("R-", "R", "R+")]]
    lines = []
    colors = ["FFF2CF", "FEE2A0", "FDC672", "F99C48", "EB7031", "C74A23", "932D27", "601F2D"]
    levels = np.array([0, 5, 10, 20, 30, 45, 65, 85, 105])
    for j, col in enumerate(colors):
        lines.append(r"\definecolor{activity%02d}{HTML}{%s}" % (j, col))
    for k, (name, label, i) in enumerate(
        [
            ("nominal", "Initial deposit", 0),
            ("nominal", "Baseline", 2),
            ("contact", "Offset wipe", 2),
        ]
    ):
        d = trial(folder, "F", name)
        # Cells are pairs of triangles. Find physical centers from the
        # extrema of the four corners (the display overlap preserves them).
        source = d["triangles"].reshape(-1, 6, 3)
        centers = (source.min(1) + source.max(1))[:, 1:3] / 2
        cell = np.rint((centers - [0.44, 0.87]) / [0.015, 0.020] - 0.5).astype(int)
        amount = d["residual"][i].reshape(-1, 2).sum(1) / 1000
        bins = np.searchsorted(levels, amount, side="right") - 1
        if min(bins) < 0 or max(bins) >= len(colors):
            raise ValueError("activity outside the stated scale")
        left = k * 40.2 + 0.3
        node(lines, left + 18.45, 45.9, label, "title")
        node(lines, left + 18.45, 41.3, f"{amount.sum() / 1000:.2f} MBq")
        lines.append(r"\begin{scope}[shift={%s},x=.76875mm,y=1.025mm]" % coord([left, 10.3]))
        lines.append(r"\fill[black!3] (0,0) rectangle (48,28);")
        for b in np.unique(bins):
            rect = " ".join(f"({x},{y}) rectangle ({x + 1},{y + 1})" for x, y in cell[bins == b])
            lines.append(r"\fill[activity%02d] %s;" % (b, rect))
        lines.append(r"\draw[thinrule] (0,0) rectangle (48,28);\end{scope}")
    node(lines, 0.2, 4.6, "Activity (kBq/cell)", "anchor=west")
    for j in range(len(colors)):
        lines.append(
            r"\fill[activity%02d] (%.2f,4.8) rectangle ++(9.95,2.5);" % (j, 33.5 + 9.95 * j)
        )
    for i, num in enumerate(levels):
        node(lines, 33.5 + 9.95 * i, 2.1, str(num))
    lines.append(r"\draw[thinrule] (119,0)--(119,48);")
    node(lines, 152.6, 45.9, r"Work-area rate changes", "title")
    node(lines, 152.6, 41.3, r"First delivery $-$ initial (cps)")
    for x, txt, col in [(129, "Baseline", "RInative"), (157, "Offset wipe", "RIsource")]:
        lines.append(r"\draw[%s,line width=1.15pt] (%.2f,36.5)--++(4.2,0);" % (col, x))
        node(lines, x + 5.2, 36.5, txt, "anchor=west")

    low = min(work.live.min(), (work.geant4 - work.halfwidth).min())
    high = max(work.live.max(), (work.geant4 + work.halfwidth).max())
    step = next(t for t in (25, 50, 75, 100, 150) if (high - low) <= 4.5 * t)
    ticks = np.arange(np.floor(low / step), np.ceil(high / step) + 1) * step

    def xaxis(v):
        return 132.5 + (v - ticks[0]) * 48.0 / (ticks[-1] - ticks[0])

    for v in ticks:
        x = xaxis(v)
        lines.append(r"\draw[thinrule] (%.3f,9.6)--(%.3f,32.8);" % (x, x))
        node(lines, x, 7.0, "$%d$" % v)
    for j, (probe, txt) in enumerate([("R-", "R$-$"), ("R", "R"), ("R+", "R$+$")]):
        y = 29.3 - 8 * j
        node(lines, 127.4, y, txt, "anchor=east")
        lines.append(r"\draw[black!12] (128,%.3f)--(184.5,%.3f);" % (y, y))
        for branch, col in [("nominal", "RInative"), ("contact", "RIsource")]:
            row = frame.loc[branch, probe]
            dot(lines, xaxis(row.live), y + 1.15, col)
            dot(lines, xaxis(row.geant4), y - 1.15, col, True)
            lines.append(
                r"\draw[%s,line width=.48pt] %s--%s;"
                % (
                    col,
                    coord([xaxis(row.geant4 - row.halfwidth), y - 1.15]),
                    coord([xaxis(row.geant4 + row.halfwidth), y - 1.15]),
                )
            )
    for x, name, hollow in [(129, "RadInterAct", False), (158, "Geant4", True)]:
        dot(lines, x, 1.7, "RIreference", hollow)
        node(lines, x + 1.7, 1.7, name, "anchor=west")
    panel(
        out,
        "wipe-response.tex",
        lines,
        r"First wipe and delivery in A-remote. Each map covers "
        r"$720\times560$~\captionMm{} and sums the two triangles per active cell. "
        r"The wrist target moves 6~\captionMm{} away from the wall for two lanes. "
        r"Right, changes at R and probes "
        r"0.30~\captionM{} to either side. Geant4 pointwise 95\% half-widths are at most "
        + f"{np.ceil(work.halfwidth.max() * 10) / 10:.1f}"
        + r"~\captionCps{}. Symbols are offset vertically.",
        "wipe",
    )


def thickness(d, probe):
    """Central-ray chord lengths only. Finite spheres and scatter enter the plotted rates."""
    info = json.loads(d["info"].item())
    slot = info["paths"].index("/World/CartridgeA/StoredActivity")
    src = d["sources"][3, d["sizes"][3, :slot].sum(), :3]
    vec = d["probes"][probe] - src
    distances = {"steel": 0.0, "lead": 0.0}
    for row in d["geometry"][3].splitlines():
        key, *values = row.split()
        if key not in ("oriented_steel", "oriented_lead", "trimmed_steel"):
            continue
        item = np.array(values[:15], float)
        c, h, axes = item[:3], item[3:6], item[6:15].reshape(3, 3)
        if np.linalg.norm(c - d["plate"][3, :3]) > 1.1:
            continue
        o = axes @ (src - c)
        v = axes @ vec
        if np.any((abs(v) < 1.0e-12) & (abs(o) > h)):
            continue
        valid = abs(v) > 1.0e-12
        interval = (np.array([-h, h]) - o)[:, valid] / v[valid]
        length = max(0.0, min(1.0, interval.max(0).min()) - max(0.0, interval.min(0).max()))
        distances[key.split("_")[1]] += length * np.linalg.norm(vec) * 1000
    return distances


def shield(folder, out):
    frame = remote_changes(folder, "screen")
    lines = []
    a = trial(folder, "F")
    b = trial(folder, "F", "release")
    note = (thickness(a, 7), thickness(b, 7))
    print("central ray screen paths, mm", note)
    node(lines, 38, 55.5, "Receiver to probe paths", "title")
    # Overhead view. Draw from the case in +x (left of this drawing)
    # to the fan of probes at smaller x, with y increasing upwards.
    slot = json.loads(a["info"].item())["paths"].index("/World/CartridgeA/StoredActivity")
    w = a["sources"][3, a["sizes"][3, :slot].sum(), :3]

    def xy(p):
        return np.array([6.0, 35.0]) + (p[:2] - w[:2]) * [-20, 20]

    c = xy(w)
    for q in a["probes"][5:10]:
        pt = xy(q)
        lines.append(r"\draw[black!48,line width=.46pt] %s--%s;" % (coord(c), coord(pt)))
        dot(lines, *pt, "RIreference", False)
    node(lines, 17.8, 43.3, "Receiver")
    lines.append(r"\draw[black!65] (13.4,41.4)--(6.2,36.3);")
    dot(lines, *c, "RIsource")
    node(lines, 38.5, 49.8, "Top view")
    for gap, d, col in [(-0.45, a, "RInative"), (0.45, b, "RIsource")]:
        # Offset line widths in the drawing only to show the two overlapping plates.
        z = xy(d["plate"][3]) + [gap, 0]
        lines.append(r"\draw[%s,line width=1.2pt] %s--++(0,8.8) ;" % (col, coord(z - [0, 4.4])))
        lines.append(r"\draw[%s,line width=1pt] %s--++(5.6,0);" % (col, coord(z)))
    node(lines, 57, 46.7, "Five probes")
    lines.append(r"\draw[-{Stealth[length=1.4mm]},black!70] (62,46.4)--(67.8,46.4);")
    node(lines, 39, 21.0, "Side view on center ray")
    # Map world height to drawing units, including the measured emitting point.
    h = float(w[2])
    q = a["probes"][7]
    sy, ey = 2.5 + 16 * h, 2.5 + 16 * q[2]
    lines += [
        r"\draw[black!45] (3,2.5)--(73,2.5);",
        rf"\draw[black!62] (6,{sy:.3f})--(68.9,{ey:.3f});",
        r"\draw[RInative,line width=1.1pt] (43,5.7)--(43,16.9);",
        r"\draw[RInative,line width=1.1pt] (43,11.94)--(48.6,11.94);",
        r"\draw[black!65] (48.4,11.5)--(53.8,7.1);",
    ]
    dot(lines, 6, sy, "RIsource")
    dot(lines, 68.9, ey, "RIreference")
    node(lines, 61.0, 5.9, "Handle")
    node(lines, 23.1, 14.7, "Lead sheet")
    lines.append(r"\draw[black!65] (32,14.7)--(42.5,14.7);")
    lines.append(r"\draw[thinrule] (77,1)--(77,58);")
    node(lines, 132.5, 55.5, r"Rate change on placing the screen (cps)", "title")

    def xaxis(t):
        return 138.7 + 0.128 * t

    unit = 16.0

    def yaxis(v):
        return 42.4 + v * unit

    for value in (0, -0.5, -1, -1.5, -2):
        y = yaxis(value)
        lines.append(r"\draw[thinrule] (92.0,%.3f)--(185.0,%.3f);" % (y, y))
        node(lines, 90.4, y, "$%g$" % value, "anchor=east")
    for ix, (branch, col, title) in enumerate(
        [("nominal", "RInative", "Baseline"), ("release", "RIsource", "Wrist offset")]
    ):
        xx = 88 + ix * 50
        dot(lines, xx, 49.7, col)
        dot(lines, xx + 4, 49.7, col, True)
        node(lines, xx + 6, 49.7, title, "anchor=west")
        trace = []
        for v, name in zip(
            [-330, -220, 0, 220, 330],
            ["outside-", "edge-", "inside", "edge+", "outside+"],
            strict=True,
        ):
            row = frame.loc[branch, name]
            x = xaxis(v) + (-0.82 if ix == 0 else 0.82)
            y = yaxis(row.geant4)
            trace.append((x, yaxis(row.live)))
            e = row.halfwidth * unit
            dot(lines, x + 0.63, y, col, True)
            lines.append(
                r"\draw[%s,line width=.52pt] %s--%s (%.3f,%.3f)--++(1.6,0) (%.3f,%.3f)--++(1.6,0);"
                % (
                    col,
                    coord([x + 0.63, y - e]),
                    coord([x + 0.63, y + e]),
                    x - 0.17,
                    y + e,
                    x - 0.17,
                    y - e,
                )
            )
            dot(lines, x - 0.60, yaxis(row.live), col, False)
            if ix == 0:
                node(lines, xaxis(v), 7.4, "$%d$" % v)
        lines.append(r"\draw[%s,thin] %s;" % (col, segments([(x - 0.6, y) for x, y in trace])))
    node(lines, 138.0, 2, "Lateral position at the planned screen (mm)")
    panel(
        out,
        "screen-response.tex",
        lines,
        r"A-remote at fixed recovered activity. We moved the wrist target 95 mm along $y$. "
        r"Left, plan and baseline elevation of the screen (schematic). "
        r"Right, placement minus first delivery. Dots show RadInterAct, squares Geant4 "
        r"with pointwise 95\% intervals. Markers are offset horizontally.",
        "screen",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--figure", choices=["fixtures", "wipe", "screen", "all"], default="all")
    args = p.parse_args()
    for kind, draw in (("fixtures", facilities), ("wipe", wipe), ("screen", shield)):
        if args.figure in ("all", kind):
            draw(args.folder, args.output)
