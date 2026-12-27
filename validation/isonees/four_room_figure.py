"""Extract synchronized GUI frames and measured-rate sections for Fig. 5.

The episode is a filmed repeat of the first A-remote baseline. Only the
camera region of the captured X11 frames is printed. No robot rendering
or interpolation is performed by this script.
"""

import json
import subprocess
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from four_room_fields import NLEFT, grid
from multisite_layout import PHASES
from multisite_state import rooms
from survey_figure import FFMPEG, PALETTE, png

# Seconds from GUI start, expected camera, occupied room, crop (x,y,w,h).
# Exact integer frame numbers follow the simulation clock sampled at 30 Hz.
SHOTS = (
    (32.0, "bay", 3, (215, 12, 960, 768)),
    (101.0, "pad", 2, (238, 0, 960, 768)),
    (233.1, "handoff", 1, (150, 8, 960, 768)),
    (385.0, "rack", 4, (240, 8, 960, 768)),
    (634.0, "place", 1, (165, 22, 960, 768)),
    (760.0, "pad", 2, (246, 0, 960, 768)),
)


def frames(record, movie, out):
    ox, oy = record["rects"][1, :2] - record["rects"][0, :2]
    data = record["camera"]
    command = FFMPEG.copy()
    chain = []
    for index, (sec, view, number, crop) in enumerate(SHOTS):
        frame = round(sec * 30)
        row = data[frame]
        np.testing.assert_equal(row[0] - data[0, 0], 2 * frame)
        xy = row[1:3] if index == 0 else row[4:6]
        if record["views"][frame] != view or int(rooms(xy)) != number or not row[-1]:
            raise ValueError(f"wrong frame for {view}")
        if view == "rack" and row[9] < 0.05:
            raise ValueError("the screen must be raised")
        x, y, w, h = crop
        if x < 0 or y < 0 or x + w > 1408 or y + h > 792 or 4 * w != 5 * h:
            raise ValueError("invalid frame crop")
        command += ["-threads", "2", "-ss", str(frame / 30), "-i", str(movie)]
        chain.append(
            f"[{index}:v]crop={w}:{h}:{ox + x}:{oy + y},"
            f"scale=600:480:flags=lanczos,setsar=1[a{index}]"
        )
    order = "".join(f"[a{n}]" for n in range(6))
    pos = "|".join(f"{624 * n}_0" for n in range(6))
    chain.append(order + f"xstack=inputs=6:layout={pos}:fill=white[out]")
    subprocess.run(
        command
        + [
            "-filter_complex_threads",
            "1",
            "-filter_complex",
            ";".join(chain),
            "-map",
            "[out]",
            "-frames:v",
            "1",
            "-threads",
            "1",
            str(out),
        ],
        check=True,
    )


def colors(rate):
    stops = np.asarray([list(bytes.fromhex(c)) for c in PALETTE])
    levels = np.linspace(np.log10(2), np.log10(2000), len(stops))
    rgb = np.stack([np.interp(np.log10(rate), levels, v) for v in stops.T], axis=-1)
    rgb[np.isnan(rate)] = 209
    return rgb.round().astype(np.uint8)


def fields(data, out):
    coords, markers = grid()
    np.testing.assert_allclose(data["xyz"], coords)
    np.testing.assert_allclose(data["probe_pixels"], markers)
    img = np.full((35, 5 * 121 + 4 * 6, 3), 255, np.uint8)
    for k, values in enumerate(data["field"]):
        piece = colors(values[::-1])
        i = 127 * k
        img[:, i : i + NLEFT] = piece[:, :NLEFT]
        img[:, i + NLEFT + 2 : i + 121] = piece[:, NLEFT:]
    # Preserve the actual bin size in the printed raster.
    png(out / "four_room_fields.png", img.repeat(6, 0).repeat(6, 1))
    scale = colors(np.geomspace(2.0, 2000.0, 960)[None, :])
    png(out / "four_room_key.png", scale.repeat(18, axis=0))


def generate(record, archive, movie, sections, out):
    with np.load(record) as rec, np.load(archive) as orig, np.load(sections) as maps:
        meta = json.loads(rec["info"].item())
        orig_meta = json.loads(orig["info"].item())
        if meta["outcome"] != "complete" or meta["seed"] != 6701 or meta["branch"] != "nominal":
            raise ValueError("unexpected A-remote sequence")
        if maps["phases"].tolist() != list(PHASES) or meta["windows"] != orig_meta["windows"]:
            raise ValueError("GUI and benchmark surveys differ")
        # Reuse a map only if both its material and its emitting states are identical.
        for key in ["stamp", "geometry", "sources", "probes", "plate", "live"]:
            np.testing.assert_array_equal(rec[key], orig[key])
        np.testing.assert_array_equal(maps["stamp"], rec["stamp"])
        np.testing.assert_array_equal(maps["live"], rec["live"])
        print("survey   R   W   P    P counts")
        for w in meta["windows"]:
            print(w["stage"], *(f"{x / 20:.2f}" for x in w["expected"][1:4]), w["counts"][3])
        frames(rec, movie, out / "four_room_frames.png")
        fields(maps, out)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("record", "archive", "movie", "sections", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    generate(**vars(args))
