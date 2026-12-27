"""Build the figure from one mission, its optical replay and its measured-rate sections."""

import json
import subprocess
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from four_room_fields import NLEFT, grid
from multisite_layout import PHASES
from multisite_state import rooms
from survey_figure import FFMPEG, PALETTE, png


def frames(recording, movie, out):
    """Use recorded physics ticks even where the public video compresses travel."""
    selected = np.loadtxt(recording / "selection.txt", dtype=int)
    with np.load(recording / "motion.npz") as r:
        events = {}
        for k, name in json.loads(r["events"].item()):
            events.setdefault(name, []).append(k)
        tick = r["frames"][selected]
        names = r["paths"].tolist()
        transforms = r["track"][selected]

        def xy(path):
            return transforms[:, names.index("/World/" + path), 3, :2]

        survey = xy("MeasurementRobot/chassis_link")
        robot = xy("CountermeasureRobot/base_link")
        plate = transforms[:, names.index("/World/LeadShield"), 3, :3]
    shots = [
        (tick[41], survey, 3, "Survey"),
        (events["wipe"][0] + 940, robot, 2, "First wipe"),
        (events["release"][0] + 40, robot, 1, "Storage"),
        (tick[np.flatnonzero(plate[:, 2] > 0.18)[0]] + 100, robot, 4, "Carry"),
        (events["place"][0] - 318, robot, 1, "Placement"),
        (events["wipe"][1] + 860, robot, 2, "Second wipe"),
    ]
    command = FFMPEG.copy()
    chain = []
    for i, (target, position, room, title) in enumerate(shots):
        at = int(np.argmin(abs(tick - target)))
        if int(rooms(position[at])) != room or (i == 3 and plate[at, 2] < 0.12):
            raise ValueError(f"wrong room or load at {title}")
        print(title, room, int(tick[at]), round(tick[at] / 60, 2), at)
        command += ["-threads", "2", "-ss", str(at / 30), "-i", str(movie)]
        left = (284, 284, 284, 554, 86, 284)[i]
        chain.append(f"[{i}:v]crop=1350:1080:{left}:0,scale=600:480:flags=lanczos,setsar=1[a{i}]")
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


def generate(record, recording, movie, sections, out):
    out.mkdir(parents=True, exist_ok=True)
    with (
        np.load(record) as rec,
        np.load(recording / "motion.npz") as motion,
        np.load(sections) as maps,
    ):
        meta = json.loads(rec["info"].item())
        if str(motion["label"]) != record.stem or meta["outcome"] != "complete":
            raise ValueError("unexpected A-remote sequence")
        if maps["phases"].tolist() != list(PHASES):
            raise ValueError("unexpected survey order")
        np.testing.assert_array_equal(maps["stamp"], rec["stamp"])
        np.testing.assert_array_equal(maps["live"], rec["live"])
        print("survey times", (rec["stamp"] - int(motion["first_tick"])) / 60)
        print("survey   R   W   P    P counts")
        for w in meta["windows"]:
            print(w["stage"], *(f"{x / 20:.2f}" for x in w["expected"][1:4]), w["counts"][3])
        frames(recording, movie, out / "four_room_frames.png")
        fields(maps, out)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("record", "recording", "movie", "sections", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    generate(**vars(args))
