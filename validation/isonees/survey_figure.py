"""Rebuild the paper's four-frame strip and the quantitative detector maps.

Run from this directory or pass the AI-LaTeX figures directory as an argument.
Video times refer to the 10 fps recording clock. The fields are evaluated
after each action, not estimated from the pixels in the video.
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RECORD = HERE.parents[1] / "artifacts/isonees2027/scattering/fit_scatter"
FIELDS = HERE / "intervention/survey_sequence.npz"
# Playback second, crop origin and dimensions, expected controller phase.
FRAMES = [
    (597, 326, 176, 540, 390, "navigating"),
    (727, 270, 308, 540, 390, "decontaminating"),
    (2095, 194, 234, 648, 468, "releasing"),
    (2678, 270, 308, 540, 390, "complete"),
]
FFMPEG = ["ffmpeg", "-nostdin", "-v", "error", "-y"]
# Sampled viridis palette. The detector map and its key use the same transform.
PALETTE = [
    "440154",
    "482475",
    "414487",
    "355f8d",
    "2a788e",
    "21918c",
    "22a884",
    "44bf70",
    "7ad151",
    "bddf26",
    "fde725",
]
LOG_LIMITS = (-2, 3)


def frames(directory):
    video = RECORD.with_suffix(".mp4")
    run = json.loads(RECORD.with_suffix(".json").read_text())
    if not run["success"] or run["seed"] != 317:
        raise ValueError("expected the completed seed-317 run")
    cmd = FFMPEG.copy()
    graph = []
    for i, (t, x, y, w, h, name) in enumerate(FRAMES):
        (phase,) = [row for row in run["phases"] if row["from_s"] <= t <= row["to_s"]]
        if phase["phase"] != name:
            raise ValueError(f"unexpected phase at {t} s")
        cmd += ["-threads", "2", "-ss", str(t), "-i", str(video)]
        graph.append(f"[{i}:v]crop={w}:{h}:{x}:{y},scale=540:390:flags=lanczos,setsar=1[f{i}]")
    graph.append("[f0][f1][f2][f3]xstack=inputs=4:layout=0_0|564_0|1128_0|1692_0:fill=white[out]")
    subprocess.run(
        cmd
        + [
            "-filter_complex_threads",
            "1",
            "-filter_complex",
            ";".join(graph),
            "-map",
            "[out]",
            "-frames:v",
            "1",
            str(directory / "survey_frames.png"),
        ],
        check=True,
    )


def colors(values):
    table = np.array([list(bytes.fromhex(c)) for c in PALETTE])
    ticks = np.linspace(*LOG_LIMITS, len(table))
    log = np.log10(np.maximum(values, 10.0 ** LOG_LIMITS[0]))
    rgb = np.stack([np.interp(log, ticks, channel) for channel in table.T], axis=-1)
    rgb[np.isnan(values)] = 209  # no room for the 38 mm probe
    return rgb.round().astype("uint8")


def png(path, rgb):
    h, w, _ = rgb.shape
    subprocess.run(
        FFMPEG
        + [
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-i",
            "-",
            "-frames:v",
            "1",
            "-threads",
            "1",
            str(path),
        ],
        input=rgb.tobytes(),
        check=True,
    )


def fields(directory, data=FIELDS):
    with np.load(data, allow_pickle=False) as x:
        rates = x["source_cps"]
        if x["stages"].tolist() != ["initial", "first_wipe", "shield", "second_wipe"]:
            raise ValueError("unexpected survey order")
        if rates.shape != (4, 96, 240) or float(x["pitch_m"]) != 0.05 or x["seed"] != 317:
            raise ValueError("check the sampling grid, seed and label positions")
        np.testing.assert_allclose(
            x["stations_m"][[2, 0, 4]], [[-3.2, 2.4, 0.8], [0, 0, 0.8], [11.1, 1.65, 0.8]]
        )
    # Each 96 x 244 panel contains two distinct, north-up survey windows.
    # Four blank pixels separate the regions and twelve separate stages.
    strip = np.full((96, 1012, 3), 255, dtype="uint8")
    for i, values in enumerate(rates):
        col = 256 * i
        rgb = colors(values[::-1])
        strip[:, col : col + 144] = rgb[:, :144]
        strip[:, col + 148 : col + 244] = rgb[:, 144:]
    png(directory / "survey_fields.png", strip)
    png(directory / "survey_key.png", colors(np.logspace(*LOG_LIMITS, 600)[None, :]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    options = parser.parse_args()
    frames(options.directory)
    fields(options.directory)
