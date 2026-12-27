"""Index a filmed multisite mission by the events of that same execution."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

FPS = 30


def timestamp(i):
    seconds, ms = divmod(round(i * 1000 / FPS), 1000)
    return f"00:{seconds // 60:02d}:{seconds % 60:02d}.{ms:03d}"


def prepare(trial, recording):
    with np.load(trial) as d, np.load(recording / "motion.npz") as movie:
        info = json.loads(d["info"].item())
        key = f"{info['layout']['code']}_{info['seed']}_{info['branch']}"
        if movie["label"].item() != key:
            raise ValueError("recording and mission differ")
        ticks = movie["frames"]
        if not (np.all(np.diff(ticks)[:-1] == 2) and ticks[0] == 0):
            raise ValueError("missing physics samples")
        index = np.searchsorted(ticks, d["stamp"] - movie["first_tick"])
        np.testing.assert_allclose(
            movie["surface"][np.searchsorted(movie["ticks"], ticks[index], side="right") - 1],
            d["residual"],
            atol=1e-5,
            rtol=0,
        )
        weights = movie["inventory"][index] / 1e6
        np.testing.assert_allclose(weights.sum(1), 20, atol=1e-9, rtol=0)
        roots = movie["paths"].tolist()
        plate = movie["track"][:, roots.index("/World/LeadShield"), 3, :3]
        np.testing.assert_allclose(plate[index], d["plate"][:, :3], atol=1e-5, rtol=0)
        events = {}
        for tick, name in json.loads(movie["events"].item()):
            events.setdefault(name, []).append(int(np.searchsorted(ticks, tick)))
    with (recording / "surveys.csv").open("w", newline="") as f:
        rows = csv.writer(f, lineterminator="\n")
        rows.writerow(
            [
                "stage",
                "window_s",
                "wall_MBq",
                "pad_MBq",
                "case_MBq",
                "R_cps",
                "W_cps",
                "P_cps",
                "R_counts",
                "W_counts",
                "P_counts",
            ]
        )
        for w, a in zip(info["windows"], weights, strict=True):
            rows.writerow(
                [
                    w["stage"],
                    20,
                    *np.round([a[0], sum(a[1:3]), sum(a[3:])], 6),
                    *np.round(np.array(w["expected"][1:4]) / 20, 6),
                    *w["counts"][1:4],
                ]
            )

    samples, chapters = [], []

    def segment(a, b, stride, title):
        a = max(0, int(a), samples[-1] + 1 if samples else 0)
        b = min(len(ticks), int(b))
        if a >= b:
            return
        if title:
            chapters.append((len(samples), title))
        samples.extend(range(a, b, stride))

    def bay(i):
        end = events["release"][i]
        segment(
            events["open"][i], end - 25, 2, "The lid slides open and the arm lowers the cartridge."
        )
        segment(end - 25, end + 45, 1, "The gripper releases the cartridge. It drops into the bay.")
        segment(
            end + 45, events["deposit"][i], 2, "The cartridge rests on the floor. The lid closes."
        )

    if info["layout"]["code"] == "F":
        at = events["initial"][0]
        segment(at - 215, at + 100, 5, "The survey robot reaches the monitoring station in room 3.")
    else:
        segment(8, min(320, events["initial"][0]), 5, "The survey robot approaches the work area.")
    w = events["wipe"][0]
    segment(w - 385, w, 5, "The service robot approaches the deposit.")
    segment(w + 90, events["held"][0] - 12, 10, "The pad wipes the contaminated surface.")
    segment(events["held"][0], events["held"][0] + 175, 5, "The first load remains on the pad.")
    opening = events["open"][0]
    segment(opening - 655, opening - 220, 5, "The arm carries the load to the case.")
    bay(0)
    raised = np.flatnonzero(plate[:, 2] > 0.12)
    lift, lower = raised[0], raised[-1]
    segment(lift - 175, lift + 65, 3, "Both fingers engage the handle. The arm lifts the screen.")
    if "loaded" in events:
        for j, turn in enumerate(events["loaded"][:-1]):
            segment(turn - 375, turn + 80, 5, "The robot turns with the screen raised.")
            if j < 3:
                segment(
                    turn + 375, turn + 1150, 10, "The robot carries the screen through the doorway."
                )
    else:
        segment(lift + 65, lower - 60, 5, "The robot transports the screen.")
    segment(lower - 60, events["place"][0], 3, "The screen settles after release.")
    segment(
        events["align"][0], events["latch"][0] - 30, 2, "The arm approaches the spare cartridge."
    )
    segment(
        events["latch"][0] - 30,
        events["ready"][0] + 8,
        1,
        "The gripper couples to the clean cartridge and lifts it.",
    )
    if len(events["wipe"]) > 1:
        segment(
            events["wipe"][1] + 75,
            events["withdraw"][1] - 15,
            11,
            "A second wipe acts on the remaining deposit.",
        )
    if info["outcome"] == "complete":
        bay(1)
        segment(
            events["final"][0],
            events["final"][0] + 180,
            5,
            "The two cartridges emit from separate bays.",
        )
    else:
        stop = events["stopped"][0]
        segment(stop - 300, stop + 75, 3, "The robot stops. The survey uses the state at the stop.")
    np.savetxt(recording / "selection.txt", samples, fmt="%d")
    with (recording / "captions.vtt").open("w") as f:
        print("WEBVTT", file=f)
        for (a, caption), b in zip(
            chapters, [i for i, _ in chapters[1:]] + [len(samples)], strict=True
        ):
            print(f"\n{timestamp(a)} --> {timestamp(b)}\n{caption}", file=f)
    print(key, info["outcome"], len(samples), round(len(samples) / FPS, 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("recording", type=Path)
    args = parser.parse_args()
    prepare(args.trial, args.recording)
