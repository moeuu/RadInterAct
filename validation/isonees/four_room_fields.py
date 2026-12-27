"""Recompute vertical sections for the A-remote figure from a recorded run.

Each point is a virtual detector center. The sections pass through P and W
in room 1 and through R in room 2. Reuse unit responses only at identical
material poses and identical emission sites, before applying the detector
dead time. The robot sees neither section nor those extra virtual readings.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from intervention_transport import save
from multisite_layout import HISTORIES, MONITORS, PHASES, WORLD, layout
from multisite_precision import replay_states
from survey_sequence import air_mask

from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

PITCH = 0.08
NLEFT, NRIGHT, HEIGHT = 74, 45, 35
P_LEFT = -1.03
WALL_LEFT = 10.79


def grid():
    r, w, p = layout("F").xyz[:3]
    along = (w - p)[:2]
    width = np.linalg.norm(along)
    left = p[:2] + (P_LEFT + PITCH * (np.arange(NLEFT) + 0.5))[:, None] * along / width
    right = np.column_stack((WALL_LEFT + PITCH * (np.arange(NRIGHT) + 0.5), np.full(NRIGHT, r[1])))
    m = np.empty((HEIGHT, NLEFT + NRIGHT, 3))
    m[:, :, :2] = np.vstack((left, right))
    m[:, :, 2] = PITCH * (np.arange(HEIGHT) + 0.5)[:, None]
    points = np.array(
        [
            [NLEFT + (r[0] - WALL_LEFT) / PITCH, r[2] / PITCH],
            [(width - P_LEFT) / PITCH, w[2] / PITCH],
            [-P_LEFT / PITCH, p[2] / PITCH],
        ]
    )
    return m, points


def read(file):
    with np.load(file, allow_pickle=False) as d:
        data = {
            k: d[k]
            for k in (
                "probes",
                "info",
                "plate",
                "geometry",
                "sources",
                "sizes",
                "stamp",
                "live",
                "lid_travel",
            )
        }
    info = json.loads(data["info"].item())
    if (
        info["layout"]["code"],
        info["seed"],
        info["branch"],
        info["outcome"],
        info["histories"],
    ) != ("F", 6701, "nominal", "complete", HISTORIES):
        raise ValueError("the figure is bound to the first complete nominal A-remote run")
    if tuple(w["stage"] for w in info["windows"]) != PHASES:
        raise ValueError("unexpected surveys")
    return data, info


def sections(file, out, workers):
    d, info = read(file)
    m, marks = grid()
    n = len(d["probes"])
    xyz = m.reshape(-1, 3)
    field = np.full((len(PHASES), len(xyz)), np.nan)
    fixed = np.zeros_like(d["live"])
    # A moving lid and two independent cartridge poses make each snapshot distinct.
    for k in range(len(PHASES)):
        rows = [k]
        sizes = d["sizes"][k].cumsum()[:-1]
        groups = [np.split(d["sources"][j], sizes) for j in rows]
        for _, _, transport, cfg, _ in replay_states(d, [(k, False)]):
            sim = SimpleNamespace(transport=transport, stage=transport._stage)
            free = air_mask(sim, xyz, 0.038)
            parts = []
            for group, activity in enumerate(zip(*groups, strict=True)):
                weights = np.stack([p[:, 3] for p in activity])
                active = np.flatnonzero(weights.sum(1) > 0)
                if not len(active):
                    continue
                origins = activity[active[0]][:, :3]
                for j in active[1:]:
                    np.testing.assert_array_equal(origins, activity[j][:, :3])
                source = MultipleScatterModel(
                    histories=HISTORIES,
                    seed=info["seeds"][group],
                    world_bounds_m=WORLD,
                    workers=workers,
                    paired_aperture=True,
                )
                for point in origins:
                    free &= ((xyz - point) ** 2).sum(1) > source.probe_radius_m**2
                parts.append((source, origins, weights))
            ids = np.flatnonzero(free)
            targets = np.vstack((d["probes"], xyz[ids]))
            values = np.zeros((len(rows), len(targets)))
            for lo in range(0, len(targets), 192):
                chunk = targets[lo : lo + 192]
                for model, origins, weights in parts:
                    _, kernel = model.kernel(
                        transport,
                        origins,
                        chunk,
                        [661.657],
                        [0.851],
                        cfg.detectors["gamma-counter"],
                        cfg.minimum_distance_m,
                    )
                    values[:, lo : lo + len(chunk)] += weights @ kernel.sum(-1)
                if lo % 768 == 0:
                    print("sections", rows, lo, len(targets), flush=True)
            u = values + 2.0
            total = u / (1.0 + 1e-6 * u)
            if not np.isfinite(total).all() or (total < 0).any():
                raise ValueError("invalid rate")
            fixed[rows] = total[:, :n]
            field[np.ix_(rows, ids)] = total[:, n:]
    np.testing.assert_allclose(fixed, d["live"], rtol=1e-7, atol=1e-6)
    save(
        out,
        field=field.reshape(len(PHASES), *m.shape[:2]),
        xyz=m,
        probe_pixels=marks,
        probes=d["probes"],
        live=d["live"],
        replayed=fixed,
        stamp=d["stamp"],
        pitch_m=PITCH,
        phases=PHASES,
        histories=HISTORIES,
        seed=info["seed"],
        monitors=MONITORS[:3],
        seeds=info["seeds"],
        plate=d["plate"],
    )
    print("station check", float(abs(fixed - d["live"]).max()), "cps", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    arg = p.parse_args()
    sections(arg.input, arg.output, arg.workers)
