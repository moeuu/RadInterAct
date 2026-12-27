"""Re-express archived controls and the observed-count example as before/after changes.

This is a reduction of existing measurements and responses. No physics steps
or new transport samples are generated. Keep legacy equipment and source-only
rates out of the matched-site table.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from intervention_layouts import edge_probes
from paired_countermeasures import WALL
from verify_readings import halfwidth, inventory, match, rates, read, write

HERE = Path(__file__).resolve().parent


def report(name, region, select, before, after, direct0, direct1, ref0, ref1, batches, **controls):
    reference = ref1 - ref0
    full = after - before
    direct = direct1 - direct0
    gain = direct * (before / direct0)
    signal = reference[:, select]
    hw = halfwidth(batches[:, :, select])

    def cost(v, target):
        return abs(v - target)[:, :, select].mean((1, 2))

    row = dict(
        task=name,
        region=region,
        actions=len(reference),
        probes=len(select),
        streams=len(full),
        reference_batches=len(batches),
        mean_magnitude=abs(signal).mean(),
        median_half95=np.median(hw),
        pre_mae=np.median(cost(before, ref0)),
        post_mae=np.median(cost(after, ref1)),
        full_below_gain=int((cost(full, reference) < cost(gain, reference)).sum()),
    )
    for key, values in dict(
        full=full, direct=direct, gain=gain, total=None, halves=None, frozen=None, receiver=None
    ).items():
        if values is None:
            values = controls.get(key)
        if values is None:
            row.update({key + "_q25": None, key + "_mae": None, key + "_q75": None})
        else:
            row.update(
                zip(
                    [key + "_q25", key + "_mae", key + "_q75"],
                    np.quantile(cost(values, reference), [0.25, 0.5, 0.75]),
                    strict=True,
                )
            )
    return row


def sheets():
    f = HERE / "verification"
    a, ge, na, steps = (
        read(f / (s + ".npz")) for s in ("analytic", "geant4", "radinteract", "rates")
    )
    ini = a["initial"]
    post = np.stack(
        [
            inventory(ini, a[f"{side}_{seed}"][2])
            for seed in a["seeds"]
            for side in ("left", "right")
        ]
    )
    pre = inventory(ini, ini)[None]
    np.testing.assert_array_equal(ge["xyz"], na["xyz"])
    np.testing.assert_array_equal(a["sites"], ge["sites"][:-2])
    np.testing.assert_array_equal(ge["sites"], na["sites"])
    uniform = np.stack([match(ini, ini, w[-2]) for w in post])
    zones = a["sites"][:, 1] < 0.8
    halves = []
    for w in post:
        residual = ini.copy()
        for mask in (zones, ~zones):
            residual[mask] *= w[:-2][mask].sum() / ini[mask].sum()
        halves.append(inventory(ini, residual))
    before = rates(pre, na["full"])
    gd = ge["conditional"]
    np.testing.assert_allclose(steps["robot_g4"], rates(post, gd))
    for region, select in WALL.items():
        yield report(
            "wipe",
            region,
            select,
            before,
            steps["robot_step"],
            rates(pre, na["direct"])[None],
            steps["robot_direct"],
            rates(pre, gd.mean(0)),
            rates(post, gd.mean(0)),
            rates(post, gd) - rates(pre, gd),
            total=rates(uniform, na["full"]) - before,
            halves=rates(np.stack(halves), na["full"]) - before,
        )


def shields():
    st = read(HERE / "placement_states.npz")
    folder = HERE / "intervention/basis"
    parked = read(folder / "parked.npz")
    np.testing.assert_array_equal(parked["xyz"], edge_probes())
    np.testing.assert_array_equal(parked["native_budget"], [4096] + [32768] * 6)
    observations = []
    for seed in (317, 421, 557):
        for variant, prefix in (("nominal", "nominal"), ("shield_offset", "offset")):
            index = st["key"].tolist().index(f"scatter_fit/{variant}-count_feedback-{seed:05d}")
            placed = read(folder / f"{prefix}{seed}.npz")
            np.testing.assert_array_equal(st["pose"][index], placed["pose"])
            np.testing.assert_allclose(st["first_pose"][index], parked["pose"], atol=1e-6)
            for key in ("initial", "site_xyz", "xyz", "native_seeds", "per_site"):
                np.testing.assert_array_equal(parked[key], placed[key])
            w = inventory(parked["initial"], st["final"][index])
            if prefix == "nominal":
                paired = w
            else:
                np.testing.assert_array_equal(w, paired)
            g0, g1 = [d["reference"][..., :3].sum(-1) for d in (parked, placed)]
            u, v = [d["native"][1:] for d in (parked, placed)]
            receiver = u[..., 1].copy()
            receiver[:, -2] = v[:, -2, :, 1]
            baseline = rates(w, u[..., 1])
            observations.append(
                dict(
                    before=baseline,
                    after=rates(w, v[..., 1]),
                    direct0=rates(w, u[..., 0]),
                    direct1=rates(w, v[..., 0]),
                    ref0=rates(w, g0.mean(0)),
                    ref1=rates(w, g1.mean(0)),
                    batches=rates(w, g1) - rates(w, g0),
                    frozen=rates(w, v[..., 0] + u[..., 1] - u[..., 0]) - baseline,
                    receiver=rates(w, receiver) - baseline,
                )
            )
    stack = {k: np.stack([item[k] for item in observations], axis=-2) for k in observations[0]}
    return report("screen", "edge", np.arange(8, 16), **stack)


def controls(name):
    with (HERE / name).open() as f:
        rows = [row for row in csv.DictReader(f) if row["control"] == "direct_fit"]
    assert len(rows) == 12
    return {row["case"]: row for row in rows}


def archived():
    mid, last = controls("placement_effect.csv"), controls("policy_outcomes.csv")
    for x in json.loads((HERE / "live_scatter_fit.json").read_text()):
        key = x["case"]
        if not x["success"] or [d["action"] for d in x["decisions"]] != [
            "decontaminate",
            "place_shield",
            "decontaminate",
        ]:
            raise ValueError("unexpected sequence")
        target = x["decisions"][1]["nominal_position_m"]
        rates_ = np.asarray(x["source_cps"])
        for name, index in [("R", 4), ("W", 2), ("P", 0)]:
            final, after, moved = (
                float(record[f"scatter_{metric}_{name}_cps"])
                for record, metric in [(last[key], "full"), (mid[key], "full"), (mid[key], "move")]
            )
            g = np.array([0.0, after - moved, after, final])
            r = rates_[:, index]
            for step, a, b in [
                ("wipe", 0, 1),
                ("screen", 1, 2),
                ("after_screen", 0, 2),
                ("second", 2, 3),
                ("net", 0, 3),
            ]:
                yield dict(
                    case=key,
                    probe=name,
                    comparison=step,
                    target="collection" if target[0] < 0 else "work",
                    live=r[b] - r[a],
                    geant4=g[b] - g[a],
                    error=r[b] - r[a] - (g[b] - g[a]),
                )


if __name__ == "__main__":
    folder = HERE / "multisite"
    write(folder / "archived_controls.csv", [*sheets(), shields()])
    write(folder / "archived_changes.csv", list(archived()))
