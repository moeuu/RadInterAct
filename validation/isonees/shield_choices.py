"""Shield rules selected from six common 20 s counts after the first wipe.

The selector sees only counts, unit responses and candidate poses. The
separate physical branch runner has no access to private residual weights.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from intervention_layouts import P, R, W, probes, receiver
from intervention_summary import gross, read
from intervention_transport import HERE, native, save, scene
from shield_drive import TARGETS

from radcounter.core.estimation.dead_time import (
    DeadTimePoissonEstimator,
    DeadTimePoissonInverseProblem,
)

RULES = ("parked", "always_store", "activity", "counts", "contribution", "reduction")
CANDIDATES = ("store", "close", "wall")
# Protected probe is moved transversely in the south and north setups.
CONDITIONS = {
    "standard": ("nominal", 0.0),
    "weak": ("low_efficiency", 0.0),
    "south": ("nominal", -0.42),
    "north": ("low_efficiency", 0.42),
    "unlisted": ("hidden_source", 0.0),
}


def fixture(name):
    scenario, lateral = CONDITIONS[name]
    a = read(HERE / "placement_states.npz")
    j = a["key"].tolist().index(f"scatter_fit/{scenario}-count_feedback-00317")
    weights = a["final"][j]
    xyz = probes("rooms")[:6].copy()
    xyz[P, 1] = lateral
    # Three-material room plus the archived unlisted emitter, if present.
    return xyz, weights, a["extra"][j]


def change_pose(sim, pose):
    from pxr import Gf

    prim = sim.stage.GetPrimAtPath("/World/LeadShield")
    prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*pose[:3]))
    prim.GetAttribute("xformOp:orient").Set(Gf.Quatd(pose[3], Gf.Vec3d(*pose[4:])))
    sim.transport.synchronize_transforms()


def templates_and_truth(sim, wall, drum, xyz, residual, extra):
    def k(points, seed):
        return native(sim, xyz, points, seed, 32768, 2)[:, :, 1]

    # The controller knows the support but not the true per-face activities.
    template = np.c_[k(wall.positions_m, 249003).mean(0), k(receiver("rooms")[None], 248341)[0]]
    if residual is None:
        return template, None
    evaluated = residual @ k(wall.positions_m, 517302)
    evaluated += (20e6 - residual.sum()) * k(receiver("rooms")[None], 517307)[0]
    evaluated += 50e6 * k(drum.positions_m, 517311)[0]
    if extra[3]:
        evaluated += extra[3] * k(extra[None, :3], 517321)[0]
    return template, gross(evaluated)


def choose(counts, templates, duration=20.0):
    public = templates["park"]
    problem = DeadTimePoissonInverseProblem(
        counts, public, np.full(6, 2.0), np.full(6, duration), np.full(6, 1e-6)
    )
    estimate = DeadTimePoissonEstimator().fit_coefficients(problem)
    expected = {k: float(gross(m[P] @ estimate)) for k, m in templates.items()}

    def focus(values):
        return "wall" if values[0] > values[1] else "store"

    choices = dict(
        parked="park",
        always_store="store",
        activity=focus(estimate),
        counts=focus(counts[[R, W]]),
        contribution=focus(public[P] * estimate),
        reduction=min(CANDIDATES, key=expected.get),
    )
    return estimate, expected, choices


def plan(directory, foil=False):
    directory.mkdir(parents=True, exist_ok=True)
    out = directory / "policy"
    out.mkdir(exist_ok=True)
    commands = []
    with TemporaryDirectory() as tmp, scene("rooms", Path(tmp)) as (sim, wall, drum):
        if foil:
            from shield_outcomes import hardware

            sim = hardware(sim, "foil")
        for i, name in enumerate(CONDITIONS):
            xyz, remaining, extra = fixture(name)
            templates = {}
            for candidate in ("park", *CANDIDATES):
                change_pose(sim, np.r_[TARGETS[candidate], 1.0, 0.0, 0.0, 0.0])
                basis, truth = templates_and_truth(
                    sim, wall, drum, xyz, remaining if candidate == "park" else None, extra
                )
                templates[candidate] = basis
                if candidate == "park":
                    counts = np.random.default_rng(4171021 + i).poisson(20 * truth)
                    baseline = truth
            estimate, expected, choices = choose(counts, templates)
            print(name, counts, estimate / 1e6, choices, expected, flush=True)
            for rule, goal in choices.items():
                commands.append(dict(case=name, rule=rule, goal=goal, seed=4172021 + i))
            save(
                out / f"before_{name}.npz",
                xyz=xyz,
                counts=counts,
                estimate=estimate,
                baseline=baseline,
                expected=[expected[k] for k in templates],
                keys=list(templates),
                unit=np.stack(list(templates.values())),
            )
    tab = pd.DataFrame(commands)
    tab.to_csv(directory / "shield_commands.csv", index=False)


def public_cmd(directory, name, rule):
    # Check the same ordered public data and decision. No true strengths here.
    r = read(directory / "policy" / f"before_{name}.npz")
    estimate, expect, choices = choose(r["counts"], dict(zip(r["keys"], r["unit"], strict=True)))
    np.testing.assert_allclose(estimate, r["estimate"])
    return choices[rule], expect


def resample(directory):
    """Keep the achieved state and six probe poses fixed, redraw only counts."""
    rows = []
    for i, case in enumerate(CONDITIONS):
        r = read(directory / "policy" / f"before_{case}.npz")
        unit = dict(zip(r["keys"], r["unit"], strict=True))
        for seconds in (1, 5, 10, 20, 60, 120):
            seed = 8122021 + 1000 * i + seconds
            draws = np.random.default_rng(seed).poisson(seconds * r["baseline"], (1000, 6))
            decisions = []
            for sample in draws:
                try:
                    _, _, action = choose(sample, unit, seconds)
                except RuntimeError as e:
                    if "Poisson template fit did not converge" not in str(e):
                        raise
                    continue
                decisions.append(action)
            fail = len(draws) - len(decisions)
            row = dict(
                case=case,
                seconds=seconds,
                seed=seed,
                draws=len(draws),
                fit_failed=fail,
                activity_vs_counts=sum(d["activity"] != d["counts"] for d in decisions),
                contribution_vs_fixed=sum(
                    d["contribution"] != d["always_store"] for d in decisions
                ),
            )
            for key in RULES[2:]:
                for goal in CANDIDATES:
                    row[f"{key}_{goal}"] = sum(d[key] == goal for d in decisions)
            rows.append(row)
    pd.DataFrame(rows).to_csv(directory / "choice_noise.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument(
        "--foil", action="store_true", help="Build new templates for the mass-matched 0.4 mm panel"
    )
    p.add_argument(
        "--resample",
        action="store_true",
        help="Redraw the six observations from the stored pre-placement model",
    )
    args = p.parse_args()
    if args.resample:
        resample(args.directory)
    else:
        plan(args.directory, args.foil)
