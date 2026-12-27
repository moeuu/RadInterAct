"""Independent paired Geant4 comparison at the protected point.

The two poses of each arm or rolling trial get the same photon launch and
auxiliary streams. Retain the earlier unpaired five-location basis results.
"""

import json
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from count_duration import probabilities
from intervention_layouts import receiver
from intervention_summary import gross, read
from intervention_transport import geometry_text, native, save, scene
from route_checks import score
from scipy.stats import t
from shield_choices import CONDITIONS, change_pose, fixture, public_cmd
from shield_outcomes import DETECTORS, HANDLING, SITES, hardware, inventories

HISTORIES = 262144
SEEDS = 4641317 + np.arange(8) * 101411


def paired(folder, name, binary, workers):
    trial = read(folder / "handling" / (name + ".npz"))
    kind = json.loads(trial["info"].item())["kind"]
    poses = trial["trace"][[0, -1], 4:11]
    probes = DETECTORS[2:3]
    out = folder / "handling" / f"{name}_paired.npz"
    measure_poses(binary, workers, out, kind, poses, probes, "standard")


def measure_poses(binary, workers, out, kind, poses, probes, case):
    strength = inventories()[list(CONDITIONS).index(case)]
    if out.exists():
        stored = read(out)
        np.testing.assert_array_equal(stored["poses"], poses)
        np.testing.assert_array_equal(stored["seeds"], SEEDS)
        np.testing.assert_array_equal(stored["xyz"], probes)
        return
    with TemporaryDirectory() as tmp, scene("rooms", Path(tmp)) as (base, wall, drum):
        sim = hardware(base, kind)
        directory = Path(tmp)
        src = directory / "sources.tsv"
        origins = [wall.positions_m, receiver("rooms")[None], drum.positions_m]
        np.testing.assert_allclose(strength[:-1].sum(), 70e6)
        if strength[-1] > 0:
            origins.append(fixture(case)[2][None, :3])
        else:
            strength = strength[:-1]
        total = strength.sum()
        emit = np.c_[np.vstack(origins), strength]
        np.savetxt(src, emit[emit[:, 3] > 0], fmt="%.16g")
        cases = []
        own = []
        for j, pose in enumerate(poses):
            change_pose(sim, pose)
            geo = directory / f"{j}.txt"
            geo.write_text(geometry_text(sim, probes))
            cases.append(geo)
            bank = []
            for seed in SEEDS:
                columns = np.vstack(
                    [
                        native(sim, probes, points, int(seed + i * 311), 32768, 1)[:, 0]
                        for i, points in enumerate(origins)
                    ]
                )
                bank.append(gross(strength @ columns))
            own.append(bank)

        def measure(seed):
            return np.stack(
                [
                    score(binary, src, geo, int(seed), HISTORIES, total, 1, paired=True)[0]
                    for geo in cases
                ]
            )

        with ThreadPoolExecutor(max_workers=workers) as pool:
            g = np.stack(list(pool.map(measure, SEEDS)))
        save(
            out,
            seeds=SEEDS,
            histories=HISTORIES,
            poses=poses,
            xyz=probes,
            reference=g,
            simulator=np.swapaxes(own, 0, 1),
        )
        print(out.stem, "P delta", np.diff(g[:, :, 1], axis=1).ravel().round(4), flush=True)


def summarize(folder):
    rows = []
    for name in HANDLING:
        a = read(folder / "handling" / f"{name}_paired.npz")
        row = dict(trial=name)
        if len(a["seeds"]) != len(SEEDS) or int(a["histories"]) != HISTORIES:
            raise ValueError("inconsistent sample")
        for method, x in [("native", a["simulator"]), ("g4", a["reference"])]:
            for k, mode in enumerate(("direct", "total")):
                prefix = method + "_" + mode
                y = x[:, 1, k] - x[:, 0, k]
                half = t.ppf(0.975, len(y) - 1) * y.std(ddof=1) / np.sqrt(len(y))
                row[prefix + "_change"] = y.mean()
                row[prefix + "_half95"] = half
                if k == 1:
                    row[method + "_before"] = x[:, 0, k].mean()
                    row[method + "_after"] = x[:, 1, k].mean()
                    row[method + "_resolved"] = bool(abs(y.mean()) > half)
        for duration in (20, 120):
            lower, higher, unresolved = probabilities(row["g4_before"], row["g4_after"], duration)
            row[f"p_decrease_{duration}"] = lower
            row[f"p_increase_{duration}"] = higher
            row[f"p_undecided_{duration}"] = unresolved
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(folder / "shield_delta.csv", index=False, float_format="%.10g")
    print(
        table[["trial", "native_total_change", "g4_total_change", "g4_total_half95"]]
        .round(4)
        .to_string(index=False)
    )


def compare_rules(folder, binary, workers):
    """Paired terminal count rates at reached poses. The two rules use
    the same source realization and count history, including in the control.
    """
    rows = []
    for kind in ("benchmark", "foil"):
        commands = folder if kind == "benchmark" else folder / "foil"
        for case in CONDITIONS:
            goals = [public_cmd(commands, case, rule)[0] for rule in ("always_store", "reduction")]
            row = dict(kind=kind, case=case, fixed=goals[0], reduction=goals[1])
            if goals[0] == goals[1]:
                rows.append(row | dict(native_change=0, native_half95=0, g4_change=0, g4_half95=0))
                continue
            poses = np.array(
                [
                    read(folder / "handling" / f"{kind}_{goal}.npz")["trace"][-1, 4:11]
                    for goal in goals
                ]
            )
            xyz = DETECTORS[[SITES[case]]]
            out = commands / "policy" / f"rule_pair_{case}.npz"
            if binary:
                measure_poses(binary, workers, out, kind, poses, xyz, case)
            rec = read(out)
            np.testing.assert_array_equal(rec["poses"], poses)
            np.testing.assert_array_equal(rec["xyz"], xyz)
            np.testing.assert_array_equal(rec["seeds"], SEEDS)
            for label, key in (("native", "simulator"), ("g4", "reference")):
                delta = rec[key][:, 1, 1] - rec[key][:, 0, 1]
                row[label + "_change"] = delta.mean()
                row[label + "_half95"] = (
                    t.ppf(0.975, len(delta) - 1) * delta.std(ddof=1) / np.sqrt(len(delta))
                )
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(folder / "rule_pairs.csv", index=False, float_format="%.10g")
    print(table.round(5).to_string(index=False))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--binary", type=Path, help="single-probe Geant4 executable")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--names", nargs="+", choices=HANDLING, default=HANDLING)
    p.add_argument(
        "--policy",
        action="store_true",
        help="Compare the two selected final poses instead of pre/post",
    )
    a = p.parse_args()
    if a.policy:
        compare_rules(a.folder, a.binary, a.workers)
    elif a.binary:
        for trial in a.names:
            paired(a.folder, trial, a.binary, a.workers)
    if not a.policy and a.names == HANDLING:
        summarize(a.folder)
