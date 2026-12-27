"""Post-placement surveys, achieved trajectories and time-matched controls.

All clocks are physical. The reference transports through the achieved
solids, independent of the counter model used for decision making.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from intervention_layouts import P, R, W, probes, receiver
from intervention_summary import gross, read
from intervention_transport import geometry_text, native, reference, save, scene
from scipy.stats import t
from shield_choices import CONDITIONS, RULES, change_pose, fixture, public_cmd
from shield_drive import parts

DETECTORS = np.vstack([probes("rooms")[[R, W, P]], [0.0, -0.42, 0.8], [0.0, 0.42, 0.8]])
HISTORY_BUDGET = 32768
SITES = {"standard": 2, "weak": 2, "south": 3, "north": 4, "unlisted": 2}
HANDLING = [
    "benchmark_park",
    "benchmark_store",
    "benchmark_close",
    "benchmark_wall",
    "foil_store",
    "small_store",
    "twin_store",
    "casters_store",
    "trolley_store",
    "casters_aligned",
    "trolley_aligned",
]


MORE_FOIL = ["foil_park", "foil_wall", "foil_close"]


def hardware(sim, kind):
    from radcounter.isaac.robot.real_robots import _author_box_parts
    from radcounter.isaac.runtime.simulation import IsaacRadiationSimulation

    if kind == "benchmark":
        return sim
    stage = sim.stage
    root = "/World/LeadShield"
    for child in list(stage.GetPrimAtPath(root).GetChildren()):
        stage.RemovePrim(child.GetPath())
    _author_box_parts(stage, root, parts(kind))
    return IsaacRadiationSimulation(stage, sim.configuration)


def inventories():
    cases = [fixture(name) for name in CONDITIONS]
    return np.vstack([np.r_[wall, 20e6 - wall.sum(), 50e6, extra[3]] for _, wall, extra in cases])


def score_reference(binary, folder, xyz, sim, origins, weights, batch, seed):
    geo = folder / "shield.txt"
    geo.write_text(geometry_text(sim, xyz))
    # A response per origin. More histories on the aggregate point sources.
    index = np.repeat(
        np.arange(len(origins)), np.r_[np.ones(len(origins) - 3, dtype=int), 512, 128, 64]
    )
    pts = origins[index]
    src = folder / "shield.tsv"
    np.savetxt(src, np.c_[pts, np.ones(len(pts))], fmt="%.16g")

    def score(b):
        a = reference(binary, folder, "shield", pts, geo, int(seed + b * 1009), 512, probes_n=5)
        repeat = np.bincount(index)
        columns = (
            np.add.reduceat(a[:, :, :3].sum(-1), np.r_[0, repeat.cumsum()[:-1]], axis=0)
            / repeat[:, None]
        )
        return gross(weights @ columns)

    with ThreadPoolExecutor(max_workers=3) as ex:
        return np.stack(list(ex.map(score, range(batch))))


def trajectory_rates(sim, poses, sources, weights):
    # Shorter tasks spend longer holding the final pose. Keep a single
    # budget and the same random stream throughout every branch. Reuse
    # a response only for exactly repeated poses of the stationary panel.
    unique, order = np.unique(poses, axis=0, return_inverse=True)
    bank = []
    for pose in unique:
        change_pose(sim, pose)
        response = np.concatenate(
            [
                native(sim, DETECTORS, x, 5800021 + i, HISTORY_BUDGET, 2)
                for i, x in enumerate(sources)
            ]
        )
        bank.append(gross(weights @ response[:, :, 1]))
    return np.stack(bank)[order.reshape(-1)]


def evaluate(folder, name, binary, mode):
    motion = read(folder / "handling" / (name + ".npz"))
    info = json.loads(motion["info"].item())
    kind = info["kind"]
    target = folder / "handling" / f"{name}_{mode}.npz"
    if target.exists() and mode == "reference":
        return
    weights = inventories()
    times = motion["trace"][:, 0]
    poses = motion["trace"][:, 4:11]
    idx = (HANDLING + MORE_FOIL).index(name)
    with TemporaryDirectory() as tmp, scene("rooms", Path(tmp)) as (clear, wall, drum):
        sim = hardware(clear, kind)
        sources = [
            wall.positions_m,
            receiver("rooms")[None],
            drum.positions_m,
            fixture("unlisted")[2][None, :3],
        ]
        origins = np.vstack(sources)
        if mode == "reference":
            results = []
            for k, pose in enumerate((poses[0], poses[-1])):
                change_pose(sim, pose)
                results.append(
                    score_reference(
                        binary,
                        Path(tmp),
                        DETECTORS,
                        sim,
                        origins,
                        weights,
                        6,
                        4101781 + idx * 100003 + k * 10427,
                    )
                )
            save(target, results=results, xyz=DETECTORS, pose=poses[[0, -1]])
            print(name, "reference", np.mean(results, axis=1)[:, 0].round(4), flush=True)
            return
        if mode == "check":
            for k, pose in enumerate((poses[0], poses[-1])):
                change_pose(sim, pose)
                txt = geometry_text(sim, DETECTORS)
                p = Path(tmp)
                (p / "check.txt").write_text(txt)
                np.savetxt(p / "check.tsv", np.c_[origins[:1], 1.0])
                reference(
                    binary,
                    p,
                    "check",
                    origins[:1],
                    p / "check.txt",
                    17801 + idx * 11 + k,
                    128,
                    probes_n=5,
                )
            print("geometry", name, "ok", flush=True)
            return
        ix = np.unique(np.r_[np.arange(0, len(times), 30), len(times) - 1])
        clock = (times[ix] - times[0]) / 60.0
        if target.exists():
            saved = read(target)
            if (
                int(saved.get("histories", 0)) == HISTORY_BUDGET
                and np.array_equal(saved["pose"], poses[ix])
                and np.array_equal(saved["t"], clock)
            ):
                return
        data = trajectory_rates(sim, poses[ix], sources, weights)
        save(target, t=clock, rates=data, xyz=DETECTORS, pose=poses[ix], histories=HISTORY_BUDGET)
        print(name, "simulator", np.array(data)[[0, -1], 0].round(4), flush=True)


def separate(folder, binary):
    """Deliver two independent foil frames, including the empty return leg."""
    from pxr import Gf
    from radcounter.isaac.runtime.simulation import IsaacRadiationSimulation
    from shield_drive import add_sheet

    record = read(folder / "sequence" / "separate.npz")
    info = json.loads(record["info"].item())
    trace = record["trace"]
    if not (info["placed"] and info["reached"] and info["retreat"]):
        raise ValueError("incomplete double placement")
    transition = next(v[2] for v in info["notes"] if v[0] == "first_release")
    phases = [0, int(transition - trace[0, 0] + 120), len(trace) - 1]
    if not (np.count_nonzero(np.diff(trace[:, 11]) > 0) == 2 and np.all(trace[phases, 11] == 0)):
        raise ValueError("expected two separate grasps")
    out = []
    tab = []
    with TemporaryDirectory() as tmp, scene("rooms", Path(tmp)) as (original, wall, drum):
        first = hardware(original, "foil")
        panel = add_sheet(first.stage, "/World/LeadShield")
        sim = IsaacRadiationSimulation(first.stage, first.configuration)
        weights = inventories()[:1]
        sources = [
            wall.positions_m,
            receiver("rooms")[None],
            drum.positions_m,
            fixture("unlisted")[2][None, :3],
        ]
        for i, k in enumerate(phases):
            pose = trace[k]
            panel.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*pose[15:18]))
            panel.GetAttribute("xformOp:orient").Set(Gf.Quatd(pose[18], Gf.Vec3d(*pose[19:22])))
            change_pose(sim, pose[4:11])
            g = score_reference(
                binary,
                Path(tmp),
                DETECTORS,
                sim,
                np.vstack(sources),
                weights,
                6,
                5851401 + i * 100317,
            )[:, 0]
            samples = []
            for rep in range(6):
                response = np.concatenate(
                    [
                        native(sim, DETECTORS, x, 5812011 + j + 1031 * rep, 32768, 2)
                        for j, x in enumerate(sources)
                    ]
                )
                samples.append(gross(weights @ response[:, :, 1])[0])
            out.append(np.stack([g, np.stack(samples)]))
            print(i, "screens", np.mean(out[-1], axis=1), flush=True)
    a = np.array(out)
    for i, k in enumerate(phases):
        row = dict(
            sheets_placed=i,
            mass_each_kg=info["mass_kg"],
            seconds=(trace[k, 0] - trace[0, 0]) / 60,
            distance_m=np.linalg.norm(np.diff(trace[: k + 1, 1:3], axis=0), axis=1).sum(),
            first_final_mm=info["placement_error_m"] * 1000,
            second_final_mm=info["second_error_m"] * 1000,
            peak_nm=max(info["telemetry"]["peak_abs_joint_effort_nm"]),
            max_tilt_deg=np.rad2deg(
                np.arccos(np.clip(min(info["min_up"], info["second_min_up"]), -1, 1))
            ),
        )
        for j, mode in enumerate(("g4", "native")):
            rates = a[i, j]
            for label, values in zip(("R", "W", "P"), rates[:, :3].T, strict=True):
                row[mode + "_" + label + "_cps"] = values.mean()
            delta = rates[:, 2] - a[0, j, :, 2]
            row[mode + "_change"] = delta.mean()
            row[mode + "_half95"] = t.ppf(0.975, 5) * delta.std(ddof=1) / np.sqrt(6)
        tab.append(row)
    save(folder / "sequence" / "rates.npz", responses=a, ticks=trace[phases, 0], xyz=DETECTORS)
    pd.DataFrame(tab).to_csv(folder / "sequence.csv", index=False, float_format="%.10g")


def summary(folder, policies, foil=False):
    meta = []

    def stat(record):
        r = json.loads(record["info"].item())
        tm = r["telemetry"]
        return {
            k: r[k]
            for k in (
                "kind",
                "goal",
                "placed",
                "reached",
                "retreat",
                "mass_kg",
                "seconds",
                "distance_m",
                "placement_error_m",
                "wheel_disagreement_p95_m_s",
                "tilt_deg",
                "grasp_error_m",
                "reason",
            )
        } | {"peak_nm": max(tm["peak_abs_joint_effort_nm"])}

    def rates(name, case):
        k = list(CONDITIONS).index(case)
        xyz = [0, 1, SITES[case]]
        sim = read(folder / "handling" / f"{name}_native.npz")
        ref = read(folder / "handling" / f"{name}_reference.npz")
        if int(sim.get("histories", 0)) != HISTORY_BUDGET:
            raise ValueError(f"rerun native response at the common time budget for {name}")
        np.testing.assert_array_equal(sim["pose"][[0, -1]], ref["pose"])
        np.testing.assert_array_equal(sim["xyz"], ref["xyz"])
        avg = ref["results"][:, :, k][:, :, xyz]
        z = avg[1] - avg[0]
        r = sim["rates"][:, k][:, xyz]
        return (
            dict(
                P_before=r[0, 2],
                P_after=r[-1, 2],
                R_after=r[-1, 0],
                W_after=r[-1, 1],
                P_change=r[-1, 2] - r[0, 2],
                P_g4_change=z[:, 2].mean(),
                P_g4_half95=t.ppf(0.975, 5) * z[:, 2].std(ddof=1) / np.sqrt(6),
                P_g4_after=avg[1, :, 2].mean(),
            ),
            r,
            sim["t"],
        )

    if not policies:
        for name in HANDLING:
            record = read(folder / "handling" / f"{name}.npz")
            data, _, _ = rates(name, "standard")
            meta.append(dict(trial=name, **stat(record), **data))
        result = pd.DataFrame(meta)
        result.to_csv(folder / "handling.csv", index=False, float_format="%.10g")
        print(result.round(4).to_string(index=False))
        return
    commands = folder / "foil" if foil else folder
    for i, case in enumerate(CONDITIONS):
        tmax = 0.0
        states = []
        for rule in RULES:
            goal, expected = public_cmd(commands, case, rule)
            name = ("foil_" if foil else "benchmark_") + goal
            orig = read(folder / "handling" / f"{name}.npz")
            # Identical commands have identical mechanical initial conditions.
            # The foil extension shares one measured trajectory per target.
            if foil:
                rec = orig
            else:
                rec = read(folder / "policy" / f"{case}_{rule}.npz")
                np.testing.assert_array_equal(orig["trace"][:, :11], rec["trace"][:, :11])
            physical = stat(rec)
            if physical["goal"] != goal:
                raise ValueError("branch mismatch")
            record, r, clock = rates(name, case)
            seed = 4172021 + i
            if not foil and seed != json.loads(rec["info"].item())["seed"]:
                raise ValueError("wrong branch stream")
            post = np.random.default_rng(seed).poisson(20 * r[-1])
            states.append(
                (
                    dict(
                        case=case,
                        rule=rule,
                        expected_P=expected[goal],
                        R20=post[0],
                        W20=post[1],
                        P20=post[2],
                        **physical,
                        **record,
                    ),
                    r,
                    clock,
                )
            )
            tmax = max(tmax, clock[-1])
        for row, r, clock in states:
            # Include the final 20 s acquisition for everyone and hold shorter
            # branches at their final rates through the last completion.
            integrated = np.trapezoid(r, clock, axis=0) + r[-1] * (tmax + 20 - clock[-1])
            meta.append(
                dict(
                    **row,
                    horizon_s=tmax + 20,
                    R_total=integrated[0],
                    W_total=integrated[1],
                    P_total=integrated[2],
                )
            )
    table = pd.DataFrame(meta)
    table.to_csv(commands / "policy.csv", index=False, float_format="%.10g")
    print(
        table.groupby("rule")[["P_after", "P_g4_after", "P_total", "seconds", "reached"]]
        .mean()
        .round(4)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "mode", choices=["check", "native", "reference", "summary", "policy", "separate", "foil"]
    )
    p.add_argument("--binary", type=Path, help="Geant4 binary for five simultaneous sites")
    p.add_argument("--names", nargs="+", choices=HANDLING + MORE_FOIL, default=HANDLING)
    a = p.parse_args()
    if a.mode == "separate":
        separate(a.folder, a.binary)
    elif a.mode in ("summary", "policy", "foil"):
        summary(a.folder, a.mode != "summary", a.mode == "foil")
    else:
        for name in a.names:
            evaluate(a.folder, name, a.binary, a.mode)
