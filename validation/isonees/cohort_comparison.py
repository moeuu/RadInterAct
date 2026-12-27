"""Four-room endpoints, all recorded count-group decisions.

--compute runs transport on the simulation host. With no arguments only stored
scores are used. A Geant4 batch is one independent stream per unique state.
Repeated initial states are reused, including when taking paired differences.
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from facility_export import state_indices
from robot_replay import WORLD, endpoint_scenes
from scatter_summary import (
    BATCHES,
    HERE,
    SEEDS,
    R,
    W,
    interval,
    normalized_l1,
    scores,
    transport_signs,
)

PHASES = ("initial", "final")


def archive():
    with np.load(HERE / "recorded_states.npz", allow_pickle=False) as f:
        inputs = dict(f)
    ids = state_indices(inputs)
    states = [(p, int(i)) for p in PHASES for i in np.unique(ids[p])]
    if len(states) != 18 or len(inputs["key"]) != 24:
        raise ValueError("expected two initial states and 16 final states")
    return inputs, ids, states


def compute(destination, histories, workers):
    from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

    data, ids, states = archive()
    result = np.full((BATCHES, 2, len(states), 18), np.nan)
    for k, seed in enumerate(SEEDS):
        model = MultipleScatterModel(
            histories=histories, workers=workers, seed=seed, world_bounds_m=WORLD
        )
        with tempfile.TemporaryDirectory() as tmp:
            for j, post, sim in endpoint_scenes(data, model, Path(tmp)):
                phase = PHASES[post]
                if j != ids[phase][j]:
                    continue
                snap = sim.fixed_response_snapshot(data["xyz"][j])
                tau = sim.configuration.detectors["gamma-counter"].dead_time_s
                total = snap.source_cps
                direct = snap.primary_cps / (1 - tau * (total - snap.primary_cps))
                if len(sim.transport.geometry_paths) != 74:
                    raise ValueError("unexpected four-room material geometry")
                result[k, :, states.index((phase, j))] = [direct, total]
        print("Completed", k + 1, "of", BATCHES, flush=True)
    assert np.isfinite(result).all() and np.all(result >= 0)
    np.savez_compressed(
        destination,
        rates=result,
        histories=histories,
        seeds=SEEDS,
        case_keys=data["key"],
        phases=[s[0] for s in states],
        state_indices=[s[1] for s in states],
    )


def reference(folder, data, states):
    first = pd.read_csv(folder / "geant4_facility.csv").assign(state_index=0)
    other = pd.read_csv(folder / "geant4_cohort.csv")
    all_rows = pd.concat([first, other], ignore_index=True)
    if (
        len(all_rows) != len(states) * BATCHES * 18
        or not all_rows.port.eq("open").all()
        or not all_rows.histories.eq(20_000_000).all()
        or all_rows.seed.nunique() != BATCHES * len(states)
    ):
        raise ValueError("incomplete Geant4 cohort")
    rows = scores(all_rows)
    result = np.empty((BATCHES, 2, len(states), 18))
    for n, (phase, i) in enumerate(states):
        run = rows[(rows.source == phase) & (rows.state_index == i)]
        activity = 70e6 + data["extra"][i, 3]
        base = (
            (5350049 if phase == "initial" else 5450061)
            if i == 0
            else 16_000_029 + 20011 * i + 800003 * (phase == "initial")
        )
        for col, name in enumerate(("uncollided", "folded")):
            table = run.pivot(index="seed", columns="station", values=name)
            np.testing.assert_array_equal(table.index, base + 1009 * np.arange(BATCHES))
            np.testing.assert_array_equal(table.columns, np.arange(18))
            u = table.to_numpy() * (activity * 0.851 * 75e-6 / (1e6 * np.pi * 0.038**2))
            result[:, col, n] = u / (1 + 1e-6 * (u + 2))
    if not np.isfinite(result).all():
        raise ValueError("missing Geant4 station")
    return result


def summary(folder, solver, output):
    data, ids, states = archive()
    ref = reference(folder, data, states)
    with np.load(solver, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["case_keys"], data["key"])
        np.testing.assert_array_equal(f["seeds"], SEEDS)
        np.testing.assert_array_equal(f["phases"], [s[0] for s in states])
        np.testing.assert_array_equal(f["state_indices"], [s[1] for s in states])
        model, histories = f["rates"], int(f["histories"])
    if model.shape != ref.shape or not np.isfinite(model).all():
        raise ValueError("missing model scores")
    before, after = [np.array([states.index((phase, i)) for i in ids[phase]]) for phase in PHASES]
    old = np.array([data["archived"][i, PHASES.index(phase)] for phase, i in states])
    unique = np.unique(ids["final"])
    for j in range(24):
        np.testing.assert_array_equal(old[[before[j], after[j]]], data["archived"][j])
    print(
        "Histories per object", histories, "unique states", len(states), "unique pairs", len(unique)
    )
    truth = ref[:, 1].mean(axis=0)
    means = model[:, 1].mean(axis=0)
    for name, pred in (("original", old), ("direct", model[:, 0].mean(axis=0)), ("scatter", means)):

        def differences(values):
            return (values[after] - values[before])[unique]

        print(
            name,
            "unique endpoint and change L1 (%)",
            normalized_l1(pred, truth),
            normalized_l1(differences(pred), differences(truth)),
        )
    novel = [j for j, s in enumerate(states) if s[1] != 0]
    print("New states only, endpoint L1 (%)", normalized_l1(means[novel], truth[novel]))
    print(
        "Scattered component before electronics L1 (%)",
        normalized_l1(collided(model).mean(0), collided(ref).mean(0)),
    )
    print(
        "Reference half-sample disparity (%)", normalized_l1(ref[:3, 1].mean(0), ref[3:, 1].mean(0))
    )
    result = pd.DataFrame({"case": data["key"], "initial": ids["initial"], "final": ids["final"]})
    for name, array in (("rad", model), ("g4", ref)):
        for kind, values in (("direct", array[:, 0]), ("all", array[:, 1])):
            delta = values[:, after] - values[:, before]
            mean, half = interval(delta.mean(-1))
            result[name + "_" + kind + "_cps"] = mean
            result[name + "_" + kind + "_half95"] = half
            print(
                name,
                kind,
                "delta mean min/max",
                mean.min(),
                mean.max(),
                "negative means, upper below zero",
                sum(mean < 0),
                sum(mean + half < 0),
                "positive lower",
                sum(mean - half > 0),
            )
        for label, idx in (("R", R), ("W", W)):
            result[name + "_" + label] = delta.mean(0)[:, idx]
        gross = (array[:, 1] + 2) / (1 + 2e-6)
        result[name + "_R_ratio"] = gross[:, after, R].mean(0) / gross[:, before, R].mean(0)
    result["endpoint_L1_pct"] = [
        normalized_l1(means[[i, j]], truth[[i, j]]) for i, j in zip(before, after, strict=True)
    ]
    result["change_L1_pct"] = [
        normalized_l1(means[j] - means[i], truth[j] - truth[i])
        for i, j in zip(before, after, strict=True)
    ]
    print("Case minima and maxima")
    print(result.drop(columns=["case"]).agg(["min", "max"]).T.round(4))
    y = result["rad_all_cps"] - result["g4_all_cps"]
    p = transport_signs((ref[:, :, after[unique]] - ref[:, :, before[unique]]).mean(-1))
    for label, values in zip(("direct", "all"), p, strict=True):
        result["g4_" + label + "_p_holm"] = values[np.searchsorted(unique, ids["final"])]
    print("MAE of mean change over unique pairs (cps)", abs(y.iloc[unique]).mean())
    print("Weakest decrease")
    print(result.loc[result["g4_all_cps"].idxmax()].to_string())
    if output:
        result.to_csv(output, index=False, float_format="%.10g")


def collided(rates):
    incident = rates * (1 + 2e-6) / (1 - 1e-6 * rates)
    return incident[:, 1] - incident[:, 0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    parser.add_argument("--compute", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--histories", type=int, default=32768)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    solver = args.directory / "cohort_solver.npz"
    if args.compute:
        compute(solver, args.histories, args.workers)
    else:
        summary(args.directory, solver, args.output)
