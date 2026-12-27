"""Fit the same six Geant4 counter signals with two public response models.

These post hoc first-wipe observations are separate from live control.
Use the actual parked chassis detector instead of the sixth virtual probe.
Retain the other twelve probes only to keep the transport layout format.
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from control_windows import MOBILE
from last_flight import FIELDS, N, read_flights, run_reference
from live_reference import check_export, scene_inputs
from live_states import extract, prepare, state_indices
from loading_bay import BAY, WALL, WIPES, predict
from pulse_thresholds import AREA, LINE, YIELD
from robot_replay import endpoint_scenes
from scatter_summary import HERE, interval
from scipy.optimize import minimize_scalar

FIXED = ("Protected", "SouthWest", "NorthWest", "SouthEast", "RemoteDeconRoom")
PATHS = tuple("/World/DetectorStations/" + p for p in FIXED) + (MOBILE,)
HISTORIES = 3_000_000
FIT_SEEDS = 281_000_033 + 1013 * np.arange(6)
FIT_HISTORIES = 32_768
PORTABLE_SEEDS = np.random.SeedSequence(310_000_033).generate_state(6, dtype=np.uint64)
BAY_POSITION_M = (2.4, 0.0, 0.50)
DRAWS = 256
ASSUMED_TOTAL_MBQ = 20.0  # Sensitivity only. Never read the realized transfer to set this.
PERIOD = 20.0
BACKGROUND = 2.0
TAU = 1e-6


def collect(study, folder, *, portable=False):
    rows = json.loads((study / "multiple_scatter.json").read_bytes())
    if not portable:
        with np.load(folder / "decision_states.npz") as archive:
            before = dict(archive)
    poses = []
    retained = []
    for row in rows:
        if row["policy"] != "count_feedback":
            continue
        if row["mode"] != "multiple_scatter" or not row["success"]:
            raise ValueError("expected successful scattering benchmark")
        case = row["case"]
        first = row["decisions"][0]
        if first["action"] != "decontaminate" or first["public_fit"]["detectors"] != list(PATHS):
            raise ValueError("wrong operation or detector order")
        window = row["windows"][1]
        if bool(row.get("portable")) != portable:
            raise ValueError("incorrect equipment for counter study")
        if first["public_fit"]["sources"] != ([WALL, WIPES, BAY] if portable else [WALL, WIPES]):
            raise ValueError("unexpected public source candidates")
        path = study / "multiple_scatter" / case
        raw = json.loads((path / "run.json").read_bytes())
        first_state = next(extract(path, row, first_pass=True, run=raw))
        if portable:
            # The portable experiment has no fixed-policy arm. Retain the
            # actual first wipe, including the three settled rigid transforms.
            np.testing.assert_array_equal(row["settings"]["loading_bay_prior_m"], BAY_POSITION_M)
            retained.append(first_state)
        else:
            key = "first-" + case.replace("-count_feedback-", "-open_loop-")
            i = before["key"].tolist().index(key)
            for k in (*scene_inputs(before), "archived"):
                np.testing.assert_array_equal(first_state[k], before[k][i], err_msg=f"{key}: {k}")
        records = raw["operations"][0]["verification"]
        if len(records) != 6 or {r["detector_path"] for r in records} != set(PATHS):
            raise ValueError("expected the five fixed stations and mounted detector")
        for r in records:
            np.testing.assert_allclose(
                [r["started_sim_s"], r["completed_sim_s"], r["duration_s"]],
                [window["start_s"], window["end_s"], PERIOD],
                rtol=0,
                atol=1e-6,
            )
        by_path = {r["detector_path"]: r["counts"] for r in records}
        expected = dict(zip(PATHS, first["public_fit"]["counts"], strict=True))
        if by_path != expected or (by_path[PATHS[4]], by_path[PATHS[2]]) != (
            window["R"],
            window["W"],
        ):
            raise ValueError("different first-wipe observation")
        frames = raw["time_resolved_acquisition"]["execution_telemetry"]
        end = window["end_s"]
        frame = next(f for f in frames if f["timestamp_sim_s"] >= end)
        if frame["timestamp_sim_s"] - end > 1 / 60 + 1e-6:
            raise ValueError("no terminal chassis pose")
        xyz = np.asarray(frame["poses_world"][MOBILE])[:3, 3]
        offsets = [
            np.linalg.norm(np.asarray(f["poses_world"][MOBILE])[:3, 3] - xyz)
            for f in frames
            if window["start_s"] <= f["timestamp_sim_s"] < end
        ]
        poses.append([case, *xyz, max(offsets) * 1000, first["removed_bq"]])
        del raw, frames
        print("Collected", case, flush=True)
    df = pd.DataFrame(poses, columns=["case", "x_m", "y_m", "z_m", "travel_mm", "recovered_Bq"])
    if len(df) != 12 or not df.case.is_unique:
        raise ValueError("expected all twelve feedback trials")
    if portable:
        part = folder / "first_wipe.partial.npz"
        np.savez_compressed(part, **{k: [s[k] for s in retained] for k in retained[0]})
        part.replace(folder / "first_wipe.npz")
    df.to_csv(folder / "counter_poses.csv", index=False)


def panel(folder, *, portable=False):
    with np.load(folder / ("first_wipe.npz" if portable else "decision_states.npz")) as f:
        if ("cargo" in f) != portable:
            raise ValueError("counter study fixture mismatch")
        step = 1 if portable else 2
        data = {k: v[::step].copy() for k, v in {"key": f["key"], **scene_inputs(f)}.items()}
    if len(data["key"]) != 12 or not all(s.startswith("first-") for s in data["key"]):
        raise ValueError("expected all twelve first-wipe fixtures")
    poses = pd.read_csv(folder / "counter_poses.csv", float_precision="round_trip")
    names = [
        s.removeprefix("first-").replace("-open_loop-", "-count_feedback-") for s in data["key"]
    ]
    if len(poses) != len(names) or not poses.case.is_unique:
        raise ValueError("missing mobile position")
    poses = poses.set_index("case").loc[names]
    np.testing.assert_allclose(20e6 - data["final"].sum(1), poses.recovered_Bq, rtol=0, atol=1e-5)
    if not np.isfinite(poses.to_numpy()).all() or not poses.travel_mm.between(0, 0.1).all():
        raise ValueError("terminal position is not representative of the parked chassis")
    data["xyz"][:, 5] = poses[["x_m", "y_m", "z_m"]].to_numpy()
    group = state_indices(data)["final"]
    use = np.unique(group)
    print("Unique inputs", len(use), "largest movement (mm)", poses.travel_mm.max())
    return {k: v[use] for k, v in data.items()}


def seeds(data):
    base = 311_000_057 if "cargo" in data else 280_000_019
    return base + 1009 * np.arange(N)[:, None] + 20011 * np.arange(len(data["key"]))


def reference(folder, data, binary, workers):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        np.savez(root / "inputs.npz", **data)
        prepare(root / "inputs.npz", root)
        cases = {}
        for i, name in enumerate(data["key"]):
            stage = root / f"{i:02d}"
            check_export(data, i, "final", stage)
            cases[name] = (stage / "final.tsv", stage / "final.txt")
        table = root / "flights.csv"
        batch_seeds = seeds(data)
        run_reference(
            binary,
            cases,
            batch_seeds,
            table,
            workers,
            histories=HISTORIES,
            final_only=True,
        )
        scores = read_flights(table, list(cases), batch_seeds, histories=HISTORIES)
        np.savez_compressed(
            folder / "counter_flights.npz",
            **data,
            detectors=PATHS,
            seeds=batch_seeds,
            histories=HISTORIES,
            geant4=1121,
            **{k: scores(k) for k in FIELDS[5:]},
        )


def columns(folder, data, workers):
    from radcounter.isaac.runtime.simulation import DetectorLocation

    from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

    portable = "cargo" in data
    paths = [WALL, WIPES, BAY] if portable else [WALL, WIPES]
    streams = PORTABLE_SEEDS if portable else FIT_SEEDS
    rates = np.full((len(streams), len(data["key"]), 2, 6, len(paths)), np.nan)
    centers = np.full((len(data["key"]), len(paths), 3), np.nan)
    for b, seed in enumerate(streams):
        model = MultipleScatterModel(
            seed=int(seed), histories=FIT_HISTORIES, workers=workers, paired_aperture=portable
        )
        with tempfile.TemporaryDirectory() as tmp:
            for i, after, sim in endpoint_scenes(data, model, Path(tmp)):
                if not after:
                    continue
                counter = sim.configuration.detectors["gamma-counter"]
                if {s.isotope_id for s in sim.sources} != {"Cs-137"}:
                    raise ValueError("counter study requires Cs-137")
                (line,) = sim.configuration.isotopes["Cs-137"]
                np.testing.assert_array_equal(
                    [line.energy_keV, line.yield_per_decay], [LINE, YIELD]
                )
                np.testing.assert_array_equal(
                    counter.energy_bin_edges_keV, [0, 400, 600, 1000, 2000]
                )
                np.testing.assert_array_equal(counter.response_energy_keV, [80, 300, LINE, 1500])
                np.testing.assert_allclose(
                    counter.effective_area_m2_per_bin,
                    np.array([[180, 0, 0, 0], [110, 0, 0, 0], [0, 0, 75, 0], [0, 0, 0, 35]]) * 1e-6,
                    rtol=1e-12,
                    atol=0,
                )
                np.testing.assert_array_equal(counter.background_cps_per_bin, [BACKGROUND / 4] * 4)
                np.testing.assert_allclose(counter.dead_time_s, TAU, rtol=1e-12, atol=0)
                fixed = {d.prim_path: d.position_m for d in sim.detectors}
                xyz = data["xyz"][i, :6]
                for j, name in enumerate(PATHS[:-1]):
                    np.testing.assert_allclose(fixed[name], xyz[j], atol=1e-6, rtol=0)
                detectors = [
                    DetectorLocation(name, "gamma-counter", p)
                    for name, p in zip(PATHS, xyz, strict=True)
                ]
                visible = {s.prim_path: s for s in sim.sources if not s.hidden_from_estimator}
                if portable:
                    # Public stationary bay, independent of the achieved carrier pose.
                    visible[BAY] = sim._unit_point(BAY, BAY_POSITION_M, "Cs-137")
                for k, path in enumerate(paths):
                    source = visible[path]
                    # Uniform unit activity per area or per point. No residual weights.
                    template, centers[i, k], _ = sim._public_template_activity(source)
                    np.testing.assert_allclose(template.sum(), 1.0)
                    for j, direct, total in sim._linear_rates(source, template, detectors):
                        rates[b, i, :, j, k] = direct.sum(), total.sum()
        print("Completed templates", seed, flush=True)
    if not (np.isfinite(rates).all() and rates.min() >= 0 and np.isfinite(centers).all()):
        raise ValueError("invalid public response")
    np.savez_compressed(
        folder / "counter_templates.npz",
        key=data["key"],
        xyz=data["xyz"][:, :6],
        pose=data["pose"],
        detectors=PATHS,
        sources=paths,
        centers=centers,
        rates=rates,
        seeds=streams,
        paired_aperture=portable,
        **({"cargo": data["cargo"]} if portable else {}),
        histories=FIT_HISTORIES,
    )


def signals(folder, data):
    labels = data["key"]
    with np.load(folder / "counter_flights.npz") as archive:
        for key, value in dict(
            **data, detectors=PATHS, seeds=seeds(data), histories=HISTORIES, geant4=1121
        ).items():
            np.testing.assert_array_equal(archive[key], value, err_msg=f"different {key}")
        scores = {k: archive[k] for k in FIELDS[5:]}
    if any(
        x.shape != (N, len(labels), 18) or not np.isfinite(x).all() or x.min() < 0
        for x in scores.values()
    ):
        raise ValueError("invalid flight scores")
    scale = (70e6 + data["extra"][:, 3]) * AREA * YIELD / (np.pi * 0.038**2 * HISTORIES)
    score = scores["direct"] + scores["scattered"] + scores["secondary_score"]
    incident = BACKGROUND + score[..., :6] * scale[None, :, None]
    analog = BACKGROUND + scores["analog_score"][..., :6] * scale[None, :, None]
    print("Geant4 CPU hours", scores["cpu_s"][:, :, 0].sum() / 3600)
    print(
        "Analog minus conditional, mean raw cps",
        interval((analog - incident).mean((1, 2)), batches=N),
    )
    return {
        name: PERIOD * rate / (1 + TAU * rate)
        for name, rate in (("conditional", incident), ("analog", analog))
    }


def fit_counts(counts, matrix, centers):
    """Fit public data only. Neither the trigger choice nor the inventory enters."""
    names = (WALL, WIPES, BAY) if matrix.shape == (6, 3) else (WALL, WIPES)
    if matrix.shape != (6, len(names)) or centers.shape != (len(names), 3):
        raise ValueError("expected six counters and a center per public column")
    fit = {
        "counts": counts,
        "sources": names,
        "positions_world_m": centers,
        "source_rate_cps_per_bq": matrix,
        "background_rate_cps": np.full(6, BACKGROUND),
        "dead_time_s": np.full(6, TAU),
    }
    _, estimate, status = predict(fit, np.arange(len(names)), np.arange(6), np.full(6, PERIOD))
    if status != "ok":
        raise RuntimeError(f"failed count fit: {status}")
    return np.array([estimate[name] for name in names])


def fixed_total_fit(counts, matrix, total_mbq=ASSUMED_TOTAL_MBQ):
    """Post hoc constrained fit. Profile the wall fraction at a supplied total."""
    y = np.asarray(counts, float)
    response = np.asarray(matrix, float) * (total_mbq * 1e6)
    if (
        y.shape != (6,)
        or response.shape != (6, 2)
        or not np.all(np.isfinite(y))
        or not np.all(np.isfinite(response))
        or y.min() < 0
        or response.min() < 0
        or total_mbq <= 0
        or np.array_equal(response[:, 0], response[:, 1])
    ):
        raise ValueError("expected six counters and two distinguishable sites")
    store = BACKGROUND + response[:, 1]
    slope = response[:, 0] - response[:, 1]

    def loss(fraction):
        u = store + fraction * slope
        mu = PERIOD * u / (1 + TAU * u)
        return mu.sum() - y @ np.log(mu)

    optimum = minimize_scalar(loss, method="bounded", bounds=(0.0, 1.0), options={"xatol": 1e-9})
    if not optimum.success or not np.isfinite(optimum.fun):
        raise RuntimeError("fixed-total likelihood did not converge")
    fraction = min((0.0, optimum.x, 1.0), key=loss)
    return total_mbq * np.array([fraction, 1.0 - fraction])


def analyze(folder, data):
    portable = "cargo" in data
    with np.load(folder / "counter_templates.npz") as f:
        for name, expected in dict(
            key=data["key"],
            xyz=data["xyz"][:, :6],
            pose=data["pose"],
            detectors=PATHS,
            sources=[WALL, WIPES, BAY] if portable else [WALL, WIPES],
            seeds=PORTABLE_SEEDS if portable else FIT_SEEDS,
            **({"cargo": data["cargo"], "paired_aperture": True} if portable else {}),
            histories=FIT_HISTORIES,
        ).items():
            np.testing.assert_array_equal(f[name], expected)
        centers, matrices = f["centers"], f["rates"].mean(axis=0)
        if portable:
            np.testing.assert_array_equal(centers[:, 2], np.tile(BAY_POSITION_M, (len(centers), 1)))
    results = []
    for reference, means in signals(folder, data).items():
        results.extend(refit(data, means, matrices, centers, reference))
    pd.DataFrame(results).to_csv(folder / "common_counts.csv", index=False, float_format="%.10g")


def refit(data, means, matrices, centers, reference):
    """Share each six-count observation between fits, conditional on one Geant4 tally."""
    first_seed = {"conditional": 282_000_011, "analog": 284_000_017}[reference]
    portable = "cargo" in data
    if portable:
        first_seed += 30_000_000
    for i, case in enumerate(data["key"]):
        mu = means[:, i].mean(0)
        random = np.random.default_rng(first_seed + 1009 * i)
        draws = random.poisson(mu, size=(DRAWS, 6))
        for j, label in enumerate(("direct", "scatter")):

            def solve(y, i=i, j=j):
                return fit_counts(y, matrices[i, j], centers[i])

            fitted = solve(mu)
            groups = np.stack([solve(q) for q in means[:, i]])
            simulated = np.stack([solve(q) for q in draws])
            # Use truth only now to score known-site strength and ranking.
            wall = data["final"][i].sum() / 1e6
            truth = np.array([wall, 20 - wall, 50.0] if portable else [wall, 20 - wall])
            if wall == 10:
                raise ValueError("a tie has no strongest source")
            _, half = interval(groups, batches=N)
            result = dict(
                reference=reference,
                case=case,
                fit=label,
                wall_MBq=wall,
                store_MBq=20 - wall,
                draws=DRAWS,
                # The bay column contributes to counts but is not a placement target.
                correct=int((simulated[:, :2].argmax(1) == truth[:2].argmax()).sum()),
                mean_rank_correct=bool(fitted[:2].argmax() == truth[:2].argmax()),
            )
            if portable:
                result["bay_MBq"] = truth[2]
            else:
                # Separate sensitivity for the two-site model. No known sum in control.
                fixed_mean = fixed_total_fit(mu, matrices[i, j])
                fixed = np.stack([fixed_total_fit(q, matrices[i, j]) for q in draws])
                result.update(
                    assumed_total_MBq=ASSUMED_TOTAL_MBQ,
                    fixed_correct=int((fixed.argmax(1) == truth.argmax()).sum()),
                    fixed_mean_rank_correct=bool(fixed_mean.argmax() == truth.argmax()),
                    fixed_wall_expected_fit_MBq=fixed_mean[0],
                    fixed_wall_poisson_mae_MBq=np.abs(fixed[:, 0] - wall).mean(),
                )
            for k, site in enumerate(("wall", "store", "bay")[: len(truth)]):
                v = simulated[:, k]
                result[f"{site}_expected_fit_MBq"] = fitted[k]
                result[f"{site}_batch_half95_MBq"] = half[k]
                result[f"{site}_poisson_mae_MBq"] = np.abs(v - truth[k]).mean()
                result[f"{site}_p05_MBq"], result[f"{site}_p95_MBq"] = np.quantile(v, [0.05, 0.95])
            yield result
        print("Fitted", reference, case, flush=True)


def report(folder):
    table = pd.read_csv(folder / "common_counts.csv")
    if (
        table.duplicated(["reference", "case", "fit"]).any()
        or not table.draws.eq(DRAWS).all()
        or set(table.reference) != {"conditional", "analog"}
        or set(table.fit) != {"direct", "scatter"}
        or len(table) != 4 * table.case.nunique()
    ):
        raise ValueError("inconsistent paired estimates")
    for label, group in table.groupby(["reference", "fit"], sort=False):
        print(label, "correct on means", int(group.mean_rank_correct.sum()), "of", len(group))
        print("Poisson ranking", group.correct.sum(), "/", group.draws.sum())
        if "fixed_correct" in group:
            print(
                "Fixed total, correct on means and draws, wall MAE on draws",
                int(group.fixed_mean_rank_correct.sum()),
                int(group.fixed_correct.sum()),
                round(group.fixed_wall_poisson_mae_MBq.mean(), 5),
            )
        for site in (("wall", "store", "bay") if "bay_MBq" in group else ("wall", "store")):
            mae = abs(group[f"{site}_expected_fit_MBq"] - group[f"{site}_MBq"]).mean()
            print(
                site,
                "MAE on expected and Poisson data, MBq",
                round(mae, 5),
                round(group[f"{site}_poisson_mae_MBq"].mean(), 5),
            )
    print(table.pivot(index="case", columns=["reference", "fit"], values="correct").to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    parser.add_argument("--portable", action="store_true", help="three-site fit with the sheet")
    parser.add_argument("--workers", type=int, default=1)
    run = parser.add_mutually_exclusive_group()
    run.add_argument("--collect", type=Path)
    run.add_argument("--native", action="store_true")
    run.add_argument("--geant4", type=Path)
    run.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    folder = args.directory
    if args.collect:
        collect(args.collect, folder, portable=args.portable)
        panel(folder, portable=args.portable)
    elif args.native:
        columns(folder, panel(folder, portable=args.portable), args.workers)
    elif args.geant4:
        reference(folder, panel(folder, portable=args.portable), args.geant4, args.workers)
    else:
        if args.refit:
            analyze(folder, panel(folder, portable=args.portable))
        report(folder)


if __name__ == "__main__":
    main()
