"""Compare the same measured windows with and without a loading-bay covariate.

Only supplied counts, detector exposure and public response columns enter
the refits, which run on the simulation host. Omission never changes the
actions. One detector at a time is excluded before a new fit from scratch.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

WALL = "/World/DeconWorkSurface"
WIPES = "/World/DecontaminationWaste"
BAY = "/Candidates/LoadingBay"
CASE = "/Candidates/SampleCase"


def exposure(fit, sites, kept, duration):
    """Filter rows before fitting, including inside each integration sample."""
    from radcounter.core.estimation import DeadTimePoissonInverseProblem

    samples = None
    if "sample_duration_s" in fit:
        samples = np.asarray(fit["sample_rate_cps_per_bq"])[:, kept][:, :, sites]
    return DeadTimePoissonInverseProblem(
        observed_counts=np.asarray(fit["counts"])[kept],
        source_rate_cps_per_bq=np.asarray(fit["source_rate_cps_per_bq"])[kept][:, sites],
        background_rate_cps=np.asarray(fit["background_rate_cps"])[kept],
        duration_s=np.asarray(duration)[kept],
        dead_time_s=np.asarray(fit["dead_time_s"])[kept],
        sample_rate_cps_per_bq=samples,
        sample_duration_s=fit.get("sample_duration_s"),
    )


def predict(fit, sites, kept, duration, *, history=()):
    """No warm start from the full data. Predict every detector after the fit."""
    from radcounter.core.estimation import (
        BasisKind,
        CandidateBasis,
        DeadTimePoissonEstimator,
        DeadTimePoissonInverseProblem,
    )

    basis = CandidateBasis(
        basis_ids=tuple(fit["sources"][i] for i in sites),
        positions_world_m=np.asarray(fit["positions_world_m"])[sites],
        adjacency_edges=np.empty((0, 2), dtype=np.int64),
        kind=BasisKind.GRID_3D,
    )
    current = exposure(fit, sites, kept, duration)
    problem = DeadTimePoissonInverseProblem.shared_activity([*history, current])
    estimate = DeadTimePoissonEstimator().fit(problem, basis)
    if not estimate.converged:
        return None, None, "no convergence"
    if estimate.diagnostics["information_rank"] < len(sites):
        return None, None, "rank deficient"
    counts = exposure(fit, sites, slice(None), duration).expected_counts(estimate.basis_activity_bq)
    if not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("invalid count prediction")
    return counts, dict(zip(basis.basis_ids, estimate.basis_activity_bq / 1e6, strict=True)), "ok"


def analyze(row):
    if not row["success"]:
        yield dict(case=row["case"], model=row["mode"], status="incomplete trajectory")
        return
    if not row["portable"] or row["policy"] != "count_feedback":
        raise ValueError("use only stationary portable trials")
    removed = 0.0
    for n, fit in enumerate([row["initial_fit"], *(d["public_fit"] for d in row["decisions"])]):
        obs = row["windows"][n]
        duration = np.asarray(fit["duration_s"], dtype=float)
        np.testing.assert_allclose(duration, obs["end_s"] - obs["start_s"], atol=1e-6, rtol=0)
        np.testing.assert_allclose(duration, 20, atol=1e-6, rtol=0)
        y = np.asarray(fit["counts"])
        sensors = fit["detectors"]
        if len(sensors) != 6 or len(set(sensors)) != 6 or y.shape != (6,):
            raise ValueError("missing detector window")
        for field, name in (("R", "RemoteDeconRoom"), ("W", "NorthWest")):
            if y[sensors.index("/World/DetectorStations/" + name)] != obs[field]:
                raise ValueError("observation order mismatch")
        sites = np.arange(len(fit["sources"]))
        bare = np.array([i for i in sites if fit["sources"][i] != BAY])
        if set(fit["sources"]) != ({WALL, WIPES, BAY} if n else {WALL, BAY}):
            raise ValueError("unexpected public response columns")
        active = dict(zip(fit["sources"], np.array(fit["activity_bq"]) / 1e6, strict=True))
        detectors = np.arange(6)
        _, omitted, status = predict(fit, bare, detectors, duration)
        # The following reference quantities are used only for post-run scoring.
        if n:
            removed += (row["decisions"][n - 1]["removed_bq"] or 0.0) / 1e6
        result = dict(
            case=row["case"],
            model=row["mode"],
            window=n,
            status=status,
            wall_MBq=20.0 - removed,
            wipes_MBq=removed,
            bay_MBq=50.0,
            fitted_wall=active[WALL],
            fitted_wipes=active.get(WIPES),
            fitted_bay=active[BAY],
            omitted_wall=omitted[WALL] if omitted else None,
            omitted_wipes=omitted.get(WIPES) if omitted else None,
        )
        yield from held_out(fit, result, bare)


def held_out(fit, result, bare, previous=None):
    sensors = fit["detectors"]
    detectors = np.arange(len(sensors))
    sites = np.arange(len(fit["sources"]))
    duration = np.asarray(fit["duration_s"])
    for k, name in enumerate(sensors):
        excluded = detectors[detectors != k]
        entry = dict(result, held_out=name.rsplit("/", 1)[-1], measured=fit["counts"][k])
        for label, subset in (("omitted", bare), ("fitted", sites)):
            expected, _, flag = predict(fit, subset, excluded, duration)
            entry[label + "_status"] = flag
            entry[label + "_counts"] = expected[k] if flag == "ok" else None
        if previous is not None:
            history = [exposure(row, sites, excluded, row["duration_s"]) for row in previous]
            expected, _, flag = predict(fit, sites, excluded, duration, history=history)
            entry["pooled_status"] = flag
            entry["pooled_counts"] = expected[k] if flag == "ok" else None
        yield entry


def handling(record):
    """Evaluate a known case midpoint during relocation, outside the count study."""
    if not record["success"] or len(record["operations"]) != 8:
        raise ValueError("expected one complete eight-command recording")
    previous = []
    end = -np.inf
    for n, op in enumerate(record["operations"], 1):
        fit = op["public_fit"]
        obs = {r["detector_path"]: r for r in op["observations"]}
        ids = fit["detectors"]
        if len(op["observations"]) != 6 or len(obs) != 6 or len(ids) != 6 or set(obs) != set(ids):
            raise ValueError("missing handling observation")
        np.testing.assert_array_equal(fit["counts"], [obs[k]["counts"] for k in ids])
        duration = np.asarray(fit["duration_s"])
        np.testing.assert_array_equal(duration, [obs[k]["duration_s"] for k in ids])
        windows = {(r["started_sim_s"], r["completed_sim_s"]) for r in obs.values()}
        if len(windows) != 1 or not all(r.get("complete", True) for r in obs.values()):
            raise ValueError("expected one complete window at all six counters")
        start, stop = windows.pop()
        if not end <= start < stop or not op["start_s"] <= start < stop <= op["end_s"] + 1e-6:
            raise ValueError("handling observations overlap or fall outside their operation")
        if "fit_windows" in fit:
            if not op["start_s"] <= op["action_end_s"] <= start + 1e-6:
                raise ValueError("measurement must follow physical operation completion")
            np.testing.assert_allclose(fit["window_s"], [start, stop], atol=1e-6, rtol=0)
        np.testing.assert_allclose(duration, stop - start, atol=1e-6, rtol=0)
        end = stop
        if n == 4:
            if not op["id"].startswith("decon-"):
                raise ValueError("expected a wipe before the fourth window")
            previous.clear()
        if previous and (
            previous[-1]["detectors"] != ids or previous[-1]["sources"] != fit["sources"]
        ):
            raise ValueError("source or detector order changed in a pooled interval")
        if set(fit["sources"]) != ({WALL, CASE} if n < 4 else {WALL, WIPES, CASE}):
            raise ValueError("unexpected handling templates")
        bare = np.array([j for j, k in enumerate(fit["sources"]) if k != CASE])
        _, omitted, status = predict(fit, bare, np.arange(6), duration)
        detectors = np.arange(6)
        sites = np.arange(len(fit["sources"]))
        _, active, single_status = predict(fit, sites, detectors, duration)
        history = [exposure(row, sites, detectors, row["duration_s"]) for row in previous]
        _, pooled, pooled_status = predict(fit, sites, detectors, duration, history=history)
        if (single_status, pooled_status) != ("ok", "ok"):
            raise ValueError("could not refit the public handling observations")
        if "fit_windows" in fit and fit["fit_windows"] != len(history) + 1:
            raise ValueError("live fit did not reset at the declared activity change")
        live = pooled if "fit_windows" in fit else active
        np.testing.assert_allclose(
            [live[k] for k in fit["sources"]],
            np.array(fit["activity_bq"]) / 1e6,
            rtol=1e-5,
            atol=0.0001,
        )
        inventory = op["inventory"]
        result = dict(
            case=op["id"],
            model="handling",
            window=n,
            status=status,
            wall_MBq=inventory[WALL]["bq"] / 1e6,
            wipes_MBq=inventory.get(WIPES, {}).get("bq", 0) / 1e6,
            carrier_MBq=inventory["/World/HiddenContaminatedDrum"]["bq"] / 1e6,
            fitted_wall=active[WALL],
            fitted_wipes=active.get(WIPES),
            fitted_carrier=active[CASE],
            pooled_wall=pooled[WALL],
            pooled_wipes=pooled.get(WIPES),
            pooled_carrier=pooled[CASE],
            pooled_windows=len(history) + 1,
            omitted_wall=omitted[WALL] if omitted else None,
            omitted_wipes=omitted.get(WIPES) if omitted else None,
            correlation=fit["max_abs_fit_correlation"],
            precision=fit["precision"],
        )
        yield from held_out(fit, result, bare, previous)
        previous.append(fit)


def summarize(data):
    for name, block in data.groupby("model"):
        if name == "handling":
            print("One handling demonstration,", block.window.nunique(), "measurement windows")
        else:
            print(
                name,
                "completed trajectories / attempts",
                block.loc[block.status != "incomplete trajectory", "case"].nunique(),
                block["case"].nunique(),
            )
        if "measured" not in block or not block.measured.notna().any():
            continue
        usable = block[block.fitted_status.eq("ok") & block.omitted_status.eq("ok")]
        methods = ["omitted", "fitted"]
        if name == "handling" and "pooled_status" in block:
            usable = usable[usable.pooled_status.eq("ok")]
            methods.append("pooled")
        unique = block[block.status.eq("ok")].drop_duplicates(["case", "window"])
        print(
            name,
            "status by window",
            block.drop_duplicates(["case", "window"]).status.value_counts().to_dict(),
        )
        print("Paired held-out predictions", len(usable), "of", block.measured.count())
        for k in methods:
            error = abs(usable[k + "_counts"] - usable.measured)
            print(
                k,
                "count MAE, median, max",
                np.round([error.mean(), error.median(), error.max()], 3),
            )
            print("By detector", error.groupby(usable.held_out).mean().round(3).to_dict())
            nuisance = "carrier" if name == "handling" else "bay"
            for site in ("wall", "wipes", nuisance):
                if k == "omitted" and site == nuisance:
                    continue
                residual = abs(unique[k + "_" + site] - unique[site + "_MBq"])
                print(
                    k,
                    site,
                    "MAE, max MBq",
                    np.round([residual.mean(), residual.max()], 4),
                    "by window",
                    residual.groupby(unique.window).mean().round(4).to_dict(),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--handling", type=Path, help="refit the compact moving-case GUI record")
    source.add_argument(
        "--trials", nargs="+", type=Path, help="run refits from portable live records"
    )
    args = parser.parse_args()
    if args.handling:
        pd.DataFrame(handling(json.loads(args.handling.read_bytes()))).to_csv(
            args.table, index=False, float_format="%.11g"
        )
    if args.trials:
        results = [
            r for f in args.trials for row in json.loads(f.read_bytes()) for r in analyze(row)
        ]
        table = pd.DataFrame(results)
        table.to_csv(args.table, index=False, float_format="%.11g")
    summarize(pd.read_csv(args.table))
