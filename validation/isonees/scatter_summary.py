"""Reproduce the ISONEES scatter results from the compact score tables.

No transport is run here. The experimental unit for uncertainty estimates is
an independent random stream. Stations, interventions sharing a stream and
repeated measurements on one geometry are not independent replicates.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
DATA = HERE
R, W = 4, 2
ROOM = tuple((p, s) for p in ("open", "covered") for s in ("wall", "store", "raised"))
FACILITY = (("open", "initial"), ("open", "final"))
COLUMNS = ["uncollided", "below80", "from80", "from300", "from600", "area0", "area2"]
BATCHES = 6
NOMINAL = "nominal-count_feedback-00317"
SEEDS = [7201151 + 1009 * i for i in range(BATCHES)]


def load(name):
    root = HERE if name == "geant4_slabs" else DATA
    return pd.read_csv(root / (name + ".csv"))


def scores(frame):
    values = frame.copy()
    if "geant4" in values:
        if not values["geant4"].eq(1121).all():
            raise ValueError("unexpected reference version")
        values[COLUMNS] = values[COLUMNS].mul(1e6 / values.histories, axis=0)
    values["entries"] = values[COLUMNS[1:5]].sum(axis=1)
    values["scattered"] = values.entries - values.uncollided
    values["folded"] = values.area0 + values.area2
    if (
        not np.isfinite(values[COLUMNS]).all().all()
        or values[COLUMNS].min().min() < 0
        or values.scattered.min() < -1e-6
    ):
        raise ValueError("invalid spectral scores")
    return values


def cube(frame, key, states=ROOM):
    """Batch by state by probe. Pair independent reference batches by index."""
    output = []
    for port, source in states:
        subset = frame[(frame.port == port) & (frame.source == source)]
        table = subset.pivot(index="seed", columns="station", values=key).sort_index()
        if (
            table.shape != (BATCHES, 18)
            or table.columns.tolist() != list(range(18))
            or not np.isfinite(table.values).all()
        ):
            raise ValueError(f"incomplete {source}/{port} panel")
        output.append(table.values)
    return np.stack(output, axis=1)


def normalized_l1(model, reference):
    """Absolute discrepancy relative to total absolute reference signal, in percent."""
    return 100 * np.sum(np.abs(model - reference)) / np.sum(np.abs(reference))


def interval(values, *, batches=BATCHES):
    """Pointwise two-sided 95% Monte Carlo intervals over the planned streams."""
    values = np.asarray(values)
    if batches < 2 or values.shape[0] != batches:
        raise ValueError("unexpected number of replicates")
    half = t.ppf(0.975, batches - 1) * values.std(axis=0, ddof=1) / np.sqrt(batches)
    return values.mean(axis=0), half


def holm_changes(batch_changes, *, identical=None):
    """Adjust two-sided batch t tests together, retaining shared-state zeros."""
    x = np.asarray(batch_changes)
    if x.ndim < 2 or not x.size or x.shape[0] != BATCHES or not np.isfinite(x).all():
        raise ValueError("expected finite contrasts in each transport batch")
    sd = x.std(axis=0, ddof=1)
    same = np.zeros(sd.shape, dtype=bool) if identical is None else np.asarray(identical, bool)
    if same.shape != sd.shape or np.any(x[:, same] != 0):
        raise ValueError("identical physical states must share all scores")
    if not (sd[~same] > 0).all():
        raise ValueError("a batch t test requires nonzero variation")
    # An identical endpoint has exactly zero difference. Keep p=1 in
    # the full family, without estimating a variance from zeros.
    stat = np.zeros_like(sd, dtype=float)
    np.divide(x.mean(axis=0) * np.sqrt(BATCHES), sd, out=stat, where=~same)
    p = 2 * t.sf(np.abs(stat).ravel(), BATCHES - 1)
    order = np.argsort(p)
    corrected = np.empty_like(p)
    corrected[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return corrected.reshape(stat.shape)


def transport_signs(batch_changes):
    """Holm-adjust the spatial means across pairs and both transport modes."""
    x = np.asarray(batch_changes)
    if x.ndim != 3 or x.shape[:2] != (BATCHES, 2):
        raise ValueError("expected batches by transport modes by unique pairs")
    corrected = holm_changes(x)
    print(
        "Geant4 Holm tests, adjusted p < 0.05",
        int((corrected < 0.05).sum()),
        "of",
        corrected.size,
        "max",
        round(corrected.max(), 6),
    )
    return corrected


def report(title, delta):
    y = np.column_stack((delta[:, R], delta[:, W], delta.mean(axis=1)))
    v, h = interval(y)
    print(f"{title:28s}  R, W, mean", np.round(v, 4), "+/-", np.round(h, 4))


def elapsed(frame):
    each = frame.loc[frame.station == 0]
    if "source" in each and {"wall", "store"}.issubset(set(each.source)):
        pair = each.loc[(each.port == "open") & each.source.isin(["wall", "store"])]
        seconds = pair.sort_values(["source", "seed"]).wall_s.to_numpy().reshape(2, BATCHES)
        print(
            "Median single-worker time per open wall-plus-store pair (s)",
            round(np.median(seconds.sum(axis=0)), 4),
        )
    print(
        "Solves, photons, median wall and CPU seconds",
        len(each),
        int(each.histories.sum()),
        round(each.wall_s.median(), 6),
        round(each.cpu_s.median(), 6),
    )
    print("Elapsed seconds, 25th and 75th percentiles", np.percentile(each.wall_s, [25, 75]))


def channel_weight(frame):
    """Transfer-only contrast before electronics, for fractional low-bin weight."""
    low, high = (cube(frame, key) for key in ("area0", "area2"))
    for j in (1, 2, 4, 5):
        base = 0 if j < 3 else 3
        a = (low[:, j] - low[:, base]).mean(axis=1)
        b = (high[:, j] - high[:, base]).mean(axis=1)
        threshold = -b.mean() / a.mean()
        midpoint, half = interval(b + 0.5 * a)
        crossing = round(threshold, 4) if 0 <= threshold <= 1 else "none"
        print(
            ROOM[j],
            "fractional-bin crossover",
            crossing,
            "g=0.5",
            round(midpoint, 4),
            "+/-",
            round(half, 4),
        )


def rooms():
    solver = scores(load("room_solver"))
    fine = scores(load("geant4_fine"))
    coarse = scores(load("geant4_coarse"))
    print("Two-room Geant4 production cuts: 0.70, 0.01 mm")
    for label, reference in (("coarse", coarse), ("fine", fine)):
        elapsed(reference)
        channel_weight(reference)
        for observable in ("uncollided", "from600", "entries", "folded"):
            data = cube(reference, observable)
            report(label + " " + observable, data[:, 1] - data[:, 0])
        print("Mean below 80 keV, open store", cube(reference, "below80")[:, 1].mean())
    for requested, run in solver.groupby("requested"):
        print("Minimum histories per solve", requested)
        elapsed(run)
        for key in ("entries", "scattered", "area0", "area2", "from600", "folded"):
            prediction = cube(run, key)
            baseline = cube(run, "uncollided")
            ref = cube(fine, key).mean(axis=0)
            estimated = prediction.mean(axis=0)
            errors = [normalized_l1(p, ref) for p in prediction]
            print(
                key,
                "one batch median, six-batch mean L1 (%)",
                np.round([np.median(errors), normalized_l1(estimated, ref)], 4),
            )
            if key in ("entries", "folded"):
                print(
                    "    Direct control, pooled L1 (%)",
                    round(normalized_l1(baseline.mean(axis=0), ref), 4),
                )
                print(
                    "    State L1 (%)",
                    np.round([normalized_l1(a, b) for a, b in zip(estimated, ref, strict=True)], 3),
                )
                print(
                    "    State means",
                    np.round(estimated.mean(axis=1), 4),
                    "Geant4",
                    np.round(ref.mean(axis=1), 4),
                )
                print(
                    "    Absolute errors averaged over stations",
                    np.round(np.abs(estimated - ref).mean(axis=1), 5),
                )
        if requested == 32768:
            channel_weight(run)
            for state in (1, 2, 4, 5):
                for label, frame in (("G4", fine), ("solver", run)):
                    for key in ("uncollided", "entries", "folded"):
                        data = cube(frame, key)
                        report(
                            f"{ROOM[state][0]} {ROOM[state][1]} {label} {key}",
                            data[:, state] - data[:, 0 if state < 3 else 3],
                        )
            for key in ("area0", "area2", "below80", "from80", "from300", "from600"):
                for label, frame in (("G4", fine), ("solver", run)):
                    d = cube(frame, key)
                    report(f"{label} open {key}", d[:, 1] - d[:, 0])
            holdout = cube(fine, "folded").mean(axis=0)[[2, 5]]
            actual = cube(run, "folded").mean(axis=0)[[2, 5]]
            print("Raised pooled L1 (%)", normalized_l1(actual, holdout))
            print("Below 80 keV, open store", cube(run, "below80")[:, 1].mean())
            print(
                "Reference half-sample disparity (%)",
                normalized_l1(
                    cube(fine, "folded")[:3].mean(axis=0), cube(fine, "folded")[3:].mean(axis=0)
                ),
            )


def replay():
    runs = load("replay")
    print("Recorded states, 74 tagged solids")
    if not runs.geometries.eq(74).all():
        raise ValueError("unexpected number of USD geometries")
    for name, g in runs.groupby("model"):
        if g.duplicated(["key", "transport_seed"]).any() or g.key.nunique() != 24:
            raise ValueError("missing or duplicate evaluation")
        if name == "primary_only":
            print("Max reconstruction discrepancy (cps)", g.max_abs_vs_archive_cps.max())
        elif not (g.groupby("key").transport_seed.apply(lambda s: sorted(s) == SEEDS)).all():
            raise ValueError("unmatched transport random streams")
        d = g.groupby("key").mean(numeric_only=True)
        d["delta_pct"] = 100 * (d.post_cps / d.pre_cps - 1)
        d["crossing"] = -d.R_cps / (d.W_cps - d.R_cps)
        d["D20"] = 0.8 * (d.R1_gross_cps - d.R0_gross_cps) + 0.2 * (d.W1_gross_cps - d.W0_gross_cps)
        print(
            name,
            len(g),
            "individual contrasts below zero",
            (g.delta_cps < 0).sum(),
            "R target met on expected rates",
            (d.R1_gross_cps <= 0.8 * d.R0_gross_cps).sum(),
        )
        print(
            d[["delta_pct", "delta_cps", "R_cps", "W_cps", "crossing", "D20"]]
            .agg(["min", "max"])
            .round(5)
        )
        print(
            "Nominal",
            d.loc[
                NOMINAL, ["pre_cps", "post_cps", "delta_cps", "R_cps", "W_cps", "crossing", "D20"]
            ]
            .round(5)
            .values,
        )
        if name == "multiple_scatter":
            print(
                "Gross ratio, low efficiency feedback seed 317",
                d.loc["low_efficiency-count_feedback-00317", "R1_gross_cps"]
                / d.loc["low_efficiency-count_feedback-00317", "R0_gross_cps"],
            )
            upper = max(sum(interval(group.delta_cps)) for _, group in g.groupby("key"))
            print("Largest upper endpoint of pointwise 95% interval on mean change", upper)


def facility_values():
    """Return two-state source rates including dead time, in counts per second."""
    ref = scores(load("geant4_facility"))
    sample = load("nominal_stations")
    old = sample[sample.model == "primary_only"].sort_values("station")
    if old.station.tolist() != list(range(18)):
        raise ValueError("missing archived measurement positions")
    result = {"primary_only": old[["pre_cps", "post_cps"]].to_numpy().T[None, :, :]}
    for key in ("multiple_scatter", "direct"):
        rows = sample[sample.model == key]
        pair = []
        for col in ("pre_cps", "post_cps"):
            table = rows.pivot(index="transport_seed", columns="station", values=col)
            if table.index.tolist() != SEEDS or table.columns.tolist() != list(range(18)):
                raise ValueError("station/seed mismatch")
            pair.append(table.values)
        result[key] = np.stack(pair, axis=1)
    for key in ("uncollided", "folded"):
        # Same synthetic counter and retained activity as the nominal robot run.
        signal = cube(ref, key, FACILITY) * (70e6 * 0.851 * 75e-6 / (1e6 * np.pi * 0.038**2))
        result["geant_" + key] = signal / (1 + 1e-6 * (signal + 2))
    return result


def facility_timing(values):
    reference = values["geant_folded"].mean(axis=0)
    for n, batch in load("facility_solver").groupby("requested"):
        print("Single-worker cold solves, minimum paths per object", n)
        elapsed(batch)
        paired = np.stack(
            [
                batch[batch.state == label]
                .pivot(index="seed", columns="station", values="source_cps")
                .sort_index()
                .values
                for label in ("initial", "final")
            ],
            axis=1,
        )
        if n == 32768:
            np.testing.assert_allclose(paired, values["multiple_scatter"], rtol=1e-8, atol=1e-12)
        report("  Nominal difference", paired[:, 1] - paired[:, 0])
        print(
            "  Single batch median and pooled L1 (%)",
            np.median([normalized_l1(row, reference) for row in paired]),
            normalized_l1(paired.mean(axis=0), reference),
        )


def facility():
    print("Full nominal endpoint comparison")
    tallies = load("geant4_facility")
    elapsed(tallies)
    values = facility_values()
    facility_timing(values)
    ref = values["geant_folded"].mean(axis=0)
    for name, s in values.items():
        delta = s[:, 1] - s[:, 0]
        if name != "primary_only":
            report(name, delta)
        else:
            print(name, "original deterministic model")
        print(
            "   Means (cps)",
            s.mean(axis=(0, 2)).round(5),
            "endpoint and contrast L1 (%)",
            round(normalized_l1(s.mean(axis=0), ref), 3),
            round(normalized_l1(delta.mean(axis=0), ref[1] - ref[0]), 3),
        )
        mean = delta.mean(axis=0)
        if name != "primary_only":
            print(
                "   D(0.20) [mean, 95% half-width]",
                np.round(interval((0.8 * delta[:, R] + 0.2 * delta[:, W]) / (1 + 2e-6)), 4),
            )
        print(
            "   Absolute error in cps (mean, maximum)",
            np.abs(s.mean(axis=0) - ref).mean(),
            np.abs(s.mean(axis=0) - ref).max(),
        )
        print("   Crossing (%)", round(-100 * mean[R] / (mean[W] - mean[R]), 2))
    print(
        "Direct control vs uncollided reference L1 (%)",
        normalized_l1(values["direct"].mean(axis=0), values["geant_uncollided"].mean(axis=0)),
    )

    # The direct and complete counterfactuals use different live fractions.
    # Invert each one before subtracting to isolate the scattered signal.
    def incident(name):
        s = values[name]
        return s * (1 + 2e-6) / (1 - 1e-6 * s)

    model = incident("multiple_scatter") - incident("direct")
    reference = incident("geant_folded") - incident("geant_uncollided")
    print(
        "Scattered signal before dead time, L1 (%)",
        normalized_l1(model.mean(axis=0), reference.mean(axis=0)),
    )
    for label, data in (("Solver", model), ("Geant4", reference)):
        report(label + " scattered", data[:, 1] - data[:, 0])
    residual = values["multiple_scatter"] - values["geant_folded"]
    print(
        "Mean change discrepancy in cps and 95% half-width",
        np.round(interval((residual[:, 1] - residual[:, 0]).mean(axis=1)), 5),
    )
    absolute = np.abs(residual.mean(axis=0))
    relative = np.divide(absolute, ref, out=np.zeros_like(absolute), where=ref > 0)
    i, j = np.unravel_index(relative.argmax(), ref.shape)
    state = FACILITY[i][1]
    hits = tallies.loc[(tallies.source == state) & (tallies.station == j), "hit_histories"]
    print(
        "Largest relative difference at a nonzero reference rate",
        state,
        j,
        round(relative[i, j] * 100, 3),
        "%",
        round(absolute[i, j], 5),
        "cps, Geant4 hit histories",
        hits.sum(),
    )


def slabs():
    g = load("geant4_slabs").groupby("case").mean(numeric_only=True)
    m = load("slab_solver").groupby("case").mean(numeric_only=True)
    print("Slab comparison against historical total entries")
    error = 100 * (m.total_cps / g.total_cps - 1)
    print(
        pd.DataFrame(
            {"ref": g.total_cps, "legacy": g.legacy_cps, "solver": m.total_cps, "err_pct": error}
        )
        .round(3)
        .to_string()
    )
    main = g.thickness_mm < 50
    print(
        "Mean absolute percent discrepancy over nine cases",
        100 * np.abs(g.legacy_cps[main] / g.total_cps[main] - 1).mean(),
        error[main].abs().mean(),
    )
    solver = load("lead_solver")
    for filename in ["lead_solver", "geant4_lead_coarse", "geant4_lead_fine"]:
        d = scores(load(filename))
        array = d.pivot(index="seed", columns="station", values="entries").values * 8.51
        avg, half = interval(array)
        if filename == "lead_solver":
            model = avg
        print(
            filename,
            "1 m",
            round(avg[4], 4),
            "+/-",
            round(half[4], 4),
            "profile L1 (%)",
            normalized_l1(model, avg),
        )
    if not solver.loc[solver.station == 4, "range_m"].eq(1.0).all():
        raise ValueError("lead profile ordering")


def main():
    global DATA
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE, help="computed score directory")
    DATA = parser.parse_args().directory
    rooms()
    facility()
    replay()
    slabs()
    print("Independent aperture integral, errors in percentage points")
    print(load("aperture").round(6).to_string(index=False))
    print("CAD update medians over seeds")
    for name in ("cad_updates", "cad_wall"):
        print(name)
        print(load(name).median().round(4).to_string())


if __name__ == "__main__":
    main()
