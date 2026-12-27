"""Offline summaries of penetration, energy sweep and laboratory validation.

Read only archived numeric results. All path calculations and Geant4 response
generation are separate, explicit simulation-host operations.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from energy_sweep import GAUGES, PENETRATION, SLABS, E
from scatter_summary import HERE, normalized_l1, scores
from scipy.stats import t

CATEGORIES = ("below80", "from80", "from300", "from600")
WEAK = ("slab", "store", "raised")


def moments(array):
    n = len(array)
    if n < 2 or not np.isfinite(array).all():
        raise ValueError("finite independent batches are required")
    half = t.ppf(0.975, n - 1) * np.std(array, axis=0, ddof=1) / np.sqrt(n)
    return np.mean(array, axis=0), half


def stations(frame, column, batches):
    a = frame.pivot(index="seed", columns="station", values=column)
    if a.columns.tolist() != list(range(18)) or a.shape != (batches, 18):
        raise ValueError("incomplete station panel")
    x = a.to_numpy()
    if not np.isfinite(x).all() or x.min() < 0:
        raise ValueError("invalid photon response")
    return x


def pilot_summary(ordinary, composite, cone):
    out = []
    for source in (ordinary, composite, cone):
        df = scores(pd.read_csv(source))
        if not df.histories.eq(65536).all():
            raise ValueError("unexpected sampling comparison")
        for case in WEAK:
            fraction = 0.4 if source == composite or (source == cone and case == "slab") else 0.0
            angle = {"slab": 30, "store": 48, "raised": 65}[case] if source == cone else 0
            subset = df.loc[df.source == case]
            key = "entries" if case == "slab" else "folded"
            a = stations(subset, key, 24)
            meta = subset.loc[subset.station == 0].sort_values("seed")
            for (_, r), values in zip(meta.iterrows(), a, strict=True):
                out.append(
                    [
                        case,
                        fraction,
                        angle,
                        0.4 if angle else 0.0,
                        r.seed,
                        r.histories,
                        values.mean(),
                        r.collisions,
                        r.cpu_s,
                    ]
                )
    return pd.DataFrame(
        out,
        columns=[
            "source",
            "first_flight_bias",
            "cone_half_angle_deg",
            "cone_fraction",
            "seed",
            "histories",
            "mean_per_million",
            "collisions",
            "cpu_s",
        ],
    )


def sampling(folder):
    study = pd.read_csv(folder / "flight_sampling.csv")
    print("Pilot, standard deviation across 24 streams of the 18-station mean per million")
    print(
        study.groupby(["source", "first_flight_bias", "cone_half_angle_deg"]).mean_per_million.agg(
            ["mean", "std"]
        )
    )
    for source, n, start, family in (
        ("cone_streams", 96, 39_300_037, 1),
        ("cone_confirmation", 512, 40_100_041, 3),
    ):
        pairs = pd.read_csv(folder / f"{source}.csv")
        print(n, "independent pairs at 4,096 histories, reference / cone. 95% family size", family)
        for i, case in enumerate(WEAK):
            part = pairs[pairs.source == case]
            x = part.pivot(index="seed", columns="cone_fraction", values="mean_per_million")
            np.testing.assert_array_equal(x.index, start + i + 1013 * np.arange(n))
            if (
                x.columns.tolist() != [0.0, 0.4]
                or not part.histories.eq(4096).all()
                or not np.isfinite(x).all().all()
            ):
                raise ValueError("incomplete sampling comparison")
            cpu = part.groupby("cone_fraction").cpu_s.mean()
            effort = cpu * x.var()
            diff = x[0.4] - x[0.0]
            half = t.ppf(1 - 0.025 / family, n - 1) * diff.sem()
            print(
                case,
                "mean",
                x.mean().round(5).to_list(),
                "sd",
                x.std().round(5).to_list(),
                "mean CPU s",
                cpu.round(5).to_list(),
                "variance times CPU ratio",
                round(effort.iloc[1] / effort.iloc[0], 4),
                "paired difference and half width",
                np.round([diff.mean(), half], 5),
            )


def axial_components(folder, standard, cone, reference):
    """Replace only the reference direct score by its independent integral.

    Uncollided rays cross each transparent sphere at most once, so the
    uncollided history tally equals the direct entry tally here. Retain
    every simulated re-entry after collision. No change to the production
    solver, to the analog headline comparison or to its sample counts.
    """
    geometry = pd.read_csv(folder / "lead_axial.csv").sort_values("station")
    np.testing.assert_array_equal(geometry.station, np.arange(18))
    np.testing.assert_allclose(geometry.range_m, 0.6 + np.arange(18) / 10)
    analytical = geometry.g4_integral.to_numpy()
    simulated = stations(reference, "uncollided", 12)
    analog = stations(reference, "entries", 12)
    indirect = analog - simulated
    corrected = indirect + analytical
    if (indirect < -1e-10).any() or (analytical <= 0).any():
        raise ValueError("inconsistent primary subtraction")
    print("50 mm Pb, direct and indirect Geant4 entries", end=" ")
    print(np.rint([simulated.sum() * 90, indirect.sum() * 90]).astype(int))
    print(
        "  Analog direct minus analytic per million, mean and half-width",
        np.round(moments((simulated - analytical).mean(1)), 6),
    )
    print(
        "  Reference with integrated direct, first six vs last six L1 %",
        round(normalized_l1(corrected[:6].mean(0), corrected[6:].mean(0)), 4),
    )
    for tag, frame in (("ordinary directions", standard), ("cone", cone)):
        primary = stations(frame, "uncollided", 12)
        np.testing.assert_allclose(primary[0], geometry.native, atol=1e-11, rtol=1e-10)
        all_scores = stations(frame, "entries", 12)
        scattered = all_scores - primary
        print(
            " ",
            tag,
            "L1 % integrated direct + simulated scatter, scatter alone",
            np.round(
                [
                    normalized_l1(all_scores.mean(0), corrected.mean(0)),
                    normalized_l1(scattered.mean(0), indirect.mean(0)),
                ],
                4,
            ),
        )
        print("  Mean residual and half-width per million, all / scattered")
        print(
            np.round(
                [moments(v.mean(1)) for v in (all_scores - corrected, scattered - indirect)], 6
            )
        )


def conditional_shields(folder, channel, histories):
    """Independent check of low-count positions in the 90-million reference.

    No efficiency or coefficient fitting. Use the same two physical scores
    as weak(). Only the fresh analog and conditioned estimates share tracks.
    """
    reference, native, focused, rayleigh = [
        scores(pd.read_csv(folder / f"{stem}.csv"))
        for stem in ("geant4_weak", "weak_solver", "weak_focused", "weak_rayleigh")
    ]
    if not reference.histories.eq(90_000_000).all():
        raise ValueError("expected the high-statistics Geant4 reference")
    analog, direct, scattered, secondary = [
        channel(name) * (1e6 / histories)
        for name in ("analog_score", "direct", "scattered", "secondary_score")
    ]
    hits = channel("analog_hits")
    np.testing.assert_allclose(analog[:, 0], hits[:, 0] * (1e6 / histories))
    conditional = direct + scattered + secondary
    work = np.isin(np.arange(18), [4, 12, 13, 14, 15, 16, 17])
    records = []
    for j, case in enumerate(WEAK):
        rate = "entries" if case == "slab" else "folded"
        old, plain, cone, extra = [
            stations(table[table.source == case], rate, 12)
            for table in (reference, native, focused, rayleigh)
        ]
        mask = {"all": np.ones(18, dtype=bool)}
        if case != "slab":
            mask.update(work=work, storage=~work)
        for region, keep in mask.items():
            current = conditional[:, j, keep]
            ref = current.mean(0)
            print(
                case,
                region,
                "ordinary entries",
                hits[:, j, keep].sum(),
                "secondary first flights",
                channel("secondary_hits")[:, j, keep].sum(),
                "mean secondary score",
                round(secondary[:, j, keep].mean(), 6),
            )
            panels = {
                "90M analog": old,
                "20M analog": analog[:, j],
                "20M conditioned": conditional[:, j],
                "solver": plain,
                "solver with cone": cone,
                "solver with cone and phase": extra,
            }
            for name, panel in panels.items():
                x = panel[:, keep]
                mean, half = moments(x.mean(1))
                diff, width = moments((x - current).mean(1))
                discrepancy = normalized_l1(x.mean(0), ref) if ref.sum() > 0 else np.nan
                nonzero = np.count_nonzero(x.sum(1))
                if nonzero < 6 or half == 0:
                    half = width = np.nan
                if np.count_nonzero(current.sum(1)) < 6 or width == 0:
                    width = np.nan
                records.append(
                    [
                        case,
                        region,
                        name,
                        nonzero,
                        mean,
                        half,
                        diff,
                        width,
                        discrepancy,
                        abs(x.mean(0) - ref).max(),
                    ]
                )
                print(
                    " ",
                    name,
                    "mean, half, diff, half, L %",
                    np.round([mean, half, diff, width, discrepancy], 6),
                )
        if case == "slab":
            analytical = pd.read_csv(folder / "lead_axial.csv").sort_values("station")
            exact = analytical.g4_integral.to_numpy()
            print(
                "  Geant4 aimed direct minus integrated, per million",
                np.round(moments((direct[:, 0] - exact).mean(1)), 6),
            )
            substitute = exact + scattered[:, 0] + secondary[:, 0]
            for label, field in (
                (
                    "independent",
                    old - stations(reference[reference.source == case], "uncollided", 12),
                ),
                (
                    "same histories",
                    analog[:, 0] - channel("analog_direct")[:, 0] * (1e6 / histories),
                ),
            ):
                print(
                    "  Analog minus conditional, indirect only",
                    label,
                    np.round(moments((field - scattered[:, 0] - secondary[:, 0]).mean(1)), 6),
                )
            for name, field in (("plain", plain), ("cone", cone), ("cone and phase", extra)):
                print(
                    "  Integrated Geant4 direct plus conditional scatter",
                    name,
                    "L% and mean residual per million ± half width",
                    round(normalized_l1(field.mean(0), substitute.mean(0)), 4),
                    np.round(moments((field - substitute).mean(1)), 6),
                )
    pd.DataFrame(
        records,
        columns=[
            "source",
            "region",
            "calculation",
            "nonzero_batches",
            "mean_per_million",
            "half95",
            "difference",
            "difference_half95",
            "L1_pct",
            "max_abs_per_million",
        ],
    ).to_csv(folder / "shield_comparison.csv", index=False, float_format="%.10g")


def profiles(study, case, histories, start, count, fraction=0.4):
    j = WEAK.index(case)
    d = study[
        (study.source == case) & (study.cone_fraction == fraction) & (study.histories == histories)
    ].sort_values("seed")
    np.testing.assert_array_equal(d.seed, start + 1013 * np.arange(count) + j)
    values = d[[f"score_{i}" for i in range(18)]].to_numpy()
    if (
        not d.first_flight_bias.eq(fraction if j == 0 else 0).all()
        or not d.cone_half_angle_deg.eq([30, 48, 65][j] if fraction else 0).all()
        or not np.isfinite(values).all()
        or values.min() < 0
        or not np.isfinite(d.cpu_s).all()
        or d.cpu_s.min() <= 0
    ):
        raise ValueError("unexpected single-solve settings or scores")
    return values, 1000 * d.cpu_s.to_numpy()


def individual(folder):
    """Score each single solve, before averaging any production predictions."""
    trial = pd.read_csv(folder / "single_profiles.csv")
    g4 = scores(pd.read_csv(folder / "geant4_weak.csv"))
    deep = scores(pd.read_csv(folder / "weak_focused.csv"))
    settings = [(0.0, 4096), (0.4, 4096), (0.4, 32768), (0.4, 131072)]
    if len(trial) != 128 * len(settings) * len(WEAK):
        raise ValueError("incomplete single-solve study")
    print("Per solve: median CPU ms, 18-point L1 median/p90, mean deviation median/p90,")
    print("18-point L1 vs independent high-history native results median/p90, pooled L1")
    for source in WEAK:
        measure = "entries" if source == "slab" else "folded"
        reference, limiting = [
            stations(d[d.source == source], measure, 12).mean(0) for d in (g4, deep)
        ]
        for fraction, histories in settings:
            scores_18, cpu = profiles(trial, source, histories, 212000023, 128, fraction)
            l1 = 100 * abs(scores_18 - reference).sum(1) / reference.sum()
            mean = 100 * abs(scores_18.mean(1) / reference.mean() - 1)
            internal = 100 * abs(scores_18 - limiting).sum(1) / limiting.sum()
            print(
                source,
                fraction,
                histories,
                round(np.median(cpu), 2),
                np.quantile([l1, mean, internal], [0.5, 0.9], axis=1).T.round(3).tolist(),
                round(normalized_l1(scores_18.mean(0), reference), 3),
            )


def paired_profiles(tables, case, histories, start, count, reference):
    """Compare the same launch streams, conditioning on a fixed Geant4 table."""
    print(case, histories, count, "pairs, additional Rayleigh samples 0 / 4")
    errors, means, costs = [], [], []
    for data in tables:
        field, cpu = profiles(data, case, histories, start, count)
        loss = 100 * np.abs(field - reference).sum(1) / reference.sum()
        avg = field.mean(1)
        errors.append(loss)
        means.append(avg)
        costs.append(cpu.mean() * np.array([avg.var(), field.var(0).sum()]))
        print(
            "  CPU ms median/mean, L% median/p90/p99/mean and pooled",
            np.round(
                [
                    np.median(cpu),
                    cpu.mean(),
                    *np.percentile(loss, [50, 90, 99]),
                    loss.mean(),
                    normalized_l1(field.mean(0), reference),
                ],
                4,
            ),
        )
    print(
        "  variance times CPU ratios for spatial mean / sum over stations",
        np.round(costs[1] / costs[0], 4),
    )
    print(
        "  paired differences and pointwise half widths, L (pp), score per million",
        np.round([moments(x[1] - x[0]) for x in (errors, means)], 6),
    )
    if count == 1024:
        blocks = (errors[1] - errors[0]).reshape(-1, 64).mean(1)
        print("  64-pair blocks with lower mean L", (blocks < 0).sum(), "/", len(blocks))


def rayleigh(folder):
    g4 = scores(pd.read_csv(folder / "geant4_weak.csv"))
    if not g4.histories.eq(90_000_000).all():
        raise ValueError("unexpected Geant4 history budget")
    plate = pd.read_csv(folder / "rayleigh_plate.csv")
    if len(plate) != 2048:
        raise ValueError("incomplete plate study")
    paired_profiles(
        [plate[plate.rayleigh_samples == n] for n in (0, 4)],
        "slab",
        4096,
        228000089,
        1024,
        stations(g4[g4.source == "slab"], "entries", 12).mean(0),
    )
    singles = [pd.read_csv(folder / f"{name}_profiles.csv") for name in ("single", "rayleigh")]
    deep = [scores(pd.read_csv(folder / f"weak_{k}.csv")) for k in ("focused", "rayleigh")]
    if any(not d.rayleigh_samples.eq(4).all() for d in (singles[1], deep[1])):
        raise ValueError("expected four additional Rayleigh samples")
    for j, case in enumerate(WEAK):
        column = "entries" if j == 0 else "folded"
        reference = stations(g4[g4.source == case], column, 12).mean(0)
        for histories in (4096, 32768, 131072):
            paired_profiles(singles, case, histories, 212000023, 128, reference)
        a, b = [d[d.source == case] for d in deep]
        for block in (a, b):
            np.testing.assert_array_equal(
                sorted(block.seed.unique()), 39900059 + j + 1013 * np.arange(12)
            )
            if not (
                block.histories.eq(524288).all()
                and block.cone_fraction.eq(0.4).all()
                and block.cone_half_angle_deg.eq([30, 48, 65][j]).all()
                and block.first_flight_bias.eq(0.4 if j == 0 else 0).all()
            ):
                raise ValueError("unexpected sampling settings")
        for key in ("uncollided", "collisions"):
            np.testing.assert_array_equal(stations(a, key, 12), stations(b, key, 12))
        x, y = [stations(d, column, 12) for d in (a, b)]
        print(
            case,
            "524288, pooled L% and difference in mean score per million ± half width",
            np.round([normalized_l1(z.mean(0), reference) for z in (x, y)], 4),
            np.round(moments((y - x).mean(1)), 6),
        )


def weak(folder):
    sampling(folder)
    oldroom = pd.read_csv(folder / "room_solver.csv")
    oldroom = scores(oldroom[(oldroom.requested == 32768) & (oldroom.port == "covered")])
    oldref = scores(pd.read_csv(folder / "geant4_fine.csv"))
    oldref = oldref[oldref.port == "covered"]
    current = scores(pd.read_csv(folder / "weak_solver.csv"))
    focused = scores(pd.read_csv(folder / "weak_focused.csv"))
    ref = scores(pd.read_csv(folder / "geant4_weak.csv"))
    if not ref.histories.eq(90_000_000).all() or not current.histories.eq(524288).all():
        raise ValueError("unexpected weak-field sample count")
    for j, case in enumerate(WEAK):
        rate = "entries" if case == "slab" else "folded"
        new = current[current.source == case]
        truth = ref[ref.source == case]
        np.testing.assert_array_equal(
            sorted(truth.seed.unique()),
            (24_000_051, 24_100_061, 24_200_067)[j] + 1009 * np.arange(12),
        )
        np.testing.assert_array_equal(
            sorted(new.seed.unique()), 37_000_019 + j + 1013 * np.arange(12)
        )
        if not new.first_flight_bias.eq(0.4 if case == "slab" else 0).all():
            raise ValueError("unexpected mixture")
        a, b = stations(new, rate, 12), stations(truth, rate, 12)
        cone = focused[focused.source == case]
        np.testing.assert_array_equal(
            sorted(cone.seed.unique()), 39_900_059 + j + 1013 * np.arange(12)
        )
        if not (
            cone.histories.eq(524288).all()
            and cone.cone_fraction.eq(0.4).all()
            and cone.first_flight_bias.eq(0.4 if case == "slab" else 0).all()
        ):
            raise ValueError("unexpected angular sampling settings")
        c = stations(cone, rate, 12)
        np.testing.assert_array_equal(
            stations(new, "uncollided", 12), stations(cone, "uncollided", 12)
        )
        if case == "slab":
            axial_components(folder, new, cone, truth)
            old = stations(scores(pd.read_csv(folder / "lead_solver.csv")), rate, 6)
            original = stations(scores(pd.read_csv(folder / "geant4_lead_fine.csv")), rate, 6)
            print("50 mm at 1 m, cps, RadInterAct and Geant4")
            print(np.round([moments(8.51 * x[:, 4]) for x in (a, b)], 5))
        else:
            old = stations(oldroom[oldroom.source == case], rate, 6)
            original = stations(oldref[oldref.source == case], rate, 6)
        x, y = a.mean(0), b.mean(0)
        # Distribution of operational estimates, not an uncertainty interval
        # on the pooled high-history result. Keep independent streams in
        # seed order and combine nonoverlapping groups of the same size.
        streams = pd.read_csv(folder / "cone_confirmation.csv")
        paired = streams.loc[streams.source == case].pivot(
            index="seed", columns="cone_fraction", values="mean_per_million"
        )
        for size in (1, 4, 16):
            values = paired.to_numpy().reshape(-1, size, 2).mean(1)
            error = 100 * abs(values / y.mean() - 1)
            print(
                case,
                "groups of",
                size,
                "stream-mean absolute discrepancy %, typical / p90, plain and cone",
                np.quantile(error, [0.5, 0.9], axis=0).round(3).tolist(),
            )
        print(
            case,
            "L1 (%) old/old, old/new, new/new, cone/new",
            np.round(
                [
                    normalized_l1(old.mean(0), original.mean(0)),
                    normalized_l1(old.mean(0), y),
                    normalized_l1(x, y),
                    normalized_l1(c.mean(0), y),
                ],
                4,
            ),
        )
        print(
            "  Reference first six vs last six L1 (%)",
            round(normalized_l1(b[:6].mean(0), b[6:].mean(0)), 4),
        )
        print(
            "  Mean and 95% MC half-width, solver, reference, residual per million",
            np.round([moments(z.mean(1)) for z in (a, b, a - b)], 6),
        )
        print("  Cone, residual per million", np.round([moments(z.mean(1)) for z in (c, c - b)], 6))
        print(
            "  Station MAE, max absolute, pointwise residual intervals spanning 0",
            round(abs(x - y).mean(), 6),
            round(abs(x - y).max(), 6),
            int((np.abs(x - y) <= moments(a - b)[1]).sum()),
        )
        print(
            "  Median single-thread seconds",
            np.round([z[z.station == 0].wall_s.median() for z in (new, truth)], 4),
        )


def energy_rows(folder, name, conditions, *, offset, batches, histories, slabs=SLABS):
    """Return sorted probe and energy tallies on a common per-million basis."""
    table = pd.read_csv(folder / f"{name}.csv")
    reference = name.startswith("geant4_")
    if len(table) != len(conditions) * batches * 18:
        raise ValueError(f"incomplete spectrum in {name}")
    bands = list(CATEGORIES)
    if reference:
        if "below5" in table:
            if not table.below5.between(0, table.below80).all():
                raise ValueError("invalid sub-threshold tally")
            table["below80"] -= table.below5
            brem = table[[c for c in table if c.startswith("brem_")]]
            if brem.shape[1] != 4 or (brem.values > table[bands].values).any():
                raise ValueError("inconsistent Geant4 secondary tally")
            table["brem"] = brem.sum(axis=1)
            table["ann"] = table.annihilation
        cols = ["uncollided", *bands, "at511"] + (["brem", "ann"] if "brem" in table else [])
        table[cols] = table[cols].mul(1e6 / table.histories, axis=0)
    table["entries"] = table[bands].sum(axis=1)
    table["indirect"] = table.entries - table.uncollided
    if (table.indirect < -1e-7).any() or (table.at511 > table.from300 + 1e-7).any():
        raise ValueError("inconsistent band totals")
    base = (31_000_043 if reference else 32_000_009) + offset
    for m, e in conditions:
        cell = table[(table.material == m) & (table.energy_keV == e)]
        n = histories[(m, e)] if isinstance(histories, dict) else histories
        if not cell.thickness_m.eq(slabs[m]).all() or not cell.histories.eq(n).all():
            raise ValueError("unexpected geometry or histories")
        seeds = base + 30133 * np.arange(batches) + 109 * tuple(slabs).index(m) + E.index(e)
        np.testing.assert_array_equal(sorted(cell.seed.unique()), seeds)
        stations(cell, "entries", batches)
    return table


def penetration(folder):
    conditions = set(PENETRATION)
    model, truth = [
        energy_rows(folder, name, conditions, offset=20_000_000, batches=12, histories=n)
        for name, n in (("penetration_solver", 524288), ("geant4_penetration", PENETRATION))
    ]
    original = pd.read_csv(folder / "energy_solver.csv")
    ref = pd.read_csv(folder / "geant4_energy.csv")
    original["entries"] = original[list(CATEGORIES)].sum(axis=1)
    ref["entries"] = (ref[list(CATEGORIES)].sum(axis=1) - ref.below5) * 1e6 / ref.histories
    for m, e in PENETRATION:
        a, b, x, y = [
            stations(table[(table.material == m) & (table.energy_keV == e)], "entries", n)
            for table, n in ((original, 6), (ref, 6), (model, 12), (truth, 12))
        ]
        print(m, e, "reference entries", int(round(y.sum() * PENETRATION[m, e] / 1e6)))
        print(
            "L1 % original/original, original/new, new/new, split reference",
            np.round(
                [
                    normalized_l1(u.mean(0), v.mean(0))
                    for u, v in ((a, b), (a, y), (x, y), (y[:6], y[6:]))
                ],
                4,
            ),
        )
        print(
            "Mean, 95% MC half-width per million, solver, Geant4, difference",
            np.round([moments(z.mean(1)) for z in (x, y, x - y)], 6),
        )


def secondary(folder):
    conditions = {(m, e) for m in SLABS for e in E[4:]}
    frames = [
        energy_rows(folder, name, conditions, offset=30_000_000, batches=6, histories=n)
        for name, n in (
            ("secondary_photon", 65536),
            ("secondary_brems", 65536),
            ("geant4_secondary", 1500000),
        )
    ]
    keys = ["energy_keV", "material", "station"]
    base, extra, ref = [a.groupby(keys).mean(numeric_only=True) for a in frames]
    np.testing.assert_array_equal(base.uncollided, extra.uncollided)
    np.testing.assert_array_equal(
        base.loc[(slice(None), "air", slice(None)), "entries"],
        extra.loc[(slice(None), "air", slice(None)), "entries"],
    )
    print("L1 % (without / with local bremsstrahlung). Geant4 secondaries by creator process")
    rows = []
    for e in [*E[4:], None]:
        a, b, c = [z if e is None else z.loc[e] for z in (base, extra, ref)]
        row = {"keV": e or "all"}
        for tag, metric in (
            ("entries", "entries"),
            ("indirect", "indirect"),
            ("bands", list(CATEGORIES)),
        ):
            for mark, value in (("off", a), ("on", b)):
                row[f"{tag}_{mark}"] = normalized_l1(value[metric].values, c[metric].values)
        row["eBrem_pct"] = 100 * c.brem.sum() / c.indirect.sum()
        row["annihil_pct"] = 100 * c.ann.sum() / c.indirect.sum()
        rows.append(row)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(
        "Median one-worker seconds, CPU and wall",
        np.round([f[f.station == 0][["cpu_s", "wall_s"]].median() for f in frames], 4),
    )
    print("Mean relative residuals in indirect entries, 95% MC intervals by energy")
    for e in E[4:]:
        sums = []
        for f in frames:
            z = f[f.energy_keV == e].groupby(["material", "seed"]).indirect.sum()
            sums.append(z.values.reshape(len(SLABS), 6).sum(axis=0))
        a, b, c = sums
        print(e, np.round([moments(100 * (y - c) / c.mean()) for y in (a, b)], 4))


def hardware(folder):
    """Separate total fluence from the much weaker continuum of thin plates."""
    conditions = {(m, e) for m in GAUGES for e in (E[4], E[5], E[6], E[-1])}
    keys = ["material", "energy_keV", "station"]
    frames = []
    for name, histories in (
        ("hardware_photon", 131072),
        ("hardware_brems", 131072),
        ("geant4_hardware", 3000000),
    ):
        f = energy_rows(
            folder,
            name,
            conditions,
            offset=40_000_000,
            batches=6,
            histories=histories,
            slabs=GAUGES,
        )
        f["low"] = f.below80 + f.from80
        if name == "geant4_hardware":
            fields = ["entries", "indirect", "low", "at511"]
            # Split the six independent seeds per material and line. Keep
            # the same geometry, station order and history count in each half.
            half = f.sort_values("seed").groupby(keys).cumcount() // 3
            a, b = [f.loc[half == i].groupby(keys)[fields].mean() for i in (0, 1)]
            print("Geant4 first three vs last three, L1 (%)")
            print({k: round(normalized_l1(a[k], b[k]), 4) for k in fields})
        frames.append(f.groupby(keys).mean(numeric_only=True))
    base, extra, ref = frames
    np.testing.assert_array_equal(base.uncollided, extra.uncollided)
    rows = []
    for pair in [*sorted(conditions), None]:
        a, b, c = [f.loc[pair] if pair else f for f in frames]
        row = dict(material=pair[0] if pair else "pooled", keV=pair[1] if pair else "all")
        for field in ("entries", "indirect", "low", "at511"):
            row[field + "_G4"] = int(round(6 * 3 * c[field].sum()))
            for label, model in (("off", a), ("on", b)):
                row[field + "_" + label] = (
                    normalized_l1(model[field].values, c[field].values)
                    if c[field].sum()
                    else np.nan
                )
        row["G4_brem"] = int(round(6 * 3 * c.brem.sum()))
        rows.append(row)
    print("Geant4 entry counts above 5 keV and L1 (%) without/with local bremsstrahlung")
    print(pd.DataFrame(rows).round(4).to_string(index=False))


def attenuation(folder):
    """Alternate Geant4 EM constructors on identical direct-only rays."""
    keys = ["material", "thickness_m", "energy_keV"]
    expected = {(m, d, e) for m, d in SLABS.items() for e in E} | {("lead", 0.05, E[4])}
    baseline = None
    print("18-probe direct term, 54 slabs plus 50 mm Pb")
    for label in ("direct", "livermore", "penelope"):
        df = pd.read_csv(folder / f"slab_{label}.csv").set_index(keys, verify_integrity=True)
        if set(df.index) != expected or not np.isfinite(df.to_numpy()).all():
            raise ValueError(f"incomplete coefficient comparison for {label}")
        parts = df[["g4_photo", "g4_compton", "g4_rayleigh", "g4_pair"]]
        np.testing.assert_allclose(parts.sum(axis=1), df.g4_mu_m_inv, rtol=2e-9)
        if baseline is None:
            baseline = df
        df = df.reindex(baseline.index)
        for k in ("solver_mu_m_inv", "solver_integral", "native"):
            np.testing.assert_allclose(df[k], baseline[k], rtol=1e-12, atol=0)
        variation = 100 * (df.g4_integral / baseline.g4_integral - 1)
        plate = df.loc[("lead", 0.05, E[4])]
        print(
            "option4" if label == "direct" else label,
            "median and worst discrepancy (%)",
            np.round([df.coefficient_l1_percent.median(), df.coefficient_l1_percent.max()], 4),
            "max shift vs option4 (%)",
            round(variation.abs().max(), 4),
            "50 mm Pb, mu / direct per million / discrepancy %",
            np.round([plate.g4_mu_m_inv, plate.g4_integral, plate.coefficient_l1_percent], 6),
        )


def sweep(folder):
    names = ["uncollided", *CATEGORIES, "at511"]
    panels = []
    conditions = {(m, e) for m in SLABS for e in E}
    for name, n in (("energy_solver", 32768), ("geant4_energy", 1500000)):
        data = energy_rows(folder, name, conditions, offset=0, batches=6, histories=n)
        all_cells = []
        for energy in E:
            row = []
            for material in SLABS:
                cell = data[(data.energy_keV == energy) & (data.material == material)]
                row.append(
                    np.stack(
                        [stations(cell, n, 6) for n in names + ["entries", "indirect"]], axis=-1
                    )
                )
            all_cells.append(row)
        panels.append(np.stack(all_cells))  # energy, medium, seed, station, tally
    pred, reference = [p.mean(axis=2) for p in panels]
    print("Energy transfer L1 (%) including incident-energy bands")
    columns = ["direct", "entries", "scatter", "four bands"]

    def measures(a, b):
        return [normalized_l1(a[..., k], b[..., k]) for k in (0, 6, 7, slice(1, 5))]

    rows = [[e, *measures(a, b)] for e, a, b in zip(E, pred, reference, strict=True)]
    print(pd.DataFrame(rows, columns=["keV", *columns]).round(4).to_string(index=False))
    rows = [[k, *measures(pred[:, j], reference[:, j])] for j, k in enumerate(SLABS)]
    print(pd.DataFrame(rows, columns=["material", *columns]).round(4).to_string(index=False))
    print("All energies", np.round(measures(pred, reference), 4))
    print("Above 800 keV", np.round(measures(pred[5:], reference[5:]), 4))
    err = np.array(
        [
            [normalized_l1(a[:, 6], b[:, 6]) for a, b in zip(pe, ge, strict=True)]
            for pe, ge in zip(pred, reference, strict=True)
        ]
    )
    i, j = np.unravel_index(err.argmax(), err.shape)
    print(
        "Entries L1 (%) across 54 conditions, median, worst, energy and slab",
        np.median(err),
        err.max(),
        E[i],
        list(SLABS)[j],
    )
    print(
        "510-512 keV band, means for primaries above pair threshold",
        pred[5:, ..., 5].mean(),
        reference[5:, ..., 5].mean(),
    )


def measured(folder):
    table = pd.read_csv(folder / "rll_comparison.csv")
    held = table[table.split == "test"]
    print("Swiss RLL reference spectrometer, independent measurement files not used for fitting")
    cuts = held[(held.source == "Cs137") & (held.region == "threshold")].set_index("lo_keV")
    print("Cs-137 loss (%) from raising 100 to 150 keV, observed, direct, full")
    for col in ("net_cps", "primary_cps", "predicted_cps"):
        print(
            col,
            100 * (1 - cuts.loc[150, col] / cuts.loc[100, col]),
            "100–150 keV cps",
            cuts.loc[100, col] - cuts.loc[150, col],
        )
    for category in ("total", "peak_window", "band"):
        d = held[held.region == category]
        print(
            category,
            len(d),
            "L1 (%) direct, pilot peak fit, shared and separate scales on common objective",
            np.round(
                [
                    normalized_l1(d[key], d.net_cps)
                    for key in (
                        "primary_cps",
                        "single_scale_cps",
                        "shared_scale_cps",
                        "predicted_cps",
                    )
                ],
                4,
            ),
        )
        if category != "band":
            print(
                "  Equal-weight mean absolute percentage difference",
                100 * abs(d.predicted_cps / d.net_cps - 1).mean(),
            )
    total = held[held.region == "total"].copy()
    total["diff_pct"] = 100 * (total.predicted_cps / total.net_cps - 1)
    print(
        total[["source", "net_cps", "primary_cps", "predicted_cps", "diff_pct"]]
        .round(4)
        .to_string(index=False)
    )
    excluded = pd.read_csv(folder / "rll_leave_out.csv")
    if sorted(excluded.excluded) != sorted(table.source.unique()):
        raise ValueError("expected one calibration fold per source")
    print(
        "Seven-fold mean absolute error in total rate (%)",
        round(excluded.signed_error_pct.abs().mean(), 4),
    )
    peaks = pd.read_csv(folder / "rll_peaks.csv")
    check = peaks[peaks.split != "fit"]
    if len(check) != 10 or len(check[check.split == "volume"]) != 4:
        raise ValueError("incomplete non-training centroid panel")
    print("Centroid and FWHM discrepancies, mean and max (%)")
    print(
        pd.DataFrame(
            {
                "centroid": check.signed_error_pct.abs(),
                "width": 100 * abs(check.expected_width_keV / check.fitted_width_keV - 1),
            }
        )
        .agg(["mean", "max"])
        .round(4)
    )
    bg = pd.read_csv(folder / "rll_background.csv")
    paired = bg[(bg.lo_keV == 70) & (bg.hi_keV == 2000)].set_index("source")
    np.testing.assert_allclose(paired.loc[total.source].net_cps, total.net_cps, rtol=1e-8)
    print("Cd-109 background sensitivity (cps)")
    print(bg[bg.source == "Cd109"].round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    parser.add_argument("--pilot", nargs=3, metavar=("ANALOG", "MIXTURE", "CONE"), type=Path)
    parser.add_argument(
        "--part",
        choices=(
            "weak",
            "individual",
            "rayleigh",
            "sweep",
            "measured",
            "penetration",
            "secondary",
            "hardware",
            "attenuation",
        ),
    )
    args = parser.parse_args()
    if args.pilot:
        pilot_summary(*args.pilot).to_csv(
            args.directory / "flight_sampling.csv", index=False, float_format="%.10g"
        )
    else:
        for f in (
            weak,
            individual,
            rayleigh,
            sweep,
            measured,
            penetration,
            secondary,
            hardware,
            attenuation,
        ):
            if args.part in (None, f.__name__):
                f(args.directory)
