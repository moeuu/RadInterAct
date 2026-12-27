"""Precision of small, specified changes at archived live poses.

The first two physical interventions moved the same framed sheet before
any wipe. Use common random numbers across these three handling states.
The separate nominal benchmark compares 100 and 150 keV pulse cuts on the
same entries, with independent Geant4 streams before and after the intervention.
Only --geant4, --native, --aperture, --budgets and --resolve run transport.
The last three examine sampling precision on fixed poses and activity maps.
"""

import argparse
import time
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from last_flight import HISTORIES, N, read_flights, run_reference
from live_reference import (
    check_export,
    native,
    read,
    scene_inputs,
    states_for,
)
from live_states import PHASES, native_world, prepare
from pulse_thresholds import AREA, EDGES, LINE, YIELD, check_response, count_signs, pulse_areas
from scatter_summary import HERE, NOMINAL, SEEDS, interval, normalized_l1
from scipy.stats import t

SCREEN = ("initial", "placed", "adjusted")
PLATE_SEEDS = np.repeat((268_000_007 + 1009 * np.arange(N))[:, None], 3, axis=1)
CUT_SEEDS = 269_000_039 + 1009 * np.arange(N)[:, None] + np.array([0, 100_003])
BUDGET = {"screen": 10_000_000, "threshold": 20_000_000}
CUTS = (100, 150)
PULSE_BUDGETS = {4096: 96, 32768: 48, 131072: 24, 524288: 12}
RESOLUTION = {4096: 12, 131072: 12}
COHORT_HISTORIES = 4_000_000
NATIVE_SEEDS = {
    "screen": [274_000_017 + 1013 * i for i in range(N)],
    "threshold": [275_000_029 + 1013 * i for i in range(N)],
}
APERTURE_SEEDS = {
    n: np.random.SeedSequence([295_000_019, n]).generate_state(count, dtype=np.uint64)
    for n, count in ((4096, 128), (32768, 64), (HISTORIES, 12))
}


def selected(folder, screen):
    with np.load(folder / "live_states.npz") as f:
        data = {k: v[: 2 if screen else 1] for k, v in {"key": f["key"], **scene_inputs(f)}.items()}
    if screen:
        if not all(
            key.startswith(f"handling-0{i + 1}-shield-") for i, key in enumerate(data["key"])
        ):
            raise ValueError("expected the two pre-wipe screen interventions")
        for key in ("extra", "xyz", "initial_pose", "cargo", "final"):
            np.testing.assert_array_equal(data[key][0], data[key][1])
        np.testing.assert_array_equal(data["initial_cargo"], data["cargo"])
        np.testing.assert_allclose(data["final"].sum(1), 20e6, atol=1e-6, rtol=0)
    elif data["key"].tolist() != [NOMINAL] or "cargo" in data or "isotope" in data:
        raise ValueError("expected the nominal live Cs-137 benchmark")
    np.testing.assert_array_equal(data["extra"], 0)
    return data


def pulse_lookup(root):
    energy, area = pulse_areas()
    path = root / "response.tsv"
    lookup = np.column_stack((energy, *(area[:, EDGES[:-1] >= c].sum(1) / AREA for c in CUTS)))
    np.savetxt(path, lookup)
    return path


def reference(binary, folder, screen, workers):
    data = selected(folder, screen)
    with TemporaryDirectory() as work:
        root = Path(work)
        np.savez(root / "states.npz", **data)
        prepare(root / "states.npz", root)
        cases = {}
        labels = SCREEN if screen else PHASES
        for j, label in enumerate(labels):
            phase = PHASES[int(j > 0)]
            i = max(j - 1, 0)
            stage = root / f"{i:02d}"
            check_export(data, i, phase, stage)
            cases[label] = (stage / f"{phase}.tsv", stage / f"{phase}.txt")
        if screen:
            start = np.loadtxt(cases["initial"][0])
            for label in SCREEN[1:]:
                np.testing.assert_array_equal(np.loadtxt(cases[label][0]), start)
            run_reference(
                binary,
                cases,
                PLATE_SEEDS,
                folder / "screen_flights.csv",
                workers,
                histories=BUDGET["screen"],
                paired=True,
            )
        else:
            run_reference(
                binary,
                cases,
                CUT_SEEDS,
                folder / "threshold_flights.csv",
                workers,
                histories=BUDGET["threshold"],
                pulses=pulse_lookup(root),
            )


def solve(folder, name, workers):
    data = selected(folder, name == "screen")
    groups, states, _ = states_for(data)
    native(
        data,
        states,
        groups,
        folder / f"{name}_solver.npz",
        workers,
        sampling=(NATIVE_SEEDS[name], HISTORIES),
    )


def primary_model(folder, screen, *, high=False):
    data = selected(folder, screen)
    _, states, _ = states_for(data)
    expected = [f"{p}-{data['key'][i]}" for p, i in states]
    name = "screen" if screen else "threshold"
    path = folder / (f"{name}_solver.npz" if high else "live_solver.npz")
    with np.load(path) as f:
        for k, v in scene_inputs(data).items():
            np.testing.assert_array_equal(f[k][: len(v)], v)
        check_response(f, pulse_areas())
        labels = f["labels"].tolist()
    seeds, histories = (NATIVE_SEEDS[name], HISTORIES) if high else (SEEDS, 32_768)
    rates = read(path, labels, seeds, histories)[:, :, 1]
    idx = [labels.index(label) for label in expected]
    channels = [0] if screen else [1 + EDGES[:-1].tolist().index(c) for c in CUTS]
    return rates[:, idx][..., channels]


def aperture_study(folder):
    """Hold paths and detector physics fixed, change only the aperture streams."""
    from robot_replay import endpoint_scenes

    from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

    data = selected(folder, True)
    groups, states, _ = states_for(data)
    base = MultipleScatterModel(workers=1, cache_mib=0)
    # The ordinary stream assigns one sequence per block using seed + block.
    # Avoid overlapping ranges across batches even at 17 blocks per face.
    if np.min(np.diff(np.sort(np.concatenate(list(APERTURE_SEEDS.values()))))) < 994 * 17:
        raise ValueError("overlapping block streams")
    output = dict(data, radius_m=base.probe_radius_m)
    with TemporaryDirectory() as tmp:
        for j, post, sim in endpoint_scenes(data, base, Path(tmp)):
            phase = PHASES[post]
            if groups[phase][j] != j:
                continue
            world = native_world(sim)
            np.testing.assert_array_equal(world, output.setdefault("world_m", world))
            sensor = sim.configuration.detectors["gamma-counter"]
            tau = sensor.dead_time_s
            output["dead_time_s"] = tau
            output["response_keV"] = sensor.response_energy_keV
            k = states.index((phase, j))
            for n, seeds in APERTURE_SEEDS.items():
                output[f"seeds_{n}"] = seeds
                shape = (2, len(seeds), 3)
                times = output.setdefault(f"cpu_{n}", np.full(shape, np.nan))
                rates = output.setdefault(f"source_{n}", np.full((*shape, 18), np.nan))
                incident = output.setdefault(f"raw_{n}", np.full((*shape, 18), np.nan))
                histories = output.setdefault(f"paths_{n}", np.zeros(shape, dtype=np.int64))
                for b, seed in enumerate(seeds):
                    order = (0, 1) if b % 2 == 0 else (1, 0)
                    for mode in order:
                        model = replace(
                            base, histories=n, seed=int(seed), paired_aperture=bool(mode)
                        )
                        sim.configuration = replace(sim.configuration, buildup_model=model)
                        start = time.process_time()
                        snap = sim.fixed_response_snapshot(data["xyz"][j])
                        times[mode, b, k] = time.process_time() - start
                        rates[mode, b, k] = snap.source_cps
                        histories[mode, b, k] = model.statistics["histories"]
                        # Both primary and total source components share a live fraction.
                        live = 1 - tau * snap.total_cps
                        incident[mode, b, k] = snap.source_cps / live
                        if mode == order[0]:
                            direct = snap.primary_cps / live
                            size = model.statistics["collisions"]
                        else:
                            np.testing.assert_allclose(
                                snap.primary_cps / live, direct, atol=1e-12, rtol=1e-13
                            )
                            if not size or model.statistics["collisions"] != size:
                                raise RuntimeError("inconsistent collision counts")
                print("Completed", SCREEN[k], n, flush=True)
    np.savez_compressed(folder / "screen_aperture.npz", **output)


def aperture_report(folder):
    with np.load(folder / "screen_aperture.npz") as f:
        for key, v in selected(folder, True).items():
            np.testing.assert_array_equal(f[key], v)
        for n, seeds in APERTURE_SEEDS.items():
            np.testing.assert_array_equal(f[f"seeds_{n}"], seeds)
            cpu, fields, raw = f[f"cpu_{n}"], f[f"source_{n}"], f[f"raw_{n}"]
            paths = f[f"paths_{n}"]
            if (
                fields.shape != (2, len(seeds), 3, 18)
                or fields.shape[:-1] != cpu.shape
                or raw.shape != fields.shape
                or not np.isfinite(fields).all()
                or not np.isfinite(raw).all()
                or fields.min() < 0
                or not np.isfinite(cpu).all()
                or cpu.min() <= 0
                or paths.shape != cpu.shape
                or paths.min() < 2 * n
            ):
                raise ValueError("invalid aperture responses")
            np.testing.assert_array_equal(paths[0], paths[1])
            np.testing.assert_allclose(fields, raw / (1 + (raw + 2) * f["dead_time_s"]), rtol=1e-12)
            print(n, "median CPU seconds per pose", np.round(np.median(cpu, axis=(1, 2)), 4))
            for a, b in combinations(range(3), 2):
                d = fields[:, :, b] - fields[:, :, a]
                avg = d.mean(-1)
                diff = (raw[:, :, b] - raw[:, :, a]).mean(-1)
                # Resample paired streams, keeping the three poses and 18 probes together.
                keep = np.arange(len(seeds))
                jack = np.array([np.delete(keep, i) for i in keep])
                rng = np.random.default_rng(299_000_017 + n)
                samples = rng.choice(len(seeds), size=(4000, len(seeds)))
                cost = (cpu[..., a] + cpu[..., b]) / 2

                def ratio(ix, avg=avg, cost=cost):
                    scores = avg[:, ix].var(-1, ddof=1) * cost[:, ix].mean(-1)
                    return scores[1] / scores[0]

                print(
                    a,
                    b,
                    "means",
                    avg.mean(1).round(6),
                    "SDs",
                    avg.std(1, ddof=1).round(6),
                    "sum of site variances",
                    d.var(1, ddof=1).sum(-1).round(6),
                    "raw mean difference",
                    np.round(interval(diff[1] - diff[0], batches=len(seeds)), 6),
                    "variance x CPU ratio, percentile range, omit one range",
                    np.round(
                        [
                            ratio(keep),
                            *np.quantile(ratio(samples), [0.025, 0.975]),
                            *np.quantile(ratio(jack), [0, 1]),
                        ],
                        4,
                    ),
                )


def contrast(table, a, b, series, calculation, family):
    """Uncertainty units are batches. Use the shared baseline once in each batch."""
    x, y = table[:, a, :, series].mean(1), table[:, b, :, series].mean(1)
    n = len(x)
    d = y - x
    dmean, point = interval(d, batches=n)
    width = t.ppf(1 - 0.025 / family, n - 1) * d.std(ddof=1) / np.sqrt(n)
    denom = ((d - dmean) ** 2).sum()
    if not denom or min(np.count_nonzero(x), np.count_nonzero(y)) < n / 2:
        point = width = np.nan
    return dict(
        calculation=calculation,
        from_state=a,
        to_state=b,
        batches=n,
        mean_cps=dmean,
        half95=point,
        simultaneous_half95=width,
        positive=int((d > 0).sum()),
        negative=int((d < 0).sum()),
        largest_variance_fraction=((d - dmean) ** 2).max() / denom if denom else np.nan,
        variance_ratio=d.var() / (x.var() + y.var()) if x.var() + y.var() > 0 else np.nan,
    )


def flight_rates(folder, screen):
    name = "screen" if screen else "threshold"
    channel = read_flights(
        folder / f"{name}_flights.csv",
        SCREEN if screen else PHASES,
        PLATE_SEEDS if screen else CUT_SEEDS,
        histories=BUDGET[name],
    )
    multiplier = 70e6 * YIELD * AREA / (np.pi * 0.038**2 * BUDGET[name])
    return weighted_rates(channel, multiplier, screen)


def weighted_rates(channel, multiplier, screen=False):

    def rates(key):
        if screen:
            return channel(key)[..., None] * multiplier
        a, b = (channel(f"{key}_{c}") for c in CUTS)
        if np.any(b > a + 1e-9):
            raise ValueError("pulse cuts out of order")
        return np.stack([a, b], axis=-1) * multiplier

    def net(raw):
        return raw / (1 + 1e-6 * (2 + raw))

    analog = net(rates("analog_score"))
    conditioned = net(rates("direct") + rates("scattered") + rates("secondary_score"))
    print("secondary first flights", channel("secondary_hits").sum(axis=(0, 2)))
    print("total Geant4 CPU h", channel("cpu_s")[:, :, 0].sum() / 3600)
    return analog, conditioned


def pulse_cohort(folder, binary, workers):
    """Compare both cuts only where controller runs achieved the exact same states."""
    with np.load(folder / "control_states.npz") as f:
        names = f["key"].tolist()
        cases = [k.split("/", 1)[1] for k in names if k.startswith("pulse_100/")]
        if len(set(cases)) != 12 or len(cases) != 12:
            raise ValueError("expected 12 matched pulse trajectories")
        indices = [[names.index(f"pulse_{c}/{case}") for case in cases] for c in CUTS]
        data = {"key": np.asarray(cases)}
        for k, values in scene_inputs(f).items():
            data[k] = values[indices[0]]
            np.testing.assert_array_equal(data[k], values[indices[1]], err_msg=k)
        online = np.stack([f["online"][ix] for ix in indices], axis=-1)
    _, states, ix = states_for(data)
    labels = [f"{phase}:{cases[i]}" for phase, i in states]
    seeds = 393_307_179 + np.arange(len(states)) * 20011 + np.arange(N)[:, None] * 1009
    table = folder / "pulse_flights.csv"
    if binary is not None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(root / "inputs.npz", **data)
            prepare(root / "inputs.npz", root)
            jobs = {}
            for name, (phase, i) in zip(labels, states, strict=True):
                stage = root / f"{i:02d}"
                check_export(data, i, phase, stage)
                jobs[name] = (stage / f"{phase}.tsv", stage / f"{phase}.txt")
            run_reference(
                binary,
                jobs,
                seeds,
                table,
                workers,
                histories=COHORT_HISTORIES,
                pulses=pulse_lookup(root),
            )
        return
    channel = read_flights(table, labels, seeds, histories=COHORT_HISTORIES)
    activity = np.asarray([70e6 + data["extra"][i, 3] for _, i in states])
    multiplier = (
        activity[None, :, None, None] * YIELD * AREA / (np.pi * 0.038**2 * COHORT_HISTORIES)
    )
    ordinary, conditioned = weighted_rates(channel, multiplier)
    rows = []
    for i, case in enumerate(cases):
        for k, cut in enumerate(CUTS):
            a, b = ix[:, i]
            d = contrast(conditioned, a, b, k, "conditional", len(CUTS) * len(cases))
            analog = (ordinary[:, b, :, k] - ordinary[:, a, :, k]).mean(1)
            row = dict(
                case=case,
                threshold_keV=cut,
                **d,
                online_cps=(online[i, 1, :, k] - online[i, 0, :, k]).mean(),
                analog_cps=analog.mean(),
                analog_half95=interval(analog, batches=N)[1],
            )
            rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(folder / "pulse_changes.csv", index=False, float_format="%.10g")
    print("Unique states", len(states), "Geant4 CPU hours", channel("cpu_s")[:, :, 0].sum() / 3600)
    print(
        result[["case", "threshold_keV", "mean_cps", "simultaneous_half95", "online_cps"]]
        .round(5)
        .to_string(index=False)
    )


def pulse_budget_study(folder, *, resolve=False):
    """Measure the sign of one small contrast, retaining all stations per batch."""
    from robot_replay import endpoint_scenes

    from radcounter.core.models.radiation import DetectorSpec
    from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

    data = selected(folder, False)
    energy, area = pulse_areas()
    detector = DetectorSpec("pulse", EDGES, energy, area, np.zeros(len(EDGES) - 1))
    base = MultipleScatterModel(workers=1, cache_mib=0)
    output = dict(data, edges=EDGES, pulse_energy_keV=energy, pulse_area_m2=area)
    budgets = RESOLUTION if resolve else PULSE_BUDGETS
    root = 357_119_109 if resolve else 321_000_071
    pending = set(CUTS)
    for n, count in budgets.items():
        seeds = np.random.SeedSequence([root, n]).generate_state(count, dtype=np.uint64)
        output[f"seeds_{n}"] = seeds
        # At the operational budget add both the old assignment and the
        # original live seed. The live seed never enters the fresh sample.
        legacy = n == 4096 and not resolve
        modes = ("block", "paired") if legacy else ("paired",)
        for mode in modes:
            size = count + int(mode == "block")
            output[f"cpu_{mode}_{n}"] = np.full((size, 2), np.nan)
            output[f"rates_{mode}_{n}"] = np.full((size, 2, 18, len(CUTS)), np.nan)
        with TemporaryDirectory() as tmp:
            for _, after, sim in endpoint_scenes(data, base, Path(tmp)):
                world = native_world(sim)
                np.testing.assert_array_equal(world, output.setdefault("world_m", world))
                for b, seed in enumerate([*seeds, 96487] if legacy else seeds):
                    for mode in modes[:: 1 if b % 2 == 0 else -1]:
                        if b == count and mode == "paired":
                            continue
                        model = replace(
                            base, seed=int(seed), histories=n, paired_aperture=mode == "paired"
                        )
                        start = time.process_time()
                        pulse = np.zeros((18, len(EDGES) - 1))
                        for source in sim.sources:
                            if source.isotope_id != "Cs-137":
                                raise ValueError("expected Cs-137 in the pulse-cut control")
                            _, total = model.kernel(
                                sim.transport,
                                source.positions_m,
                                data["xyz"][0],
                                [LINE],
                                [YIELD],
                                detector,
                            )
                            pulse += np.einsum("s,sdb->db", source.activity_bq, total)
                        raw = np.stack([pulse[:, EDGES[:-1] >= c].sum(1) for c in CUTS], axis=1)
                        output[f"rates_{mode}_{n}"][b, int(after)] = raw / (1 + 1e-6 * (2 + raw))
                        output[f"cpu_{mode}_{n}"][b, int(after)] = time.process_time() - start
                        if model.statistics["collisions"] <= 0:
                            raise RuntimeError("no collisions in pulse study")
                print("Completed", PHASES[after], n, flush=True)
        if resolve:
            evaluate_stage(output, n, pending)
            if not pending:
                break
    name = "threshold_resolution.npz" if resolve else "threshold_budgets.npz"
    np.savez_compressed(folder / name, **output)


def evaluate_stage(data, n, pending):
    """Stop reporting a cut after the first interval that excludes zero."""
    from radcounter.core.experiments.campaign import paired_survey_change

    rates, seeds = data[f"rates_paired_{n}"], data[f"seeds_{n}"]
    cpu = data[f"cpu_paired_{n}"]
    if rates.shape != (RESOLUTION[n], 2, 18, len(CUTS)) or (
        cpu.shape != rates.shape[:2] or not np.isfinite(cpu).all() or cpu.min() <= 0
    ):
        raise ValueError("incomplete transport stage")
    print("CPU seconds, entire stage", round(cpu.sum(), 3))
    for j, cut in enumerate(CUTS):
        if cut not in pending:
            continue
        result = paired_survey_change(
            rates[..., j], seeds=seeds, comparisons=len(CUTS) * len(RESOLUTION)
        )
        print(n, cut, result["direction"], np.round([result["mean"], *result["mean_interval"]], 6))
        if result["direction"] != "unresolved":
            pending.remove(cut)


def resolution_report(folder):
    pending = set(CUTS)
    with np.load(folder / "threshold_resolution.npz") as data:
        check_response(data, pulse_areas())
        for k, a in {**selected(folder, False), "edges": EDGES}.items():
            np.testing.assert_array_equal(data[k], a)
        for n in RESOLUTION:
            if pending:
                evaluate_stage(data, n, pending)


def pulse_budget_report(folder):
    """Describe the numerical spread of complete 18-probe changes at each cut."""
    _, reference = flight_rates(folder, False)
    target = reference.mean(axis=0)
    with np.load(folder / "threshold_budgets.npz") as f:
        check_response(f, pulse_areas())
        for k, a in {**selected(folder, False), "edges": EDGES}.items():
            np.testing.assert_array_equal(f[k], a)
        for n, count in PULSE_BUDGETS.items():
            for mode in ("block", "paired") if n == 4096 else ("paired",):
                rates = f[f"rates_{mode}_{n}"]
                cpu = f[f"cpu_{mode}_{n}"]
                if (
                    rates.shape != (count + int(mode == "block"), 2, 18, len(CUTS))
                    or cpu.shape != rates.shape[:2]
                    or not np.isfinite(rates).all()
                    or rates.min() < 0
                    or not np.isfinite(cpu).all()
                    or cpu.min() <= 0
                    or len(np.unique(f[f"seeds_{n}"])) != count
                    or (rates[..., 0] < rates[..., 1] - 1e-10).any()
                ):
                    raise ValueError("incomplete pulse budget comparison")
                if mode == "block":
                    print("Reconstructed 96487", (rates[-1, 1] - rates[-1, 0]).mean(0))
                for i, cut in enumerate(CUTS):
                    delta = (rates[:count, 1, :, i] - rates[:count, 0, :, i]).mean(1)
                    estimate = rates[:count, ..., i].mean(0)
                    print(
                        mode,
                        n,
                        cut,
                        "positive",
                        int((delta > 0).sum()),
                        "of",
                        count,
                        "mean, sd, p05, p95",
                        np.round(
                            [delta.mean(), delta.std(ddof=1), *np.quantile(delta, [0.05, 0.95])], 6
                        ),
                        "L%",
                        round(normalized_l1(estimate, target[..., i]), 4),
                        "median single CPU s",
                        round(np.median(cpu[:count]), 4),
                    )


def report(folder, screen):
    name = "screen" if screen else "threshold"
    analog, conditioned = flight_rates(folder, screen)
    sim = primary_model(folder, screen)
    precise = primary_model(folder, screen, high=True)
    for sample in sim, precise:
        print(
            "native rates vs conditional L (%)", normalized_l1(sample.mean(0), conditioned.mean(0))
        )
    print(
        "analog minus conditional mean cps by state and cut",
        np.round(interval((analog - conditioned).mean(2), batches=N), 6),
    )
    records = []
    for a, b in combinations(range(conditioned.shape[1]), 2):
        for j, cut in enumerate(("synthetic",) if screen else CUTS):
            pair = conditioned[:, [a, b]].mean(axis=0)[..., j]
            print(
                "20 s totals at all 18 probes, decrease/tie/increase",
                a,
                b,
                cut,
                count_signs(pair).round(6),
            )
    for label, table in (
        ("analog", analog),
        ("conditional", conditioned),
        ("RadInterAct", sim),
        ("RadInterAct_high", precise),
    ):
        for a, b in combinations(range(table.shape[1]), 2):
            for j, cut in enumerate(("synthetic",) if screen else CUTS):
                r = contrast(table, a, b, j, label, 3 if screen else 2)
                records.append({"response": cut, **r})
        if not screen:
            means = table.mean(2)
            shift = (means[:, 1, 1] - means[:, 0, 1]) - (means[:, 1, 0] - means[:, 0, 0])
            print(
                label,
                "threshold shift ± pointwise",
                np.round(interval(shift, batches=len(shift)), 6),
            )
    df = pd.DataFrame(records)
    df.to_csv(folder / f"{name}_precision.csv", index=False, float_format="%.10g")
    print(df.round(6).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=tuple(BUDGET))
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cohort", action="store_true", help="all paired controller pulse cuts")
    run = parser.add_mutually_exclusive_group()
    run.add_argument("--geant4", type=Path)
    run.add_argument("--native", action="store_true")
    run.add_argument("--budgets", action="store_true", help="individual pulse-cut solves")
    run.add_argument("--compare-budgets", action="store_true", help="read the pulse-cut study")
    run.add_argument("--resolve", action="store_true", help="check small changes in two stages")
    run.add_argument("--read-resolution", action="store_true", help="report the two-stage check")
    run.add_argument("--aperture", action="store_true", help="paired and ordinary screen solves")
    run.add_argument(
        "--compare-aperture", action="store_true", help="read the stored paired comparison"
    )
    args = parser.parse_args()
    screen = args.panel == "screen"
    folder = args.directory or (HERE / "handling" if screen else HERE)
    if args.cohort:
        if (
            screen
            or args.native
            or args.budgets
            or args.compare_budgets
            or args.resolve
            or args.read_resolution
            or args.aperture
            or args.compare_aperture
        ):
            parser.error("--cohort supports threshold with or without --geant4")
        pulse_cohort(folder, args.geant4, args.workers)
    elif args.resolve or args.read_resolution:
        if screen:
            parser.error("use threshold for the two-stage comparison")
        if args.resolve:
            pulse_budget_study(folder, resolve=True)
        else:
            resolution_report(folder)
    elif args.budgets or args.compare_budgets:
        if screen:
            parser.error("use threshold for the history budget comparison")
        if args.budgets:
            pulse_budget_study(folder)
        pulse_budget_report(folder)
    elif args.aperture or args.compare_aperture:
        if not screen:
            parser.error("use screen for the aperture comparison")
        if args.aperture:
            aperture_study(folder)
        aperture_report(folder)
    elif args.geant4:
        reference(args.geant4, folder, screen, args.workers)
    elif args.native:
        solve(folder, args.panel, args.workers)
    else:
        report(folder, screen)


if __name__ == "__main__":
    main()
