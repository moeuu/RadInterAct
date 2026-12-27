"""Conditional Geant4 scoring for the four-room quadrant layout.

With --shielding, score all entries in the Pb slab and the synthetic
response in the two covered stores. Otherwise use the same source,
inventory, geometry and scoring spheres as room_balance.
Keep the pilot outside these twelve independent batches. Compare with the
ordinary entries in the very same histories and the prior analog result.
"""

import argparse
import csv
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from live_reference import (
    EVENTS,
    check_export,
    compare_inputs,
    read,
    reference_seeds,
    scene_inputs,
    states_for,
)
from live_reference import (
    HISTORIES as ORIGINAL_HISTORIES,
)
from live_states import PHASES, extract, prepare
from pulse_thresholds import AREA, LINE, YIELD
from robot_replay import endpoint_scenes
from room_balance import ROOMS, inputs
from scatter_summary import BATCHES, HERE, R, W, interval, normalized_l1
from scatter_summary import SEEDS as ORIGINAL_SEEDS
from scipy.stats import t

N = 12
EMISSIONS = 20_000_000
HISTORIES = 524_288
SEEDS = 182_000_089 + np.arange(N)[:, None] * 1009 + np.array([0, 100_003])
SHIELD_SEEDS = 185_000_011 + np.arange(N)[:, None] * 1009 + np.array([0, 100_003, 200_007])
SHIELDS = ("slab", "store", "raised")
NATIVE_SEEDS = 183_000_019 + np.arange(N) * 1013
ROOM_SEEDS = np.random.SeedSequence(331_000_037).generate_state(BATCHES, dtype=np.uint64)
FIELDS = [
    "geant4",
    "phase",
    "seed",
    "histories",
    "station",
    "analog_hits",
    "direct_hits",
    "secondary_hits",
    "analog_score",
    "analog_direct",
    "secondary_score",
    "direct_attempts",
    "scatter_attempts",
    "direct_entries",
    "scatter_entries",
    "direct",
    "scattered",
    "wall_s",
    "cpu_s",
]


def reference(binary, directory, workers):
    data = inputs(directory)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        stage = root / "quarters.npz"
        # Avoid running the online calculation. The poses and activities
        # already come from the verified live records.
        np.savez_compressed(stage, **data)
        prepare(stage, root)
        folder = root / "00"
        for phase in PHASES:
            check_export(data, 0, phase, folder)

        cases = {p: (folder / f"{p}.tsv", folder / f"{p}.txt") for p in PHASES}
        run_reference(binary, cases, SEEDS, directory / "geant4_flights.csv", workers)


def shields(binary, directory, workers):
    # Fixed point sources are generated in C++ without a source table.
    cases = {
        p: ("-", HERE / ("lead_geometry.txt" if p == "slab" else "transfer_geometry.txt"))
        for p in SHIELDS
    }
    run_reference(binary, cases, SHIELD_SEEDS, directory / "shield_flights.csv", workers)


def run_reference(
    binary,
    cases,
    seeds,
    output,
    workers,
    *,
    histories=EMISSIONS,
    paired=False,
    pulses=None,
    final_only=False,
):
    if paired and pulses is not None:
        raise ValueError("choose a matched screen or a two-cut study")
    if paired and not (seeds == seeds[:, :1]).all():
        raise ValueError("the screen study needs common random numbers")
    fields = FIELDS.copy()
    if pulses is not None:
        fields.extend(
            f"{name}_{cut}"
            for name in ("analog_score", "direct", "scattered", "secondary_score")
            for cut in (100, 150)
        )

    def batch(b, i):
        label = tuple(cases)[i]
        phase = "final" if final_only or (paired and i) else label.split(":", 1)[0]
        source, geometry = cases[label]
        args = [
            str(binary.resolve()),
            phase,
            str(seeds[b, i]),
            str(histories),
            str(source),
            str(geometry),
        ]
        if paired:
            args.append("--paired")
        if pulses is not None:
            args.extend(["--pulse", str(pulses)])
        r = subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if r.returncode or "G4Exception" in r.stdout or "overlap is detected" in r.stdout:
            raise RuntimeError(r.stdout[-1500:])
        rows = [s.split(",")[1:] for s in r.stdout.splitlines() if s.startswith("FLIGHT,")]
        if len(rows) != 18 or any(
            row[:5] != ["1121", phase, args[2], args[3], str(j)] or len(row) != len(fields)
            for j, row in enumerate(rows)
        ):
            raise ValueError("incomplete last-flight reference")
        for row in rows:
            row[1] = label
        return rows

    with (
        output.open("w") as out,
        ThreadPoolExecutor(workers) as pool,
    ):
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(fields)
        jobs = [pool.submit(batch, b, i) for b, i in np.ndindex(seeds.shape)]
        for job in as_completed(jobs):
            rows = job.result()
            writer.writerows(rows)
            out.flush()
            print(
                "Completed",
                rows[0][1:3],
                "analog and aimed arrivals",
                sum(int(r[5]) for r in rows),
                sum(int(r[13]) + int(r[14]) for r in rows),
                flush=True,
            )


def native(directory, workers, *, cohort=False):
    data = inputs(directory, cohort)
    _, states, _ = states_for(data)
    native_panel(
        data,
        states,
        directory / ("room_solver_high.npz" if cohort else "flight_solver.npz"),
        workers,
        seeds=ROOM_SEEDS if cohort else NATIVE_SEEDS,
        histories=HISTORIES,
        paired=cohort,
    )


def native_panel(data, states, path, workers, *, seeds, histories, paired):
    from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

    index = {state: i for i, state in enumerate(states)}
    scores = np.zeros((len(seeds), len(states), 2, 18))
    for b, seed in enumerate(seeds):
        model = MultipleScatterModel(
            histories=histories,
            workers=workers,
            seed=int(seed),
            cache_mib=0,
            paired_aperture=paired,
        )
        with tempfile.TemporaryDirectory() as tmp:
            for j, post, sim in endpoint_scenes(data, model, Path(tmp)):
                i = index.get((PHASES[post], j))
                if i is None:
                    continue
                detector = sim.configuration.detectors["gamma-counter"]
                for source in sim.sources:
                    response = model.kernel(
                        sim.transport, source.positions_m, data["xyz"][j], [LINE], [YIELD], detector
                    )
                    scores[b, i] += np.einsum("s,tsdb->td", source.activity_bq, response)
        print("Completed native", b, flush=True)
    np.savez_compressed(
        path,
        rates=scores,
        seeds=seeds,
        paired_aperture=paired,
        labels=[f"{phase}:{data['key'][j]}" for phase, j in states],
        histories=histories,
        **scene_inputs(data),
    )


def estimate(rates, batches, *components):
    """Suppress a t interval when the data cannot resolve a component.

    For very rare entries the empirical variance can even be zero. Require
    response in at least half the batches on each side of a comparison.
    This reporting convention does not test normality or bound missing tails.
    """
    values = rates.mean(-1)
    mean, half = interval(np.column_stack((values, values[:, 1] - values[:, 0])), batches=batches)
    observed = np.min(
        [np.count_nonzero(w.sum(-1) > 0, axis=0) for w in components or (rates,)], axis=0
    )
    resolved = observed * 2 >= batches
    half[~np.r_[resolved, resolved.all()] | (half == 0)] = np.nan
    return mean, half, observed


def read_flights(path, labels, seeds, *, histories=EMISSIONS):
    t = pd.read_csv(path)
    frame = t.set_index(["phase", "seed", "station"], verify_integrity=True)
    index = [(labels[i], seeds[b, i], j) for b, i, j in np.ndindex(N, len(labels), 18)]
    frame = frame.reindex(pd.MultiIndex.from_tuples(index, names=frame.index.names))
    if (
        len(t) != len(index)
        or not np.isfinite(frame.to_numpy()).all()
        or (frame.to_numpy() < 0).any()
    ):
        raise ValueError("invalid last-flight table")
    if not (
        frame.geant4.eq(1121)
        & frame.histories.eq(histories)
        & (frame.direct_entries <= frame.direct_attempts)
        & (frame.scatter_entries <= frame.scatter_attempts)
        & (frame.direct_hits + frame.secondary_hits <= frame.analog_hits)
        & (frame.analog_direct + frame.secondary_score <= frame.analog_score + 1e-9)
        & (frame.analog_score <= frame.analog_hits * 2.4 + 1e-9)
        & (frame.scattered <= frame.scatter_entries * 2.4 + 1e-9)
    ).all():
        raise ValueError("inconsistent last-flight counts")

    def channel(name):
        return frame[name].to_numpy().reshape(N, len(labels), 18)

    return channel


def report(directory):
    with np.load(directory / "flight_solver.npz") as f:
        data = inputs(directory)
        for k, v in scene_inputs(data).items():
            np.testing.assert_array_equal(f[k], v)
        np.testing.assert_array_equal(f["seeds"], NATIVE_SEEDS)
        assert f["histories"] == HISTORIES
        model = f["rates"]
    old_solver = directory / "quarter_solver.npz"
    old_ref = directory / "geant4_quarter.npz"
    compare_inputs(data, old_solver, old_ref)
    _, states, _ = states_for(data)
    labels = [f"{p}-{data['key'][j]}" for p, j in states]
    prior = read(old_ref, labels, reference_seeds(data, states), EVENTS)[:, :, 1, :, 0]
    first = read(old_solver, labels, ORIGINAL_SEEDS, ORIGINAL_HISTORIES)[:, :, 1, :, 0]
    with np.load(old_ref) as f:
        old_hits = f["arrivals"]
    channel = read_flights(directory / "geant4_flights.csv", PHASES, SEEDS)
    factor = (70e6 + data["extra"][0, 3]) * YIELD * AREA / (EMISSIONS * np.pi * 0.038**2)
    analog = channel("analog_score") * factor
    analog_direct = channel("analog_direct") * factor
    direct = channel("direct") * factor
    secondary = channel("secondary_score") * factor
    scattered = channel("scattered") * factor
    analog_scattered = np.maximum(analog - analog_direct - secondary, 0)
    forced = direct + scattered + secondary
    if (
        model.shape != (N, 2, 2, 18)
        or not np.isfinite(model).all()
        or model.min() < 0
        or np.any(model[:, :, 0] > model[:, :, 1] + 1e-12)
    ):
        raise ValueError("invalid RadInterAct result")

    def count(v):
        return v / (1 + 1e-6 * (v + 2))

    a, r, m = count(analog), count(forced), count(model[:, :, 1])
    print(
        "Change in the four-probe raw mean per additional maximum-weight analog",
        "entry over all batches (cps, sensitivity only)",
        round(2.4 * factor / (4 * N), 7),
    )
    print("Blank or nan widths indicate unresolved Monte Carlo intervals.")
    summary = []
    for j, room in enumerate([*ROOMS, "all", "passages"]):
        sl = slice(j * 4, j * 4 + 4) if j < 4 else slice(16) if j == 4 else slice(16, 18)
        x, y, z = a[:, :, sl], r[:, :, sl], m[:, :, sl]
        print(room, "initial analog entries", old_hits[:, :, sl].sum((0, 2)).tolist())
        for name in ("analog_hits", "direct_entries", "scatter_entries", "secondary_hits"):
            print(name, channel(name)[:, :, sl].sum((0, 2)).tolist(), end=" ")
        print()
        print(
            "L1 vs conditional (%): prior and new analog, solver 32768 and 524288",
            np.round(
                [
                    normalized_l1(w.mean(0), y.mean(0))
                    for w in (prior[:, :, sl], x, first[:, :, sl], z)
                ],
                3,
            ),
            "max abs 524288 (cps)",
            round(abs(z.mean(0) - y.mean(0)).max(), 7),
        )
        da, dc, sa, sc = [w[:, :, sl] for w in (analog_direct, direct, analog_scattered, scattered)]
        for label, stage, batches, v, *components in (
            ("prior analog", "net", BATCHES, prior[:, :, sl]),
            ("solver 32768", "net", BATCHES, first[:, :, sl]),
            ("analog", "net", N, x),
            ("conditioned", "net", N, y),
            ("solver 524288", "net", N, z),
            ("analog minus conditioned", "net", N, x - y, x, y),
            ("solver minus conditioned", "net", N, z - y, z, y),
            ("analog direct", "raw", N, da),
            ("conditioned direct", "raw", N, dc),
            ("analog scattered", "raw", N, sa),
            ("conditioned scattered", "raw", N, sc),
            ("secondary first flight", "raw", N, secondary[:, :, sl]),
            ("direct difference", "raw", N, da - dc, da, dc),
            ("scattered difference", "raw", N, sa - sc, sa, sc),
        ):
            mean, half, observed = estimate(v, batches, *components)
            if stage == "net" or room == "fourth" or "difference" in label:
                print(label, stage, "pre/post/change cps", mean.round(6), "+/-", half.round(6))
            summary.append([room, label, stage, batches, *observed, *mean, *half])
        if room == "fourth":
            print(
                "Per station, conditioned and solver, pre / post",
                np.stack([y.mean(0), z.mean(0)]).round(6),
            )
    pd.DataFrame(
        summary,
        columns=[
            "region",
            "calculation",
            "stage",
            "batches",
            "pre_min_nonzero_batches",
            "post_min_nonzero_batches",
            "pre_cps",
            "post_cps",
            "change_cps",
            "pre_half95",
            "post_half95",
            "change_half95",
        ],
    ).to_csv(directory / "flight_comparison.csv", index=False, float_format="%.10g")


def flight_panel(
    data, states, path, binary, workers, *, histories, seed, paired=False, with_direct=False
):
    """Export each distinct geometry once and retain both scores of its histories."""
    labels = [f"{phase}:{data['key'][j]}" for phase, j in states]
    seeds = seed + 20011 * np.arange(len(states)) + 1009 * np.arange(N)[:, None]
    if paired:
        if not all(phase == "final" for phase, _ in states):
            raise ValueError("paired intervention states must use the exported final poses")
        seeds = np.repeat(seeds[:, :1], len(states), axis=1)
    metadata = dict(
        **scene_inputs(data), labels=labels, histories=histories, seeds=seeds, geant4=1121
    )
    if binary is not None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez_compressed(root / "inputs.npz", **data)
            prepare(root / "inputs.npz", root)
            cases = {}
            for label, (phase, j) in zip(labels, states, strict=True):
                stage = root / f"{j:02d}"
                check_export(data, j, phase, stage)
                cases[label] = (stage / f"{phase}.tsv", stage / f"{phase}.txt")
            table = root / "flights.csv"
            run_reference(binary, cases, seeds, table, workers, histories=histories, paired=paired)
            scores = read_flights(table, labels, seeds, histories=histories)
            np.savez_compressed(path, **metadata, **{k: scores(k) for k in FIELDS[5:]})
        return

    with np.load(path) as f:
        for key, value in metadata.items():
            np.testing.assert_array_equal(f[key], value, err_msg=key)
        analog = f["analog_score"]
        conditional = f["direct"] + f["scattered"] + f["secondary_score"]
        if with_direct:
            direct, analog_direct = f["direct"], f["analog_direct"]
    scale = np.array([70e6 + data["extra"][j, 3] for _, j in states]) * AREA * YIELD
    scale /= histories * np.pi * 0.038**2

    def rate(scores):
        if (
            scores.shape != (N, len(states), 18)
            or not np.isfinite(scores).all()
            or scores.min() < 0
        ):
            raise ValueError("invalid last-flight reference")
        u = scores * scale[None, :, None]
        return u / (1 + 1e-6 * (2 + u))

    if with_direct:
        # Each model has its own live fraction, including the 2 cps background.
        return (rate(direct), rate(conditional)), (rate(analog_direct), rate(analog))
    return rate(conditional), rate(analog)


def switch_margins(direct, full):
    """Per batch, positive margin favors a second wipe at the work counter."""
    if direct.shape != (N, 2, 18) or full.shape != direct.shape:
        raise ValueError("expected two endpoint fields per decision batch")
    gross = (np.stack((direct, full))[:, :, :, R] + 2) / (1 + 2e-6)
    margin = gross[:, :, 1] - 0.8 * gross[:, :, 0]
    return np.stack([*margin, margin[1] - margin[0]])


def first_decision(folder, binary, workers, *, histories=10_000_000, seed=411_000_043):
    """Repeat the near-threshold comparison on new Geant4 streams at the shared poses."""
    from live_summary import shield_probability

    with np.load(folder / "decision_states.npz") as f:
        i = f["key"].tolist().index("first-low_efficiency-open_loop-00317")
        data = {k: v[[i]] for k, v in {"key": f["key"], **scene_inputs(f)}.items()}
    np.testing.assert_array_equal(data["extra"], 0)
    np.testing.assert_allclose(data["xyz"][0, R], [11.1, 1.65, 0.8], atol=1e-6, rtol=0)
    output = folder / "counting"
    output.mkdir(exist_ok=True)
    scores = flight_panel(
        data,
        [("initial", 0), ("final", 0)],
        output / "first_decision.npz",
        binary,
        workers,
        histories=histories,
        seed=seed,
        with_direct=True,
    )
    if binary is not None:
        return
    rows = []
    for method, fields in zip(("conditional", "ordinary"), scores, strict=True):
        margins = switch_margins(*fields)
        for j, model in enumerate(("direct", "full", "full_minus_direct")):
            values = margins[j]
            width = t.ppf(1 - 0.025 / 3, N - 1) * values.std(ddof=1) / np.sqrt(N)
            row = dict(
                method=method,
                model=model,
                margin_cps=values.mean(),
                simultaneous_half95_cps=width if width > 0 else np.nan,
            )
            if j < 2:
                rates = fields[j].mean(0)
                gross = (rates[:, R] + 2) / (1 + 2e-6)
                row.update(
                    initial_cps=gross[0],
                    after_first_cps=gross[1],
                    gross_ratio=gross[1] / gross[0],
                    p_shield=shield_probability(rates),
                )
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(output / "first_decision.csv", index=False, float_format="%.10g")
    print(table.round(6).to_string(index=False))


def order_states(folder):
    """Keep one reached state per order, independent of trial and archive ordering."""
    trials = pd.read_csv(folder / "counting_trials.csv")
    keys = "counting-" + trials["mode"] + "/" + trials["case"]
    schedules = trials.set_index(keys, verify_integrity=True)["actions"]
    with np.load(folder / "control_states.npz") as f:
        data = dict(f)
    if not trials.success.all() or sorted(schedules.index) != sorted(data["key"]):
        raise ValueError("expected all completed counting trials in the state table")
    orders = schedules.loc[data["key"]].to_numpy()
    groups, states, _ = states_for(data)
    if set(orders) != {"DDS", "DSD"} or len(states) != 3 or groups["initial"].any():
        raise ValueError("expected one starting state and two distinct final states")
    np.testing.assert_array_equal(
        data["after_first"], np.repeat(data["after_first"][:1], len(orders), 0)
    )
    picks = []
    for order in ("DDS", "DSD"):
        (first,) = np.unique(groups["final"][orders == order])
        picks.append(first)
    return {"key": np.array(["DDS", "DSD"]), **{k: v[picks] for k, v in scene_inputs(data).items()}}


def order_effects(scores):
    """DSD minus DDS at the same counters, using one paired difference per stream."""
    rows = []
    regions = {"R": [R], "W": [W], "P": [0], "survey": slice(None)}
    for method, rates in scores.items():
        if rates.shape != (N, 2, 18) or not np.isfinite(rates).all() or rates.min() < 0:
            raise ValueError("expected paired endpoint rates")
        for name, subset in regions.items():
            a, b = rates[:, :, subset].mean(axis=-1).T
            delta = b - a
            # Suppress poorly sampled intervals as in estimate().
            hits_a, hits_b = np.count_nonzero(a), np.count_nonzero(b)
            h = t.ppf(1 - 0.025 / len(regions), N - 1) * delta.std(ddof=1) / np.sqrt(N)
            rows.append(
                dict(
                    method=method,
                    region=name,
                    DDS_cps=a.mean(),
                    DSD_cps=b.mean(),
                    DDS_nonzero_batches=hits_a,
                    DSD_nonzero_batches=hits_b,
                    changed_batches=np.count_nonzero(delta),
                    change_cps=delta.mean(),
                    simultaneous_half95=h if h > 0 and min(hits_a, hits_b) * 2 >= N else np.nan,
                )
            )
    return pd.DataFrame(rows)


def action_order(folder, binary, workers, *, compute_native=False):
    """Compare two different work sequences at fixed all-photon transport."""
    folder = folder / "counting"
    data = order_states(folder)
    states = [("final", 0), ("final", 1)]
    seeds = np.random.SeedSequence(431_000_071).generate_state(N, dtype=np.uint64)
    solver = folder / "order_solver.npz"
    if compute_native:
        native_panel(data, states, solver, workers, seeds=seeds, histories=131_072, paired=True)
        return
    scores = flight_panel(
        data,
        states,
        folder / "order_flights.npz",
        binary,
        workers,
        histories=6_000_000,
        seed=433_100_009,
        paired=True,
    )
    if binary is not None:
        return
    with np.load(solver) as f:
        for k, v in scene_inputs(data).items():
            np.testing.assert_array_equal(f[k], v)
        np.testing.assert_array_equal(f["seeds"], seeds)
        np.testing.assert_array_equal(f["labels"], ["final:DDS", "final:DSD"])
        if not f["paired_aperture"] or f["histories"] != 131_072:
            raise ValueError("unexpected sampling in the order comparison")
        raw = f["rates"][:, :, 1]
    full, ordinary = scores
    table = order_effects(
        {"conditional": full, "ordinary": ordinary, "native": raw / (1 + 1e-6 * (2 + raw))}
    )
    table.to_csv(folder / "order_changes.csv", index=False, float_format="%.10g")
    print(table.round(6).to_string(index=False))


SHEET_STATES = ("parked", "placed_A", "placed_B", "final_A", "final_B")


def sheet_trajectory(path, fit):
    """Read a full GUI recording and its final contact map, in acquisition order."""
    run = json.loads((path / "result.json").read_bytes())
    snapshots = run["fixed_evaluation"]["snapshots"]
    ops = run["operations"]
    if (
        run["photon_buildup"].get("public_transport") != fit
        or not run["photon_buildup"].get("paired_aperture")
        or run["disturbance_configuration"]
        or len(snapshots) != 4
        or [o["action"]["action_type"] for o in ops]
        != ["decontaminate", "place_shield", "decontaminate"]
        or any(o["result"]["status"] != "completed" for o in ops)
    ):
        raise ValueError("expected the completed nominal paired-sheet experiment")
    row = dict(
        case="sheet",
        mode="multiple_scatter",
        seed=317,
        policy="count_feedback",
        portable=True,
        xyz_m=snapshots[0]["positions_world_m"],
        source_cps=[s["source_cps"] for s in snapshots],
        decisions=[
            dict(
                action=o["action"]["action_type"],
                removed_bq=o["result"]["public_details"].get("removed_activity_bq"),
            )
            for o in ops
        ],
    )
    initial = run["policy_comparison"]["initial_measurement"]
    counts = [
        {r["detector_path"]: (r["counts"], r["counts_per_bin"]) for r in records}
        for records in (initial, ops[0]["verification"])
    ]
    if any(len(c) != 6 for c in counts):
        raise ValueError("missing pre-placement counters")
    first, placed = extract(path, row, first_pass=True, run=run)
    (last,) = extract(path, row, run=run)
    return counts, first, placed, last


def collect_sheet(folder, recordings):
    counts_a, parked, a, final_a = sheet_trajectory(recordings[0], "uncollided")
    counts_b, check, b, final_b = sheet_trajectory(recordings[1], None)
    if counts_a != counts_b:
        raise ValueError("different observations before placement")
    for key, value in scene_inputs(parked).items():
        np.testing.assert_array_equal(value, check[key], err_msg=key)
    np.testing.assert_array_equal(parked["archived"], check["archived"])
    rows = (parked, a, b, final_a, final_b)
    data = {k: np.stack([r[k] for r in rows]) for k in scene_inputs(parked)}
    for key in ("xyz", "extra", "initial_cargo", "initial_pose"):
        for value in data[key][1:]:
            np.testing.assert_array_equal(value, data[key][0], err_msg=key)
    np.testing.assert_array_equal(data["final"][1], data["final"][2])
    np.savez_compressed(
        folder / "sheet_states.npz",
        **data,
        key=SHEET_STATES,
        online=[r["archived"][1] for r in rows],
    )


def sheet_pair(folder, binary, workers, *, histories=6_000_000):
    """Use common emissions across parked, fitted placements and final states."""
    with np.load(folder / "sheet_states.npz") as f:
        np.testing.assert_array_equal(f["key"], SHEET_STATES)
        data = dict(f)
    states = [("final", j) for j in range(len(SHEET_STATES))]
    scores = flight_panel(
        data,
        states,
        folder / "sheet_flights.npz",
        binary,
        workers,
        histories=histories,
        seed=377_300_091,
        paired=True,
    )
    if binary is not None:
        return
    rows = []
    # Four contrasts and two endpoints, all defined before transport.
    for a, b in ((0, 1), (0, 2), (1, 2), (3, 4)):
        for region, subset in (("P", slice(0, 1)), ("survey", slice(None))):
            row = dict(before=SHEET_STATES[a], after=SHEET_STATES[b], region=region)
            for label, rates in zip(("conditional", "analog"), scores, strict=True):
                diff = (rates[:, b, subset] - rates[:, a, subset]).mean(axis=-1)
                row[label + "_cps"] = diff.mean()
                width = t.ppf(1 - 0.025 / 8, N - 1) * diff.std(ddof=1) / np.sqrt(N)
                row[label + "_half95"] = width if width > 0 else np.nan
            row["online_cps"] = (data["online"][b, subset] - data["online"][a, subset]).mean()
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(folder / "sheet_changes.csv", index=False, float_format="%.10g")
    print(table.round(6).to_string(index=False))


def portable(folder, binary, workers):
    """Recheck small changes above the large background from the portable carrier."""
    from policy_outcomes import combine, load_reference

    base, data, original, extra, states, ix = combine(folder)
    if "cargo" not in data or "isotope" in data:
        raise ValueError("expected the portable Cs-137 runs")
    histories = 3_000_000
    scores = flight_panel(
        data,
        states,
        folder / "conditional_flights.npz",
        binary,
        workers,
        histories=histories,
        seed=290_000_027,
    )
    if binary is not None:
        return
    full, same_history = scores
    regular = load_reference(folder / "geant4_live.npz", base, original)[:, :, 1, :, 0]
    solver = read(
        folder / "live_solver.npz",
        [f"{p}-{base['key'][j]}" for p, j in original],
        ORIGINAL_SEEDS,
        ORIGINAL_HISTORIES,
    )[:, :, 1, :, 0]
    compare_inputs(base, folder / "live_solver.npz", folder / "geant4_live.npz")
    _, _, base_ix = states_for(base)
    order = [states.index(s) for s in original]
    target = full[:, order]
    online = np.array([base["archived"][j, PHASES.index(p)] for p, j in original])

    def delta(x):
        return x[base_ix[1]] - x[base_ix[0]]

    print("Batches, states and emissions", N, len(states), N * len(states) * histories)
    for name, sample, ref in (
        ("Ordinary, original", regular.mean(0), target.mean(0)),
        ("Ordinary, shared", same_history[:, order].mean(0), target.mean(0)),
        ("Ordinary halves", regular[:3].mean(0), regular[3:].mean(0)),
        ("Conditional halves", target[:6].mean(0), target[6:].mean(0)),
        ("Online", online, target.mean(0)),
        ("High budget", solver.mean(0), target.mean(0)),
    ):
        print(
            name,
            "L % rates/changes",
            normalized_l1(sample, ref),
            normalized_l1(delta(sample), delta(ref)),
        )
    print(
        "Ordinary minus conditional (cps)", interval((same_history - full).mean((1, 2)), batches=N)
    )
    rows = []
    keys = data["key"].tolist()
    for j, case in enumerate(base["key"]):
        k = keys.index("uncollided/" + case)
        if ix[0, j] != ix[0, k]:
            raise ValueError("different initial states")
        change = full[:, ix[1, j]] - full[:, ix[0, j]]
        difference = full[:, ix[1, j]] - full[:, ix[1, k]]
        row = dict(case=case, same_final=ix[1, j] == ix[1, k])
        for label, arr in (("change", change), ("trajectory", difference)):
            for loc, v in (("P", arr[:, 0]), ("mean", arr.mean(1))):
                key = f"{label}_{loc}"
                row[key + "_cps"], row[key + "_half95"] = interval(v, batches=N)
        rows.append(row)
    table = pd.DataFrame(rows)
    print(table[~table.same_final].round(4).to_string(index=False))
    table.to_csv(folder / "conditional_changes.csv", index=False, float_format="%.10g")


def room_cohort(folder, binary, workers):
    """All live pairs at equal numbers of probes per room, including the remote room."""
    data = inputs(folder, cohort=True)
    _, states, ix = states_for(data)
    path = folder / "room_flights.npz"
    scores = flight_panel(
        data,
        states,
        path,
        binary,
        workers,
        histories=6_000_000,
        seed=332_000_029,
    )
    if binary is not None:
        return
    full, same = scores
    with np.load(path) as f:
        print("Geant4 CPU hours", f["cpu_s"][..., 0].sum() / 3600)
        print(
            "Room four entries (ordinary, secondary first flights)",
            f["analog_hits"][..., 12:16].sum(),
            f["secondary_hits"][..., 12:16].sum(),
        )
    with np.load(folder / "room_solver_high.npz") as f:
        for k, v in scene_inputs(data).items():
            np.testing.assert_array_equal(f[k], v)
        np.testing.assert_array_equal(f["seeds"], ROOM_SEEDS)
        np.testing.assert_array_equal(f["labels"], [f"{p}:{data['key'][j]}" for p, j in states])
        if not f["paired_aperture"] or f["histories"] != HISTORIES:
            raise ValueError("wrong solver budget or sampling")
        raw = f["rates"][:, :, 1]
        if raw.shape != (BATCHES, len(states), 18) or not np.isfinite(raw).all() or raw.min() < 0:
            raise ValueError("invalid high-budget response")
        high = raw / (1 + (raw + 2) * 1e-6)
    names = [k.removeprefix("quarters-") for k in data["key"]]
    labels = [f"{p}-{names[j]}" for p, j in states]
    model = folder / "live_quadrants.npz"
    compare_inputs(data, model, folder / "geant4_quadrants.npz")
    base = read(model, labels, ORIGINAL_SEEDS, ORIGINAL_HISTORIES)[:, :, 1, :, 0]
    ids = np.sort(np.unique(ix, axis=1, return_index=True)[1])
    before, after = ix[:, ids]
    rows = []
    for region, subset in (("all", slice(16)), ("fourth", slice(12, 16))):
        ref = full[..., subset].mean(0)
        delta = ref[after] - ref[before]
        for tag, table in (
            ("ordinary", same),
            ("split", full[:6]),
            ("initial", base),
            ("high", high),
        ):
            values = table[..., subset].mean(0)
            vs = full[6:, :, subset].mean(0) if tag == "split" else ref
            reference_change = vs[after] - vs[before] if tag == "split" else delta
            print(
                region,
                tag,
                "L % rates/changes",
                round(normalized_l1(values, vs), 4),
                round(normalized_l1(values[after] - values[before], reference_change), 4),
            )
        diff = full[:, after, subset].mean(2) - full[:, before, subset].mean(2)
        center, half = interval(diff, batches=N)
        simultaneous = t.ppf(1 - 0.025 / len(ids), N - 1) * diff.std(0, ddof=1) / np.sqrt(N)
        print(
            region,
            "range of changes",
            center.min(),
            center.max(),
            "upper bounds below zero (individual, simultaneous)",
            (center + half < 0).sum(),
            (center + simultaneous < 0).sum(),
        )
        for i, j in enumerate(ids):
            rows.append(
                dict(
                    case=names[j],
                    region=region,
                    geant4_cps=center[i],
                    half95=half[i],
                    simultaneous_half95=simultaneous[i],
                    high_cps=(high[:, after[i], subset] - high[:, before[i], subset]).mean(),
                    base_cps=(base[:, after[i], subset] - base[:, before[i], subset]).mean(),
                )
            )
    pd.DataFrame(rows).to_csv(folder / "room_precision.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    parser.add_argument("--workers", type=int, default=1)
    panel = parser.add_mutually_exclusive_group()
    panel.add_argument("--shielding", action="store_true")
    panel.add_argument("--portable", action="store_true")
    panel.add_argument("--sheet", action="store_true", help="portable GUI pair at fixed counts")
    parser.add_argument("--recordings", type=Path, nargs=2, metavar=("DIRECT", "SCATTER"))
    panel.add_argument("--cohort", action="store_true", help="all live quadrant cases")
    panel.add_argument("--first-decision", action="store_true", help="low-efficiency first wipe")
    panel.add_argument("--action-order", action="store_true", help="paired DDS and DSD endpoints")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--geant4", type=Path)
    group.add_argument("--native", action="store_true")
    args = parser.parse_args()
    if args.recordings and not args.sheet:
        parser.error("--recordings requires --sheet")
    if args.action_order:
        action_order(args.directory, args.geant4, args.workers, compute_native=args.native)
    elif args.first_decision:
        if args.native:
            parser.error("first decision compares Geant4 with the recorded controller")
        first_decision(args.directory, args.geant4, args.workers)
    elif args.sheet:
        if args.native:
            parser.error("the sheet check uses the recorded online scores")
        if args.recordings:
            collect_sheet(args.directory, args.recordings)
        if not args.recordings or args.geant4:
            sheet_pair(args.directory, args.geant4, args.workers)
    elif args.cohort:
        if args.native:
            native(args.directory, args.workers, cohort=True)
        else:
            room_cohort(args.directory, args.geant4, args.workers)
    elif args.portable:
        if args.native:
            parser.error("the portable comparison uses the recorded live solver")
        portable(args.directory, args.geant4, args.workers)
    elif args.shielding:
        if args.native:
            parser.error("use shield_sampling.py for the corresponding RadInterAct results")
        if args.geant4:
            shields(args.geant4, args.directory, args.workers)
        else:
            from extended_summary import conditional_shields

            conditional_shields(
                args.directory,
                read_flights(args.directory / "shield_flights.csv", SHIELDS, SHIELD_SEEDS),
                EMISSIONS,
            )
    elif args.geant4:
        reference(args.geant4, args.directory, args.workers)
    elif args.native:
        native(args.directory, args.workers)
    else:
        report(args.directory)
