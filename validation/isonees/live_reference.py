"""Paired transport of the measured endpoints of the new live-scatter runs.

Use the original online predictions as one comparison. The two independent
offline solvers use the same reconstructed plate pose and activity inventory.
Every completed pair receives a reference. Identical states share transport,
and work can be batched as live trials complete.
"""

import argparse
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from live_states import PHASES, state_indices
from pulse_thresholds import (
    COUNTER_FIELDS,
    DEFAULT_RESPONSE,
    EDGES,
    EVENTS,
    check_response,
    entries,
    pulse_areas,
    response_fields,
)
from robot_replay import endpoint_scenes
from scatter_summary import BATCHES, HERE, SEEDS, R, W, interval, normalized_l1, transport_signs

HISTORIES = 32_768
PAIRED_SEEDS = np.random.SeedSequence(297_000_073).generate_state(BATCHES, dtype=np.uint64)
# Extents of the tagged four-room material mesh plus the live solver's
# five-metre air margin. The earlier replay used a larger fixed volume.
LIVE_AIR_BOX = ((-11.1, -9.1, -5.2), (27.1, 15.1, 8.0))
ONLINE_HISTORIES = 4_096
# New streams, separate from the fixed seed used to produce the observations.
SENSITIVITY_SEEDS = [120_000_179 + 1009 * i for i in range(32)]


def states_for(data):
    groups = state_indices(data)
    states = [(p, int(i)) for p in PHASES for i in np.unique(groups[p])]
    indices = np.array([[states.index((p, i)) for i in groups[p]] for p in PHASES])
    return groups, states, indices


def g4seed(phase, i, b):
    return 70_000_003 + i * 20011 + (phase == "initial") * 800003 + 1009 * b


def reference_seeds(data, states):
    offset = 6_000_000 if data["key"][0].startswith("first-") else 0
    if data["key"][-1].startswith("counting-"):
        offset += 170_000_000
    if data["key"][0].startswith("quarters-"):
        offset += 40_000_000
    if "cargo" in data:
        offset += 30_000_000 if data["key"][0].startswith("handling-") else 26_000_000
    seeds = offset + np.array([[g4seed(p, i, b) for p, i in states] for b in range(BATCHES)])
    if "isotope" in data:
        from spectrometer import LINES

        expected = np.tile(LINES["Co60"], (len(data["key"]), 1, 1))
        np.testing.assert_array_equal(data["source_lines"], expected)
        if not np.all(data["isotope"] == "Co-60") or not np.all(data["pulse_cut_keV"] == 100):
            raise ValueError("unexpected live source or detector")
        return seeds[:, :, None] + np.array([90_000_013, 92_000_041])
    return seeds


def check_export(data, i, phase, folder, *, world=LIVE_AIR_BOX):
    """Match the staged source table, sensors and deployed plate to the live state."""
    from scipy.spatial.transform import Rotation

    src = np.loadtxt(folder / f"{phase}.tsv", ndmin=2)
    rows = [line.split() for line in (folder / f"{phase}.txt").read_text().splitlines() if line]
    points = np.array([row[1:] for row in rows if row[0] == "probe"], dtype=float)
    if points.shape != (18, 3):
        raise ValueError("incomplete probe layout")
    if src.shape[1] != 4 or not np.isfinite(src).all() or (src[:, 3] <= 0).any():
        raise ValueError("invalid emission table")
    origin = data["xyz"][i, 0] - points[0]
    np.testing.assert_allclose(points + origin, data["xyz"][i], rtol=0, atol=1e-9)
    (half,) = [np.asarray(row[1:], float) for row in rows if row[0] == "world"]
    if half.shape != (3,) or not np.isfinite(half).all() or np.any(half <= 0):
        raise ValueError("invalid Geant4 air volume")
    np.testing.assert_allclose(
        [origin - half, origin + half], world, rtol=0, atol=2e-6, err_msg="different air volume"
    )
    extra = data["extra"][i]
    np.testing.assert_allclose(src[:, 3].sum(), 70e6 + extra[3], rtol=0, atol=1e-5)
    cargo = "initial_cargo" if phase == "initial" else "cargo"
    pose = data["initial_pose" if phase == "initial" else "pose"][i]
    rotation = Rotation.from_quat(np.r_[pose[4:], pose[3]]).as_matrix()
    half = [0.0002 if cargo in data else 0.025, 0.22, 0.35]
    center = pose[:3] + rotation @ [0.0002 if cargo in data else 0, 0, 0.55] - origin
    target = np.r_[center, half, rotation.T.ravel()]
    for kind, *values in rows:
        if kind == "lead":
            bounds = np.asarray(values, dtype=float).reshape(3, 2)
            candidate = np.r_[bounds.mean(1), np.ptp(bounds, axis=1) / 2, np.eye(3).ravel()]
        elif kind == "oriented_lead":
            candidate = np.asarray(values, dtype=float)
        else:
            continue
        if np.allclose(candidate, target, rtol=0, atol=2e-6):
            break
    else:
        raise ValueError(f"{phase} shield pose or gauge mismatch")
    bay = data[cargo][i, 0, :3] if cargo in data else [2.4, 0.0, 0.55]
    np.testing.assert_allclose(src[0, :3] + origin, bay, rtol=0, atol=2e-6)
    np.testing.assert_allclose(src[0, 3], 50e6, rtol=0, atol=1e-5)
    if extra[3]:
        np.testing.assert_allclose(src[1, :3] + origin, extra[:3], rtol=0, atol=2e-6)
        np.testing.assert_allclose(src[1, 3], extra[3], rtol=0, atol=1e-5)
    start = 1 + int(extra[3] > 0)
    if phase == "final":
        remaining = data["final"][i]
        positive = remaining[remaining > 0]
        np.testing.assert_allclose(
            src[start : start + len(positive), 3], positive, rtol=0, atol=1e-6
        )
        np.testing.assert_allclose(
            src[start + len(positive) :, 3].sum(), 20e6 - remaining.sum(), rtol=0, atol=1e-5
        )
        if len(src) > start + len(positive):
            receiver = [-4.6, 3.38, 0.1] if cargo in data else [-4.6, 2.6, 0.02]
            np.testing.assert_allclose(src[-1, :3] + origin, receiver, rtol=0, atol=2e-6)
    else:
        np.testing.assert_allclose(src[start:, 3].sum(), 20e6, rtol=0, atol=1e-5)


def scene_inputs(data):
    keys = (
        "xyz",
        "extra",
        "initial_pose",
        "pose",
        "final",
        "initial_cargo",
        "cargo",
        "isotope",
        "source_lines",
        "pulse_cut_keV",
        *("counter_" + name for name in COUNTER_FIELDS),
    )
    return {k: data[k] for k in keys if k in data}


def check_live_response(data, response):
    """Verify the gross comparison channel against the actual live detector."""
    if "isotope" not in data:
        return
    energy, areas = response
    for i, cut in enumerate(data["pulse_cut_keV"]):
        np.testing.assert_array_equal(data["counter_response_energy_keV"][i], energy)
        np.testing.assert_array_equal(
            data["counter_energy_bin_edges_keV"][i], [cut, 400, 600, 1000, 2000]
        )
        np.testing.assert_allclose(
            data["counter_effective_area_m2_per_bin"][i].sum(-1),
            areas[:, EDGES[:-1] >= cut].sum(-1),
            rtol=1e-12,
            atol=0,
            equal_nan=False,
        )
        np.testing.assert_array_equal(data["counter_background_cps_per_bin"][i], [0.5] * 4)
        np.testing.assert_equal(data["counter_dead_time_s"][i], 1e-6)


def reference(data, states, stages, binary, output, workers, *, profile=DEFAULT_RESPONSE):
    response = pulse_areas(profile=profile)
    check_live_response(data, response)
    shape = (BATCHES, len(states))
    rates = np.full((*shape, 2, 18), np.nan)
    pulses = np.full((*rates.shape, len(EDGES) - 1), np.nan)
    times = np.full((*shape, 2), np.nan)
    seeds = reference_seeds(data, states)
    labels = [f"{phase}-{data['key'][i]}" for phase, i in states]
    arrivals = np.full((*shape, 18), -1, dtype=np.int64)
    inputs = scene_inputs(data)
    prior_inputs = False
    extend_inputs = False
    if output.is_file():
        with np.load(output, allow_pickle=False) as prev:
            np.testing.assert_array_equal(prev["edges"], EDGES)
            if "pulse_area_m2" in prev:
                check_response(prev, response)
            elif profile.resolve() != DEFAULT_RESPONSE.resolve():
                raise ValueError("use a fresh output for a non-default response")
            if prev["histories"] != EVENTS:
                raise ValueError("inconsistent reference budget")
            reuse = [labels.index(k) for k in prev["labels"]]
            np.testing.assert_array_equal(prev["seeds"], seeds[:, reuse])
            if "xyz" in prev:
                if set(scene_inputs(prev)) != set(inputs):
                    raise ValueError("different equipment in partial reference")
                for k, v in inputs.items():
                    np.testing.assert_array_equal(prev[k], v[: len(prev[k])])
                prior_inputs = True
                extend_inputs = len(prev["xyz"]) < len(inputs["xyz"])
            rates[:, reuse] = prev["rates"]
            pulses[:, reuse] = prev["pulse"]
            times[:, reuse] = prev["times"]
            if "arrivals" in prev:
                arrivals[:, reuse] = prev["arrivals"]

    def save():
        part = output.with_suffix(".partial.npz")
        np.savez_compressed(
            part,
            seeds=seeds,
            labels=labels,
            rates=rates,
            pulse=pulses,
            histories=EVENTS,
            **(
                {"arrivals": arrivals} if (arrivals[np.isfinite(times[:, :, 0])] >= 0).all() else {}
            ),
            **inputs,
            **response_fields(profile, response),
            times=times,
            edges=EDGES,
        )
        os.replace(part, output)

    with ThreadPoolExecutor(workers) as pool:
        jobs = {}
        for j, (phase, i) in enumerate(states):
            if not prior_inputs or not np.isfinite(rates[:, j]).all():
                check_export(data, i, phase, stages / f"{i:02d}")
            for b in range(BATCHES):
                if np.isfinite(rates[b, j]).all():
                    continue
                key = pool.submit(
                    entries,
                    binary.resolve(),
                    stages / f"{i:02d}",
                    phase,
                    seeds[b, j],
                    EVENTS,
                    70e6 + data["extra"][i, 3],
                    count_arrivals=True,
                    response=response,
                    source_lines=data["source_lines"][i] if "isotope" in data else None,
                    pulse_cut_keV=data["pulse_cut_keV"][i] if "isotope" in data else None,
                )
                jobs[key] = (b, j)
        for job in as_completed(jobs):
            b, j = jobs[job]
            rates[b, j], pulses[b, j], times[b, j], arrivals[b, j] = job.result()
            save()
            print(
                "Completed", labels[j], seeds[b, j], "seconds", round(times[b, j, 0], 2), flush=True
            )
        # Additional trials sometimes reach only states already scored.
        # Retain the larger input panel without launching a single photon.
        if not jobs and extend_inputs:
            save()


def native(
    data,
    states,
    groups,
    output,
    workers,
    *,
    profile=DEFAULT_RESPONSE,
    operational=False,
    world_bounds_m=None,
    sampling=None,
    paired_aperture=False,
):
    from radcounter.core.models.radiation import DetectorSpec
    from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

    response = pulse_areas(profile=profile)
    check_live_response(data, response)
    pulse = DetectorSpec("pulse", EDGES, *response, np.zeros(len(EDGES) - 1))
    labels = [f"{phase}-{data['key'][i]}" for phase, i in states]
    if sampling is not None and operational:
        raise ValueError("the online sensitivity check has a fixed sampling design")
    if paired_aperture:
        if operational or sampling is not None:
            raise ValueError("the paired comparison has its own fixed stream set")
        sampling = PAIRED_SEEDS, HISTORIES
    seeds, histories = sampling or (
        (SENSITIVITY_SEEDS, ONLINE_HISTORIES) if operational else (SEEDS, HISTORIES)
    )
    rates = np.full((len(seeds), len(states), 2, 18), np.nan)
    pulses = np.full((*rates.shape, len(EDGES) - 1), np.nan)
    for b, seed in enumerate(seeds):
        model = MultipleScatterModel(
            histories=histories,
            workers=workers,
            seed=int(seed),
            world_bounds_m=world_bounds_m,
            paired_aperture=paired_aperture,
        )
        with tempfile.TemporaryDirectory() as tmp:
            for j, post, sim in endpoint_scenes(data, model, Path(tmp)):
                phase = PHASES[post]
                if j != groups[phase][j]:
                    continue
                idx = states.index((phase, j))
                for detector, out in (
                    (sim.configuration.detectors["gamma-counter"], rates),
                    (pulse, pulses),
                ):
                    value = np.zeros_like(out[b, idx])
                    for source in sim.sources:
                        lines = sim.configuration.isotopes[source.isotope_id]
                        channels = model.kernel(
                            sim.transport,
                            source.positions_m,
                            data["xyz"][j],
                            [line.energy_keV for line in lines],
                            [line.yield_per_decay for line in lines],
                            detector,
                        )
                        v = np.einsum("s,tsdb->tdb", source.activity_bq, channels)
                        value += v.sum(axis=-1) if out is rates else v
                    out[b, idx] = value
        print("Completed native stream", seed, flush=True)
    np.savez_compressed(
        output,
        rates=rates,
        pulse=pulses,
        seeds=seeds,
        edges=EDGES,
        labels=labels,
        histories=histories,
        paired_aperture=paired_aperture,
        **({"world_bounds_m": world_bounds_m} if world_bounds_m is not None else {}),
        **scene_inputs(data),
        **response_fields(profile, response),
    )


def compare_inputs(data, solver, geant4):
    """Keep comparisons on the same source map, equipment, probes and pulse shape."""
    inputs = scene_inputs(data)
    with (
        np.load(solver, allow_pickle=False) as first,
        np.load(geant4, allow_pickle=False) as second,
    ):
        for record in (first, second):
            if "world_bounds_m" in record:
                raise ValueError("spatial sensitivity runs use a separate air volume")
            if set(scene_inputs(record)) != set(inputs):
                raise ValueError("different live equipment or spectrum")
            for key, values in inputs.items():
                np.testing.assert_array_equal(record[key], values, err_msg=f"different {key}")
        check_response(first, (second["pulse_energy_keV"], second["pulse_area_m2"]))
        check_live_response(data, (first["pulse_energy_keV"], first["pulse_area_m2"]))


def read(path, labels, seeds, histories):
    with np.load(path, allow_pickle=False) as values:
        np.testing.assert_array_equal(values["labels"], labels)
        np.testing.assert_array_equal(values["seeds"], seeds)
        np.testing.assert_array_equal(values["edges"], EDGES)
        rates, pulse = values["rates"], values["pulse"]
        if (
            values["histories"] != histories
            or rates.shape != (len(seeds), len(labels), 2, 18)
            or pulse.shape != (*rates.shape, len(EDGES) - 1)
            or any(not np.isfinite(a).all() or a.min() < 0 for a in (rates, pulse))
        ):
            raise ValueError("missing or invalid reference entries")
    spectrum = np.cumsum(pulse[..., ::-1], axis=-1)[..., ::-1]
    raw = np.concatenate((rates[..., None], spectrum), axis=-1)
    return raw / (1 + 1e-6 * (2 + raw))


def summary(data, states, indices, model, ref, output=None, *, paired_aperture=False):
    compare_inputs(data, model, ref)
    labels = [f"{phase}-{data['key'][i]}" for phase, i in states]
    seeds = reference_seeds(data, states)
    with np.load(model) as stored:
        if bool(stored.get("paired_aperture", False)) != paired_aperture:
            raise ValueError("use the matching aperture sampling scheme")
    estimate = read(model, labels, PAIRED_SEEDS if paired_aperture else SEEDS, HISTORIES)
    truth = read(ref, labels, seeds, EVENTS)
    before, after = indices
    _, unique, group = np.unique(indices, axis=1, return_index=True, return_inverse=True)
    group = group.ravel()
    # Slice the response first. Combining a state index array with a
    # separated scalar channel index would move the state before the batch.
    instrument = truth[..., 0]
    delta_g4 = instrument[:, after[unique]] - instrument[:, before[unique]]
    holm = transport_signs(delta_g4.mean(-1).swapaxes(1, 2))
    print("Pairs", len(data["key"]), "distinct pairs", len(unique), "states", len(labels))
    online = data["archived"]
    actual = np.array([online[i, PHASES.index(p)] for p, i in states])
    all_g4 = truth[:, :, 1, :, 0].mean(0)
    columns = {
        "case": data["key"],
        "initial_state": before,
        "final_state": after,
        "online_change_cps": (online[:, 1] - online[:, 0]).mean(-1),
        "G4_direct_p_holm": holm[0, group],
        "G4_all_p_holm": holm[1, group],
    }
    print("Online single-stream L1 %", normalized_l1(actual, all_g4))
    print(
        "Online change L1 %",
        normalized_l1(
            (online[:, 1] - online[:, 0])[unique], (all_g4[after] - all_g4[before])[unique]
        ),
    )
    direct = estimate[:, :, 0, :, 0].mean(0)
    reference_change = all_g4[after] - all_g4[before]
    for name, rates in (
        ("online", actual),
        ("direct", direct),
        ("scatter", estimate[:, :, 1, :, 0].mean(0)),
    ):
        delta = rates[after] - rates[before]
        abs_error = abs(delta - reference_change)
        columns[name + "_change_L1_pct"] = np.divide(
            100 * abs_error.sum(1),
            np.abs(reference_change).sum(1),
            out=np.full(len(delta), np.nan),
            where=np.abs(reference_change).sum(1) > 0,
        )
        print(
            name,
            "change L1 %, MAE of spatial change / R / W (cps)",
            np.round(
                [
                    normalized_l1(delta[unique], reference_change[unique]),
                    np.abs((delta - reference_change)[unique].mean(1)).mean(),
                    abs_error[unique, R].mean(),
                    abs_error[unique, W].mean(),
                ],
                4,
            ),
        )
    print(
        "Matched direct L1 % against all / uncollided Geant4",
        normalized_l1(direct, all_g4),
        normalized_l1(direct, truth[:, :, 0, :, 0].mean(0)),
    )
    print(
        "Independent reference halves L1 %",
        normalized_l1(truth[:3, :, 1, :, 0].mean(0), truth[3:, :, 1, :, 0].mean(0)),
    )
    base_label = "live" if "isotope" in data else "synthetic"
    if "isotope" in data:
        q = 1 + EDGES[:-1].tolist().index(int(data["pulse_cut_keV"][0]))
        for panel in (estimate, truth):
            np.testing.assert_allclose(panel[..., 0], panel[..., q], rtol=1e-11, atol=1e-12)
    for q, label in enumerate([base_label, *EDGES[:-1]]):
        if q and "isotope" in data and label == data["pulse_cut_keV"][0]:
            continue
        g, m = [a[:, :, 1, :, q] for a in (truth, estimate)]
        delta = [a[:, after] - a[:, before] for a in (g, m)]
        print(
            label,
            "state L1 %",
            round(normalized_l1(m.mean(0), g.mean(0)), 4),
            "change L1 %",
            round(normalized_l1(delta[1].mean(0)[unique], delta[0].mean(0)[unique]), 4),
        )
        for name, d in zip(("G4", "RadInterAct"), delta, strict=True):
            mean, half = interval(d.mean(-1))
            if label in (base_label, 100, 150):
                prefix = f"{name}_{label}"
                columns[prefix + "_change_cps"] = mean
                columns[prefix + "_half95_cps"] = half
            if q == 0:
                for loc, j in (("R", R), ("W", W), ("P", 0)):
                    average, width = interval(d[:, :, j])
                    columns[f"{name}_{loc}_cps"] = average
                    columns[f"{name}_{loc}_half95_cps"] = width
            print(
                name,
                "Δ mean range",
                np.round([mean.min(), mean.max()], 4),
                "negative",
                sum(mean < 0),
                "upper < 0",
                sum(mean + half < 0),
                "lower > 0",
                sum(mean - half > 0),
                "R↓ W↑",
                np.sum((d[:, :, R].mean(0) < 0) & (d[:, :, W].mean(0) > 0)),
            )
    for tag, z in [("G4", truth), ("RadInterAct", estimate)]:
        uncollided = z[:, :, 0, :, 0]
        d = uncollided[:, after] - uncollided[:, before]
        mean, half = interval(d.mean(-1))
        columns[tag + "_direct_change_cps"] = mean
        columns[tag + "_direct_half95_cps"] = half
        print(tag, "direct increase", sum(mean > 0), "lower > 0", sum(mean - half > 0))
    if output is not None:
        import pandas as pd

        pd.DataFrame(columns).to_csv(output, index=False, float_format="%.10g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=HERE / "live_states.npz")
    parser.add_argument("--solver", type=Path)
    parser.add_argument("--reference", type=Path, default=HERE / "geant4_live.npz")
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--response", type=Path, default=DEFAULT_RESPONSE)
    parser.add_argument("--output", type=Path, help="per-trial changes, using the stored scores")
    parser.add_argument("--geant4", type=Path)
    parser.add_argument("--native", action="store_true")
    parser.add_argument(
        "--paired-aperture", action="store_true", help="pair aperture draws within photon histories"
    )
    parser.add_argument(
        "--operational",
        action="store_true",
        help="run 32 new transport seeds at the robot's history budget",
    )
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.paired_aperture and (args.geant4 or args.operational):
        parser.error("the paired-aperture comparison uses the high-budget native solver")
    if args.operational and not args.native:
        parser.error("--operational requires --native")
    if args.solver is None:
        default = "live_streams.npz" if args.operational else "live_solver.npz"
        args.solver = HERE / ("paired_solver.npz" if args.paired_aperture else default)
    with np.load(args.archive, allow_pickle=False) as saved:
        data = dict(saved)
    if "isotope" in data and args.response.resolve() != DEFAULT_RESPONSE.resolve():
        raise ValueError("the Co-60 runs use the 100 keV laboratory profile")
    groups, states, indices = states_for(data)
    if args.geant4:
        if not args.geometry or args.native:
            parser.error("specify a geometry folder and a single solver")
        reference(
            data,
            states,
            args.geometry,
            args.geant4,
            args.reference,
            args.workers,
            profile=args.response,
        )
    elif args.native:
        native(
            data,
            states,
            groups,
            args.solver,
            args.workers,
            profile=args.response,
            operational=args.operational,
            paired_aperture=args.paired_aperture,
        )
    else:
        summary(
            data,
            states,
            indices,
            args.solver,
            args.reference,
            args.output,
            paired_aperture=args.paired_aperture,
        )


if __name__ == "__main__":
    main()
