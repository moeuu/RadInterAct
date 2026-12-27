"""Sensitivity to the direction of incidence in the four-crystal array.

Use the same Swiss calibration for the pulse-height spread and deposit gains.
Only the irradiation geometry changes. Test interpolation on separate beams.
The chamber and field comparisons remain separate from this sensitivity test.
"""

import argparse
from pathlib import Path

import numpy as np
from cohort_comparison import PHASES, archive
from field_transfer import band_overlap
from pulse_thresholds import (
    AREA,
    DEFAULT_RESPONSE,
    EDGES,
    EVENTS,
    LINE,
    YIELD,
    entry_batch,
    score_responses,
)
from scatter_summary import HERE, NOMINAL, SEEDS, interval, normalized_l1
from spectrometer import DEPOSIT_BINS, deposition_samples, grid, resolution

UNIFORM = np.linspace(-1.0, 1.0, 17)
NORMAL = np.array([-0.9921875, -0.96875, -0.90625, 0.90625, 0.96875, 0.9921875])
BEAMS = np.sort(np.r_[UNIFORM, NORMAL])
# Each simulated cosine lies exactly on this regular mesh. Interpolating
# it first is equivalent to using the original 23 nonuniform knots.
COSINES = np.linspace(-1.0, 1.0, 257)
BEAM_ROWS = np.searchsorted(COSINES, BEAMS)
CONFIRM = np.array(
    [
        -0.99609375,
        -0.98046875,
        -0.953125,
        -0.890625,
        -0.8125,
        -0.5625,
        -0.1875,
        0.1875,
        0.4375,
        0.8125,
        0.890625,
        0.953125,
        0.98046875,
        0.99609375,
    ]
)
MIDPOINTS = np.array([-0.9375, -0.3125, 0.0625, 0.5625, 0.9375])
CHECK_LINES = np.array([80.0, 150.0, 300.0, 500.0, LINE])
HISTORIES = 60_000
SEED = 145_300_063


def regularize(knots, values, points):
    """Piecewise-linear interpolation along axis zero, including the endpoints."""
    hi = np.searchsorted(knots, points).clip(1, len(knots) - 1)
    w = ((points - knots[hi - 1]) / (knots[hi] - knots[hi - 1]))[:, None, None]
    return (1 - w) * values[hi - 1] + w * values[hi]


def calculate(binary, output):
    with np.load(DEFAULT_RESPONSE) as rll:
        bins, pars = rll["edges_keV"], rll["parameters"]
        scales = rll["full_partial_scales"]
    centers = 0.5 * (bins[1:] + bins[:-1])
    group = (centers[:, None] >= EDGES[:-1]) & (centers[:, None] < EDGES[1:])
    accepted = (centers >= 70) & (centers < 2000)
    ngu = band_overlap(bins) * accepted[:, None]
    smear = resolution(np.r_[pars[:4], 1.0]) @ np.column_stack((group, ngu))

    def table(angles, energies, offset, histories=HISTORIES):
        rows = []
        for j, cosine in enumerate(angles):
            seed = SEED + 1009 * (j + offset)
            cmd = [str(binary.resolve()), str(histories), str(seed), "--array-cosine", str(cosine)]
            spectrum = deposition_samples(cmd, energies, seed, histories, "ARRAY,", cosine=cosine)
            whole = np.abs(energies[:, None] - np.arange(DEPOSIT_BINS)) <= 1
            rows.append((spectrum * np.where(whole, *scales)) @ smear)
            print("Completed cosine", cosine, len(energies), "energies", flush=True)
        return np.stack(rows)

    energy = grid()
    energy = energy[energy <= 700]
    if not np.isin(CHECK_LINES, energy).all():
        raise ValueError("the independent directions must have matching energy knots")
    coarse = table(UNIFORM, energy, 0)
    check = table(MIDPOINTS, CHECK_LINES, len(UNIFORM))
    extra = table(NORMAL, energy, 32, 2 * HISTORIES)
    confirm = table(CONFIRM, CHECK_LINES, 48, 3 * HISTORIES)
    order = np.argsort(np.r_[UNIFORM, NORMAL])
    np.testing.assert_array_equal(COSINES[BEAM_ROWS], BEAMS)
    main = regularize(BEAMS, np.concatenate((coarse, extra))[order], COSINES)
    np.savez_compressed(
        output,
        energy_keV=energy,
        edges_keV=EDGES,
        cosines=COSINES,
        beam_cosines=BEAMS,
        beam_histories=HISTORIES * (1 + np.isin(BEAMS, NORMAL)),
        confirm_cosines=CONFIRM,
        confirm_histories=3 * HISTORIES,
        confirm_area_m2=confirm[:, :, : len(EDGES) - 1],
        area_m2=main[:, :, : len(EDGES) - 1],
        ngu_area_m2=main[:, :, len(EDGES) - 1 :],
        check_keV=CHECK_LINES,
        check_cosines=MIDPOINTS,
        check_area_m2=check[:, :, : len(EDGES) - 1],
        histories=HISTORIES,
        first_seed=SEED,
        parameters=pars,
        full_partial_scales=scales,
    )


def read_matrix(path):
    with np.load(path, allow_pickle=False) as data:
        for name, expected in (
            ("cosines", COSINES),
            ("beam_cosines", BEAMS),
            ("beam_histories", HISTORIES * (1 + np.isin(BEAMS, NORMAL))),
            ("confirm_cosines", CONFIRM),
            ("confirm_histories", 3 * HISTORIES),
            ("edges_keV", EDGES),
            ("check_cosines", MIDPOINTS),
            ("check_keV", CHECK_LINES),
            ("histories", HISTORIES),
            ("first_seed", SEED),
        ):
            np.testing.assert_array_equal(data[name], expected)
        energy = data["energy_keV"]
        np.testing.assert_array_equal(energy, grid()[grid() <= 700])
        angular, ngu = data["area_m2"], data["ngu_area_m2"]
        check = data["check_area_m2"]
    for values, dims in (
        (angular, (len(COSINES), len(energy), len(EDGES) - 1)),
        (ngu, (len(COSINES), len(energy), 4)),
        (check, (len(MIDPOINTS), len(CHECK_LINES), len(EDGES) - 1)),
    ):
        if values.shape != dims or not np.isfinite(values).all() or values.min() < 0:
            raise ValueError("invalid angular response matrix")
    return energy, angular, ngu, check


def check_angles(path):
    energy, angular, _, check = read_matrix(path)
    with np.load(path) as f:
        fresh = f["confirm_area_m2"]
        if (
            fresh.shape != (len(CONFIRM), len(CHECK_LINES), len(EDGES) - 1)
            or not np.isfinite(fresh).all()
            or fresh.min() < 0
        ):
            raise ValueError("invalid fresh angular responses")
    for group, probes, reference in (("pilot", MIDPOINTS, check), ("fresh", CONFIRM, fresh)):
        for angles in (UNIFORM, BEAMS):
            source = angular[np.searchsorted(COSINES, angles)][
                :, np.searchsorted(energy, CHECK_LINES)
            ]
            interp = regularize(angles, source, probes)
            observed, predicted = reference.sum(-1), interp.sum(-1)
            if np.any(observed <= 0):
                raise ValueError("zero test response")
            discrepancy = 100 * np.abs(observed - predicted) / observed
            print(
                group,
                len(angles),
                "knots, integral MAPE, max and pulse bands L1 (%)",
                np.round(
                    [discrepancy.mean(), discrepancy.max(), normalized_l1(interp, reference)], 4
                ),
            )
    line = angular[BEAM_ROWS, np.searchsorted(energy, LINE)].sum(-1)
    print("Cs-137, array effective areas in m2", line.round(5))
    print("Angular ratios to front", (line / line[-1]).round(3))


ORIENTATIONS = ("uniform", "task", "east", "north", "up")
MOUNTS = {"up": [0, 0, 1], "east": [1, 0, 0]}
G4_SEEDS = 146_300_023 + 1009 * np.arange(len(SEEDS))[:, None] + np.array([0, 100_003])


def normalized_profile(profile):
    energy, area, _, _ = read_matrix(profile)
    # Apply one common reference area before discarding any low pulses.
    return energy, area * (AREA / area[-1, np.searchsorted(energy, LINE)].sum())


def live_profile(runtime, folder, mount, cut):
    """Paired count policies with the same parallel beam, threshold and electronics."""
    if mount not in ("uniform", *MOUNTS) or cut not in (100, 150):
        raise ValueError("unexpected live incidence comparison")
    energy, area = normalized_profile(HERE / "array_response.npz")
    data = dict(energy_keV=energy, edges_keV=EDGES)
    if mount in MOUNTS:
        data.update(area_m2=area, cosines=COSINES)
    else:
        data.update(area_m2=area[-1])
    folder.mkdir(parents=True, exist_ok=True)
    profile = folder / "parallel.npz"
    if profile.exists():
        with np.load(profile) as f:
            if set(f.files) != set(data):
                raise ValueError("wrong incidence table in work directory")
            for k, values in data.items():
                np.testing.assert_allclose(f[k], values, rtol=1e-12, atol=0)
    else:
        np.savez_compressed(profile, **data)
    base = runtime["detectors"]["gamma-counter"]
    counter = {
        "energy_bin_edges_keV": [cut, 200, 400, 600, 2000],
        "background_cps_per_bin": base["background_cps_per_bin"],
        "dead_time_s": base["dead_time_s"],
        "response_npz": profile.name,
    }
    if mount in MOUNTS:
        counter["front_local"] = MOUNTS[mount]
    return dict(runtime, detectors={**runtime["detectors"], "gamma-counter": counter})


def nominal_pair(path):
    """Only the roller-driven case. Use its own probe positions and air volume."""
    with np.load(path) as f:
        if "cargo" in f or "isotope" in f:
            raise ValueError("expected the Cs-137 benchmark fixture")
        i = f["key"].tolist().index(NOMINAL)
        fields = ("key", "xyz", "extra", "initial_pose", "pose", "final")
        data = {k: f[k][[i]] for k in fields}
    np.testing.assert_array_equal(data["extra"][0], np.zeros(4))
    return data, {p: [0] for p in PHASES}, [(p, 0) for p in PHASES]


def setup(profile, live=None):
    energy, area = normalized_profile(profile)
    xyz = (archive() if live is None else live)[0]["xyz"][0]
    # Two public task locations. Axes do not change after treatment.
    targets = np.where(xyz[:, :1] > 9, [14.39, 0.8, 1.15], [-4.6, 2.6, 0.02])
    axes = np.stack([targets - xyz, *(np.broadcast_to(a, xyz.shape) for a in np.eye(3))])
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    return energy, area, axes


def measure(inputs, path, workers, live=None):
    from radcounter.core.models.radiation import DetectorSpec

    energy, area, axes = inputs
    # One set of paths also scores a flat angular control using the front response.
    paired = np.concatenate([np.broadcast_to(area[-1], area.shape), area], axis=-1)
    bins = paired.shape[-1]
    detector = DetectorSpec("incidence", np.arange(bins + 1), energy, paired[-1], np.zeros(bins))
    values, states = score_responses(detector, workers, fronts=axes, angular_area=paired, live=live)
    control, directed = np.split(values, 2, axis=-1)
    # Different sight lines can trigger different direct aperture quadrature.
    # The angularly flat scattered score must remain invariant across axes.
    indirect = control[:, 1] - control[:, 0]
    np.testing.assert_allclose(
        indirect, np.broadcast_to(indirect[:, :, :1], indirect.shape), rtol=1e-10, atol=1e-12
    )
    rates = np.concatenate([control[:, :, :, :1], directed], axis=3)
    np.savez_compressed(
        path,
        rates=rates,
        paired_uniform=control,
        states=states,
        seeds=SEEDS,
        histories=32768,
        axes=axes,
        energy_keV=energy,
        area_m2=area[BEAM_ROWS],
        probes=(archive() if live is None else live)[0]["xyz"][0],
        labels=ORIENTATIONS,
        **(live[0] if live is not None else {}),
    )


def ray_scores(inputs, photons):
    """Deposit each recorded entry using its energy and actual last flight."""
    from scipy.interpolate import RegularGridInterpolator

    energy, area, axes = inputs
    lookup = RegularGridInterpolator((COSINES, energy), area, bounds_error=False, fill_value=0.0)
    index = photons[:, 0].astype(int)
    if np.any(photons[:, 1] > energy[-1]) or np.any(index != photons[:, 0]):
        raise ValueError("unexpected reference entry")
    result = np.zeros((2, len(ORIENTATIONS), 18, len(EDGES) - 1))
    for i in range(len(ORIENTATIONS)):
        cosines = (
            np.ones(len(photons))
            if i == 0
            else -np.sum(axes[i - 1, index] * photons[:, 2:5], axis=-1)
        )
        response = lookup(np.column_stack([np.clip(cosines, -1, 1), photons[:, 1]]))
        np.add.at(result[0, i], index, response * photons[:, 5:])
        np.add.at(result[1, i], index, response)
    return result


def independent(inputs, path, binary, fixture, workers, live=None):
    from concurrent.futures import ThreadPoolExecutor

    from live_reference import LIVE_AIR_BOX, check_export
    from robot_replay import WORLD

    data, groups, _ = archive() if live is None else live
    if live is None:
        data["initial_pose"] = np.tile([4.8, 2.8, 0, 1, 0, 0, 0], (len(data["key"]), 1))
    seeds = G4_SEEDS if live is None else G4_SEEDS + 74_000_000
    case = data["key"].tolist().index(NOMINAL)
    for phase in PHASES:
        check_export(
            data, groups[phase][case], phase, fixture,
            world=WORLD if live is None else LIVE_AIR_BOX,
        )

    def batch(task):
        b, p = task
        photons, totals = entry_batch(
            binary.resolve(), fixture, PHASES[p], seeds[b, p], EVENTS, rays=True
        )
        rates = ray_scores(inputs, photons) * (70e6 * YIELD / (EVENTS * np.pi * 0.038**2))
        print("Completed", b, PHASES[p], len(photons), "arrivals", flush=True)
        return rates, np.array(totals[0][-2:], float)

    with ThreadPoolExecutor(workers) as pool:
        rates, times = zip(*pool.map(batch, np.ndindex(G4_SEEDS.shape)), strict=True)
    energy, area, axes = inputs
    np.savez_compressed(
        path,
        rates=np.stack(rates).reshape(len(SEEDS), 2, *rates[0].shape).swapaxes(1, 2),
        seeds=seeds,
        histories=EVENTS,
        case=NOMINAL,
        times=np.stack(times).reshape(len(SEEDS), 2, 2),
        axes=axes,
        energy_keV=energy,
        area_m2=area[BEAM_ROWS],
        probes=data["xyz"][case],
        labels=ORIENTATIONS,
        **(data if live is not None else {}),
    )


def report(inputs, path, reference, live=None):
    data, ids, states = archive() if live is None else live
    seeds = G4_SEEDS if live is None else G4_SEEDS + 74_000_000
    case = data["key"].tolist().index(NOMINAL)
    rows = np.array([[states.index((phase, i)) for i in ids[phase]] for phase in PHASES])
    pairs = np.unique(rows, axis=1)
    energy, area, axes = inputs
    with np.load(path) as f:
        for name, value in (
            ("axes", axes),
            ("energy_keV", energy),
            ("probes", data["xyz"][case]),
            ("labels", ORIENTATIONS),
            ("seeds", seeds if reference else SEEDS),
            ("histories", EVENTS if reference else 32768),
            *(data.items() if live is not None else ()),
        ):
            np.testing.assert_array_equal(f[name], value)
        np.testing.assert_allclose(f["area_m2"], area[BEAM_ROWS], rtol=1e-12, atol=0)
        if reference:
            np.testing.assert_array_equal(f["case"], NOMINAL)
        else:
            np.testing.assert_array_equal(f["states"], [f"{p}-{i}" for p, i in states])
            controls = f["paired_uniform"]
        x = f["rates"]
    if (
        x.shape
        != (len(SEEDS), 2, 2 if reference else len(states), len(ORIENTATIONS), 18, len(EDGES) - 1)
        or not np.isfinite(x).all()
        or x.min() < 0
        or (x[:, 1] < x[:, 0] - 1e-12).any()
    ):
        raise ValueError("incomplete direction panel")
    raw = np.cumsum(x[..., ::-1], axis=-1)[..., ::-1]
    values = raw / (1 + 1e-6 * (2 + raw))
    initial, final = (0, 1) if reference else rows[:, case]
    change = (values[:, :, final] - values[:, :, initial]).mean(axis=-2)
    if reference:
        flat = np.broadcast_to(change[:, 1, :1], change[:, 1, 1:].shape)
    else:
        if (
            controls.shape != x[:, :, :, 1:].shape
            or not np.isfinite(controls).all()
            or controls.min() < 0
        ):
            raise ValueError("invalid paired direct-aperture controls")
        np.testing.assert_array_equal(controls[:, :, :, 0], x[:, :, :, 0])
        baseline = np.cumsum(controls[:, 1, ..., ::-1], axis=-1)[..., ::-1]
        baseline /= 1 + 1e-6 * (2 + baseline)
        flat = (baseline[:, final] - baseline[:, initial]).mean(axis=-2)
        print(
            "Max absolute change of nominal uniform contrast due to quadrature, cps",
            np.max(abs(flat - change[:, 1, :1])),
        )
    print(path.name, "nominal total change and MC half-width, cps at 70,100,150,200 keV")
    if not reference:
        delta = (values[:, 1, pairs[1]] - values[:, 1, pairs[0]]).mean(-2)
        avg = delta.mean(0)
    for j, orientation in enumerate(ORIENTATIONS):
        print(orientation, np.round(interval(change[:, 1, j, :4]), 4).tolist())
        if j:
            shift = change[:, 1, j] - flat[:, j - 1]
            print(" minus matched uniform, 100/150", np.round(interval(shift[:, 1:3]), 4).tolist())
        if not reference:
            print(
                " negative changes in", pairs.shape[1], "pairs",
                (avg[:, j, :4] < 0).sum(axis=0).tolist(),
                "range",
                np.round([avg[:, j, :4].min(0), avg[:, j, :4].max(0)], 4).tolist(),
            )
    return values[:, :, [initial, final]]


def ngu_test(profile, destination, workers):
    """Parallel-beam transfer to the same Norwegian case as field_transfer.py."""
    import field_transfer as field

    from radcounter.core.models.radiation import DetectorSpec
    from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

    energy, _, area, _ = read_matrix(profile)
    paired = np.concatenate([np.broadcast_to(area[-1], area.shape), area], axis=-1)
    detector = DetectorSpec("incidence-ABCP", np.arange(9), energy, paired[-1], np.zeros(8))
    rates = np.empty((len(field.SEEDS), len(field.DEPTH_CM), 2, 2, 4))
    for j, cm in enumerate(field.DEPTH_CM):
        scene, bounds, target = field.geometry(cm, "finite")
        for k, seed in enumerate(field.SEEDS):
            model = MultipleScatterModel(
                histories=field.HISTORIES,
                seed=int(seed),
                workers=workers,
                probe_radius_m=0.2,
                world_bounds_m=bounds,
                density_g_cm3=field.DENSITY,
            )
            result = model.kernel(
                scene,
                [[0, 0, 0]],
                [target],
                [LINE],
                [YIELD],
                detector,
                fronts_world=[-target],
                angular_area_m2_per_bin=paired,
            )
            rates[k, j] = np.asarray(result).reshape(2, 2, 4) * field.ACTIVITY_BQ
    np.savez_compressed(
        destination,
        rates=rates,
        seeds=field.SEEDS,
        depths=field.DEPTH_CM,
        histories=field.HISTORIES,
        area_m2=area[BEAM_ROWS],
        energy_keV=energy,
    )


def ngu_report(profile, path):
    import field_transfer as field

    energy, _, area, _ = read_matrix(profile)
    with np.load(path) as f:
        for name, expected in (
            ("seeds", field.SEEDS),
            ("depths", field.DEPTH_CM),
            ("histories", field.HISTORIES),
            ("energy_keV", energy),
            ("area_m2", area[BEAM_ROWS]),
        ):
            np.testing.assert_array_equal(f[name], expected)
        scores = f["rates"]
    if (
        scores.shape != (len(field.SEEDS), len(field.DEPTH_CM), 2, 2, 4)
        or not np.isfinite(scores).all()
        or scores.min() <= 0
    ):
        raise ValueError("invalid NGU incidence rates")
    for i, calculation in enumerate(("direct", "total")):
        for j, mount in enumerate(("parallel front", "directional")):
            x = scores.mean(0)[:, i, j]
            y = field.NET_CPS
            rel = x[1:] * y[0] / x[0]
            print(
                "NGU",
                calculation,
                mount,
                "L1, absolute / referenced (%)",
                np.round([normalized_l1(x, y), normalized_l1(rel, y[1:])], 3),
            )


def time_spectra(profile, files, output):
    """Time the current solver with a fixed pair and then with one probe moved."""
    import csv
    import time

    from line_sensitivity import ground_state
    from spectrometer import laboratory

    from radcounter.core.models.radiation import DetectorSpec
    from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

    grid, areas, _, _ = read_matrix(profile)
    spec = DetectorSpec("array", EDGES, grid, areas[-1], np.zeros(len(EDGES) - 1))
    scene = laboratory()
    fixed = np.array([[0, 0, 0], [0.15, 0, 0]])
    moved = fixed.copy()
    moved[1, 1] = 0.05
    with output.open("w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "source",
                "lines",
                "seed",
                "phase",
                "cpu_ms",
                "cached_columns",
                "launch_histories",
                "payload_bytes",
                "max_abs_per_bq",
            ]
        )
        for name in ("Ba133", "Eu152"):
            raw = np.asarray(ground_state(files, name)[0])
            energies, yields = raw[raw[:, 0] <= grid[-1]].T

            def sample(model, targets, weights, reps=1, *, energies=energies):
                start = time.process_time()
                for _ in range(reps):
                    result = model.kernel(
                        scene,
                        [[-1, 0, 0]],
                        targets,
                        energies,
                        weights,
                        spec,
                        fronts_world=[[-1, 0, 0], [-1, 0, 0]],
                        angular_area_m2_per_bin=areas,
                    )
                return np.asarray(result), 1000 * (time.process_time() - start) / reps

            for b in range(6):
                seed = 208000041 + 1009 * b

                def solver(cache, *, seed=seed):
                    return MultipleScatterModel(
                        histories=4096,
                        seed=seed,
                        workers=1,
                        cache_mib=cache,
                        world_bounds_m=((-6, -6, -5), (6, 6, 5)),
                    )

                cold, _ = sample(solver(0), fixed, yields)
                model = solver(96)
                phases = [
                    ("first", fixed, yields, 1, cold),
                    ("repeated", fixed, yields, 3, cold),
                    ("scaled", fixed, 0.5 * yields, 3, cold * 0.5),
                    ("translated", moved, yields, 1, None),
                ]
                for label, targets, weights, repeats, reference in phases:
                    prior = model.statistics
                    rates, cpu = sample(model, targets, weights, repeats)
                    current = model.statistics
                    if reference is None:
                        reference, _ = sample(solver(0), targets, weights)
                    np.testing.assert_array_equal(rates, reference)
                    writer.writerow(
                        [
                            name,
                            len(energies),
                            seed,
                            label,
                            cpu,
                            current["cached_probes"] - prior["cached_probes"],
                            current["histories"] - prior["histories"],
                            current["cached_bytes"],
                            abs(rates - reference).max(),
                        ]
                    )
                out.flush()
                print("Completed", name, seed, flush=True)


def live_comparison(folder, live, reference):
    """Keep realized outcomes separate when only the virtual instrument can be paired."""
    import json

    from live_summary import outcome

    matched = 0
    for cut in (100, 150):
        index = EDGES.tolist().index(cut)
        for mount in ("uniform", *MOUNTS):
            label = f"{mount}_{cut}"
            (record,) = json.loads((folder / f"{label}.json").read_text())
            if (
                record["case"] != NOMINAL or record["mode"] != "multiple_scatter"
                or record["pulse_cut_keV"] != cut or record["settings"]["incidence"] != mount
            ):
                raise ValueError(f"wrong run for {label}")
            if not record["success"]:
                print(label, "failed", record["error"])
                continue
            if not record["fixed_response_id"] or not all(w["pulses"] for w in record["windows"]):
                raise ValueError("missing steering data")
            if mount in MOUNTS:
                if not record["angular_samples"] or record["max_axis_residual"] > 1e-10:
                    raise ValueError("missing or inconsistent mobile front directions")
                print("Mobile turn from first pose, deg", round(record["mobile_turn_deg"], 4))
            observation = outcome(record)
            print(
                label, observation["actions"], "R0/R1/W0/W1, transfer MBq, mean change cps",
                [observation[v] for v in ("R0", "R1", "W0", "W1")],
                round(observation["transfer_MBq"], 5), round(observation["mean_change_cps"], 5),
            )
            fields = dict(record["actual_motion"], xyz=record["xyz_m"])
            differences = [
                k for k in ("xyz", "initial_pose", "pose", "extra", "final")
                if not np.array_equal(live[0][k][0], fields[k])
            ]
            if differences:
                print("Different physical endpoints", differences)
                continue
            rates = reference[:, 1, :, ORIENTATIONS.index(mount), :, index]
            matched += 1
            delta = (rates[:, 1] - rates[:, 0]).mean(1)
            online = np.asarray(record["source_cps"])[[0, -1]]
            print(
                "Matched fixed virtual stations. L (%) vs Geant4",
                round(normalized_l1(online, rates.mean(0)), 3),
                "Geant4 delta", np.round(interval(delta), 5).tolist(),
            )
    print("Matched nominal virtual station comparisons", matched, "of", 2 * (len(MOUNTS) + 1))
    if not matched:
        raise ValueError("none of the controller endpoints match the nominal reference")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    parser.add_argument("--time-spectra", type=Path, help="path to LiveChart CSV files")
    parser.add_argument("--crystals", type=Path)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--ngu", action="store_true")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--live-states", type=Path, help="use the new nominal feedback endpoints")
    parser.add_argument("--controllers", type=Path, help="realized uniform, up and forward trials")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.controllers and (not args.live_states or args.native or args.reference):
        parser.error("compare completed controllers with a --live-states reference")
    if args.reference and not args.fixture:
        parser.error("the reference requires the nominal --fixture directory")
    profile = args.directory / "array_response.npz"
    if args.time_spectra:
        time_spectra(profile, args.time_spectra, args.directory / "spectrum_motion.csv")
        return
    if args.crystals:
        calculate(args.crystals, profile)
    check_angles(profile)
    if args.crystals and not (args.native or args.ngu or args.reference):
        return
    live = nominal_pair(args.live_states) if args.live_states else None
    inputs = setup(profile, live)
    prefix = "live_" if live is not None else ""
    native = args.directory / (prefix + "incidence_solver.npz")
    reference = args.directory / (prefix + "geant4_incidence.npz")
    field = args.directory / "field_incidence.npz"
    if args.ngu:
        ngu_test(profile, field, args.workers)
        ngu_report(profile, field)
    if args.native:
        measure(inputs, native, args.workers, live)
        report(inputs, native, False, live)
    if args.reference:
        independent(inputs, reference, args.reference, args.fixture, args.workers, live)
        report(inputs, reference, True, live)
    if not (args.native or args.reference or args.ngu):
        if live is None:
            ngu_report(profile, field)
        a = report(inputs, native, False, live)
        b = report(inputs, reference, True, live)
        if args.controllers:
            live_comparison(args.controllers, live, b)
        for j, label in enumerate(ORIENTATIONS):
            print(
                label,
                "36 rates L1 (%) for 70,100,150,200",
                [
                    round(
                        normalized_l1(a[:, 1, :, j, :, i].mean(0), b[:, 1, :, j, :, i].mean(0)), 3
                    )
                    for i in range(4)
                ],
            )


if __name__ == "__main__":
    main()
