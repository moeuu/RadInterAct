"""Transfer the *shape* of the fitted pulse-height response to the four rooms.

Hold the 661.657 keV area at 75 mm² above 70 keV. Assume the on-axis shape
at every direction, and apply the robot counter electronics after thresholding.
This tests response sensitivity. It is not a calibration of the robot hardware.
"""

import argparse
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from cohort_comparison import PHASES, archive
from robot_replay import WORLD, endpoint_scenes
from scatter_summary import BATCHES, HERE, NOMINAL, SEEDS, R, W, interval, normalized_l1
from scipy.stats import skellam, t

# Threshold applies to pulse height, not incident energy. The upper cut is fixed.
EDGES = np.array([70, 100, 150, 200, 300, 400, 500, 600, 2000])
LINE, YIELD, AREA = 661.657, 0.851, 7.5e-5
EVENTS = 20_000_000
REFERENCE_SEEDS = 42_000_023 + np.arange(BATCHES)[:, None] * 1009 + np.array([0, 100_003])
# The initial six-batch 150 keV interval included zero. Test both sides
# of the proposed crossing with a fixed, independent sample. Keep this
# experiment separate from the pilot and its eight exploratory cuts.
CONFIRM_CUTS = (100, 150)
CONFIRM_SEEDS = 82_000_043 + 1009 * np.arange(16)[:, None] + np.array([0, 100_003])
CONFIRM_EVENTS = 60_000_000
DEFAULT_RESPONSE = HERE / "rll_response.npz"


def pulse_areas(edges=EDGES, *, profile=DEFAULT_RESPONSE):
    """Group calibrated channels before interpolation and apply a common area scale."""
    from radcounter.core.models.radiation import DetectorSpec

    if edges[0] != 70 or edges[-1] != 2000:
        raise ValueError("normalization requires the full 70–2,000 keV pulse range")
    response = DetectorSpec.from_response_npz("laboratory", profile, energy_bin_edges_keV=edges)
    energy = response.response_energy_keV
    areas = response.effective_area_m2_per_bin
    norm = np.interp(LINE, energy, areas.sum(1))
    if not energy[0] <= LINE <= energy[-1] or not np.isfinite(norm) or norm <= 0:
        raise ValueError("missing 661.657 keV calibration area")
    scale = AREA / norm
    return energy, scale * areas


def response_fields(profile, pulse):
    """Store the actual binned response so a resumed run can compare its inputs."""
    return dict(response_file=Path(profile).name, pulse_energy_keV=pulse[0], pulse_area_m2=pulse[1])


def check_response(saved, expected):
    """Summing many pulse channels can round differently on two processors."""
    energy, area = expected
    np.testing.assert_array_equal(saved["pulse_energy_keV"], energy)
    np.testing.assert_allclose(
        saved["pulse_area_m2"],
        area,
        rtol=1e-12,
        atol=0,
        equal_nan=False,
        err_msg="different pulse responses",
    )


def live_detector(counter, threshold, *, profile=DEFAULT_RESPONSE):
    """Only the lower pulse cut changes. Keep the four-bin electronics and background."""
    edges = np.array([70, threshold, *counter["energy_bin_edges_keV"][1:]])
    energy, areas = pulse_areas(edges, profile=profile)
    # Drop the rejected pulses after normalizing. Scaling the surviving area
    # back up to 75 mm² separately at each cut would change the experiment.
    return dict(
        counter,
        energy_bin_edges_keV=edges[1:].tolist(),
        response_energy_keV=energy.tolist(),
        effective_area_m2_per_bin=areas[:, 1:].tolist(),
    )


COUNTER_FIELDS = (
    "energy_bin_edges_keV",
    "response_energy_keV",
    "effective_area_m2_per_bin",
    "background_cps_per_bin",
    "dead_time_s",
)


def check_counter(observed, expected):
    """Match the actual live electronics, channels and pulse shape to the replay."""
    for name in COUNTER_FIELDS:
        a, b = np.asarray(observed[name]), np.asarray(expected[name])
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"invalid counter data for {name}")
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=0, err_msg=f"different counter {name}")


def cobalt_spectrum():
    """Emission lines used for both the physical run and the subsequent reference."""
    from spectrometer import LINES

    return {
        "isotope_id": "Co-60",
        "lines": [{"energy_keV": energy, "yield_per_decay": y} for energy, y in LINES["Co60"]],
    }


def trial_runtime(runtime, threshold, *, spectrum=None, profile=DEFAULT_RESPONSE):
    updated = dict(runtime, detectors=dict(runtime["detectors"]))
    updated["detectors"]["gamma-counter"] = live_detector(
        runtime["detectors"]["gamma-counter"], threshold, profile=profile
    )
    if spectrum is not None:
        updated["isotopes"] = {spectrum["isotope_id"]: {"lines": spectrum["lines"]}}
    return updated


def score_responses(detector, workers, *, fronts=None, angular_area=None, live=None):
    """Score all requested pulse groups on the same histories and endpoints."""
    from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

    data, ids, states = archive() if live is None else live
    receivers = data["xyz"][0]
    options = {}
    if fronts is not None:
        if fronts.ndim != 3 or fronts.shape[1:] != receivers.shape:
            raise ValueError("expected station axes for each orientation study")
        receivers = np.tile(receivers, (len(fronts), 1))
        options = dict(fronts_world=fronts.reshape(-1, 3), angular_area_m2_per_bin=angular_area)
    elif angular_area is not None:
        raise ValueError("directions are missing")
    rates = np.full((BATCHES, 2, len(states), len(receivers), detector.energy_bin_count), np.nan)
    for k, seed in enumerate(SEEDS):
        model = MultipleScatterModel(
            histories=32768, workers=workers, seed=seed,
            world_bounds_m=WORLD if live is None else None,
        )
        with tempfile.TemporaryDirectory() as tmp:
            for j, post, sim in endpoint_scenes(data, model, Path(tmp)):
                phase = PHASES[post]
                if j != ids[phase][j]:
                    continue
                np.testing.assert_array_equal(data["xyz"][0], data["xyz"][j])
                value = np.zeros((2, len(receivers), detector.energy_bin_count))
                for source in sim.sources:
                    if source.isotope_id != "Cs-137":
                        raise ValueError("expected the Cs fixture")
                    component = model.kernel(
                        sim.transport,
                        source.positions_m,
                        receivers,
                        [LINE],
                        [YIELD],
                        detector,
                        **options,
                    )
                    value += np.einsum("s,tsdb->tdb", source.activity_bq, component)
                rates[k, :, states.index((phase, j))] = value
        print("Pulse responses, completed stream", seed, flush=True)
    if not np.isfinite(rates).all() or rates.min() < 0:
        raise ValueError("incomplete RadInterAct panel")
    if fronts is not None:
        rates = rates.reshape(*rates.shape[:3], len(fronts), 18, detector.energy_bin_count)
    return rates, [f"{p}-{j}" for p, j in states]


def native(destination, workers, *, profile=DEFAULT_RESPONSE):
    from radcounter.core.models.radiation import DetectorSpec

    response = pulse_areas(profile=profile)
    detector = DetectorSpec("pulse", EDGES, *response, np.zeros(len(EDGES) - 1))
    rates, labels = score_responses(detector, workers)
    np.savez_compressed(
        destination,
        rates=rates,
        seeds=SEEDS,
        edges=EDGES,
        states=labels,
        histories=32768,
        **response_fields(profile, response),
    )


def entry_batch(binary, fixture, phase, seed, events, energy=LINE, *, rays=False):
    cmd = [
        str(binary),
        phase,
        "open",
        str(seed),
        str(events),
        str(fixture / f"{phase}.tsv"),
        str(fixture / f"{phase}.txt"),
        "0.01",
        "--rays" if rays else "--entries",
    ]
    if energy != LINE:
        cmd.append(str(energy))
    out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if out.returncode or "G4Exception" in out.stdout or "overlap is detected" in out.stdout:
        raise RuntimeError(out.stdout[-1600:])
    lines = out.stdout.splitlines()
    if energy != LINE:
        reported = [float(line.split(",")[1]) for line in lines if line.startswith("LINE,")]
        if reported != [energy]:
            raise ValueError("unexpected emitted energy")
    data = np.asarray(
        [line.split(",")[1:] for line in lines if line.startswith("ENTRY,")], dtype=float
    ).reshape(-1, 6 if rays else 2)
    if rays:
        np.testing.assert_allclose(np.linalg.norm(data[:, 2:5], axis=1), 1.0, atol=1e-12, rtol=0)
        if not np.isin(data[:, 5], (0, 1)).all():
            raise ValueError("invalid photon origin flag")
    totals = [line.split(",") for line in lines if line.startswith("SPECTRUM,")]
    if len(totals) != 18 or not np.isfinite(data).all():
        raise ValueError("missing Geant4 scores")
    for j, row in enumerate(totals):
        e = data[data[:, 0] == j, 1]
        if row[1:7] != ["1121", "open", phase, str(seed), str(events), str(j)] or len(e) != sum(
            map(int, row[9:13])
        ):
            raise ValueError("reference spectrum mismatch")
        if rays and data[data[:, 0] == j, 5].sum() != int(row[7]):
            raise ValueError("reference uncollided-entry mismatch")
    return data, totals


def pulse_scores(data, totals, events, activity, energy=LINE, photon_yield=YIELD, *, response=None):
    grid, area = pulse_areas() if response is None else response
    result = np.zeros((2, 18, len(EDGES) - 1))
    for j, row in enumerate(totals):
        e = data[data[:, 0] == j, 1]
        for i, response in enumerate(area.T):
            result[0, j, i] = int(row[7]) * np.interp(energy, grid, response)
            result[1, j, i] = np.interp(e, grid, response, left=0).sum()
    return result * (activity * photon_yield / (events * np.pi * 0.038**2))


def entries(
    binary,
    fixture,
    phase,
    seed,
    events,
    activity,
    *,
    count_arrivals=False,
    response=None,
    source_lines=None,
    pulse_cut_keV=None,
):
    np.testing.assert_allclose(np.loadtxt(fixture / f"{phase}.tsv")[:, 3].sum(), activity)
    if source_lines is not None:
        # One independent run per line. The pulse bins contain expectations
        # per emitted photon, multiplied by the respective yields per decay.
        # Combine lines before applying a common live fraction.
        start = EDGES[:-1].tolist().index(pulse_cut_keV)
        pulse = np.zeros((2, 18, len(EDGES) - 1))
        times = np.zeros(2)
        arrivals = np.zeros(18, dtype=np.int64)
        for line_seed, (energy, y) in zip(seed, source_lines, strict=True):
            data, totals = entry_batch(binary, fixture, phase, line_seed, events, energy)
            print("Geant4", phase, line_seed, energy, len(data), "entries", flush=True)
            pulse += pulse_scores(data, totals, events, activity, energy, y, response=response)
            times += np.asarray(totals[0][-2:], float)
            arrivals += np.bincount(data[:, 0].astype(int), minlength=18)
        result = (pulse[..., start:].sum(-1), pulse, times)
        return (*result, arrivals) if count_arrivals else result
    data, totals = entry_batch(binary, fixture, phase, seed, events)
    print("Geant4", phase, seed, len(data), "entries", flush=True)
    # The same entering photons score the synthetic instrument and the
    # calibrated pulse shape. The two scores are statistically dependent.
    raw = np.array([[int(r[7]), float(r[13]) + float(r[14])] for r in totals]).T
    raw *= activity * YIELD * AREA / (events * np.pi * 0.038**2)
    pulse = pulse_scores(data, totals, events, activity, response=response)
    result = (raw, pulse, np.array([float(x) for x in totals[0][-2:]]))
    if count_arrivals:
        return *result, np.bincount(data[:, 0].astype(int), minlength=18)
    return result


def geant4(binary, fixture, destination, workers, confirm=False, *, profile=DEFAULT_RESPONSE):
    response = pulse_areas(profile=profile)
    runs, events = (CONFIRM_SEEDS, CONFIRM_EVENTS) if confirm else (REFERENCE_SEEDS, EVENTS)
    with ThreadPoolExecutor(workers) as pool:
        tasks = [
            pool.submit(
                entries, binary.resolve(), fixture, phase, seeds[j], events, 70e6, response=response
            )
            for seeds in runs
            for j, phase in enumerate(PHASES)
        ]
        synthetic, pulse, times = zip(*(task.result() for task in tasks), strict=True)
    scores = np.stack(pulse).reshape(len(runs), 2, 2, 18, len(EDGES) - 1).swapaxes(1, 2)
    np.savez_compressed(
        destination,
        rates=scores,
        edges=EDGES,
        synthetic=np.stack(synthetic).reshape(len(runs), 2, 2, 18).swapaxes(1, 2),
        times=np.asarray(times).reshape(len(runs), 2, 2),
        seeds=runs,
        histories=events,
        case=NOMINAL,
        **response_fields(profile, response),
    )


def cumulative(path, seeds, histories, states=None):
    with np.load(path, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["edges"], EDGES)
        np.testing.assert_array_equal(f["seeds"], seeds)
        np.testing.assert_array_equal(f["histories"], histories)
        if states is None:
            np.testing.assert_array_equal(f["case"], NOMINAL)
        else:
            np.testing.assert_array_equal(f["states"], [f"{p}-{j}" for p, j in states])
        rates = f["rates"]
    shape = (len(seeds), 2, 2 if states is None else len(states), 18, len(EDGES) - 1)
    if rates.shape != shape or not np.isfinite(rates).all() or rates.min() < 0:
        raise ValueError("invalid pulse rates")
    u = np.cumsum(rates[..., ::-1], axis=-1)[..., ::-1]
    return u / (1 + 1e-6 * (u + 2))


def count_signs(pair, seconds=20):
    """Strict decrease, equality and increase in the total of virtual counters.

    Hold source rates fixed, restore the background with the same live
    fraction as the source, and integrate each position for the same time.
    The paired counts are independent under the acquisition model.
    """
    rates = np.asarray(pair)
    if (
        rates.ndim != 2
        or len(rates) != 2
        or rates.shape[1] == 0
        or seconds <= 0
        or not np.isfinite(seconds)
        or rates.min() < 0
        or not np.isfinite(rates).all()
    ):
        raise ValueError("expected two nonnegative rate vectors and positive exposure")
    before, after = seconds * ((rates + 2) / (1 + 2e-6)).sum(axis=1)
    return np.array(
        [
            skellam.cdf(-1, after, before),
            skellam.pmf(0, after, before),
            skellam.cdf(-1, before, after),
        ]
    )


def confirm_crossing(folder):
    path = folder / "geant4_threshold.npz"
    values = cumulative(path, CONFIRM_SEEDS, CONFIRM_EVENTS)
    count = len(CONFIRM_SEEDS)
    # Two preselected contrasts. Preserve the joint nominal 95% coverage
    # without assuming independence of thresholds scored on the same hits.
    critical = t.ppf(1 - 0.05 / (2 * len(CONFIRM_CUTS)), count - 1)
    print("Independent Geant4 confirmation, simultaneous 95% intervals, cps")
    changes = []
    for cut in CONFIRM_CUTS:
        (q,) = np.flatnonzero(EDGES[:-1] == cut)
        d = (values[:, 1, 1, :, q] - values[:, 1, 0, :, q]).mean(1)
        half = critical * d.std(ddof=1) / np.sqrt(count)
        changes.append(d)
        print(cut, np.round([d.mean(), half, d.mean() - half, d.mean() + half], 6))
        print(
            "Independent 20 s per position, predicted P(decrease, tie, increase)",
            count_signs(values[:, 1, :, :, q].mean(0)).round(6),
        )
    shift, half = interval(changes[1] - changes[0], batches=count)
    print(
        "Descriptive paired shift 150 minus 100 keV and pointwise half width, cps",
        np.round([shift, half], 6),
    )
    with np.load(path, allow_pickle=False) as runs:
        raw = runs["synthetic"]
    reference = (raw / (1 + 1e-6 * (2 + raw))).mean(0)
    with np.load(folder / "cohort_solver.npz", allow_pickle=False) as model:
        selected = model["state_indices"] == 0
        np.testing.assert_array_equal(model["phases"][selected], PHASES)
        pred = model["rates"][:, :, selected].mean(0)
    for j, name in enumerate(("uncollided", "all")):
        x, y = pred[j], reference[j]
        print(
            "Synthetic, L1 rates / changes (%)",
            name,
            normalized_l1(x, y),
            normalized_l1(x[1] - x[0], y[1] - y[0]),
        )


def summarize(folder):
    data, ids, states = archive()
    (case,) = np.flatnonzero(data["key"] == NOMINAL)
    # The nominal open-loop and feedback trials share both physical
    # states. The exporter uses their first occurrence (index 00).
    if any(ids[phase][case] != 0 for phase in PHASES):
        raise ValueError("reference fixture 00 does not represent the nominal feedback pair")
    model = cumulative(folder / "pulse_solver.npz", SEEDS, 32768, states)
    reference = cumulative(folder / "geant4_pulse.npz", REFERENCE_SEEDS, EVENTS)
    i, j = [np.array([states.index((phase, k)) for k in ids[phase]]) for phase in PHASES]
    panel = model[:, :, [i[case], j[case]]]
    with np.load(folder / "cohort_solver.npz", allow_pickle=False) as f:
        np.testing.assert_allclose(model[:, 0, :, :, 0], f["rates"][:, 0], rtol=1e-9, atol=1e-10)
    delta = (model[:, 1, j] - model[:, 1, i]).mean(axis=(0, 2))
    print(
        "Pulse height keV, model all cases min/max, nominal model and reference Δ cps ±95% MC, L1%"
    )
    for k, e in enumerate(EDGES[:-1]):
        row = [delta[:, k].min(), delta[:, k].max()]
        for values in (panel, reference):
            change = values[:, 1, 1, :, k] - values[:, 1, 0, :, k]
            row.extend(interval(change.mean(-1)))
        row.append(normalized_l1(panel[:, 1, ..., k].mean(0), reference[:, 1, ..., k].mean(0)))
        print(e, np.round(row, 4))
    for name, values in (("model", panel), ("Geant4", reference)):
        change = values[:, :, 1, :, 0] - values[:, :, 0, :, 0]
        print(
            name,
            "70 keV, direct change, all R and W changes",
            np.round(
                [
                    interval(change[:, 0].mean(-1)),
                    interval(change[:, 1, R]),
                    interval(change[:, 1, W]),
                ],
                4,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    parser.add_argument("--response", type=Path, help="default is rll_response.npz in --directory")
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--confirm", action="store_true", help="independent 100/150 keV contrasts")
    parser.add_argument("--fixture", type=Path, help="nominal four-room export")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    profile = args.response or args.directory / "rll_response.npz"
    if args.confirm and args.native:
        parser.error("the confirmation uses new Geant4 draws only")
    if args.native:
        native(args.directory / "pulse_solver.npz", args.workers, profile=profile)
    if args.reference:
        if not args.fixture:
            parser.error("--reference requires the nominal fixture")
        file = "geant4_threshold.npz" if args.confirm else "geant4_pulse.npz"
        geant4(
            args.reference,
            args.fixture,
            args.directory / file,
            args.workers,
            args.confirm,
            profile=profile,
        )
    if not args.native and not args.reference:
        if args.confirm:
            confirm_crossing(args.directory)
        else:
            summarize(args.directory)
