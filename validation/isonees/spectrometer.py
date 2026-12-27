"""Fit the Swiss RLL reference instrument, separately from the robot counter.

Gross and background data are live-time corrected in Breitenmoser (ETH 2022),
doi:10.3929/ethz-b-000528920. The study in doi:10.5194/adgeo-57-89-2022
provides the 1 m geometry, activities and standard uncertainties in Table A1.
Line energies (keV) and absolute emission probabilities per decay are from
IAEA, Update of X Ray and Gamma Ray Decay Data Standards (2007), vol. 1,
Table 3. Only listed gamma lines of 50 keV or more are used.
"""

import argparse
import csv
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
ACTIVITY = {
    "Co57": (111000, 2000),
    "Ba133": (215000, 3000),
    "Co60": (308000, 5000),
    "Cd109": (74000, 2000),
    "Cs137": (227000, 3000),
    "Eu152": (19700, 300),
    "Y88": (680000, 10000),
}
FIT = ("Co57", "Ba133", "Co60")
LINES = {
    "Co57": [(122.06065, 0.8551), (136.47356, 0.1071)],
    "Ba133": [
        (53.1622, 0.0214),
        (79.6142, 0.0265),
        (80.9979, 0.329),
        (276.3989, 0.0716),
        (302.8508, 0.1834),
        (356.0129, 0.6205),
        (383.8485, 0.0894),
    ],
    "Co60": [(1173.228, 0.9985), (1332.492, 0.999826)],
    "Cd109": [(88.0336, 0.03626)],
    "Cs137": [(661.657, 0.8499)],
    "Eu152": [
        (121.7817, 0.2841),
        (244.6974, 0.0755),
        (344.2785, 0.2658),
        (411.1165, 0.02237),
        (443.965, 0.03125),
        (778.9045, 0.1296),
        (867.38, 0.04241),
        (964.072, 0.1462),
        (1085.837, 0.1013),
        (1089.737, 0.01731),
        (1112.076, 0.134),
        (1212.948, 0.01415),
        (1299.142, 0.01632),
        (1408.013, 0.2085),
    ],
    "Y88": [(898.036, 0.9390), (1836.052, 0.9938)],
}
HISTORIES = 200_000
SEED = 35_000_011
DEPOSIT_BINS = 3051
# Regions defined in keV before fitting. Peaks within overlapping windows
# contribute together, including continuum counts in each listed window.
WINDOWS = {
    "Co57": [(100, 160)],
    "Ba133": [(70, 100), (260, 410)],
    "Co60": [(1080, 1250), (1250, 1430)],
    "Cd109": [(70, 105)],
    "Cs137": [(600, 725)],
    "Eu152": [
        (105, 145),
        (220, 265),
        (315, 375),
        (720, 833),
        (900, 1010),
        (1030, 1168),
        (1330, 1485),
    ],
    "Y88": [(810, 980), (1700, 1970)],
}


def grid():
    lines = [e for spec in LINES.values() for e, _ in spec]
    # Incident photons above 2 MeV can still give accepted partial deposits.
    # Include the higher Co-60 and Y-88 gamma lines in the sensitivity check.
    return np.unique(
        np.r_[
            5,
            10,
            20:201:5,
            210:601:10,
            620:1401:20,
            1450:3001:50,
            511,
            lines,
            2158.57,
            2505.692,
            2734.0,
        ]
    )


def crystal_table(binary, destination, *, single=False):
    """Generate the response in vacuum on the simulation host, without measured files."""
    first_seed = 127_000_003 if single else SEED
    energies = grid()
    cmd = [str(binary.resolve()), str(HISTORIES), str(first_seed)]
    tag = "CRYSTAL,"
    if single:
        # This additional detector is used only for the 661.657 keV field study.
        cmd.append("--single-parallel")
        tag = "MODULE,"
        energies = energies[energies <= 700]
    spectra = deposition_samples(cmd, energies, first_seed, HISTORIES, tag)
    np.savez_compressed(
        destination,
        energy_keV=energies,
        deposition_area_m2=spectra,
        histories=HISTORIES,
        first_seed=first_seed,
        single_parallel=single,
    )


def deposition_samples(cmd, energies, first_seed, histories, tag, *, cosine=None):
    """Collect and align independent monoenergetic runs from crystal_response.cpp."""
    run = subprocess.run(
        cmd,
        input="\n".join(map(str, energies)) + "\n",
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if run.returncode or "G4Exception" in run.stdout or "overlap is detected" in run.stdout:
        raise RuntimeError(run.stdout[-2100:])
    data = np.asarray(
        [
            np.fromstring(s[len(tag) :], sep=",")
            for s in run.stdout.splitlines()
            if s.startswith(tag)
        ]
    )
    if data.ndim != 2 or len(data) != len(energies):
        raise ValueError("missing Geant4 crystal records")
    np.testing.assert_array_equal(data[:, 0], 1121)
    np.testing.assert_array_equal(data[:, 1], energies)
    np.testing.assert_array_equal(data[:, 2], first_seed + np.arange(len(energies)))
    np.testing.assert_array_equal(data[:, 3], histories)
    if cosine is not None:
        np.testing.assert_allclose(data[:, 4], cosine, rtol=1e-11, atol=1e-14)
    spectra = data[:, 5:] if cosine is not None else data[:, 4:]
    if (
        spectra.shape != (len(energies), DEPOSIT_BINS)
        or not np.isfinite(spectra).all()
        or spectra.min() < 0
    ):
        raise ValueError("invalid crystal spectra")
    return spectra


def laboratory():
    """Idealized room at the dimensions reported in Fig. 1 of the 2022 study."""
    import trimesh

    from radcounter.core.radiation.embree_native import (
        EmbreeTransportBackend,
        RadiationTriangleMesh,
    )
    from radcounter.core.radiation.multiple_scatter import photon_materials

    room = np.array([5.3, 4.5, 3.0])
    walls = []
    for axis in range(3):
        thickness = 0.2
        size = room.copy()
        size[:axis] += 2 * thickness
        size[axis] = thickness
        for side in (-1, 1):
            block = trimesh.creation.box(extents=size)
            block.apply_translation(np.eye(3)[axis] * side * (room[axis] + thickness) / 2)
            walls.append(RadiationTriangleMesh(block.vertices, block.faces, "concrete"))
    scene = EmbreeTransportBackend()
    scene.build_scene(walls, photon_materials())
    return scene


def source_rates(
    scene, detector, seed, nuclides, histories=65536, *, lines=LINES, local_bremsstrahlung=False
):
    """Use published source activities. The receiver is at the box front."""
    from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

    model = MultipleScatterModel(
        histories=histories,
        workers=1,
        seed=seed,
        world_bounds_m=((-6, -6, -5), (6, 6, 5)),
        local_bremsstrahlung=local_bremsstrahlung,
    )
    for name in nuclides:
        energies, yields = np.asarray(lines[name]).T
        primary, total = model.kernel(scene, [[-1, 0, 0]], [[0, 0, 0]], energies, yields, detector)
        yield ACTIVITY[name][0] * np.stack((primary[0, 0], total[0, 0]))


def fluence(destination):
    """Tabulate interpolation weights at the exact detector response grid."""
    from radcounter.core.models.radiation import DetectorSpec

    knots = grid()
    size = len(knots)
    collector = DetectorSpec("fluence", np.arange(size + 1), knots, np.eye(size), np.zeros(size))
    scene = laboratory()
    seeds = [36_000_013 + 1009 * b for b in range(6)]
    rates = []
    for seed in seeds:
        rates.append(list(source_rates(scene, collector, seed, ACTIVITY)))
        print("Completed incident spectra", seed, flush=True)
    np.savez_compressed(
        destination,
        rates=rates,
        seeds=seeds,
        nuclides=list(ACTIVITY),
        energy_keV=knots,
        histories=65536,
    )


def read_spectra(archive, labels):
    """Read separate gross and background sums of the four crystals, in live-time cps."""
    result = []
    with ZipFile(archive) as z:
        for name in labels:
            pair = []
            for measurement in ("gr", "bg"):
                with z.open(f"RLL_data_{name}_{measurement}.csv") as f:
                    values = np.loadtxt(f, delimiter=";", skiprows=1)
                if values.shape != (1024, 6) or not np.isfinite(values).all():
                    raise ValueError("missing channels or crystal data")
                np.testing.assert_array_equal(values[:, 0], np.arange(1024))
                np.testing.assert_allclose(values[:, 1], values[:, 2:].sum(axis=1), atol=1e-8)
                pair.append(values[:, 1])
            result.append(pair)
    return np.asarray(result).transpose(1, 0, 2)


def net_spectra(archive, labels):
    """Subtract the paired background without clipping negative net bins."""
    gross, background = read_spectra(archive, labels)
    return gross - background


def resolution(parameters, channels=None):
    """Probability of each pulse-height channel conditional on deposited keV."""
    from scipy.special import ndtr

    slope, offset, fwhm662, exponent, scale = parameters
    energy = np.arange(DEPOSIT_BINS)
    mean = offset + energy * slope
    sd = fwhm662 * (np.maximum(energy, 1) / 661.657) ** exponent * slope / 2.354820045
    bins = np.arange(1024) if channels is None else channels
    offset_grid = bins[None, :] - mean[:, None]
    return scale * (
        ndtr((offset_grid + 0.5) / sd[:, None]) - ndtr((offset_grid - 0.5) / sd[:, None])
    )


def fit(raw, incident, deposition, training=FIT):
    """Fit one gain, offset, resolution law and area scale on the training isotopes."""
    from scipy.optimize import least_squares

    measured = net_spectra(raw, training)
    deposits = np.array([incident[list(ACTIVITY).index(label)] @ deposition for label in training])
    # Freeze the selected channels at the nominal 3 keV/channel scale before fitting.
    # Equal relative squared error over the peak regions of each training source.
    nominal = 3 * np.arange(1024)
    use = np.array(
        [
            np.logical_or.reduce([(nominal >= lo) & (nominal < hi) for lo, hi in WINDOWS[name]])
            for name in training
        ]
    )
    channels = np.flatnonzero(use.any(axis=0))
    target, mask = measured[:, channels], use[:, channels]
    norm = np.linalg.norm(target * mask, axis=1, keepdims=True)

    def residual(p):
        return ((deposits @ resolution(p, channels) - target) / norm)[mask]

    result = least_squares(
        residual,
        [1 / 3, 0.0, 48.0, 0.6, 1.0],
        bounds=([0.30, -5.0, 20.0, 0.25, 0.5], [0.37, 5.0, 90.0, 0.95, 1.5]),
        x_scale="jac",
    )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(result.message)
    return result.x


def deposition_scales(raw, incident, deposition, smear, centers, training=FIT):
    """Fit full/partial deposition efficiencies to only the training sources.

    A single scale estimated on peaks can miss the continuum. Give the
    combined peak area and the integral of each source equal relative weight.
    Separate the two populations before Gaussian energy resolution is applied.
    """
    from scipy.optimize import nnls

    whole = np.abs(grid()[:, None] - np.arange(deposition.shape[1])) <= 1
    components = np.stack(((deposition * whole) @ smear, (deposition * ~whole) @ smear))
    measurements = net_spectra(raw, training)
    selected = [list(ACTIVITY).index(label) for label in training]
    spectra = incident[selected] @ components
    total = (centers >= 70) & (centers < 2000)
    design = []
    for j, name in enumerate(training):
        peak = np.logical_or.reduce([(centers >= lo) & (centers < hi) for lo, hi in WINDOWS[name]])
        for band in (peak, total):
            counts = measurements[j, band].sum()
            design.append(spectra[:, j][:, band].sum(axis=1) / counts)
    if np.linalg.matrix_rank(design) != 2:
        raise ValueError("calibration cannot distinguish full and partial energy deposits")
    # Nested one-parameter comparator, trained on exactly the same six
    # relative peak-area and net-rate residuals as the two-scale model.
    design = np.asarray(design)
    scales, _ = nnls(design, np.ones(len(design)))
    common, _ = nnls(design.sum(axis=1, keepdims=True), np.ones(len(design)))
    if np.any(scales <= 0):
        raise ValueError("empty deposition channel")
    matrix = np.einsum("i,iek->ek", scales, components)
    matrix[:, ~total] = 0
    return matrix, scales, common.item()


def response_profile(path):
    """Return the on-axis, live-time-corrected 70–2000 keV profile."""
    from radcounter.core.models.radiation import DetectorSpec

    return DetectorSpec.from_response_npz("rll-laboratory-axial", path)


def inputs(crystal_file, fluence_file):
    """Load the simulated crystal depositions and the incident photon rates."""
    with (
        np.load(fluence_file, allow_pickle=False) as f,
        np.load(crystal_file, allow_pickle=False) as response,
    ):
        np.testing.assert_array_equal(f["nuclides"], list(ACTIVITY))
        for data in (f, response):
            np.testing.assert_array_equal(data["energy_keV"], grid())
        deposition = response["deposition_area_m2"]
        incident = f["rates"][:, :, 1].mean(axis=0)
        return incident, deposition


def fitted_matrix(raw, incident, deposition, training):
    pars = fit(raw, incident, deposition, training)
    slope, offset = pars[:2]
    edges = (np.arange(1025) - 0.5 - offset) / slope
    centers = (edges[1:] + edges[:-1]) / 2
    smear = resolution(np.r_[pars[:4], 1.0])
    matrix, scales, common = deposition_scales(raw, incident, deposition, smear, centers, training)
    return edges, matrix, pars, scales, common


def calibrate(raw, crystal_file, fluence_file, output):
    """Build the reusable response without reading any held-out observations."""
    incident, deposition = inputs(crystal_file, fluence_file)
    edges, matrix, pars, scales, common = fitted_matrix(raw, incident, deposition, FIT)
    np.savez_compressed(
        output,
        energy_keV=grid(),
        edges_keV=edges,
        area_m2=matrix,
        training=np.array(FIT),
        parameters=pars,
        full_partial_scales=scales,
        shared_scale=common,
        histories_per_line=HISTORIES,
        calibration_data="10.3929/ethz-b-000528920",
        geometry="10.5194/adgeo-57-89-2022",
    )
    print("Gain ch/keV, intercept ch, FWHM662 keV, exponent, initial scale", pars)
    print("Full/partial deposition scales", scales)
    print("Shared efficiency, same fit objective", common)
    return response_profile(output)


def evaluate(raw, profile_file, crystal_file, fluence_file, destination):
    """Score the frozen instrument. No fits and no adjustments to source intensities."""
    profile = response_profile(profile_file)
    with np.load(profile_file) as params, np.load(crystal_file) as detector:
        np.testing.assert_array_equal(params["training"], FIT)
        initial = detector["deposition_area_m2"] @ resolution(params["parameters"])
        shared_ratio = float(params["shared_scale"] / params["parameters"][-1])
    measured = net_spectra(raw, ACTIVITY)
    edges = profile.energy_bin_edges_keV
    centers = (edges[1:] + edges[:-1]) / 2
    with np.load(fluence_file, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["nuclides"], list(ACTIVITY))
        np.testing.assert_array_equal(f["energy_keV"], profile.response_energy_keV)
        rates = f["rates"] @ profile.effective_area_m2_per_bin
        single = f["rates"][:, :, 1].mean(axis=0) @ initial
        first_seed = int(f["seeds"][0])
    # A full end-to-end runtime call must agree with interpolation followed
    # by matrix multiplication, including all energy redistribution.
    check = np.array(list(source_rates(laboratory(), profile, first_seed, ACTIVITY)))
    np.testing.assert_allclose(check, rates[0], rtol=5e-10, atol=1e-10)
    with destination.open("w") as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow(
            [
                "source",
                "split",
                "activity_Bq",
                "activity_sd_Bq",
                "region",
                "lo_keV",
                "hi_keV",
                "net_cps",
                "primary_cps",
                "predicted_cps",
                "transport_se_cps",
                "single_scale_cps",
                "shared_scale_cps",
            ]
        )
        for j, name in enumerate(ACTIVITY):
            split = "fit" if name in FIT else "test"
            for region, pairs in (
                ("total", [(70, 2000)]),
                ("threshold", [(lo, 2000) for lo in (100, 150, 200, 300, 400, 500, 600)]),
                ("peak_window", WINDOWS[name]),
                ("band", [(lo, min(lo + 25, 2000)) for lo in range(70, 2000, 25)]),
            ):
                for lo, hi in pairs:
                    choose = (centers >= lo) & (centers < hi)
                    obs = measured[j, choose].sum()
                    p, y = rates[:, j, 0][:, choose].sum(1), rates[:, j, 1][:, choose].sum(1)
                    out.writerow(
                        [
                            name,
                            split,
                            *ACTIVITY[name],
                            region,
                            lo,
                            hi,
                            *(
                                f"{v:.10g}"
                                for v in (
                                    obs,
                                    p.mean(),
                                    y.mean(),
                                    y.std(ddof=1) / np.sqrt(len(y)),
                                    single[j, choose].sum(),
                                    shared_ratio * single[j, choose].sum(),
                                )
                            ),
                        ]
                    )


def band_discrepancy(intervals, centers, prediction, observed):
    mask = np.array([(centers >= lo) & (centers < hi) for lo, hi in intervals])
    return 100 * abs(mask @ (prediction - observed)).sum() / abs(mask @ observed).sum()


def minimum_live_seconds(spectrum):
    """Infer a lower bound from the discrete spacing of published rates.

    For counts divided by a common duration, the smallest positive difference
    is at least 1/t. Larger integer multiples of this duration are possible.
    The archive supplies rates only. This does not recover actual live times.
    """
    seconds = round(1.0 / np.diff(np.unique(spectrum)).min())
    counts = seconds * spectrum
    if seconds <= 0 or np.max(np.abs(counts - np.rint(counts))) > 1e-6:
        raise ValueError("no common integer count grid at the observed rate spacing")
    return seconds


def background_check(raw, profile_file, fluence_file, output):
    """Sensitivity to background choice, with all published pairings left unchanged."""
    gross, background = read_spectra(raw, ACTIVITY)
    choices = np.unique(background, axis=0)
    profile = response_profile(profile_file)
    e = profile.energy_bin_edges_keV
    centers = (e[1:] + e[:-1]) / 2
    with np.load(fluence_file, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["nuclides"], list(ACTIVITY))
        np.testing.assert_array_equal(f["energy_keV"], profile.response_energy_keV)
        predicted = f["rates"][:, :, 1].mean(0) @ profile.effective_area_m2_per_bin
    with output.open("w") as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow(
            [
                "source",
                "lo_keV",
                "hi_keV",
                "distinct_backgrounds",
                "gross_cps",
                "paired_background_cps",
                "net_cps",
                "predicted_cps",
                "min_net_any_background",
                "max_net_any_background",
                "gross_min_seconds",
                "background_min_seconds",
                "poisson_se_upper_cps",
            ]
        )
        for j, label in enumerate(ACTIVITY):
            tg, tb = minimum_live_seconds(gross[j]), minimum_live_seconds(background[j])
            bands = [(70, 2000)]
            if label == "Cd109":
                bands.extend([(70, 105), (105, 145), (145, 2000)])
            for lo, hi in bands:
                mask = (centers >= lo) & (centers < hi)
                g, b, p = [values[j, mask].sum() for values in (gross, background, predicted)]
                net = g - choices[:, mask].sum(axis=1)
                out.writerow(
                    [
                        label,
                        lo,
                        hi,
                        len(choices),
                        *(f"{s:.10g}" for s in (g, b, g - b, p, net.min(), net.max())),
                        tg,
                        tb,
                        f"{np.sqrt(g / tg + b / tb):.10g}",
                    ]
                )


def cross_validate(raw, crystal_file, fluence_file, output):
    """Sensitivity to the choice of training nuclides. Do not replace the frozen profile."""
    incident, deposition = inputs(crystal_file, fluence_file)
    with output.open("w") as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow(
            [
                "excluded",
                "net_cps",
                "predicted_cps",
                "signed_error_pct",
                "bands_L1_pct",
                "peaks_L1_pct",
                "slope",
                "offset",
                "fwhm662",
                "exponent",
                "full_scale",
                "partial_scale",
            ]
        )
        for j, name in enumerate(ACTIVITY):
            training = tuple(key for key in ACTIVITY if key != name)
            edges, matrix, pars, scales, _ = fitted_matrix(raw, incident, deposition, training)
            centers = (edges[1:] + edges[:-1]) / 2
            (observed,) = net_spectra(raw, [name])
            prediction = incident[j] @ matrix
            total = (centers >= 70) & (centers < 2000)
            x, y = observed[total].sum(), prediction[total].sum()

            bands = [(lo, min(lo + 25, 2000)) for lo in range(70, 2000, 25)]
            scores = [
                x,
                y,
                100 * (y / x - 1),
                band_discrepancy(bands, centers, prediction, observed),
                band_discrepancy(WINDOWS[name], centers, prediction, observed),
                *pars[:4],
                *scales,
            ]
            out.writerow([name, *(f"{s:.10g}" for s in scores)])


def peak_check(raw, profile_file, output):
    """Check the frozen energy scale on the twelve lines in Sec. 2.1 of the RLL study.

    Line heights and local continua are nuisance terms. The volume sources have no
    known absolute activities. Their centroids test the energy calibration only.
    """
    from scipy.optimize import least_squares

    lines = {
        "Co60": (1173.228, 1332.492),
        "Y88": (898.042, 1836.06),
        "Cd109": (88.0336,),
        "Cs137": (661.657,),
        "Eu152": (121.7817, 344.279),
        "Knat": (1460.822,),
        "Thnat": (2614.51,),
        "Unat": (351.932, 609.320),
    }
    with np.load(profile_file, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["training"], FIT)
        gain, offset, width, exponent, _ = f["parameters"]
    centers = (np.arange(1024) - offset) / gain

    def peak(x, y):
        # In units of predicted FWHM, center x=0. An affine continuum
        # permits either sign after subtracting the paired background.
        def residual(p):
            amplitude, center, fwhm, intercept, slope = p
            return (
                amplitude * np.exp(-4 * np.log(2) * ((x - center) / fwhm) ** 2)
                + intercept
                + slope * x
                - y
            )

        fit = least_squares(
            residual,
            [np.ptp(y), 0, 1, y.min(), 0],
            bounds=([0, -1, 0.25, -np.inf, -np.inf], [np.inf, 1, 2.5, np.inf, np.inf]),
            x_scale="jac",
        )
        if not fit.success or np.any(fit.active_mask):
            raise ValueError("unresolved peak")
        return fit.x[1:3]

    with output.open("w") as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow(
            [
                "source",
                "split",
                "line_keV",
                "fitted_centroid_keV",
                "signed_error_pct",
                "expected_width_keV",
                "fitted_width_keV",
            ]
        )
        for name, observed in zip(lines, net_spectra(raw, lines), strict=True):
            split = "fit" if name in FIT else "test" if name in ACTIVITY else "volume"
            for energy in lines[name]:
                predicted = width * (energy / 661.657) ** exponent
                x = (centers - energy) / predicted
                use = (np.abs(x) <= 1.25) & (centers >= 70)
                shift, broadening = peak(x[use], observed[use])
                values = [
                    energy,
                    energy + shift * predicted,
                    100 * shift * predicted / energy,
                    predicted,
                    broadening * predicted,
                ]
                out.writerow([name, split, *(f"{v:.10g}" for v in values)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--crystals", type=Path, help="compiled crystal_response")
    parser.add_argument("--fluence", action="store_true")
    parser.add_argument("--calibrate", type=Path, help="ETH RLL measurement ZIP")
    parser.add_argument("--evaluate", type=Path, help="ETH RLL ZIP, frozen instrument only")
    parser.add_argument("--cross-validate", type=Path, help="ETH RLL ZIP, seven refits")
    parser.add_argument("--background", type=Path, help="ETH RLL ZIP, background sensitivity")
    parser.add_argument("--peaks", type=Path, help="ETH RLL ZIP, point and volume peak locations")
    args = parser.parse_args()
    args.work.mkdir(exist_ok=True, parents=True)
    crystals, field, profile = [
        args.work / f"{stem}.npz" for stem in ("crystals", "fluence", "rll_response")
    ]
    if args.crystals:
        crystal_table(args.crystals, crystals)
    if args.fluence:
        fluence(field)
    if args.calibrate:
        calibrate(args.calibrate, crystals, field, profile)
    if args.evaluate:
        evaluate(args.evaluate, profile, crystals, field, args.work / "rll_comparison.csv")
    if args.cross_validate:
        cross_validate(args.cross_validate, crystals, field, args.work / "rll_leave_out.csv")
    if args.background:
        background_check(args.background, profile, field, args.work / "rll_background.csv")
    if args.peaks:
        peak_check(args.peaks, profile, args.work / "rll_peaks.csv")


if __name__ == "__main__":
    main()
