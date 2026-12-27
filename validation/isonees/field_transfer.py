"""Out-of-instrument transfer of the frozen RLL response to NGU field spectra.

Data: NKS-448, Appendix B.3, Tables B.3.1–2 and Fig. B.3.1 (printed pp. 53–55).
The six net-rate vectors below are sums of measured channel groups, combining
PL, PC and PR into P. Use no NGU observation in the forward model. Terrain and
tile arrangement are idealizations. This is not a calibration of either device.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from scatter_summary import HERE, interval, normalized_l1

# Conditions shared by all variants. Thickness from 5 to 30 cm in 5 cm steps.
DEPTH_CM = np.arange(5, 31, 5)
DURATION_S = [287, 361, 302, 291, 212, 271]
NET_CPS = np.array(
    [
        [1952, 900, 537, 465 + 30 + 262],
        [1287, 551, 309, 228 + 13 + 117],
        [960, 369, 174, 110 + 6 + 51],
        [793, 275, 100, 53 + 2 + 22],
        [712, 222, 63, 24 + 1 + 8],
        [670, 200, 48, 11 + 0 + 3],
    ],
    dtype=float,
)
BANDS = ("A", "B", "C", "P")
# Inclusive centers in Table B.3.2. Exclude the intervening 3 keV node channels.
CENTERS = np.array([[77, 239], [245, 407], [413, 575], [581, 743]])
ACTIVITY_BQ, LINE_KEV, YIELD = 2.4e9, 661.657, 0.851
DISTANCE_M = 55.0
DENSITY = {"air": 68.37 / DISTANCE_M / 1000, "concrete": 2.195}
# Width in tile pitches, source gap (m), idealized reflecting ground depth
# below the beam (m), air buffer (m). The actual outdoor layout is incomplete.
SCENES = {
    "finite": (1, 0.05, 1.0, 150),
    "no_ground": (1, 0.05, None, 150),
    "wide": (2, 0.05, 1.0, 150),
    "near": (1, 0.01, 1.0, 150),
    "high": (1, 0.05, 2.0, 150),
    "large_air": (1, 0.05, 1.0, 300),
    "uphill": (1, 0.05, 1.0, 150),
    "downhill": (1, 0.05, 1.0, 150),
}
HISTORIES = 131072
SEEDS = np.arange(6) * 1009 + 126_000_031


def detector():
    from spectrometer import response_profile

    from radcounter.core.models.radiation import DetectorSpec

    rll = response_profile(HERE / "rll_response.npz")
    area = rll.effective_area_m2_per_bin @ band_overlap(rll.energy_bin_edges_keV)
    return DetectorSpec("RLL-ABCP", np.arange(5), rll.response_energy_keV, area, np.zeros(4))


def band_overlap(knots):
    """Fraction of each RLL pulse channel falling into each measured NGU band."""
    # Rebin by overlap, preserving gaps. Assume uniform values in each measured channel.
    lo, hi = (CENTERS + [-1.5, 1.5]).T
    overlap = np.minimum(knots[1:, None], hi) - np.maximum(knots[:-1, None], lo)
    fraction = np.maximum(0, overlap) / np.diff(knots)[:, None]
    np.testing.assert_allclose(fraction.T @ np.diff(knots), hi - lo)
    return fraction


def geometry(cm, layout):
    import trimesh

    from radcounter.core.radiation.embree_native import (
        EmbreeTransportBackend,
        RadiationTriangleMesh,
    )
    from radcounter.core.radiation.multiple_scatter import photon_materials

    tiles, gap, height, buffer = SCENES[layout]
    span = tiles * 0.295
    t = cm / 100
    solids = []
    # The direction of the reported 2–3 m elevation difference is unknown.
    # Keep the tiles vertical and use the same slant range in both directions.
    rise = {"uphill": 2.5, "downhill": -2.5}.get(layout, 0.0)
    target = np.array([np.sqrt(DISTANCE_M**2 - rise**2), 0, rise])

    def add(name, extents, center):
        box = trimesh.creation.box(extents=extents)
        if name == "return" and rise:
            angle = -np.arcsin(rise / DISTANCE_M)
            box.apply_transform(trimesh.transformations.rotation_matrix(angle, [0, 1, 0]))
        box.apply_translation(center)
        solids.append(RadiationTriangleMesh(box.vertices, box.faces, "concrete", mesh_id=name))

    add("tiles", (t, span, span), (gap + t / 2, 0, 0))
    if height:
        add("return", (DISTANCE_M + 240, 240, 0.5), target / 2 - [0, 0, height + 0.25])
    scene = EmbreeTransportBackend()
    scene.build_scene(solids, photon_materials(DENSITY))
    bounds = ((-buffer, -buffer, -buffer), (DISTANCE_M + buffer, buffer, buffer))
    return scene, bounds, target


def run(output, histories, workers, layouts=tuple(SCENES)):
    from radcounter.core.radiation.multiple_scatter import MultipleScatterModel

    profile = detector()
    with output.open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            (
                "scene",
                "cm",
                "duration_s",
                "band",
                "seed",
                "histories",
                "net_cps",
                "direct_cps",
                "full_cps",
            )
        )
        for layout in layouts:
            for j, cm in enumerate(DEPTH_CM):
                scene, bounds, target = geometry(cm, layout)
                for seed in SEEDS:
                    model = MultipleScatterModel(
                        histories=histories,
                        seed=int(seed),
                        workers=workers,
                        probe_radius_m=0.2,
                        world_bounds_m=bounds,
                        density_g_cm3=DENSITY,
                    )
                    rates = (
                        np.asarray(
                            model.kernel(
                                scene,
                                [[0, 0, 0]],
                                [target],
                                [LINE_KEV],
                                [YIELD],
                                profile,
                            )
                        )[:, 0, 0]
                        * ACTIVITY_BQ
                    )
                    for i, band in enumerate(BANDS):
                        writer.writerow(
                            (
                                layout,
                                cm,
                                DURATION_S[j],
                                band,
                                seed,
                                histories,
                                NET_CPS[j, i],
                                *rates[:, i],
                            )
                        )
                    del model
                stream.flush()
                print("Completed", layout, cm, "cm", flush=True)


def report(path):
    data = pd.read_csv(path)
    cols = ["scene", "seed", "cm", "band"]
    index = pd.MultiIndex.from_product([SCENES, SEEDS, DEPTH_CM, BANDS], names=cols)
    values = data.set_index(cols, verify_integrity=True).reindex(index)
    if (
        len(data) != len(index)
        or not np.isfinite(values.to_numpy()).all()
        or not values.histories.eq(HISTORIES).all()
    ):
        raise ValueError("incomplete field panel")
    if (values.direct_cps < 0).any() or (values.full_cps < values.direct_cps - 1e-10).any():
        raise ValueError("invalid rate decomposition")
    print("NGU, six thicknesses, bands A B C P. L1 percentages, absolute and relative to 5 cm")
    for layout in SCENES:
        part = values.loc[layout]

        def scores(name, frame=part):
            return frame[name].to_numpy().reshape(len(SEEDS), len(DEPTH_CM), len(BANDS))

        for v in scores("net_cps"):
            np.testing.assert_array_equal(v, NET_CPS)
        for method in ("direct_cps", "full_cps"):
            if layout != "finite" and method == "direct_cps":
                continue
            mean, half = interval(scores(method))
            # Separate within-band transmission check. Only the first setting
            # fixes a scale per band. Exclude it from the remaining 20 scores.
            scaled = mean[1:] * (NET_CPS[0] / mean[0])
            print(
                layout,
                method,
                "absolute, 5-cm referenced, by band",
                np.round(
                    [
                        normalized_l1(mean, NET_CPS),
                        normalized_l1(scaled, NET_CPS[1:]),
                        *[
                            normalized_l1(x, y)
                            for x, y in zip(scaled.T, NET_CPS[1:].T, strict=True)
                        ],
                    ],
                    2,
                ),
            )
            if layout == "finite":
                print("Net, predicted and MC half-width, cps")
                print(np.round(np.column_stack((NET_CPS, mean, half)), 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--histories", type=int, default=HISTORIES)
    parser.add_argument("--scores", type=Path, default=HERE / "field_transfer.csv")
    args = parser.parse_args()
    if args.run:
        run(args.run, args.histories, args.workers)
    else:
        report(args.scores)
