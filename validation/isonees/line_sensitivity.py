"""Sensitivity to gamma-line selection with a frozen Swiss RLL response.

Use the IAEA LiveChart CSV files produced by fields=decay_rads, rad_types=g
for the seven nuclides in spectrometer.ACTIVITY. Keep only the ground state
of the specified parent. Intensities are photons per 100 decays and already
include the decay branches. No line is given a fitted normalization.
https://www-nds.iaea.org/relnsd/vcharthtml/api_v0_guide.html
"""

import argparse
import csv
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scatter_summary import HERE, normalized_l1
from spectrometer import ACTIVITY, FIT, LINES, WINDOWS, laboratory, response_profile, source_rates


def ground_state(directory, name):
    element, mass = re.fullmatch(r"([A-Z][a-z]?)([0-9]+)", name).groups()
    data = pd.read_csv(directory / f"{mass}{element.lower()}.csv")
    if (
        data.empty
        or not data.p_symbol.eq(element).all()
        or not (data.p_z + data.p_n).eq(int(mass)).all()
    ):
        raise ValueError(f"unexpected parent for {name}")
    parent = data[data.p_energy.eq(0) & data.energy.ge(50)]
    high = parent.energy > 3000
    included = parent[~high & parent.intensity.gt(0)]
    lines = included.groupby("energy", sort=True).intensity.sum() / 100
    if lines.empty or not np.isfinite(lines).all():
        raise ValueError(f"incomplete spectrum for {name}")
    return list(zip(lines.index.to_numpy(), lines.to_numpy(), strict=True)), {
        "source": name,
        "extraction": ",".join(sorted(parent.Extraction_date.unique())),
        "evaluation_cutoff": ",".join(sorted(parent["ensdf_publication_cut-off"].unique())),
        "reference_lines": len(LINES[name]),
        "lines": len(lines),
        "reference_yield": sum(y for _, y in LINES[name]),
        "yield": float(lines.sum()),
        "no_intensity": int(parent.intensity.isna().sum()),
        "yield_above_3MeV": float(parent[high].intensity.sum() / 100),
    }


def calculate(directory, profile, output):
    detector = response_profile(profile)
    with np.load(profile) as p:
        np.testing.assert_array_equal(p["training"], FIT)
    edges = detector.energy_bin_edges_keV
    centers = (edges[:-1] + edges[1:]) / 2
    scene = laboratory()
    seeds = [36_000_013 + 1009 * i for i in range(6)]
    panel = []
    for name in ACTIVITY:
        lines, info = ground_state(directory, name)
        rates = np.array(
            [
                next(source_rates(scene, detector, seed, [name], lines={name: lines}))
                for seed in seeds
            ]
        )
        if not np.isfinite(rates).all() or (rates < 0).any():
            raise ValueError(f"invalid predicted spectrum for {name}")
        full = (centers >= 70) & (centers < 2000)
        peak = np.logical_or.reduce([(centers >= lo) & (centers < hi) for lo, hi in WINDOWS[name]])
        for region, mask in (("total", full), ("peak_windows", peak)):
            sample = rates[:, 1][:, mask].sum(1)
            panel.append(
                {
                    **info,
                    "region": region,
                    "direct_cps": rates[:, 0][:, mask].sum(1).mean(),
                    "predicted_cps": sample.mean(),
                    "transport_se_cps": sample.std(ddof=1) / np.sqrt(len(seeds)),
                }
            )
        print(name, "lines", len(lines), "net cps", panel[-2]["predicted_cps"], flush=True)
    with output.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(panel[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(panel)


def summary(folder):
    old = pd.read_csv(folder / "rll_comparison.csv")
    new = pd.read_csv(folder / "rll_lines.csv")
    for region, current in (("total", "total"), ("peak_window", "peak_windows")):
        x = (
            old[(old.split == "test") & (old.region == region)]
            .groupby("source")[["net_cps", "predicted_cps"]]
            .sum()
        )
        y = new[(~new.source.isin(FIT)) & (new.region == current)].set_index("source")
        if set(x.index) != set(y.index) or len(x) != 4 or len(y) != 4:
            raise ValueError("expected four held-out sources")
        x["expanded_cps"] = y.predicted_cps
        for label in ("predicted", "expanded"):
            rates = x[label + "_cps"]
            x[label + "_pct"] = 100 * (rates / x.net_cps - 1)
            print(
                region,
                label,
                "pooled L1 %, source MAPE %",
                normalized_l1(rates, x.net_cps),
                x[label + "_pct"].abs().mean(),
            )
        print(x.round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    parser.add_argument("--livechart", type=Path, help="CSV folder, for a new transport run")
    args = parser.parse_args()
    if args.livechart:
        calculate(
            args.livechart, args.directory / "rll_response.npz", args.directory / "rll_lines.csv"
        )
    else:
        summary(args.directory)
