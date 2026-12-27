#!/usr/bin/env python3
"""Convert characterized monoenergetic runs to a USD detector response.

The incident fluence rate is an independent reference at the counter, in
photons/(m² s). A source strength in Bq or a room spectrum is insufficient.
Each pulse band carries a raw gross count and a paired background count.
An optional incidence_cosine column selects an axisymmetric response grid.
See docs/detector-integration.md for assumptions and the CSV layout.
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from radcounter.core.models.radiation import DetectorSpec

LABELS = ("instrument", "view", "run", "role")
FIELDS = ("incident_keV", "flux_m2_s", "flux_rel_sd", "live_s", "blank_live_s")
BANDS = ("low_keV", "high_keV", "counts", "blank_counts")


def build_response(source: Path, output: Path) -> dict[str, float | int]:
    rows = pd.read_csv(source, dtype=dict.fromkeys(LABELS, str), keep_default_na=False)
    if any(column not in rows for column in (*LABELS, *FIELDS, *BANDS)):
        raise ValueError("incomplete measurement columns")
    if rows.empty or any(rows[col].str.strip().eq("").any() for col in LABELS):
        raise ValueError("each record needs instrument, view, run and role")
    angular = "incidence_cosine" in rows
    if rows.instrument.nunique() != 1 or (not angular and rows.view.nunique() != 1):
        raise ValueError("calibrate one instrument and incidence geometry at a time")
    if angular:
        rows["incidence_cosine"] = rows.incidence_cosine.astype(float)
        if not rows.incidence_cosine.between(-1, 1).all():
            raise ValueError("incidence cosine must be finite and between -1 and 1")
        if rows.groupby("view").incidence_cosine.nunique().max() != 1:
            raise ValueError("a view must correspond to one incidence cosine")
    if not rows.role.isin(("fit", "check")).all():
        raise ValueError("mark each run as fit or check")
    numeric = [*FIELDS, *BANDS]
    rows[numeric] = rows[numeric].astype(float)
    if not np.isfinite(rows[numeric]).all().all() or (rows[numeric] < 0).any().any():
        raise ValueError("finite, nonnegative counts and reference fields required")
    if (rows[["incident_keV", "flux_m2_s", "live_s", "blank_live_s"]] == 0).any().any():
        raise ValueError("incident energy, independent flux and live times must be positive")
    if (rows[["counts", "blank_counts"]] % 1).any().any():
        raise ValueError("use raw integer counts")
    if (rows.groupby("run")[["role", "view", *FIELDS]].nunique() != 1).any().any():
        raise ValueError("inconsistent run metadata or fit/check overlap")

    coordinates = ["incidence_cosine", "incident_keV"] if angular else ["incident_keV"]
    rows = rows.sort_values([*coordinates, "run", "low_keV"])
    runs = rows.drop_duplicates("run")
    counts = rows.groupby("run").size()
    if counts.nunique() != 1:
        raise ValueError("all runs need the same number of pulse bands")
    n = int(counts.iloc[0])
    bands = rows[["low_keV", "high_keV"]].to_numpy().reshape(-1, n, 2)
    lo, hi = bands[0].T
    if not (bands == bands[0]).all() or not np.array_equal(lo[1:], hi[:-1]) or (lo >= hi).any():
        raise ValueError("all runs need the same contiguous, non-overlapping pulse bands")

    net = rows.counts / rows.live_s - rows.blank_counts / rows.blank_live_s
    variance = rows.counts / rows.live_s**2 + rows.blank_counts / rows.blank_live_s**2
    flux = rows.flux_m2_s
    area = (net / flux).to_numpy().reshape(-1, n)
    sigma = (np.sqrt(variance + (net * rows.flux_rel_sd) ** 2) / flux).to_numpy().reshape(-1, n)
    train = runs.role.eq("fit").to_numpy()
    if not np.isfinite(sigma).all() or not np.isfinite(area).all():
        raise ValueError("unrepresentable response or uncertainty")
    if (area[train].sum(1) <= 0).any():
        raise ValueError("each training spectrum needs a positive net total")
    training = runs[train]
    energies = training.incident_keV.to_numpy()
    shape = (len(training), n)
    metadata = {}
    if angular:
        cosines = training.incidence_cosine.unique()
        energies = np.unique(energies)
        if len(cosines) < 2 or not np.allclose(
            cosines, np.linspace(-1, 1, len(cosines)), atol=1e-12, rtol=0
        ):
            raise ValueError("fit cosines must be uniform and cover both -1 and +1")
        shape = (len(cosines), len(energies), n)
        if training.duplicated(coordinates).any() or len(training) != len(cosines) * len(energies):
            raise ValueError("need one fit run at every incidence cosine and energy")
        metadata["cosines"] = cosines
    table = np.maximum(0.0, area[train].reshape(shape))
    edges = np.r_[lo, hi[-1]]
    model = DetectorSpec(
        runs.instrument.iloc[0], edges, energies, table[-1] if angular else table, np.zeros(n)
    )
    result = {
        "fit_runs": int(train.sum()),
        "check_runs": int((~train).sum()),
        "clamped_fit_cells": int((area[train] < 0).sum()),
    }
    if (~train).any():
        check = runs.incident_keV.to_numpy()[~train]
        measured = area[~train]
        if angular:
            from scipy.interpolate import RegularGridInterpolator

            predict = RegularGridInterpolator((cosines, energies), table, bounds_error=True)
            predicted = predict(runs.loc[~train, coordinates].to_numpy())
        else:
            predicted = model.effective_area_m2(check)
        result["check_cell_mae_m2"] = float(np.abs(predicted - measured).mean())
        result["check_total_mae_m2"] = float(np.abs((predicted - measured).sum(1)).mean())

    if output.suffix != ".npz" or output.resolve() == source.resolve():
        raise ValueError("supply a separate .npz output")
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        path = Path(scratch) / "response.npz"
        np.savez_compressed(
            path,
            energy_keV=model.response_energy_keV,
            edges_keV=model.energy_bin_edges_keV,
            area_m2=table,
            signed_area_m2=area[train].reshape(shape),
            area_sd_m2=sigma[train].reshape(shape),
            fit_runs=training.run.to_numpy(dtype=str).reshape(shape[:-1]),
            instrument=model.detector_id,
            view=(
                training.view.to_numpy(dtype=str).reshape(shape[:-1])
                if angular else runs.view.iloc[0]
            ),
            **metadata,
        )
        path.replace(output)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("response", type=Path)
    args = parser.parse_args()
    print(build_response(args.measurements, args.response))
