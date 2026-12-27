"""Resolution sensitivity of the single-extra-source search, on fixed counts.

The estimator, decision threshold and detector locations are unchanged. Each
fine grid contains the original 25 points. The four evaluation spectra remain
out of the selector. Post-action ranking changes are diagnostic only.
"""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from intervention_summary import read
from intervention_transport import save, scene
from mixed_deposits import CASES, FIT, GRID, NUCLIDES, XYZ, expectation, select
from robot_replay import WORLD

from radcounter.core.radiation.multiple_scatter import MultipleScatterModel


def nested():
    expanded = np.array(
        [
            (x, y, z)
            for z in (1.0, 0.7, 0.85, 1.15, 1.3)
            for x in np.linspace(11.2, 13.6, 17)
            for y in np.linspace(-1.6, 1.6, 17)
        ]
    )
    # Keep the original point coordinates and their random streams verbatim.
    index = np.linalg.norm(expanded[:, None] - GRID[None], axis=-1).min(1) > 1e-7
    return np.vstack((GRID, expanded[index]))


def build(folder):
    from spectrometer import LINES

    grids = nested()
    archived = read(folder / "mixed/pair_317.npz")["grid"]
    with TemporaryDirectory() as tmp, scene("rooms", Path(tmp)) as (sim, _, _):
        sensor = sim.configuration.detectors["gamma-counter"]
        cs = sim.configuration.isotopes["Cs-137"]
        spectra = [[(line.energy_keV, line.yield_per_decay) for line in cs], LINES["Co60"]]

        def compute(coords):
            # Same ceil(32768/25) histories per point and detector model.
            model = MultipleScatterModel(
                histories=1311 * len(coords),
                workers=2,
                seed=2341501,
                world_bounds_m=WORLD,
                cache_mib=0,
            )
            candidates = []
            for lines in spectra:
                energies, yields = zip(*lines, strict=True)
                data = model.kernel(sim.transport, coords, XYZ, energies, yields, sensor, 0.05)[1]
                candidates.append(data)
            return np.stack(candidates).transpose(2, 0, 1, 3)

        base = compute(GRID)
        before = archived.reshape(len(XYZ), 2, -1, 4)
        print("coarse relative L1", np.abs(base - before).sum() / before.sum(), flush=True)
        np.testing.assert_allclose(base, before, rtol=1e-5, atol=1e-14)
        # Use batches to bound the collision history working set.
        columns = np.concatenate(
            [before] + [compute(a) for a in np.array_split(grids[25:], 8)], axis=2
        )
    if not np.isfinite(columns).all() or (columns < 0).any():
        raise ValueError("invalid response template")
    save(folder / "mixed_templates.npz", xyz=XYZ, candidates=grids, response=columns)
    print(columns.shape, flush=True)


def fitted(path, library):
    trace = read(path)
    data = json.loads(trace["info"].item())
    n_2d = np.count_nonzero(library["candidates"][:, 2] == 1.0)
    grids = library["candidates"]
    np.testing.assert_array_equal(library["xyz"], XYZ)
    np.testing.assert_array_equal(
        library["response"][:, :, :25].reshape(len(XYZ), 50, 4), trace["grid"]
    )
    rows = []
    public = trace["public"]
    for t, obs in enumerate(data["windows"]):
        subset = [0, 1] + [op["index"] + 2 for op in data["actions"][:t]]
        sampled = np.array(obs["counts"])[:FIT]
        for title, n in [("known", 0), ("coarse", 25), ("planar", n_2d), ("volume", len(grids))]:
            columns = library["response"][:, :, :n, :].reshape(len(XYZ), n * 2, 4)
            retries = []
            tm = perf_counter()
            _, amp, j, strength, gain = select(sampled, public, columns, subset, retries)
            duration = perf_counter() - tm
            prediction = expectation(amp, public)
            if j is not None:
                prediction = expectation(
                    np.r_[amp, strength], np.concatenate([public, columns[:, j : j + 1]], axis=1)
                )
            if title == "coarse":
                np.testing.assert_allclose(prediction[FIT:], obs["heldout"])
                if j != obs["candidate"]:
                    raise ValueError("changed archived prediction")
            # Ground truth and the other stations are accessed after fitting.
            extra = CASES[data["case"]][2]
            expected = np.asarray(obs["expected"])[FIT:]
            diff = prediction[FIT:] - expected
            name = NUCLIDES[j // n] if j is not None else None
            xyz = grids[j % n] if j is not None else None
            k = int(np.argmax(amp[:2]))
            rows.append(
                dict(
                    case=data["case"],
                    seed=data["seed"],
                    window=t,
                    mesh=title,
                    grid_sites=n,
                    fit_s=duration,
                    refits=len(retries),
                    cs_mbq=amp[0] / 1e6,
                    co_mbq=amp[1] / 1e6,
                    first=NUCLIDES[k] if t == 0 else None,
                    correct_priority=(np.argmax(CASES[data["case"]][:2]) == k) if t == 0 else None,
                    match_live=(k == data["actions"][0]["index"])
                    if t == 0 and data["actions"]
                    else None,
                    candidate=j,
                    unlisted=name,
                    detected=name is not None,
                    correct_isotope=(name == extra[0]) if extra else None,
                    gain=gain,
                    estimated_mbq=strength / 1e6,
                    loc_error_m=np.linalg.norm(xyz - extra[1:4]) if extra and name else None,
                    heldout_L_pct=np.abs(diff).sum() / expected.sum() * 100,
                    heldout_mae_cps=np.abs(diff.sum(1)).mean() / 20,
                )
            )
    return rows


def report(folder):
    lib = read(folder / "mixed_templates.npz")
    rows = []
    for path in sorted((folder / "mixed").glob("*.npz")):
        if ".part." in path.name:
            continue
        data = fitted(path, lib)
        print(path.stem, [round(r["heldout_L_pct"], 2) for r in data[:4]], flush=True)
        rows.extend(data)
    table = pd.DataFrame(rows)
    table.to_csv(folder / "mixed_grid.csv", index=False, float_format="%.10g")
    print(
        table.groupby(["case", "mesh"])[["detected", "loc_error_m", "heldout_L_pct", "fit_s"]]
        .mean()
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--build", action="store_true")
    opt = p.parse_args()
    if opt.build:
        build(opt.folder)
    else:
        report(opt.folder)
