"""Spatial sensitivity at fixed live endpoints, independent of the steering counters.

Four quarter-floor points per room have equal weight. Two additional passage
sensors are reported separately. Keep the original 18-point score unchanged.
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np
from live_reference import (
    DEFAULT_RESPONSE,
    EVENTS,
    HISTORIES,
    compare_inputs,
    native,
    read,
    reference,
    reference_seeds,
    states_for,
)
from live_states import PHASES, prepare
from scatter_summary import BATCHES, HERE, NOMINAL, SEEDS, interval, normalized_l1, transport_signs

# Floor extents in world metres, ordered from storage through the far room.
ROOMS = {
    "storage": (-6, 6, -4, 4),
    "work": (9.5, 14.5, -2.5, 3.5),
    "third": (7.5, 14.5, 5, 10),
    "fourth": (17, 22, 5, 10),
}
PASSAGES = [(7.75, -1.5, 0.8), (15.75, 8, 0.8)]


def positions():
    xy = [
        (left + u * (right - left), bottom + v * (top - bottom), 0.8)
        for left, right, bottom, top in ROOMS.values()
        for u in (0.25, 0.75)
        for v in (0.25, 0.75)
    ]
    return np.array(xy + PASSAGES)


def inputs(directory, cohort=False):
    with np.load(directory / "live_states.npz", allow_pickle=False) as f:
        i = f["key"].tolist().index(NOMINAL)
        select = slice(None) if cohort else [i]
        data = {k: f[k][select] for k in f.files if k not in ("archived", "exposure")}
    data["xyz"] = np.broadcast_to(positions(), data["xyz"].shape).copy()
    data["key"] = np.array(["quarters-" + k for k in data["key"]])
    return data


def report_cohort(data, states, solver, geant4, output):
    """Use equal room weights for every unique physical transition."""
    import pandas as pd

    compare_inputs(data, solver, geant4)
    _, _, ix = states_for(data)
    ids = np.sort(np.unique(ix, axis=1, return_index=True)[1])
    before, after = ix[:, ids]
    names = [key.removeprefix("quarters-") for key in data["key"]]
    labels = [f"{p}-{data['key'][i]}" for p, i in states]
    original = [f"{p}-{names[i]}" for p, i in states]
    truth = read(geant4, labels, reference_seeds(data, states), EVENTS)
    estimate = read(solver, original, SEEDS, HISTORIES)
    print(len(names), "trials,", len(ids), "distinct pairs,", len(states), "states")
    columns = {
        "representative": np.array(names)[ids],
        "initial_state": before,
        "final_state": after,
    }
    with np.load(geant4, allow_pickle=False) as f:
        counts = f["arrivals"]
        if counts.shape != (BATCHES, len(states), 18) or counts.min() < 0:
            raise ValueError("incomplete four-room entries")
    regions = {"rooms": slice(16), "passage": slice(16, 18)}
    regions.update({k: slice(4 * i, 4 * i + 4) for i, k in enumerate(ROOMS)})
    for region, keep in regions.items():
        values = truth[:, :, 1, keep, 0].mean(0)
        sim = estimate[:, :, 1, keep, 0].mean(0)
        delta = values[after] - values[before]
        pred = sim[after] - sim[before]
        print(
            region,
            "entries",
            counts[:, :, keep].sum(),
            "L (%) rates, changes, max absolute rate difference in cps",
            np.round(
                [
                    normalized_l1(sim, values) if values.sum() else np.nan,
                    normalized_l1(pred, delta) if abs(delta).sum() else np.nan,
                    abs(sim - values).max(),
                ],
                5,
            ),
        )
        for mode, src in (("g4", truth), ("solver", estimate)):
            fields = src[:, :, :, keep, :].mean(3)
            diff = fields[:, after] - fields[:, before]
            if region == "rooms" and mode == "g4":
                p = transport_signs(diff[..., 0].swapaxes(1, 2))
                columns["direct_holm_p"] = p[0]
                columns["total_holm_p"] = p[1]
                print("  largest adjusted p for direct and total", p.max(axis=1))
            for label, k, h in (("direct", 0, 0), ("total", 1, 0), ("100", 1, 2), ("150", 1, 3)):
                if region != "rooms" and label != "total":
                    continue
                avg, half = interval(diff[:, :, k, h])
                key = f"{region}_{mode}_{label}"
                columns[key + "_cps"] = avg
                columns[key + "_half95"] = half
                print(
                    " ",
                    mode,
                    label,
                    "min / max cps",
                    np.round([avg.min(), avg.max()], 5),
                    "below, intervals below / above",
                    (avg < 0).sum(),
                    (avg + half < 0).sum(),
                    (avg - half > 0).sum(),
                )
    pd.DataFrame(columns).to_csv(output, index=False, float_format="%.10g")


def report(data, states, solver, geant4):
    seeds = reference_seeds(data, states)
    labels = [f"{phase}-{data['key'][0]}" for phase in PHASES]
    compare_inputs(data, solver, geant4)
    sim = read(solver, labels, SEEDS, HISTORIES)
    ref = read(geant4, labels, seeds, EVENTS)
    with np.load(geant4, allow_pickle=False) as f:
        entries = f["arrivals"]
        if entries.shape != (BATCHES, 2, 18) or entries.min() < 0:
            raise ValueError("incomplete sphere entry counts")
    groups = {room: slice(i * 4, i * 4 + 4) for i, room in enumerate(ROOMS)}
    groups.update(rooms=slice(16), passages=slice(16, 18))
    for group, keep in groups.items():
        print(group, "entries before/after", entries[:, :, keep].sum(axis=(0, 2)))
        rates = ref[:, :, 1, keep, 0].mean(axis=0)
        estimate = sim[:, :, 1, keep, 0].mean(axis=0)
        err = normalized_l1(estimate, rates) if rates.sum() else np.nan
        print(
            "  synthetic total, Geant4 vs solver (cps)",
            rates.mean(axis=1).round(5),
            estimate.mean(axis=1).round(5),
            "L (%)",
            round(err, 3),
            "max abs (cps)",
            round(abs(estimate - rates).max(), 5),
        )
        for name, panel in [("Geant4", ref), ("solver", sim)]:
            change = (panel[:, 1, :, keep] - panel[:, 0, :, keep]).mean(axis=2)
            # Synthetic detector, then lower pulse cuts at 100 and 150 keV.
            x = np.column_stack([change[:, 0, 0], change[:, 1, (0, 2, 3)]])
            mu, half = interval(x)
            print(
                " ", name, "direct/total/100/150 changes (cps)", mu.round(5), "+/-", half.round(5)
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cohort", action="store_true", help="all completed live endpoints")
    parser.add_argument("--response", type=Path, default=DEFAULT_RESPONSE)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--native", action="store_true")
    mode.add_argument("--geant4", type=Path, help="Geant4 executable")
    args = parser.parse_args()
    data = inputs(args.directory, args.cohort)
    solver = args.directory / ("live_quadrants.npz" if args.cohort else "quarter_solver.npz")
    geant4 = args.directory / ("geant4_quadrants.npz" if args.cohort else "geant4_quarter.npz")
    groups, states, _ = states_for(data)
    if args.native:
        if args.cohort:
            parser.error("use spatial_check.py --compute live_quadrants for the native cohort")
        native(data, states, groups, solver, args.workers, profile=args.response)
    elif args.geant4:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            archive = path / "states.npz"
            np.savez(archive, **data)
            prepare(archive, path)
            reference(data, states, path, args.geant4, geant4, args.workers, profile=args.response)
    elif args.cohort:
        report_cohort(data, states, solver, geant4, args.directory / "room_layout.csv")
    else:
        report(data, states, solver, geant4)


if __name__ == "__main__":
    main()
