"""Integrate expected counts on the actual 60 Hz retention and deposit trace.

The moving emitter is the retained inventory in the simulated pad. Each
tick has an independently scored column at the recorded position. The wall
is a sum over the current triangle weights, not a uniform interpolation
between its end states. All three alternatives use the same physical clock.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from contact_sweeps import SEEDS
from intervention_layouts import P, R, W
from intervention_summary import DATA, DRUM, basis, contact, gross, interval, read

STATIONS = [R, W, P]
SCHEMES = ("discard", "instant", "carry")
RATE = 60
PER_SITE = 1024
HISTORIES = 4096


def delivery(raw, seed, data):
    info, _, trace = contact(raw, "near", "full", seed, data=data)
    if not info["deposited"] or not info["report"]["success"]:
        raise ValueError("incomplete delivery")
    clock = trace["clock"]
    ms = info["ms"]
    if (
        int(clock[-1, 0]) - ms["released"] != 2 * RATE
        or np.any(np.diff(clock[:, 0]) != 1)
        or (clock[:, 4:] < 0).any()
    ):
        raise ValueError("inconsistent clock or inventory")
    ticks, face, amount = trace["transfers"].T
    idx = (ticks - clock[0, 0]).astype(int)
    j = face.astype(int)
    if (
        (idx < 0).any()
        or (idx >= len(clock)).any()
        or (j < 0).any()
        or (j >= 994).any()
        or (amount <= 0).any()
    ):
        raise ValueError("inconsistent transfers")
    np.testing.assert_allclose(
        np.bincount(j, weights=amount, minlength=994),
        trace["initial"] - trace["remaining"],
        atol=1e-5,
    )
    history = np.cumsum(np.bincount(idx, weights=amount, minlength=len(clock)))
    np.testing.assert_allclose(history, clock[:, 5:].sum(1), atol=1e-5, rtol=1e-11)
    np.testing.assert_allclose(
        clock[:, 6], np.where(clock[:, 0] >= ms["released"], history, 0), atol=1e-5
    )
    return clock, idx, j, amount


def apply(clock, idx, j, amount, initial, columns, pad):
    """Output alternative by tick by station, including electronics only once."""
    base = initial @ columns[:-2] + DRUM * columns[-1]
    removed = np.zeros((len(clock), len(STATIONS)))
    np.add.at(removed, idx, amount[:, None] * columns[j])
    remaining = base - removed.cumsum(0)
    stored = columns[-2]
    carried = remaining + clock[:, 6:7] * stored
    carried[clock[:, 5] > 0] += clock[clock[:, 5] > 0, 5:6] * pad
    instant = remaining + clock[:, 5:].sum(1, keepdims=True) * stored
    if (remaining < 0).any() or not np.isfinite(carried).all():
        raise ValueError("invalid rates")
    np.testing.assert_allclose(instant[-1], carried[-1])
    return gross(np.stack([remaining, instant, carried]))


def simulate(raw, seed, args, directory):
    from intervention_transport import geometry_text, native, reference, save, scene

    inputs = delivery(raw, seed, args.data)
    clock = inputs[0]
    origins = clock[clock[:, 5] > 0, 1:4]
    # Keep the complete, nonoverlapping probe geometry of the wall study.
    # The pad clears even the nearest auxiliary sphere on each delivery.
    xyz = raw["xyz"]
    separation = np.linalg.norm(origins[:, None] - xyz, axis=-1)
    if separation.min() <= 0.05:
        raise ValueError("source too close to probe")
    geometry = directory / "pad.txt"
    np.savetxt(directory / "pad.tsv", np.c_[origins, np.ones(len(origins))], fmt="%.16g")
    seeds = 710000031 + seed * 10007 + np.arange(6) * 1009
    with scene("near", directory) as (sim, wall, drum):
        if geometry_text(sim, raw["xyz"]) != str(raw["geometry"]):
            raise ValueError("pad and surface transports use different scenes")
        geometry.write_text(str(raw["geometry"]))

        def estimate(s):
            result = reference(args.binary, directory, "pad", origins, geometry, s, PER_SITE)
            print("Geant4", seed, s, flush=True)
            return result[:, STATIONS, :]

        with ThreadPoolExecutor(args.jobs) as pool:
            g = np.stack(list(pool.map(estimate, seeds)))
        blocks = []
        stream = 903700001 + seed * 1009
        for i in range(0, len(origins), 32):
            x = origins[i : i + 32]
            blocks.append(
                native(sim, xyz[STATIONS], x, stream + i, len(x) * HISTORIES, args.workers)
            )
        model = np.concatenate(blocks)
    save(
        args.data / f"pad_{seed}.npz",
        positions=origins,
        seed=seed,
        native=model,
        native_stream=stream,
        native_histories=HISTORIES,
        per_site=PER_SITE,
        reference_seeds=seeds,
        reference=g,
        xyz=xyz[STATIONS],
    )
    print(
        "Saved",
        seed,
        "positions",
        len(origins),
        "min range",
        separation[:, STATIONS].min(),
        flush=True,
    )


def integrate(raw, seed, data=DATA):
    pad = read(data / f"pad_{seed}.npz")
    inputs = delivery(raw, seed, data)
    clock = inputs[0]
    np.testing.assert_array_equal(pad["positions"], clock[clock[:, 5] > 0, 1:4])
    np.testing.assert_array_equal(pad["xyz"], raw["xyz"][STATIONS])
    if (
        int(pad["seed"]) != seed
        or int(pad["per_site"]) != PER_SITE
        or int(pad["native_histories"]) != HISTORIES
    ):
        raise ValueError("unexpected delivery run")
    online = apply(
        *inputs, raw["initial"], raw["native"][0, :, :, 1][:, STATIONS], pad["native"][..., 1]
    )
    base = raw["reference"][:, :, STATIONS, :3].sum(-1)
    moving = pad["reference"][..., :3].sum(-1)
    g = np.stack([apply(*inputs, raw["initial"], b, p) for b, p in zip(base, moving, strict=True)])
    return clock, online, g


def counts(x):
    """Left-endpoint sum. The final state ends the last 1/60 s interval."""
    return x[..., :-1, :].sum(axis=-2) / RATE


def summary(data=DATA):
    raw = basis("near", data=data)
    online, geants = [], []
    for seed in SEEDS:
        clock, r, g = integrate(raw, seed, data)
        x, y = counts(r), counts(g)
        online.append(x)
        geants.append(y)
        print(
            "seed",
            seed,
            "duration, delivered MBq, end minus start (R W P) in cps",
            (len(clock) - 1) / RATE,
            clock[-1, 6] / 1e6,
            (r[:, -1] - r[:, 0]).round(3),
        )
        print("Expected counts (R,W,P), discard, instant, carry", x.round(2))
        print("Geant4 difference, carry minus instant", np.round(interval(y[:, 2] - y[:, 1]), 2))
    # Same wall and bin transport streams across trajectories. Average
    # trajectories *inside* each batch to retain this common variation.
    estimate = np.mean(online, axis=0)
    comparison = np.mean(geants, axis=0)
    print("Mean totals (R W P)", estimate.round(2))
    print("Geant4 mean, half widths", np.round(interval(comparison), 2))
    print("Carry minus instant", np.round(interval(comparison[:, 2] - comparison[:, 1]), 2))
    print("Difference to G4 carry, %", np.round(100 * (estimate / comparison[:, 2].mean(0) - 1), 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--binary", type=Path, help="run new pad transports with this Geant4 executable")
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if a.binary:
        raw = basis("near", data=a.data)
        for k in [a.seed] if a.seed else SEEDS:
            if (a.data / f"pad_{k}.npz").exists():
                integrate(raw, k, a.data)
                continue
            with TemporaryDirectory() as d:
                simulate(raw, k, a, Path(d))
    if not a.seed:
        summary(a.data)
