"""Independent reference solutions on a planar, unobstructed, irregular deposit.

The prescribed test uses intervals, without ray casts or sampled visits.
The optional cross-check of past robot motions is a separate calculation
conditional on pad poses and forces. No solver or removal code is imported.
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRACES = HERE / "extension/dock_transfer"
SEEDS = (1103, 1109, 1117, 1123, 1129, 1151)
# VALID intervals in seconds, independent of the stepping code's low-load logic.
INTERVALS = {
    "continuous": [(0.0, 8.0)],
    "early": [(0.0, 1.0), (3.0, 8.0)],
    "late": [(0.0, 5.0), (7.0, 8.0)],
    "unloaded": [],
    "early1": [(0, 1.5), (2.5, 8)],
    "late1": [(0, 5.5), (6.5, 8)],
    "early3": [(0, 0.5), (3.5, 8)],
    "late3": [(0, 4.5), (7.5, 8)],
}


def straight(sites, initial, valid, frequency=None):
    """Continuous times or the exact number of midpoints via interval endpoints."""
    y, z = sites[:, 1:].T
    enter = (y - 0.065 - 0.44) / 0.09
    leave = (y + 0.065 - 0.44) / 0.09
    dwell = np.zeros_like(y)
    for start, end in valid:
        low, high = np.maximum(enter, start), np.minimum(leave, end)
        if frequency is not None:
            # [start,end) midpoints at (k+1/2)/f. Inclusive pad edges
            # are handled separately from the half-open load interval.
            low = np.ceil(low * frequency - 0.5) / frequency
            high = (
                np.minimum(np.floor(leave * frequency + 0.5), np.ceil(end * frequency - 0.5))
                / frequency
            )
        dwell += np.maximum(high - low, 0)
    dwell[(z < 1.065) | (z > 1.235)] = 0
    effective = np.maximum(0, dwell - 0.4) * (1.0 - 0.09 / 0.35)
    residual = initial * np.exp(-0.9 * 0.86 * effective)
    return dwell, effective, residual


def coefficients(seed, n):
    """Reconstruct the specified synthetic material input, not fitted from outcomes."""
    stream = np.random.default_rng(seed)
    common = 0.75 * stream.standard_normal()
    noise = np.sqrt(1 - 0.75**2) * stream.standard_normal(n)
    return np.clip(0.86 + 0.08 * (common + noise), 0.05, 1.0)


def from_frames(sites, initial, efficiency, poses, loads):
    """Integrate each face's set of admissible instants from geometry alone.

    For a flat wall with no intervening equipment, transform the face into
    pad coordinates. Discard the first 24 qualifying samples per face before
    the speed-weighted sum. Do not use accepted hits, reported speed, dwell,
    exposure, inventory, or a simulator validity flag in this calculation.
    """
    np.testing.assert_array_equal(loads[:, 0], loads[0, 0] + np.arange(len(poses)))
    if not np.isfinite(poses).all() or not np.isfinite(loads).all():
        raise ValueError("incomplete pose or force record")
    centers = poses[:, 3, :3]
    speed = 60 * np.linalg.norm(np.diff(centers, axis=0, prepend=centers[:1]), axis=1)
    rotation = poses[:, :3, :3]
    cosines = rotation[:, 2, 0]
    active = (
        (loads[:, 1] >= 3)
        & (loads[:, 2] <= 65)
        & (speed <= 0.35)
        & (cosines >= np.cos(np.deg2rad(25)))
    )
    frames = rotation[active]
    origin = centers[active]
    weights = np.maximum(0.15, 1 - speed[active] / 0.35) / 60
    dwell = np.empty_like(initial)
    exposure = np.empty_like(initial)
    for begin in range(0, len(initial), 128):
        idx = slice(begin, begin + 128)
        points = sites[idx][None, :, :] - origin[:, None, :]
        relative = points @ frames.transpose(0, 2, 1)
        inside = (
            (abs(relative[..., 0]) <= 0.085)
            & (abs(relative[..., 1]) <= 0.065)
            & (relative[..., 2] >= -0.018)
            & (relative[..., 2] <= 0.006)
        )
        dwell[idx] = inside.sum(axis=0) / 60
        paid = inside & (inside.cumsum(axis=0, dtype=np.int32) > 24)
        exposure[idx] = weights @ paid
    return dwell, exposure, initial * np.exp(-0.9 * efficiency * exposure)


def main(out):
    out.mkdir(exist_ok=True, parents=True)
    with np.load(TRACES / "left_1103.npz") as f:
        triangles, initial = f["triangles"], f["initial"]
    sites = triangles.mean(axis=1)
    if initial.shape != (3976,) or np.any(initial <= 0) or np.any(~np.isfinite(sites)):
        raise ValueError("invalid active mesh")
    np.testing.assert_allclose(sites[:, 0], 14.39, atol=1e-6, rtol=0)
    np.testing.assert_allclose(initial.sum(), 20e6)
    data = dict(sites=sites, initial=initial, names=list(INTERVALS), seeds=SEEDS)
    for name, intervals in INTERVALS.items():
        for hz in (None, 60, 120, 240):
            values = straight(sites, initial, intervals, hz)
            data[f"{name}_{hz or 'exact'}"] = np.array(values)
    for seed in SEEDS:
        eta = coefficients(seed, len(initial))
        for side in ("left", "right"):
            name = f"{side}_{seed}"
            with np.load(TRACES / f"{name}.npz") as f:
                np.testing.assert_array_equal(triangles, f["triangles"])
                np.testing.assert_array_equal(initial, f["initial"])
                data[name] = np.array(
                    from_frames(sites, initial, eta, f["pad_frames"], f["treatment"][:, [0, 2, 3]])
                )
    temp = out / "analytic.part.npz"
    np.savez_compressed(temp, **data)
    temp.replace(out / "analytic.npz")
    print("Computed reference inventories without activity updates or photon responses.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
