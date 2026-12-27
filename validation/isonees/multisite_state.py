"""Reconstruct the recorded updates without invoking the treatment or transport solvers."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
from multisite_layout import DISTURBED_LANES, GAP, PHASES, layout, rotation
from scipy.spatial.transform import Rotation


def angular(q):
    return Rotation.from_quat(np.asarray(q)[..., [1, 2, 3, 0]]).as_matrix()


def screen_error(plate, geometry):
    """Euclidean vertex discrepancy for the lead sheet, in metres."""
    (text,) = [r for r in geometry.splitlines() if r.startswith("oriented_lead ")]
    rec = np.array(text.split()[1:], float)
    signs = np.array(list(itertools.product([-1, 1], repeat=3)))
    transport = rec[:3] + (signs * rec[3:6]) @ rec[6:].reshape(3, 3)
    anchored = signs * [0.0002, 0.22, 0.35] + [0.0002, 0, 0.55]
    executed = plate[:3] + anchored @ angular(plate[3:]).T
    return float(np.linalg.norm(transport - executed, axis=1).max())


def point_in_footprint(tri, rays):
    """Does a recorded face have a pad ray through it at the admissible depth?

    Project each actual (possibly tilted) triangle into the pad frame. The
    check tests geometric support, not nearest-hit ordering or contact force.
    Allow 5 micrometres for world-coordinate floats and edge arithmetic.
    """
    tolerance = 5e-6
    half = np.array([0.085, 0.065])
    delta = 2 * half / (rays - 1)
    lower = np.ceil((tri[:, :, :2].min(axis=1) + half - tolerance) / delta).astype(int)
    upper = np.floor((tri[:, :, :2].max(axis=1) + half + tolerance) / delta).astype(int)
    lo = np.maximum(0, lower)
    hi = np.minimum(rays - 1, upper)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    v, w = b - a, c - a
    area = v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0]
    altitude = np.abs(area) / np.maximum.reduce(
        [np.linalg.norm(x[:, :2], axis=1) for x in (v, w, v - w)]
    )
    edge = tolerance / np.maximum(altitude, 1e-10)
    area = np.where(np.abs(area) > 1e-12, area, np.nan)
    mask = np.zeros(len(area), dtype=bool)
    for i, j in np.ndindex(*np.maximum((hi - lo + 1).max(0), 0)):
        du, dv = ((lo + [i, j]) * delta - half - a[:, :2]).T
        s = (du * w[:, 1] - dv * w[:, 0]) / area
        t = (v[:, 0] * dv - v[:, 1] * du) / area
        depth = a[:, 2] + s * v[:, 2] + t * w[:, 2]
        mask |= (
            (lo[:, 0] + i <= hi[:, 0])
            & (lo[:, 1] + j <= hi[:, 1])
            & (s >= -edge)
            & (t >= -edge)
            & (s + t <= 1 + edge)
            & (depth >= -0.018 - tolerance)
            & (depth <= 0.006 + tolerance)
        )
    return mask


def contact_check(data, info):
    """One contact credit per face per tick. Test the shared law by direct integration."""
    a = data["contacts"].reshape(-1, 13)
    h = data["hits"].astype(int)
    triangles = data["triangles"]
    n = len(triangles)
    if not len(a):
        return dict(credits=0, unsupported=0, residual_l1_bq=0.0)
    ids = np.repeat(np.arange(len(a)), a[:, -1].astype(int))
    if len(ids) != len(h) or (h < 0).any() or (h >= n).any():
        raise ValueError("inconsistent ray records")
    speed = 60 * np.linalg.norm(np.diff(a[:, 2:5], axis=0, prepend=a[:1, 2:5]), axis=1)
    if (speed[ids] > 0.35 + 1.0e-8).any() or (a[ids, 9] < 3).any() or (a[ids, 10] > 65).any():
        raise ValueError("credit without an eligible motion and load")
    offsets = angular(a[:, 5:9])
    misses = 0
    for start in range(0, len(h), 30000):
        sel = slice(start, start + 30000)
        pose = ids[sel]
        local = (triangles[h[sel]] - a[pose, None, 2:5]) @ offsets[pose]
        misses += np.count_nonzero(~point_in_footprint(local, info["rays"]))
    # Integrate in cumulative contact time, sorted once by face, retaining
    # within-face order across interruptions and the second sweep.
    order = np.argsort(h, kind="stable")
    sorted_faces, tick = h[order], ids[order]
    if ((np.diff(sorted_faces) == 0) & (np.diff(tick) == 0)).any():
        raise ValueError("duplicate credit")
    counts = np.bincount(h, minlength=n)
    rank = np.arange(len(h)) - np.repeat(counts.cumsum() - counts, counts)
    eligible = np.maximum(0, np.minimum(1, rank + 1 - info.get("minimum_dwell", 0.4) * 60))
    exposure = eligible * np.maximum(0.15, 1 - speed[tick] / 0.35) / 60
    differences = []
    for at, residue in zip(data["stamp"], data["residual"], strict=True):
        use = a[tick, 0] <= at
        seconds = np.bincount(sorted_faces[use], exposure[use], minlength=n)
        result = data["initial"] * np.exp(-info["kappa"] * data["efficiency"] * seconds)
        differences.append(abs(result - residue).sum())
    return dict(credits=len(h), unsupported=int(misses), residual_l1_bq=max(differences))


def rooms(xy):
    """Room identity of the measured center. Passages are left unassigned."""
    xy = np.asarray(xy)
    room = np.zeros(xy.shape[:-1], int)
    areas = [(-6, 6, -4, 4), (9.5, 14.5, -2.5, 3.5), (7.5, 14.5, 5, 10), (17, 22, 5, 10)]
    for i, (left, right, south, north) in enumerate(areas, 1):
        inside = (
            (xy[..., 0] > left) & (xy[..., 0] < right) & (xy[..., 1] > south) & (xy[..., 1] < north)
        )
        room[inside] = i
    return room


def room_use(poses, readings):
    # Height is the root of the actual screen, not the robot hand. Exclude
    # the parked and settled states to distinguish moving through a room
    # from just storing an object there.
    chassis = rooms(poses[:, 4:6])
    screen = rooms(poses[:, 7:9])
    raised = poses[:, 9] > 0.05
    route = [k for k, _ in itertools.groupby(screen[raised & (screen > 0)])]
    delta = np.diff(poses[:, 4:6], axis=0)
    distance = np.linalg.norm(delta, axis=1)
    carry = raised[:-1] & raised[1:]
    heading = poses[:-1, 6]
    along = delta[:, 0] * np.cos(heading) + delta[:, 1] * np.sin(heading)
    # The track is sampled every 0.1 s. Separate in-place pivots from
    # transport to describe heading, without changing the motion criteria.
    moving = carry & (distance >= 0.008)
    forward = moving & (along >= distance * np.cos(np.deg2rad(30)))
    return dict(
        chassis_rooms=len(set(chassis) - {0}),
        screen_route=">".join(map(str, route)),
        loaded_m=distance[carry].sum(),
        loaded_moving_m=distance[moving].sum(),
        loaded_forward_m=distance[forward].sum(),
        survey_windows_in_service=int((rooms(readings[:, :, 1:3]) == 3).all(1).sum()),
    )


def verify(data, info):
    site = layout(info["layout"]["code"], info["layout"]["pilot"])
    windows = info["windows"]
    labels = [w["stage"] for w in windows]
    if info["outcome"] == "complete" and tuple(labels) != PHASES:
        raise ValueError("phase mismatch")
    np.testing.assert_array_equal(site.xyz, data["probes"])
    n = len(site.monitors)
    if info["monitors"] != list(site.monitors):
        raise ValueError("monitor order changed")
    states = data["readings"].reshape(len(labels), 21, -1)
    np.testing.assert_array_equal(np.diff(states[:, :, 0], axis=1), 60)
    if (states[:-1, -1, 0] >= states[1:, 0, 0]).any():
        raise ValueError("survey overlap")
    np.testing.assert_array_equal(states[:, 10, 0], data["stamp"])
    np.testing.assert_array_equal(states[:, 10, 1:4], data["station"])
    np.testing.assert_array_equal(states[:, 10, 5 : 5 + n], data["live"])
    np.testing.assert_array_equal(states[:, 10, -7:], data["plate"])
    observed = [row["expected"] for row in windows]
    predicted = np.einsum("i,kij->kj", [0.5] + [1.0] * 19 + [0.5], states[:, :, 4 : 5 + n])
    np.testing.assert_allclose(observed, predicted, atol=1e-7, rtol=0)
    p = data["poses"]
    if (
        not np.isfinite(p).all()
        or not np.isfinite(states).all()
        or (p[:, -3:] < -1e-6).any()
        or not np.all(np.diff(p[:, 0]) == 6)
    ):
        raise ValueError("invalid trajectory or inventory")
    np.testing.assert_allclose(p[:, -3:].sum(1), 20e6, rtol=0, atol=1e-4)
    np.testing.assert_allclose(info["mass"], 2.5294736, rtol=0, atol=1e-6)
    max_origin = max_center = 0.0
    centers = data["triangles"].mean(1)
    for i, (src, size) in enumerate(zip(data["sources"], data["sizes"], strict=True)):
        groups = dict(zip(info["paths"], np.split(src, size.cumsum()[:-1]), strict=True))
        wall = groups["/World/DeconWorkSurface"]
        max_origin = max(max_origin, np.linalg.norm(wall[:, :3] - centers, axis=1).max())
        np.testing.assert_array_equal(data["residual"][i], wall[:, 3])
        if info.get("exchange") != "two-bay":
            raise ValueError("expected two physical cartridges")
        active = [wall[:, 3].sum()]
        for name, pose in zip(("CartridgeA", "CartridgeB"), data["cartridges"][i], strict=True):
            origin = pose[:3] + angular(pose[3:]) @ [0.0, 0.0, -0.020]
            amounts = []
            for label in ("RetainedActivity", "StoredActivity"):
                point = groups[f"/World/{name}/{label}"][0]
                np.testing.assert_allclose(point[:3], origin, atol=1e-6, rtol=0)
                if point[3] < 0:
                    raise ValueError("negative cartridge activity")
                amounts.append(point[3])
            if amounts[0] and amounts[1]:
                raise ValueError("duplicated activity between held and stored")
            if amounts[0]:
                np.testing.assert_allclose(origin, states[i, 10, -10:-7], atol=1e-6, rtol=0)
            active.extend(amounts)
        if len(active) != 5 or "/World/DecontaminationWaste" in groups:
            raise ValueError("untracked storage")
        if labels[i] in ("initial", "stored", "shield", "final") and (
            active[1] or active[3] or abs(data["lid_travel"][i]) > 0.001
        ):
            raise ValueError("unexpected open or incomplete storage")
        np.testing.assert_allclose(sum(active), 20e6, atol=1e-4, rtol=0)
        max_center = max(max_center, screen_error(data["plate"][i], data["geometry"][i]))
    for i, (command, target) in enumerate(data["commands"]):
        shift = np.zeros_like(command)
        if info["branch"] == "contact" and i == 0:
            shift[: 2 * DISTURBED_LANES] = -GAP * rotation(site.yaw)[:, 0]
        np.testing.assert_allclose(target - command, shift, atol=1e-12, rtol=0)
    return dict(
        **contact_check(data, info),
        **(room_use(p, states) if site.code in ("A", "F") else {}),
        origin_um=max_origin * 1e6,
        vertex_um=max_center * 1e6,
        fresh_cps=np.abs(data["fresh"] - data["live"]).max(),
        max_balance_bq=info["max_balance_bq"],
        midpoint_cps=np.abs(predicted[:, 1:] / 20 - data["live"]).max(),
        station_drift_mm=1000 * np.linalg.norm(np.ptp(states[:, :, 1:4], axis=1), axis=1).max(),
        plate_drift_mm=1000 * np.linalg.norm(np.ptp(states[:, :, -7:-4], axis=1), axis=1).max(),
    )


if __name__ == "__main__":
    import sys

    for filename in sys.argv[1:]:
        with np.load(Path(filename), allow_pickle=False) as record:
            print(filename, verify(record, json.loads(record["info"].item())))
