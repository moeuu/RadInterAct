"""Compare the screen carrier in the GUI with actual PhysX wheel motion.

Use 0.5 s nonoverlapping windows within uninterrupted loaded motor commands.
The optical test reads the right-front index from the recording. It does
not use a rendered velocity text field or the angle of a commanded wheel.
"""

from __future__ import annotations

import json
import subprocess
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from multisite_state import verify
from radcounter.isaac.robot.mecanum import WHEEL_KINEMATICS
from wheel_observer import NAMES

STEP = 1 / 60


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def recovery_angle(rgb):
    """Clockwise angle in the right-front camera, measured from 12 o'clock.

    Input is a 164x164 crop about the hub. The bright yellow witness line
    is rigidly mounted on the hub. The center disk is neutral gray. Exclude
    the chassis skirt, which lies outside the wheel crop.
    """
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    y, x = np.ogrid[: rgb.shape[0], : rgb.shape[1]]
    disk = (red > 141) & (abs(green - red) < 16) & (abs(blue - red) < 21)
    disk &= (x - 82) ** 2 + (y - 82) ** 2 <= 22**2
    if disk.sum() < 80:
        return np.nan
    cy, cx = np.mean(np.nonzero(disk), axis=1)
    d2 = (x - cx) ** 2 + (y - cy) ** 2
    mark = (red > 102) & (red - blue > 48) & (green - blue > 22) & (d2 > 16**2) & (d2 < 68**2)
    if mark.sum() < 55:
        return np.nan
    my, mx = np.mean(np.nonzero(mark), axis=1)
    if not 22 < np.hypot(mx - cx, my - cy) < 58:
        return np.nan
    return np.arctan2(mx - cx, cy - my)


def marker_track(movie, rects, first, last):
    """Read optical samples at their original frame timestamps, without interpolation."""
    x, y = rects[2, :2].astype(int) - rects[0, :2].astype(int)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "3",
        "-filter_threads",
        "2",
        "-ss",
        f"{first / 30:.9f}",
        "-i",
        str(movie),
        "-vf",
        f"crop=164:164:{x + 122}:{y + 36}",
        "-frames:v",
        str(last - first + 1),
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    result = []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        while frame := proc.stdout.read(164 * 164 * 3):
            result.append(recovery_angle(np.frombuffer(frame, np.uint8).reshape(164, 164, 3)))
        if proc.wait() or len(result) != last - first + 1:
            raise ValueError("unexpected video duration")
    return np.array(result)


def blocks(ticks, samples, width):
    """Indices of complete windows. Never cross an idle period or a load change."""
    idx = np.flatnonzero(samples)
    if len(idx) == 0:
        return np.empty((0, width + 1), int)
    runs = np.split(idx, np.flatnonzero(np.diff(ticks[idx]) != 1) + 1)
    starts = np.concatenate([run[:-width:width] for run in runs])
    return starts[:, None] + np.arange(width + 1)


def check_marker(d, movie):
    ticks = d["wheels"][:, 0].astype(int)
    loaded = d["wheels"][:, 1] == 1
    frame_ticks = d["camera"][:, 0].astype(int)
    indices = np.flatnonzero(
        (frame_ticks >= ticks[loaded].min()) & (frame_ticks <= ticks[loaded].max())
    )
    if np.any(np.diff(frame_ticks[indices]) != 2):
        raise ValueError("missing or repeated frame while driving")
    start = indices[0]
    optical = marker_track(movie, d["rects"], start, indices[-1])
    lookup = np.searchsorted(ticks, frame_ticks[indices])
    mask = loaded[lookup] & (ticks[lookup] == frame_ticks[indices])
    # Reject even a one-tick gap in a 30-tick test interval.
    good = mask & np.isfinite(optical)
    phase = wrap(optical - d["joint_angles"][lookup, 1])
    ends = blocks(ticks, loaded, 30)[:, [0, -1]]
    frame = np.searchsorted(frame_ticks[indices], ticks[ends])
    frame = frame[(frame[:, -1] < len(lookup))]
    valid = good[frame].all(axis=1) & (np.diff(lookup[frame], axis=1)[:, 0] == 30)
    frame = frame[valid]
    hub = wrap(np.diff(d["joint_angles"][lookup[frame], 1], axis=1)[:, 0])
    seen = wrap(np.diff(optical[frame], axis=1)[:, 0])
    test = (abs(hub) >= np.deg2rad(15)) & (abs(hub) < np.deg2rad(160))
    if not test.any():
        raise ValueError("could not identify the wheel in motion")
    return dict(
        first_frame=int(start),
        last_frame=int(indices[-1]),
        matched_frames=int(mask.sum()),
        measured_frames=int(good.sum()),
        angle_p95_deg=float(np.rad2deg(np.quantile(abs(phase[good]), 0.95))),
        windows=int(test.sum()),
        opposite=int(np.sum((hub[test] * seen[test]) <= 0)),
        rotation_error_p95_deg=float(
            np.rad2deg(np.quantile(abs(wrap(hub[test] - seen[test])), 0.95))
        ),
    )


def check_motion(d, hz=60):
    """Positions and angles are logged at 60 Hz, impulses at the last substep."""
    q = d["wheels"]
    tick = q[:, 0].astype(int)
    angle = d["joint_angles"]
    obs = d["traction"]
    if angle.shape != (len(tick), 52) or not np.all(np.diff(tick) > 0):
        raise ValueError("invalid joint stream")
    valid = q[:, 1] == 1
    np.testing.assert_array_equal(tick[valid], obs[:, 0])
    np.testing.assert_array_equal(tick[valid], d["hub_z"][:, 0])
    if not all(np.isfinite(x).all() for x in (q, angle, obs, d["hub_z"])):
        raise ValueError("nonfinite wheel data")
    # Body motion from measured positions, not the commanded twist.
    x, y, theta = np.diff(q[:, 2:5], axis=0).T
    theta = wrap(theta)
    heading = q[:-1, 4] + theta / 2
    c, s = np.cos(heading), np.sin(heading)
    real = np.column_stack((x * c + y * s, y * c - x * s, theta))
    rotation = wrap(np.diff(angle, axis=0))
    inferred = rotation[:, :4] @ np.linalg.pinv(WHEEL_KINEMATICS).T
    each = blocks(tick, valid, 30)
    body = real[each[:, :-1]].sum(axis=1)
    roll = inferred[each[:, :-1]].sum(axis=1)
    hubs = rotation[each[:, :-1], :4].sum(axis=1)
    translating = np.linalg.norm(body[:, :2], axis=1) >= 0.04
    pivot = (abs(body[:, 2]) >= np.deg2rad(2.5)) & (np.linalg.norm(body[:, :2], axis=1) < 0.01)
    straight = translating & (abs(body[:, 2]) < np.deg2rad(2.5)) & (body[:, 0] >= 0.04)
    reverse = translating & (abs(body[:, 2]) < np.deg2rad(2.5)) & (body[:, 0] <= -0.04)
    side = (
        (abs(body[:, 1]) >= 0.01) & (abs(body[:, 0]) < 0.005) & (abs(body[:, 2]) < np.deg2rad(2.5))
    )
    toward = np.sign(body[pivot, 2, None]) * np.array([-1, 1, -1, 1])
    diagonal = np.sign(body[side, 1, None]) * np.array([-1, 1, 1, -1])
    # A single solver tick may include a drive reversal at roller hand-off.
    # Keep the instantaneous signs distinct from finite rotation increments.
    samples = each[straight, :-1].reshape(-1)
    lateral_error = np.linalg.norm(body[side, :2] - roll[side, :2], axis=1)
    cont = valid[1:] & valid[:-1] & (np.diff(tick) == 1)
    dist = np.linalg.norm(roll[translating, :2] - body[translating, :2], axis=1)
    relative = (roll[translating, :2] * body[translating, :2]).sum(axis=1)
    err = abs(roll[pivot, 2] - body[pivot, 2])
    contact = obs[:, 1:].reshape(len(obs), 4, 4)
    normal = contact[:, :, 0]
    weight = normal.sum(axis=1)
    if not weight.any() or not (normal.sum(axis=0) > 0).all():
        raise ValueError("missing wheel contact impulses")
    vt = contact[:, :, 1].sum(axis=1) / np.where(weight > 0, weight, 1)
    # Avoid diluting speed discrepancies with a stationary gripper operation.
    turning = abs(q[valid, 14]) >= np.deg2rad(5)
    moving = np.hypot(*q[valid, 12:14].T) >= 0.08
    speed = vt[(turning | moving) & (weight > 0)]
    # Compare sums over the same windows. This is an odometry discrepancy,
    # not the material slip speed of the passive rollers at ground contact.
    distances = {}
    for key, chosen, axis in (
        ("forward_m", straight, 0),
        ("turn_rad", pivot, 2),
        ("lateral_m", side, 1),
    ):
        observed = float(abs(body[chosen, axis]).sum())
        ideal = float(abs(roll[chosen, axis]).sum())
        distances[key] = dict(
            observed=observed,
            no_slip=ideal,
            shortfall_fraction=1 - observed / ideal if ideal else None,
        )
    return dict(
        order=NAMES,
        physical_hz=hz,
        windows=len(each),
        displacement=distances,
        ticks=int(valid.sum()),
        hub_abs_rad=abs(rotation[cont, :4]).sum(0).tolist(),
        passive_rollers_moving=int((abs(rotation[cont, 4:]).sum(0) > 0.01).sum()),
        advancing_windows=int(straight.sum()),
        four_hubs_forward=int((hubs[straight] > 0).all(axis=1).sum()),
        brief_nonforward_hub_ticks=int((q[samples, 8:12] <= 0).any(axis=1).sum()),
        forward_ticks=len(samples),
        reverse_windows=int(reverse.sum()),
        four_hubs_reverse=int((hubs[reverse] < 0).all(axis=1).sum()),
        lateral_windows=int(side.sum()),
        hubs_in_lateral_pattern=int((hubs[side] * diagonal > 0).all(axis=1).sum()),
        lateral_opposite=int((body[side, 1] * roll[side, 1] <= 0).sum()),
        lateral_error_p95_mm=(
            float(np.quantile(lateral_error, 0.95) * 1000) if len(lateral_error) else None
        ),
        translation_windows=int(translating.sum()),
        translation_opposite=int((relative <= 0).sum()),
        travel_error_p95_mm=float(np.quantile(dist, 0.95) * 1000) if len(dist) else None,
        pivot_windows=int(pivot.sum()),
        pivot_opposite=int((body[pivot, 2] * roll[pivot, 2] <= 0).sum()),
        hubs_in_turn_pattern=int(((hubs[pivot] * toward) > 0).all(axis=1).sum()),
        yaw_error_p95_deg=float(np.rad2deg(np.quantile(err, 0.95))) if len(err) else None,
        support_ticks=(normal > 0).sum(axis=0).tolist(),
        no_support_ticks=int((weight == 0).sum()),
        contact_depth_max_mm=float(-1000 * contact[:, :, 2].min()),
        hub_height_mm=[float(1000 * f(d["hub_z"][:, 1:])) for f in (np.min, np.max)],
        mean_load_n=(normal.mean(axis=0) * hz).tolist(),
        moving_slip_speed_mm_s=(np.quantile(speed, [0.5, 0.95, 1.0]) * 1000).tolist()
        if len(speed)
        else None,
    )


def group_motion(p, start):
    """Sustained turns and lateral alignment at the recorded 10 Hz cadence."""
    delta = np.diff(p[:, 4:7], axis=0)
    yaw = wrap(delta[:, 2])
    t = (p[:, 0] - start) * STEP
    a = p[:-1, 6] + yaw / 2
    c, s = np.cos(a), np.sin(a)
    x, y = delta[:, :2].T
    along = c * x + s * y
    lateral = -s * x + c * y
    load = (p[:-1, 9] > 0.05) & (p[1:, 9] > 0.05)
    result = {}
    # Join the brief troughs in speed within a maneuver. Include the
    # intervening displacement, with no removal of the braking portion.
    for name, sel in (
        ("turn", abs(yaw) >= np.deg2rad(0.5)),
        ("side", (np.hypot(x, y) >= 0.002) & (abs(lateral) > abs(along))),
        ("back", (np.hypot(x, y) >= 0.002) & (-along > abs(lateral))),
    ):
        good = np.flatnonzero(sel & load)
        result[name] = []
        for span in np.split(good, np.flatnonzero(np.diff(good) > 4) + 1):
            if len(span) < 4:
                continue
            lo, hi = span[0], span[-1] + 1
            distance = np.linalg.norm(p[lo : hi + 1, 4:6] - p[lo, 4:6], axis=1)
            result[name].append(
                dict(
                    start_s=round(float(t[lo]), 2),
                    end_s=round(float(t[hi]), 2),
                    angle_deg=float(np.degrees(yaw[lo:hi].sum())),
                    max_radius_m=float(max(distance)),
                    forward_m=float(along[lo:hi].sum()),
                    lateral_m=float(lateral[lo:hi].sum()),
                )
            )
    return result


def compare_steps(files):
    """Compare loaded drives at the same command frequency, outside the main study."""
    outputs = []
    base = None
    for file in files:
        with np.load(file) as trial:
            d = dict(trial)
        info = json.loads(d["info"].item())
        group = [info[k] for k in ("scene", "seed", "start", "survey", "mass")]
        if base is None:
            base = group
        if group != base or info["commands_hz"] != 60 or info["hz"] not in (60, 120, 240):
            raise ValueError("different loaded-route conditions")
        trajectory = d["trajectory"]
        np.testing.assert_array_equal(trajectory[:, 0], np.arange(len(trajectory)))
        outputs.append(
            dict(
                hz=info["hz"],
                placed=info["placed"],
                placement_error_m=info["error_m"],
                reason=info["reason"],
                duration_s=len(trajectory) * STEP,
                motion=check_motion(d, info["hz"]),
            )
        )
    return outputs


def carried_pose(d):
    """Screen relative to the moving base over filmed loaded drive ticks only."""
    ticks = d["wheels"]
    p = d["camera"]
    p = p[np.isin(p[:, 0], ticks[ticks[:, 1] == 1, 0])]
    if not len(p) or not np.isfinite(p[:, 4:14]).all():
        raise ValueError("missing loaded chassis and screen poses")
    # The recorded orientation uses wxyz. Evaluate the local positive X and
    # Z axes, avoiding a false jump when the quaternion changes sign.
    q = p[:, 10:14]
    norm = np.linalg.norm(q, axis=1)
    np.testing.assert_allclose(norm, 1, atol=1e-5)
    w, x, y, z = (q / norm[:, None]).T
    yaw = np.arctan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))
    rel = np.rad2deg(wrap(yaw - p[:, 6]))
    tilt = np.rad2deg(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))
    radius = np.linalg.norm(p[:, 7:9] - p[:, 4:6], axis=1)
    return dict(
        frames=len(p),
        height_m=[float(p[:, 9].min()), float(p[:, 9].max())],
        horizontal_offset_m=[float(radius.min()), float(radius.max())],
        yaw_relative_deg=[float(rel.min()), float(rel.max())],
        max_tilt_deg=float(tilt.max()),
    )


def compare_recording(data, original, movie):
    info = json.loads(data["info"].item())
    meta = json.loads(original["info"].item())
    for key in ("layout", "seed", "branch", "rays", "monitors", "seeds", "count_seed", "histories"):
        if info[key] != meta[key]:
            raise ValueError("recording conditions differ at " + key)
    checks = verify(data, info)
    frame = data["camera"]
    if (np.diff(frame[:, 0]) != 2).any() or frame[0, 0] != info["events"][0][1]:
        raise ValueError("missing GUI frames")
    meta_frames = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames,r_frame_rate,width,height",
            "-of",
            "json",
            str(movie),
        ]
    )
    fmt = json.loads(meta_frames)["streams"][0]
    if (
        int(fmt["nb_frames"]) != len(frame)
        or fmt["r_frame_rate"] != "30/1"
        or (fmt["width"], fmt["height"]) != tuple(data["rects"][0, 2:])
    ):
        raise ValueError("movie and recorded frame ticks differ")
    # A repeated seed is an illustration, not another trial in the main table.
    same = {
        key: bool(np.array_equal(data[key], original[key])) for key in original if key != "info"
    }
    result = dict(
        outcome=info["outcome"],
        duration_s=info["duration"],
        frames=len(frame),
        sight_line_warnings=int((frame[:, -1] == 0).sum()),
        same_as_reference_run=same,
        same_survey_windows=info["windows"] == meta["windows"],
        checks=checks,
        motion=check_motion(data),
        optical=check_marker(data, movie),
        screen=carried_pose(data),
        sections=group_motion(data["poses"], frame[0, 0]),
    )
    if "panel_z" in data:
        np.testing.assert_array_equal(data["panel_z"][:, 0], data["traction"][:, 0])
        clearance = data["panel_z"][:, 1:] * 1000
        result["min_side_clearance_mm"] = clearance.min(axis=0).tolist()
        result["median_side_clearance_mm"] = np.median(clearance, axis=0).tolist()
    if "patch_motion" in data:
        patches = data["patch_motion"]
        wheels = data["wheels"]
        rows = np.searchsorted(wheels[:, 0], patches[:, 0])
        np.testing.assert_array_equal(wheels[rows, 0], patches[:, 0])
        driving = (abs(wheels[rows, 14]) >= np.deg2rad(5)) | (
            np.hypot(*wheels[rows, 12:14].T) >= 0.08
        )
        result["roller_displacement_rate_mm_s"] = (
            np.quantile(patches[driving, 1], [0.50, 0.95, 1.0]) * 1000
        ).tolist()
    if "labels" in data:
        labels = data["labels"]
        if len(labels) != len(frame):
            raise ValueError("missing task labels")
        changes = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1]
        result["display_transitions"] = [
            [round(float((frame[i, 0] - frame[0, 0]) / 60), 2), str(labels[i])] for i in changes
        ]
    return result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("recording", type=Path)
    cli.add_argument("original", type=Path)
    cli.add_argument("movie", type=Path)
    cli.add_argument("--steps", type=Path, nargs="+", help="Optional loaded-drive checks")
    args = cli.parse_args()
    with np.load(args.recording) as rec, np.load(args.original) as base:
        results = compare_recording(dict(rec), base, args.movie)
    if args.steps:
        results["step_study"] = compare_steps(args.steps)
    print(json.dumps(results, indent=2, allow_nan=False, default=lambda a: a.item()))
