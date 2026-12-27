"""Simulator-independent state helpers for operator robot monitoring."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from radcounter.core.system_profiles import ResolvedSystemSelection

MONITOR_UPDATE_HZ = 12.0


def target_name(path: str, display_name: str | None = None) -> str:
    """Prefer operator names over internal USD identifiers."""
    if path == "/World/DeconWorkSurface":
        return "Wall treatment area"
    if display_name and display_name.strip():
        return display_name.strip()
    return {
        "/World/HiddenContaminatedDrum": "Drum",
        "/World/MovableObstacle": "Movable barrier",
        "/World/LeadShield": "Lead screen",
        "/World/DisposalZone": "Waste storage",
    }.get(path, path.rsplit("/", 1)[-1])


def scene_beacons(snapshots, active_robot_id, camera_mode):
    """Keep the active chassis and arm unobstructed in the close-up views."""
    if camera_mode in {"follow", "work", "onboard"}:
        return tuple(item for item in snapshots if item["robot_id"] != active_robot_id)
    return snapshots


def frame_navigation(route, target, view, half_width, aspect):
    """Clip world-space guidance to the image, even if the overlay covers the black bars."""
    matrix = np.asarray(view)[:, :3]  # USD view transforms use row vectors and look down -Z.

    def sides(points):
        x, y, z = (np.asarray(points) @ matrix[:3] + matrix[3]).T
        w = -z * half_width
        h = w / aspect
        return np.stack((w + x, w - x, h + y, h - y, -z - 0.03), axis=-1)

    if target is not None:
        # The waypoint and the base of its label must both be inside the image.
        label = np.asarray(target) + (0, 0, 0.45)
        if np.any(sides([target, label]) < 0):
            target = None
    if len(route) < 2:
        return (), target
    distances = sides(route)
    if (distances >= 0).all():
        return route, target
    # Keep the first visible run. Connecting separate fragments across an
    # off-camera bend would suggest a shortcut that the robot never takes.
    visible = []
    for i, (a, b) in enumerate(zip(distances[:-1], distances[1:], strict=True)):
        if visible and (a < 0).any():
            break
        if np.any((a < 0) & (b < 0)):
            continue
        enter, exit_ = a < 0, b < 0
        lo = np.max(a[enter] / (a - b)[enter], initial=0.0)
        hi = np.min(a[exit_] / (a - b)[exit_], initial=1.0)
        if lo >= hi:
            continue
        start = np.asarray(route[i])
        leg = np.asarray(route[i + 1]) - start
        if not visible:
            visible.append(tuple(start + lo * leg))
        visible.append(tuple(start + hi * leg))
        if hi < 1.0:
            break
    return tuple(visible), target


def viewport_route(position, route_m, mode, phase, progress):
    """Keep floor clearance out of the 3D wrist path and retire finished strokes."""
    if phase in {"complete", "retreating", "failed", "partial", "idle"} or not route_m:
        return ()
    overview = mode in {"free", "overview"}
    if phase == "navigating" or phase.startswith("loaded_"):
        points = route_m if overview else upcoming_route(position, route_m)
        return tuple((x, y, z + 0.18) for x, y, z in points)
    if phase in {"decontaminating", "approaching"}:
        if mode != "work" and not overview:
            return ()
        done = int(round(progress * len(route_m))) if phase == "decontaminating" else 0
        return () if done >= len(route_m) else route_m[max(0, done - 1) :]
    return route_m if overview else ()


def photon_model_text(configuration: Any) -> str:
    """Summarize declared settings without inspecting hidden emitters or activities."""
    model = configuration.buildup_model
    labels = []
    if len(configuration.isotopes) == 1:
        labels.append(next(iter(configuration.isotopes)))
    cuts = {float(d.energy_bin_edges_keV[0]) for d in configuration.detectors.values()}
    if len(cuts) == 1 and min(cuts) > 0:
        labels.append(f"cut {min(cuts):g} keV")
    if model.model_name == "multiple_scatter":
        if getattr(configuration, "direct_fit", False):
            labels.append(f"Scatter · {model.histories:,}+ · Direct fit")
        else:
            labels.append(f"Scatter · min {model.histories:,} histories/line")
    elif model.model_name == "uncollided":
        labels.append("Uncollided · finite aperture" if model.probe_radius_m else "Uncollided")
    elif model.model_name == "primary_only":
        labels.append("Primary photons only")
    else:
        labels.append("Calibrated photon buildup")
    return " · ".join(labels)


def archived_observations(view):
    """Keep each acquisition intact, even for an untimed snapshot."""
    selected = ()
    newest = -math.inf
    expected = set()
    for key in ("measurement", "verification"):
        rows = view.get(key) or ()
        if not rows or not all(isinstance(r, Mapping) for r in rows):
            continue
        paths = {r.get("detector_path") or r.get("detector_id") for r in rows}
        windows = {
            (r.get("started_sim_s"), r.get("completed_sim_s"), r.get("duration_s"))
            for r in rows
        }
        if (
            len(paths) != len(rows) or not all(paths) or len(windows) != 1
            or not all(r.get("complete", True) for r in rows) or not expected <= paths
        ):
            continue
        _, end, _ = windows.pop()
        timestamp = -math.inf if end is None else float(end)
        if timestamp >= newest:
            selected, newest, expected = rows, timestamp, paths
    return selected


def observed_counter_text(records, *, all_detectors=False):
    """Display only public observations from the most recent complete window."""
    labels = {
        "/World/DetectorStations/RemoteDeconRoom": "Work area R",
        "/World/DetectorStations/NorthWest": "Storage W",
        "/World/DetectorStations/WallMonitor": "Beside wall",
        "/World/DetectorStations/RecoveryMonitor": "Above wipes",
        "/World/DetectorStations/Protected": "Protected P",
    }
    by_time = {}
    for row in records:
        if not isinstance(row, Mapping) or not row.get("complete", True):
            continue
        path = row.get("detector_path") or row.get("detector_id")
        duration = row.get("duration_s")
        counts = row.get("counts")
        if counts is None and "counts_per_bin" in row:
            counts = sum(row["counts_per_bin"])
        if not path or counts is None or not duration or duration <= 0:
            continue
        end = row.get("completed_sim_s")
        key = (float("-inf") if end is None else float(end), float(duration))
        by_time.setdefault(key, {})[path] = int(counts)
    if not by_time:
        return ""
    end, duration = max(by_time)
    observed = by_time[end, duration]
    order = [name for name in labels if name in observed]
    order.extend(p for p in observed if p not in labels)
    title = f"Last observation   /   {duration:g} s"
    if math.isfinite(end):
        title += f"   /   t = {end:.1f} s"
    lines = [title]
    limit = 3 if "/World/DetectorStations/Protected" in observed else 2
    for p in order if all_detectors else order[:limit]:
        name = p.rsplit("/", 1)[-1] if all_detectors else labels.get(p, p.rsplit("/", 1)[-1])
        n = observed[p]
        lines.append(f"{name}     {n:,} counts     {n / duration:.2f} cps")
    return "\n".join(lines)


def _target_label(value: float) -> str:
    return f"{value:.2f}" if round(value, 2) == value else str(value)


def _ratio_label(value: float, target: float) -> str:
    """Avoid displaying a tie or a passing value for a missed target."""
    for digits in (3, 5, 7):
        number = round(value, digits)
        if number == value or min(number, value) > target or max(number, value) < target:
            return f"{value:.{digits}f}"
    return str(value)


def count_decision_text(decision: Mapping[str, object]) -> str:
    """Explain selection from the public count and the commanded shield position."""
    ratio = decision["observed_total_rate_ratio"]
    threshold = float(decision["remaining_total_rate_threshold"])
    observed = "unavailable" if ratio is None else _ratio_label(float(ratio), threshold)
    lines = [
        f"Decision {decision['slot']}/3 · {decision['selected_operation']}",
        f"R {decision['latest_counts']} / {decision['initial_counts']} counts · "
        f"ratio {observed} · target {_target_label(threshold)}",
    ]
    focus = {
        "/World/DeconWorkSurface": "wall",
        "/World/DecontaminationWaste": "recovered wipes",
    }.get(decision.get("shield_focus"))
    target = decision.get("planned_shield_xy_m")
    if focus and target is not None:
        x, y = target
        lines.append(f"Protect P from {focus} · planned XY ({x:.2f}, {y:.2f}) m")
    elif (
        decision.get("policy_id") == "count_feedback"
        and decision["selected_operation"] == "decontaminate"
        and decision["slot"] == 3
        and ratio is not None
        and float(ratio) <= threshold
    ):
        lines.append("Shield already placed · remaining wipe")
    return "\n".join(lines)


def count_result_text(initial, final, threshold: float) -> str:
    """Compare two complete public observations after the last policy action."""
    from radcounter.core.estimation.poisson_rate_comparison import (
        simultaneous_count_ratio_limits,
    )
    from radcounter.core.planning.count_feedback import rate_ratio

    windows = []
    for rows in (initial, final):
        batch = archived_observations({"measurement": rows})
        windows.append({row["detector_path"]: row for row in batch})
    before, after = windows
    title = "Final verification · R ratio unavailable"
    lines = []
    for label, name in (("R", "RemoteDeconRoom"), ("W", "NorthWest"), ("P", "Protected")):
        path = "/World/DetectorStations/" + name
        if path not in before or path not in after:
            continue
        a, b = before[path], after[path]
        n, m = a["counts"], b["counts"]
        t, u = a["duration_s"], b["duration_s"]
        if not (math.isfinite(t) and math.isfinite(u) and t > 0 and u > 0):
            continue
        counts = f"{label}    {n:,} to {m:,} counts"
        ratio = rate_ratio(n, t, m, u)
        if ratio is None:
            lines.append(f"{counts}    no ratio · zero baseline")
            continue
        if label == "R":
            verdict = "met" if ratio <= threshold else "missed"
            shown = _ratio_label(ratio, threshold)
            title = f"Observed R ratio {shown} · target {_target_label(threshold)} {verdict}"
        lower, upper = simultaneous_count_ratio_limits(n, m, stations=3)
        # Round outward so a displayed bound cannot overstate the precision.
        lo = math.floor(lower * t / u * 100) / 100
        hi = math.ceil(upper * t / u * 100) / 100
        lines.append(f"{counts}    {ratio:.2f}  [{lo:.2f}, {hi:.2f}]")
    if not lines:
        return "Final verification · no matching complete windows"
    return "\n".join([title, "Final / initial rates · joint 95% limits (counting only)", *lines])


def activity_estimate_text(estimate: object) -> str:
    """Show the fitted wall and recovery terms, never the physical inventory."""
    if not isinstance(estimate, Mapping):
        return ""
    ids = estimate.get("basis_ids")
    if not isinstance(ids, (tuple, list)) or not len(ids):
        return ""
    try:
        values = np.asarray(estimate.get("source_strength_bq"), dtype=float)
        error = np.asarray(estimate.get("activity_standard_deviation_bq"), dtype=float)
    except (TypeError, ValueError):
        return ""
    if values.shape != (len(ids),) or not np.isfinite(values).all() or np.any(values < 0):
        return ""
    spread = error.shape == values.shape and np.isfinite(error).all() and (error >= 0).all()
    names = {
        "/World/DeconWorkSurface": "Wall",
        "/World/DecontaminationWaste": "Wipes",
        "/Candidates/LoadingBay": "Bay",
        "/Candidates/SampleCase": "Case",
    }
    rows = []
    for key, name in names.items():
        if key not in ids:
            continue
        index = ids.index(key)
        line = f"{name}  {values[index] / 1e6:.2f}"
        if spread:
            line += f" ± {error[index] / 1e6:.2f}"
        rows.append(line)
    if not rows:
        return ""
    precision = estimate.get("fit_precision")
    if precision == "unresolved":
        return "Fit / MBq     Sources cannot be separated here"
    if precision == "local_poisson":
        title = "Fit / MBq" + (" ± local SE" if spread else "")
    elif precision == "boundary":
        title = "Fit / MBq   At zero bound"
    else:
        title = "Fit   /   MBq" + (" ± model SD" if spread else "")
    windows = estimate.get("fit_windows")
    joint = isinstance(windows, int) and windows > 1
    if joint:
        title = title.replace("Fit", f"Fit · {windows} windows", 1)
    residual = estimate.get("max_abs_pearson_residual")
    if isinstance(residual, (int, float)) and math.isfinite(residual):
        if joint:
            title += f"   /   Last peak {residual:.1f} SE"
        else:
            title += f"    /    Max |Pearson residual| {residual:.1f}"
    lines = [title, "      ".join(rows[:2]), *rows[2:]]
    correlation = estimate.get("max_abs_fit_correlation")
    if isinstance(correlation, (int, float)) and correlation >= 0.9:
        lines[-1] += f"    Linked estimates (|r| {correlation:.2f})"
    return "\n".join(lines)


def fit_overview_camera(lower_m, upper_m, *, horizontal_fov_rad, aspect_ratio, margin=1.15):
    """Fit every bound corner under the actual perspective and viewport aspect."""
    lower, upper = np.asarray(lower_m, dtype=float), np.asarray(upper_m, dtype=float)
    if (
        lower.shape != (3,)
        or upper.shape != (3,)
        or not np.all(np.isfinite([lower, upper]))
        or np.any(upper < lower)
        or not 0 < horizontal_fov_rad < math.pi
        or not math.isfinite(aspect_ratio)
        or aspect_ratio <= 0
        or margin < 1
    ):
        raise ValueError("camera fitting requires finite bounds, field of view and aspect")
    center = (lower + upper) / 2
    forward = np.asarray((0.0, 0.15, -1.0))
    forward /= np.linalg.norm(forward)
    right = np.asarray((1.0, 0.0, 0.0))
    upward = np.cross(right, forward)
    corners = np.asarray(np.meshgrid(*zip(lower, upper, strict=True), indexing="ij"))
    delta = corners.reshape(3, -1).T - center
    tan_horizontal = math.tan(horizontal_fov_rad / 2)
    tan_vertical = tan_horizontal / aspect_ratio
    depth = delta @ forward
    required = np.maximum(
        np.abs(delta @ right) / tan_horizontal - depth,
        np.abs(delta @ upward) / tan_vertical - depth,
    )
    distance = margin * max(1.0, float(np.max(required)))
    return center - forward * distance, center


def operator_focal_limit(
    eye, aim, lower_m, upper_m, *, aperture_mm, aspect_ratio, work_target=None
):
    """Maximum focal length that keeps the robot and working point in frame.

    Use the smoothed camera, not the unsmoothed goal. Reserve additional space
    above the robot for the action strip and below its wheels for the floor.
    A nonpositive depth requests a new viewpoint instead of a lens change.
    """
    view = np.asarray(aim, dtype=float) - eye
    forward = view / max(1e-9, np.linalg.norm(view))
    right = np.array((forward[1], -forward[0], 0.0))
    length = np.linalg.norm(right)
    if length < 1e-9 or aspect_ratio <= 0 or aperture_mm <= 0:
        return None
    right /= length
    up = np.cross(right, forward)
    corners = np.array(np.meshgrid(*zip(lower_m, upper_m, strict=True), indexing="ij"))
    points = corners.reshape(3, -1).T
    if work_target is not None:
        points = np.vstack((points, work_target))
    relative = points - eye
    depth = relative @ forward
    if np.any(depth <= 0.05):
        return None
    x = (relative @ right) / depth
    y = (relative @ up) / depth
    span = max(np.max(abs(x)) / 0.88, aspect_ratio * np.max(np.maximum(y / 0.64, -y / 0.82)))
    return float(aperture_mm / (2 * max(1e-9, span)))


def chassis_sight_points(position, forward, lower, upper):
    """Check the center and the wheel-side corners when passing through doors."""
    center = np.asarray(position, dtype=float).copy()
    forward = np.asarray(forward, dtype=float)
    dimensions = np.asarray(upper) - lower
    height = min(0.6, max(0.1, dimensions[2] * 0.48))
    center[2] += height
    # The base is longer than it is wide. Testing an inscribed square lets
    # a door jamb hide the rear roller or nose while the center stays clear.
    # Cap at the large base dimensions so an extended arm cannot enlarge it.
    width = min(dimensions[:2])
    half_length = min(0.48, 0.59 * width)
    half_width = min(0.38, 0.47 * width)
    lateral = np.array((-forward[1], forward[0], 0.0))
    base = center - np.array((0.0, 0.0, 0.72 * height))
    return (
        center,
        *(base + a * half_length * forward + b * half_width * lateral
          for a in (-1, 1) for b in (-1, 1)),
    )


def load_in_profile(eye, base, load):
    """Prefer a view separating the chassis and payload, even on a lateral leg."""
    offset = np.asarray(load)[:2] - np.asarray(base)[:2]
    ray = np.asarray(eye)[:2] - (np.asarray(base)[:2] + 0.5 * offset)
    reach = math.hypot(*offset)
    length = math.hypot(*ray)
    if reach < 0.25:
        return True
    # Keep half the horizontal separation visible. A ray along the arm
    # can pass the physical sight checks but hide the grasp behind the wrist.
    projected = abs(offset[0] * ray[1] - offset[1] * ray[0])
    return bool(length > 1e-8 and projected >= 0.5 * reach * length)


def travel_view_recovered(origin, position_m, clear):
    """A glimpse through a doorway is insufficient to restore the trailing view."""
    if not clear:
        return None, False
    xy = np.asarray(position_m, dtype=float)[:2]
    if origin is None:
        return xy.copy(), False
    return origin, bool(np.linalg.norm(xy - origin) >= 0.35)


def select_visible_camera(
    eye, target, focus_points, visible, *, minimum_viewpoint=0, framed=None, prefer=None,
    previous_eye=None,
):
    """Choose a clear operator camera without changing any scene geometry.

    A host supplies physical ray visibility. Retain a clear fallback until
    it becomes obstructed, then allow the earlier viewpoints again.
    """
    focus = np.asarray(focus_points, dtype=float)
    if focus.ndim != 2 or focus.shape[1] != 3 or not len(focus):
        raise ValueError("camera focus requires world-space points")
    preferred = (np.asarray(eye), np.asarray(target))

    def usable(origin, aim):
        return all(visible(origin, point) is True for point in focus) and (
            framed is None or framed(origin, aim)
        )

    preferred_angle = prefer is None or prefer(eye)
    if minimum_viewpoint == 0 and preferred_angle and usable(*preferred):
        return *preferred, 0, True
    center = np.mean(focus, axis=0)
    candidates = [preferred]
    offset = np.asarray(eye, dtype=float)[:2] - center[:2]
    length = np.linalg.norm(offset)
    rear = offset / length if length > 1.0e-8 else np.asarray((1.0, 0.0))
    side = np.asarray((-rear[1], rear[0]))
    footprint_radius = float(np.max(np.linalg.norm(focus[:, :2] - center[:2], axis=1)))
    height = max(0.7, float(eye[2] - center[2]))
    distance = max(1.6, float(length))
    for angle in (55, -55, 105, -105, 155, -155):
        radians = math.radians(angle)
        direction = math.cos(radians) * rear + math.sin(radians) * side
        dx, dy = distance * direction
        candidates.append((center + np.asarray((dx, dy, height)), preferred[1]))
    # In a narrow bay, look down obliquely from the free side before
    # considering a lower viewpoint or a nearly vertical overview.
    for distance, height in ((2.3, 1.55), (1.6, 1.85), (1.1, 2.3), (1.45, 0.58), (0.85, 0.30)):
        distance = max(distance, 1.4 * footprint_radius)
        for direction in (rear, side, -side, -rear, (rear+side)/math.sqrt(2),
                          (rear-side)/math.sqrt(2), (side-rear)/math.sqrt(2),
                          (-rear-side)/math.sqrt(2)):
            dx, dy = distance * direction
            close_eye = center + np.asarray((dx, dy, height))
            candidates.append((close_eye, center))
    candidates.extend(
        (center + np.asarray((0.25, -0.25, height)), center) for height in (3.6, 5.5, 8.5)
    )
    first = min(max(minimum_viewpoint, 0), len(candidates) - 1)
    # In a narrow doorway the only physically clear view can still be
    # end-on. Defer these candidates and avoid casting the same rays twice.
    deferred = []
    start = 1 if first == 0 and preferred_angle else first
    order = [*range(start, len(candidates)), *range(first)]
    if previous_eye is not None:
        # Retain the current view, then minimize the cut distance among
        # clear alternatives. Leave the three overhead views for last.
        distance2 = np.sum((np.asarray([c[0] for c in candidates]) - previous_eye) ** 2, axis=1)
        order.sort(key=lambda i: (i != first, i >= len(candidates) - 3, distance2[i]))
    for index in order:
        candidate_eye, candidate_target = candidates[index]
        if prefer is not None and not prefer(candidate_eye):
            deferred.append(index)
            continue
        if usable(candidate_eye, candidate_target):
            return candidate_eye, candidate_target, index, True
    for index in deferred:
        if usable(*candidates[index]):
            return *candidates[index], index, True
    return *candidates[-1], len(candidates) - 1, False


def upcoming_route(position, route_m):
    """Clip the displayed polyline to the next four metres clear of the chassis."""
    if position is None or len(route_m) < 2:
        return ()
    points = np.asarray(route_m, dtype=float)
    edges = np.diff(points, axis=0)
    lengths = np.linalg.norm(edges[:, :2], axis=1)
    valid = lengths > 1e-6
    if not valid.any():
        return ()
    unit = edges[valid] / lengths[valid, None]
    start = points[:-1][valid]
    relative = np.asarray(position)[:2] - start[:, :2]
    along = np.clip((relative * unit[:, :2]).sum(1), 0, lengths[valid])
    nearest = start + along[:, None] * unit
    distances = np.linalg.norm(nearest[:, :2] - np.asarray(position)[:2], axis=1)
    index = int(np.argmin(distances))
    if distances[index] > 0.75:
        return ()
    distance = np.r_[0.0, np.cumsum(lengths[valid])]
    begin = distance[index] + along[index] + 0.75
    end = min(distance[-1], begin + 4)
    if end <= begin:
        return ()
    # Interpolate along each leg, including the intervening corners verbatim.
    vertices = np.vstack((start, points[-1]))
    stations = np.r_[begin, distance[(distance > begin) & (distance < end)], end]
    clipped = np.column_stack([np.interp(stations, distance, axis) for axis in vertices.T])
    return tuple(map(tuple, clipped.tolist()))


def travel_camera_pose(position, forward, target_m, route_m):
    """Frame the direction of travel and give upcoming bends extra room."""
    position = np.asarray(position, dtype=float)
    heading = np.asarray(forward, dtype=float).copy()
    turn = 0.0
    beyond = np.zeros(3)
    if target_m is not None:
        target = np.asarray(target_m, dtype=float)
        offset = target[:2] - position[:2]
        distance = float(np.linalg.norm(offset))
        if distance > 0.35:
            heading[:2] = offset / distance
        if len(route_m) >= 2 and distance < 5.0:
            route = np.asarray(route_m, dtype=float)
            difference = np.linalg.norm(route[:, :2] - target[:2], axis=1)
            index = int(np.argmin(difference))
            if distance <= 0.35 and index > 0 and difference[index] < 0.30:
                incoming = route[index, :2] - route[index - 1, :2]
                length = float(np.linalg.norm(incoming))
                if length > 0.1:
                    heading[:2] = incoming / length
            if index + 1 < len(route) and difference[index] < 0.30:
                beyond[:2] = route[index + 1, :2] - route[index, :2]
                length = float(np.linalg.norm(beyond))
                if length > 0.1:
                    beyond /= length
                    turn = (1.0 - float(np.dot(heading, beyond))) * (1.0 - distance / 5.0)
    side = np.asarray((-heading[1], heading[0], 0.0))
    eye = position - (3.65 + turn) * heading - 1.7 * side
    eye[2] += 1.55 + 0.45 * turn
    aim = position + 1.10 * heading + 0.75 * turn * beyond
    aim[2] += 0.60
    return eye, aim


def work_camera_pose(position, forward, target):
    """Frame a stationary work area with an oblique view of the tool and host surface."""
    position = np.asarray(position, dtype=float)
    target = np.asarray(target, dtype=float)
    direction = target - position
    direction[2] = 0.0
    separation = float(np.linalg.norm(direction))
    normal = direction / separation if separation > 0.15 else np.asarray(forward, dtype=float)
    side = np.asarray((-normal[1], normal[0], 0.0))
    center = (position + target) * 0.5
    center[2] += 0.23
    scale = max(1.0, separation / 2.6)
    eye = center - scale * (1.95 * normal + 2.45 * side)
    eye[2] = max(position[2], target[2]) + 0.70 * scale
    return eye, center


_ROBOT_COLORS = (
    (0.20, 0.78, 1.00, 0.92),
    (1.00, 0.72, 0.24, 0.90),
    (0.45, 0.90, 0.62, 0.90),
    (0.78, 0.56, 1.00, 0.90),
)

_REFERENCE_ROBOT_NAMES = {
    "irobot-packbot-fukushima": "PackBot",
    "flyability-elios3-rad": "Elios 3",
}

_ACTION_LABELS = {
    "measure": "Move to measurement station",
    "decontaminate": "Decontaminate",
    "place_shield": "Place shield",
    "move_shield": "Move shield",
    "move_object": "Move object",
    "remove_object": "Remove object",
    "repair_action": "Repair operation",
}

_PHASE_LABELS = {
    "idle": "Idle",
    "navigating": "Navigating",
    "stowing_arm": "Stowing arm",
    "arm_stowed": "Arm stowed",
    "approaching": "Approaching work surface",
    "contact_confirmed": "Contact confirmed",
    "decontaminating": "Decontaminating",
    "grasping": "Grasping",
    "approach": "Approaching the load",
    "grasp_pose": "Aligning the gripper",
    "loaded_forward": "Carrying forward",
    "loaded_hold_heading": "Carrying at fixed heading",
    "loaded_placement_yaw": "Turning for placement",
    "loaded_restore_yaw": "Aligning the load",
    "loaded_trim_yaw": "Fine alignment",
    "place_1": "Positioning the load",
    "place_2": "Lowering the load",
    "place_3": "Setting the load down",
    "secured_in_disposal": "Stored",
    "retreating": "Withdrawing",
    "releasing": "Releasing",
    "returning_home": "Returning to start",
    "complete": "Complete",
    "partial": "Partially completed",
    "failed": "Failed",
}


@dataclass(frozen=True, slots=True)
class MonitorRobot:
    robot_id: str
    display_name: str
    prim_path: str
    color_rgba: tuple[float, float, float, float]
    pose_prim_path: str | None = None


def robots_for_selection(selection: ResolvedSystemSelection) -> tuple[MonitorRobot, ...]:
    """Return stable operator-facing robot identities for a catalog selection."""

    entries: list[tuple[str, str, str]] = []
    robot_set = selection.robot_set
    if robot_set.kind == "reference":
        entries.extend(
            (
                robot.robot_id,
                _REFERENCE_ROBOT_NAMES.get(
                    robot.reference_model_id,
                    robot.robot_id.replace("-", " ").title(),
                ),
                robot.prim_path,
            )
            for robot in robot_set.reference_robots
        )
    elif robot_set.kind == "fleet" and selection.robot_fleet is not None:
        entries.extend(
            (
                robot.id,
                robot.id.replace("-", " ").title(),
                str(robot.prim_path),
            )
            for robot in selection.robot_fleet.robots
            if robot.prim_path
        )
    elif robot_set.kind == "decommissioning":
        entries.extend(
            (
                ("countermeasure", "Ridgeback + Franka", "/World/CountermeasureRobot"),
                ("measurement", "Nova Carter", "/World/MeasurementRobot"),
            )
        )
    return tuple(
        MonitorRobot(
            robot_id,
            display_name,
            prim_path,
            _ROBOT_COLORS[index % len(_ROBOT_COLORS)],
            (
                {
                    "countermeasure": "/World/CountermeasureRobot/base_link",
                    "measurement": "/World/MeasurementRobot/chassis_link",
                }.get(robot_id)
                if robot_set.kind == "decommissioning"
                else None
            ),
        )
        for index, (robot_id, display_name, prim_path) in enumerate(entries)
    )


def action_label(action_type: object) -> str:
    value = str(action_type)
    return _ACTION_LABELS.get(value, value.replace("_", " "))


def phase_label(phase: str) -> str:
    return _PHASE_LABELS.get(phase, phase.replace("_", " "))


def _point3(value: object) -> tuple[float, float, float] | None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) < 2:
        return None
    try:
        point = (
            float(value[0]),
            float(value[1]),
            float(value[2]) if len(value) >= 3 else 0.0,
        )
    except (TypeError, ValueError):
        return None
    return point if all(math.isfinite(item) for item in point) else None


def action_route_points(action: Any) -> tuple[tuple[float, float, float], ...]:
    """Combine planner route fields into one de-duplicated operator route."""

    parameters = getattr(action, "parameters", {})
    if not isinstance(parameters, Mapping):
        return ()
    route: list[tuple[float, float, float]] = []
    for key in ("base_route_m", "pickup_base_route_m", "placement_base_route_m"):
        values = parameters.get(key, ())
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
            continue
        for value in values:
            point = _point3(value)
            if point is not None and (not route or point != route[-1]):
                route.append(point)
    return tuple(route)


def action_target_point(action: Any) -> tuple[float, float, float] | None:
    pose = getattr(action, "target_pose_world", None)
    if pose is None:
        return None
    try:
        point = (float(pose[0, 3]), float(pose[1, 3]), float(pose[2, 3]))
    except (IndexError, KeyError, TypeError, ValueError):
        return None
    return point if all(math.isfinite(item) for item in point) else None


def padded_square_bounds(
    lower_xy: Sequence[float],
    upper_xy: Sequence[float],
    *,
    padding_fraction: float = 0.08,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Expand a world XY range to a padded square suitable for a minimap."""

    lower = (float(lower_xy[0]), float(lower_xy[1]))
    upper = (float(upper_xy[0]), float(upper_xy[1]))
    if not all(math.isfinite(value) for value in (*lower, *upper)):
        raise ValueError("minimap bounds must be finite")
    width = max(upper[0] - lower[0], 1.0)
    height = max(upper[1] - lower[1], 1.0)
    span = max(width, height) * (1.0 + 2.0 * max(0.0, padding_fraction))
    center = ((lower[0] + upper[0]) * 0.5, (lower[1] + upper[1]) * 0.5)
    half = span * 0.5
    return (center[0] - half, center[1] - half), (center[0] + half, center[1] + half)


def project_minimap_point(
    point_m: Sequence[float],
    lower_xy: Sequence[float],
    upper_xy: Sequence[float],
) -> tuple[float, float, float]:
    """Project world XY into the SceneView's normalized top-down plane."""

    width = max(float(upper_xy[0]) - float(lower_xy[0]), 1.0e-9)
    height = max(float(upper_xy[1]) - float(lower_xy[1]), 1.0e-9)
    x = -0.9 + 1.8 * (float(point_m[0]) - float(lower_xy[0])) / width
    y = 0.9 - 1.8 * (float(point_m[1]) - float(lower_xy[1])) / height
    return (max(-0.9, min(0.9, x)), max(-0.9, min(0.9, y)), 0.0)


def progress_from_remaining(remaining_m: float, initial_remaining_m: float) -> float:
    if not math.isfinite(remaining_m) or not math.isfinite(initial_remaining_m):
        return 0.0
    if initial_remaining_m <= 1.0e-9:
        return 1.0
    return max(0.0, min(1.0, 1.0 - remaining_m / initial_remaining_m))
