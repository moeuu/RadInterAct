"""Conservative swept bounds for a robot carrying a load at a fixed arm posture."""

from __future__ import annotations

import math
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import product

import numpy as np

_TURN_SPAN_MARGIN_M = 0.10
_MIN_FORWARD_DISTANCE_M = 0.80
CARRY_PLACEMENT_YAW_TOLERANCE_RAD = 0.05
CARRY_ARRIVAL_YAW_TOLERANCE_RAD = 0.045


@dataclass(frozen=True, slots=True)
class CarryLimits:
    """Pose limits and the clearance reserved for their tracking and braking."""

    tilt_rad: float
    height_change_m: float
    horizontal_margin_m: float
    cross_track_m: float
    fixed_yaw_rad: float
    load_shift_m: float
    speed_m_s: float
    flat_only: bool = False

    @property
    def arrival_tolerance(self) -> float:
        return min(0.045, 0.90 * self.cross_track_m)


TERRAIN_CARRY = CarryLimits(
    tilt_rad=math.radians(10), height_change_m=0.085, horizontal_margin_m=0.16,
    cross_track_m=0.075, fixed_yaw_rad=0.08, load_shift_m=0.04, speed_m_s=0.25,
)
LEVEL_CARRY = CarryLimits(
    tilt_rad=math.radians(2), height_change_m=0.02, horizontal_margin_m=0.085,
    cross_track_m=0.04, fixed_yaw_rad=0.05, load_shift_m=0.015, speed_m_s=0.16, flat_only=True,
)


@dataclass(frozen=True, slots=True)
class LoadedLeg:
    """An audited centerline leg and its allowed steering mode."""

    start_xy_m: tuple[float, float]
    target_xy_m: tuple[float, float]
    final_yaw_rad: float
    mode: str
    sweep_radius_m: float | None = None


def _intersection_intervals(
    start: np.ndarray, end: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> list[tuple[float, float]]:
    """Closed segment/box overlaps, including stationary and parallel axes."""
    direction = end - start
    moving = direction != 0.0
    possible = np.all(
        (lower[:, ~moving] <= start[~moving]) & (upper[:, ~moving] >= start[~moving]), axis=1
    )
    if not np.any(moving):
        return [(0.0, 1.0)] if np.any(possible) else []
    first = (lower[possible][:, moving] - start[moving]) / direction[moving]
    last = (upper[possible][:, moving] - start[moving]) / direction[moving]
    entry = np.maximum(0.0, np.max(np.minimum(first, last), axis=1))
    exit_ = np.minimum(1.0, np.min(np.maximum(first, last), axis=1))
    hit = entry <= exit_
    return sorted(zip(entry[hit].tolist(), exit_[hit].tolist(), strict=True))


@dataclass(frozen=True, slots=True)
class LoadedSweep:
    """Minkowski-expanded obstacle boxes, in world XY."""

    rotation_lower: np.ndarray
    rotation_upper: np.ndarray
    fixed_lower: np.ndarray
    fixed_upper: np.ndarray
    radius_m: float
    obstacles: np.ndarray | None = None
    parts: np.ndarray | None = None
    base_position: np.ndarray | None = None

    def can_hold_heading(self, start: np.ndarray, end: np.ndarray) -> bool:
        return not _intersection_intervals(start, end, self.fixed_lower, self.fixed_upper)

    def can_turn(self, position: np.ndarray) -> bool:
        return not _intersection_intervals(
            position, position, self.rotation_lower, self.rotation_upper
        )

    def forward_spans(
        self, start: np.ndarray, end: np.ndarray, *, minimum_m: float = _MIN_FORWARD_DISTANCE_M
    ) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
        """Find useful clear spans with room to turn at both ends."""
        length = float(np.linalg.norm(end - start))
        if length < max(1e-6, minimum_m):
            return ()
        blocks = _intersection_intervals(start, end, self.rotation_lower, self.rotation_upper)
        margin = _TURN_SPAN_MARGIN_M / length
        cursor = 0.0
        free = []
        for enter, leave in blocks:
            if enter - margin > cursor:
                free.append((cursor, enter - margin))
            cursor = max(cursor, leave + margin)
        if cursor < 1.0:
            free.append((cursor, 1.0))
        delta = end - start
        return tuple(
            (start + begin * delta, start + finish * delta)
            for begin, finish in free
            if length * (finish - begin) >= minimum_m
        )

    def at_fixed_yaw(self, delta: float, limits: CarryLimits) -> LoadedSweep:
        if self.obstacles is None or self.parts is None or self.base_position is None:
            raise ValueError("the loaded scene has no geometry for a different carrying heading")
        sine, cosine = math.sin(delta), math.cos(delta)
        yaw = np.array(((cosine, -sine), (sine, cosine)))
        parts = self.parts.copy()
        center = parts.mean(axis=1)[:, :2] - self.base_position[:2]
        half = (parts[:, 1, :2] - parts[:, 0, :2]) / 2
        center = center @ yaw.T + self.base_position[:2]
        half = half @ np.abs(yaw).T
        parts[:, 0, :2] = center - half
        parts[:, 1, :2] = center + half
        lower, upper = _fixed_corridors(self.obstacles, parts, self.base_position, limits)
        return LoadedSweep(self.rotation_lower, self.rotation_upper, lower, upper, self.radius_m)


def _fixed_corridors(
    obstacles: np.ndarray, parts: np.ndarray, base_position: np.ndarray, limits: CarryLimits
) -> tuple[np.ndarray, np.ndarray]:
    """Expand each obstacle by the parts that actually overlap its height."""
    offsets = parts - base_position
    reach = np.maximum(np.abs(offsets[:, 0]), np.abs(offsets[:, 1]))
    horizontal_reach = np.linalg.norm(reach[:, :2], axis=1)
    tilt_sin, tilt_change = math.sin(limits.tilt_rad), 1 - math.cos(limits.tilt_rad)
    yaw_sin, yaw_change = math.sin(limits.fixed_yaw_rad), 1 - math.cos(limits.fixed_yaw_rad)
    margin = limits.horizontal_margin_m + reach[:, 2] * tilt_sin + horizontal_reach * tilt_change
    xy_margin = margin[:, None] + reach[:, 1::-1] * yaw_sin + reach[:, :2] * yaw_change
    z_margin = (
        limits.height_change_m + limits.load_shift_m
        + horizontal_reach * tilt_sin + reach[:, 2] * tilt_change
    )
    obstacle_index, part_index = np.nonzero(
        (obstacles[:, None, 1, 2] >= parts[None, :, 0, 2] - z_margin)
        & (obstacles[:, None, 0, 2] <= parts[None, :, 1, 2] + z_margin)
    )
    return (
        obstacles[obstacle_index, 0, :2] - offsets[part_index, 1, :2] - xy_margin[part_index],
        obstacles[obstacle_index, 1, :2] - offsets[part_index, 0, :2] + xy_margin[part_index],
    )


def _obstacle_bounds(prim, lower, upper, bottom, top):
    """Refine large triangle colliders whose bounds enclose walkable space.

    Imported buildings can combine the floor and walls in a single prim.
    Keep a conservative box around every triangle within reach, including
    inclined and vertical ones. Cooked hulls may fill gaps in the visible
    mesh, so those must keep their original enclosing box.
    """
    from pxr import UsdGeom, UsdPhysics

    if (
        np.max(upper[:2] - lower[:2]) >= 4.0
        and prim.IsA(UsdGeom.Mesh)
        and UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == "none"
    ):
        mesh = UsdGeom.Mesh(prim)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        if counts.size and np.all(counts == 3):
            points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
            if (
                points.ndim == 2 and points.shape[1] == 3
                and indices.size == 3 * counts.size
                and indices.min() >= 0 and indices.max() < len(points)
            ):
                matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
                vertices = points @ matrix[:3, :3] + matrix[3, :3]
                if np.isfinite(vertices).all():
                    triangles = vertices[indices.reshape(-1, 3)]
                    low, high = triangles.min(axis=1), triangles.max(axis=1)
                    near = (high[:, 2] >= bottom) & (low[:, 2] <= top)
                    yield from zip(low[near], high[near], strict=True)
                    return
    yield lower, upper


def capture_loaded_sweep(
    stage,
    chassis_path: str,
    load_path: str,
    base_position: np.ndarray,
    support_z_m: float,
    limits: CarryLimits = TERRAIN_CARRY,
) -> LoadedSweep:
    """Read the live body and load bounds after the arm has lifted the load."""
    from pxr import Gf, UsdGeom

    from .scene_candidates import IsaacSceneFeasibilityProbe, SceneCandidateConfig

    probe = IsaacSceneFeasibilityProbe(stage, SceneCandidateConfig())
    chassis = probe.bounds(chassis_path)
    load = probe.bounds(load_path)
    if chassis is None or load is None:
        raise ValueError("loaded motion requires measured robot and cargo bounds")
    lo = np.minimum(chassis[0], load[0]) - base_position
    hi = np.maximum(chassis[1], load[1]) - base_position
    reach = np.maximum(np.abs(lo), np.abs(hi))
    horizontal_reach = float(np.linalg.norm(reach[:2]))
    tilt_sin = math.sin(limits.tilt_rad)
    tilt_scale_change = 1 - math.cos(limits.tilt_rad)
    margin = limits.horizontal_margin_m + reach[2] * tilt_sin + (
        horizontal_reach * tilt_scale_change
    )
    radius = horizontal_reach + margin
    height_margin = (
        limits.height_change_m + limits.load_shift_m
        + horizontal_reach * tilt_sin + reach[2] * tilt_scale_change
    )
    bottom = base_position[2] + lo[2] - height_margin
    top = base_position[2] + hi[2] + height_margin
    step_limit = 0.008 if limits.flat_only else 0.08
    fixed, turning_only, robot_parts = [], [], []
    for path, lower, upper in probe._collision_bounds():
        prim = stage.GetPrimAtPath(path)
        if prim.GetAttribute("physics:collisionEnabled").Get() is False:
            continue
        if probe._is_descendant(path, chassis_path):
            robot_parts.append((lower, upper))
            continue
        if probe._is_descendant(path, load_path):
            continue
        if upper[2] < bottom or lower[2] > top:
            continue
        low_obstacle = prim.GetAttribute("rad:navigation:lowObstacle").Get()
        if not low_obstacle and upper[2] - support_z_m <= 0.008:
            continue
        for minimum, maximum in _obstacle_bounds(prim, lower, upper, bottom, top):
            height = maximum[2] - support_z_m
            if height > step_limit or low_obstacle:
                fixed.append((minimum, maximum))
            elif height > 0.008:
                # Cross shallow terrain at the planned heading. Keep the extra
                # pivot clear of it so wheels do not spin against a step edge.
                turning_only.append((minimum, maximum))

    # Referenced collider instances on the detector rover can be absent from
    # the generic USD collision traversal.
    other = probe.config.measurement_robot_path
    if other not in (chassis_path, load_path):
        other_bounds = probe.bounds(other)
        if other_bounds is not None:
            lower, upper = other_bounds
            if upper[2] >= bottom and lower[2] <= top:
                fixed.append((lower, upper))

    # A display payload can be evicted during travel. The authored tile bounds
    # conservatively cover district geometry even where its collisions are absent.
    environment = stage.GetPrimAtPath("/World/Environment")
    if environment and environment.GetAttribute("rad:stream:enabled").Get():
        transforms = UsdGeom.XformCache()
        for tile in environment.GetChildren():
            low = tile.GetAttribute("rad:stream:boundsMin").Get()
            high = tile.GetAttribute("rad:stream:boundsMax").Get()
            if low is None or high is None:
                continue
            matrix = transforms.GetLocalToWorldTransform(tile)
            corners = np.asarray([
                tuple(matrix.Transform(Gf.Vec3d(*corner)))
                for corner in product(*zip(low, high, strict=True))
            ])
            lower, upper = corners.min(axis=0), corners.max(axis=0)
            if upper[2] > support_z_m + step_limit and upper[2] >= bottom and lower[2] <= top:
                fixed.append((lower, upper))

    collision_parts = np.asarray([*(robot_parts or [chassis]), load], dtype=float)
    translation = np.asarray(fixed, dtype=float).reshape(-1, 2, 3)
    rotation = np.asarray([*fixed, *turning_only], dtype=float).reshape(-1, 2, 3)
    fixed_lower, fixed_upper = _fixed_corridors(translation, collision_parts, base_position, limits)
    return LoadedSweep(
        rotation[:, 0, :2] - radius,
        rotation[:, 1, :2] + radius,
        fixed_lower,
        fixed_upper,
        radius,
        translation,
        collision_parts,
        base_position,
    )


def loaded_detour(
    sweep: LoadedSweep, start: np.ndarray, route: tuple[tuple[float, ...], ...]
) -> tuple[tuple[float, float], ...]:
    """Find a nearby centerline for the measured load when the pickup plan fails.

    A* only proposes waypoints. Check every shortcut against the continuous
    expanded obstacles, then let the normal loaded planner certify all pivots.
    """
    points = np.array([start, *(p[:2] for p in route)], dtype=float)
    if not route or not np.isfinite(points).all():
        raise ValueError("a loaded detour needs a finite start and destination")
    goal = points[-1]
    if not sweep.can_hold_heading(start, start) or not sweep.can_hold_heading(goal, goal):
        raise ValueError("loaded start or destination is obstructed")
    if sweep.can_hold_heading(start, goal):
        return (tuple(goal),)

    # Include the original bends and one turning radius on each side. The
    # grid proposes a local correction, even for a much larger loaded scene.
    low = points.min(axis=0) - sweep.radius_m
    high = points.max(axis=0) + sweep.radius_m
    step = max(0.05, float(np.max(high - low)) / 512)
    shape = np.ceil((high - low) / step).astype(int) + 1
    occupied = np.zeros(shape, dtype=bool)
    # A marked cell touches an obstacle anywhere in its square. This covers
    # oblique moves as well as walls thinner than the sampling interval.
    first = np.maximum(0, np.ceil((sweep.fixed_lower - low) / step - 0.5).astype(int))
    last = np.minimum(shape - 1, np.floor((sweep.fixed_upper - low) / step + 0.5).astype(int))
    for (a, b), (c, d) in zip(first, last, strict=True):
        if a <= c and b <= d:
            occupied[a:c+1, b:d+1] = True

    def nearby(point):
        x, y = np.rint((point - low) / step).astype(int)
        for i, j in product(range(x-1, x+2), range(y-1, y+2)):
            if not (0 <= i < shape[0] and 0 <= j < shape[1]) or occupied[i, j]:
                continue
            pos = low + step * np.array([i, j])
            if sweep.can_hold_heading(point, pos):
                yield (i, j), float(np.linalg.norm(point - pos) / step)

    costs, ends = dict(nearby(start)), dict(nearby(goal))
    if not costs or not ends:
        raise ValueError("loaded corridor has no clear endpoint connection")
    goal_cell = (goal - low) / step
    queue = []
    previous = {}
    for cell, cost in costs.items():
        heappush(queue, (cost + math.dist(cell, goal_cell), cost, cell))
    steps = [(i, j, math.hypot(i, j)) for i, j in product((-1, 0, 1), repeat=2) if i or j]
    while queue:
        _, cost, cell = heappop(queue)
        if cost > costs[cell]:
            continue
        if cell in ends:
            break
        x, y = cell
        for dx, dy, length in steps:
            nxt = i, j = x + dx, y + dy
            if not (0 <= i < shape[0] and 0 <= j < shape[1]):
                continue
            if occupied[i, j] or occupied[x, j] or occupied[i, y]:
                continue
            if cost + length < costs.get(nxt, math.inf):
                costs[nxt] = cost + length
                previous[nxt] = cell
                heappush(queue, (costs[nxt] + math.dist(nxt, goal_cell), costs[nxt], nxt))
    else:
        raise ValueError("no clear loaded corridor near the planned route")

    reverse = [goal]
    while True:
        reverse.append(low + step * np.asarray(cell))
        if cell not in previous:
            break
        cell = previous[cell]
    current = start
    result = []
    while reverse:
        for i, point in enumerate(reverse):
            if sweep.can_hold_heading(current, point):
                current = point
                result.append(tuple(point))
                del reverse[i:]
                break
        else:
            raise ValueError("failed to certify the loaded detour")
    return tuple(result)


def plan_loaded_legs(
    sweep: LoadedSweep,
    start_xy: np.ndarray,
    route: tuple[tuple[float, ...], ...],
    carry_yaw: float,
    placement_yaw: float,
    limits: CarryLimits = TERRAIN_CARRY,
) -> tuple[LoadedLeg, ...]:
    """Hold the measured carrying heading through constrictions and face clear legs."""
    waypoints = tuple(np.asarray(point[:2], dtype=float) for point in route)
    if not waypoints or any(
        point.shape != (2,) or not np.all(np.isfinite(point)) for point in (start_xy, *waypoints)
    ) or not np.all(np.isfinite((carry_yaw, placement_yaw))):
        raise ValueError("loaded route requires finite start, waypoint and heading values")
    try:
        return _plan_with_carry_heading(
            sweep, start_xy, waypoints, carry_yaw, placement_yaw, limits
        )
    except ValueError:
        delta = math.remainder(placement_yaw - carry_yaw, math.tau)
        if sweep.parts is None or abs(delta) < 1e-6:
            raise
        # Face the placement position in the last clear bay when the final
        # pose is too close to the surrounding structure for a loaded turn.
        aligned = sweep.at_fixed_yaw(delta, limits)
        for index in range(len(waypoints) - 1, -1, -1):
            begin = start_xy if index == 0 else waypoints[index - 1]
            spans = sweep.forward_spans(begin, waypoints[index], minimum_m=0.0)
            for _, pivot in reversed(spans):
                tail = tuple(zip((pivot, *waypoints[index:-1]), waypoints[index:], strict=True))
                if not all(aligned.can_hold_heading(a, b) for a, b in tail):
                    continue
                try:
                    prefix = _plan_with_carry_heading(
                        sweep, start_xy, (*waypoints[:index], pivot), carry_yaw,
                        placement_yaw, limits,
                    )
                except ValueError:
                    continue
                return (*prefix, *(
                    LoadedLeg(tuple(a), tuple(b), placement_yaw, "hold_heading")
                    for a, b in tail if np.linalg.norm(b - a) > 1e-6
                ))
        raise


def _plan_with_carry_heading(
    sweep: LoadedSweep,
    start_xy: np.ndarray,
    waypoints: tuple[np.ndarray, ...],
    carry_yaw: float,
    placement_yaw: float,
    limits: CarryLimits,
) -> tuple[LoadedLeg, ...]:
    legs: list[LoadedLeg] = []
    current = start_xy
    yaw = carry_yaw

    def append_turn(position: np.ndarray, heading: float, mode: str) -> None:
        nonlocal yaw
        if abs(math.remainder(heading - yaw, math.tau)) <= 1.0e-6:
            return
        if not sweep.can_turn(position):
            raise ValueError(f"loaded {mode} is blocked at {position.tolist()}")
        legs.append(
            LoadedLeg(tuple(position), tuple(position), heading, mode, sweep.radius_m)
        )
        yaw = heading

    def append_fixed(start: np.ndarray, end: np.ndarray) -> None:
        if np.linalg.norm(end - start) < 1.0e-6:
            return
        if not sweep.can_hold_heading(start, end):
            raise ValueError(f"loaded translation corridor is blocked near {end.tolist()}")
        append_turn(start, carry_yaw, "restore_yaw")
        legs.append(LoadedLeg(tuple(start), tuple(end), carry_yaw, "hold_heading"))

    for target in waypoints:
        delta = target - current
        if np.linalg.norm(delta) < 1.0e-6:
            continue
        bearing = math.atan2(float(delta[1]), float(delta[0]))
        spans = (
            sweep.forward_spans(current, target)
            if abs(math.remainder(bearing - carry_yaw, math.tau)) > 0.15
            else ()
        )
        for begin, finish in spans:
            append_fixed(current, begin)
            legs.append(LoadedLeg(tuple(begin), tuple(finish), bearing, "forward", sweep.radius_m))
            yaw = bearing
            current = finish
        append_fixed(current, target)
        current = target
    yaw_error = abs(math.remainder(placement_yaw - yaw, math.tau))
    if yaw_error > CARRY_PLACEMENT_YAW_TOLERANCE_RAD - CARRY_ARRIVAL_YAW_TOLERANCE_RAD:
        # A trim only needs to enter the placement tolerance. Keep half of
        # the checked yaw allowance in reserve as the wheel drives settle.
        trim_fits = yaw_error - CARRY_ARRIVAL_YAW_TOLERANCE_RAD <= 0.5 * limits.fixed_yaw_rad
        if (
            yaw == carry_yaw and trim_fits
            and sweep.can_hold_heading(current, current)
        ):
            legs.append(LoadedLeg(tuple(current), tuple(current), placement_yaw, "trim_yaw"))
        else:
            append_turn(current, placement_yaw, "placement_yaw")
    return tuple(legs)
