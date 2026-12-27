"""Generate planner candidates from public belief and the live Isaac scene."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from radcounter.core.models.actions import ActionType, CountermeasureAction
from radcounter.core.models.state import BeliefState
from radcounter.core.planning.models import ActionCandidate, ActionMetrics, FeasibilityFacts
from radcounter.core.radiation.materials import interpolate_attenuation_m_inv
from radcounter.core.radiation.multiple_scatter import MultipleScatterModel, photon_materials
from radcounter.core.scene import resolve_asset_uri
from radcounter.core.treatment import load_treatment_material_model

_GROUND_BODY_HEIGHT_M = 0.32


@dataclass(frozen=True, slots=True)
class SceneCandidateConfig:
    countermeasure_robot_path: str = "/World/CountermeasureRobot"
    measurement_robot_path: str = "/World/MeasurementRobot"
    countermeasure_pose_path: str | None = None
    measurement_pose_path: str | None = None
    task_detector_path: str = "/World/DetectorStations/Protected"
    disposal_zone_path: str = "/World/DisposalZone"
    end_effector_offset_m: tuple[float, float, float] = (1.2, 0.0, 0.0)
    decon_end_effector_offset_m: tuple[float, float, float] | None = None
    mobile_clearance_m: float = 0.28
    manipulator_workspace_m: float = 1.55
    manipulator_vertical_range_m: tuple[float, float] = (-0.35, 1.15)
    # Include a near-source slot inside the remote room as well as the
    # original-cell slots.  In a multi-room facility the straight line to the
    # protected station crosses the west wall around 35%, so 25% is the first
    # physically reachable host-owned placement slot for a staged panel.
    shield_line_fractions: tuple[float, ...] = (0.25, 0.35, 0.5, 0.65)
    measurement_duration_s: float = 2.0
    shield_duration_s: float = 45.0
    decon_duration_s: float = 20.0
    enable_water_jet_candidates: bool = False
    dry_wipes_to_storage: bool = False
    water_flow_rate_l_min: float = 6.0
    water_recovery_fraction: float = 0.75
    object_duration_s: float = 35.0
    dose_proxy_to_sv_h: float = 1.0e-12
    # A compound CAD building may expose one collision mesh whose AABB covers
    # all of its traversable rooms.  Curated spawn anchors can opt that root
    # out of the coarse AABB planner while PhysX still enforces its triangles.
    ignored_collision_paths: tuple[str, ...] = ()
    countermeasure_base_pose_path: str | None = None


class IsaacSceneFeasibilityProbe:
    """Evaluate path, IK, collision, grasp, support, and disposal constraints."""

    _detours: dict[tuple[bytes, ...], tuple[np.ndarray, ...] | None] | None = None

    def __init__(
        self,
        stage: Any,
        config: SceneCandidateConfig,
        controller: Any | None = None,
    ) -> None:
        self.stage = stage
        self.config = config
        self.controller = controller
        self._collision_bounds_cache: tuple[tuple[str, np.ndarray, np.ndarray], ...] | None = None

    @staticmethod
    def _attribute(prim: Any, name: str, default: object = None) -> object:
        attribute = prim.GetAttribute(name)
        if not attribute or not attribute.HasAuthoredValueOpinion():
            return default
        value = attribute.Get()
        return default if value is None else value

    def world_position(self, prim_or_path: Any) -> np.ndarray:
        from pxr import Gf, UsdGeom

        prim = (
            self.stage.GetPrimAtPath(prim_or_path)
            if isinstance(prim_or_path, str)
            else prim_or_path
        )
        if not prim or not prim.IsValid():
            raise ValueError(f"USD prim does not exist: {prim_or_path}")
        matrix = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
        return np.asarray(matrix.Transform(Gf.Vec3d()), dtype=np.float64)

    def bounds(self, prim_or_path: Any) -> tuple[np.ndarray, np.ndarray] | None:
        from pxr import Usd, UsdGeom

        prim = (
            self.stage.GetPrimAtPath(prim_or_path)
            if isinstance(prim_or_path, str)
            else prim_or_path
        )
        if not prim or not prim.IsValid() or not UsdGeom.Imageable(prim):
            return None
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        aligned = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        minimum = np.asarray(aligned.GetMin(), dtype=np.float64)
        maximum = np.asarray(aligned.GetMax(), dtype=np.float64)
        if not np.all(np.isfinite(minimum)) or not np.all(np.isfinite(maximum)):
            return None
        return minimum, maximum

    def _collision_bounds(self) -> tuple[tuple[str, np.ndarray, np.ndarray], ...]:
        from pxr import Usd, UsdGeom, UsdPhysics

        if self._collision_bounds_cache is not None:
            return self._collision_bounds_cache

        result: list[tuple[str, np.ndarray, np.ndarray]] = []
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        for prim in self.stage.Traverse():
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            aligned = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            lower = np.asarray(aligned.GetMin(), dtype=np.float64)
            upper = np.asarray(aligned.GetMax(), dtype=np.float64)
            if np.all(np.isfinite(lower)) and np.all(np.isfinite(upper)):
                result.append((str(prim.GetPath()), lower, upper))
        self._collision_bounds_cache = tuple(result)
        return self._collision_bounds_cache

    def invalidate_collision_cache(self) -> None:
        """Refresh collision geometry before a new live-scene planning pass."""

        self._collision_bounds_cache = None
        self._detours = {}

    def _mobile_collision_bounds(self):
        for path, lower, upper in self._collision_bounds():
            if upper[2] > 0.08 or self._attribute(
                self.stage.GetPrimAtPath(path), "rad:navigation:lowObstacle", False
            ):
                yield path, lower, upper

    def countermeasure_base_position(self) -> np.ndarray:
        return self.world_position(
            self.config.countermeasure_base_pose_path
            or self.config.countermeasure_pose_path
            or self.config.countermeasure_robot_path
        )

    @staticmethod
    def _is_descendant(path: str, parent: str) -> bool:
        return path == parent or path.startswith(parent.rstrip("/") + "/")

    def _navigation_obstacles(
        self,
        *,
        excluded_paths: tuple[str, ...] = (),
        moving_robot_path: str | None = None,
        carried_object_path: str | None = None,
        carried_base_position_m: np.ndarray | None = None,
    ) -> tuple[tuple[str, np.ndarray, np.ndarray], ...]:
        ignored_robots = (
            (self.config.countermeasure_robot_path, self.config.measurement_robot_path)
            if moving_robot_path is None
            else (moving_robot_path,)
        )
        ignored = (
            *ignored_robots,
            *excluded_paths,
            *getattr(self.config, "ignored_collision_paths", ()),
        )
        clearance = self.config.mobile_clearance_m
        lower_margin = np.asarray((clearance, clearance, 0.05))
        upper_margin = np.asarray((clearance, clearance, 0.05 + _GROUND_BODY_HEIGHT_M))
        obstacles: list[tuple[str, np.ndarray, np.ndarray]] = []
        for path, lower, upper in self._mobile_collision_bounds():
            if any(self._is_descendant(path, item) for item in ignored):
                continue
            # The route point represents the top of the chassis band. An
            # obstacle also blocks it when the body below that point overlaps.
            expanded_lower = lower - lower_margin
            expanded_upper = upper + upper_margin
            obstacles.append((path, expanded_lower, expanded_upper))
        # Some referenced manufacturer robot assets expose their PhysX shapes
        # through schemas that are not returned by the generic
        # UsdPhysics.CollisionAPI traversal above.  Always include the other
        # articulated robot's composed bounds so one robot can never plan
        # straight through the other.
        for robot_path in (
            self.config.countermeasure_robot_path,
            self.config.measurement_robot_path,
        ):
            if any(self._is_descendant(robot_path, item) for item in ignored):
                continue
            robot_bounds = self.bounds(robot_path)
            if robot_bounds is None:
                continue
            robot_lower, robot_upper = robot_bounds
            expanded_lower = robot_lower - lower_margin
            expanded_upper = robot_upper + upper_margin
            obstacles.append((f"{robot_path}:articulated_bounds", expanded_lower, expanded_upper))
        if carried_object_path is not None:
            if carried_base_position_m is None:
                raise ValueError("carried_base_position_m is required with carried_object_path")
            carried_bounds = self.bounds(carried_object_path)
            if carried_bounds is None:
                raise ValueError(f"carried object has no bounds: {carried_object_path}")
            base = np.asarray(carried_base_position_m, dtype=np.float64)
            relative_lower = carried_bounds[0] - base
            relative_upper = carried_bounds[1] - base
            swept_margin = np.asarray((0.12, 0.12, 0.05), dtype=np.float64)
            for path, lower, upper in self._mobile_collision_bounds():
                if any(self._is_descendant(path, item) for item in ignored):
                    continue
                # Configuration-space obstacle for the carried object's full
                # AABB. A base position inside this box would make the carried
                # payload overlap the scene obstacle even when the base itself
                # remains clear.
                forbidden_lower = lower - relative_upper - swept_margin
                forbidden_upper = upper - relative_lower + swept_margin
                obstacles.append(
                    (f"{path}:carried:{carried_object_path}", forbidden_lower, forbidden_upper)
                )
        return tuple(obstacles)

    @staticmethod
    def _segment_available(
        start: np.ndarray,
        target: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> bool:
        start = np.asarray(start, dtype=float).copy()
        target = np.asarray(target, dtype=float).copy()
        start[2] = max(start[2], _GROUND_BODY_HEIGHT_M)
        target[2] = max(target[2], _GROUND_BODY_HEIGHT_M)
        nearby = np.all(
            (upper >= np.minimum(start, target)) & (lower <= np.maximum(start, target)), axis=1
        )
        if not np.any(nearby):
            return True
        direction = target - start
        moving = direction != 0.0
        if not np.any(moving):
            return False
        # Intersect the full segment with each box. The broad phase above
        # already excluded boxes separated on axes with zero motion.
        first = (lower[nearby][:, moving] - start[moving]) / direction[moving]
        last = (upper[nearby][:, moving] - start[moving]) / direction[moving]
        entry = np.max(np.minimum(first, last), axis=1)
        exit = np.min(np.maximum(first, last), axis=1)
        intersects = (entry <= exit) & (exit >= 0.0) & (entry <= 1.0)
        inside = (entry <= 0.0) & (exit >= 1.0)
        crosses = (entry > 0.0) & (exit < 1.0)
        if np.any(intersects & (inside | crosses)):
            return False

        # A parked chassis may be inside the inflated clearance margin.
        # Its route must leave that margin on the nearby side of the box.
        # Otherwise a small stopping residual can admit a traverse through
        # the actual prop, including the prop about to be grasped.
        nearby_lower, nearby_upper = lower[nearby, :2], upper[nearby, :2]
        for endpoint, other, overlaps in (
            (start, target, intersects & (entry <= 0.0)),
            (target, start, intersects & (exit >= 1.0)),
        ):
            lo, hi = nearby_lower[overlaps], nearby_upper[overlaps]
            if not len(lo):
                continue
            depth = np.concatenate((endpoint[:2] - lo, hi - endpoint[:2]), axis=1)
            outside = np.concatenate((other[:2] < lo, other[:2] > hi), axis=1)
            nearest = depth <= depth.min(axis=1, keepdims=True) + 1e-9
            if not np.all(np.any(nearest & outside, axis=1)):
                return False
        return True

    @staticmethod
    def _clear_corner_edges(start_xy, targets_xy, lower_xy, upper_xy):
        """Batch segment tests in the common horizontal plane of free corners.

        All corner endpoints were checked outside every expanded box. The
        scalar departure/arrival logic is still used for both service poses.
        """
        visible = np.ones(len(targets_xy), dtype=bool)
        if not len(lower_xy):
            return visible
        # Bound temporary storage independently of the number of CAD parts.
        batch = max(1, 65536 // len(lower_xy))
        low = lower_xy - start_xy
        high = upper_xy - start_xy
        outside = (low > 0) | (high < 0)
        for begin in range(0, len(targets_xy), batch):
            delta = targets_xy[begin:begin+batch, None, :] - start_xy
            parallel = delta == 0
            direction = np.where(parallel, 1.0, delta)
            a, b = low / direction, high / direction
            lo = np.where(parallel, np.where(outside, np.inf, -np.inf), np.minimum(a, b))
            hi = np.where(parallel, np.inf, np.maximum(a, b))
            entry = np.maximum(0, np.maximum(lo[:, :, 0], lo[:, :, 1]))
            exit_ = np.minimum(1, np.minimum(hi[:, :, 0], hi[:, :, 1]))
            visible[begin:begin+batch] = ~np.any(entry <= exit_, axis=1)
        return visible

    @staticmethod
    def _route_nodes(start, target, lower, upper, z, lower_xy, upper_xy):
        """Retain obstacle and corner order, including the first point of a near tie."""
        low, high = lower[:, :2] - 0.04, upper[:, :2] + 0.04
        corners = np.empty((len(lower), 4, 2))
        corners[:, :2, 0] = low[:, :1]
        corners[:, 2:, 0] = high[:, :1]
        corners[:, ::2, 1] = low[:, 1:]
        corners[:, 1::2, 1] = high[:, 1:]
        corners = corners.reshape(-1, 2)

        # Test the candidates in the common navigation plane. Keep memory
        # proportional to scene size even for large numbers of CAD parts.
        batch = max(1, 65536 // max(1, len(lower_xy)))
        free = np.empty(len(corners), dtype=bool)
        for i in range(0, len(corners), batch):
            x, y = corners[i : i + batch].T
            occupied = (
                (x[:, None] >= lower_xy[:, 0])
                & (x[:, None] <= upper_xy[:, 0])
                & (y[:, None] >= lower_xy[:, 1])
                & (y[:, None] <= upper_xy[:, 1])
            )
            free[i : i + batch] = ~occupied.any(axis=1)
        # A corner within one micrometre of a prior waypoint must not
        # introduce a zero-length edge. Only compare nearby grid cells.
        points = np.empty((len(corners) + 2, 3), dtype=float)
        points[:2] = (start, target)
        nearby: dict[tuple[int, int], list[int]] = {}
        count = 0
        for point in (start, target, *corners[free]):
            u, v = math.floor(point[0] * 1e6), math.floor(point[1] * 1e6)
            if count >= 2 and any(
                np.linalg.norm(point[:2] - points[k, :2]) < 1e-6
                for a in (u - 1, u, u + 1)
                for b in (v - 1, v, v + 1)
                for k in nearby.get((a, b), ())
            ):
                continue
            if count >= 2:
                points[count] = (point[0], point[1], z)
            nearby.setdefault((u, v), []).append(count)
            count += 1
        return points[:count]

    def plan_mobile_route(
        self,
        start_m: np.ndarray,
        target_m: np.ndarray,
        *,
        excluded_paths: tuple[str, ...] = (),
        moving_robot_path: str | None = None,
        carried_object_path: str | None = None,
        carried_base_position_m: np.ndarray | None = None,
        released_object: tuple[str, np.ndarray] | None = None,
        release_margin_m: float = 0.0,
    ) -> tuple[np.ndarray, ...] | None:
        """Plan an approach or a departure without altering a physical prim.

        For a departure the released load keeps its world orientation. Translate
        all its collision bounds to the proposed root position before planning.
        """
        start = np.asarray(start_m, dtype=np.float64)
        target = np.asarray(target_m, dtype=np.float64)
        obstacles = self._navigation_obstacles(
            excluded_paths=excluded_paths,
            moving_robot_path=moving_robot_path,
            carried_object_path=carried_object_path,
            carried_base_position_m=carried_base_position_m,
        )
        if not math.isfinite(release_margin_m) or release_margin_m < 0:
            raise ValueError("release margin must be finite and nonnegative")
        if released_object is not None:
            path, placement = released_object
            if carried_object_path or not any(
                self._is_descendant(p, path) for p, _, _ in obstacles
            ):
                raise ValueError("departure requires the released load's collision geometry")
            location = np.asarray(placement, dtype=float)
            if location.shape != (3,) or not np.isfinite(location).all():
                raise ValueError("release position requires three finite coordinates")
            delta = location - self.world_position(path)
            if abs(delta[2]) > 1e-4:
                raise ValueError("departure expects a finite placement on the same floor")
            margin = np.array([release_margin_m, release_margin_m, 0.0])
            obstacles = tuple(
                (p, lo + delta - margin, hi + delta + margin)
                if self._is_descendant(p, path) else (p, lo, hi)
                for p, lo, hi in obstacles
            )
        lower = np.asarray([lo for _, lo, _ in obstacles], dtype=np.float64).reshape(-1, 3)
        upper = np.asarray([hi for _, _, hi in obstacles], dtype=np.float64).reshape(-1, 3)
        if self._segment_available(start, target, lower, upper):
            return (target.copy(),)

        # Feasibility checks and action parameters often request exactly
        # the same path. Reuse only within this planning pass, after
        # expanding all robot, load and release margins for the current pose.
        plans = self._detours
        if plans is None:
            return self._detour(start, target, lower, upper)
        key = (start.tobytes(), target.tobytes(), lower.tobytes(), upper.tobytes())
        if key not in plans:
            # Bound the number of obstacle arrays retained in a large pass.
            if len(plans) >= 16:
                plans.pop(next(iter(plans)))
            plans[key] = self._detour(start, target, lower, upper)
        route = plans[key]
        return None if route is None else tuple(point.copy() for point in route)

    def _detour(self, start, target, lower, upper):
        navigation_z = max(float(start[2]), float(target[2]), _GROUND_BODY_HEIGHT_M)
        plane = (lower[:, 2] <= navigation_z) & (upper[:, 2] >= navigation_z)
        lower_xy, upper_xy = lower[plane, :2], upper[plane, :2]
        points = self._route_nodes(start, target, lower, upper, navigation_z, lower_xy, upper_xy)
        count = len(points)
        xy = points[:, :2]
        distances = np.full(count, np.inf, dtype=np.float64)
        previous = np.full(count, -1, dtype=np.int64)
        visited = np.zeros(count, dtype=bool)
        distances[0] = 0.0
        for _ in range(count):
            candidates = np.flatnonzero(~visited)
            if candidates.size == 0:
                break
            current = int(candidates[np.argmin(distances[candidates])])
            if not np.isfinite(distances[current]) or current == 1:
                break
            visited[current] = True
            if current >= 2:
                corners = candidates[candidates >= 2]
                visible = self._clear_corner_edges(xy[current], xy[corners], lower_xy, upper_xy)
                candidates = np.r_[candidates[candidates == 1], corners[visible]]
            for neighbor in candidates:
                neighbor_index = int(neighbor)
                if neighbor_index == current:
                    continue
                if (current < 2 or neighbor_index < 2) and not self._segment_available(
                    points[current], points[neighbor_index], lower, upper
                ):
                    continue
                tentative = distances[current] + float(
                    np.linalg.norm(points[neighbor_index][:2] - points[current][:2])
                )
                if tentative < distances[neighbor_index]:
                    distances[neighbor_index] = tentative
                    previous[neighbor_index] = current

        if not np.isfinite(distances[1]):
            return None
        route_indices = [1]
        while route_indices[-1] != 0:
            parent = int(previous[route_indices[-1]])
            if parent < 0:
                return None
            route_indices.append(parent)
        route_indices.reverse()
        return tuple(points[index].copy() for index in route_indices[1:])

    def mobile_path_available(
        self,
        start_m: np.ndarray,
        target_m: np.ndarray,
        *,
        excluded_paths: tuple[str, ...] = (),
        moving_robot_path: str | None = None,
        carried_object_path: str | None = None,
        carried_base_position_m: np.ndarray | None = None,
    ) -> bool:
        return (
            self.plan_mobile_route(
                start_m,
                target_m,
                excluded_paths=excluded_paths,
                moving_robot_path=moving_robot_path,
                carried_object_path=carried_object_path,
                carried_base_position_m=carried_base_position_m,
            )
            is not None
        )

    def mobile_base_pose_available(
        self,
        position_m: np.ndarray,
        *,
        excluded_paths: tuple[str, ...] = (),
    ) -> bool:
        """Check that a manipulation base pose itself clears scene geometry.

        Route segments may deliberately enter an inflated endpoint margin so a
        manipulator can service the target object.  That exception must not
        apply to unrelated obstacles at the final base pose: doing so can put
        the chassis directly through a nearby prop even though the route is
        reported as available.
        """

        position = np.asarray(position_m, dtype=np.float64)
        ignored = (
            self.config.countermeasure_robot_path,
            self.config.measurement_robot_path,
            *excluded_paths,
            *getattr(self.config, "ignored_collision_paths", ()),
        )
        clearance = float(self.config.mobile_clearance_m)
        for path, lower, upper in self._mobile_collision_bounds():
            if any(self._is_descendant(path, item) for item in ignored):
                continue
            inside_xy = bool(
                lower[0] - clearance <= position[0] <= upper[0] + clearance
                and lower[1] - clearance <= position[1] <= upper[1] + clearance
            )
            if inside_xy:
                return False
        return True

    def manipulator_reachable(
        self, target_m: np.ndarray, planned_base_m: np.ndarray | None = None
    ) -> bool:
        target = np.asarray(target_m, dtype=np.float64)
        robot = self.world_position(
            self.config.countermeasure_pose_path or self.config.countermeasure_robot_path
        )
        planned_base = robot if planned_base_m is None else np.asarray(planned_base_m)
        if self.controller is not None and hasattr(self.controller, "check_reachability"):
            try:
                return bool(
                    self.controller.check_reachability(target, base_position_m=planned_base)
                )
            except TypeError:
                if np.linalg.norm(planned_base - robot) <= 0.05:
                    return bool(self.controller.check_reachability(target))
            except NotImplementedError:
                pass
        radial = float(np.linalg.norm(target[:2] - planned_base[:2]))
        vertical = float(target[2] - planned_base[2])
        minimum_z, maximum_z = self.config.manipulator_vertical_range_m
        return radial <= self.config.manipulator_workspace_m and minimum_z <= vertical <= maximum_z

    def grasp_frame_available(self, object_path: str | None) -> bool:
        if not object_path:
            return True
        prim = self.stage.GetPrimAtPath(object_path)
        if not prim or not prim.IsValid():
            return False
        frame_name = str(self._attribute(prim, "rad:manipulation:graspFrame", ""))
        if not frame_name:
            return False
        frame = self.stage.GetPrimAtPath(f"{object_path.rstrip('/')}/{frame_name}")
        return bool(frame and frame.IsValid())

    def collision_free_placement(self, object_path: str | None, target_m: np.ndarray) -> bool:
        if not object_path:
            return True
        current_bounds = self.bounds(object_path)
        if current_bounds is None:
            return False
        current_center = (current_bounds[0] + current_bounds[1]) * 0.5
        half_extent = (current_bounds[1] - current_bounds[0]) * 0.5
        candidate_center = np.asarray(target_m, dtype=np.float64)
        candidate_lower = candidate_center - half_extent
        candidate_upper = candidate_center + half_extent
        ignored = (
            object_path,
            self.config.countermeasure_robot_path,
            self.config.measurement_robot_path,
        )
        for path, lower, upper in self._collision_bounds():
            if any(self._is_descendant(path, item) for item in ignored):
                continue
            if upper[2] <= candidate_lower[2] + 0.035:
                continue
            prim = self.stage.GetPrimAtPath(path)
            movable_neighbor = False
            while prim and prim.IsValid() and str(prim.GetPath()) != "/":
                movable = prim.GetAttribute("rad:manipulation:movable")
                if movable and movable.HasAuthoredValueOpinion() and bool(movable.Get()):
                    movable_neighbor = True
                    break
                prim = prim.GetParent()
            # A payload can be geometrically separate from another prop while
            # leaving too little room for the gripper and final arm descent.
            # Preserve a manipulation envelope around movable neighbors.
            manipulation_margin = 0.22 if movable_neighbor else 0.0
            margin = np.asarray(
                (manipulation_margin, manipulation_margin, 0.0),
                dtype=np.float64,
            )
            overlap = np.all(candidate_lower - margin < upper - 0.01) and np.all(
                candidate_upper + margin > lower + 0.01
            )
            if bool(overlap):
                return False
        return bool(np.all(np.isfinite(current_center)))

    def placement_stable(self, object_path: str | None, target_m: np.ndarray) -> bool:
        if not object_path:
            return True
        object_bounds = self.bounds(object_path)
        if object_bounds is None:
            return False
        half_height = float((object_bounds[1][2] - object_bounds[0][2]) * 0.5)
        bottom = float(target_m[2] - half_height)
        for path, lower, upper in self._collision_bounds():
            if self._is_descendant(path, object_path):
                continue
            supports_xy = bool(
                lower[0] <= target_m[0] <= upper[0] and lower[1] <= target_m[1] <= upper[1]
            )
            if supports_xy and -0.08 <= bottom - upper[2] <= 0.15:
                return True
        return False

    def disposal_capacity_available(self, object_path: str | None) -> bool:
        zone = self.stage.GetPrimAtPath(self.config.disposal_zone_path)
        if not zone or not zone.IsValid() or not object_path:
            return False
        target = self.stage.GetPrimAtPath(object_path)
        target_class = str(self._attribute(target, "rad:manipulation:disposalClass", ""))
        accepted = str(self._attribute(zone, "rad:disposal:acceptsClass", ""))
        return bool(target_class and target_class == accepted)

    def facts(
        self,
        *,
        object_path: str | None,
        target_m: np.ndarray,
        pickup_base_m: np.ndarray,
        placement_base_m: np.ndarray,
        requires_grasp: bool,
        pickup_manipulator_target_m: np.ndarray | None = None,
        placement_manipulator_target_m: np.ndarray | None = None,
        requires_disposal: bool = False,
    ) -> FeasibilityFacts:
        robot_position = self.countermeasure_base_position()
        path_to_pickup = self.mobile_path_available(
            robot_position,
            pickup_base_m,
            moving_robot_path=self.config.countermeasure_robot_path,
        )
        path_to_placement = self.mobile_path_available(
            pickup_base_m,
            placement_base_m,
            excluded_paths=(() if object_path is None else (object_path,)),
            moving_robot_path=self.config.countermeasure_robot_path,
            carried_object_path=object_path if requires_grasp else None,
            carried_base_position_m=pickup_base_m if requires_grasp else None,
        )
        pickup_pose_available = self.mobile_base_pose_available(
            pickup_base_m,
            excluded_paths=(() if object_path is None else (object_path,)),
        )
        placement_pose_available = self.mobile_base_pose_available(
            placement_base_m,
            excluded_paths=(() if object_path is None else (object_path,)),
        )
        pickup_target = (
            target_m if pickup_manipulator_target_m is None else pickup_manipulator_target_m
        )
        placement_target = (
            target_m if placement_manipulator_target_m is None else placement_manipulator_target_m
        )
        return FeasibilityFacts(
            mobile_path_available=(
                path_to_pickup
                and path_to_placement
                and pickup_pose_available
                and placement_pose_available
            ),
            manipulator_reachable=(
                True
                if not requires_grasp
                else self.manipulator_reachable(pickup_target, pickup_base_m)
                and self.manipulator_reachable(placement_target, placement_base_m)
            ),
            collision_free=self.collision_free_placement(object_path, target_m),
            grasp_frame_available=(
                True if not requires_grasp else self.grasp_frame_available(object_path)
            ),
            placement_stable=self.placement_stable(object_path, target_m),
            disposal_capacity_available=(
                True if not requires_disposal else self.disposal_capacity_available(object_path)
            ),
            robot_available=bool(
                self.stage.GetPrimAtPath(self.config.countermeasure_robot_path).IsValid()
            ),
        )


class IsaacActionCandidateGenerator:
    """Create truth-free planner inputs from USD geometry and a BeliefState."""

    def __init__(
        self,
        stage: Any,
        radiation_simulation: Any,
        *,
        controller: Any | None = None,
        config: SceneCandidateConfig | None = None,
    ) -> None:
        self.stage = stage
        self.simulation = radiation_simulation
        self.config = config or SceneCandidateConfig()
        self.probe = IsaacSceneFeasibilityProbe(stage, self.config, controller)
        self._latest: dict[str, ActionCandidate] = {}
        self._authored_local_center_by_path: dict[str, np.ndarray] = {}
        self._authored_grasp_from_root_by_path: dict[str, np.ndarray] = {}

    @staticmethod
    def _attribute(prim: Any, name: str, default: object = None) -> object:
        attribute = prim.GetAttribute(name)
        if not attribute or not attribute.HasAuthoredValueOpinion():
            return default
        value = attribute.Get()
        return default if value is None else value

    @staticmethod
    def _pose(position_m: np.ndarray, *, yaw_rad: float = 0.0) -> np.ndarray:
        pose = np.eye(4, dtype=np.float64)
        cosine = math.cos(yaw_rad)
        sine = math.sin(yaw_rad)
        pose[:2, :2] = np.asarray(((cosine, -sine), (sine, cosine)))
        pose[:3, 3] = np.asarray(position_m, dtype=np.float64)
        return pose

    @staticmethod
    def _safe_name(path: str) -> str:
        return path.strip("/").replace("/", "-").lower()

    def _center(self, prim_or_path: Any) -> np.ndarray:
        from pxr import Gf, Usd, UsdGeom

        prim = (
            self.stage.GetPrimAtPath(prim_or_path)
            if isinstance(prim_or_path, str)
            else prim_or_path
        )
        if not prim or not prim.IsValid():
            raise ValueError(f"USD prim does not exist: {prim_or_path}")
        if not UsdGeom.Imageable(prim):
            return self.probe.world_position(prim)
        path = str(prim.GetPath())
        local_center = self._authored_local_center_by_path.get(path)
        if local_center is None:
            local_bound = UsdGeom.BBoxCache(
                Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]
            ).ComputeUntransformedBound(prim)
            aligned = local_bound.ComputeAlignedRange()
            local_minimum = np.asarray(aligned.GetMin(), dtype=np.float64)
            local_maximum = np.asarray(aligned.GetMax(), dtype=np.float64)
            if not np.all(np.isfinite(local_minimum)) or not np.all(np.isfinite(local_maximum)):
                return self.probe.world_position(prim)
            local_center = (local_minimum + local_maximum) * 0.5
            self._authored_local_center_by_path[path] = local_center.copy()
        matrix = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
        return np.asarray(matrix.Transform(Gf.Vec3d(*local_center)), dtype=np.float64)

    def _robot_position(self, robot_path: str) -> np.ndarray:
        pose_path = robot_path
        if robot_path == self.config.countermeasure_robot_path:
            pose_path = self.config.countermeasure_pose_path or robot_path
        elif robot_path == self.config.measurement_robot_path:
            pose_path = self.config.measurement_pose_path or robot_path
        return self.probe.world_position(pose_path)

    def _grasp_from_root(self, object_prim: Any, frame_name: str) -> np.ndarray:
        from pxr import Gf, UsdGeom

        object_path = str(object_prim.GetPath())
        cached = self._authored_grasp_from_root_by_path.get(object_path)
        if cached is not None:
            return cached.copy()
        frame = self.stage.GetPrimAtPath(f"{object_path.rstrip('/')}/{frame_name}")
        if not frame or not frame.IsValid():
            raise ValueError(f"grasp frame does not exist: {object_path}/{frame_name}")
        cache = UsdGeom.XformCache()
        relative, _ = cache.ComputeRelativeTransform(frame, object_prim)
        local_grasp = relative.Transform(Gf.Vec3d())
        world = cache.GetLocalToWorldTransform(object_prim)
        world_origin = world.Transform(Gf.Vec3d())
        world_grasp = world.Transform(local_grasp)
        offset = np.asarray(world_grasp - world_origin, dtype=np.float64)
        if offset.shape != (3,) or not np.all(np.isfinite(offset)):
            raise ValueError(f"grasp offset is invalid: {object_path}/{frame_name}")
        self._authored_grasp_from_root_by_path[object_path] = offset.copy()
        return offset

    @staticmethod
    def _fitted_strengths(belief: BeliefState) -> dict[str, float]:
        strengths: dict[str, float] = {}
        for basis_id, value in zip(belief.basis_ids, belief.source_strength_bq, strict=True):
            path = basis_id.split("#", 1)[0]
            strengths[path] = strengths.get(path, 0.0) + float(value)
        return strengths

    def _public_estimates(self, belief: BeliefState) -> list[tuple[Any, float]]:
        """Keep nuisance terms in the fitted background out of the target list."""
        strengths = self._fitted_strengths(belief)
        return [
            (s, strengths[s.prim_path])
            for s in self.simulation.sources
            if not s.hidden_from_estimator and strengths.get(s.prim_path, 0.0) > 0
        ]

    def _preview_spectrum(self, isotope: str) -> tuple[np.ndarray, np.ndarray]:
        """Conditional line probabilities for the geometric preview per emitted photon."""
        lines = self.simulation.configuration.isotopes[isotope]
        energies = np.asarray([line.energy_keV for line in lines], dtype=float)
        weights = np.asarray([line.yield_per_decay for line in lines], dtype=float)
        if (
            not np.isfinite(energies).all()
            or np.any(energies <= 0)
            or not np.isfinite(weights).all()
            or np.any(weights < 0)
            or weights.sum() <= 0
        ):
            raise ValueError(f"invalid preview emission spectrum for {isotope}")
        return energies, weights / weights.sum()

    def _task_detector(self):
        locations = self.simulation.detectors
        if not locations:
            raise RuntimeError("the scene has no task detector")
        return next(
            (d for d in locations if d.prim_path == self.config.task_detector_path), locations[0]
        )

    def _task_rate(
        self,
        belief: BeliefState,
        action: CountermeasureAction | None = None,
        remaining_fraction: float = 1.0,
    ) -> float:
        """Predict gross cps from the same public templates as the estimator.

        Only the targeted column changes in this preview. Measured post-action
        geometry, contacts and fresh counts supersede this approximation.
        """
        sim = self.simulation
        location = self._task_detector()
        counter = sim.configuration.detectors[location.detector_id]
        strengths = self._fitted_strengths(belief)
        paths = [p for p in sim.belief_source_paths if strengths.get(p, 0) > 0]
        incident = float(sum(counter.background_cps_per_bin))
        if paths:
            response = sim.public_source_response(
                source_paths=paths, detector_paths=[location.prim_path]
            )
            rates = dict(
                zip(response.source_paths, response.source_rate_cps_per_bq[0], strict=True)
            )
            incident += sum(strengths[path] * rates[path] for path in paths)
            if action is not None and remaining_fraction < 1:
                target = action.target_prim_path
                if action.action_type in {ActionType.PLACE_SHIELD, ActionType.MOVE_SHIELD}:
                    focus = self._dominant_source(belief)
                    target = focus.prim_path if focus else None
                if target in rates:
                    loss = strengths[target] * (1.0 - max(0.0, remaining_fraction))
                    incident -= loss * rates[target]
                    if (
                        action.action_type == ActionType.DECONTAMINATE
                        and self.config.dry_wipes_to_storage
                        and action.parameters.get("treatment_method") == "dry_contact"
                    ):
                        zone = self.stage.GetPrimAtPath(self.config.disposal_zone_path)
                        receiver = self._attribute(zone, "rad:disposal:wipeReceiver", None)
                        dest = self.probe.world_position(receiver or self.config.disposal_zone_path)
                        source = next(
                            s for s, _ in self._public_estimates(belief) if s.prim_path == target
                        )
                        incident += loss * sim.public_point_rate(dest, source.isotope_id, location)
        return float(incident / (1 + counter.dead_time_s * incident))

    def _task_position(self) -> np.ndarray:
        prim = self.stage.GetPrimAtPath(self.config.task_detector_path)
        if prim and prim.IsValid():
            return self.probe.world_position(prim)
        if self.simulation.detectors:
            return np.asarray(self.simulation.detectors[0].position_m, dtype=np.float64)
        raise RuntimeError("the scene has no task detector")

    def _facts(
        self,
        *,
        object_path: str | None,
        target_m: np.ndarray,
        pickup_base_m: np.ndarray,
        placement_base_m: np.ndarray,
        requires_grasp: bool,
        pickup_manipulator_target_m: np.ndarray | None = None,
        placement_manipulator_target_m: np.ndarray | None = None,
        requires_disposal: bool = False,
    ) -> FeasibilityFacts:
        return self.probe.facts(
            object_path=object_path,
            target_m=target_m,
            pickup_base_m=pickup_base_m,
            placement_base_m=placement_base_m,
            requires_grasp=requires_grasp,
            pickup_manipulator_target_m=pickup_manipulator_target_m,
            placement_manipulator_target_m=placement_manipulator_target_m,
            requires_disposal=requires_disposal,
        )

    def _candidate(
        self,
        action: CountermeasureAction,
        belief: BeliefState,
        facts: FeasibilityFacts,
        *,
        target_m: np.ndarray,
        remaining_fraction: float,
        information_fraction: float = 0.0,
        tags: frozenset[str] = frozenset(),
    ) -> ActionCandidate:
        expected = self._task_rate(belief, action, remaining_fraction)
        uncertainty = float(np.sqrt(max(np.trace(belief.covariance), 0.0)))
        failed_facts = sum(
            not value
            for value in (
                facts.mobile_path_available,
                facts.manipulator_reachable,
                facts.collision_free,
                facts.grasp_frame_available,
                facts.placement_stable,
                facts.disposal_capacity_available,
                facts.robot_available,
            )
        )
        robot_position = self._robot_position(action.robot_id)
        distance = float(np.linalg.norm(np.asarray(target_m) - robot_position))
        dose_rate = expected * self.config.dose_proxy_to_sv_h
        metrics = ActionMetrics(
            expected_task_path_dose_sv=dose_rate * action.predicted_duration_s / 3600.0,
            expected_peak_dose_rate_sv_h=dose_rate,
            residual_source_uncertainty=uncertainty * max(remaining_fraction, 0.05),
            action_time_s=action.predicted_duration_s,
            resource_cost=float(sum(action.resource_cost.values())),
            robot_execution_risk=failed_facts / 7.0,
            expected_information_gain=uncertainty * information_fraction,
            distance_to_target_m=distance,
        )
        candidate = ActionCandidate(action, metrics, facts, tags)
        self._latest[action.action_id] = candidate
        return candidate

    def _base_for_end_effector(
        self,
        target_m: np.ndarray,
        *,
        robot_z: float,
        yaw_rad: float = 0.0,
        offset_m: tuple[float, float, float] | None = None,
    ) -> np.ndarray:
        offset = np.asarray(
            self.config.end_effector_offset_m if offset_m is None else offset_m,
            dtype=np.float64,
        )
        cosine = math.cos(yaw_rad)
        sine = math.sin(yaw_rad)
        rotated_offset = np.asarray(
            (
                cosine * offset[0] - sine * offset[1],
                sine * offset[0] + cosine * offset[1],
                offset[2],
            ),
            dtype=np.float64,
        )
        result = np.asarray(target_m, dtype=np.float64) - rotated_offset
        result[2] = robot_z
        return result

    def _route(
        self,
        start_m: np.ndarray,
        target_m: np.ndarray,
        object_path: str,
        *,
        carrying: bool = False,
    ) -> list[list[float]]:
        route = self.probe.plan_mobile_route(
            start_m,
            target_m,
            excluded_paths=((object_path,) if carrying else ()),
            moving_robot_path=self.config.countermeasure_robot_path,
            carried_object_path=object_path if carrying else None,
            carried_base_position_m=start_m if carrying else None,
        )
        return [] if route is None else [waypoint.tolist() for waypoint in route]

    def _measurement_candidates(self, belief: BeliefState) -> list[ActionCandidate]:
        robot = self._robot_position(self.config.measurement_robot_path)
        candidates: list[ActionCandidate] = []
        for prim in self.stage.Traverse():
            if self._attribute(prim, "rad:role", "") != "detector_station":
                continue
            target = self.probe.world_position(prim)
            route = self.probe.plan_mobile_route(
                robot,
                target,
                moving_robot_path=self.config.measurement_robot_path,
            )
            facts = FeasibilityFacts(mobile_path_available=route is not None)
            action = CountermeasureAction(
                action_id=f"measure-{self._safe_name(str(prim.GetPath()))}",
                action_type=ActionType.MEASURE,
                robot_id=self.config.measurement_robot_path,
                target_prim_path=str(prim.GetPath()),
                target_pose_world=self._pose(target),
                parameters={
                    "detector_path": str(prim.GetPath()),
                    "base_route_m": (
                        [] if route is None else [waypoint.tolist() for waypoint in route]
                    ),
                },
                predicted_duration_s=self.config.measurement_duration_s,
            )
            candidates.append(
                self._candidate(
                    action,
                    belief,
                    facts,
                    target_m=target,
                    remaining_fraction=1.0,
                    information_fraction=0.25,
                    tags=frozenset({"measurement", "scene_derived"}),
                )
            )
        return candidates

    def _decon_candidates(self, belief: BeliefState) -> list[ActionCandidate]:
        robot = self._robot_position(self.config.countermeasure_robot_path)
        base_start = self.probe.countermeasure_base_position()
        candidates: list[ActionCandidate] = []
        for prim in self.stage.Traverse():
            if not bool(self._attribute(prim, "rad:decon:enabled", False)):
                continue
            target = self._center(prim)
            base = self._base_for_end_effector(
                target,
                robot_z=float(robot[2]),
                offset_m=self.config.decon_end_effector_offset_m,
            )
            substrate = str(self._attribute(prim, "rad:decon:substrateMaterialId", ""))
            model_uri_value = self._attribute(prim, "rad:decon:treatmentModelUri", "")
            model_uri = str(getattr(model_uri_value, "path", model_uri_value))
            model_sha256 = str(self._attribute(prim, "rad:decon:treatmentModelSha256", ""))
            layer_path = str(self.stage.GetRootLayer().realPath or "")
            base_directory = Path(layer_path).resolve().parent if layer_path else Path.cwd()
            treatment_model = load_treatment_material_model(
                resolve_asset_uri(model_uri, base_directory),
                expected_file_sha256=model_sha256,
                expected_substrate_material_id=substrate,
            )
            facts = self._facts(
                object_path=None,
                target_m=target,
                pickup_base_m=base,
                placement_base_m=base,
                requires_grasp=False,
            )
            route = self.probe.plan_mobile_route(
                base_start,
                base,
                moving_robot_path=self.config.countermeasure_robot_path,
            )
            dry_action = CountermeasureAction(
                action_id=f"decon-{self._safe_name(str(prim.GetPath()))}",
                action_type=ActionType.DECONTAMINATE,
                robot_id=self.config.countermeasure_robot_path,
                target_prim_path=str(prim.GetPath()),
                target_region={"surface_path": str(prim.GetPath())},
                target_pose_world=self._pose(target),
                parameters={
                    "surface_path": str(prim.GetPath()),
                    "decon_profile": str(
                        self._attribute(
                            prim,
                            "rad:decon:profile",
                            "full_coverage_serpentine_raster",
                        )
                    ),
                    "raster_rows": int(self._attribute(prim, "rad:decon:rasterRows", 6)),
                    "duration_s": self.config.decon_duration_s,
                    "pickup_base_position_m": base.tolist(),
                    "placement_base_position_m": base.tolist(),
                    "pickup_base_route_m": (
                        [] if route is None else [waypoint.tolist() for waypoint in route]
                    ),
                    "pickup_base_yaw_rad": 0.0,
                    "decon_media": self.config.decon_duration_s,
                    "treatment_method": "dry_contact",
                    "treatment_model_id": treatment_model.model_id,
                    "treatment_numeric_sha256": treatment_model.numeric_sha256,
                },
                predicted_duration_s=self.config.decon_duration_s,
            )
            candidates.append(
                self._candidate(
                    dry_action,
                    belief,
                    facts,
                    target_m=target,
                    remaining_fraction=max(
                        0.0,
                        1.0 - treatment_model.dry_contact.efficiency_mean,
                    ),
                    tags=frozenset({"decontamination", "dry_contact", "scene_derived"}),
                )
            )
            if self.config.enable_water_jet_candidates:
                if (
                    self.config.water_flow_rate_l_min <= 0.0
                    or not 0.0 <= self.config.water_recovery_fraction <= 1.0
                ):
                    raise ValueError("water candidate configuration is invalid")
                clean_water_l = (
                    self.config.water_flow_rate_l_min / 60.0 * self.config.decon_duration_s
                )
                wastewater_l = clean_water_l * self.config.water_recovery_fraction
                bounds = self.probe.bounds(prim)
                if bounds is None:
                    raise ValueError("water candidate surface has no finite bounds")
                extents = np.sort(np.maximum(bounds[1] - bounds[0], 1.0e-6))
                surface_area_m2 = float(extents[-1] * extents[-2])
                removal_fraction = 1.0 - math.exp(
                    -treatment_model.water_jet.removal_coefficient_m2_per_l
                    * clean_water_l
                    * treatment_model.water_jet.washability_mean
                    / surface_area_m2
                )
                water_action = CountermeasureAction(
                    action_id=f"water-decon-{self._safe_name(str(prim.GetPath()))}",
                    action_type=ActionType.DECONTAMINATE,
                    robot_id=self.config.countermeasure_robot_path,
                    target_prim_path=str(prim.GetPath()),
                    target_region={"surface_path": str(prim.GetPath())},
                    target_pose_world=self._pose(target),
                    parameters={
                        **dry_action.parameters,
                        "decon_media": 0.0,
                        "treatment_method": "water_jet",
                        "clean_water_l": clean_water_l,
                        "wastewater_l": wastewater_l,
                        "water_flow_rate_l_min": self.config.water_flow_rate_l_min,
                    },
                    predicted_duration_s=self.config.decon_duration_s,
                )
                candidates.append(
                    self._candidate(
                        water_action,
                        belief,
                        facts,
                        target_m=target,
                        remaining_fraction=max(0.0, 1.0 - removal_fraction),
                        tags=frozenset({"decontamination", "water_jet", "scene_derived"}),
                    )
                )
        return candidates

    def _shield_reduction(self, shield: Any, belief: BeliefState | None = None) -> float:
        """Normal-incidence direct estimate for the candidate preview only."""
        material_id = str(self._attribute(shield, "rad:material:id", "lead"))
        configuration = self.simulation.configuration
        if belief is None:
            # A material-only preview is unambiguous for a single configured spectrum.
            (isotope,) = self.simulation.configuration.isotopes
        else:
            focus = self._dominant_source(belief)
            if focus is None:
                raise ValueError("shield preview requires an estimated public source")
            isotope = focus.isotope_id
        lines, weights = self._preview_spectrum(isotope)
        model = configuration.buildup_model
        if isinstance(model, MultipleScatterModel):
            material = photon_materials(model.density_g_cm3).get(material_id)
            grid = material.energies_keV
            if lines.min() < grid[0] or lines.max() > grid[-1]:
                raise ValueError("shield preview outside photon coefficient grid")
            # The collision solver interpolates linearly in energy between knots.
            coefficients = np.interp(lines, grid, material.linear_attenuation_m_inv)
        else:
            coefficients = interpolate_attenuation_m_inv(
                lines, *configuration.materials[material_id], material_id=material_id
            )
        # The support feet and handle can be much wider than the absorber.
        thickness = self._attribute(shield, "rad:shield:thicknessM", None)
        if thickness is None:
            bounds = self.probe.bounds(shield)
            thickness = 0.05 if bounds is None else float(np.min(bounds[1] - bounds[0]))
        thickness = float(thickness)
        if not np.isfinite(thickness) or thickness <= 0:
            raise ValueError("shield thickness must be finite and positive")
        return float(weights @ np.exp(-coefficients * thickness))

    def _dominant_source(self, belief: BeliefState) -> Any | None:
        candidates = self._public_estimates(belief)
        if not candidates:
            return None
        return max(candidates, key=lambda pair: (pair[1], pair[0].prim_path))[0]

    def _shield_focus_position(self, belief: BeliefState) -> np.ndarray | None:
        """Choose the dominant public source's geometric center, not its first ray.

        A surface's total estimated activity is independent of its quadrature
        sample count and triangle ordering. Private activity weights are never
        used to choose a placement target.
        """
        source = self._dominant_source(belief)
        if source is None:
            return None
        return np.mean(np.asarray(source.positions_m, dtype=float), axis=0)

    def _shield_candidates(
        self, belief: BeliefState, *, target_path: str | None = None
    ) -> list[ActionCandidate]:
        source = self._shield_focus_position(belief)
        if source is None:
            return []
        protected = self._task_position()
        robot = self._robot_position(self.config.countermeasure_robot_path)
        base_start = self.probe.countermeasure_base_position()
        candidates: list[ActionCandidate] = []
        for shield in self.stage.Traverse():
            if self._attribute(shield, "rad:role", "") != "shield":
                continue
            if not bool(self._attribute(shield, "rad:shield:movable", False)):
                continue
            shield_path = str(shield.GetPath())
            if target_path is not None and shield_path != target_path:
                continue
            deployed = bool(self._attribute(shield, "rad:shield:deployed", False))
            deployment_state = "deployed" if deployed else "available"
            pickup = self._center(shield)
            shield_root = self.probe.world_position(shield)
            root_from_center = shield_root - pickup
            frame_name = str(self._attribute(shield, "rad:manipulation:graspFrame", ""))
            grasp_position = self.probe.world_position(f"{shield_path.rstrip('/')}/{frame_name}")
            grasp_from_root = self._grasp_from_root(shield, frame_name)
            pickup_base = self._base_for_end_effector(grasp_position, robot_z=float(robot[2]))
            reduction = self._shield_reduction(shield, belief)
            for fraction in self.config.shield_line_fractions:
                target = source + fraction * (protected - source)
                target[2] = pickup[2]
                target_root = target + root_from_center
                placement_options: list[tuple[float, np.ndarray, np.ndarray, FeasibilityFacts]] = []
                # This panel has one physical service handle on its west face.
                # The controller preserves the payload's world orientation, so
                # a pi-yaw fallback would put the Ridgeback east of the plate
                # while its arm still reaches through to the west handle. That
                # overlaps the chassis and payload at release. Keep the base on
                # the authored handle side until orientation-aware payload
                # rotation or a verified second grasp frame is implemented.
                for placement_yaw in (0.0,):
                    target_grasp = target_root + grasp_from_root
                    placement_base = self._base_for_end_effector(
                        target_grasp,
                        robot_z=float(robot[2]),
                        yaw_rad=placement_yaw,
                    )
                    option_facts = self._facts(
                        object_path=shield_path,
                        target_m=target,
                        pickup_base_m=pickup_base,
                        placement_base_m=placement_base,
                        requires_grasp=True,
                        pickup_manipulator_target_m=grasp_position,
                        placement_manipulator_target_m=target_grasp,
                    )
                    placement_options.append(
                        (placement_yaw, target_grasp, placement_base, option_facts)
                    )
                placement_yaw, target_grasp, placement_base, facts = next(
                    (
                        option
                        for option in placement_options
                        if option[3].mobile_path_available and option[3].manipulator_reachable
                    ),
                    placement_options[0],
                )
                action = CountermeasureAction(
                    action_id=(
                        f"shield-{self._safe_name(shield_path)}-{int(round(fraction * 100)):02d}"
                    ),
                    # The identifier intentionally remains stable across this
                    # state transition.  A confirmed multi-step workflow can
                    # therefore re-resolve the same placement option against
                    # the live scene and receive MOVE_SHIELD after deployment.
                    action_type=(ActionType.MOVE_SHIELD if deployed else ActionType.PLACE_SHIELD),
                    robot_id=self.config.countermeasure_robot_path,
                    target_prim_path=shield_path,
                    target_pose_world=self._pose(target_root),
                    parameters={
                        "object_path": shield_path,
                        "pickup_base_position_m": pickup_base.tolist(),
                        "placement_base_position_m": placement_base.tolist(),
                        "pickup_base_route_m": self._route(base_start, pickup_base, shield_path),
                        "placement_base_route_m": self._route(
                            pickup_base,
                            placement_base,
                            shield_path,
                            carrying=True,
                        ),
                        "pickup_base_yaw_rad": 0.0,
                        "placement_base_yaw_rad": placement_yaw,
                        "shield_type": str(self._attribute(shield, "rad:material:id", "default")),
                        "shield_units": (
                            0
                            if deployed
                            else int(self._attribute(shield, "rad:shield:resourceUnits", 1))
                        ),
                        "placement_fraction": float(fraction),
                        "deployment_state": deployment_state,
                    },
                    predicted_duration_s=self.config.shield_duration_s,
                )
                candidates.append(
                    self._candidate(
                        action,
                        belief,
                        facts,
                        target_m=target,
                        remaining_fraction=reduction,
                        tags=frozenset({"shield", "scene_derived"}),
                    )
                )
        return candidates

    def _object_candidates(
        self, belief: BeliefState, *, target_path: str | None = None, include_disposal: bool = True
    ) -> list[ActionCandidate]:
        robot = self._robot_position(self.config.countermeasure_robot_path)
        base_start = self.probe.countermeasure_base_position()
        zone = self.stage.GetPrimAtPath(self.config.disposal_zone_path)
        if not zone or not zone.IsValid():
            return []
        zone_position = self._center(zone)
        candidates: list[ActionCandidate] = []
        for prim in self.stage.Traverse():
            if not bool(self._attribute(prim, "rad:manipulation:movable", False)):
                continue
            if self._attribute(prim, "rad:role", "") == "shield":
                continue
            object_path = str(prim.GetPath())
            if target_path is not None and target_path != object_path:
                continue
            object_root = self.probe.world_position(prim)
            placement_reference = str(
                self._attribute(prim, "rad:manipulation:placementReference", "")
            )
            if placement_reference != "root":
                raise ValueError(
                    f"{object_path} requires rad:manipulation:placementReference='root'"
                )
            pickup_center = self._center(prim)
            center_from_root = pickup_center - object_root
            frame_name = str(self._attribute(prim, "rad:manipulation:graspFrame", ""))
            grasp_position = self.probe.world_position(f"{object_path.rstrip('/')}/{frame_name}")
            grasp_from_root = self._grasp_from_root(prim, frame_name)
            try:
                base_stand_off_m = float(
                    self._attribute(prim, "rad:manipulation:baseStandOffM", math.nan)
                )
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{object_path} has invalid rad:manipulation:baseStandOffM"
                ) from error
            if not math.isfinite(base_stand_off_m) or not 0.0 < base_stand_off_m <= 0.95:
                raise ValueError(
                    f"{object_path} requires 0 < rad:manipulation:baseStandOffM <= 0.95"
                )
            object_base_offset = (base_stand_off_m, 0.0, 0.0)
            pickup_base = self._base_for_end_effector(
                grasp_position,
                robot_z=float(robot[2]),
                offset_m=object_base_offset,
            )
            parking_offset = np.asarray(
                self._attribute(prim, "rad:manipulation:parkingOffsetM", ()),
                dtype=np.float64,
            )
            if (
                parking_offset.shape != (3,)
                or not np.all(np.isfinite(parking_offset))
                or abs(float(parking_offset[2])) > 1.0e-9
            ):
                raise ValueError(
                    f"{object_path} requires a finite horizontal rad:manipulation:parkingOffsetM"
                )
            parking_root = zone_position + parking_offset
            parking_root[2] = object_root[2]
            parking_center = parking_root + center_from_root
            parking_grasp = parking_root + grasp_from_root
            placement = None
            for placement_yaw in (0.0, math.pi, math.pi / 2.0, -math.pi / 2.0):
                option_base = self._base_for_end_effector(
                    parking_grasp,
                    robot_z=float(robot[2]),
                    yaw_rad=placement_yaw,
                    offset_m=object_base_offset,
                )
                option_facts = self._facts(
                    object_path=object_path,
                    target_m=parking_center,
                    pickup_base_m=pickup_base,
                    placement_base_m=option_base,
                    requires_grasp=True,
                    pickup_manipulator_target_m=grasp_position,
                    placement_manipulator_target_m=parking_grasp,
                )
                option = placement_yaw, option_base, option_facts
                if placement is None:
                    placement = option
                if (
                    option_facts.mobile_path_available and option_facts.manipulator_reachable
                    and option_facts.collision_free and option_facts.placement_stable
                ):
                    placement = option
                    break
            placement_yaw, placement_base, facts = placement
            action = CountermeasureAction(
                action_id=f"move-{self._safe_name(object_path)}",
                action_type=ActionType.MOVE_OBJECT,
                robot_id=self.config.countermeasure_robot_path,
                target_prim_path=object_path,
                target_pose_world=self._pose(parking_root),
                parameters={
                    "object_path": object_path,
                    "pickup_base_position_m": pickup_base.tolist(),
                    "placement_base_position_m": placement_base.tolist(),
                    "pickup_base_route_m": self._route(base_start, pickup_base, object_path),
                    "placement_base_route_m": self._route(
                        pickup_base,
                        placement_base,
                        object_path,
                        carrying=True,
                    ),
                    "pickup_base_yaw_rad": 0.0,
                    "placement_base_yaw_rad": placement_yaw,
                },
                predicted_duration_s=self.config.object_duration_s,
            )
            candidates.append(
                self._candidate(
                    action,
                    belief,
                    facts,
                    target_m=parking_root,
                    remaining_fraction=(0.5 if object_path in belief.basis_ids else 1.0),
                    tags=frozenset({"object_move", "scene_derived"}),
                )
            )
            if not include_disposal or not bool(
                self._attribute(prim, "rad:manipulation:removable", False)
            ):
                continue
            # A removable object may first have been parked next to the
            # disposal zone.  Re-approaching that grasp from yaw zero places
            # the chassis between the payload and the zone and leaves the
            # elevated pre-grasp outside Franka's collision-free workspace.
            # Approach from the opposite side while preserving the validated
            # 0.90 m object stand-off.
            removal_root = zone_position.copy()
            removal_root[2] = object_root[2]
            removal_center = removal_root + center_from_root
            # The controller keeps the payload's world orientation fixed
            # while the base turns.  Preserve the authored grasp offset too;
            # rotating it here would send the carried drum one metre north
            # before asking the arm to move it back at the disposal zone.
            removal_grasp = removal_root + grasp_from_root
            removal = None
            yaws = (math.pi, 0.0, math.pi / 2.0, -math.pi / 2.0)
            for removal_pickup_yaw in yaws:
                option_pickup_base = self._base_for_end_effector(
                    grasp_position,
                    robot_z=float(robot[2]),
                    yaw_rad=removal_pickup_yaw,
                    offset_m=object_base_offset,
                )
                for removal_yaw in yaws:
                    option_removal_base = self._base_for_end_effector(
                        removal_grasp,
                        robot_z=float(robot[2]),
                        yaw_rad=removal_yaw,
                        offset_m=object_base_offset,
                    )
                    option_facts = self._facts(
                        object_path=object_path,
                        target_m=removal_center,
                        pickup_base_m=option_pickup_base,
                        placement_base_m=option_removal_base,
                        requires_grasp=True,
                        pickup_manipulator_target_m=grasp_position,
                        placement_manipulator_target_m=removal_grasp,
                        requires_disposal=True,
                    )
                    option = (
                        removal_pickup_yaw, option_pickup_base, removal_yaw,
                        option_removal_base, option_facts,
                    )
                    if removal is None:
                        removal = option
                    if all(vars(option_facts).values()):
                        removal = option
                        break
                else:
                    continue
                break
            (
                removal_pickup_yaw,
                removal_pickup_base,
                removal_yaw,
                removal_base,
                removal_facts,
            ) = removal
            remove = CountermeasureAction(
                action_id=f"remove-{self._safe_name(object_path)}",
                action_type=ActionType.REMOVE_OBJECT,
                robot_id=self.config.countermeasure_robot_path,
                target_prim_path=object_path,
                target_pose_world=self._pose(removal_root, yaw_rad=removal_yaw),
                parameters={
                    "object_path": object_path,
                    "disposal_zone_path": self.config.disposal_zone_path,
                    "pickup_base_position_m": removal_pickup_base.tolist(),
                    "placement_base_position_m": removal_base.tolist(),
                    "pickup_base_route_m": self._route(
                        base_start, removal_pickup_base, object_path
                    ),
                    "placement_base_route_m": self._route(
                        removal_pickup_base,
                        removal_base,
                        object_path,
                        carrying=True,
                    ),
                    "pickup_base_yaw_rad": removal_pickup_yaw,
                    "placement_base_yaw_rad": removal_yaw,
                    # Removal ends inside a bounded disposal zone.  Allow the
                    # released rigid body to settle naturally, then apply the
                    # stricter zone-containment check before disabling it.
                    "placement_settle_tolerance_m": 0.25,
                },
                predicted_duration_s=self.config.object_duration_s,
            )
            candidates.append(
                self._candidate(
                    remove,
                    belief,
                    removal_facts,
                    target_m=removal_root,
                    remaining_fraction=(0.0 if object_path in belief.basis_ids else 1.0),
                    tags=frozenset({"object_remove", "scene_derived"}),
                )
            )
        return candidates

    def generate_all(
        self, belief: BeliefState, diagnosis: object | None = None
    ) -> tuple[ActionCandidate, ...]:
        del diagnosis
        self.probe.invalidate_collision_cache()
        self._latest.clear()
        candidates = [
            *self._measurement_candidates(belief),
            *self._decon_candidates(belief),
            *self._shield_candidates(belief),
            *self._object_candidates(belief),
        ]
        return tuple(candidates)

    def generate_measurement_actions(self, belief: BeliefState) -> tuple[ActionCandidate, ...]:
        self.probe.invalidate_collision_cache()
        return tuple(self._measurement_candidates(belief))

    def generate_for_action(
        self, belief: BeliefState, action_type: ActionType, target_path: str | None
    ) -> tuple[ActionCandidate, ...]:
        """Replan the requested operation against live geometry before execution."""
        self._latest.clear()
        if action_type in {ActionType.PLACE_SHIELD, ActionType.MOVE_SHIELD}:
            # A deployed shield can switch between placement and movement
            # without changing the operator's selected identifier.
            self.probe.invalidate_collision_cache()
            return tuple(self._shield_candidates(belief, target_path=target_path))
        if action_type == ActionType.DECONTAMINATE:
            return self.generate_decon_actions(belief)
        if action_type == ActionType.MEASURE:
            return self.generate_measurement_actions(belief)
        if action_type in {ActionType.MOVE_OBJECT, ActionType.REMOVE_OBJECT}:
            self.probe.invalidate_collision_cache()
            return tuple(
                self._object_candidates(
                    belief,
                    target_path=target_path,
                    include_disposal=action_type == ActionType.REMOVE_OBJECT,
                )
            )
        return self.generate_all(belief)

    def plan_measurement_return(self, home_position_m):
        """Replan against current geometry after any preceding station or intervention."""
        self.probe.invalidate_collision_cache()
        current = self._robot_position(self.config.measurement_robot_path)
        return self.probe.plan_mobile_route(
            current,
            np.asarray(home_position_m, dtype=float),
            moving_robot_path=self.config.measurement_robot_path,
        )

    def generate_decon_actions(self, belief: BeliefState) -> tuple[ActionCandidate, ...]:
        self.probe.invalidate_collision_cache()
        return tuple(self._decon_candidates(belief))

    def generate_shield_actions(self, belief: BeliefState) -> tuple[ActionCandidate, ...]:
        self.probe.invalidate_collision_cache()
        return tuple(self._shield_candidates(belief))

    def generate_move_remove_actions(self, belief: BeliefState) -> tuple[ActionCandidate, ...]:
        self.probe.invalidate_collision_cache()
        return tuple(self._object_candidates(belief))

    def preview(self, action: CountermeasureAction, belief: BeliefState) -> dict[str, object]:
        candidate = self._latest.get(action.action_id)
        if candidate is None:
            raise KeyError(f"action was not generated from the current scene: {action.action_id}")
        baseline = self._task_rate(belief)
        peak = candidate.metrics.expected_peak_dose_rate_sv_h
        predicted_rate = peak / self.config.dose_proxy_to_sv_h
        return {
            "action_id": action.action_id,
            "detector_path": self._task_detector().prim_path,
            "baseline_rate_proxy_cps": baseline,
            "predicted_rate_proxy_cps": predicted_rate,
            "belief_revision": vars(belief.revision),
            "truth_accessed": False,
        }

    def evaluate_task(self, belief: BeliefState) -> tuple[float, float]:
        rate = self._task_rate(belief)
        peak_sv_h = rate * self.config.dose_proxy_to_sv_h
        return peak_sv_h / 3600.0, peak_sv_h
