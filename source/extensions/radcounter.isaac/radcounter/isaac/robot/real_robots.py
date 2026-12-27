"""Real Isaac Sim robot assets and articulated countermeasure motions.

This module deliberately keeps Isaac imports inside runtime methods so the
extension package remains importable by ordinary unit tests.  Task motion is
performed through articulation targets and PhysX constraints; no operation
uses USD transform teleportation after physics starts.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from radcounter.isaac.planning.loaded_motion import (
    CARRY_ARRIVAL_YAW_TOLERANCE_RAD,
    CARRY_PLACEMENT_YAW_TOLERANCE_RAD,
    LEVEL_CARRY,
    TERRAIN_CARRY,
    CarryLimits,
    LoadedLeg,
    capture_loaded_sweep,
    loaded_detour,
    plan_loaded_legs,
)

from radcounter.core.experiments import EvidenceClass

from .arm_kinematics import arm_fraction, arm_steps, constrained_urdf
from .disposal import apply_disposal_state, contains_released_payload, disposal_configuration
from .dry_contact_tool import (
    PAD_CONTACT_APPROACH_SPEED_M_S,
    PAD_FACE_OFFSET_M,
    PAD_JOINT_NAME,
    PAD_MIN_FORCE_N,
    PAD_NOMINAL_COMPRESSION_M,
    PAD_RELIEF_COMPRESSION_M,
    PAD_RELIEF_FORCE_N,
    PAD_SCAN_SEGMENT_M,
    PAD_STROKE_M,
    bind_compliant_pad,
    pad_collision,
    pad_depth_offset_m,
)
from .handling import (
    KeyContact,
    enable_contact_reporting,
    engagement,
    path_id,
    quiet_and_upright,
    supported_by,
)
from .mecanum import (
    ROLLER_COUNT,
    WHEEL_DRIVE_NAMES,
    WHEEL_HALF_LENGTH_M,
    WHEEL_HALF_TRACK_M,
    author_ridgeback_wheels,
    mecanum_joint_velocities,
    mecanum_wheel_odometry,
)

FrameCallback = Callable[[float, int], None]
NavigationProgressCallback = Callable[
    [int, tuple[float, float, float], tuple[float, float], float], None
]
OperationProgressCallback = Callable[[Mapping[str, object]], None]

RIDGEBACK_TRANSIT_SPEED_M_S = 0.40
RIDGEBACK_ALIGNMENT_SPEED_M_S = 0.25
RIDGEBACK_LATERAL_SPEED_M_S = 0.15
RIDGEBACK_TURN_SPEED_RAD_S = 0.50
RIDGEBACK_LINEAR_ACCELERATION_M_S2 = 0.8
RIDGEBACK_ANGULAR_ACCELERATION_RAD_S2 = 1.2
RIDGEBACK_SHORT_MOVE_M = 0.22


def handle_approach(grasp_position, base_xy, lift_m, reachable):
    """Enter vertically over the crossbar even at the edge of arm reach.

    A high point directly over a handle can be outside the workspace while
    the handle and its lower vertical clearance point remain reachable.
    Keep the original high clearance on the inboard side of the approach.
    """
    grasp = np.asarray(grasp_position, dtype=float)
    high = grasp + (0.0, 0.0, lift_m)
    if reachable(high):
        return (high,)
    delta = np.asarray(base_xy, dtype=float) - grasp[:2]
    distance = np.linalg.norm(delta)
    if distance > 0.14:
        inboard = high.copy()
        inboard[:2] += delta * (0.14 / distance)
        vertical = grasp + (0.0, 0.0, 0.08)
        if reachable(inboard) and reachable(vertical):
            return inboard, vertical
    # Leave the actual IK failure and the measured pose visible to the caller.
    return (high,)


class _PadOverload(RuntimeError):
    """Interrupt a stroke so the controller can withdraw a loaded tool."""


class _PadNeedsRelief(RuntimeError):
    """Pause a wipe to release load before the pad reaches its operating limit."""


def _wipe_steps(distance_m: float, peak_m_s: float, mean_m_s: float | None) -> int:
    """60 Hz quintic smoothstep, whose peak slope is 1.875 times its mean."""
    if not math.isfinite(peak_m_s) or peak_m_s <= 0:
        raise ValueError("peak wipe speed must be positive and finite")
    peak_ticks = math.ceil(1.875 * distance_m * 60.0 / peak_m_s)
    if mean_m_s is None:
        return max(75, peak_ticks)
    if not math.isfinite(mean_m_s) or mean_m_s <= 0:
        raise ValueError("mean wipe speed must be positive and finite")
    return max(24, peak_ticks, math.ceil(distance_m * 60.0 / mean_m_s))


@dataclass(frozen=True, slots=True)
class RealRobotAssetConfig:
    countermeasure_asset: str = "/Isaac/Robots/Clearpath/RidgebackFranka/ridgeback_franka.usd"
    measurement_asset: str = "/Isaac/Robots/NVIDIA/NovaCarter/nova_carter.usd"
    countermeasure_root: str = "/World/CountermeasureRobot"
    measurement_root: str = "/World/MeasurementRobot"
    measurement_articulation: str = "/World/MeasurementRobot/chassis_link"
    detector_path: str = "/World/MeasurementRobot/chassis_link/Detector"
    panda_base_path: str = "/World/CountermeasureRobot/panda_link0"
    panda_hand_path: str = "/World/CountermeasureRobot/panda_hand"
    decon_tool_path: str = "/World/CountermeasureRobot/panda_hand/RadCounterDeconTool/ContactPad"
    shield_path: str = "/World/LeadShield"
    shield_grasp_path: str = "/World/LeadShield/ShieldGraspFrame"
    shield_grasp_offset_m: tuple[float, float, float] = (-0.24, 0.0, 0.59)
    decon_surface_path: str = "/World/DeconWorkSurface"
    decon_workbench_center_m: tuple[float, float, float] = (14.39, 0.80, 1.15)
    shield_initial_position_m: tuple[float, float, float] = (0.78, -0.62, 0.0)
    include_validation_facility: bool = True
    countermeasure_spawn_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    measurement_spawn_m: tuple[float, float, float] = (-4.10, -2.50, 0.0)
    lightweight_screen: bool = True
    portable_cargo: bool = False

    @property
    def countermeasure_articulation(self) -> str:
        return self.countermeasure_root + "/base_link"


@dataclass(frozen=True, slots=True)
class FacilityRoomSpec:
    """Auditable room bounds for the deterministic validation facility."""

    room_id: str
    display_name: str
    center_m: tuple[float, float, float]
    half_extent_m: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class FacilityCorridorSpec:
    """One physically connected passage between two declared rooms."""

    corridor_id: str
    from_room_id: str
    to_room_id: str
    center_m: tuple[float, float, float]
    half_extent_m: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class FacilityPrimitiveSpec:
    """Pure-data primitive used to author and regression-test the facility."""

    path: str
    category: str
    center_m: tuple[float, float, float]
    half_extent_m: tuple[float, float, float]
    color: tuple[float, float, float]
    shape: str = "cube"
    axis: str = "Z"
    collision: bool = True
    room_id: str | None = None
    corridor_id: str | None = None
    equipment_id: str | None = None
    equipment_type: str | None = None
    display_name: str | None = None


@dataclass(frozen=True, slots=True)
class FacilityRouteSpec:
    """Reserved robot-base centerline kept clear by the authored layout."""

    route_id: str
    waypoints_m: tuple[tuple[float, float, float], ...]


@dataclass(frozen=True, slots=True)
class FacilityLayoutManifest:
    """Isaac-independent manifest for a deterministic decommissioning layout."""

    layout_id: str
    root_path: str
    rooms: tuple[FacilityRoomSpec, ...]
    corridors: tuple[FacilityCorridorSpec, ...]
    primitives: tuple[FacilityPrimitiveSpec, ...]
    reserved_routes: tuple[FacilityRouteSpec, ...]
    secondary_shield_path: str
    secondary_shield_position_m: tuple[float, float, float]

    @property
    def equipment_ids(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                primitive.equipment_id
                for primitive in self.primitives
                if primitive.equipment_id is not None
            )
        )


@dataclass(frozen=True, slots=True)
class HandMotionResult:
    success: bool
    steps: int
    target_position_m: tuple[float, float, float]
    final_position_m: tuple[float, float, float]
    position_error_m: float


@dataclass(frozen=True, slots=True)
class DecontaminationMotionReport:
    success: bool
    accepted_contacts: int
    rejected_contacts: int
    removed_activity_bq: float
    activity_before_bq: float
    activity_after_bq: float
    removed_fraction: float
    treated_triangle_indices: tuple[int, ...]
    coverage_fraction: float
    waypoint_errors_m: tuple[float, ...]
    tool_path_length_m: float
    dwell_qualified_triangle_indices: tuple[int, ...] = ()
    dwell_pending_triangle_indices: tuple[int, ...] = ()
    minimum_tool_dwell_s: float = 0.0
    activity_balance_error_bq: float = 0.0
    peak_pad_normal_force_n: float | None = None
    mean_loaded_pad_force_n: float | None = None
    loaded_pad_ticks: int = 0
    retreat_succeeded: bool | None = None
    failure_reason: str | None = None
    peak_pad_compression_m: float | None = None
    pad_relief_moves: int = 0
    pad_reengagements: int = 0


@dataclass(frozen=True, slots=True)
class ShieldMotionReport:
    success: bool
    failed_phase: str | None
    grasp_distance_m: float
    finger_aperture_open_m: float
    finger_aperture_closed_m: float
    lift_height_m: float
    placement_error_m: float
    initial_position_m: tuple[float, float, float]
    final_position_m: tuple[float, float, float]
    base_waypoint_errors: tuple[float, ...]
    placement_hand_steps: tuple[int, ...]
    placement_hand_errors_m: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class MeasurementMotionReport:
    success: bool
    steps: int
    displacement_m: float
    initial_position_m: tuple[float, float, float]
    final_position_m: tuple[float, float, float]

    @property
    def message(self) -> str:
        return (
            "wheel-joint navigation completed" if self.success else "wheel-joint navigation failed"
        )

    @property
    def state(self) -> str:
        return "complete" if self.success else "failed"


@dataclass(frozen=True, slots=True)
class ArticulatedTaskReport:
    """Workflow-compatible audit for an arm, gripper, and base task."""

    state: str
    success: bool
    steps: int
    message: str
    object_path: str | None = None
    phases: tuple[str, ...] = ()
    grasp_distance_m: float | None = None
    placement_error_m: float | None = None
    finger_aperture_open_m: float | None = None
    finger_aperture_closed_m: float | None = None
    arm_joint_excursion_rad: float = 0.0
    target_position_m: tuple[float, float, float] | None = None
    release_position_m: tuple[float, float, float] | None = None
    final_position_m: tuple[float, float, float] | None = None
    release_orientation_wxyz: tuple[float, float, float, float] | None = None
    final_orientation_wxyz: tuple[float, float, float, float] | None = None
    evidence_class: EvidenceClass = EvidenceClass.PHYSICAL_ROBOT_EXECUTION
    loaded_legs: tuple[LoadedLeg, ...] = ()
    payload_held: bool = False


def enable_real_robot_extensions() -> None:
    """Enable the two optional Isaac extensions used by the real controllers."""

    from isaacsim.core.utils.extensions import enable_extension

    enable_extension("isaacsim.robot_motion.motion_generation")
    enable_extension("isaacsim.robot.wheeled_robots")


def create_decontamination_activity_map(
    path: str | Path,
    *,
    triangle_count: int | None = None,
    total_activity_bq: float = 2.0e7,
    deposition_field: np.ndarray | None = None,
) -> Path:
    """Create a writable surface map whose rows match the authored work surface."""

    from radcounter.core.surface_decontamination import irregular_deposition_field

    destination = Path(path).expanduser().resolve()
    if triangle_count is not None and triangle_count <= 0:
        raise ValueError("triangle_count must be positive")
    if not math.isfinite(total_activity_bq) or total_activity_bq < 0.0:
        raise ValueError("total_activity_bq must be finite and nonnegative")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if triangle_count is None:
        active_cell_activity = (
            irregular_deposition_field() if deposition_field is None else deposition_field
        )
        active_cell_activity = active_cell_activity[active_cell_activity > 0.0]
        # The rendered collision mesh has two triangles per active cell.  Split
        # the cell activity between them so truth and visible geometry match.
        raw_weights = np.repeat(active_cell_activity * 0.5, 2)
        triangle_count = len(raw_weights)
    else:
        triangle_indices_for_weights = np.arange(triangle_count, dtype=np.int64)
        raw_weights = 0.12 + np.square(
            np.sin(0.83 + triangle_indices_for_weights.astype(np.float64) * 1.71)
        )
    triangle_indices = np.arange(triangle_count, dtype=np.int64)
    activity_bq = total_activity_bq * raw_weights / float(np.sum(raw_weights))
    np.savez_compressed(
        destination,
        triangle_indices=triangle_indices,
        activity_bq=activity_bq,
        cumulative_treatment_exposure=np.zeros(triangle_count, dtype=np.float64),
        last_treated_step=np.full(triangle_count, -1, dtype=np.int64),
        verified_contact_dwell_s=np.zeros(triangle_count, dtype=np.float64),
    )
    return destination


def decommissioning_facility_layout() -> FacilityLayoutManifest:
    """Return the deterministic, Isaac-independent complex facility manifest."""

    wall_color = (0.20, 0.27, 0.32)
    branch_color = (0.27, 0.34, 0.38)
    floor_color = (0.18, 0.19, 0.20)
    steel_color = (0.22, 0.27, 0.29)
    equipment_blue = (0.12, 0.31, 0.39)
    service_yellow = (0.90, 0.56, 0.08)

    rooms = (
        FacilityRoomSpec(
            "original_cell",
            "Original reactor service cell",
            (0.0, 0.0, 1.50),
            (6.0, 4.0, 1.50),
        ),
        FacilityRoomSpec(
            "remote_decon_room",
            "Remote wall-decontamination room",
            (12.0, 0.50, 1.50),
            (2.50, 3.0, 1.50),
        ),
        FacilityRoomSpec(
            "reactor_service_room",
            "Reactor auxiliary service room",
            (11.0, 7.50, 1.50),
            (3.50, 2.50, 1.50),
        ),
        FacilityRoomSpec(
            "shield_staging_room",
            "Shield and waste staging room",
            (19.50, 7.50, 1.50),
            (2.50, 2.50, 1.50),
        ),
    )
    corridors = (
        FacilityCorridorSpec(
            "original_to_decon_transfer",
            "original_cell",
            "remote_decon_room",
            (7.75, -1.50, 1.50),
            (1.75, 1.0, 1.50),
        ),
        FacilityCorridorSpec(
            "decon_to_reactor_service",
            "remote_decon_room",
            "reactor_service_room",
            (11.20, 4.25, 1.50),
            (1.0, 0.75, 1.50),
        ),
        FacilityCorridorSpec(
            "reactor_to_shield_staging",
            "reactor_service_room",
            "shield_staging_room",
            (15.75, 8.0, 1.50),
            (1.25, 1.0, 1.50),
        ),
    )

    def equipment(
        equipment_id: str,
        equipment_type: str,
        part_name: str,
        center_m: tuple[float, float, float],
        half_extent_m: tuple[float, float, float],
        color: tuple[float, float, float],
        *,
        room_id: str,
        shape: str = "cube",
        axis: str = "Z",
        display_name: str | None = None,
    ) -> FacilityPrimitiveSpec:
        return FacilityPrimitiveSpec(
            path=f"Equipment/{equipment_id}/{part_name}",
            category="equipment",
            center_m=center_m,
            half_extent_m=half_extent_m,
            color=color,
            shape=shape,
            axis=axis,
            room_id=room_id,
            equipment_id=equipment_id,
            equipment_type=equipment_type,
            display_name=display_name,
        )

    primitives = (
        # Floors retain the original remote-room geometry and add two rooms and
        # two turning passages. Their upper faces stay at z=0, matching the
        # original concrete floor without creating a wheel-catching step.
        FacilityPrimitiveSpec(
            "CorridorFloor",
            "floor",
            (7.75, -1.50, -0.10),
            (1.75, 1.0, 0.10),
            floor_color,
            corridor_id="original_to_decon_transfer",
        ),
        FacilityPrimitiveSpec(
            "DeconRoomFloor",
            "floor",
            (12.0, 0.50, -0.10),
            (2.50, 3.0, 0.10),
            floor_color,
            room_id="remote_decon_room",
        ),
        FacilityPrimitiveSpec(
            "ShieldServiceAlcoveFloor",
            "floor",
            (9.25, 0.50, -0.10),
            (0.25, 0.90, 0.10),
            floor_color,
            room_id="remote_decon_room",
        ),
        FacilityPrimitiveSpec(
            "ServiceAccessFloor",
            "floor",
            (11.20, 4.25, -0.10),
            (1.0, 0.75, 0.10),
            floor_color,
            corridor_id="decon_to_reactor_service",
        ),
        FacilityPrimitiveSpec(
            "ReactorServiceRoomFloor",
            "floor",
            (11.0, 7.50, -0.10),
            (3.50, 2.50, 0.10),
            floor_color,
            room_id="reactor_service_room",
        ),
        FacilityPrimitiveSpec(
            "ShieldTransferFloor",
            "floor",
            (15.75, 8.0, -0.10),
            (1.25, 1.0, 0.10),
            floor_color,
            corridor_id="reactor_to_shield_staging",
        ),
        FacilityPrimitiveSpec(
            "ShieldStagingRoomFloor",
            "floor",
            (19.50, 7.50, -0.10),
            (2.50, 2.50, 0.10),
            floor_color,
            room_id="shield_staging_room",
        ),
        # Original doorway, transfer corridor, and remote decon room. The
        # remote north wall is split only to expose the new service-room door;
        # its east wall and irregular contamination geometry remain unchanged.
        FacilityPrimitiveSpec(
            "OriginalEastWallNorth",
            "wall",
            (6.0, 1.75, 1.50),
            (0.10, 2.25, 1.50),
            wall_color,
        ),
        FacilityPrimitiveSpec(
            "OriginalEastWallSouth",
            "wall",
            (6.0, -3.25, 1.50),
            (0.10, 0.75, 1.50),
            wall_color,
        ),
        FacilityPrimitiveSpec(
            "CorridorNorthWall",
            "wall",
            (7.75, -0.50, 1.50),
            (1.75, 0.10, 1.50),
            branch_color,
            corridor_id="original_to_decon_transfer",
        ),
        FacilityPrimitiveSpec(
            "CorridorSouthWall",
            "wall",
            (7.75, -2.50, 1.50),
            (1.75, 0.10, 1.50),
            branch_color,
            corridor_id="original_to_decon_transfer",
        ),
        FacilityPrimitiveSpec(
            "DeconRoomWestWallSouthJamb",
            "wall",
            (9.50, -0.35, 1.50),
            (0.10, 0.15, 1.50),
            wall_color,
            room_id="remote_decon_room",
        ),
        FacilityPrimitiveSpec(
            "DeconRoomWestWallNorth",
            "wall",
            (9.50, 2.35, 1.50),
            (0.10, 1.15, 1.50),
            wall_color,
            room_id="remote_decon_room",
        ),
        FacilityPrimitiveSpec(
            "ShieldServiceAlcoveWestWall",
            "wall",
            (9.0, 0.50, 1.50),
            (0.10, 0.90, 1.50),
            branch_color,
            room_id="remote_decon_room",
        ),
        FacilityPrimitiveSpec(
            "ShieldServiceAlcoveSouthWall",
            "wall",
            (9.25, -0.40, 1.50),
            (0.25, 0.10, 1.50),
            branch_color,
            room_id="remote_decon_room",
        ),
        FacilityPrimitiveSpec(
            "ShieldServiceAlcoveNorthWall",
            "wall",
            (9.25, 1.40, 1.50),
            (0.25, 0.10, 1.50),
            branch_color,
            room_id="remote_decon_room",
        ),
        FacilityPrimitiveSpec(
            "DeconRoomNorthWallWest",
            "wall",
            (9.85, 3.50, 1.50),
            (0.35, 0.10, 1.50),
            wall_color,
            room_id="remote_decon_room",
        ),
        FacilityPrimitiveSpec(
            "DeconRoomNorthWallEast",
            "wall",
            (13.35, 3.50, 1.50),
            (1.15, 0.10, 1.50),
            wall_color,
            room_id="remote_decon_room",
        ),
        FacilityPrimitiveSpec(
            "DeconRoomSouthWall",
            "wall",
            (12.0, -2.50, 1.50),
            (2.50, 0.10, 1.50),
            wall_color,
            room_id="remote_decon_room",
        ),
        FacilityPrimitiveSpec(
            "DeconRoomEastWall",
            "wall",
            (14.50, 0.50, 1.50),
            (0.10, 3.0, 1.50),
            wall_color,
            room_id="remote_decon_room",
        ),
        # North service corridor and reactor auxiliary room.
        FacilityPrimitiveSpec(
            "ServiceAccessWestWall",
            "wall",
            (10.20, 4.25, 1.50),
            (0.10, 0.75, 1.50),
            branch_color,
            corridor_id="decon_to_reactor_service",
        ),
        FacilityPrimitiveSpec(
            "ServiceAccessEastWall",
            "wall",
            (12.20, 4.25, 1.50),
            (0.10, 0.75, 1.50),
            branch_color,
            corridor_id="decon_to_reactor_service",
        ),
        FacilityPrimitiveSpec(
            "ReactorServiceWestWall",
            "wall",
            (7.50, 7.50, 1.50),
            (0.10, 2.50, 1.50),
            wall_color,
            room_id="reactor_service_room",
        ),
        FacilityPrimitiveSpec(
            "ReactorServiceNorthWall",
            "wall",
            (11.0, 10.0, 1.50),
            (3.50, 0.10, 1.50),
            wall_color,
            room_id="reactor_service_room",
        ),
        FacilityPrimitiveSpec(
            "ReactorServiceSouthWallWest",
            "wall",
            (8.85, 5.0, 1.50),
            (1.35, 0.10, 1.50),
            wall_color,
            room_id="reactor_service_room",
        ),
        FacilityPrimitiveSpec(
            "ReactorServiceSouthWallEast",
            "wall",
            (13.35, 5.0, 1.50),
            (1.15, 0.10, 1.50),
            wall_color,
            room_id="reactor_service_room",
        ),
        FacilityPrimitiveSpec(
            "ReactorServiceEastWallSouth",
            "wall",
            (14.50, 6.0, 1.50),
            (0.10, 1.0, 1.50),
            wall_color,
            room_id="reactor_service_room",
        ),
        FacilityPrimitiveSpec(
            "ReactorServiceEastWallNorth",
            "wall",
            (14.50, 9.50, 1.50),
            (0.10, 0.50, 1.50),
            wall_color,
            room_id="reactor_service_room",
        ),
        # Turning passage and shield-staging room.
        FacilityPrimitiveSpec(
            "ShieldTransferSouthWall",
            "wall",
            (15.75, 7.0, 1.50),
            (1.25, 0.10, 1.50),
            branch_color,
            corridor_id="reactor_to_shield_staging",
        ),
        FacilityPrimitiveSpec(
            "ShieldTransferNorthWall",
            "wall",
            (15.75, 9.0, 1.50),
            (1.25, 0.10, 1.50),
            branch_color,
            corridor_id="reactor_to_shield_staging",
        ),
        FacilityPrimitiveSpec(
            "ShieldStagingWestWallSouth",
            "wall",
            (17.0, 6.0, 1.50),
            (0.10, 1.0, 1.50),
            wall_color,
            room_id="shield_staging_room",
        ),
        FacilityPrimitiveSpec(
            "ShieldStagingWestWallNorth",
            "wall",
            (17.0, 9.50, 1.50),
            (0.10, 0.50, 1.50),
            wall_color,
            room_id="shield_staging_room",
        ),
        FacilityPrimitiveSpec(
            "ShieldStagingSouthWall",
            "wall",
            (19.50, 5.0, 1.50),
            (2.50, 0.10, 1.50),
            wall_color,
            room_id="shield_staging_room",
        ),
        FacilityPrimitiveSpec(
            "ShieldStagingNorthWall",
            "wall",
            (19.50, 10.0, 1.50),
            (2.50, 0.10, 1.50),
            wall_color,
            room_id="shield_staging_room",
        ),
        FacilityPrimitiveSpec(
            "ShieldStagingEastWall",
            "wall",
            (22.0, 7.50, 1.50),
            (0.10, 2.50, 1.50),
            wall_color,
            room_id="shield_staging_room",
        ),
        # Reactor-service equipment. Composite entries share one equipment_id,
        # so audit counts represent actual equipment, not the number of meshes.
        equipment(
            "reactor_service_vessel",
            "reactor_service_vessel",
            "Body",
            (8.50, 8.45, 1.15),
            (0.55, 0.55, 1.15),
            steel_color,
            room_id="reactor_service_room",
            shape="cylinder",
            display_name="Drained reactor service vessel",
        ),
        equipment(
            "reactor_service_vessel",
            "reactor_service_vessel",
            "Pedestal",
            (8.50, 8.45, 0.12),
            (0.72, 0.72, 0.12),
            (0.12, 0.14, 0.15),
            room_id="reactor_service_room",
        ),
        equipment(
            "primary_loop_pipe_rack",
            "process_pipe_rack",
            "Header",
            (9.0, 6.35, 2.15),
            (0.10, 0.78, 0.10),
            equipment_blue,
            room_id="reactor_service_room",
            shape="cylinder",
            axis="Y",
            display_name="Isolated primary-loop pipe rack",
        ),
        equipment(
            "primary_loop_pipe_rack",
            "process_pipe_rack",
            "SupportWest",
            (9.0, 5.72, 1.08),
            (0.08, 0.08, 1.08),
            steel_color,
            room_id="reactor_service_room",
        ),
        equipment(
            "primary_loop_pipe_rack",
            "process_pipe_rack",
            "SupportEast",
            (9.0, 6.98, 1.08),
            (0.08, 0.08, 1.08),
            steel_color,
            room_id="reactor_service_room",
        ),
        equipment(
            "valve_manifold",
            "isolated_valve_manifold",
            "Cabinet",
            (13.55, 6.05, 0.72),
            (0.42, 0.34, 0.72),
            equipment_blue,
            room_id="reactor_service_room",
            display_name="Tagged isolation-valve manifold",
        ),
        equipment(
            "valve_manifold",
            "isolated_valve_manifold",
            "ValveStem",
            (13.55, 6.05, 1.58),
            (0.10, 0.10, 0.18),
            service_yellow,
            room_id="reactor_service_room",
            shape="cylinder",
        ),
        equipment(
            "coolant_pump_skid",
            "drained_coolant_pump",
            "Skid",
            (8.35, 5.55, 0.12),
            (0.62, 0.36, 0.12),
            (0.11, 0.12, 0.13),
            room_id="reactor_service_room",
            display_name="Drained coolant pump skid",
        ),
        equipment(
            "coolant_pump_skid",
            "drained_coolant_pump",
            "Pump",
            (8.35, 5.55, 0.52),
            (0.31, 0.31, 0.40),
            steel_color,
            room_id="reactor_service_room",
            shape="cylinder",
        ),
        equipment(
            "heat_exchanger",
            "isolated_heat_exchanger",
            "Shell",
            (13.15, 9.25, 1.05),
            (0.72, 0.30, 0.30),
            steel_color,
            room_id="reactor_service_room",
            shape="cylinder",
            axis="X",
            display_name="Isolated residual-heat exchanger",
        ),
        equipment(
            "heat_exchanger",
            "isolated_heat_exchanger",
            "Saddle",
            (13.15, 9.25, 0.48),
            (0.62, 0.22, 0.18),
            (0.12, 0.14, 0.15),
            room_id="reactor_service_room",
        ),
        equipment(
            "electrical_switchgear",
            "legacy_switchgear",
            "Cabinet",
            (8.0, 9.48, 0.85),
            (0.30, 0.28, 0.85),
            (0.16, 0.25, 0.20),
            room_id="reactor_service_room",
            display_name="De-energized legacy switchgear",
        ),
        equipment(
            "cable_tray",
            "overhead_cable_tray",
            "Tray",
            (11.25, 9.62, 2.55),
            (1.55, 0.10, 0.08),
            (0.30, 0.24, 0.14),
            room_id="reactor_service_room",
            display_name="Overhead legacy cable tray",
        ),
        equipment(
            "scaffold_tower",
            "maintenance_scaffold",
            "Platform",
            (12.35, 5.55, 1.72),
            (0.40, 0.34, 0.08),
            service_yellow,
            room_id="reactor_service_room",
            display_name="Maintenance scaffold tower",
        ),
        equipment(
            "scaffold_tower",
            "maintenance_scaffold",
            "LegWest",
            (12.05, 5.55, 0.86),
            (0.05, 0.05, 0.86),
            steel_color,
            room_id="reactor_service_room",
        ),
        equipment(
            "scaffold_tower",
            "maintenance_scaffold",
            "LegEast",
            (12.65, 5.55, 0.86),
            (0.05, 0.05, 0.86),
            steel_color,
            room_id="reactor_service_room",
        ),
        # Staging-room inventory, waste, and dismantling debris remain along
        # the room perimeter, leaving the center aisle and shield pickup clear.
        equipment(
            "sealed_waste_drums",
            "sealed_waste_drum_bank",
            "DrumA",
            (17.75, 5.75, 0.45),
            (0.25, 0.25, 0.45),
            (0.43, 0.31, 0.08),
            room_id="shield_staging_room",
            shape="cylinder",
            display_name="Sealed low-level waste drum bank",
        ),
        equipment(
            "sealed_waste_drums",
            "sealed_waste_drum_bank",
            "DrumB",
            (18.35, 5.75, 0.45),
            (0.25, 0.25, 0.45),
            (0.38, 0.28, 0.07),
            room_id="shield_staging_room",
            shape="cylinder",
        ),
        equipment(
            "debris_pallet",
            "segmented_pipe_debris_pallet",
            "Pallet",
            (19.65, 5.65, 0.18),
            (0.70, 0.40, 0.18),
            (0.29, 0.19, 0.10),
            room_id="shield_staging_room",
            display_name="Segmented pipe debris pallet",
        ),
        equipment(
            "debris_pallet",
            "segmented_pipe_debris_pallet",
            "Pipe",
            (19.65, 5.65, 0.46),
            (0.62, 0.09, 0.09),
            steel_color,
            room_id="shield_staging_room",
            shape="cylinder",
            axis="X",
        ),
        equipment(
            "ventilation_duct",
            "temporary_ventilation_duct",
            "Duct",
            (19.45, 9.62, 2.45),
            (1.20, 0.16, 0.16),
            (0.36, 0.38, 0.40),
            room_id="shield_staging_room",
            display_name="Temporary filtered ventilation duct",
        ),
        equipment(
            "sampling_cabinet",
            "radiological_sampling_cabinet",
            "Cabinet",
            (21.35, 5.80, 0.82),
            (0.32, 0.30, 0.82),
            equipment_blue,
            room_id="shield_staging_room",
            display_name="Radiological sampling cabinet",
        ),
        equipment(
            "tool_crib",
            "remote_tool_crib",
            "Crib",
            (17.75, 9.50, 0.72),
            (0.42, 0.30, 0.72),
            (0.18, 0.22, 0.24),
            room_id="shield_staging_room",
            display_name="Remote tooling crib",
        ),
        equipment(
            "shield_storage_rack",
            "shield_storage_rack",
            "Shelf",
            (21.30, 9.55, 1.05),
            (0.42, 0.25, 0.08),
            service_yellow,
            room_id="shield_staging_room",
            display_name="Empty shield storage rack",
        ),
        equipment(
            "shield_storage_rack",
            "shield_storage_rack",
            "PostWest",
            (20.98, 9.55, 0.53),
            (0.05, 0.05, 0.53),
            steel_color,
            room_id="shield_staging_room",
        ),
        equipment(
            "shield_storage_rack",
            "shield_storage_rack",
            "PostEast",
            (21.62, 9.55, 0.53),
            (0.05, 0.05, 0.53),
            steel_color,
            room_id="shield_staging_room",
        ),
    )
    reserved_routes = (
        FacilityRouteSpec(
            "primary_decon_route",
            (
                (0.0, -1.50, 0.28),
                (5.20, -1.50, 0.28),
                (8.90, -1.50, 0.28),
                (10.30, -1.50, 0.28),
                (10.30, 0.80, 0.28),
                (13.49, 0.80, 0.28),
            ),
        ),
        FacilityRouteSpec(
            "staging_room_service_route",
            (
                (10.30, 0.80, 0.28),
                (11.20, 4.25, 0.28),
                (11.20, 7.95, 0.28),
                (15.75, 8.0, 0.28),
                (18.20, 8.20, 0.28),
                (20.15, 8.45, 0.28),
            ),
        ),
        FacilityRouteSpec(
            "primary_shield_25_service_route",
            (
                (3.84, 2.80, 0.28),
                (5.20, -1.50, 0.28),
                (8.90, -1.50, 0.28),
                (10.30, -1.50, 0.28),
                (10.30, 0.42755624655, 0.28),
                (9.8825, 0.42755624655, 0.28),
            ),
        ),
        FacilityRouteSpec(
            "primary_shield_65_service_route",
            (
                (9.8825, 0.42755624655, 0.28),
                (10.30, 0.42755624655, 0.28),
                (10.30, -1.50, 0.28),
                (8.90, -1.50, 0.28),
                (5.20, -1.50, 0.28),
                (4.1265, 0.19952624839, 0.28),
            ),
        ),
    )
    return FacilityLayoutManifest(
        layout_id="four_room_decommissioning_cell_v1",
        root_path="/World/RemoteDeconFacility",
        rooms=rooms,
        corridors=corridors,
        primitives=primitives,
        reserved_routes=reserved_routes,
        secondary_shield_path="/World/StagingLeadShield",
        secondary_shield_position_m=(21.15, 8.45, 0.0),
    )


def facility_route_clearance_m(
    layout: FacilityLayoutManifest,
    route_id: str,
    *,
    sample_spacing_m: float = 0.05,
) -> float:
    """Return planar clearance from a reserved route to walls and equipment."""

    if not math.isfinite(sample_spacing_m) or sample_spacing_m <= 0.0:
        raise ValueError("sample_spacing_m must be finite and positive")
    route = next(
        (item for item in layout.reserved_routes if item.route_id == route_id),
        None,
    )
    if route is None:
        raise KeyError(f"unknown facility route: {route_id}")
    obstacles = tuple(
        primitive
        for primitive in layout.primitives
        if primitive.collision and primitive.category in {"wall", "equipment"}
    )
    minimum = math.inf
    for start, end in zip(route.waypoints_m[:-1], route.waypoints_m[1:], strict=True):
        distance = math.dist(start[:2], end[:2])
        sample_count = max(1, int(math.ceil(distance / sample_spacing_m)))
        for sample_index in range(sample_count + 1):
            fraction = sample_index / sample_count
            x = start[0] + fraction * (end[0] - start[0])
            y = start[1] + fraction * (end[1] - start[1])
            for primitive in obstacles:
                lower_x = primitive.center_m[0] - primitive.half_extent_m[0]
                upper_x = primitive.center_m[0] + primitive.half_extent_m[0]
                lower_y = primitive.center_m[1] - primitive.half_extent_m[1]
                upper_y = primitive.center_m[1] + primitive.half_extent_m[1]
                dx = max(lower_x - x, 0.0, x - upper_x)
                dy = max(lower_y - y, 0.0, y - upper_y)
                minimum = min(minimum, math.hypot(dx, dy))
    return minimum


def _custom_attribute(prim: Any, name: str, value_type: Any, value: object) -> None:
    attribute = prim.GetAttribute(name)
    if not attribute:
        attribute = prim.CreateAttribute(name, value_type, custom=True)
    attribute.Set(value)


def _world_pose(stage: Any, prim_path: str) -> tuple[np.ndarray, np.ndarray]:
    from pxr import Gf, UsdGeom

    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        raise RuntimeError(f"required prim does not exist: {prim_path}")
    matrix = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    position = np.asarray(matrix.Transform(Gf.Vec3d()), dtype=np.float64)
    quaternion = matrix.ExtractRotationQuat()
    imaginary = quaternion.GetImaginary()
    orientation = np.asarray(
        (
            quaternion.GetReal(),
            imaginary[0],
            imaginary[1],
            imaginary[2],
        ),
        dtype=np.float64,
    )
    return position, orientation


def _authored_child_offset_world(stage: Any, root_path: str, child_path: str) -> np.ndarray:
    """Return an authored child origin relative to the live rigid-body root.

    PhysX may update a root and its child at different Fabric/USD boundaries.
    The manipulation contract is the authored root-to-frame relationship, so
    target placement must not be derived by subtracting two independently read
    live world positions.
    """

    from pxr import Gf, UsdGeom

    root = stage.GetPrimAtPath(root_path)
    child = stage.GetPrimAtPath(child_path)
    if not root or not root.IsValid():
        raise RuntimeError(f"required prim does not exist: {root_path}")
    if not child or not child.IsValid():
        raise RuntimeError(f"required prim does not exist: {child_path}")
    cache = UsdGeom.XformCache()
    relative, reset_xform_stack = cache.ComputeRelativeTransform(child, root)
    if reset_xform_stack:
        raise RuntimeError(f"grasp frame resets its transform stack: {child_path}")
    local_offset = relative.Transform(Gf.Vec3d())
    root_world = cache.GetLocalToWorldTransform(root)
    world_origin = root_world.Transform(Gf.Vec3d())
    world_child = root_world.Transform(local_offset)
    offset = np.asarray(world_child - world_origin, dtype=np.float64)
    if offset.shape != (3,) or not np.all(np.isfinite(offset)):
        raise RuntimeError(f"invalid authored grasp-frame offset: {child_path}")
    return offset


def _cube(
    stage: Any,
    path: str,
    *,
    translate: Sequence[float],
    half_scale: Sequence[float],
    color: Sequence[float],
    collision: bool = True,
) -> Any:
    from pxr import Gf, UsdGeom, UsdPhysics

    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(2.0)
    xform = UsdGeom.Xformable(cube)
    xform.AddTranslateOp().Set(Gf.Vec3d(*map(float, translate)))
    xform.AddScaleOp().Set(Gf.Vec3d(*map(float, half_scale)))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*map(float, color))])
    if collision:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)
    return cube.GetPrim()


def author_wipe_station(stage, selection) -> None:
    """Add a steel case and two survey positions to an imported work site."""
    from pxr import Gf, Sdf, UsdGeom

    from .payloads import steel_case

    if any(stage.GetPrimAtPath(name) for name in ("/World/DisposalZone", "/World/DisposalStorage")):
        raise ValueError("cannot replace an existing site disposal zone")
    location = selection.spawn_anchor("wipe-receiver").translation_m
    stations = {
        "WallMonitor": selection.spawn_anchor("wall-monitor").translation_m,
        "RecoveryMonitor": selection.spawn_anchor("recovery-monitor").translation_m,
    }
    storage = "/World/DisposalStorage"
    path = storage + "/WipeReceiver"
    receiver = UsdGeom.Xform.Define(stage, path)
    receiver.AddTranslateOp().Set(Gf.Vec3d(*location))
    receiver.GetPrim().SetDisplayName("Recovered wipes")
    _author_box_parts(stage, path, steel_case())
    zone = UsdGeom.Xform.Define(stage, "/World/DisposalZone")
    zone.AddTranslateOp().Set(Gf.Vec3d(*location))
    for attr, value in (
        ("rad:role", "disposal_zone"),
        ("rad:disposal:acceptsClass", "solid_waste"),
        ("rad:disposal:disposition", "shielded_storage"),
        ("rad:disposal:storagePrimPath", storage),
        ("rad:disposal:wipeReceiver", path),
    ):
        _custom_attribute(zone.GetPrim(), attr, Sdf.ValueTypeNames.String, value)
    for name, point in stations.items():
        station = UsdGeom.Xform.Define(stage, "/World/DetectorStations/" + name)
        station.AddTranslateOp().Set(Gf.Vec3d(*point))
        _custom_attribute(
            station.GetPrim(), "rad:role", Sdf.ValueTypeNames.String, "detector_station"
        )
        _custom_attribute(
            station.GetPrim(), "rad:detector:id", Sdf.ValueTypeNames.String, "gamma-counter"
        )


def _author_box_parts(stage, root, parts) -> None:
    """Create the same closed solids for contacts, rendering and transport."""
    from pxr import Sdf

    for part in parts:
        color = (0.11, 0.12, 0.13)
        if "Handle" in part.name or part.name.startswith("Cap"):
            color = (0.92, 0.56, 0.08)
        elif part.name.startswith("Rail"):
            color = (0.91, 0.90, 0.78) if part.name == "Rail1" else (0.91, 0.21, 0.06)
        elif part.material == "lead":
            color = (0.32, 0.39, 0.44)
        elif part.name.startswith(("Side", "End")):
            color = (0.12, 0.40, 0.49)
        prim = _cube(
            stage,
            root + "/" + part.name,
            translate=part.center,
            half_scale=0.5 * np.asarray(part.size),
            color=color,
        )
        _custom_attribute(prim, "rad:material:id", Sdf.ValueTypeNames.String, part.material)
        _custom_attribute(prim, "rad:material:mode", Sdf.ValueTypeNames.String, "solid")


def _cylinder(
    stage: Any,
    path: str,
    *,
    translate: Sequence[float],
    half_extent: Sequence[float],
    axis: str,
    color: Sequence[float],
    collision: bool = True,
) -> Any:
    from pxr import Gf, UsdGeom, UsdPhysics

    half_x, half_y, half_z = map(float, half_extent)
    dimensions = {
        "X": (max(half_y, half_z), 2.0 * half_x),
        "Y": (max(half_x, half_z), 2.0 * half_y),
        "Z": (max(half_x, half_y), 2.0 * half_z),
    }
    try:
        radius, height = dimensions[axis]
    except KeyError as error:
        raise ValueError(f"unsupported cylinder axis: {axis}") from error
    cylinder = UsdGeom.Cylinder.Define(stage, path)
    cylinder.CreateAxisAttr(axis)
    cylinder.CreateRadiusAttr(radius)
    cylinder.CreateHeightAttr(height)
    UsdGeom.Xformable(cylinder).AddTranslateOp().Set(Gf.Vec3d(*map(float, translate)))
    cylinder.CreateDisplayColorAttr([Gf.Vec3f(*map(float, color))])
    if collision:
        UsdPhysics.CollisionAPI.Apply(cylinder.GetPrim()).CreateCollisionEnabledAttr(True)
    return cylinder.GetPrim()


def _author_remote_decon_facility(
    stage: Any,
) -> FacilityLayoutManifest:
    """Author four connected rooms while preserving the remote decon geometry."""

    from pxr import Gf, Sdf, UsdGeom

    layout = decommissioning_facility_layout()
    root_path = layout.root_path
    for stale_path in (
        "/World/ComplexFacility",
        "/World/MazeFacility",
        layout.secondary_shield_path,
        root_path,
    ):
        if stage.GetPrimAtPath(stale_path).IsValid():
            stage.RemovePrim(stale_path)
    original_east_wall = "/World/Environment/WallEast"
    if stage.GetPrimAtPath(original_east_wall).IsValid():
        stage.RemovePrim(original_east_wall)
    root = UsdGeom.Xform.Define(stage, root_path).GetPrim()
    root.SetDisplayName("Four-room decommissioning validation facility")
    for name, value_type, value in (
        ("rad:role", Sdf.ValueTypeNames.String, "decommissioning_facility"),
        ("rad:facility:layoutId", Sdf.ValueTypeNames.String, layout.layout_id),
        ("rad:facility:deterministic", Sdf.ValueTypeNames.Bool, True),
        ("rad:facility:roomCount", Sdf.ValueTypeNames.Int, len(layout.rooms)),
        ("rad:facility:corridorCount", Sdf.ValueTypeNames.Int, len(layout.corridors)),
        (
            "rad:facility:equipmentCount",
            Sdf.ValueTypeNames.Int,
            len(layout.equipment_ids),
        ),
        (
            "rad:facility:obstacleCount",
            Sdf.ValueTypeNames.Int,
            len(layout.equipment_ids),
        ),
        (
            "rad:facility:reservedRouteIds",
            Sdf.ValueTypeNames.StringArray,
            [route.route_id for route in layout.reserved_routes],
        ),
        (
            "rad:facility:deconSurfaceGeometry",
            Sdf.ValueTypeNames.String,
            "same_visible_irregular_collision_activity_mesh",
        ),
    ):
        _custom_attribute(root, name, value_type, value)

    UsdGeom.Scope.Define(stage, f"{root_path}/Rooms")
    for room in layout.rooms:
        marker = UsdGeom.Xform.Define(stage, f"{root_path}/Rooms/{room.room_id}").GetPrim()
        marker.SetDisplayName(room.display_name)
        for name, value_type, value in (
            ("rad:facility:roomId", Sdf.ValueTypeNames.String, room.room_id),
            (
                "rad:facility:centerM",
                Sdf.ValueTypeNames.Double3,
                Gf.Vec3d(*room.center_m),
            ),
            (
                "rad:facility:halfExtentM",
                Sdf.ValueTypeNames.Double3,
                Gf.Vec3d(*room.half_extent_m),
            ),
        ):
            _custom_attribute(marker, name, value_type, value)

    UsdGeom.Scope.Define(stage, f"{root_path}/Corridors")
    for corridor in layout.corridors:
        marker = UsdGeom.Xform.Define(
            stage, f"{root_path}/Corridors/{corridor.corridor_id}"
        ).GetPrim()
        marker.SetDisplayName(corridor.corridor_id.replace("_", " ").title())
        for name, value_type, value in (
            (
                "rad:facility:corridorId",
                Sdf.ValueTypeNames.String,
                corridor.corridor_id,
            ),
            (
                "rad:facility:fromRoomId",
                Sdf.ValueTypeNames.String,
                corridor.from_room_id,
            ),
            (
                "rad:facility:toRoomId",
                Sdf.ValueTypeNames.String,
                corridor.to_room_id,
            ),
            (
                "rad:facility:centerM",
                Sdf.ValueTypeNames.Double3,
                Gf.Vec3d(*corridor.center_m),
            ),
            (
                "rad:facility:halfExtentM",
                Sdf.ValueTypeNames.Double3,
                Gf.Vec3d(*corridor.half_extent_m),
            ),
        ):
            _custom_attribute(marker, name, value_type, value)

    equipment_roots: dict[str, Any] = {}
    for primitive in layout.primitives:
        if primitive.equipment_id is not None:
            equipment_root = equipment_roots.get(primitive.equipment_id)
            if equipment_root is None:
                equipment_root = UsdGeom.Xform.Define(
                    stage,
                    f"{root_path}/Equipment/{primitive.equipment_id}",
                ).GetPrim()
                equipment_roots[primitive.equipment_id] = equipment_root
                equipment_root.SetDisplayName(
                    primitive.display_name or primitive.equipment_id.replace("_", " ").title()
                )
                for name, value_type, value in (
                    ("rad:role", Sdf.ValueTypeNames.String, "facility_equipment"),
                    (
                        "rad:facility:equipmentId",
                        Sdf.ValueTypeNames.String,
                        primitive.equipment_id,
                    ),
                    (
                        "rad:facility:equipmentType",
                        Sdf.ValueTypeNames.String,
                        primitive.equipment_type or "decommissioning_obstacle",
                    ),
                    (
                        "rad:facility:roomId",
                        Sdf.ValueTypeNames.String,
                        primitive.room_id or "",
                    ),
                    ("rad:facility:fixed", Sdf.ValueTypeNames.Bool, True),
                ):
                    _custom_attribute(equipment_root, name, value_type, value)

        path = f"{root_path}/{primitive.path}"
        if primitive.shape == "cube":
            authored = _cube(
                stage,
                path,
                translate=primitive.center_m,
                half_scale=primitive.half_extent_m,
                color=primitive.color,
                collision=primitive.collision,
            )
        elif primitive.shape == "cylinder":
            authored = _cylinder(
                stage,
                path,
                translate=primitive.center_m,
                half_extent=primitive.half_extent_m,
                axis=primitive.axis,
                color=primitive.color,
                collision=primitive.collision,
            )
        else:
            raise ValueError(f"unsupported facility primitive shape: {primitive.shape}")
        _custom_attribute(
            authored,
            "rad:facility:category",
            Sdf.ValueTypeNames.String,
            primitive.category,
        )
        _custom_attribute(
            authored,
            "rad:material:id",
            Sdf.ValueTypeNames.String,
            "steel" if primitive.category == "equipment" else "concrete",
        )
        if primitive.room_id is not None:
            _custom_attribute(
                authored,
                "rad:facility:roomId",
                Sdf.ValueTypeNames.String,
                primitive.room_id,
            )
        if primitive.corridor_id is not None:
            _custom_attribute(
                authored,
                "rad:facility:corridorId",
                Sdf.ValueTypeNames.String,
                primitive.corridor_id,
            )

    # Non-colliding stripes expose all three corridor centerlines in the GUI.
    stripe_specs = (
        (
            "Transfer",
            ((6.45, -1.50), (7.20, -1.50), (7.95, -1.50), (8.70, -1.50), (9.25, -1.50)),
            (0.18, 0.025),
        ),
        (
            "Service",
            ((11.20, 3.78), (11.20, 4.25), (11.20, 4.72)),
            (0.025, 0.14),
        ),
        (
            "Shield",
            ((14.85, 8.0), (15.45, 8.0), (16.05, 8.0), (16.65, 8.0)),
            (0.14, 0.025),
        ),
    )
    for group, points, half_xy in stripe_specs:
        for index, (x_position, y_position) in enumerate(points, start=1):
            stripe = _cube(
                stage,
                f"{root_path}/{group}CorridorStripe{index}",
                translate=(x_position, y_position, 0.006),
                half_scale=(*half_xy, 0.006),
                color=(0.90, 0.66, 0.05),
                collision=False,
            )
            _custom_attribute(
                stripe,
                "rad:facility:category",
                Sdf.ValueTypeNames.String,
                "route_marking",
            )

    remote_station = UsdGeom.Xform.Define(stage, "/World/DetectorStations/RemoteDeconRoom")
    remote_station.ClearXformOpOrder()
    remote_station.AddTranslateOp().Set(Gf.Vec3d(11.10, 1.65, 0.80))
    station_prim = remote_station.GetPrim()
    station_prim.SetDisplayName("Remote decontamination room")
    _custom_attribute(station_prim, "rad:role", Sdf.ValueTypeNames.String, "detector_station")
    _custom_attribute(station_prim, "rad:detector:id", Sdf.ValueTypeNames.String, "gamma-counter")
    _custom_attribute(
        station_prim,
        "rad:facility:roomId",
        Sdf.ValueTypeNames.String,
        "remote_decon_room",
    )
    return layout


def _author_panel_supports(stage, path):
    """Show the two frame members between the benchmark base and absorber."""
    for name, y in (("Left", 0.192), ("Right", -0.192)):
        _cube(
            stage, path + "/" + name + "Post", translate=(0.0, y, 0.135),
            half_scale=(0.012, 0.012, 0.065), color=(0.17, 0.19, 0.20), collision=False,
        )


def _author_staging_lead_shield(
    stage: Any,
    layout: FacilityLayoutManifest,
    *,
    grasp_offset_m: tuple[float, float, float],
) -> None:
    """Author a second movable physical shield without touching the primary."""

    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    path = layout.secondary_shield_path
    shield = UsdGeom.Xform.Define(stage, path)
    shield.AddTranslateOp().Set(Gf.Vec3d(*layout.secondary_shield_position_m))
    prim = shield.GetPrim()
    prim.SetDisplayName("Staged lead service shield 02")
    from .payloads import FOIL_M, screen_parts, set_inertia
    _custom_attribute(prim, "rad:shield:thicknessM", Sdf.ValueTypeNames.Double, FOIL_M)
    UsdPhysics.RigidBodyAPI.Apply(prim).CreateRigidBodyEnabledAttr(True)
    enable_contact_reporting(prim)
    parts = screen_parts(grasp_offset_m)
    mass = set_inertia(UsdPhysics.MassAPI.Apply(prim), parts)
    _custom_attribute(prim, "rad:manipulation:payloadKg", Sdf.ValueTypeNames.Double, mass)
    for name, value_type, value in (
        ("rad:role", Sdf.ValueTypeNames.String, "shield"),
        ("rad:material:id", Sdf.ValueTypeNames.String, "lead"),
        ("rad:material:containerOnly", Sdf.ValueTypeNames.Bool, True),
        ("rad:material:mode", Sdf.ValueTypeNames.String, "solid"),
        ("rad:shield:movable", Sdf.ValueTypeNames.Bool, True),
        ("rad:shield:resourceUnits", Sdf.ValueTypeNames.Int, 1),
        ("rad:shield:staged", Sdf.ValueTypeNames.Bool, True),
        ("rad:shield:inventoryId", Sdf.ValueTypeNames.String, "staging-shield-02"),
        ("rad:manipulation:movable", Sdf.ValueTypeNames.Bool, True),
        ("rad:manipulation:removable", Sdf.ValueTypeNames.Bool, False),
        (
            "rad:manipulation:graspFrame",
            Sdf.ValueTypeNames.String,
            "ShieldGraspFrame",
        ),
        ("rad:facility:roomId", Sdf.ValueTypeNames.String, "shield_staging_room"),
    ):
        _custom_attribute(prim, name, value_type, value)
    _author_box_parts(stage, path, parts)
    grasp = UsdGeom.Xform.Define(stage, path + "/ShieldGraspFrame")
    grasp.AddTranslateOp().Set(Gf.Vec3d(*grasp_offset_m))


def preview_looks(stage, root):
    from pxr import Gf, Sdf, UsdShade

    if not stage.GetPrimAtPath(root + "/Looks"):
        return
    for name, rgb, metal in [
        ("backtire_m", (0.034, 0.037, 0.043), 0.0),
        ("Iron", (0.21, 0.22, 0.23), 0.7),
        ("Gold", (0.65, 0.36, 0.083), 0.7),
        ("logo_NVIDIA", (0.17, 0.19, 0.21), 0.0),
    ]:
        path = root + "/Looks/" + name
        prim = stage.GetPrimAtPath(path)
        if not prim:
            continue
        missing = False
        for child in prim.GetChildren():
            for attr in child.GetAttributes():
                if attr.GetTypeName() == Sdf.ValueTypeNames.Asset:
                    entry = attr.Get()
                    if (
                        entry
                        and str(entry.path).endswith((".png", "Gold.mdl", "Iron.mdl"))
                        and not entry.resolvedPath
                    ):
                        missing = True
        if not missing:
            continue
        # The two wheel visuals instance this material layer separately.
        # Only their visual nodes are expanded, never the wheel colliders.
        visual = stage.GetPrimAtPath(root)
        if visual.IsInstance():
            visual.SetInstanceable(False)
            prim = stage.GetPrimAtPath(path)
        for child in list(prim.GetChildren()):
            child.SetActive(False)
        for attr in prim.GetAttributes():
            if attr.GetName().startswith("outputs:mdl:"):
                attr.SetConnections([])
        shader = UsdShade.Shader.Define(stage, path + "/LocalPreview")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.68)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
        UsdShade.Material(prim).CreateSurfaceOutput().ConnectToSource(
            shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        )


def add_real_robot_references(
    stage: Any,
    *,
    assets_root: str | None = None,
    config: RealRobotAssetConfig | None = None,
    include_measurement: bool = True,
) -> dict[str, str]:
    """Replace placeholder boxes with NVIDIA's official robot USD references."""

    from isaacsim.storage.native import get_assets_root_path
    from pxr import Gf, UsdGeom

    cfg = config or RealRobotAssetConfig()
    root = assets_root or get_assets_root_path()
    if not root:
        raise RuntimeError("Isaac Sim assets root is unavailable")
    robots = [
        ("countermeasure_usd", cfg.countermeasure_root, cfg.countermeasure_asset,
         cfg.countermeasure_spawn_m),
    ]
    if include_measurement:
        robots.append((
            "measurement_usd", cfg.measurement_root, cfg.measurement_asset, cfg.measurement_spawn_m,
        ))
    manifest = {"assets_root": root}
    for key, prim_path, asset, spawn in robots:
        if stage.GetPrimAtPath(prim_path).IsValid():
            stage.RemovePrim(prim_path)
        xform = UsdGeom.Xform.Define(stage, prim_path)
        manifest[key] = root + asset
        xform.GetPrim().GetReferences().AddReference(manifest[key])
        if any(spawn):
            xform.AddTranslateOp(opSuffix="launchSite").Set(Gf.Vec3d(*spawn))
    if include_measurement:
        for suffix in ("", "/wheel_left/visual", "/wheel_right/visual"):
            preview_looks(stage, cfg.measurement_root + suffix)
    for side in ("left", "right"):
        finger = stage.GetPrimAtPath(
            cfg.panda_hand_path.rsplit("/", 1)[0] + "/panda_" + side + "finger"
        )
        if finger:
            enable_contact_reporting(finger)
    return manifest


def author_wall_contamination(
    stage: Any,
    surface_path: str,
    center_m: Sequence[float],
    activity_map_path: str | Path,
    treatment_model_path: str | Path,
    *,
    deposition_field: np.ndarray | None = None,
    host_color: Sequence[float] = (0.58, 0.61, 0.62),
) -> None:
    """Author one wall spot with shared rendering, collision and activity geometry."""

    from pxr import Sdf

    from radcounter.core.surface_decontamination import irregular_deposition_field

    surface_x, surface_y, surface_z = center_m

    def wall_points(uv: np.ndarray) -> np.ndarray:
        return np.column_stack((np.full(len(uv), surface_x), uv[:, 0] + surface_y,
                                uv[:, 1] + surface_z))

    field = (
        irregular_deposition_field().reshape(28, 48)
        if deposition_field is None else deposition_field
    )
    prim = author_surface_deposit(
        stage, surface_path, wall_points, (0.72, 0.56), field, activity_map_path, host_color,
        treatment_model_path=treatment_model_path,
    )
    prim.SetDisplayName("Cs-137 wall-mounted planar contamination source")
    _custom_attribute(prim, "rad:decon:surfaceOrientation", Sdf.ValueTypeNames.String, "vertical_x")


def author_surface_deposit(
    stage: Any,
    surface_path: str,
    surface_points: Callable[[np.ndarray], np.ndarray],
    size_uv_m: tuple[float, float],
    field: np.ndarray,
    activity_map_path: str | Path,
    host_color: Sequence[float],
    *,
    treatment_model_path: str | Path | None = None,
) -> Any:
    """Place an irregular deposit on a host using its surface coordinates in metres."""

    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, Vt

    rows, columns = field.shape
    row, column = np.nonzero(field > 0.0)
    cell_size = np.asarray(size_uv_m) / (columns, rows)
    centers = (np.column_stack((column, row)) + 0.5) * cell_size - np.asarray(size_uv_m) / 2
    corners = np.asarray(((-1, -1), (1, -1), (1, 1), (-1, 1))) * cell_size * 0.515
    points = surface_points((centers[:, None, :] + corners).reshape(-1, 2))
    # The winding faces away from the host when -cross(u, v) is the outward normal.
    indices = (np.arange(len(row))[:, None] * 4 + (0, 2, 1, 0, 3, 2)).ravel()
    fraction = field[row, column] / max(float(field.max()), 1e-12)
    overlay = np.column_stack((0.44 + 0.42 * fraction, 0.055 + 0.08 * fraction,
                               np.full_like(fraction, 0.018)))
    colors = np.repeat(0.48 * overlay + 0.52 * np.asarray(host_color), 2, axis=0)
    face_count = len(colors)
    surface = UsdGeom.Mesh.Define(stage, surface_path)
    surface.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    surface.CreateExtentAttr([Gf.Vec3f(*points.min(axis=0)), Gf.Vec3f(*points.max(axis=0))])
    surface.CreateFaceVertexCountsAttr([3] * face_count)
    surface.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(indices.astype(np.int32)))
    surface.CreateSubdivisionSchemeAttr("none")
    display_color = surface.CreateDisplayColorAttr(
        Vt.Vec3fArray.FromNumpy(colors.astype(np.float32))
    )
    display_color.SetMetadata("interpolation", UsdGeom.Tokens.uniform)
    surface_prim = surface.GetPrim()
    activity_path = Path(activity_map_path).resolve()
    layer_path = stage.GetRootLayer().realPath
    if layer_path and activity_path.is_relative_to(Path(layer_path).parent):
        activity_path = activity_path.relative_to(Path(layer_path).parent)
    attributes = [
        ("rad:role", Sdf.ValueTypeNames.String, "contaminated_surface"),
        ("rad:source:type", Sdf.ValueTypeNames.String, "surface"),
        ("rad:source:isotopeId", Sdf.ValueTypeNames.String, "Cs-137"),
        ("rad:source:activityMapUri", Sdf.ValueTypeNames.String, str(activity_path)),
        ("rad:source:activityRevision", Sdf.ValueTypeNames.Int, 0),
        ("rad:source:hiddenFromEstimator", Sdf.ValueTypeNames.Bool, False),
        ("rad:source:enabled", Sdf.ValueTypeNames.Bool, True),
        ("rad:source:irregularMask", Sdf.ValueTypeNames.Bool, True),
        ("rad:source:candidateCellCount", Sdf.ValueTypeNames.Int, field.size),
        ("rad:source:activeCellCount", Sdf.ValueTypeNames.Int, len(row)),
        ("rad:source:activeFaceCount", Sdf.ValueTypeNames.Int, face_count),
        (
            "rad:source:depositionModel",
            Sdf.ValueTypeNames.String,
            "gaussian_lobes_correlated_roughness_holes_satellite_droplets",
        ),
        ("rad:source:geometry", Sdf.ValueTypeNames.String,
         "irregular_masked_triangle_activity_map"),
    ]
    if treatment_model_path is not None:
        UsdPhysics.CollisionAPI.Apply(surface_prim).CreateCollisionEnabledAttr(True)
        attributes.extend((
            ("rad:decon:enabled", Sdf.ValueTypeNames.Bool, True),
            ("rad:decon:activityMapUri", Sdf.ValueTypeNames.String, str(activity_path)),
            ("rad:decon:substrateMaterialId", Sdf.ValueTypeNames.String, "concrete"),
            ("rad:decon:treatmentModelUri", Sdf.ValueTypeNames.String,
             str(Path(treatment_model_path).resolve())),
            ("rad:decon:minToolDwellS", Sdf.ValueTypeNames.Double, 0.4),
            ("rad:decon:hostDisplayColor", Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*host_color)),
            ("rad:decon:rasterRows", Sdf.ValueTypeNames.Int, 6),
        ))
    for name, value_type, value in attributes:
        _custom_attribute(surface_prim, name, value_type, value)
    return surface_prim


def author_dry_contact_wiping_tool(stage: Any, cfg: RealRobotAssetConfig) -> None:
    """Attach the shared load-sensing wiping cartridge to the installed Franka."""

    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    tool_root_path = cfg.decon_tool_path.rsplit("/", 1)[0]
    UsdGeom.Xform.Define(stage, tool_root_path)
    contact = UsdGeom.Xform.Define(stage, cfg.decon_tool_path)
    # The probe frame is the unloaded pad face, not the center of its housing.
    contact.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, PAD_FACE_OFFSET_M))
    contact_prim = contact.GetPrim()
    _custom_attribute(contact_prim, "rad:role", Sdf.ValueTypeNames.String, "decon_tool")
    _custom_attribute(
        contact_prim,
        "rad:decon:toolAxis",
        Sdf.ValueTypeNames.Double3,
        Gf.Vec3d(0.0, 0.0, 1.0),
    )
    _cylinder(
        stage,
        tool_root_path + "/MountingFlange",
        translate=(0.0, 0.0, 0.114),
        half_extent=(0.038, 0.038, 0.014),
        axis="Z",
        color=(0.32, 0.36, 0.39),
        collision=False,
    )
    _cube(
        stage,
        tool_root_path + "/LoadCellHousing",
        translate=(0.0, 0.0, 0.157),
        half_scale=(0.031, 0.029, 0.034),
        color=(0.14, 0.19, 0.22),
        collision=False,
    )
    _cube(
        stage,
        cfg.decon_tool_path + "/PadCassette",
        translate=(0.0, 0.0, 0.195 - PAD_FACE_OFFSET_M),
        half_scale=(0.095, 0.075, 0.015),
        color=(0.17, 0.32, 0.35),
        collision=False,
    )
    pad = _cube(
        stage,
        cfg.decon_tool_path + "/Pad",
        translate=(0.0, 0.0, -0.011),
        half_scale=(0.095, 0.075, 0.011),
        color=(0.08, 0.43, 0.44),
    )
    bind_compliant_pad(stage, contact_prim, pad, stage.GetPrimAtPath(cfg.panda_hand_path))
    # The fixture is selected for treatment. Keep the standard gripper clear
    # for the stage's shield and object handling jobs.
    UsdGeom.Imageable(stage.GetPrimAtPath(tool_root_path)).MakeInvisible()
    UsdPhysics.CollisionAPI(pad).GetCollisionEnabledAttr().Set(False)


def author_real_robot_task_scene(
    stage: Any,
    activity_map_path: str | Path,
    treatment_model_path: str | Path,
    *,
    config: RealRobotAssetConfig | None = None,
) -> None:
    """Attach detector/tool hardware and author physically plausible task props."""

    from pxr import Gf, Sdf, UsdGeom

    cfg = config or RealRobotAssetConfig()
    required = (
        cfg.countermeasure_root,
        cfg.measurement_articulation,
        cfg.panda_hand_path,
    )
    missing = [path for path in required if not stage.GetPrimAtPath(path).IsValid()]
    if missing:
        raise RuntimeError(f"real robot references are not composed: {missing}")

    countermeasure = stage.GetPrimAtPath(cfg.countermeasure_root)
    measurement = stage.GetPrimAtPath(cfg.measurement_root)
    _custom_attribute(countermeasure, "rad:role", Sdf.ValueTypeNames.String, "countermeasure_robot")
    _custom_attribute(measurement, "rad:role", Sdf.ValueTypeNames.String, "measurement_robot")
    for prim, model, dofs, controller in (
        (
            countermeasure,
            "Clearpath Ridgeback + Franka Emika Panda",
            15 + 4 * ROLLER_COUNT,
            "Mecanum wheel velocity drives + passive rollers + Lula IK + sprung pad",
        ),
        (
            measurement,
            "NVIDIA Nova Carter",
            7,
            "differential wheel articulation",
        ),
    ):
        _custom_attribute(prim, "rad:robot:model", Sdf.ValueTypeNames.String, model)
        _custom_attribute(prim, "rad:robot:dofCount", Sdf.ValueTypeNames.Int, dofs)
        _custom_attribute(
            prim,
            "rad:robot:controller",
            Sdf.ValueTypeNames.String,
            controller,
        )
        _custom_attribute(
            prim,
            "rad:robot:geometryFidelity",
            Sdf.ValueTypeNames.String,
            "manufacturer_asset",
        )

    author_ridgeback_wheels(stage, cfg.countermeasure_root)

    detector = UsdGeom.Xform.Define(stage, cfg.detector_path)
    detector.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.72))
    detector_prim = detector.GetPrim()
    _custom_attribute(detector_prim, "rad:role", Sdf.ValueTypeNames.String, "detector")
    _custom_attribute(
        detector_prim,
        "rad:detector:id",
        Sdf.ValueTypeNames.String,
        "gamma-counter",
    )
    detector_body = UsdGeom.Cylinder.Define(stage, cfg.detector_path + "/GammaDetector")
    detector_body.CreateAxisAttr("Z")
    detector_body.CreateRadiusAttr(0.11)
    detector_body.CreateHeightAttr(0.28)
    detector_body.CreateDisplayColorAttr([Gf.Vec3f(0.95, 0.68, 0.08)])
    # The counter is a child of the chassis, 0.72 m above its ground datum.
    # Show its support on both sides of the central lidar. As with the
    # housing, these are visual parts, without a new mass or attenuator.
    mount_color = (0.17, 0.21, 0.24)
    for side, y in (("Left", 0.092), ("Right", -0.092)):
        _cube(
            stage,
            f"{cfg.detector_path}/{side}Support",
            translate=(0.0, y, -0.31),
            half_scale=(0.026, 0.012, 0.16),
            color=mount_color,
            collision=False,
        )
    _cylinder(
        stage,
        cfg.detector_path + "/BaseFlange",
        translate=(0, 0, -0.148),
        half_extent=(0.114, 0.114, 0.009),
        axis="Z",
        color=mount_color,
        collision=False,
    )
    _cylinder(
        stage,
        cfg.detector_path + "/Cap",
        translate=(0, 0, 0.129),
        half_extent=(0.112, 0.112, 0.011),
        axis="Z",
        color=mount_color,
        collision=False,
    )

    author_dry_contact_wiping_tool(stage, cfg)
    author_intervention_environment(stage, activity_map_path, treatment_model_path, config=cfg)


def author_intervention_environment(
    stage: Any,
    activity_map_path: str | Path,
    treatment_model_path: str | Path,
    *,
    config: RealRobotAssetConfig,
) -> None:
    """Compose the shared task geometry without requiring robot articulation assets.

    This also supports static rescoring of recorded outcomes in OpenUSD.
    It does not apply a treatment, move a robot or issue contact evidence.
    """
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    cfg = config
    # The legacy floor patch is replaced by the reachable workbench below.  It
    # remains in the stage for provenance, but cannot participate in treatment
    # or radiation after the high-fidelity task scene is composed.
    legacy_surface = stage.GetPrimAtPath("/World/ContaminatedFloor")
    if legacy_surface.IsValid():
        UsdGeom.Imageable(legacy_surface).MakeInvisible()
        legacy_collision = legacy_surface.GetAttribute("physics:collisionEnabled")
        if legacy_collision:
            legacy_collision.Set(False)
        for attribute_name in ("rad:source:enabled", "rad:decon:enabled"):
            attribute = legacy_surface.GetAttribute(attribute_name)
            if attribute:
                attribute.Set(False)

    for path in (
        "/World/DeconWorkbench",
        cfg.decon_surface_path,
        cfg.shield_path,
    ):
        if stage.GetPrimAtPath(path).IsValid():
            stage.RemovePrim(path)
    author_wall_contamination(
        stage,
        cfg.decon_surface_path,
        cfg.decon_workbench_center_m,
        activity_map_path,
        treatment_model_path,
    )
    facility_layout = (
        _author_remote_decon_facility(stage) if cfg.include_validation_facility else None
    )
    if facility_layout is None:
        # Imported environments retain their own geometry.  The canonical
        # validation cell remains available as the separate vertical-slice
        # environment and must never be silently overlaid on a selected CAD.
        for validation_path in (
            "/World/RemoteDeconFacility",
            "/World/StagingLeadShield",
            "/World/DetectorStations/RemoteDeconRoom",
        ):
            if stage.GetPrimAtPath(validation_path).IsValid():
                stage.RemovePrim(validation_path)

    shield = UsdGeom.Xform.Define(stage, cfg.shield_path)
    shield.AddTranslateOp().Set(Gf.Vec3d(*cfg.shield_initial_position_m))
    shield_prim = shield.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(shield_prim).CreateRigidBodyEnabledAttr(True)
    enable_contact_reporting(shield_prim)
    mass = UsdPhysics.MassAPI.Apply(shield_prim)
    if cfg.lightweight_screen:
        from .payloads import FOIL_M, screen_parts, set_inertia

        parts = screen_parts(cfg.shield_grasp_offset_m)
        set_inertia(mass, parts)
        shield_prim.SetDisplayName("Framed lead sheet")
        thickness = FOIL_M
    else:
        from .payloads import DENSITY_KG_M3
        thickness = .05
        mass.CreateMassAttr(DENSITY_KG_M3["lead"] * thickness * .44 * .70)
        mass.CreateCenterOfMassAttr(Gf.Vec3f(0.,0.,.55))
    _custom_attribute(shield_prim, "rad:manipulation:payloadKg", Sdf.ValueTypeNames.Double,
                      float(mass.GetMassAttr().Get()))
    _custom_attribute(shield_prim, "rad:shield:thicknessM", Sdf.ValueTypeNames.Double, thickness)
    for name, value_type, value in (
        ("rad:role", Sdf.ValueTypeNames.String, "shield"),
        ("rad:material:id", Sdf.ValueTypeNames.String, "lead"),
        ("rad:material:containerOnly", Sdf.ValueTypeNames.Bool, True),
        ("rad:material:mode", Sdf.ValueTypeNames.String, "solid"),
        ("rad:shield:movable", Sdf.ValueTypeNames.Bool, True),
        ("rad:shield:resourceUnits", Sdf.ValueTypeNames.Int, 1),
        ("rad:manipulation:movable", Sdf.ValueTypeNames.Bool, True),
        ("rad:manipulation:removable", Sdf.ValueTypeNames.Bool, False),
        ("rad:manipulation:graspFrame", Sdf.ValueTypeNames.String, "ShieldGraspFrame"),
    ):
        _custom_attribute(shield_prim, name, value_type, value)
    if cfg.lightweight_screen:
        _author_box_parts(stage, cfg.shield_path, parts)
    else:
        _author_panel_supports(stage, cfg.shield_path)
        _cube(
            stage,
            cfg.shield_path + "/Base",
            translate=(0.0, 0.0, 0.035),
            half_scale=(0.18, 0.30, 0.035),
            color=(0.11, 0.12, 0.13),
        )
        plate = _cube(
            stage,
            cfg.shield_path + "/Plate",
            translate=(0.0, 0.0, 0.55),
            half_scale=(0.025, 0.22, 0.35),
            color=(0.20, 0.22, 0.24),
        )
        _custom_attribute(plate, "rad:material:id", Sdf.ValueTypeNames.String, "lead")
        _custom_attribute(plate, "rad:material:mode", Sdf.ValueTypeNames.String, "solid")
        # Extend the service handle from the west face of the plate far enough for
        # the Franka wrist to descend without striking the plate.  The grasp frame
        # sits near the outer end while the same rigid handle remains connected to
        # the shield body.
        handle_inner_x = -0.025
        handle_outer_x = cfg.shield_grasp_offset_m[0] - 0.04
        handle_center_x = 0.5 * (handle_inner_x + handle_outer_x)
        handle_half_length_x = 0.5 * abs(handle_inner_x - handle_outer_x)
        _cube(
            stage,
            cfg.shield_path + "/Handle",
            translate=(
                handle_center_x,
                cfg.shield_grasp_offset_m[1],
                cfg.shield_grasp_offset_m[2],
            ),
            half_scale=(handle_half_length_x, 0.015, 0.018),
            color=(0.92, 0.56, 0.08),
        )
    grasp = UsdGeom.Xform.Define(stage, cfg.shield_grasp_path)
    grasp.AddTranslateOp().Set(Gf.Vec3d(*cfg.shield_grasp_offset_m))
    if facility_layout is not None:
        _author_staging_lead_shield(
            stage,
            facility_layout,
            grasp_offset_m=cfg.shield_grasp_offset_m,
        )
    UsdGeom.Xform.Define(stage, "/World/DeconCleanTrace")

    # Keep the effective masses of the benchmark separate from the hollow
    # sample carrier and barrier used in the portable handling exercise.
    if cfg.portable_cargo:
        from .payloads import barrier_parts, carrier_parts, set_inertia, steel_case

        zone = stage.GetPrimAtPath("/World/DisposalZone")
        storage = stage.GetPrimAtPath("/World/DisposalStorage")
        if not zone or not storage:
            raise ValueError("portable cargo requires the four-room storage enclosure")
        # Keep wipes separate from the parking position of the delivered load.
        receiver = UsdGeom.Xform.Define(stage, "/World/DisposalStorage/WipeReceiver")
        receiver.AddTranslateOp().Set(Gf.Vec3d(0, 0.78, 0.10))
        _author_box_parts(stage, str(receiver.GetPath()), steel_case())
        _custom_attribute(
            zone, "rad:disposal:wipeReceiver", Sdf.ValueTypeNames.String, str(receiver.GetPath())
        )
    payloads = (
        (
            "/World/HiddenContaminatedDrum",
            "GraspFrame",
            (0.0, -0.50, 0.25),
            (1.6, -1.8, 0.0),
            0.90,
            2.7,
        ),
        (
            "/World/MovableObstacle",
            "ObstacleGraspFrame",
            (-0.72, 0.0, 0.12),
            (5.2, -1.8, 0.0),
            0.72,
            2.8,
        ),
    )
    for (
        object_path,
        frame_name,
        frame_offset,
        parking_offset,
        base_stand_off_m,
        payload_kg,
    ) in payloads:
        object_prim = stage.GetPrimAtPath(object_path)
        if not object_prim or not object_prim.IsValid():
            # Environment catalogs may supply only the selected facility and
            # articulated decontamination task. Optional relocation/disposal
            # props are augmented when present and simply remain unavailable
            # as actions when absent.
            continue
        enable_contact_reporting(object_prim)
        mass = UsdPhysics.MassAPI.Apply(object_prim)
        if cfg.portable_cargo:
            sample = object_path == "/World/HiddenContaminatedDrum"
            for child in ("Drum",) if sample else ("Body", "Base"):
                stage.RemovePrim(f"{object_path}/{child}")
            parts = carrier_parts() if sample else barrier_parts()
            object_prim.SetDisplayName("Sample carrier" if sample else "Portable barrier")
            if sample:
                # Set the authored feet on the floor before starting physics.
                translate = object_prim.GetAttribute("xformOp:translate")
                x, y, _ = translate.Get()
                translate.Set(Gf.Vec3d(x, y, 0.5))
            _author_box_parts(stage, object_path, parts)
            payload_kg = set_inertia(mass, parts)
            frame_offset = next(p.center for p in parts if p.name == "ManipulatorHandle")
            base_stand_off_m = 0.82
        else:
            mass.CreateMassAttr(payload_kg)
        _custom_attribute(
            object_prim,
            "rad:manipulation:payloadKg",
            Sdf.ValueTypeNames.Double,
            payload_kg,
        )
        _custom_attribute(
            object_prim,
            "rad:manipulation:placementReference",
            Sdf.ValueTypeNames.String,
            "root",
        )
        _custom_attribute(
            object_prim,
            "rad:manipulation:parkingOffsetM",
            Sdf.ValueTypeNames.Double3,
            Gf.Vec3d(*parking_offset),
        )
        _custom_attribute(
            object_prim,
            "rad:manipulation:baseStandOffM",
            Sdf.ValueTypeNames.Double,
            base_stand_off_m,
        )
        frame_path = f"{object_path}/{frame_name}"
        frame = UsdGeom.Xform.Define(stage, frame_path)
        frame.ClearXformOpOrder()
        frame.AddTranslateOp().Set(Gf.Vec3d(*frame_offset))
        if cfg.portable_cargo:
            continue
        _cube(
            stage,
            object_path + "/ManipulatorHandle",
            translate=frame_offset,
            half_scale=(0.10, 0.015, 0.018),
            color=(0.92, 0.56, 0.08),
            collision=False,
        )
        if object_path == "/World/HiddenContaminatedDrum":
            # Join the outer crossbar to the drum while keeping the Franka
            # wrist clear of the 0.32 m drum radius during vertical approach.
            _cube(
                stage,
                object_path + "/ManipulatorHandleStem",
                translate=(0.0, -0.41, 0.25),
                half_scale=(0.018, 0.09, 0.018),
                color=(0.92, 0.56, 0.08),
                collision=False,
            )


class RidgebackFrankaController:
    """Control every Ridgeback+Franka DOF through one Isaac articulation."""

    wheel_joint_names = WHEEL_DRIVE_NAMES
    arm_joint_names = tuple(f"panda_joint{index}" for index in range(1, 8))
    finger_joint_names = ("panda_finger_joint1", "panda_finger_joint2")
    downward_orientation_wxyz = np.asarray((0.0, 1.0, 0.0, 0.0), dtype=np.float64)

    def __init__(
        self,
        stage: Any,
        stepper: Any,
        *,
        config: RealRobotAssetConfig | None = None,
        articulation: Any | None = None,
        progress_callback: OperationProgressCallback | None = None,
    ) -> None:
        from isaacsim.core.prims import SingleArticulation
        from isaacsim.robot_motion.motion_generation import (
            ArticulationKinematicsSolver,
            LulaKinematicsSolver,
        )
        from isaacsim.robot_motion.motion_generation.interface_config_loader import (
            load_supported_lula_kinematics_solver_config,
        )

        self.stage = stage
        self.stepper = stepper
        self.config = config or RealRobotAssetConfig()
        self.robot = articulation or SingleArticulation(
            self.config.countermeasure_articulation, name="radcounter_ridgeback_franka"
        )
        if articulation is None:
            self.robot.initialize()
        self.controller = self.robot.get_articulation_controller()
        self.controller.switch_control_mode(mode="position")
        self.dof_names = tuple(self.robot.dof_names)
        expected = set(self.wheel_joint_names + self.arm_joint_names + self.finger_joint_names)
        missing = sorted(expected.difference(self.dof_names))
        if missing:
            raise RuntimeError(f"Ridgeback+Franka DOFs are missing: {missing}")
        self.indices = {name: self.robot.get_dof_index(name) for name in expected}
        self._wheel_indices = np.asarray(
            [self.indices[name] for name in self.wheel_joint_names], dtype=np.int32
        )
        self.stop_base()
        import lula

        lula_config = load_supported_lula_kinematics_solver_config("Franka")
        limits = {name: self.indices[name] for name in self.arm_joint_names}
        xml, efforts = constrained_urdf(
            Path(lula_config["urdf_path"]).read_text(), self.robot.dof_properties, limits
        )
        descriptor = Path(lula_config["robot_description_path"]).read_text()
        self._lula = LulaKinematicsSolver(
            **lula_config, robot_description=lula.load_robot_from_memory(descriptor, xml)
        )
        if tuple(self._lula.get_joint_names()) != self.arm_joint_names:
            raise ValueError("Franka IK and articulation joint order disagree")
        self._arm_limits = self._lula.get_cspace_position_limits()
        self._arm_speeds = self._lula.get_cspace_velocity_limits()
        self._arm_accelerations = self._lula.get_cspace_acceleration_limits()
        self._arm_jerks = self._lula.get_cspace_jerk_limits()
        arm_indices = list(limits.values())
        self.controller.set_max_efforts(efforts, joint_indices=arm_indices)
        self._arm_efforts = np.asarray(self.controller.get_max_efforts())[arm_indices]
        if not np.allclose(self._arm_efforts, efforts):
            raise RuntimeError("Franka drive torque limits were not applied")
        self._solver = ArticulationKinematicsSolver(
            self.robot,
            self._lula,
            "right_gripper",
        )
        arm = self._arm_positions()
        self._arm_min = arm.copy()
        self._arm_max = arm.copy()
        self._arm_peak_speed = np.zeros_like(arm)
        self._grasp_joint_path = self.config.panda_hand_path + "/RadCounterShieldGraspJoint"
        self._handle_collision_enabled = True
        self.last_grip = {}
        self.last_settlement = {}
        self._key_contact = None
        self._grasped_object_path: str | None = None
        self.last_base_positions = self.base_pose()
        self.last_base_target = self.last_base_positions.copy()
        self.last_base_motion_steps = 0
        self.last_base_failure_reason: str | None = None
        self.trace: list[str] = ["idle"]
        self.progress_callback = progress_callback

    @staticmethod
    def _smoothstep(value: float) -> float:
        return value * value * (3.0 - 2.0 * value)

    def _positions(self) -> np.ndarray:
        return np.asarray(self.robot.get_joint_positions(), dtype=np.float64)

    def _arm_positions(self) -> np.ndarray:
        positions = self._positions()
        return positions[[self.indices[name] for name in self.arm_joint_names]]

    def _observe_arm(self) -> None:
        arm = self._arm_positions()
        self._arm_min = np.minimum(self._arm_min, arm)
        self._arm_max = np.maximum(self._arm_max, arm)
        rates = np.asarray(self.robot.get_joint_velocities(), dtype=float)
        measured = rates[[self.indices[name] for name in self.arm_joint_names]]
        self._arm_peak_speed = np.maximum(self._arm_peak_speed, np.abs(measured))

    def arm_limit_audit(self) -> dict[str, object]:
        lo, hi = self._arm_limits
        return {
            "joints": list(self.arm_joint_names),
            "lower_rad": lo.tolist(),
            "upper_rad": hi.tolist(),
            "velocity_limits_rad_s": self._arm_speeds.tolist(),
            "effort_limits_Nm": self._arm_efforts.tolist(),
            "min_rad": self._arm_min.tolist(),
            "max_rad": self._arm_max.tolist(),
            "peak_measured_speed_rad_s": self._arm_peak_speed.tolist(),
        }

    @property
    def arm_joint_excursion_rad(self) -> float:
        return float(np.max(self._arm_max - self._arm_min))

    def _arm_steps(self, delta_rad: np.ndarray, requested: int) -> int:
        return max(
            requested,
            arm_steps(
                delta_rad, self._arm_speeds, self._arm_accelerations, self._arm_jerks, 1 / 60
            ),
        )

    def _transition(self, state: str) -> None:
        self.trace.append(state)
        self._emit_progress(phase=state)

    def _emit_progress(self, **event: object) -> None:
        if self.progress_callback is not None:
            self.progress_callback(event)

    def _step(self, callback: FrameCallback | None, frame: int) -> None:
        self.stepper.step(render=True)
        self._observe_arm()
        if callback is not None:
            callback(1.0 / 60.0, frame)

    def _sync_kinematics_base(self) -> None:
        position, orientation = _world_pose(self.stage, self.config.panda_base_path)
        self._lula.set_robot_base_pose(position, orientation)

    def _handle_clearance(self, grasp, lift_m):
        self._sync_kinematics_base()

        def reachable(point):
            _, ok = self._solver.compute_inverse_kinematics(
                point, self.downward_orientation_wxyz,
                position_tolerance=0.006, orientation_tolerance=0.08,
            )
            return ok

        return handle_approach(grasp, self.base_pose()[:2], lift_m, reachable)

    def end_effector_position(self) -> np.ndarray:
        self._sync_kinematics_base()
        position, _ = self._solver.compute_end_effector_pose(position_only=True)
        return np.asarray(position, dtype=np.float64)

    def base_pose(self) -> np.ndarray:
        """Read chassis x, y, and yaw after the most recent PhysX step."""

        position, quat = _world_pose(self.stage, self.config.countermeasure_articulation)
        w, x, y, z = quat
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        return np.asarray((position[0], position[1], yaw))

    def _drive_wheels(self, body_twist: np.ndarray) -> None:
        from isaacsim.core.utils.types import ArticulationAction

        self.controller.apply_action(
            ArticulationAction(
                joint_velocities=mecanum_joint_velocities(body_twist),
                joint_indices=self._wheel_indices,
            )
        )

    def stop_base(self) -> None:
        """Park by holding the current hub angles with finite motor effort."""

        from isaacsim.core.utils.types import ArticulationAction

        angles = self._positions()[self._wheel_indices]
        for index in self._wheel_indices:
            self.controller.switch_dof_control_mode(int(index), "position")
        self.controller.apply_action(
            ArticulationAction(
                joint_positions=angles,
                joint_velocities=np.zeros(len(angles)),
                joint_indices=self._wheel_indices,
            )
        )

    def move_base(
        self,
        target_xy_yaw: Sequence[float],
        *,
        tolerance: float = 0.025,
        keep_heading: bool = False,
        _loaded_guard: Callable[[np.ndarray], str | None] | None = None,
        _loaded_centerline_start: np.ndarray | None = None,
        _loaded_limits: CarryLimits = TERRAIN_CARRY,
    ) -> bool:
        """Face the route in transit and align at the goal using live wheel traction."""

        from omni.timeline import get_timeline_interface

        target = np.asarray(target_xy_yaw, dtype=np.float64)
        if target.shape != (3,) or not np.all(np.isfinite(target)):
            raise ValueError("target_xy_yaw must contain finite x, y, and yaw")
        if not math.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("tolerance must be finite and positive")
        timeline = get_timeline_interface()
        dt_s = 1.0 / 60.0
        self.last_base_target = target.copy()
        pose = self.base_pose()
        initial_distance = max(float(np.linalg.norm(target[:2] - pose[:2])), tolerance)
        initial_heading = float(pose[2])
        loaded = getattr(self, "_grasped_object_path", None) is not None
        # Do not replace the checked carry mode by a generic navigation
        # label on the first speed update of each loaded leg.
        trace = getattr(self, "trace", ())
        phase = trace[-1] if loaded and trace and trace[-1].startswith("loaded_") else "navigating"
        yaw_tolerance = CARRY_ARRIVAL_YAW_TOLERANCE_RAD if loaded else tolerance
        mode = (
            "forward"
            if initial_distance > RIDGEBACK_SHORT_MOVE_M and not keep_heading
            else "hold_heading"
        )
        centerline = None
        if _loaded_centerline_start is not None:
            segment = target[:2] - _loaded_centerline_start
            segment_length = np.linalg.norm(segment)
            if segment_length > 1.0e-6:
                centerline = segment / segment_length
        precise = loaded and _loaded_limits.flat_only
        # Roller slip can shift the pivot even in a wide, level turn. Hold
        # the checked start position until the payload faces the segment.
        waiting_for_bearing = loaded and mode == "forward" and centerline is not None
        velocity = np.zeros(3)
        measured_slip = 0.0
        self.last_base_motion_steps = 0
        self.last_base_failure_reason = None
        if loaded and _loaded_guard is None:
            self.last_base_failure_reason = "a raised payload requires a checked route"
            return False
        # Angular error is measured as arc length at the outside wheel.
        wheel_lever_m = math.hypot(WHEEL_HALF_LENGTH_M, WHEEL_HALF_TRACK_M)
        progress_error_m = math.inf
        unproductive_command_m = 0.0
        if not timeline.is_playing() or not self.robot.handles_initialized:
            return False
        try:
            for index in self._wheel_indices:
                self.controller.switch_dof_control_mode(int(index), "velocity")
            while timeline.is_playing() and self.robot.handles_initialized:
                if not np.all(np.isfinite(pose)):
                    return False
                if _loaded_guard is not None:
                    violation = _loaded_guard(pose)
                    if violation:
                        self.last_base_failure_reason = violation
                        return False
                error_xy = target[:2] - pose[:2]
                distance = float(np.linalg.norm(error_xy))
                final_heading_error = math.remainder(float(target[2] - pose[2]), math.tau)
                measured_xy = np.asarray(self.robot.get_linear_velocity()[:2])
                measured_yaw = float(self.robot.get_angular_velocity()[2])
                if not np.all(np.isfinite(measured_xy)) or not math.isfinite(measured_yaw):
                    return False
                if (
                    distance <= tolerance
                    and abs(final_heading_error) <= yaw_tolerance
                    and np.linalg.norm(measured_xy) <= 0.045
                    and abs(measured_yaw) <= 0.07
                ):
                    self._emit_progress(phase=phase, progress=1.0)
                    return True
                if mode != "align" and distance <= (
                    max(0.10, tolerance) if mode == "forward" else tolerance
                ):
                    mode = "align"
                    progress_error_m = math.inf
                    unproductive_command_m = 0.0
                if centerline is not None:
                    along = float(error_xy @ centerline)
                    cross_track = error_xy - along * centerline
                if mode == "forward":
                    aim = error_xy
                    if centerline is not None:
                        aim = cross_track + min(along, 0.55) * centerline
                    goal_heading = math.atan2(float(aim[1]), float(aim[0]))
                elif mode == "hold_heading":
                    goal_heading = float(target[2]) if precise and centerline is not None else (
                        initial_heading
                    )
                else:
                    goal_heading = float(target[2])
                heading_error = math.remainder(goal_heading - float(pose[2]), math.tau)
                if waiting_for_bearing and abs(heading_error) <= 0.12:
                    waiting_for_bearing = False
                anchoring = waiting_for_bearing or (
                    loaded
                    and _loaded_centerline_start is not None
                    and (
                        centerline is None
                        or (mode == "align" and abs(heading_error) > yaw_tolerance)
                    )
                )
                remaining_m = distance + wheel_lever_m * abs(heading_error)
                if remaining_m < progress_error_m - min(0.012, tolerance / 2):
                    progress_error_m = remaining_m
                    unproductive_command_m = 0.0
                elif unproductive_command_m >= 0.75:
                    self.last_base_failure_reason = (
                        f"wheel motion stalled with {distance:.3f} m position error and "
                        f"{abs(heading_error):.3f} rad heading error"
                    )
                    self._emit_progress(
                        phase="navigation_stalled", detail=self.last_base_failure_reason,
                    )
                    return False
                cosine, sine = math.cos(pose[2]), math.sin(pose[2])
                world_to_body = np.asarray(((cosine, sine), (-sine, cosine)))
                measured_body = world_to_body @ measured_xy
                hub_rates = np.asarray(self.robot.get_joint_velocities())[self._wheel_indices]
                odometry = mecanum_wheel_odometry(hub_rates)
                discrepancy = math.hypot(
                    float(np.linalg.norm(odometry[:2] - measured_body)),
                    wheel_lever_m * float(odometry[2] - measured_yaw),
                )
                measured_slip = 0.90 * measured_slip + 0.10 * discrepancy
                # Back off when wheel odometry and chassis motion diverge.
                grip_scale = 1.0 / (1.0 + 6.0 * max(0.0, measured_slip - 0.08))
                speed_limit = (
                    RIDGEBACK_TRANSIT_SPEED_M_S
                    if mode == "forward" and not loaded
                    else _loaded_limits.speed_m_s if loaded else RIDGEBACK_ALIGNMENT_SPEED_M_S
                )
                speed = min(speed_limit * grip_scale, math.sqrt(1.2 * distance))
                correction = 2.4 * error_xy
                if centerline is not None and mode == "hold_heading":
                    cruise = float(np.clip(2.4 * along, -1.42 * speed, 1.42 * speed))
                    correction = cruise * centerline + 4.0 * cross_track
                if anchoring:
                    anchor = _loaded_centerline_start if waiting_for_bearing else target[:2]
                    correction = 4.5 * (anchor - pose[:2])
                    speed = min(speed, 0.09 * grip_scale)
                elif (
                    precise and mode == "hold_heading"
                    and tolerance < distance < 0.10
                    and np.linalg.norm(measured_body) < 0.01 and measured_slip < 0.08
                ):
                    # At the end of a short lateral correction, the proportional
                    # command can leave all four hubs stationary. Increase the
                    # requested rate smoothly only while traction is not slipping.
                    # Keep the speed, effort, braking and stall limits unchanged.
                    correction *= 1.0 + np.clip((unproductive_command_m - 0.12) / 0.20, 0, 1)
                desired = world_to_body @ correction - 0.42 * measured_body
                if mode == "forward" and not anchoring:
                    desired[0] = max(0.0, desired[0])
                    desired[1] = 0.0
                else:
                    # Preserve the travel direction when limiting lateral roller speed.
                    lateral = float(desired[1])
                    limited_lateral = float(
                        np.clip(lateral, -RIDGEBACK_LATERAL_SPEED_M_S, RIDGEBACK_LATERAL_SPEED_M_S)
                    )
                    if loaded and limited_lateral != lateral:
                        desired[0] *= limited_lateral / lateral
                    desired[1] = limited_lateral
                if not anchoring:
                    if distance <= tolerance:
                        desired.fill(0.0)
                    # Wait for the heading before restoring translation.
                    desired *= np.clip((0.30 - abs(heading_error)) / 0.20, 0.0, 1.0)
                desired *= min(1.0, speed / max(np.linalg.norm(desired), 1.0e-9))
                change = desired - velocity[:2]
                linear_change = RIDGEBACK_LINEAR_ACCELERATION_M_S2 * dt_s * grip_scale
                velocity[:2] += change / max(1.0, np.linalg.norm(change) / linear_change)
                turn_limit = (
                    (0.28 if precise else 0.38) if loaded else RIDGEBACK_TURN_SPEED_RAD_S
                ) * grip_scale
                yaw_command = 2.6 * heading_error
                if (
                    not loaded and mode == "align" and distance <= tolerance
                    and yaw_tolerance < abs(heading_error) < 0.06
                    and abs(measured_yaw) < 0.015 and abs(odometry[2]) < 0.025
                    and measured_slip < 0.08
                ):
                    # Static friction can stop the hubs just short of final
                    # alignment. Increase effort only while both chassis and
                    # hubs are still. Retain all speed, slew and stall limits.
                    yaw_command *= 1 + np.clip((unproductive_command_m - 0.04) / 0.14, 0, 1)
                turn = float(np.clip(
                    yaw_command - 0.8 * measured_yaw, -turn_limit, turn_limit
                ))
                yaw_change = RIDGEBACK_ANGULAR_ACCELERATION_RAD_S2 * dt_s * grip_scale
                velocity[2] += np.clip(turn - velocity[2], -yaw_change, yaw_change)
                unproductive_command_m += dt_s * (
                    np.linalg.norm(velocity[:2]) + wheel_lever_m * abs(velocity[2])
                )
                observer = getattr(self, "wheel_observer", None)
                if observer is not None:
                    observer(
                        loaded, pose.copy(), velocity.copy(), hub_rates.copy(),
                        measured_body.copy(), measured_yaw, odometry.copy(),
                    )
                self._drive_wheels(velocity)
                frame = self.last_base_motion_steps + 1
                self._step(None, frame)
                pose = self.base_pose()
                self.last_base_motion_steps = frame
                if frame == 1 or frame % 6 == 0:
                    self._emit_progress(
                        phase=phase,
                        progress=max(0.0, 1.0 - distance / initial_distance),
                        target_m=(float(target[0]), float(target[1]), 0.0),
                    )
            return False
        finally:
            if self.robot.handles_initialized:
                self.stop_base()
            if np.all(np.isfinite(pose)):
                self.last_base_positions = pose.copy()
                self.last_base_positions[2] = target[2] + math.remainder(
                    float(pose[2] - target[2]), math.tau
                )

    def navigate_to(
        self,
        target_position_m: Sequence[float],
        target_yaw_rad: float | None = None,
        *,
        tolerance_m: float = 0.025,
        keep_heading: bool = False,
    ) -> ArticulatedTaskReport:
        """Follow a chassis goal with the four wheel motors and scene contact."""

        target = np.asarray(target_position_m, dtype=np.float64)
        if target.shape not in {(2,), (3,)}:
            raise ValueError("target_position_m must contain x/y or x/y/z")
        if target_yaw_rad is None:
            pose = self.base_pose()
            direction = target[:2] - pose[:2]
            yaw = float(pose[2])
            if (
                not keep_heading
                and self._grasped_object_path is None
                and np.linalg.norm(direction) > RIDGEBACK_SHORT_MOVE_M
            ):
                yaw = math.atan2(float(direction[1]), float(direction[0]))
        else:
            yaw = float(target_yaw_rad)
        self._transition("navigating")
        success = self.move_base(
            (float(target[0]), float(target[1]), yaw),
            tolerance=tolerance_m,
            keep_heading=keep_heading,
        )
        state = "complete" if success else "failed"
        self._transition(state)
        return ArticulatedTaskReport(
            state,
            success,
            self.last_base_motion_steps,
            "articulated base target reached" if success else (
                self.last_base_failure_reason or "articulated base target failed"
            ),
            phases=("navigate",),
            arm_joint_excursion_rad=self.arm_joint_excursion_rad,
        )

    def navigate_route(
        self,
        route_m: Sequence[Sequence[float]],
        final_yaw_rad: float | None = None,
    ) -> ArticulatedTaskReport:
        phases: list[str] = []
        total_steps = 0
        route = tuple(route_m)
        if not route:
            return ArticulatedTaskReport(
                "failed", False, 0, "articulated base route is empty", phases=()
            )
        self._emit_progress(
            phase="navigating",
            progress=0.0,
            path_m=tuple(tuple(map(float, point[:3])) for point in route),
        )
        for index, waypoint in enumerate(route):
            final = index == len(route) - 1
            yaw = final_yaw_rad if final else None
            # The arm solves its Cartesian targets from the parked, measured
            # chassis pose. Reserve fine positioning for the tool, so the
            # roller chassis can park within its verified docking envelope.
            result = self.navigate_to(waypoint, yaw, tolerance_m=0.05)
            total_steps += result.steps
            phases.append(f"navigate_{index + 1}")
            if not result.success:
                return ArticulatedTaskReport(
                    "failed",
                    False,
                    total_steps,
                    f"base route failed at waypoint {index + 1}: {result.message}",
                    phases=tuple(phases),
                    arm_joint_excursion_rad=self.arm_joint_excursion_rad,
                )
        return ArticulatedTaskReport(
            "complete",
            True,
            total_steps,
            "articulated base route completed",
            phases=tuple(phases),
            arm_joint_excursion_rad=self.arm_joint_excursion_rad,
        )

    def _loaded_support_height(self, base_position: np.ndarray, object_path: str) -> float:
        """Read the actual supporting surface under the chassis from PhysX."""
        import carb
        import omni.physx

        robot_root = self.config.countermeasure_root.rstrip("/") + "/"
        load_root = object_path.rstrip("/") + "/"
        heights: list[float] = []

        def collect(hit) -> bool:
            path = str(hit.collision)
            normal_z = tuple(hit.normal)[2]
            if (
                normal_z >= 0.95
                and path != object_path
                and not path.startswith((robot_root, load_root))
            ):
                heights.append(float(tuple(hit.position)[2]))
            return True

        ray_origin = base_position + (0.0, 0.0, 0.04)
        omni.physx.get_physx_scene_query_interface().raycast_all(
            carb.Float3(*map(float, ray_origin)), carb.Float3(0, 0, -1), 0.50, collect, True
        )
        if not heights:
            raise ValueError("loaded motion requires a measured supporting floor")
        return max(heights)

    def _grasp_intact(self, object_path: str) -> bool:
        """Do not infer retention from a previous successful closure."""
        if self._grasped_object_path != object_path:
            return False
        joint = self.stage.GetPrimAtPath(self._grasp_joint_path)
        if joint and joint.GetAttribute("physics:jointEnabled").Get() is not False:
            targets = joint.GetRelationship("physics:body1").GetTargets()
            if [str(t) for t in targets] == [object_path]:
                return True
        self._grasped_object_path = None
        return False

    def _navigate_loaded_route(
        self,
        route: Sequence[Sequence[float]],
        placement_yaw_rad: float | None,
    ) -> ArticulatedTaskReport:
        """Certify the live raised load and execute the checked travel spans."""
        from pxr import Usd, UsdGeom

        object_path = self._grasped_object_path
        if object_path is None:
            raise RuntimeError("a loaded route requires an active grasp")
        base_prim = self.stage.GetPrimAtPath(self.config.countermeasure_articulation)
        payload = self.stage.GetPrimAtPath(object_path)

        def pose_state():
            cache = UsdGeom.XformCache()
            base = cache.GetLocalToWorldTransform(base_prim)
            relative = cache.GetLocalToWorldTransform(payload) * base.GetInverse()
            up = base.GetRow3(2)
            return (
                np.asarray(base.ExtractTranslation()),
                float(up[2]),
                np.asarray(relative),
            )

        origin, _, held_transform = pose_state()
        load_bound = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]
        ).ComputeUntransformedBound(payload).ComputeAlignedRange()
        load_radius = float(np.linalg.norm(np.maximum(
            np.abs(np.asarray(load_bound.GetMin())), np.abs(np.asarray(load_bound.GetMax()))
        )))
        carry_yaw = float(self.base_pose()[2])
        requested_yaw = carry_yaw if placement_yaw_rad is None else placement_yaw_rad
        waypoints = tuple(tuple(point) for point in route)

        def checked_plan(limits, floor_height):
            sweep = capture_loaded_sweep(
                self.stage, self.config.countermeasure_root, object_path,
                origin, floor_height, limits,
            )
            try:
                legs = plan_loaded_legs(
                    sweep, origin[:2], waypoints, carry_yaw, requested_yaw, limits,
                )
            except ValueError as original:
                if not limits.flat_only:
                    raise
                # The observed grasp and load envelope can be wider than the
                # nominal pickup path. Keep the same destination and yaw.
                try:
                    detour = loaded_detour(sweep, origin[:2], waypoints)
                    legs = plan_loaded_legs(
                        sweep, origin[:2], detour, carry_yaw, requested_yaw, limits,
                    )
                except ValueError as error:
                    raise ValueError(f"{original}; {error}") from error
            return sweep, legs

        try:
            if not np.all(np.isfinite(held_transform)) or not math.isfinite(load_radius):
                raise ValueError("loaded motion requires a valid raised payload pose")
            floor_height = self._loaded_support_height(origin, object_path)
            limits = TERRAIN_CARRY
            try:
                sweep, legs = checked_plan(limits, floor_height)
            except ValueError:
                # A smooth corridor can support slower, more precise motion.
                limits = LEVEL_CARRY
                sweep, legs = checked_plan(limits, floor_height)
        except ValueError as error:
            self.stop_base()
            return ArticulatedTaskReport(
                "failed", False, 0, f"{error}; payload retained", object_path, payload_held=True
            )

        completed: list[LoadedLeg] = []
        total_steps = 0
        arm_start = self._arm_positions()
        braking_m = limits.speed_m_s ** 2 / (2 * RIDGEBACK_LINEAR_ACCELERATION_M_S2)
        for leg in legs:
            start = np.asarray(leg.start_xy_m)
            end = np.asarray(leg.target_xy_m)
            direction = end - start
            length_squared = float(direction @ direction)

            def guard(
                pose: np.ndarray,
                start: np.ndarray = start,
                direction: np.ndarray = direction,
                length_squared: float = length_squared,
                fixed_heading: bool = leg.mode in {"hold_heading", "trim_yaw"},
                corridor_yaw: float = carry_yaw if leg.mode == "trim_yaw" else leg.final_yaw_rad,
            ) -> str | None:
                fraction = (
                    np.clip((pose[:2] - start) @ direction / length_squared, 0.0, 1.0)
                    if length_squared > 0.0 else 0.0
                )
                cross_track = float(np.linalg.norm(pose[:2] - (start + fraction * direction)))
                if cross_track > limits.cross_track_m:
                    return f"chassis deviated {cross_track:.3f} m from the checked corridor"
                if fixed_heading and abs(
                    math.remainder(float(pose[2]) - corridor_yaw, math.tau)
                ) > limits.fixed_yaw_rad:
                    return "chassis yaw left the checked fixed-heading corridor"
                if not self._grasp_intact(object_path):
                    return "payload grip lost"
                position, upright, relative = pose_state()
                arm = self._arm_positions()
                if not (
                    np.isfinite(upright) and np.all(np.isfinite(position))
                    and np.all(np.isfinite(relative)) and np.all(np.isfinite(arm))
                ):
                    return "loaded pose measurement became invalid"
                if upright < math.cos(limits.tilt_rad):
                    return "chassis tilt exceeded the checked envelope"
                rise = float(position[2] - origin[2])
                if abs(rise) > limits.height_change_m:
                    return f"chassis elevation changed by {rise:.3f} m"
                shift = np.linalg.norm(relative[3, :3] - held_transform[3, :3])
                swing = np.linalg.norm(relative[:3, :3] - held_transform[:3, :3])
                clearance = min(
                    limits.load_shift_m, limits.horizontal_margin_m - braking_m - cross_track
                )
                if shift + load_radius * swing > clearance:
                    return f"payload left the checked carrying envelope (shift {shift:.3f} m)"
                if 1.25 * np.sum(np.abs(arm - arm_start)) > clearance:
                    return "the arm moved out of the checked carrying posture"
                return None

            self._transition(f"loaded_{leg.mode}")
            self._emit_progress(
                path_m=((start[0], start[1], 0.04), (end[0], end[1], 0.04)),
                carrying_sweep_radius_m=sweep.radius_m,
            )
            if not self.move_base(
                (*leg.target_xy_m, leg.final_yaw_rad),
                tolerance=limits.arrival_tolerance,
                keep_heading=leg.mode != "forward",
                _loaded_guard=guard,
                _loaded_centerline_start=start,
                _loaded_limits=limits,
            ):
                self._transition("failed")
                reason = self.last_base_failure_reason or "motion failed"
                position = tuple(round(float(value), 3) for value in self.last_base_positions)
                held = self._grasp_intact(object_path)
                status = "payload retained" if held else "payload lost"
                return ArticulatedTaskReport(
                    "failed", False, total_steps + self.last_base_motion_steps,
                    f"{leg.mode}: {reason} at {position}, {status}",
                    object_path, tuple(row.mode for row in completed),
                    loaded_legs=tuple(completed), payload_held=held,
                )
            total_steps += self.last_base_motion_steps
            completed.append(leg)
        yaw_error = math.remainder(float(self.base_pose()[2] - requested_yaw), math.tau)
        if abs(yaw_error) > CARRY_PLACEMENT_YAW_TOLERANCE_RAD:
            self.stop_base()
            self._transition("failed")
            return ArticulatedTaskReport(
                "failed", False, total_steps, "placement heading missed, payload retained",
                object_path, tuple(row.mode for row in completed), loaded_legs=tuple(completed),
                payload_held=True,
            )
        return ArticulatedTaskReport(
            "complete", True, total_steps, "checked loaded route completed",
            object_path, tuple(row.mode for row in completed), loaded_legs=tuple(completed),
            payload_held=True,
        )

    def check_reachability(
        self,
        target_position_m: Sequence[float],
        *,
        base_position_m: Sequence[float] | None = None,
    ) -> bool:
        target = np.asarray(target_position_m, dtype=np.float64)
        if base_position_m is None:
            base, _ = _world_pose(self.stage, self.config.panda_base_path)
        else:
            base = np.asarray(base_position_m, dtype=np.float64)
        radial = float(np.linalg.norm(target[:2] - base[:2]))
        vertical = float(target[2] - base[2])
        return radial <= 0.95 and -0.35 <= vertical <= 1.15

    def move_hand(
        self,
        target_position_m: Sequence[float],
        orientation_wxyz: Sequence[float] | None = None,
        *,
        interpolation_steps: int = 75,
        settle_steps: int = 180,
        tolerance_m: float = 0.012,
        callback: FrameCallback | None = None,
        contact_precision: bool = False,
        contact_axis_world: np.ndarray | None = None,
    ) -> HandMotionResult:
        from isaacsim.core.utils.types import ArticulationAction

        target = np.asarray(target_position_m, dtype=np.float64)
        orientation = np.asarray(
            self.downward_orientation_wxyz if orientation_wxyz is None else orientation_wxyz,
            dtype=np.float64,
        )
        self._sync_kinematics_base()
        ik_tolerance_m = tolerance_m / 2.0
        if contact_precision:
            ik_tolerance_m = min(0.002, ik_tolerance_m)

        def solve(goal: np.ndarray):
            return self._solver.compute_inverse_kinematics(
                goal,
                orientation,
                position_tolerance=ik_tolerance_m,
                orientation_tolerance=0.035 if contact_precision else 0.08,
            )

        action, success = solve(target)
        if not success or action.joint_positions is None or action.joint_indices is None:
            actual = self.end_effector_position()
            return HandMotionResult(
                False,
                0,
                tuple(map(float, target)),
                tuple(map(float, actual)),
                float(np.linalg.norm(actual - target)),
            )
        indices = np.asarray(action.joint_indices, dtype=np.int32)
        target_joints = np.asarray(action.joint_positions, dtype=np.float64)
        start = self._positions()[indices]
        interpolation_steps = self._arm_steps(target_joints - start, interpolation_steps)

        def reached(actual: np.ndarray) -> bool:
            error = actual - target
            if contact_axis_world is None:
                return float(np.linalg.norm(error)) <= tolerance_m
            axial_error = float(np.dot(error, contact_axis_world))
            cross_track = error - axial_error * contact_axis_world
            # The load loop handles axial compliance. Keep the surface-plane
            # tracking tolerance and bound depth error to the slider stroke.
            return abs(axial_error) <= PAD_STROKE_M and np.linalg.norm(cross_track) <= tolerance_m

        frame_number = 0
        command = start
        for frame in range(1, interpolation_steps + 1):
            frame_number += 1
            fraction = arm_fraction(frame / interpolation_steps)
            command = start + fraction * (target_joints - start)
            self.controller.apply_action(
                ArticulationAction(joint_positions=command, joint_indices=indices)
            )
            self._step(callback, frame_number)
        actual = self.end_effector_position()
        for settle_tick in range(settle_steps):
            if reached(actual):
                break
            if contact_axis_world is not None and settle_tick % 6 == 0:
                # The chassis can settle under the pad load. Re-solve against
                # its current pose and advance along the surface while keeping
                # the normal coordinate from the load controller's target.
                error = target - actual
                axial = np.dot(error, contact_axis_world) * contact_axis_world
                tangential = error - axial
                correction = tangential * min(1.0, 0.004 / max(np.linalg.norm(tangential), 1e-9))
                corrected_action, solved = solve(actual + axial + correction)
                if (
                    solved
                    and corrected_action.joint_positions is not None
                    and corrected_action.joint_indices is not None
                ):
                    action = corrected_action
            frame_number += 1
            if contact_axis_world is not None:
                command = command + np.clip(action.joint_positions - command, -0.008, 0.008)
                self.controller.apply_action(
                    ArticulationAction(joint_positions=command, joint_indices=indices)
                )
            else:
                self.controller.apply_action(action)
            self._step(callback, frame_number)
            actual = self.end_effector_position()
        error = float(np.linalg.norm(actual - target))
        return HandMotionResult(
            reached(actual),
            frame_number,
            tuple(map(float, target)),
            tuple(map(float, actual)),
            error,
        )

    def hold(self, frames: int, callback: FrameCallback | None = None) -> None:
        for frame in range(1, frames + 1):
            self._step(callback, frame)

    def set_gripper(self, finger_position_m: float, *, steps: int = 45) -> float:
        from isaacsim.core.utils.types import ArticulationAction

        target = np.asarray((finger_position_m, finger_position_m), dtype=np.float64)
        indices = np.asarray(
            [self.indices[name] for name in self.finger_joint_names], dtype=np.int32
        )
        start = self._positions()[indices]
        for frame in range(1, steps + 1):
            fraction = self._smoothstep(frame / steps)
            command = start + fraction * (target - start)
            self.controller.apply_action(
                ArticulationAction(joint_positions=command, joint_indices=indices)
            )
            self._step(None, frame)
        return float(np.sum(self._positions()[indices]))

    def stow_arm(
        self,
        *,
        interpolation_steps: int = 75,
        settle_steps: int = 120,
        tolerance_rad: float = 0.035,
    ) -> ArticulatedTaskReport:
        """Fold the Franka into a repeatable collision-safe travel posture."""

        from isaacsim.core.utils.types import ArticulationAction

        target = np.asarray((0.0, -0.60, 0.0, -2.0, 0.0, 1.50, 0.75))
        indices = np.asarray([self.indices[name] for name in self.arm_joint_names], dtype=np.int32)
        start = self._positions()[indices]
        self._transition("stowing_arm")
        interpolation_steps = self._arm_steps(target - start, interpolation_steps)
        for frame in range(1, interpolation_steps + 1):
            fraction = arm_fraction(frame / interpolation_steps)
            command = start + fraction * (target - start)
            self.controller.apply_action(
                ArticulationAction(joint_positions=command, joint_indices=indices)
            )
            self._step(None, frame)
        steps = interpolation_steps
        for frame in range(1, settle_steps + 1):
            error = float(np.max(np.abs(self._positions()[indices] - target)))
            if error <= tolerance_rad:
                self._transition("arm_stowed")
                return ArticulatedTaskReport(
                    "complete",
                    True,
                    steps,
                    "arm folded into travel posture",
                    phases=("stow_arm",),
                    arm_joint_excursion_rad=self.arm_joint_excursion_rad,
                )
            self.controller.apply_action(
                ArticulationAction(joint_positions=target, joint_indices=indices)
            )
            self._step(None, interpolation_steps + frame)
            steps += 1
        self._transition("failed")
        return ArticulatedTaskReport(
            "failed",
            False,
            steps,
            "arm failed to reach travel posture",
            phases=("stow_arm",),
            arm_joint_excursion_rad=self.arm_joint_excursion_rad,
        )

    def set_decon_tool_visible(self, visible: bool, *, enable_pad: bool = True) -> None:
        from pxr import UsdGeom

        root_path = self.config.decon_tool_path.rsplit("/", 1)[0]
        imageable = UsdGeom.Imageable(self.stage.GetPrimAtPath(root_path))
        if visible:
            imageable.MakeVisible()
        else:
            imageable.MakeInvisible()
        collision = pad_collision(self.stage, self.stage.GetPrimAtPath(self.config.decon_tool_path))
        if collision is not None:
            collision.GetCollisionEnabledAttr().Set(visible and enable_pad)

    def _clean_trace_patch(self, index: int) -> None:
        tool_position, _ = _world_pose(self.stage, self.config.decon_tool_path)
        _cube(
            self.stage,
            f"/World/DeconCleanTrace/Patch{index:02d}",
            translate=(tool_position[0], tool_position[1], 0.655),
            half_scale=(0.09, 0.065, 0.002),
            color=(0.10, 0.72, 0.58),
            collision=False,
        )

    def execute_decontamination(
        self,
        decontaminator: Any,
        hand_waypoints_m: Sequence[Sequence[float]],
        *,
        dwell_frames: int = 32,
        orientation_wxyz: Sequence[float] | None = None,
        approach_offset_m: Sequence[float] = (0.0, 0.0, 0.16),
        retreat_offset_m: Sequence[float] = (0.0, 0.0, 0.18),
        author_trace_patches: bool = True,
        approach_tolerance_m: float = 0.025,
        waypoint_tolerance_m: float = 0.025,
        required_coverage_fraction: float = 0.0,
        max_waypoint_speed_m_s: float | None = None,
        loaded_traverse_m_s: float = 0.10,
    ) -> DecontaminationMotionReport:
        if not hand_waypoints_m:
            raise ValueError("at least one decontamination waypoint is required")
        load_sensed = getattr(decontaminator, "pad_contact", None) is not None
        if getattr(decontaminator, "treatment_method", None) == "dry_contact" and not load_sensed:
            raise RuntimeError("articulated dry treatment requires a load-sensed pad collider")
        planned_path = tuple(tuple(map(float, waypoint[:3])) for waypoint in hand_waypoints_m)
        self._emit_progress(
            phase="approaching",
            progress=0.0,
            coverage_fraction=0.0,
            path_m=planned_path,
            target_m=planned_path[0],
        )
        self.set_decon_tool_visible(True, enable_pad=load_sensed)
        activity_before = float(np.sum(decontaminator.activity_bq))
        first = np.asarray(hand_waypoints_m[0], dtype=np.float64)
        approach = first + np.asarray(approach_offset_m, dtype=np.float64)
        approach_result = self.move_hand(
            approach,
            orientation_wxyz,
            tolerance_m=approach_tolerance_m,
            contact_precision=load_sensed,
        )
        if not approach_result.success:
            return DecontaminationMotionReport(
                False,
                0,
                0,
                0.0,
                activity_before,
                activity_before,
                0.0,
                (),
                0.0,
                (approach_result.position_error_m,),
                0.0,
                failure_reason="the tool could not reach the approach pose",
            )
        if not load_sensed:
            self._transition("contact_confirmed")
        self._transition("decontaminating")
        accepted = 0
        rejected = 0
        removed = 0.0
        triangles: set[int] = set()
        dwell_qualified: set[int] = set()
        dwell_pending: set[int] = set()
        errors: list[float] = []
        simulation_step = 0
        tool_positions: list[np.ndarray] = []
        activity_balance_error_bq = 0.0
        last_force_n = 0.0
        last_total_force_n = 0.0
        peak_force_n = 0.0
        loaded_force_sum_n = 0.0
        loaded_ticks = 0
        compression_m = 0.0
        peak_compression_m = 0.0
        relief_enabled = False
        relief_moves = 0
        reengagements = 0
        slider_index = self.dof_names.index(PAD_JOINT_NAME) if load_sensed else None

        def treatment_tick(dt_s: float, _: int) -> None:
            nonlocal accepted, activity_balance_error_bq, rejected, removed, simulation_step
            nonlocal last_force_n, last_total_force_n, peak_force_n
            nonlocal loaded_force_sum_n, loaded_ticks
            nonlocal compression_m, peak_compression_m
            simulation_step += 1
            result = decontaminator.tick(dt_s, simulation_step)
            accepted += result.accepted_contacts
            rejected += result.rejected_contacts
            removed += result.removed_activity_bq
            triangles.update(result.treated_triangle_indices)
            dwell_qualified.update(result.dwell_qualified_triangle_indices)
            dwell_pending.update(result.dwell_pending_triangle_indices)
            dwell_pending.difference_update(dwell_qualified)
            activity_balance_error_bq = result.activity_balance_error_bq
            position, _ = _world_pose(self.stage, self.config.decon_tool_path)
            tool_positions.append(position)
            if load_sensed:
                last_force_n = result.pad_normal_force_n
                last_total_force_n = result.pad_total_force_n
                peak_force_n = max(peak_force_n, last_total_force_n)
                compression_m = -float(self._positions()[slider_index])
                peak_compression_m = max(peak_compression_m, compression_m)
                if result.pad_overloaded:
                    raise _PadOverload(f"pad overload at {result.pad_total_force_n:.1f} N")
                if result.accepted_contacts:
                    if loaded_ticks == 0:
                        self.trace.append("contact_confirmed")
                    loaded_ticks += 1
                    loaded_force_sum_n += last_force_n
                if simulation_step % 6 == 0:
                    self._emit_progress(pad_normal_force_n=last_force_n)
                if relief_enabled and (
                    compression_m >= PAD_RELIEF_COMPRESSION_M
                    or result.pad_total_force_n >= PAD_RELIEF_FORCE_N
                ):
                    raise _PadNeedsRelief

        if not math.isfinite(loaded_traverse_m_s) or loaded_traverse_m_s <= 0.0:
            raise ValueError("loaded_traverse_m_s must be positive and finite")
        if max_waypoint_speed_m_s is not None and max_waypoint_speed_m_s <= 0.0:
            raise ValueError("max_waypoint_speed_m_s must be positive")
        press_direction = -np.asarray(approach_offset_m, dtype=np.float64)
        if load_sensed:
            press_direction /= np.linalg.norm(press_direction)
        normal_adjustment_m = 0.0

        def track_wipe(
            position: np.ndarray, speed_limit: float | None, dwell: int
        ) -> HandMotionResult:
            nonlocal normal_adjustment_m, relief_enabled, relief_moves
            for _ in range(3):
                target = position + normal_adjustment_m * press_direction
                steps = 24 if load_sensed else 75
                if speed_limit is not None:
                    distance = float(np.linalg.norm(target - self.end_effector_position()))
                    steps = _wipe_steps(
                        distance, speed_limit, loaded_traverse_m_s if load_sensed else None
                    )
                try:
                    relief_enabled = load_sensed
                    motion = self.move_hand(
                        target,
                        orientation_wxyz,
                        interpolation_steps=steps,
                        tolerance_m=waypoint_tolerance_m,
                        callback=treatment_tick,
                        contact_precision=load_sensed,
                        contact_axis_world=press_direction if load_sensed else None,
                    )
                    if motion.success and dwell:
                        self.hold(dwell, treatment_tick)
                    return motion
                except _PadNeedsRelief:
                    relief_enabled = False
                    relief_moves += 1
                    backoff_m = float(np.clip(compression_m - 0.007, 0.006, 0.012))
                    normal_adjustment_m = max(-0.025, normal_adjustment_m - backoff_m)
                    withdrawn = self.end_effector_position() - (backoff_m + 0.030) * press_direction
                    released = self.move_hand(
                        withdrawn, orientation_wxyz, interpolation_steps=60,
                        tolerance_m=0.015, callback=treatment_tick, contact_precision=True,
                    )
                    if not released.success:
                        raise _PadOverload(
                            "the arm did not reach its pressure-relief pose"
                        ) from None
                    if last_total_force_n >= PAD_MIN_FORCE_N or compression_m >= 0.010:
                        break
                    speed_limit = min(speed_limit or 0.15, PAD_CONTACT_APPROACH_SPEED_M_S)
                finally:
                    relief_enabled = False
            raise _PadOverload("the tool could not relieve pad load within the scan stroke")

        failure_reason = None
        previous = approach
        try:
            for index, waypoint in enumerate(planned_path):
                contact_before = accepted
                target = np.asarray(waypoint, dtype=np.float64)
                # Bound joint interpolation curvature along each Cartesian wipe.
                segments = 1
                speed_limit = max_waypoint_speed_m_s
                if load_sensed and index > 0:
                    distance_m = float(np.linalg.norm(target - previous))
                    segments = max(1, math.ceil(distance_m / PAD_SCAN_SEGMENT_M))
                if load_sensed:
                    speed_limit = speed_limit or 0.15
                    if index == 0:
                        speed_limit = min(speed_limit, PAD_CONTACT_APPROACH_SPEED_M_S)
                for segment in range(1, segments + 1):
                    position = previous + (segment / segments) * (target - previous)
                    if load_sensed:
                        # A weak, confirmed target contact can guide the arm
                        # even if it cannot yet count as a treatment tick.
                        # Check the actual surface before pressing with no load.
                        reacquire = (
                            loaded_ticks > 0 and last_total_force_n <= 0
                            and compression_m <= 0.001 and normal_adjustment_m >= 0
                            and decontaminator.pad_target_in_reach()
                        )
                        previous_depth = normal_adjustment_m
                        normal_adjustment_m = pad_depth_offset_m(
                            previous_depth, last_force_n, last_total_force_n, compression_m,
                            target_in_reach=reacquire,
                        )
                        if (
                            last_force_n < PAD_MIN_FORCE_N
                            and normal_adjustment_m > max(0.0, previous_depth)
                        ):
                            reengagements += 1
                    dwell = dwell_frames if segment == segments else 0
                    motion = track_wipe(position, speed_limit, dwell)
                    if not motion.success:
                        failure_reason = f"the tool could not reach scan waypoint {index + 1}"
                        break
                errors.append(motion.position_error_m)
                if failure_reason is not None:
                    break
                previous = target
                if author_trace_patches and accepted > contact_before:
                    self._clean_trace_patch(index)
                self._emit_progress(
                    phase="decontaminating",
                    progress=float((index + 1) / len(hand_waypoints_m)),
                    coverage_fraction=len(triangles) / max(len(decontaminator.triangle_indices), 1),
                    accepted_contacts=accepted,
                    target_m=planned_path[index],
                )
        except _PadOverload as error:
            failure_reason = str(error)
        self._transition("retreating")
        retreat = self.end_effector_position() + np.asarray(retreat_offset_m, dtype=np.float64)
        retreat_succeeded = self.move_hand(retreat, orientation_wxyz).success
        if load_sensed and not retreat_succeeded:
            # Re-seed IK at shorter steps along the planned clearance direction.
            clearance_start = self.end_effector_position()
            clearance = retreat - clearance_start
            subdivisions = max(2, math.ceil(np.linalg.norm(clearance) / 0.035))
            retreat_succeeded = all(
                self.move_hand(
                    clearance_start + clearance * (index / subdivisions), orientation_wxyz,
                ).success
                for index in range(1, subdivisions + 1)
            )
        decontaminator.flush()
        path_length = 0.0
        for first_position, second_position in zip(
            tool_positions, tool_positions[1:], strict=False
        ):
            path_length += float(np.linalg.norm(second_position - first_position))
        activity_after = float(np.sum(decontaminator.activity_bq))
        removed_fraction = (
            max(0.0, (activity_before - activity_after) / activity_before)
            if activity_before > 0.0
            else 0.0
        )
        coverage_fraction = len(triangles) / max(len(decontaminator.triangle_indices), 1)
        if failure_reason is None and not retreat_succeeded:
            failure_reason = "the tool could not withdraw from the surface"
        if failure_reason is None and coverage_fraction < required_coverage_fraction:
            failure_reason = (
                f"loaded sweep covered {coverage_fraction:.1%} of active triangles, "
                f"below the required {required_coverage_fraction:.1%}"
            )
        return DecontaminationMotionReport(
            failure_reason is None
            and accepted > 0
            and removed > 0.0
            and activity_after < activity_before
            and coverage_fraction >= required_coverage_fraction,
            accepted,
            rejected,
            removed,
            activity_before,
            activity_after,
            removed_fraction,
            tuple(sorted(triangles)),
            coverage_fraction,
            tuple(errors),
            path_length,
            tuple(sorted(dwell_qualified)),
            tuple(sorted(dwell_pending)),
            decontaminator.minimum_tool_dwell_s,
            activity_balance_error_bq,
            peak_force_n if load_sensed else None,
            loaded_force_sum_n / loaded_ticks if loaded_ticks else None,
            loaded_ticks,
            retreat_succeeded,
            failure_reason,
            peak_compression_m if load_sensed else None,
            relief_moves,
            reengagements,
        )

    def execute_surface_decontamination(
        self,
        decontaminator: Any,
        duration_s: float,
        *,
        raster_bounds_world_m: Sequence[Sequence[float]] | None = None,
        reverse_raster: bool = False,
    ) -> DecontaminationMotionReport:
        """Raster a reachable surface with Lula IK and live contact feedback."""

        from pxr import Gf, Usd, UsdGeom

        if getattr(self, "_grasped_object_path", None) is not None:
            raise RuntimeError("place the held payload before starting decontamination")
        surface = self.stage.GetPrimAtPath(decontaminator.surface_path)
        if raster_bounds_world_m is None:
            bounds = (
                UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
                .ComputeWorldBound(surface)
                .ComputeAlignedRange()
            )
            lower, upper = np.asarray((bounds.GetMin(), bounds.GetMax()), dtype=np.float64)
        else:
            bounds_m = np.asarray(raster_bounds_world_m, dtype=np.float64)
            if bounds_m.shape != (2, 3) or np.any(bounds_m[0] > bounds_m[1]):
                raise ValueError("a supplied raster requires ordered world-space bounds")
            lower, upper = bounds_m
        if not np.all(np.isfinite((lower, upper))):
            raise RuntimeError("decontamination raster has invalid world bounds")
        orientation_name = str(
            surface.GetAttribute("rad:decon:surfaceOrientation").Get() or "horizontal"
        )
        orientation_wxyz: tuple[float, float, float, float] | None = None
        approach_offset = (0.0, 0.0, 0.16)
        retreat_offset = (0.0, 0.0, 0.18)
        author_trace_patches = True
        approach_tolerance_m = 0.025
        waypoint_tolerance_m = 0.025
        required_coverage_fraction = 0.0
        max_waypoint_speed_m_s: float | None = None
        hand_clearance_m = 0.139
        load_sensed = getattr(decontaminator, "pad_contact", None) is not None
        if load_sensed:
            hand = self.stage.GetPrimAtPath(self.config.panda_hand_path)
            transform = UsdGeom.XformCache().GetLocalToWorldTransform(hand)
            face = np.asarray(transform.Transform(Gf.Vec3d(0.0, 0.0, PAD_FACE_OFFSET_M)))
            axis = np.asarray(transform.TransformDir(Gf.Vec3d(0.0, 0.0, 1.0)), dtype=np.float64)
            reach = float(np.dot(face - self.end_effector_position(), axis / np.linalg.norm(axis)))
            hand_clearance_m = reach - PAD_NOMINAL_COMPRESSION_M
        if orientation_name == "vertical_x":
            # Rotate the tool's local +Z treatment axis toward world +X so the
            # pad presses against the far room's east wall.
            half_sqrt = math.sqrt(0.5)
            orientation_wxyz = (half_sqrt, 0.0, half_sqrt, 0.0)
            hand_x = float(lower[0] - hand_clearance_m)
            # Match the six-lane boustrophedon scan in the August 6 high-wall
            # reference.  Continuous motion between endpoints treats the real
            # irregular collision faces; it does not raster a hidden rectangle.
            footprint = np.asarray(
                decontaminator.config.footprint_points_local_m,
                dtype=np.float64,
            )
            # With the tool rotated toward +X, local Y spans wall Y and local
            # X spans wall Z.  Keep the pad center one projected half-extent
            # inside the surface: the physical pad still covers the boundary,
            # while Lula is not asked to reach an unnecessarily extreme
            # center pose at the final high-wall corner.
            y_margin = min(
                float(np.max(np.abs(footprint[:, 1]))),
                max(0.0, (upper[1] - lower[1]) * 0.25),
            )
            z_margin = min(
                float(np.max(np.abs(footprint[:, 0]))),
                max(0.0, (upper[2] - lower[2]) * 0.25),
            )
            y_limits = (float(lower[1] + y_margin), float(upper[1] - y_margin))
            z_rows = np.linspace(lower[2] + z_margin, upper[2] - z_margin, 6)
            if raster_bounds_world_m is not None:
                # Work the upper, more extended poses while the chassis is freshly docked.
                z_rows = z_rows[::-1]
            waypoints = tuple(
                (hand_x, y_position, float(z_position))
                for row, z_position in enumerate(z_rows)
                for y_position in (y_limits if row % 2 == 0 else y_limits[::-1])
            )
            approach_offset = (-0.08, 0.0, 0.0)
            retreat_offset = (-0.12, 0.0, 0.0)
            author_trace_patches = False
            approach_tolerance_m = 0.055
            waypoint_tolerance_m = 0.018 if load_sensed else 0.055
            required_coverage_fraction = 0.35
            max_waypoint_speed_m_s = 0.20
        else:
            margin = np.minimum((upper - lower) * 0.18, np.asarray((0.07, 0.07, 0.0)))
            x_values = np.linspace(lower[0] + margin[0], upper[0] - margin[0], 3)
            y_values = (lower[1] + margin[1], upper[1] - margin[1])
            hand_z = float(upper[2] + hand_clearance_m)
            waypoints = tuple(
                (float(x), float(y), hand_z)
                for row, y in enumerate(y_values)
                for x in (x_values if row % 2 == 0 else x_values[::-1])
            )
        if reverse_raster:
            # Re-engage at the end just cleared. Contact timing, force and
            # withdrawal checks are identical in both traversal directions.
            waypoints = waypoints[::-1]
        dwell_frames = max(6, int(round(max(duration_s, 0.1) * 60.0 / len(waypoints))))
        self._transition("approaching")
        self._emit_progress(
            phase="approaching",
            progress=0.0,
            path_m=tuple(tuple(map(float, waypoint)) for waypoint in waypoints),
            target_m=tuple(map(float, waypoints[0])),
        )
        report = self.execute_decontamination(
            decontaminator,
            waypoints,
            dwell_frames=dwell_frames,
            orientation_wxyz=orientation_wxyz,
            approach_offset_m=approach_offset,
            retreat_offset_m=retreat_offset,
            author_trace_patches=author_trace_patches,
            approach_tolerance_m=approach_tolerance_m,
            waypoint_tolerance_m=waypoint_tolerance_m,
            required_coverage_fraction=required_coverage_fraction,
            max_waypoint_speed_m_s=max_waypoint_speed_m_s,
        )
        self._transition("complete" if report.success else "failed")
        return report

    @staticmethod
    def _grasp_frame_name(target: Any) -> str:
        attribute = target.GetAttribute("rad:manipulation:graspFrame")
        return str(attribute.Get() or "") if attribute else ""

    def _close_on_key(self, object_path):
        handle = next((p for p in self.stage.GetPrimAtPath(object_path).GetChildren()
                       if p.GetName() in ("Handle","ManipulatorHandle")), None)
        if not handle or not handle.GetAttribute("physics:collisionEnabled").Get():
            raise RuntimeError("missing collision-enabled service key")
        frame = self._grasp_frame_name(self.stage.GetPrimAtPath(object_path))
        key, _ = _world_pose(self.stage, object_path + "/" + frame)
        miss = float(np.linalg.norm(self.end_effector_position() - key))
        self.last_grip = dict(path=object_path, initial_miss_m=miss)
        # Stop before closing: a side-loaded jaw can push the loose panel
        # under the wrist and produce two contacts only after moving it.
        if not math.isfinite(miss) or miss > .004:
            raise RuntimeError(f"key outside 4 mm capture tolerance ({miss:.5f} m)")
        self._key_contact = KeyContact(self.config.panda_hand_path, str(handle.GetPath()))
        width = float(
            handle.GetAttribute("size").Get() * handle.GetAttribute("xformOp:scale").Get()[1]
        )
        self.set_gripper(width / 2 - 0.001)
        for _ in range(8):
            self._step(None, 1)
            self._key_contact.read()
        aperture = float(
            sum(self._positions()[self.indices[name]] for name in self.finger_joint_names)
        )
        self.last_grip = dict(
            initial_miss_m=miss,
            width_m=width,
            aperture_m=aperture,
            contact_n=list(self._key_contact.samples),
            path=object_path,
        )
        return aperture

    def _settled(self, path, *, floor_ids=(), steps=90, upright=True):
        actor = path_id(path)
        positions, orientations, contacts = [], [], []
        for i in range(steps):
            self._step(None, i)
            if i >= steps - 13:
                xyz, q = _world_pose(self.stage, path)
                positions.append(xyz)
                orientations.append(q)
                contacts.append(supported_by(actor, floor_ids))
        ok = quiet_and_upright(positions, orientations, contacts, upright=upright)
        self.last_settlement = dict(supported_steps=sum(contacts), stable=ok, path=path)
        return ok

    def _attach_object(self, object_path: str) -> float:
        """Latch a verified hand/object contact after visible finger closure."""

        from pxr import Gf, Sdf, UsdGeom, UsdPhysics

        target = self.stage.GetPrimAtPath(object_path)
        if not target or not target.IsValid():
            raise RuntimeError(f"grasp target does not exist: {object_path}")
        movable = target.GetAttribute("rad:manipulation:movable")
        if not movable or not bool(movable.Get()):
            raise RuntimeError(f"grasp target is not movable: {object_path}")
        payload = target.GetAttribute("rad:manipulation:payloadKg")
        if payload and float(payload.Get() or 0.0) > 3.0:
            raise RuntimeError(f"grasp target exceeds the Franka payload: {payload.Get()} kg")
        frame_name = self._grasp_frame_name(target)
        if not frame_name:
            raise RuntimeError(f"grasp target has no grasp frame: {object_path}")
        grasp_path = f"{object_path.rstrip('/')}/{frame_name}"
        grasp_prim = self.stage.GetPrimAtPath(grasp_path)
        if not grasp_prim or not grasp_prim.IsValid():
            raise RuntimeError(f"grasp frame does not exist: {grasp_path}")
        hand_position = self.end_effector_position()
        grasp_position, _ = _world_pose(self.stage, grasp_path)
        distance = float(np.linalg.norm(hand_position - grasp_position))
        grip = self.last_grip
        if (
            grip.get("path") != object_path
            or self._key_contact is None
            or not engagement(grip["aperture_m"], grip["width_m"], distance, grip["contact_n"])
        ):
            raise RuntimeError("service key missed or insufficient bilateral contact")
        self._key_contact = None

        hand = self.stage.GetPrimAtPath(self.config.panda_hand_path)
        cache = UsdGeom.XformCache()
        hand_world = cache.GetLocalToWorldTransform(hand)
        target_world = cache.GetLocalToWorldTransform(target)
        grasp_world = cache.GetLocalToWorldTransform(grasp_prim)
        anchor_world = grasp_world.Transform(Gf.Vec3d())
        hand_anchor = hand_world.GetInverse().Transform(anchor_world)
        target_anchor = target_world.GetInverse().Transform(anchor_world)
        local_rotation = hand_world.ExtractRotationQuat().GetInverse() * (
            target_world.ExtractRotationQuat()
        )
        imaginary = local_rotation.GetImaginary()
        if self.stage.GetPrimAtPath(self._grasp_joint_path).IsValid():
            self.stage.RemovePrim(self._grasp_joint_path)
        joint = UsdPhysics.FixedJoint.Define(self.stage, self._grasp_joint_path)
        joint.CreateBody0Rel().SetTargets([Sdf.Path(self.config.panda_hand_path)])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(object_path)])
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*hand_anchor))
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(*target_anchor))
        joint.CreateLocalRot0Attr().Set(
            Gf.Quatf(float(local_rotation.GetReal()), Gf.Vec3f(*map(float, imaginary)))
        )
        joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0))

        self._grasped_object_path = object_path
        self._step(None, 1)
        return distance

    def _release_object(self) -> None:
        if self._grasped_object_path is None:
            raise RuntimeError("no object is grasped")
        self.stage.RemovePrim(self._grasp_joint_path)
        self._grasped_object_path = None
        self._step(None, 1)

    def execute_pick_and_place(
        self,
        object_path: str,
        pickup_base_position_m: Sequence[float],
        placement_base_position_m: Sequence[float],
        pickup_tool_position_m: Sequence[float] | None = None,
        placement_tool_position_m: Sequence[float] | None = None,
        tool_orientation_xyzw: Sequence[float] | None = None,
        before_release: Callable[[], None] | None = None,
        after_release: Callable[[], None] | None = None,
        pickup_base_yaw_rad: float | None = None,
        placement_base_yaw_rad: float | None = None,
        pickup_base_route_m: Sequence[Sequence[float]] | None = None,
        placement_base_route_m: Sequence[Sequence[float]] | None = None,
        target_root_position_m: Sequence[float] | None = None,
        placement_settle_tolerance_m: float = 0.15,
    ) -> ArticulatedTaskReport:
        """Execute a complete base/arm/finger pick-and-place with pose audit."""

        del pickup_tool_position_m, placement_tool_position_m, tool_orientation_xyzw
        if self._grasped_object_path is not None:
            return ArticulatedTaskReport(
                "failed", False, 0, "a payload is already held",
                self._grasped_object_path, payload_held=True,
            )
        self.set_decon_tool_visible(False)
        phases: list[str] = []
        total_steps = 0
        object_position_before_drive, _ = _world_pose(self.stage, object_path)

        stow = self.stow_arm()
        total_steps += stow.steps
        phases.extend(stow.phases)
        if not stow.success:
            return ArticulatedTaskReport(
                "failed",
                False,
                total_steps,
                stow.message,
                object_path,
                tuple(phases),
                arm_joint_excursion_rad=self.arm_joint_excursion_rad,
            )

        pickup_route = (
            (pickup_base_position_m,)
            if pickup_base_route_m is None or not tuple(pickup_base_route_m)
            else tuple(pickup_base_route_m)
        )
        pickup = self.navigate_route(pickup_route, pickup_base_yaw_rad)
        total_steps += pickup.steps
        phases.extend(pickup.phases)
        if not pickup.success:
            return ArticulatedTaskReport(
                "failed",
                False,
                total_steps,
                "pickup base motion failed",
                object_path,
                tuple(phases),
                arm_joint_excursion_rad=self.arm_joint_excursion_rad,
            )

        target = self.stage.GetPrimAtPath(object_path)
        frame_name = self._grasp_frame_name(target)
        grasp_path = f"{object_path.rstrip('/')}/{frame_name}"
        object_initial, _ = _world_pose(self.stage, object_path)
        target_displacement = float(np.linalg.norm(object_initial - object_position_before_drive))
        if target_displacement > 0.05:
            return ArticulatedTaskReport(
                "failed",
                False,
                total_steps,
                f"pickup object moved {target_displacement:.3f} m during base approach",
                object_path,
                tuple(phases),
                arm_joint_excursion_rad=self.arm_joint_excursion_rad,
            )
        grasp_position, _ = _world_pose(self.stage, grasp_path)
        grasp_offset = _authored_child_offset_world(self.stage, object_path, grasp_path)
        open_aperture = self.set_gripper(0.035)
        phases.append("open_gripper")
        approach = self._handle_clearance(grasp_position, 0.14)
        pickup_goals = [("approach", point) for point in approach]
        for phase, target_position in (*pickup_goals, ("grasp_pose", grasp_position)):
            self._transition(phase)
            motion = self.move_hand(target_position)
            total_steps += motion.steps
            phases.append(phase)
            if not motion.success:
                return ArticulatedTaskReport(
                    "failed",
                    False,
                    total_steps,
                    (
                        f"{phase} IK motion failed: target={motion.target_position_m}, "
                        f"actual={motion.final_position_m}, "
                        f"error={motion.position_error_m:.4f} m"
                    ),
                    object_path,
                    tuple(phases),
                    finger_aperture_open_m=open_aperture,
                    arm_joint_excursion_rad=self.arm_joint_excursion_rad,
                )
        # Recompute the open-jaw alignment against the settled mobile base.
        # Correct the measured tip error, without moving the key or changing
        # the acceptance thresholds. Do not chase a displaced load.
        goal, _ = _world_pose(self.stage, grasp_path)
        goal = goal.copy()
        for _ in range(3):
            key, _ = _world_pose(self.stage, grasp_path)
            delta = key - self.end_effector_position()
            if np.linalg.norm(delta) <= .004 or np.linalg.norm(delta) > .015:
                break
            phases.append("align_key")
            goal += delta * min(.7,.004/np.linalg.norm(delta))
            fine = self.move_hand(goal, interpolation_steps=30, settle_steps=36,
                                  tolerance_m=.003, contact_precision=True)
            total_steps += fine.steps
            if not fine.steps:
                break
            self.hold(12)
            total_steps += 12
        self._transition("grasping")
        try:
            closed_aperture = self._close_on_key(object_path)
            phases.append("close_gripper")
            grasp_distance = self._attach_object(object_path)
        except RuntimeError as error:
            self.set_gripper(0.035)
            self._transition("failed")
            return ArticulatedTaskReport(
                "failed", False, total_steps, str(error), object_path, tuple(phases),
                finger_aperture_open_m=open_aperture,
                finger_aperture_closed_m=self.last_grip.get("aperture_m", 0.0),
                arm_joint_excursion_rad=self.arm_joint_excursion_rad,
            )
        phases.append("attach_at_hand")
        pickup_base = np.asarray(pickup_base_position_m, dtype=np.float64)
        retract_xy = pickup_base[:2] - grasp_position[:2]
        retract_norm = float(np.linalg.norm(retract_xy))
        if retract_norm <= 1.0e-9:
            self._release_object()
            return ArticulatedTaskReport(
                "failed",
                False,
                total_steps,
                "pickup base and grasp frame have no horizontal separation",
                object_path,
                tuple(phases),
                grasp_distance,
                finger_aperture_open_m=open_aperture,
                finger_aperture_closed_m=closed_aperture,
                arm_joint_excursion_rad=self.arm_joint_excursion_rad,
            )
        retract_world = np.asarray(
            (
                0.14 * retract_xy[0] / retract_norm,
                0.14 * retract_xy[1] / retract_norm,
                0.22,
            )
        )
        lift_targets = (
            ("lift_clearance", grasp_position + np.asarray((0.0, 0.0, 0.08))),
            # Retract toward the actual pickup base while raising the load.
            # The sign changes for opposite-side grasps; a fixed world-X
            # offset would extend the loaded arm farther at yaw pi.
            ("lift_transport", grasp_position + retract_world),
        )
        for lift_phase, lift_target in lift_targets:
            lift = self.move_hand(lift_target, tolerance_m=0.025)
            total_steps += lift.steps
            phases.append(lift_phase)
            if not lift.success:
                return ArticulatedTaskReport(
                    "failed",
                    False,
                    total_steps,
                    f"loaded {lift_phase} IK motion failed",
                    object_path,
                    tuple(phases),
                    grasp_distance,
                    finger_aperture_open_m=open_aperture,
                    finger_aperture_closed_m=closed_aperture,
                    arm_joint_excursion_rad=self.arm_joint_excursion_rad,
                    payload_held=True,
                )

        placement_route = (
            (placement_base_position_m,)
            if placement_base_route_m is None or not tuple(placement_base_route_m)
            else tuple(placement_base_route_m)
        )
        carried = self._navigate_loaded_route(placement_route, placement_base_yaw_rad)
        total_steps += carried.steps
        phases.extend(f"carry_{phase}" for phase in carried.phases)
        if not carried.success:
            return ArticulatedTaskReport(
                "failed",
                False,
                total_steps,
                carried.message,
                object_path,
                tuple(phases),
                grasp_distance,
                finger_aperture_open_m=open_aperture,
                finger_aperture_closed_m=closed_aperture,
                arm_joint_excursion_rad=self.arm_joint_excursion_rad,
                loaded_legs=carried.loaded_legs,
                payload_held=carried.payload_held,
            )
        if target_root_position_m is None:
            destination_root = np.asarray(placement_base_position_m, dtype=np.float64).copy()
            destination_root[:2] += (
                object_initial[:2] - np.asarray(pickup_base_position_m, dtype=np.float64)[:2]
            )
            destination_root[2] = object_initial[2]
        else:
            destination_root = np.asarray(target_root_position_m, dtype=np.float64)
        # move_hand() commands a fixed world-space tool orientation. Turning
        # the mobile base only changes the side from which the arm approaches;
        # the attached object returns to its original world orientation during
        # the placement IK motion, so its grasp offset must not follow base yaw.
        destination_grasp = destination_root + grasp_offset
        retreat = self._handle_clearance(destination_grasp, 0.16)
        preplace = retreat[0]
        placement_targets = (
            (preplace, 0.025),
            (destination_grasp + np.asarray((0.0, 0.0, 0.08)), 0.025),
            # Finish 5 mm above the authored support plane.  The former
            # 40 mm release height made a correctly routed tall panel free-
            # fall onto one edge and topple during the settle audit.
            (destination_grasp + np.asarray((0.0, 0.0, 0.005)), 0.012),
        )
        for index, (target_position, tolerance_m) in enumerate(placement_targets, start=1):
            self._transition(f"place_{index}")
            motion = self.move_hand(target_position, tolerance_m=tolerance_m)
            total_steps += motion.steps
            phases.append(f"place_{index}")
            if not motion.success:
                return ArticulatedTaskReport(
                    "failed",
                    False,
                    total_steps,
                    (
                        "loaded placement IK motion failed: "
                        f"target={motion.target_position_m}, "
                        f"actual={motion.final_position_m}, "
                        f"error={motion.position_error_m:.4f} m"
                    ),
                    object_path,
                    tuple(phases),
                    grasp_distance,
                    finger_aperture_open_m=open_aperture,
                    finger_aperture_closed_m=closed_aperture,
                    arm_joint_excursion_rad=self.arm_joint_excursion_rad,
                    loaded_legs=carried.loaded_legs,
                    payload_held=True,
                )
        if before_release is not None:
            before_release()
        # Let the closed-loop arm and attached payload come fully to rest at
        # the low release pose before opening the fingers.
        self.hold(30)
        phases.append("stabilize_before_release")
        if not self._grasp_intact(object_path):
            self._transition("failed")
            return ArticulatedTaskReport(
                "failed", False, total_steps, "payload lost before release",
                object_path, tuple(phases), loaded_legs=carried.loaded_legs,
            )
        release_position, release_orientation = _world_pose(self.stage, object_path)
        self._transition("releasing")
        self._release_object()
        self.set_gripper(0.035)
        phases.extend(("open_gripper", "release", "retract_after_release", "settle"))
        clearance = self.move_hand(retreat[1]) if len(retreat) == 2 else None
        withdrawal = (
            self.move_hand(preplace) if clearance is None or clearance.success else clearance
        )
        total_steps += withdrawal.steps
        if clearance is not None and clearance.success:
            total_steps += clearance.steps
        settled = self._settled(object_path)
        if after_release is not None:
            after_release()
        final_position, final_orientation = _world_pose(self.stage, object_path)
        placement_error = float(np.linalg.norm(final_position - destination_root))
        success = settled and placement_error <= placement_settle_tolerance_m and withdrawal.success
        state = "complete" if success else "failed"
        self._transition(state)
        return ArticulatedTaskReport(
            state,
            success,
            total_steps,
            "articulated pick-and-place completed"
            if success
            else "arm failed to withdraw after releasing the payload"
            if not withdrawal.success
            else "payload unsupported, tilted or still moving" if not settled
            else (
                "object did not settle at the commanded pose: "
                f"error={placement_error:.4f} m, "
                f"tolerance={placement_settle_tolerance_m:.4f} m"
            ),
            object_path,
            tuple(phases),
            grasp_distance,
            placement_error,
            open_aperture,
            closed_aperture,
            self.arm_joint_excursion_rad,
            tuple(map(float, destination_root)),
            tuple(map(float, release_position)),
            tuple(map(float, final_position)),
            tuple(map(float, release_orientation)),
            tuple(map(float, final_orientation)),
            loaded_legs=carried.loaded_legs,
        )

    def remove_to_disposal_zone(
        self,
        object_path: str,
        disposal_zone_path: str,
    ) -> ArticulatedTaskReport:
        """Apply explicit radiological disposition after physical delivery."""

        target = self.stage.GetPrimAtPath(object_path)
        zone = self.stage.GetPrimAtPath(disposal_zone_path)
        try:
            disposition = disposal_configuration(self.stage, disposal_zone_path)
        except ValueError as error:
            return ArticulatedTaskReport("failed", False, 0, str(error), object_path)
        def contained():
            return contains_released_payload(
                self.stage, target, zone, held=self._grasped_object_path == object_path
            )

        if not contained() or not self._settled(object_path, steps=18) or not contained():
            return ArticulatedTaskReport(
                "failed",
                False,
                0,
                "payload must be released, supported and settled inside the disposal zone",
                object_path,
            )
        try:
            state_change = apply_disposal_state(self.stage, target, disposition)
        except ValueError as error:
            return ArticulatedTaskReport("failed", False, 0, str(error), object_path)
        self._transition("secured_in_disposal")
        return ArticulatedTaskReport(
            "complete",
            True,
            0,
            (
                "object secured in explicit shielding; source remains present"
                if state_change.source_present
                else "object transferred outside the evaluation domain; source disabled"
            ),
            object_path,
            ("secure_disposal",),
            arm_joint_excursion_rad=self.arm_joint_excursion_rad,
        )

    def execute_shield_pick_and_place(
        self,
        *,
        pickup_base_xy_yaw: Sequence[float],
        placement_base_route_xy_yaw: Sequence[Sequence[float]],
        destination_root_position_m: Sequence[float],
        transport_hand_offset_from_grasp_m: Sequence[float] | None = None,
        placement_staging_offsets_m: Sequence[Sequence[float]] = (),
    ) -> ShieldMotionReport:
        self.set_decon_tool_visible(False)
        initial, _ = _world_pose(self.stage, self.config.shield_path)
        if not self.move_base(pickup_base_xy_yaw):
            return ShieldMotionReport(
                False,
                "pickup_base",
                math.inf,
                0.0,
                0.0,
                0.0,
                math.inf,
                tuple(map(float, initial)),
                tuple(map(float, initial)),
                (float(np.linalg.norm(self.last_base_positions - self.last_base_target)),),
                (),
                (),
            )
        open_aperture = self.set_gripper(0.035)
        grasp_position, _ = _world_pose(self.stage, self.config.shield_grasp_path)
        approach = grasp_position + np.asarray((0.0, 0.0, 0.16))
        approach_motion = self.move_hand(approach)
        grasp_motion = self.move_hand(grasp_position) if approach_motion.success else None
        if not approach_motion.success or grasp_motion is None or not grasp_motion.success:
            return ShieldMotionReport(
                False,
                "pickup_hand",
                math.inf,
                open_aperture,
                0.0,
                0.0,
                math.inf,
                tuple(map(float, initial)),
                tuple(map(float, initial)),
                (),
                (),
                (),
            )
        # Match the 30 mm handle thickness before creating the verified fixed
        # joint; an 8 mm commanded gap causes a large PhysX separation impulse.
        try:
            closed_aperture = self._close_on_key(self.config.shield_path)
            grasp_distance = self._attach_object(self.config.shield_path)
        except RuntimeError as error:
            self.set_gripper(0.035)
            return ShieldMotionReport(
                False,
                str(error),
                math.inf,
                open_aperture,
                self.last_grip.get("aperture_m", 0.0),
                0.0,
                math.inf,
                tuple(initial),
                tuple(initial),
                (),
                (),
                (),
            )
        lift_target = grasp_position + np.asarray((0.0, 0.0, 0.24))
        if not self.move_hand(lift_target).success:
            self._release_object()
            return ShieldMotionReport(
                False,
                "lift",
                grasp_distance,
                open_aperture,
                closed_aperture,
                0.0,
                math.inf,
                tuple(map(float, initial)),
                tuple(map(float, initial)),
                (),
                (),
                (),
            )
        if transport_hand_offset_from_grasp_m is not None:
            transport_offset = np.asarray(
                transport_hand_offset_from_grasp_m,
                dtype=np.float64,
            )
            if transport_offset.shape != (3,):
                raise ValueError("transport hand offset must contain x/y/z")
            transport_target = grasp_position + transport_offset
            transport = self.move_hand(
                transport_target,
                interpolation_steps=105,
                tolerance_m=0.025,
            )
            if not transport.success:
                self._release_object()
                final, _ = _world_pose(self.stage, self.config.shield_path)
                return ShieldMotionReport(
                    False,
                    "transport_posture",
                    grasp_distance,
                    open_aperture,
                    closed_aperture,
                    float(final[2] - initial[2]),
                    math.inf,
                    tuple(map(float, initial)),
                    tuple(map(float, final)),
                    (),
                    (transport.steps,),
                    (transport.position_error_m,),
                )
        lifted, _ = _world_pose(self.stage, self.config.shield_path)
        base_errors: list[float] = []
        for waypoint in placement_base_route_xy_yaw:
            if not self.move_base(waypoint, keep_heading=True):
                base_error = float(np.linalg.norm(self.last_base_positions - self.last_base_target))
                base_errors.append(base_error)
                self._release_object()
                final, _ = _world_pose(self.stage, self.config.shield_path)
                return ShieldMotionReport(
                    False,
                    f"placement_base_{len(base_errors)}",
                    grasp_distance,
                    open_aperture,
                    closed_aperture,
                    float(lifted[2] - initial[2]),
                    math.inf,
                    tuple(map(float, initial)),
                    tuple(map(float, final)),
                    tuple(base_errors),
                    (),
                    (),
                )
            base_errors.append(
                float(np.linalg.norm(self.last_base_positions - self.last_base_target))
            )
        destination_root = np.asarray(destination_root_position_m, dtype=np.float64)
        release_root = destination_root + np.asarray((0.0, 0.0, 0.06))
        destination_grasp = release_root + np.asarray(
            self.config.shield_grasp_offset_m, dtype=np.float64
        )
        preplace = destination_grasp + np.asarray((0.0, 0.0, 0.12))
        loaded_tolerance_m = 0.025
        placement_motions = []
        for offset_m in placement_staging_offsets_m:
            offset = np.asarray(offset_m, dtype=np.float64)
            if offset.shape != (3,):
                raise ValueError("placement staging offsets must contain x/y/z")
            placement_motions.append(
                self.move_hand(
                    destination_grasp + offset,
                    interpolation_steps=105,
                    tolerance_m=loaded_tolerance_m,
                )
            )
            if not placement_motions[-1].success:
                break
        if not placement_motions or placement_motions[-1].success:
            placement_motions.append(
                self.move_hand(
                    preplace,
                    interpolation_steps=105,
                    tolerance_m=loaded_tolerance_m,
                )
            )
        if placement_motions[-1].success:
            for height_offset in (0.08, 0.04, 0.0):
                placement_motions.append(
                    self.move_hand(
                        destination_grasp + np.asarray((0.0, 0.0, height_offset)),
                        interpolation_steps=105,
                        tolerance_m=loaded_tolerance_m,
                    )
                )
                if not placement_motions[-1].success:
                    break
        if not all(motion.success for motion in placement_motions):
            self._release_object()
            final, _ = _world_pose(self.stage, self.config.shield_path)
            return ShieldMotionReport(
                False,
                "placement_hand",
                grasp_distance,
                open_aperture,
                closed_aperture,
                float(lifted[2] - initial[2]),
                math.inf,
                tuple(map(float, initial)),
                tuple(map(float, final)),
                tuple(base_errors),
                tuple(motion.steps for motion in placement_motions),
                tuple(motion.position_error_m for motion in placement_motions),
            )
        self._release_object()
        self.set_gripper(0.035)
        withdrawn = self.move_hand(preplace).success
        stable = self._settled(self.config.shield_path)
        final, _ = _world_pose(self.stage, self.config.shield_path)
        placement_error = float(np.linalg.norm(final - destination_root))
        ok = withdrawn and stable and placement_error <= 0.12
        return ShieldMotionReport(
            ok,
            None if ok else "placement_settle",
            grasp_distance,
            open_aperture,
            closed_aperture,
            float(lifted[2] - initial[2]),
            placement_error,
            tuple(map(float, initial)),
            tuple(map(float, final)),
            tuple(base_errors),
            tuple(motion.steps for motion in placement_motions),
            tuple(motion.position_error_m for motion in placement_motions),
        )


class NovaCarterController:
    """Differential-wheel controller for the official Nova Carter articulation."""

    wheel_names = ("joint_wheel_left", "joint_wheel_right")

    def __init__(
        self,
        stage: Any,
        stepper: Any,
        *,
        config: RealRobotAssetConfig | None = None,
        wheel_radius_m: float = 0.14,
        wheel_base_m: float = 0.413,
        articulation: Any | None = None,
        progress_callback: NavigationProgressCallback | None = None,
    ) -> None:
        from isaacsim.robot.wheeled_robots.robots import WheeledRobot

        self.stage = stage
        self.stepper = stepper
        self.config = config or RealRobotAssetConfig()
        self.wheel_radius_m = wheel_radius_m
        self.wheel_base_m = wheel_base_m
        self.progress_callback = progress_callback
        self.robot = articulation or WheeledRobot(
            prim_path=self.config.measurement_articulation,
            name="radcounter_nova_carter",
            wheel_dof_names=list(self.wheel_names),
        )
        if articulation is None:
            self.robot.initialize()
        self.robot.get_articulation_controller().switch_control_mode(mode="velocity")
        missing = [name for name in self.wheel_names if name not in self.robot.dof_names]
        if missing:
            raise RuntimeError(f"Nova Carter wheel DOFs are missing: {missing}")
        self.trace: list[str] = ["idle"]
        self.home_position_m: tuple[float, float, float] | None = None

    @staticmethod
    def _yaw(orientation_wxyz: np.ndarray) -> float:
        w, x, y, z = orientation_wxyz
        return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    @staticmethod
    def _wrap(value: float) -> float:
        return math.atan2(math.sin(value), math.cos(value))

    def set_initial_pose(
        self,
        position_m: Sequence[float],
        orientation_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    ) -> None:
        self.robot.set_world_pose(
            position=np.asarray(position_m, dtype=np.float64),
            orientation=np.asarray(orientation_wxyz, dtype=np.float64),
        )
        self.robot.set_linear_velocity(np.zeros(3, dtype=np.float64))
        self.robot.set_angular_velocity(np.zeros(3, dtype=np.float64))
        self.stop()
        for _ in range(20):
            self.stepper.step(render=True)
        home = np.asarray(position_m, dtype=np.float64)
        self.home_position_m = tuple(map(float, home[:3]))

    def return_home(self, *, planned_route_m: Sequence[Sequence[float]]) -> MeasurementMotionReport:
        """Drive a freshly collision-checked route from the current pose to home.

        Reversing the first outbound route becomes invalid after another station
        visit or a countermeasure changes the traversable environment.
        """

        if self.home_position_m is None:
            raise RuntimeError("measurement robot starting position is not recorded")
        route = tuple(planned_route_m)
        if not route or np.linalg.norm(
            np.asarray(route[-1])[:2] - np.asarray(self.home_position_m)[:2]
        ) > 0.12:
            raise ValueError("a current collision-planned route ending at home is required")
        self.trace.append("returning_home")
        return self.navigate_route(route)

    def _command(self, linear_m_s: float, angular_rad_s: float) -> None:
        from isaacsim.core.utils.types import ArticulationAction

        left = (linear_m_s - angular_rad_s * self.wheel_base_m / 2.0) / self.wheel_radius_m
        right = (linear_m_s + angular_rad_s * self.wheel_base_m / 2.0) / self.wheel_radius_m
        self.robot.apply_wheel_actions(
            ArticulationAction(joint_velocities=np.asarray((left, right), dtype=np.float64))
        )

    def stop(self) -> None:
        self._command(0.0, 0.0)

    def navigate_to(
        self,
        target_xy_m: Sequence[float],
        *,
        tolerance_m: float = 0.12,
        maximum_steps: int | None = None,
    ) -> MeasurementMotionReport:
        target = np.asarray(target_xy_m, dtype=np.float64)
        initial, _ = _world_pose(self.stage, self.config.measurement_articulation)
        if maximum_steps is None:
            initial_distance_m = float(np.linalg.norm(target[:2] - initial[:2]))
            # Budget for 0.25 m/s average progress plus turns and settling.
            # The previous fixed 1,200-frame cap could only cover about 11 m
            # and stopped Nova Carter midway through the connecting corridor.
            maximum_steps = max(
                1200,
                int(math.ceil(initial_distance_m / 0.25 * 60.0)) + 300,
            )
        if maximum_steps <= 0:
            raise ValueError("maximum_steps must be positive")
        self.trace.append("navigating")
        success = False
        steps = 0
        for step in range(1, maximum_steps + 1):
            steps = step
            position, orientation = _world_pose(self.stage, self.config.measurement_articulation)
            error = target[:2] - position[:2]
            distance = float(np.linalg.norm(error))
            if self.progress_callback is not None and (step == 1 or step % 15 == 0):
                self.progress_callback(
                    step,
                    tuple(map(float, position)),
                    tuple(map(float, target[:2])),
                    distance,
                )
            if distance <= tolerance_m:
                success = True
                break
            desired_yaw = math.atan2(error[1], error[0])
            yaw_error = self._wrap(desired_yaw - self._yaw(orientation))
            angular = float(np.clip(2.2 * yaw_error, -1.2, 1.2))
            linear = min(0.55, 0.9 * distance)
            if abs(yaw_error) > 0.45:
                linear = 0.0
            self._command(linear, angular)
            self.stepper.step(render=True)
        self.stop()
        for _ in range(20):
            self.stepper.step(render=True)
        final, _ = _world_pose(self.stage, self.config.measurement_articulation)
        displacement = float(np.linalg.norm(final[:2] - initial[:2]))
        if self.progress_callback is not None:
            self.progress_callback(
                steps,
                tuple(map(float, final)),
                tuple(map(float, target[:2])),
                float(np.linalg.norm(target[:2] - final[:2])),
            )
        self.trace.append("complete" if success else "failed")
        return MeasurementMotionReport(
            success,
            steps,
            displacement,
            tuple(map(float, initial)),
            tuple(map(float, final)),
        )

    def navigate_route(
        self,
        waypoints_m: Sequence[Sequence[float]],
    ) -> MeasurementMotionReport:
        """Drive a collision-planned polyline and report the aggregate motion."""

        waypoints = tuple(waypoints_m)
        initial, _ = _world_pose(self.stage, self.config.measurement_articulation)
        if not waypoints:
            return MeasurementMotionReport(
                False,
                0,
                0.0,
                tuple(map(float, initial)),
                tuple(map(float, initial)),
            )
        total_steps = 0
        for waypoint in waypoints:
            report = self.navigate_to(waypoint)
            total_steps += report.steps
            if not report.success:
                final, _ = _world_pose(self.stage, self.config.measurement_articulation)
                return MeasurementMotionReport(
                    False,
                    total_steps,
                    float(np.linalg.norm(final[:2] - initial[:2])),
                    tuple(map(float, initial)),
                    tuple(map(float, final)),
                )
        final, _ = _world_pose(self.stage, self.config.measurement_articulation)
        return MeasurementMotionReport(
            True,
            total_steps,
            float(np.linalg.norm(final[:2] - initial[:2])),
            tuple(map(float, initial)),
            tuple(map(float, final)),
        )


__all__ = [
    "ArticulatedTaskReport",
    "DecontaminationMotionReport",
    "FacilityCorridorSpec",
    "FacilityLayoutManifest",
    "FacilityPrimitiveSpec",
    "FacilityRoomSpec",
    "FacilityRouteSpec",
    "HandMotionResult",
    "MeasurementMotionReport",
    "NovaCarterController",
    "RealRobotAssetConfig",
    "RidgebackFrankaController",
    "ShieldMotionReport",
    "add_real_robot_references",
    "author_dry_contact_wiping_tool",
    "author_real_robot_task_scene",
    "author_surface_deposit",
    "author_wall_contamination",
    "create_decontamination_activity_map",
    "decommissioning_facility_layout",
    "enable_real_robot_extensions",
    "facility_route_clearance_m",
]
