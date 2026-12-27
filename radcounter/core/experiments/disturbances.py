"""Private, reproducible disturbances at the simulated execution boundary."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from radcounter.core.models.actions import ActionType, CountermeasureAction


@dataclass(frozen=True, slots=True)
class ShieldExecutionOffset:
    """Model an unobserved placement-command bias without teleporting a payload.

    The articulated executor receives the perturbed target; the policy retains
    its nominal command. The reported offsets are evaluator-only ground truth.
    Parameters are assumed stress-test settings, not actuator calibration.
    """

    mean_m: tuple[float, float, float]
    standard_deviation_m: tuple[float, float, float]
    seed: int

    def __post_init__(self) -> None:
        mean = np.asarray(self.mean_m, dtype=np.float64)
        standard_deviation = np.asarray(self.standard_deviation_m, dtype=np.float64)
        if mean.shape != (3,) or standard_deviation.shape != (3,):
            raise ValueError("execution offsets require three-dimensional vectors")
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(standard_deviation)):
            raise ValueError("execution offsets must be finite")
        if np.any(standard_deviation < 0) or self.seed < 0:
            raise ValueError("execution offset deviations and seed must be nonnegative")

    def realize(
        self, action: CountermeasureAction, *, operation_index: int
    ) -> tuple[CountermeasureAction, dict[str, object] | None]:
        """Return an independent command and private audit for a shield action."""

        if action.action_type not in {ActionType.PLACE_SHIELD, ActionType.MOVE_SHIELD}:
            return action, None
        if action.target_pose_world is None:
            raise ValueError("shield offset requires an explicit target root pose")
        rng = np.random.default_rng(
            np.random.SeedSequence([self.seed, 0x53484945, operation_index])
        )
        offset = rng.normal(self.mean_m, self.standard_deviation_m)
        pose = action.target_pose_world.copy()
        pose[:3, 3] += offset
        realized = replace(action, target_pose_world=pose)
        return realized, {
            "disturbance": "shield_execution_offset",
            "data_status": "assumed_stress_test_parameters",
            "commanded_target_m": action.target_pose_world[:3, 3].tolist(),
            "realized_command_target_m": pose[:3, 3].tolist(),
            "offset_m": offset.tolist(),
            "operation_index": operation_index,
        }
