"""Like-for-like response metrics at fixed evaluation positions and routes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class FixedResponseSnapshot:
    positions_world_m: FloatArray
    primary_cps: FloatArray
    source_cps: FloatArray
    background_cps: FloatArray
    total_cps: FloatArray
    detector_response_id: str

    def __post_init__(self) -> None:
        positions = np.array(self.positions_world_m, dtype=np.float64, copy=True)
        if positions.ndim != 2 or positions.shape[1:] != (3,) or not len(positions):
            raise ValueError("fixed evaluation positions must have shape (N, 3)")
        if not np.all(np.isfinite(positions)) or not self.detector_response_id:
            raise ValueError("evaluation positions and detector response identity are required")
        positions.flags.writeable = False
        object.__setattr__(self, "positions_world_m", positions)
        for field in ("primary_cps", "source_cps", "background_cps", "total_cps"):
            values = np.array(getattr(self, field), dtype=np.float64, copy=True)
            if (
                values.shape != (len(positions),)
                or not np.all(np.isfinite(values))
                or np.any(values < 0)
            ):
                raise ValueError(f"{field} must contain one nonnegative finite rate per position")
            values.flags.writeable = False
            object.__setattr__(self, field, values)
        if not np.allclose(self.source_cps + self.background_cps, self.total_cps, rtol=1e-9):
            raise ValueError("fixed response total must equal source plus background")

    def as_dict(self) -> dict[str, object]:
        return {
            "positions_world_m": self.positions_world_m.tolist(),
            "detector_response_id": self.detector_response_id,
            "quantity": "detector_count_rate_cps",
            **{
                field: getattr(self, field).tolist()
                for field in (
                    "primary_cps",
                    "source_cps",
                    "background_cps",
                    "total_cps",
                )
            },
        }

    @classmethod
    def from_dict(cls, snapshot: Mapping[str, object]) -> FixedResponseSnapshot:
        """Restore rates and positions with the same physical checks as a live snapshot."""
        if snapshot["quantity"] != "detector_count_rate_cps":
            raise ValueError("fixed evaluation requires rates in counts per second")
        return cls(
            positions_world_m=snapshot["positions_world_m"],
            primary_cps=snapshot["primary_cps"],
            source_cps=snapshot["source_cps"],
            background_cps=snapshot["background_cps"],
            total_cps=snapshot["total_cps"],
            detector_response_id=snapshot["detector_response_id"],
        )


def compare_fixed_responses(
    before: FixedResponseSnapshot,
    after: FixedResponseSnapshot,
    *,
    weights: FloatArray | None = None,
    route_dwell_s: FloatArray | None = None,
) -> Mapping[str, float]:
    """Compare identical poses/response, without hiding background or relocation.

    Route exposure is integrated expected detector counts (cps * seconds), not
    sieverts and not a clinical or robot-electronics absorbed-dose estimate.
    """

    if before.detector_response_id != after.detector_response_id or not np.array_equal(
        before.positions_world_m, after.positions_world_m
    ):
        raise ValueError("effectiveness requires identical evaluation poses and detector response")
    size = len(before.positions_world_m)
    selected_weights = np.ones(size) if weights is None else np.asarray(weights, dtype=np.float64)
    if (
        selected_weights.shape != (size,)
        or not np.all(np.isfinite(selected_weights))
        or np.any(selected_weights < 0)
        or np.sum(selected_weights) <= 0
    ):
        raise ValueError("evaluation weights must be finite, nonnegative and have positive mass")
    selected_weights = selected_weights / np.sum(selected_weights)
    metrics: dict[str, float] = {}
    for component in ("primary", "source", "background", "total"):
        initial = getattr(before, f"{component}_cps")
        final = getattr(after, f"{component}_cps")
        mean_before, mean_after = float(selected_weights @ initial), float(selected_weights @ final)
        metrics[f"fixed_{component}_initial_mean_cps"] = mean_before
        metrics[f"fixed_{component}_final_mean_cps"] = mean_after
        metrics[f"fixed_{component}_decrease_cps"] = mean_before - mean_after
        metrics[f"fixed_{component}_initial_peak_cps"] = float(np.max(initial))
        metrics[f"fixed_{component}_final_peak_cps"] = float(np.max(final))
        if mean_before > 0:
            metrics[f"fixed_{component}_reduction_fraction"] = 1.0 - mean_after / mean_before
    metrics["fixed_source_increase_position_fraction"] = float(
        np.mean(after.source_cps > before.source_cps)
    )
    if route_dwell_s is not None:
        dwell = np.asarray(route_dwell_s, dtype=np.float64)
        if dwell.shape != (size,) or not np.all(np.isfinite(dwell)) or np.any(dwell < 0):
            raise ValueError("route dwell must be finite, nonnegative and match evaluation poses")
        metrics["route_duration_s"] = float(np.sum(dwell))
        metrics["route_initial_source_count_exposure"] = float(dwell @ before.source_cps)
        metrics["route_final_source_count_exposure"] = float(dwell @ after.source_cps)
    return metrics
