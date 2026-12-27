"""Observation-only, bounded baselines for physical countermeasure experiments.

These policies are deliberately simple experimental controls, not a proposed
source-localization or failure-diagnosis algorithm. Both have three action slots
and receive the same measurements. No simulator expectations enter a decision.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

DEFAULT_RATE_TARGET = 0.80


def rate_ratio(n: int, before_s: float, m: int, after_s: float) -> float | None:
    """Final over initial rate. Cancel equal exposure times before dividing."""
    if not n:
        return None
    if before_s == after_s:
        return m / n
    return (m / after_s) / (n / before_s)


@dataclass(frozen=True, slots=True)
class CountObservation:
    counts: int
    duration_s: float
    detector_path: str

    def __post_init__(self) -> None:
        if type(self.counts) is not int or self.counts < 0:
            raise ValueError("counts must be a nonnegative integer")
        if not math.isfinite(self.duration_s) or self.duration_s <= 0 or not self.detector_path:
            raise ValueError("a positive duration and detector identity are required")

    @property
    def rate_cps(self) -> float:
        return self.counts / self.duration_s


class BoundedCountPolicy:
    """Repeat treatment when observed *total* rate remains above a declared ratio."""

    def __init__(
        self, policy_id: str, *, remaining_rate_threshold: float = DEFAULT_RATE_TARGET
    ) -> None:
        if policy_id not in {"open_loop", "count_feedback"}:
            raise ValueError("unsupported comparison policy")
        if not 0 < remaining_rate_threshold < 1:
            raise ValueError("remaining rate threshold must be in (0, 1)")
        self.policy_id = policy_id
        self.threshold = remaining_rate_threshold
        self.history: list[str] = []

    def observed_ratio(self, initial: CountObservation, latest: CountObservation) -> float | None:
        if initial.detector_path != latest.detector_path:
            raise ValueError("feedback requires the same fixed detector")
        return rate_ratio(initial.counts, initial.duration_s, latest.counts, latest.duration_s)

    def target_reached(self, initial: CountObservation, latest: CountObservation) -> bool:
        ratio = self.observed_ratio(initial, latest)
        return ratio is not None and ratio <= self.threshold

    def choose(self, initial: CountObservation, latest: CountObservation) -> dict[str, object]:
        ratio = self.observed_ratio(initial, latest)
        if len(self.history) >= 3:
            raise ValueError("the common three-action budget is exhausted")
        if self.policy_id == "open_loop":
            selected = ("decontaminate", "shield", "decontaminate")[len(self.history)]
            reason = "predeclared_sequence"
        elif not self.history:
            selected, reason = "decontaminate", "common_initial_treatment"
        elif ratio is None or ratio > self.threshold or "shield" in self.history:
            selected, reason = "decontaminate", "residual_count_feedback"
        else:
            selected, reason = "shield", "observed_threshold_reached"
        self.history.append(selected)
        return {
            "policy_id": self.policy_id,
            "slot": len(self.history),
            "selected_operation": selected,
            "reason": reason,
            "initial_counts": initial.counts,
            "initial_duration_s": initial.duration_s,
            "latest_counts": latest.counts,
            "latest_duration_s": latest.duration_s,
            "detector_path": initial.detector_path,
            "observed_total_rate_ratio": ratio,
            "remaining_total_rate_threshold": self.threshold,
        }
