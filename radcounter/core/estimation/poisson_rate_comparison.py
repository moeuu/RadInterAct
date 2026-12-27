"""Counting uncertainty for fixed comparisons and feedback measurements."""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.stats import binomtest, chi2


def simultaneous_count_ratio_limits(
    initial: int, final: int, *, stations: int = 3
) -> tuple[float, float]:
    """Joint 95% bounds on final / initial Poisson means across stations.

    Use two Garwood tails per observation at both times. A union bound
    allows the measured baseline to influence the action before the
    final window. For rates, multiply both bounds by initial / final
    acquisition time. Windows must be fixed before their counts are seen.
    """
    if not isinstance(stations, int) or stations < 1:
        raise ValueError("stations must be a positive integer")
    tail = 0.05 / (4 * stations)

    def garwood(count):
        if count < 0 or not float(count).is_integer():
            raise ValueError("ratio limits need nonnegative integer counts")
        lo = chi2.ppf(tail, 2 * count) / 2 if count else 0.0
        hi = chi2.isf(tail, 2 * (count + 1)) / 2
        return lo, hi

    a, b = garwood(initial)
    c, d = garwood(final)
    return float(c / b), float(d / a) if a > 0 else math.inf


@dataclass(frozen=True, slots=True)
class PoissonRateComparison:
    numerator_counts: int
    denominator_counts: int
    numerator_duration_s: float
    denominator_duration_s: float
    rate_ratio: float | None
    confidence_interval_95: tuple[float, float | None]
    null_rate_ratio: float
    alternative: str
    p_value: float


def compare_poisson_rates(
    numerator_counts: int,
    denominator_counts: int,
    numerator_duration_s: float,
    denominator_duration_s: float,
    *,
    null_rate_ratio: float = 1.0,
    alternative: str,
) -> PoissonRateComparison:
    """Test a rate ratio conditional on the combined count, with an exact interval."""
    if min(numerator_counts, denominator_counts) < 0:
        raise ValueError("count totals must be nonnegative")
    if not all(
        math.isfinite(v) and v > 0
        for v in (
            numerator_duration_s,
            denominator_duration_s,
            null_rate_ratio,
        )
    ):
        raise ValueError("acquisition durations and the null rate ratio must be positive")
    duration_ratio = denominator_duration_s / numerator_duration_s
    p_null = null_rate_ratio / (null_rate_ratio + duration_ratio)
    total = numerator_counts + denominator_counts
    estimate = (
        numerator_counts / denominator_counts * duration_ratio if denominator_counts else None
    )
    interval: tuple[float, float | None] = (0.0, None)
    p_value = 1.0
    if total:
        p_value = float(
            binomtest(numerator_counts, total, p=p_null, alternative=alternative).pvalue
        )
        limits = binomtest(numerator_counts, total).proportion_ci(0.95, method="exact")
        interval = (
            float(limits.low / (1.0 - limits.low) * duration_ratio),
            float(limits.high / (1.0 - limits.high) * duration_ratio) if limits.high < 1 else None,
        )
    return PoissonRateComparison(
        numerator_counts,
        denominator_counts,
        numerator_duration_s,
        denominator_duration_s,
        estimate,
        interval,
        null_rate_ratio,
        alternative,
        p_value,
    )
