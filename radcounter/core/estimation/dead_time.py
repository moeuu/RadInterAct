"""Poisson source estimation with an explicit nonparalyzable dead-time model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import OptimizeResult, minimize
from scipy.special import xlogy

from radcounter.core.estimation.basis import CandidateBasis
from radcounter.core.estimation.estimators import PointHypothesis, SourceEstimate

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class DeadTimePoissonInverseProblem:
    """Count observations and a linear pre-electronics source response.

    For detector row ``i``, the expected count is

    ``duration * rate / (1 + dead_time * rate)``

    where ``rate = background + response @ activity``. This retains the
    detector nonlinearity instead of treating a dead-time-affected spectrum as
    a linear response matrix.
    """

    observed_counts: FloatArray
    source_rate_cps_per_bq: FloatArray
    background_rate_cps: FloatArray
    duration_s: FloatArray
    dead_time_s: FloatArray
    sample_rate_cps_per_bq: FloatArray | None = None
    sample_duration_s: FloatArray | None = None

    def __post_init__(self) -> None:
        observed = np.asarray(self.observed_counts, dtype=np.float64)
        response = np.asarray(self.source_rate_cps_per_bq, dtype=np.float64)
        background = np.asarray(self.background_rate_cps, dtype=np.float64)
        duration = np.asarray(self.duration_s, dtype=np.float64)
        dead_time = np.asarray(self.dead_time_s, dtype=np.float64)
        if observed.ndim != 1 or response.ndim != 2:
            raise ValueError("dead-time observations must be 1-D and response must be 2-D")
        if response.shape[0] != len(observed):
            raise ValueError("dead-time response rows must match observations")
        if any(array.shape != observed.shape for array in (background, duration, dead_time)):
            raise ValueError("dead-time background, duration, and electronics rows must match")
        if (
            not np.all(np.isfinite(observed))
            or not np.all(np.isfinite(response))
            or not np.all(np.isfinite(background))
            or not np.all(np.isfinite(duration))
            or not np.all(np.isfinite(dead_time))
            or np.any(observed < 0.0)
            or np.any(response < 0.0)
            or np.any(background < 0.0)
            or np.any(duration <= 0.0)
            or np.any(dead_time < 0.0)
        ):
            raise ValueError("dead-time inverse-problem values are invalid")
        object.__setattr__(self, "observed_counts", observed)
        object.__setattr__(self, "source_rate_cps_per_bq", response)
        object.__setattr__(self, "background_rate_cps", background)
        object.__setattr__(self, "duration_s", duration)
        object.__setattr__(self, "dead_time_s", dead_time)
        if (self.sample_rate_cps_per_bq is None) != (self.sample_duration_s is None):
            raise ValueError("response samples require their integration weights")
        if self.sample_rate_cps_per_bq is not None:
            samples = np.asarray(self.sample_rate_cps_per_bq, dtype=float)
            weights = np.asarray(self.sample_duration_s, dtype=float)
            if (
                weights.ndim != 1 or not weights.size
                or samples.shape != (weights.size, *response.shape)
                or not np.isfinite(samples).all() or samples.min() < 0
                or not np.isfinite(weights).all() or weights.min() <= 0
                or not np.allclose(weights.sum(), duration, rtol=1e-10, atol=1e-10)
            ):
                raise ValueError("response samples must cover the measured duration and axes")
            average = np.average(samples, weights=weights, axis=0)
            if not np.allclose(average, response, rtol=1e-10, atol=0):
                raise ValueError("time-averaged public response differs from its samples")
            object.__setattr__(self, "sample_rate_cps_per_bq", samples)
            object.__setattr__(self, "sample_duration_s", weights)

    @property
    def candidate_count(self) -> int:
        return self.source_rate_cps_per_bq.shape[1]

    @staticmethod
    def shared_activity(
        windows: Sequence[DeadTimePoissonInverseProblem],
    ) -> DeadTimePoissonInverseProblem:
        """Fit common ordered coefficients to disjoint exposures at different poses.

        The caller owns the source identities and the interval in which their
        activities are constant. Each exposure retains its own time quadrature.
        Only the optimizer's initialization and scaling use the mean responses.
        """
        if not windows or any(w.candidate_count != windows[0].candidate_count for w in windows):
            raise ValueError("shared activity requires windows with matching candidate columns")
        if len(windows) == 1:
            return windows[0]
        return _SharedActivity(
            observed_counts=np.concatenate([w.observed_counts for w in windows]),
            source_rate_cps_per_bq=np.vstack([w.source_rate_cps_per_bq for w in windows]),
            background_rate_cps=np.concatenate([w.background_rate_cps for w in windows]),
            duration_s=np.concatenate([w.duration_s for w in windows]),
            dead_time_s=np.concatenate([w.dead_time_s for w in windows]),
            windows=tuple(windows),
        )

    def expected_counts(self, source_strength_bq: FloatArray) -> FloatArray:
        strength = np.asarray(source_strength_bq, dtype=np.float64)
        if strength.shape != (self.candidate_count,) or np.any(strength < 0.0):
            raise ValueError("source strength must match candidates and be nonnegative")
        if self.sample_rate_cps_per_bq is not None and self.sample_duration_s is not None:
            # Apply electronics at the two ends of each time segment before
            # integration. The 2-D average is only for initialization and scaling.
            rate = self.background_rate_cps + self.sample_rate_cps_per_bq @ strength
            return self.sample_duration_s @ (rate / (1 + self.dead_time_s * rate))
        incident_rate = self.background_rate_cps + self.source_rate_cps_per_bq @ strength
        return self.duration_s * incident_rate / (1.0 + self.dead_time_s * incident_rate)

    def count_jacobian(self, source_strength_bq: FloatArray) -> FloatArray:
        strength = np.asarray(source_strength_bq, dtype=np.float64)
        if self.sample_rate_cps_per_bq is not None and self.sample_duration_s is not None:
            rate = self.background_rate_cps + self.sample_rate_cps_per_bq @ strength
            return np.einsum(
                "t,td,tds->ds", self.sample_duration_s,
                (1 + self.dead_time_s * rate) ** -2, self.sample_rate_cps_per_bq,
            )
        incident_rate = self.background_rate_cps + self.source_rate_cps_per_bq @ strength
        electronics_denominator = (1.0 + self.dead_time_s * incident_rate) ** 2
        return (
            self.duration_s[:, None]
            * self.source_rate_cps_per_bq
            / electronics_denominator[:, None]
        )

    def local_covariance(self, strength: FloatArray) -> tuple[FloatArray, int]:
        """Expected Poisson information in identifiable coefficient directions.

        Normalize each column before taking the SVD. A fixed ridge in Bq
        units can mask uncertainty for weak signals. For a deficient
        design the result describes only the estimable subspace in scaled
        coordinates. Never read its diagonal as marginal uncertainties.
        """
        expected = self.expected_counts(strength)
        valid = expected > 0
        design = self.count_jacobian(strength)[valid] / np.sqrt(expected[valid, None])
        scale = np.linalg.norm(design, axis=0)
        scale[scale == 0] = 1.0
        _, singular, vectors = np.linalg.svd(design / scale, full_matrices=False)
        cutoff = singular.max(initial=0.0) * max(design.shape) * np.finfo(float).eps
        keep = singular > cutoff
        factor = (vectors[keep].T / singular[keep]) / scale[:, None]
        covariance = factor @ factor.T
        if not np.isfinite(covariance).all():
            raise ValueError("unrepresentable local covariance")
        return covariance, int(keep.sum())


@dataclass(frozen=True, slots=True, kw_only=True)
class _SharedActivity(DeadTimePoissonInverseProblem):
    windows: tuple[DeadTimePoissonInverseProblem, ...]

    def expected_counts(self, source_strength_bq: FloatArray) -> FloatArray:
        return np.concatenate([w.expected_counts(source_strength_bq) for w in self.windows])

    def count_jacobian(self, source_strength_bq: FloatArray) -> FloatArray:
        return np.vstack([w.count_jacobian(source_strength_bq) for w in self.windows])


class DeadTimePoissonEstimator:
    """Nonnegative Poisson MLE evaluated through detector dead time."""

    def __init__(
        self,
        *,
        lambda_l1: float = 0.0,
        maximum_iterations: int = 1000,
        active_threshold_bq: float = 1.0e-6,
    ) -> None:
        if lambda_l1 < 0.0 or maximum_iterations < 1 or active_threshold_bq < 0.0:
            raise ValueError("dead-time estimator settings are invalid")
        self.lambda_l1 = lambda_l1
        self.maximum_iterations = maximum_iterations
        self.active_threshold_bq = active_threshold_bq

    @staticmethod
    def _initial_strength(problem: DeadTimePoissonInverseProblem) -> FloatArray:
        observed_rate = problem.observed_counts / problem.duration_s
        corrected_rate = observed_rate.copy()
        active_dead_time = problem.dead_time_s > 0.0
        if np.any(active_dead_time):
            product = problem.dead_time_s[active_dead_time] * observed_rate[active_dead_time]
            product = np.minimum(product, 1.0 - 1.0e-9)
            corrected_rate[active_dead_time] = observed_rate[active_dead_time] / (1.0 - product)
        source_rate = np.maximum(corrected_rate - problem.background_rate_cps, 0.0)
        initial, *_ = np.linalg.lstsq(
            problem.source_rate_cps_per_bq,
            source_rate,
            rcond=None,
        )
        return np.maximum(initial, 0.0)

    def fit_coefficients(self, problem: DeadTimePoissonInverseProblem) -> FloatArray:
        """Fit nonnegative template coefficients without inventing source positions.

        Columns set the units. Spectral and time-dependent background terms need
        not correspond to spatial points. For counts reported with live times,
        use those durations with zero additional dead time. A shared detector
        dead time must never be applied independently to its pulse bins.
        """
        strength, _, result = self._solve(problem, None)
        if not result.success:
            raise RuntimeError(f"Poisson template fit did not converge: {result.message}")
        return strength

    def _solve(
        self, problem: DeadTimePoissonInverseProblem, initial_strength_bq: FloatArray | None
    ) -> tuple[FloatArray, FloatArray, OptimizeResult]:
        sensitivity = np.sum(problem.duration_s[:, None] * problem.source_rate_cps_per_bq, axis=0)
        with np.errstate(over="ignore", divide="ignore"):
            activity_scale = np.divide(
                1.0, sensitivity, out=np.ones_like(sensitivity), where=sensitivity > 0
            )
        if not np.all(np.isfinite(activity_scale)):
            raise ValueError("source response cannot be represented in scaled float64 coordinates")
        if initial_strength_bq is None:
            initial = self._initial_strength(problem)
        else:
            initial = np.asarray(initial_strength_bq, dtype=np.float64)
            if initial.shape != (problem.candidate_count,) or np.any(initial < 0.0):
                raise ValueError("initial source strength is invalid")

        if not np.all(np.isfinite(initial)):
            raise ValueError("initial source strength must be finite")

        def objective(scaled_strength: FloatArray) -> tuple[float, FloatArray]:
            # Optimize in expected-count coordinates, rather than taking tiny
            # absolute gradients with respect to activities of order 1e7 Bq.
            # Subtract the data-only saturated likelihood constant to avoid
            # line-search cancellation near a stationary solution. Neither
            # transformation changes the likelihood or the L1 penalty.
            strength = scaled_strength * activity_scale
            expected = np.maximum(problem.expected_counts(strength), 1.0e-12)
            jacobian = problem.count_jacobian(strength)
            observed = problem.observed_counts
            residual = expected - observed
            # Near the optimum, forming the ratio before taking its log can
            # lose the entire decrease in the last line-search step. Use the
            # relative residual there. For zero counts and predictions far
            # below an observation, xlogy also avoids evaluating log1p(-1).
            close = np.abs(residual) <= 0.5 * observed
            deviance = residual.copy()
            deviance[close] -= observed[close] * np.log1p(residual[close] / observed[close])
            far = ~close
            deviance[far] += xlogy(observed[far], observed[far] / expected[far])
            value = float(np.sum(deviance) + self.lambda_l1 * np.sum(strength))
            gradient = jacobian.T @ (1.0 - problem.observed_counts / expected)
            gradient += self.lambda_l1
            return value, gradient * activity_scale

        result: OptimizeResult = minimize(
            objective,
            initial / activity_scale,
            method="L-BFGS-B",
            jac=True,
            bounds=[(0.0, None)] * problem.candidate_count,
            options={
                "maxiter": self.maximum_iterations,
                "ftol": 1.0e-12,
                "gtol": 1.0e-8,
            },
        )
        strength = np.maximum(np.asarray(result.x, dtype=np.float64), 0.0) * activity_scale
        return strength, activity_scale, result

    def fit(
        self,
        problem: DeadTimePoissonInverseProblem,
        basis: CandidateBasis,
        initial_strength_bq: FloatArray | None = None,
    ) -> SourceEstimate:
        if basis.size != problem.candidate_count:
            raise ValueError("dead-time response columns must match candidate basis")
        strength, activity_scale, result = self._solve(problem, initial_strength_bq)
        predicted = problem.expected_counts(strength)
        covariance, rank = problem.local_covariance(strength)
        relative_threshold = max(
            self.active_threshold_bq,
            float(strength.max(initial=0.0)) * 1.0e-6,
        )
        hypotheses: list[PointHypothesis] = []
        for indexes in basis.connected_components(strength > relative_threshold):
            weights = strength[indexes]
            hypotheses.append(
                PointHypothesis(
                    np.average(basis.positions_world_m[indexes], axis=0, weights=weights),
                    float(np.sum(weights)),
                    indexes,
                )
            )
        return SourceEstimate(
            estimate_id=str(uuid4()),
            basis_activity_bq=strength,
            covariance_diag_bq2=np.diag(covariance),
            covariance_bq2=covariance,
            point_hypotheses=tuple(hypotheses),
            predicted_measurements=predicted,
            objective_value=float(
                np.sum(predicted - xlogy(problem.observed_counts, np.maximum(predicted, 1e-12)))
                + self.lambda_l1 * np.sum(strength)
            ),
            converged=bool(result.success),
            diagnostics={
                "message": str(result.message),
                "iterations": int(result.nit),
                "solver": "nonparalyzable_dead_time_poisson_L-BFGS-B",
                "lambda_l1": self.lambda_l1,
                "parameterization": "activity_scaled_by_column_expected_count_sensitivity",
                "information_rank": rank,
                "covariance_scope": "local" if rank == basis.size else "estimable_subspace",
                "activity_scale_bq": activity_scale.tolist(),
                "optimizer_objective": "half_poisson_deviance_plus_unchanged_L1_penalty",
            },
        )
