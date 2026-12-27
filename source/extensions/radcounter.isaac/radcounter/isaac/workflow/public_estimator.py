"""Public-measurement source estimation against the synchronized Isaac scene."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from radcounter.core.estimation import (
    BasisKind,
    CandidateBasis,
    DeadTimePoissonEstimator,
    DeadTimePoissonInverseProblem,
)
from radcounter.core.models.state import BeliefState, RevisionState


def count_precision(strength: np.ndarray, covariance: np.ndarray, rank: int) -> dict[str, object]:
    """Only a full-rank interior estimate has symmetric local counting errors."""
    if rank < len(strength):
        return {"fit_precision": "unresolved", "activity_standard_deviation_bq": None}
    if np.any(strength <= 0):
        return {"fit_precision": "boundary", "activity_standard_deviation_bq": None}
    sd = np.sqrt(np.diag(covariance))
    correlations = covariance / sd[:, None] / sd[None, :]
    np.fill_diagonal(correlations, 0.0)
    return {
        "fit_precision": "local_poisson",
        "activity_standard_deviation_bq": sd.tolist(),
        "max_abs_fit_correlation": float(np.max(abs(correlations))),
    }


class IsaacPublicPoissonEstimator:
    """Estimate public source candidates without reading activity truth fields."""

    def __init__(
        self,
        simulation: object,
        *,
        source_paths: Sequence[str] | None = None,
        maximum_iterations: int = 1000,
    ) -> None:
        self.simulation = simulation
        self.source_paths = None if source_paths is None else tuple(source_paths)
        self.estimator = DeadTimePoissonEstimator(maximum_iterations=maximum_iterations)
        self.last_audit: dict[str, object] | None = None
        self._interval: list[DeadTimePoissonInverseProblem] | None = None
        self._interval_end = -np.inf

    def begin_constant_activity_interval(self) -> None:
        """Opt in for a declared interval, starting anew after each transfer."""
        self._interval = []
        self._interval_end = -np.inf

    def __call__(
        self,
        measurements: tuple[object, ...],
        previous: BeliefState | None,
    ) -> BeliefState:
        if not measurements:
            raise ValueError("public source estimation requires measurements")
        exposure = getattr(measurements[0], "public_exposure", None)
        if any(getattr(m, "public_exposure", None) is not exposure for m in measurements):
            raise ValueError("cannot combine observations from different response windows")
        if exposure is None:
            response = self.simulation.public_source_response(source_paths=self.source_paths)
        else:
            response = exposure.response
            if any(
                m.started_sim_s != exposure.start_s or m.completed_sim_s != exposure.end_s
                or not np.isclose(m.duration_s, exposure.end_s - exposure.start_s,
                                  rtol=1e-10, atol=1e-10)
                for m in measurements
            ):
                raise ValueError("observation and public response windows must coincide")
        sources = response.source_paths
        if self.source_paths is not None:
            requested = set(self.source_paths)
            sources = tuple(path for path in response.source_paths if path in requested)
            if not sources or len(sources) != len(self.source_paths):
                raise ValueError("unavailable or repeated source in the public response")
        columns = [response.source_paths.index(p) for p in sources]
        by_path = {str(item.detector_path): item for item in measurements}
        if len(by_path) != len(measurements) or set(by_path) != set(response.detector_paths):
            raise ValueError(
                "public measurements must exactly match the configured response detectors"
            )
        ordered = [by_path[path] for path in response.detector_paths]
        durations = np.asarray([float(item.duration_s) for item in ordered])
        observed = np.asarray([int(item.counts) for item in ordered], dtype=np.float64)
        dynamic = exposure is not None and len(exposure.durations_s) > 1
        problem = DeadTimePoissonInverseProblem(
            observed_counts=observed,
            source_rate_cps_per_bq=response.source_rate_cps_per_bq[:, columns],
            background_rate_cps=response.background_rate_cps,
            duration_s=durations,
            dead_time_s=response.dead_time_s,
            sample_rate_cps_per_bq=exposure.kernels[:, :, columns] if dynamic else None,
            sample_duration_s=exposure.durations_s if dynamic else None,
        )
        basis = CandidateBasis(
            basis_ids=sources,
            positions_world_m=response.source_positions_world_m[columns],
            adjacency_edges=np.empty((0, 2), dtype=np.int64),
            kind=BasisKind.GRID_3D,
        )
        initial = None
        if previous is not None and previous.basis_ids == sources:
            initial = previous.source_strength_bq
        joint = problem
        if self._interval is not None:
            if not self._interval:
                initial = None
            if exposure is None or exposure.start_s < self._interval_end:
                raise ValueError("shared activities require successive disjoint timed exposures")
            if self._interval and (
                self.last_audit is None or self.last_audit["source_paths"] != list(sources)
            ):
                raise ValueError("begin a new activity interval when source candidates change")
            joint = DeadTimePoissonInverseProblem.shared_activity([*self._interval, problem])
        estimate = self.estimator.fit(joint, basis, initial)
        if not estimate.converged:
            raise RuntimeError(
                "public source estimator did not converge: "
                f"{estimate.diagnostics.get('message', 'unknown solver status')}"
            )
        if self._interval is not None:
            self._interval.append(problem)
            self._interval_end = exposure.end_s
        self.last_audit = {
            "estimate_id": estimate.estimate_id,
            "solver": estimate.diagnostics["solver"],
            "objective_value": estimate.objective_value,
            "observed_counts": observed.tolist(),
            "duration_s": durations.tolist(),
            "predicted_counts": estimate.predicted_measurements[-len(observed):].tolist(),
            "fit_windows": len(self._interval) if self._interval is not None else 1,
            "window_s": [exposure.start_s, exposure.end_s] if exposure is not None else None,
            "source_paths": list(sources),
            "source_positions_world_m": response.source_positions_world_m[columns].tolist(),
            "detector_paths": list(response.detector_paths),
            "template_kinds": [response.template_kinds[i] for i in columns],
            "source_rate_cps_per_bq": problem.source_rate_cps_per_bq.tolist(),
            "response_integration": "piecewise_linear_rate" if exposure else "snapshot",
            "response_samples": len(exposure.durations_s) if exposure else 1,
            **(
                {
                    "sample_rate_cps_per_bq": problem.sample_rate_cps_per_bq.tolist(),
                    "sample_duration_s": problem.sample_duration_s.tolist(),
                }
                if dynamic else {}
            ),
            "background_rate_cps": response.background_rate_cps.tolist(),
            "dead_time_s": response.dead_time_s.tolist(),
            "activity_covariance_trace_bq2": float(np.trace(estimate.covariance_bq2)),
            "information_rank": estimate.diagnostics["information_rank"],
            **count_precision(
                estimate.basis_activity_bq,
                estimate.covariance_bq2,
                estimate.diagnostics["information_rank"],
            ),
        }
        return BeliefState(
            basis_ids=sources,
            source_strength_bq=estimate.basis_activity_bq,
            covariance=estimate.covariance_bq2,
            revision=(RevisionState() if previous is None else previous.revision.copy()),
            remaining_resources=({} if previous is None else dict(previous.remaining_resources)),
            action_effect_parameters=(
                {} if previous is None else dict(previous.action_effect_parameters)
            ),
        )
