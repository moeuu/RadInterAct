import ast
from pathlib import Path

import numpy as np
import pytest

from radcounter.core.estimation import (
    CandidateBasis,
    ContinuousPointMLERefiner,
    DeadTimePoissonEstimator,
    DeadTimePoissonInverseProblem,
    GridPoissonSparseEstimator,
    InverseSquarePointResponseModel,
    PFPlusMLEEstimator,
    PoissonInverseProblem,
    SurfacePoissonTVEstimator,
    fisher_covariance,
    poisson_nll_and_gradient,
)


def _two_candidate_basis() -> CandidateBasis:
    return CandidateBasis.surface(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        np.array([[0, 1]]),
    )


def test_poisson_gradient_matches_finite_difference() -> None:
    problem = PoissonInverseProblem(
        np.array([8.0, 5.0, 2.0]),
        np.array([[1.0, 0.2], [0.3, 1.1], [0.5, 0.4]]),
        np.array([0.5, 0.5, 0.5]),
    )
    point = np.array([3.0, 2.0])
    objective, gradient = poisson_nll_and_gradient(point, problem, lambda_l1=0.1)
    epsilon = 1e-6
    numerical = np.zeros_like(point)
    for index in range(len(point)):
        offset = np.zeros_like(point)
        offset[index] = epsilon
        plus = poisson_nll_and_gradient(point + offset, problem, lambda_l1=0.1)[0]
        minus = poisson_nll_and_gradient(point - offset, problem, lambda_l1=0.1)[0]
        numerical[index] = (plus - minus) / (2.0 * epsilon)
    assert np.isfinite(objective)
    assert np.allclose(gradient, numerical, rtol=1e-5, atol=1e-6)


def test_noiseless_two_source_recovery() -> None:
    response = np.array([[1.0, 0.1], [0.2, 1.0], [0.8, 0.3], [0.3, 0.9]], dtype=np.float64)
    truth = np.array([12.0, 5.0])
    background = np.full(4, 0.25)
    problem = PoissonInverseProblem(response @ truth + background, response, background)
    estimate = GridPoissonSparseEstimator().fit(problem, _two_candidate_basis())
    assert estimate.converged
    assert np.allclose(estimate.basis_activity_bq, truth, rtol=1e-5, atol=1e-5)
    assert len(estimate.point_hypotheses) == 1


def test_l1_estimator_suppresses_unused_candidate() -> None:
    response = np.array([[1.0, 0.0], [0.5, 0.1], [0.2, 1.0]])
    truth = np.array([20.0, 0.0])
    background = np.full(3, 1.0)
    problem = PoissonInverseProblem(response @ truth + background, response, background)
    estimate = GridPoissonSparseEstimator(lambda_l1=0.05).fit(problem, _two_candidate_basis())
    assert estimate.basis_activity_bq[0] > 10.0
    assert estimate.basis_activity_bq[1] < 1e-6


def test_surface_tv_estimator_is_nonnegative_and_reports_regularization() -> None:
    basis = CandidateBasis.surface(
        np.column_stack((np.arange(4, dtype=float), np.zeros((4, 2)))),
        np.array([[0, 1], [1, 2], [2, 3]]),
    )
    response = np.eye(4)
    background = np.full(4, 0.1)
    observed = np.array([0.1, 10.1, 10.1, 0.1])
    estimate = SurfacePoissonTVEstimator(lambda_l1=0.01, lambda_tv=0.1).fit(
        PoissonInverseProblem(observed, response, background), basis
    )
    assert np.all(estimate.basis_activity_bq >= 0)
    assert estimate.diagnostics["tv_approximation"] == "smooth_graph_total_variation"
    assert estimate.basis_activity_bq[1] > estimate.basis_activity_bq[0]


def test_fisher_covariance_is_symmetric_positive_semidefinite() -> None:
    problem = PoissonInverseProblem(
        np.array([5.0, 7.0]),
        np.array([[1.0, 0.2], [0.1, 1.0]]),
        np.ones(2),
    )
    covariance, active = fisher_covariance(np.array([4.0, 6.0]), problem)
    assert np.all(active)
    assert np.allclose(covariance, covariance.T)
    assert np.min(np.linalg.eigvalsh(covariance)) >= -1e-10


def test_bootstrap_is_reproducible() -> None:
    basis = _two_candidate_basis()
    response = np.eye(2)
    problem = PoissonInverseProblem(np.array([11.0, 6.0]), response, np.ones(2))
    estimator = GridPoissonSparseEstimator()
    estimate = estimator.fit(problem, basis)
    first = estimator.bootstrap(
        estimate, problem, basis, replicates=3, rng=np.random.default_rng(20)
    )
    second = estimator.bootstrap(
        estimate, problem, basis, replicates=3, rng=np.random.default_rng(20)
    )
    assert np.array_equal(first, second)


def test_estimation_modules_do_not_reference_truth_state() -> None:
    package = Path(__file__).resolve().parents[2] / "radcounter/core/estimation"
    for path in package.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        identifiers = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        imported = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom))
            for alias in node.names
        }
        assert "TruthState" not in identifiers
        assert all("TruthState" not in name for name in imported)


def _continuous_problem() -> tuple[
    PoissonInverseProblem,
    CandidateBasis,
    InverseSquarePointResponseModel,
    np.ndarray,
]:
    detector_positions = np.asarray(
        (
            (2.0, 0.0, 0.0),
            (-2.0, 0.0, 0.0),
            (0.0, 2.0, 0.0),
            (0.0, -2.0, 0.0),
            (0.0, 0.0, 2.0),
            (0.0, 0.0, -2.0),
            (2.0, 2.0, 0.0),
            (-2.0, -2.0, 0.0),
        )
    )
    model = InverseSquarePointResponseModel(
        detector_positions,
        np.full(len(detector_positions), 10.0),
    )
    true_position = np.asarray((0.23, -0.17, 0.12))
    true_strength = 1000.0
    background = np.full(len(detector_positions), 2.0)
    basis = CandidateBasis.regular_grid((-0.5, 0.5, -0.5, 0.5, -0.5, 0.5), spacing_m=0.5)
    response = np.column_stack(
        [model.response_counts_per_bq(position) for position in basis.positions_world_m]
    )
    observed = background + model.response_counts_per_bq(true_position) * true_strength
    return PoissonInverseProblem(observed, response, background), basis, model, true_position


def test_continuous_point_mle_refines_beyond_grid_resolution() -> None:
    problem, basis, model, true_position = _continuous_problem()
    coarse = GridPoissonSparseEstimator(lambda_l1=0.001).fit(problem, basis)
    refined = ContinuousPointMLERefiner(
        model,
        ((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)),
    ).refine(problem, basis, coarse)
    assert len(refined) == 1
    coarse_error = np.linalg.norm(coarse.point_hypotheses[0].position_world_m - true_position)
    refined_error = np.linalg.norm(refined[0].position_world_m - true_position)
    assert refined[0].converged
    assert refined_error < coarse_error * 0.01
    assert np.isclose(refined[0].source_strength_bq, 1000.0, rtol=1e-5)
    assert refined[0].parameter_covariance.shape == (4, 4)


def test_particle_assisted_mle_is_reproducible_and_continuous() -> None:
    problem, basis, model, true_position = _continuous_problem()
    estimator = PFPlusMLEEstimator(
        model,
        ((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)),
        particle_count=128,
        particle_rounds=3,
        random_seed=4,
        grid_estimator=GridPoissonSparseEstimator(lambda_l1=0.001),
    )
    first = estimator.fit(problem, basis)
    second = estimator.fit(problem, basis)
    assert first.converged and second.converged
    np.testing.assert_allclose(
        first.point_hypotheses[0].position_world_m,
        second.point_hypotheses[0].position_world_m,
    )
    assert np.linalg.norm(first.point_hypotheses[0].position_world_m - true_position) < 1e-4
    assert first.diagnostics["solver"] == ("particle_exploration_plus_continuous_L-BFGS-B")


def test_dead_time_poisson_estimator_recovers_nonlinear_activity() -> None:
    basis = _two_candidate_basis()
    response = np.asarray(((2.0e-5, 0.5e-5), (0.4e-5, 1.8e-5), (1.2e-5, 0.8e-5)))
    truth = np.asarray((1.2e6, 0.7e6))
    problem_template = DeadTimePoissonInverseProblem(
        np.zeros(3),
        response,
        np.asarray((2.0, 3.0, 2.5)),
        np.asarray((10.0, 12.0, 8.0)),
        np.asarray((2.0e-3, 1.0e-3, 1.5e-3)),
    )
    problem = DeadTimePoissonInverseProblem(
        problem_template.expected_counts(truth),
        response,
        problem_template.background_rate_cps,
        problem_template.duration_s,
        problem_template.dead_time_s,
    )
    estimate = DeadTimePoissonEstimator().fit(problem, basis)
    assert estimate.converged
    np.testing.assert_allclose(estimate.basis_activity_bq, truth, rtol=2.0e-5)
    np.testing.assert_array_equal(
        DeadTimePoissonEstimator().fit_coefficients(problem), estimate.basis_activity_bq
    )
    np.testing.assert_allclose(estimate.predicted_measurements, problem.observed_counts)
    assert np.min(np.linalg.eigvalsh(estimate.covariance_bq2)) >= -1.0e-8
    assert estimate.diagnostics["solver"] == ("nonparalyzable_dead_time_poisson_L-BFGS-B")


@pytest.mark.parametrize("response", [1e-4, 1e-8, 1e-12])
@pytest.mark.parametrize("observed", [0.0, 35.0])
def test_dead_time_fit_matches_one_detector_closed_form_across_activity_units(response, observed):
    basis = CandidateBasis.surface(np.zeros((1, 3)), np.empty((0, 2), dtype=np.int64))
    problem = DeadTimePoissonInverseProblem(
        np.asarray([observed]),
        np.asarray([[response]]),
        np.asarray([2.0]),
        np.asarray([10.0]),
        np.asarray([1e-3]),
    )
    net_rate = max(0.0, (observed / 10) / (1 - 1e-3 * observed / 10) - 2)
    expected_activity = net_rate / response
    result = DeadTimePoissonEstimator().fit(problem, basis, np.asarray([10.0 / response]))
    assert result.converged
    np.testing.assert_allclose(result.basis_activity_bq * response, net_rate, atol=2e-7)
    np.testing.assert_allclose(result.basis_activity_bq, expected_activity, rtol=2e-7, atol=1e-9)


def test_dead_time_public_fit_after_plate_placement_in_a_weak_field():
    # Six measured counters from the low-efficiency, matched-direct run.
    # Forming y/mu first used to abort the line search on iteration five.
    matrix = np.array([
        [1.4541777558806733e-25, 1.6945559180158363e-7],
        [1.2398775460879845e-18, 3.487940734688969e-13],
        [4.066347910371924e-12, 1.9188916575254307e-6],
        [1.8511467883229586e-8, 5.3902222294842474e-8],
        [4.196343826125439e-7, 1.3489179429030364e-11],
        [4.146502020980941e-7, 1.3532087738370439e-11],
    ])
    problem = DeadTimePoissonInverseProblem(
        np.array([59, 38, 202, 48, 177, 160]), matrix, np.full(6, 2.0),
        np.full(6, 20.0), np.full(6, 1e-6),
    )
    basis = CandidateBasis.surface(np.zeros((2, 3)), np.empty((0, 2), dtype=np.int64))
    previous = np.array([15375712.069451055, 3998086.765035634])
    fit = DeadTimePoissonEstimator().fit(problem, basis, previous)
    assert fit.converged
    gradient = problem.count_jacobian(fit.basis_activity_bq).T @ (
        1 - problem.observed_counts / fit.predicted_measurements
    )
    assert np.linalg.norm(gradient / (20 * matrix.sum(0)), ord=np.inf) < 1e-8
    limited = DeadTimePoissonEstimator(maximum_iterations=1)
    assert not limited.fit(problem, basis, previous).converged


def test_dead_time_fit_preserves_physical_l1_penalty_after_rescaling():
    basis = CandidateBasis.surface(np.zeros((1, 3)), np.empty((0, 2), dtype=np.int64))
    problem = DeadTimePoissonInverseProblem(
        np.asarray([30.0]),
        np.asarray([[1e-8]]),
        np.asarray([2.0]),
        np.asarray([5.0]),
        np.asarray([0.0]),
    )
    # Analytic stationary mean: y / (1 + lambda / (duration * response)) = 15.
    result = DeadTimePoissonEstimator(lambda_l1=5e-8).fit(problem, basis)
    assert result.converged
    np.testing.assert_allclose(result.predicted_measurements, [15.0], rtol=1e-7)
    np.testing.assert_allclose(result.basis_activity_bq, [1e8], rtol=1e-7)
    assert result.objective_value == pytest.approx(15 - 30 * np.log(15) + 5, abs=1e-8)


def test_dead_time_fit_is_invariant_to_independent_column_unit_changes():
    response = np.asarray([[1.0, 0.2], [0.3, 1.4], [0.7, 0.6], [1.2, 0.1]])
    observed = np.asarray([94.0, 161.0, 102.0, 91.0])
    results = []
    errors = []
    for scale in (np.ones(2), np.asarray([1e8, 1e13])):
        problem = DeadTimePoissonInverseProblem(
            observed,
            response / scale,
            np.full(4, 2.0),
            np.ones(4),
            np.full(4, 1e-4),
        )
        result = DeadTimePoissonEstimator().fit(
            problem, _two_candidate_basis(), np.asarray([50.0, 50.0]) * scale
        )
        assert result.converged
        results.append(result.predicted_measurements)
        assert result.diagnostics["information_rank"] == 2
        errors.append(result.covariance_bq2 / scale[:, None] / scale[None, :])
    np.testing.assert_allclose(results[0], results[1], rtol=2e-7, atol=2e-7)
    np.testing.assert_allclose(errors[0], errors[1], rtol=2e-7, atol=2e-7)


def test_weak_source_covariance_is_consistent_with_poisson_count_error():
    problem = DeadTimePoissonInverseProblem(
        np.array([1]), np.array([[1e-8]]), np.zeros(1), np.array([10.0]), np.zeros(1)
    )
    basis = CandidateBasis.surface(np.zeros((1, 3)), np.empty((0,2), dtype=np.int64))
    result = DeadTimePoissonEstimator().fit(problem, basis)
    assert result.covariance_diag_bq2[0] == pytest.approx(1e14)
    cov, rank = problem.local_covariance(np.zeros(1))
    assert rank == 0 and not cov.any()


def test_spectral_coefficients_share_source_but_fit_different_backgrounds():
    # Two instruments or windows, each with its own live time and local background.
    h = np.array([[1e-8, 0.0, 0.0], [2e-8, 1.0, 0.0], [2e-8, 0.0, 0.0], [0, 0, 0.5]])
    durations = np.array([0.5, 0.5, 0.75, 0.75])
    problem = DeadTimePoissonInverseProblem(
        np.array([5, 14, 15, 6]), h, np.zeros(4), durations, np.zeros(4)
    )
    result = DeadTimePoissonEstimator().fit_coefficients(problem)
    np.testing.assert_allclose(result, [1e9, 8, 16], rtol=2e-6)


def test_turning_detector_integrates_dead_time_before_averaging_and_differentiation():
    from radcounter.core.estimation import DeadTimePoissonInverseProblem

    fields = np.array([[[0.02, 0], [0, 0]], [[0.0001, 0], [0.05, 0.01]]])
    times = np.array([0.2, 0.8])
    settings = dict(
        observed_counts=np.array([1, 5]),
        source_rate_cps_per_bq=np.average(fields, axis=0, weights=times),
        background_rate_cps=np.array([1, 3]),
        dead_time_s=np.array([0.02, 0.01]),
        duration_s=np.ones(2),
    )
    p = DeadTimePoissonInverseProblem(
        **settings, sample_duration_s=times, sample_rate_cps_per_bq=fields
    )
    activity = np.array([5000, 100])
    raw = np.array([[101, 3], [1.5, 254]])
    expected = times @ (raw / (1 + raw * settings["dead_time_s"]))
    np.testing.assert_allclose(p.expected_counts(activity), expected)
    static = DeadTimePoissonInverseProblem(**settings)
    assert abs(static.expected_counts(activity)[0] - expected[0]) > 1
    combined = DeadTimePoissonInverseProblem.shared_activity([static, p])
    np.testing.assert_allclose(
        combined.expected_counts(activity), np.r_[static.expected_counts(activity), expected]
    )
    np.testing.assert_allclose(
        combined.count_jacobian(activity),
        np.vstack([static.count_jacobian(activity), p.count_jacobian(activity)]),
    )
    with pytest.raises(ValueError, match="matching"):
        DeadTimePoissonInverseProblem.shared_activity([])
    for j, step in enumerate(np.eye(2) * 0.01):
        numeric = (p.expected_counts(activity + step) - p.expected_counts(activity - step)) / 0.02
        np.testing.assert_allclose(p.count_jacobian(activity)[:, j], numeric, rtol=1e-7)
    with pytest.raises(ValueError, match="duration"):
        DeadTimePoissonInverseProblem(
            **settings, sample_duration_s=2 * times, sample_rate_cps_per_bq=fields
        )
    with pytest.raises(ValueError, match="averaged"):
        DeadTimePoissonInverseProblem(
            **settings, sample_duration_s=times, sample_rate_cps_per_bq=fields[::-1]
        )


def test_dead_time_problem_rejects_inconsistent_rows() -> None:
    with pytest.raises(ValueError, match="rows"):
        DeadTimePoissonInverseProblem(
            np.ones(2),
            np.ones((3, 1)),
            np.ones(2),
            np.ones(2),
            np.zeros(2),
        )
