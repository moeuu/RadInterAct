import numpy as np
import pytest

from radcounter.core.sensors.time_resolved import DetectorRateSample, TimeResolvedCounter


def sample(time: float, source: float, background: float = 2.0) -> DetectorRateSample:
    return DetectorRateSample(
        time,
        np.array([source + background]),
        np.array([source]),
        np.array([source]),
        np.array([background]),
    )


def counter(duration: float = 1.0) -> TimeResolvedCounter:
    return TimeResolvedCounter(
        detector_id="d",
        energy_bin_edges_keV=np.array([0.0, 1000.0]),
        integration_time_s=duration,
        rng=np.random.default_rng(12),
    )


def test_linear_response_integrates_across_window_boundaries() -> None:
    instrument = counter()
    instrument.add_sample(sample(3.0, 0.0))
    windows = instrument.add_sample(sample(5.5, 25.0))
    assert len(windows) == 2
    np.testing.assert_allclose(windows[0].expected_counts_by_component[:, 0], [7, 5, 5, 2])
    np.testing.assert_allclose(windows[1].expected_counts_by_component[:, 0], [17, 15, 15, 2])
    partial = instrument.finish()
    assert partial is not None and not partial.complete
    assert partial.duration_s == 0.5
    np.testing.assert_allclose(partial.expected_counts_by_component[:, 0], [12.25, 11.25, 11.25, 1])


def test_inserting_collinear_samples_does_not_change_counts_or_rng() -> None:
    outcomes = []
    for times in ([0.0, 4.0], np.linspace(0.0, 4.0, 65)):
        instrument = counter()
        windows = []
        for time in times:
            windows.extend(instrument.add_sample(sample(float(time), 8.0 + 16 * time)))
        assert instrument.finish() is None
        outcomes.append(windows)
    for coarse, fine in zip(*outcomes, strict=True):
        np.testing.assert_allclose(
            coarse.expected_counts_by_component, fine.expected_counts_by_component
        )
        np.testing.assert_array_equal(coarse.counts_per_bin, fine.counts_per_bin)


def test_instantaneous_shield_change_does_not_smear_over_previous_interval() -> None:
    instrument = counter(2.0)
    instrument.add_sample(sample(0.0, 100.0))
    instrument.add_sample(sample(1.0, 100.0))
    instrument.replace_boundary_sample(sample(1.0, 10.0))
    (window,) = instrument.add_sample(sample(2.0, 10.0))
    np.testing.assert_allclose(window.expected_counts_by_component[:, 0], [114, 110, 110, 4])
    assert not any("expected" in name or "source" in name for name in window.public_observation())
    assert window.public_observation()["complete"] is True


def test_temporal_quadrature_converges_for_exponential_removal() -> None:
    errors = []
    for segments in (4, 8, 16):
        instrument = counter()
        windows = []
        for time in np.linspace(0.0, 1.0, segments + 1):
            windows.extend(instrument.add_sample(sample(float(time), float(100 * np.exp(-time)))))
        expected = 100 * (1 - np.exp(-1)) + 2
        errors.append(abs(windows[0].expected_counts_by_component[0, 0] - expected))
    assert errors[0] / errors[1] > 3.9
    assert errors[1] / errors[2] > 3.9


def test_invalid_time_or_component_never_enters_integrator() -> None:
    instrument = counter()
    instrument.add_sample(sample(1.0, 10.0))
    with pytest.raises(ValueError, match="increase"):
        instrument.add_sample(sample(1.0, 20.0))
    with pytest.raises(ValueError, match="total response"):
        DetectorRateSample(2.0, np.array([1.0]), np.array([2.0]), np.array([2.0]), np.array([1.0]))
    with pytest.raises(ValueError, match="finite"):
        sample(2.0, float("nan"))
    (window,) = instrument.add_sample(sample(2.0, 10.0))
    assert window.expected_counts_by_component[0, 0] == 12
    assert instrument.finish() is None
    with pytest.raises(RuntimeError, match="ended"):
        instrument.add_sample(sample(3.0, 10.0))
