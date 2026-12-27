import pytest

from radcounter.core.estimation.poisson_rate_comparison import (
    compare_poisson_rates,
    simultaneous_count_ratio_limits,
)


def test_adaptive_count_intervals_account_for_station_multiplicity():
    lower, upper = simultaneous_count_ratio_limits(39, 67, stations=3)
    assert (lower, upper) == pytest.approx((0.8077539076, 3.743659663))
    one_lo, one_hi = simultaneous_count_ratio_limits(39, 67, stations=1)
    assert lower < one_lo < one_hi < upper
    with pytest.raises(ValueError, match="stations"):
        simultaneous_count_ratio_limits(39, 67, stations=0)


def test_count_comparison_respects_exposure_and_null_contrast_margin() -> None:
    equal = compare_poisson_rates(200, 100, 20, 10, alternative="greater")
    assert equal.rate_ratio == pytest.approx(1.0)
    assert equal.p_value > 0.4
    reduction = compare_poisson_rates(400, 800, 24, 24, alternative="less")
    assert reduction.confidence_interval_95[0] < 0.5 < reduction.confidence_interval_95[1] < 1
    assert reduction.p_value < 0.01
    weak_contrast = compare_poisson_rates(
        1260, 2000, 24, 48, null_rate_ratio=1.25, alternative="greater"
    )
    assert weak_contrast.rate_ratio == pytest.approx(1.26)
    assert weak_contrast.p_value > 0.01


def test_count_comparison_records_absence_of_evidence_for_empty_windows() -> None:
    result = compare_poisson_rates(0, 0, 10, 10, alternative="less")
    assert result.rate_ratio is None
    assert result.confidence_interval_95 == (0.0, None)
    assert result.p_value == 1.0
