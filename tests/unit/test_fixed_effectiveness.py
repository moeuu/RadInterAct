from dataclasses import replace

import numpy as np
import pytest

from radcounter.core.experiments.effectiveness import FixedResponseSnapshot, compare_fixed_responses


def snapshot(source: list[float], background: list[float]) -> FixedResponseSnapshot:
    return FixedResponseSnapshot(
        np.array([[0, 0, 0], [1, 0, 0]]),
        np.array(source),
        np.array(source),
        np.array(background),
        np.array(source) + background,
        "response-sha256",
    )


def test_source_reduction_is_separate_from_background_and_local_increase() -> None:
    before = snapshot([100, 10], [2, 2])
    after = snapshot([10, 20], [30, 30])
    values = compare_fixed_responses(before, after, route_dwell_s=np.array([5, 10]))
    assert values["fixed_source_decrease_cps"] == 40
    assert values["fixed_total_decrease_cps"] == 12
    assert values["fixed_source_increase_position_fraction"] == 0.5
    assert values["route_initial_source_count_exposure"] == 600
    assert values["route_final_source_count_exposure"] == 250


def test_different_evaluation_pose_or_response_cannot_be_compared() -> None:
    before = snapshot([100, 10], [2, 2])
    with pytest.raises(ValueError, match="identical"):
        compare_fixed_responses(
            before, replace(before, positions_world_m=np.array([[0, 0, 0], [2, 0, 0]]))
        )
    with pytest.raises(ValueError, match="identical"):
        compare_fixed_responses(before, replace(before, detector_response_id="changed"))
