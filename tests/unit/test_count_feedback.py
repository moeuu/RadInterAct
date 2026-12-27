import pytest

from radcounter.core.planning.count_feedback import BoundedCountPolicy, CountObservation


def observation(counts):
    return CountObservation(counts, 20.0, "/fixed")


def test_feedback_changes_action_from_counts_and_has_same_budget():
    initial = observation(200)
    fixed = BoundedCountPolicy("open_loop")
    adaptive = BoundedCountPolicy("count_feedback")
    assert fixed.choose(initial, initial)["selected_operation"] == "decontaminate"
    assert adaptive.choose(initial, initial)["selected_operation"] == "decontaminate"
    assert fixed.choose(initial, observation(190))["selected_operation"] == "shield"
    assert adaptive.choose(initial, observation(190))["selected_operation"] == "decontaminate"
    assert adaptive.choose(initial, observation(120))["selected_operation"] == "shield"
    with pytest.raises(ValueError, match="budget"):
        adaptive.choose(initial, observation(120))


def test_feedback_rejects_pose_identity_change_and_handles_zero_counts():
    policy = BoundedCountPolicy("count_feedback")
    with pytest.raises(ValueError, match="same fixed"):
        policy.choose(observation(10), CountObservation(10, 20.0, "/moved"))
    assert policy.choose(observation(0), observation(0))["observed_total_rate_ratio"] is None
    assert policy.choose(observation(0), observation(0))["selected_operation"] == "decontaminate"


def test_feedback_and_verdict_agree_at_the_count_boundary():
    # Dividing both counts by 20 before comparing gives 0.7500000000000001.
    policy = BoundedCountPolicy("count_feedback", remaining_rate_threshold=0.75)
    initial = observation(28)
    policy.choose(initial, initial)
    choice = policy.choose(initial, observation(21))
    assert choice["selected_operation"] == "shield"
    assert choice["observed_total_rate_ratio"] == 0.75
    assert policy.target_reached(initial, observation(21))
    assert not policy.target_reached(initial, observation(22))
    assert not policy.target_reached(initial, CountObservation(14, 10.0, "/fixed"))
    assert not policy.target_reached(observation(0), observation(0))


@pytest.mark.parametrize("target,action", [(0.75, "decontaminate"), (0.8, "shield")])
def test_observed_count_switch(target, action):
    policy = BoundedCountPolicy("count_feedback", remaining_rate_threshold=target)
    first = observation(661)
    policy.choose(first, first)
    assert policy.choose(first, observation(510))["selected_operation"] == action
