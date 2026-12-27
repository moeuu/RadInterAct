"""Small numerical and protocol checks without launching Isaac Sim."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pandas")
pytest.importorskip("scipy")


@pytest.fixture(autouse=True)
def study(monkeypatch):
    import radcounter

    repo = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(repo / "validation/isonees"))
    extensions = str(repo / "source/extensions/radcounter.isaac/radcounter")
    if extensions not in radcounter.__path__:
        monkeypatch.setattr(radcounter, "__path__", list(radcounter.__path__) + [extensions])


def test_resolution_changes_conserve_parent_activities_and_the_six_lanes():
    from sweep_design import Setting, cases

    a = Setting().grid()
    fine = Setting(cells=96).grid()
    coarse = Setting(cells=24).grid()
    finest = Setting(cells=192).grid()
    np.testing.assert_allclose(finest.reshape(28, 4, 48, 4).sum((1, 3)), a)
    np.testing.assert_allclose(fine.reshape(28, 2, 48, 2).sum((1, 3)), a)
    np.testing.assert_allclose(coarse, a.reshape(14, 2, 24, 2).sum((1, 3)))
    target = cases("convergence")[0].path(np.zeros((12, 3)))
    for cfg in cases("convergence") + cases("refine") + cases("face_grid"):
        np.testing.assert_array_equal(target, cfg.path(np.zeros_like(target)))
        assert cfg.fixed_efficiency and cfg.hz % 60 == 0
    assert np.all(np.diff(target[::2, 2]) > 0)
    np.testing.assert_array_equal(np.sign(np.diff(target[:, 1].reshape(6, 2)).ravel()), [1, -1] * 3)


def test_disjoint_groups_do_not_drop_repeated_robot_positions():
    from route_checks import groups

    coords = np.r_[np.zeros((9, 3)), np.arange(210).reshape(70, 3) * 0.03]
    parts = groups(coords)
    np.testing.assert_array_equal(
        sorted(i for block in parts for i in block), np.arange(len(coords))
    )
    for block in parts:
        assert 0 < len(block) <= 18
        d = np.linalg.norm(coords[block, None] - coords[None, block], axis=-1)
        assert np.all(d[np.triu_indices_from(d, 1)] > 2 * 0.038)


def test_g4_entry_is_separate_from_conditional_flights(monkeypatch):
    from types import SimpleNamespace

    import route_checks

    def fake_run(*args, **kwargs):
        # Distinguish physical flight scores from analog entries and timing.
        return SimpleNamespace(
            returncode=0, stdout="FLIGHT,1121,final,71,128,0,14,7,6,21,11,2,4,3,5,8,9,7,0.25,1.1\n"
        )

    monkeypatch.setattr(route_checks.subprocess, "run", fake_run)
    r = route_checks.score("unused", "a", "b", 71, n=128, count=1, activity=1e6)
    expected = route_checks.gross(np.array([[9.0, 18.0, 21.0]]) * route_checks.G4_SCALE * 1e6 / 128)
    np.testing.assert_allclose(r, expected)


def test_counting_test_retains_inconclusive_outcomes():
    from count_duration import probabilities

    same = probabilities(5.0, 5.0, 20)
    assert 0 < same[:2].sum() <= 0.05
    short = probabilities(20, 16, 1)
    long = probabilities(20, 16, 120)
    assert long[0] > short[0] and short[2] > long[2]
    np.testing.assert_allclose(probabilities(16, 20, 1), short[[1, 0, 2]])
    for r in (same, short, long):
        np.testing.assert_allclose(r.sum(), 1)
    with pytest.raises(ValueError):
        probabilities(0, 2, 1)


def test_transfer_belongs_to_pad_at_the_actual_tick_then_only_to_bin():
    from pad_shape import delivery

    bodies = np.zeros((3, 11, 7))
    bodies[:, :, 3] = 1.0
    trace = dict(
        body_poses=bodies,
        centroids=np.array([[0.06, 0.03, 0]]),
        clock=np.array(
            [
                [81, 0, 0, -0.02, 20e6, 0, 0],
                [82, 0, 0, -0.02, 19e6, 1e6, 0],
                [83, 0, 0, -0.02, 19e6, 0, 1e6],
            ]
        ),
        transfers=np.array([[82, 0, 1e6]]),
        initial=np.array([20e6]),
        remaining=np.array([19e6]),
    )
    _, _, _, wall, patch, pad = delivery(trace)
    np.testing.assert_array_equal(wall[:, 0], [20e6, 19e6, 19e6])
    np.testing.assert_array_equal(patch.sum(axis=1), [0, 1e6, 0])
    np.testing.assert_allclose(pad[1, patch[1].argmax()], [0.076, 0.03, -0.02])
    trace["transfers"][0, 0] = 81
    with pytest.raises(AssertionError):
        delivery(trace)


def test_mixed_estimator_folds_both_lines_before_dead_time():
    from mixed_deposits import expectation

    raw = np.array([[[1.0, 10.0], [5.0, 2.0]]])
    pred = expectation(np.array([10000.0, 20000.0]), raw)
    # Background of 0.5 cps per bin is added once.
    np.testing.assert_allclose(pred, 20 * np.array([[110000.5, 140000.5]]) / (1 + 0.250001))


def test_active_centroid_rays_project_to_the_rotated_pad_plane():
    from sweep_design import projected_footprint

    frame = np.eye(4)
    frame[:3, :3] = np.eye(3)[[1, 2, 0]]
    frame[3, :3] = [14.385, 0.8, 1.15]
    sites = np.array(
        [[14.39, 0.86, 1.14], [14.39, 0.888, 1.15], [14.39, 0.8, 1.23], [14.39, 0.79, 1.2]]
    )
    q, center, axis = projected_footprint(sites, frame)
    np.testing.assert_allclose(center, frame[3, :3])
    np.testing.assert_array_equal(axis, [1, 0, 0])
    np.testing.assert_allclose(q + 0.005 * axis, sites[[0, 3]])
    assert projected_footprint(sites[1:3], frame)[0].shape == (0, 3)


def test_frozen_planar_replay_rejects_underload_excess_gap_and_speed():
    import json

    from fixed_contact import rigid_contact

    frames = np.repeat(np.eye(4)[None], 8, axis=0)
    frames[:, :3, :3] = np.eye(3)[[1, 2, 0]]
    frames[:, 3, :3] = [14.385, 0.8, 1.15]
    frames[0, 3, 0] = 14.38
    records = np.zeros((8, 7))
    records[:, 2:4] = 10
    records[1, 2] = 1.0
    records[2, 3] = 66
    records[3, 6] = 0.4
    trace = dict(
        pad_frames=frames,
        treatment=records,
        min_dwell_s=2 / 60,
        info=np.array(json.dumps(dict(layout="rooms", setting=dict(fixed_efficiency=True, hz=60)))),
    )
    dwell, exposure = rigid_contact(trace, np.array([[14.39, 0.84, 1.15], [14.39, 0.8, 1.38]]))
    np.testing.assert_allclose(dwell, [4 / 60, 0])
    np.testing.assert_allclose(exposure, [2 / 60, 0])


def test_public_mixed_grid_is_nested_and_does_not_use_the_evaluation_counts():
    from mixed_deposits import FIT, GRID, expectation, select
    from mixed_grid import nested

    xyz = nested()
    np.testing.assert_array_equal(xyz[:25], GRID)
    assert xyz.shape == (1445, 3) and (xyz[:, 2] == 1.0).sum() == 289
    assert len(np.unique(xyz, axis=0)) == len(xyz)
    rng = np.random.default_rng(171717)
    matrix = rng.uniform(0.1e-6, 1.2e-6, (14, 4, 4))
    alt = rng.uniform(0.1e-6, 1.2e-6, (14, 2, 4))
    counts = expectation([11.0e6, 9.0e6, 0.0, 0.0], matrix)
    a = select(counts[:FIT], matrix, alt, [0, 1])
    counts[FIT:] *= 19.0
    matrix[FIT:] *= 78.0
    alt[FIT:] *= 0.1
    b = select(counts[:FIT], matrix, alt, [0, 1])
    np.testing.assert_allclose(a[1], [11.0e6, 9.0e6, 0.0, 0.0], rtol=1e-6)
    np.testing.assert_array_equal(a[1], b[1])
    assert a[2:] == b[2:] and a[2] is None


def test_branch_integral_uses_a_common_budget_until_the_last_observation(monkeypatch):
    import shield_outcomes as trial

    state = []
    calls = []

    def move(sim, pose):
        state[:] = list(pose)

    def response(sim, detectors, points, seed, budget, workers):
        calls.append((seed, budget))
        return np.full((len(points), len(detectors), 2), state[0] * 1.0e-6)

    monkeypatch.setattr(trial, "change_pose", move)
    monkeypatch.setattr(trial, "native", response)
    poses = np.array([[2.0], [1.0], [1.0], [2.0], [2.0]])
    actual = trial.trajectory_rates(
        None, poses, [np.zeros((1, 3)), np.zeros((1, 3))], np.array([[1.0e6, 2.0e6]])
    )
    assert calls == [(5800021, 32768), (5800022, 32768)] * 2
    np.testing.assert_allclose(actual[:, 0, 0], trial.gross(3 * poses[:, 0]))
    np.testing.assert_array_equal(actual[0], actual[-1])


def test_survey_equivalent_material_preserves_chassis_mass_and_rides_the_logged_pose():
    from patrol_chassis import MASS, platform, trajectory

    root = np.array([2.1, -1.0, 0.04])
    orientation = [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
    detector = root + [0, 0, 0.72]
    record = dict(
        poses=np.array([[0, *root, *orientation, *detector]]), scans=np.array([[0, *detector]])
    )
    xyz, frame, observed = trajectory(record)
    parts = list(platform(xyz[0], frame[0]))
    volumes = [np.prod(2 * h) for _, material, _, h, _ in parts if material == "steel"]
    np.testing.assert_allclose(sum(volumes) * 7850, MASS)
    center = np.mean([p for _, material, p, _, _ in parts if material == "steel"], axis=0)
    np.testing.assert_allclose(center - root, [0, -0.175, 0.22], atol=1e-10)
    for _, _, p, h, rotation in parts:
        assert np.linalg.norm(np.maximum(np.abs((observed[0] - p) @ rotation) - h, 0)) > 0.038
    record["scans"][0, 1] += 0.1
    with pytest.raises(AssertionError):
        trajectory(record)


def test_new_docking_conditions_use_the_same_commands_for_every_pair():
    from sweep_design import DOCK_TRIALS, select
    from sweep_rates import SEEDS

    assert not set(DOCK_TRIALS).intersection(SEEDS)
    for side in ("left", "right"):
        locked = select("face_fine/" + side)
        for seed, y in DOCK_TRIALS.items():
            cfg = select("dock_transfer/" + side, seed)
            assert cfg.dock_y == y and cfg.mean == locked.mean
            assert cfg.cells == locked.cells == 96 and cfg.face_sampling
            np.testing.assert_array_equal(
                cfg.path(np.zeros((12, 3))), locked.path(np.zeros((12, 3)))
            )


def test_added_case_surrounds_both_waste_points_without_filling_them():
    from intervention_layouts import receiver
    from receiver_effect import receiver_parts

    source = receiver("near")
    center = source.copy()
    center[2] = 0.1
    walls = receiver_parts(center)
    assert len(walls) == 6
    for point in (source, center):
        assert all(np.any(np.abs(point - p) > h) for _, _, p, h, _ in walls)
    np.testing.assert_allclose(min((p - h)[2] for _, _, p, h, _ in walls), 0.0, atol=1e-14)
    volume = sum(np.prod(2 * h) for _, _, _, h, _ in walls)
    np.testing.assert_allclose(volume, 0.18**2 * 0.2 - 0.1784**2 * 0.1984)


def test_noisy_decision_uses_the_elapsed_time_for_inference():
    from shield_choices import choose

    templates = {
        goal: np.array([[1.5, 0.2], [0.3, 0.4], [0.5, 2.0], [0.1, 0.9], [2.0, 0.7], [1.0, 0.2]])
        * 1e-6
        for goal in ("park", "close", "store", "wall")
    }
    counts = np.array([225, 170, 325, 140, 425, 230])
    a, _, choice = choose(counts, templates)
    b, _, longer = choose(counts * 3, templates, 60)
    assert choice == longer
    np.testing.assert_allclose(a, b, rtol=1e-6)


def test_budget_error_does_not_cancel_opposite_errors_on_different_probes():
    from system_benchmark import compare_budgets

    anchors = np.full((3, 2, 2), 10.0)
    # Array mean matches exactly at both ticks, each channel is off by 20%.
    calc = compare_budgets(np.array([[8.0, 12.0], [12.0, 8.0]]), anchors)
    assert calc["probe_l1_pct"] == pytest.approx(20.0)
    assert calc["probe_p95_pct"] == pytest.approx(20.0)
    assert calc["reference_spread_pct"] == 0.0


def test_fixed_launch_counts_change_sampling_not_the_waste_activity():
    from receiver_effect import combine, gross

    raw = np.array([[[1.0, 2.0, 3.0, 5.0]], [[2.0, 4.0, 6.0, 4.0]], [[4.0, 4.0, 2.0, 2.0]]])
    weights = np.array([[2.0e6, 1.0e6], [1.0e6, 2.0e6]])
    combined = combine(raw * 1.0e-6, np.array([1, 2]), weights)
    expected = np.array([[[5.0, 23.0, 13.0]], [[7.0, 28.0, 11.0]]])
    np.testing.assert_allclose(combined, gross(expected))
