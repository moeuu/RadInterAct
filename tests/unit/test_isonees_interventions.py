"""Check the data-reduction conventions without starting a transport engine."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pandas")
pytest.importorskip("scipy")


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "validation/isonees"))
    import intervention_summary

    return intervention_summary


def test_inventory_contrast_conserves_recovered_amount_and_separates_location(study):
    w = study.inventories(np.array([6.0, 4.0]), np.array([0.5, 1.0]))
    np.testing.assert_allclose(
        w[:, :-1], [[6, 4, 0], [2.4, 1.6, 6], [4.2, 2.8, 3], [3, 4, 3], [3, 4, 0]]
    )
    # When both wall sites have the same response, only the total matters.
    assert np.isclose(w[2] @ [2, 2, 3, 0], w[3] @ [2, 2, 3, 0])
    response = np.array([2.0, 1.0, 3.0, 0.0])
    assert np.isclose((w[2] - w[3]) @ response, 1.2)


def test_geant4_analog_is_a_parallel_tally_and_electronics_are_applied_once(study):
    raw = {
        "reference": np.tile([1.0, 2.0, 3.0, 9.0], (6, 2, 1, 1)),
        "native": np.tile([1.0, 6.0], (7, 2, 1, 1)),
    }
    y = study.fold(raw, np.array([[1e5, 2e5]]))
    np.testing.assert_allclose(y["analog"], study.gross(27e5))
    np.testing.assert_allclose(y["g4_direct"], study.gross(3e5))
    np.testing.assert_allclose(y["g4"], study.gross(18e5))
    np.testing.assert_allclose(y["refined"], y["g4"])


def test_survey_zeros_need_two_opposing_signs(study):
    x = np.zeros((3, 18))
    x[:, study.R] = [-3, 1, 0]
    x[:, study.W] = [7, 1, 0]
    np.testing.assert_allclose(study.crossing(x), [0.3, np.nan, np.nan])
    np.testing.assert_allclose(study.weighted(x), [0, 1, 0], atol=1e-12)


def test_instant_transfer_and_carry_agree_only_after_release(study):
    import pad_delivery

    k = np.zeros((4, 7))
    k[:, 4:] = [[10, 0, 0], [7, 3, 0], [7, 0, 3], [7, 0, 3]]
    sensitivity = np.array([[2.0, 2.0, 2.0], [4.0, 4.0, 4.0], [0.0, 0.0, 0.0]])
    y = pad_delivery.apply(
        k,
        np.array([1]),
        np.array([0]),
        np.array([3.0]),
        np.array([10.0]),
        sensitivity,
        np.array([[1.0, 2.0, 3.0]]),
    )
    np.testing.assert_allclose(y[:, 0], study.gross(20.0))
    np.testing.assert_allclose(y[0, 1], study.gross(14.0))
    np.testing.assert_allclose(y[1, 1], study.gross(26.0))
    np.testing.assert_allclose(y[2, 1], study.gross(np.array([17.0, 20.0, 23.0])))
    np.testing.assert_allclose(y[1, 2:], y[2, 2:])
    np.testing.assert_allclose(pad_delivery.counts(y), y[:, :3].sum(1) / 60)


def test_trial_denominators(study):
    from contact_sweeps import MOTIONS

    runs = list(study.tasks())
    assert len(runs) == len(set(runs)) == 45
    assert len([r for r in runs if r[1] in MOTIONS]) * len(study.MAPS) == 108
