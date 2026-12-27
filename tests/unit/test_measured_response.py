"""Synthetic counts exercise file conversion only. They are not reference measurements."""

import numpy as np
import pytest

from radcounter.core.models.radiation import DetectorSpec
from scripts.fit_detector_response import build_response

MEASURED = (
    "instrument,view,run,role,incident_keV,flux_m2_s,flux_rel_sd,live_s,blank_live_s,"
    """low_keV,high_keV,counts,blank_counts
001,front,a,fit,100,100000,0.02,10,20,0,100,110,20
001,front,a,fit,100,100000,0.02,10,20,100,300,8,20
001,front,b,fit,300,200000,0.01,20,10,100,300,820,10
001,front,b,fit,300,200000,0.01,20,10,0,100,220,10
001,front,c,check,200,100000,0.02,10,20,0,100,85,20
001,front,c,check,200,100000,0.02,10,20,100,300,110,20
"""
)


def test_selected_pulse_matrix_is_shared_by_live_and_reference_scores(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "validation/isonees"))
    from pulse_thresholds import AREA, EDGES, LINE, live_detector, pulse_areas, pulse_scores

    # Give the requested profile a distinctive low channel. The bundled
    # detector has a different incident grid and cannot satisfy these checks.
    matrix = tmp_path / "instrument.npz"
    energy = np.array([5.0, LINE, 3000.0])
    bands = np.zeros((3, len(EDGES) - 1))
    bands[:, 1:3] = [3e-5, 2e-5]
    np.savez(matrix, energy_keV=energy, edges_keV=EDGES, area_m2=bands)
    response = pulse_areas(profile=matrix)
    np.testing.assert_array_equal(response[0], energy)
    np.testing.assert_allclose(response[1].sum(1), AREA)
    counter = {"energy_bin_edges_keV": [0, 300, 400, 600, 2000]}
    low, high = [live_detector(counter, t, profile=matrix) for t in (100, 150)]
    np.testing.assert_allclose(np.sum(low["effective_area_m2_per_bin"], axis=1), AREA)
    np.testing.assert_allclose(np.sum(high["effective_area_m2_per_bin"], axis=1), 0.4 * AREA)
    entries = np.array([[0, LINE]])
    rows = [[None] * 7 + [int(i == 0)] for i in range(18)]
    folded = pulse_scores(entries, rows, 1, 1, response=response)
    np.testing.assert_array_equal(folded[0], folded[1])
    assert folded[1, 0, 2:].sum() / folded[1, 0].sum() == pytest.approx(0.4)


def test_build_measured_matrix_and_check_without_refitting(tmp_path):
    source = tmp_path / "input.csv"
    output = tmp_path / "response.npz"
    source.write_text(MEASURED)
    report = build_response(source, output)
    assert report["clamped_fit_cells"] == 1
    assert report["check_cell_mae_m2"] == pytest.approx(0, abs=1e-16)
    model = DetectorSpec.from_response_npz("test", output)
    np.testing.assert_allclose(model.effective_area_m2_at(200), [7.5e-5, 1e-4])
    np.testing.assert_array_equal(model.response_energy_keV, [100, 300])
    with np.load(output, allow_pickle=False) as rows:
        assert rows["instrument"].item() == "001"
        assert rows["signed_area_m2"][0, 1] == pytest.approx(-2e-6)
        assert rows["area_sd_m2"][0, 0] == pytest.approx(np.sqrt(1.1 + 0.05 + 0.04) / 1e5)
    source.write_text(MEASURED.replace(",85,20", ",115,20"))
    assert build_response(source, output)["check_total_mae_m2"] == pytest.approx(3e-5)
    repeated = DetectorSpec.from_response_npz("test", output)
    np.testing.assert_array_equal(
        repeated.effective_area_m2_per_bin, model.effective_area_m2_per_bin
    )


def test_calibrate_several_incidence_angles_and_hold_out_an_oblique_run(tmp_path):
    source = tmp_path / "views.csv"
    output = tmp_path / "views.npz"
    records = [MEASURED.splitlines()[0] + ",incidence_cosine"]
    for c in (1, -1, 0):
        for e in (300, 100):
            gross = 10 + 2 * (2 + c) * e // 100
            records.append(f"D,v{c},e{e}c{c},fit,{e},100000,0.01,1,1,0,800,{gross},10,{c}")
    records.append("D,oblique,test,check,200,100000,0.01,1,1,0,800,20,10,0.5")
    source.write_text("\n".join(records))
    values = build_response(source, output)
    assert values["fit_runs"] == 6 and values["check_runs"] == 1
    assert values["check_cell_mae_m2"] == pytest.approx(0)
    spec = DetectorSpec.from_response_npz("D", output, front_local=[0, 0, 1])
    np.testing.assert_allclose(
        spec.angular_area_m2_per_bin[:, :, 0], 1e-5 * np.array([[2, 6], [4, 12], [6, 18]])
    )
    with np.load(output, allow_pickle=False) as f:
        assert f["fit_runs"][2, 0] == "e100c1"
        assert f["area_sd_m2"].shape == (3, 2, 1)
    source.write_text("\n".join([records[0], *records[2:]]))
    with pytest.raises(ValueError, match="every incidence"):
        build_response(source, output)
    source.write_text("\n".join(records).replace(",0.5", ",1.2"))
    with pytest.raises(ValueError, match="incidence"):
        build_response(source, output)


def test_angular_matrix_uses_the_same_channel_groups_for_every_incidence(tmp_path):
    path = tmp_path / "angle.npz"
    table = np.arange(18, dtype=float).reshape(3, 2, 3) * 1e-6

    def write(cosines):
        np.savez(path, energy_keV=[5, 700], edges_keV=[0, 100, 150, 200],
                 cosines=cosines, area_m2=table)

    write([-1, 0, 1])
    profile = DetectorSpec.from_response_npz(
        "probe", path, front_local=[0, 0, 3], energy_bin_edges_keV=[100, 200]
    )
    np.testing.assert_array_equal(profile.front_local, [0, 0, 1])
    np.testing.assert_allclose(profile.angular_area_m2_per_bin[:, :, 0], table[:, :, 1:].sum(-1))
    np.testing.assert_array_equal(profile.effective_area_m2_per_bin,
                                  profile.angular_area_m2_per_bin[-1])
    assert not profile.angular_area_m2_per_bin.flags.writeable
    with pytest.raises(ValueError, match="incident direction"):
        profile.effective_area_m2_at(100)
    with pytest.raises(ValueError, match="front_local"):
        DetectorSpec.from_response_npz("probe", path)
    with pytest.raises(ValueError, match="front_local"):
        DetectorSpec.from_response_npz("probe", path, front_local=[0, 0, 0])
    write([-1, 0.1, 1])
    with pytest.raises(ValueError, match="cosines"):
        DetectorSpec.from_response_npz("probe", path, front_local=[1, 0, 0])


@pytest.mark.parametrize(
    ("old", "bad", "message"),
    [
        ("front,a,fit", "back,a,fit", "incidence"),
        (",c,check", ",b,check", "overlap"),
        (",check,200", ",check,301", "does not cover"),
        (",fit,300", ",fit,100", "increasing"),
        (",20,0,100,85", ",20,0,99,85", "contiguous"),
        (",110,20", ",110.5,20", "integer"),
        (",0.02,10,20", ",0.02,0,20", "positive"),
        (",110,20", ",0,20", "positive net"),
    ],
)
def test_invalid_response_never_overwrites_result(tmp_path, old, bad, message):
    source = tmp_path / "input.csv"
    output = tmp_path / "response.npz"
    source.write_text(MEASURED.replace(old, bad))
    output.write_bytes(b"existing detector")
    with pytest.raises(ValueError, match=message):
        build_response(source, output)
    assert output.read_bytes() == b"existing detector"
