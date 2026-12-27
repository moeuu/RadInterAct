from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from radcounter.core.treatment import load_treatment_material_model

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "configs/decontamination/concrete_surface.synthetic.yaml"


def test_treatment_material_is_versioned_and_material_specific() -> None:
    model = load_treatment_material_model(
        MODEL_PATH,
        expected_substrate_material_id="concrete",
    )
    assert model.status == "synthetic_validation_only"
    assert model.dry_contact.rate_constant_s_inv == pytest.approx(0.9)
    assert model.water_jet.removal_coefficient_m2_per_l == pytest.approx(0.8)


def test_treatment_material_checks_status_and_substrate() -> None:
    assert load_treatment_material_model(
        MODEL_PATH, expected_file_sha256="stale legacy checksum"
    ).substrate_material_id == "concrete"
    with pytest.raises(ValueError, match="does not satisfy"):
        load_treatment_material_model(
            MODEL_PATH,
            required_status="experimentally_calibrated",
        )
    with pytest.raises(ValueError, match="does not match"):
        load_treatment_material_model(
            MODEL_PATH,
            expected_substrate_material_id="steel",
        )


def test_synthetic_definition_date_does_not_assert_physical_measurement(tmp_path):
    payload = yaml.safe_load(MODEL_PATH.read_text())
    payload["provenance"].pop("measured_date", None)
    payload["provenance"]["parameter_definition_date"] = "2026-11-17"
    path = tmp_path / "synthetic.yaml"
    path.write_text(yaml.safe_dump(payload))
    synthetic = load_treatment_material_model(path)
    assert synthetic.provenance.measured_date == ""
    assert synthetic.provenance.parameter_definition_date == "2026-11-17"
    payload["status"] = "experimentally_calibrated"
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError, match="requires a measured_date"):
        load_treatment_material_model(path)


def test_low_efficiency_fixture_has_explicit_synthetic_provenance():
    path = ROOT / "configs/decontamination/concrete_surface.low_efficiency.synthetic.yaml"
    model = load_treatment_material_model(path)
    assert model.status == "synthetic_validation_only"
    assert model.provenance.measured_date == ""
    assert model.provenance.parameter_definition_date
