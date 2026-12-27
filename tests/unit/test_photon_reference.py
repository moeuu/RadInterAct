import math
from pathlib import Path

import pytest

from radcounter.core.radiation.data import load_material_data
from radcounter.validation.photon_reference import (
    PhotonReferenceCase,
    read_geant4_reference,
    reference_comparison_metrics,
    write_reference_inputs,
)

ROOT = Path(__file__).resolve().parents[2]


def test_independent_source_strength_does_not_change_with_detector_distance(tmp_path: Path) -> None:
    sources = []
    for distance in (1.0, 3.0):
        folder = tmp_path / str(distance)
        folder.mkdir()
        case = PhotonReferenceCase("normal", distance, "lead", 0.005, 45.0)
        scene, _ = write_reference_inputs(case, folder, seed=2, repository_root=ROOT)
        source = next(line for line in scene.read_text().splitlines() if line.startswith("SOURCE "))
        values = dict(item.split("=", 1) for item in source.split()[1:])
        acceptance = (1 - math.sqrt(1 - case.detector_radius_m**2)) / 2
        assert float(values["intensity_cps_1m"]) / acceptance == pytest.approx(
            case.source_activity_bq
        )
        sources.append(source)
    assert sources[0] == sources[1]


def test_air_reference_is_nonzero_and_integrity_checked() -> None:
    air = load_material_data(
        ROOT / "configs/materials/air.reference.yaml", required_status="authoritative_reference"
    )
    assert air.value.linear_attenuation_m_inv[6] == pytest.approx(0.009706275)


def test_reference_rejects_invalid_geometry() -> None:
    with pytest.raises(ValueError):
        PhotonReferenceCase("invalid", 1, "lead", 0.01, 90)


@pytest.fixture
def reference_response(tmp_path: Path) -> tuple[PhotonReferenceCase, Path, dict[str, str]]:
    case = PhotonReferenceCase("sparse", 1, "lead", 0.05, 0)
    scene, _ = write_reference_inputs(case, tmp_path, seed=2, repository_root=ROOT)
    scene_hash = scene.read_text().split("scene_hash=", 1)[1].split()[0]
    return (
        case,
        tmp_path / "response.txt",
        {
            "backend": "geant4",
            "engine_mode": "external",
            "native_action_seed": "2",
            "primary_emission_model": "independent_gamma_lines",
            "source_rate_model": "isotropic_emission_equivalent",
            "source_bias_mode": "analog",
            "transport_history_mode": "full_unit_weight",
            "secondary_transport_mode": "full_transport",
            "detector_scoring_mode": "incident_gamma_energy",
            "detector_fast_scoring_volume": "detector_assembly_entry",
            "detector_response_applied_in_native": "false",
            "scene_hash": scene_hash,
            "primary_sampling_fraction": "1",
            "primary_history_weight": "1",
            "background_cps": "0",
            "dead_time_tau_s": "0",
            "acquisition_window_s": "1",
            "detector_hit_events": "7",
            "num_primaries": "8500000",
            "transport_detected_counts_Cs-137": "7.000000",
            "transport_uncollided_primary_counts_Cs-137": "0.000000",
            "transport_interacted_primary_counts_Cs-137": "6.000000",
            "transport_secondary_counts_Cs-137": "1.000000",
        },
    )


@pytest.mark.parametrize("zero_total", [False, True])
def test_sparse_reference_keeps_zero_count_windows(reference_response, zero_total: bool) -> None:
    case, response, metadata = reference_response
    if zero_total:
        metadata = {name: value for name, value in metadata.items() if not name.endswith("Cs-137")}
        metadata["detector_hit_events"] = "0"
    response.write_text("".join(f"META {name}={value}\n" for name, value in metadata.items()))
    decoded = read_geant4_reference(response, case, seed=2, wall_time_s=1.0)
    assert decoded["primary_rate_interval"] == pytest.approx([0, 3.688879454])
    assert decoded["total_rate_cps"] == (0 if zero_total else 7)
    metrics = reference_comparison_metrics(decoded, {"primary_rate_cps": 1.0})
    assert metrics["primary_difference_cps"] == 1.0
    assert "primary_relative_error" not in metrics
    assert ("primary_model_relative_difference_from_total" in metrics) == (not zero_total)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("detector_hit_events", None),
        ("detector_hit_events", "5"),
        ("transport_uncollided_primary_counts_Cs-137", None),
        ("transport_uncollided_primary_counts_Cs-137", "nan"),
        ("transport_uncollided_primary_counts_Cs-137", "inf"),
        ("transport_uncollided_primary_counts_Cs-137", "0.5"),
        ("transport_secondary_counts_Cs-137", "2"),
        ("native_action_seed", "3"),
        ("acquisition_window_s", "2"),
    ],
)
def test_reference_rejects_inconsistent_raw_metadata(reference_response, name, value) -> None:
    case, response, metadata = reference_response
    if value is None:
        del metadata[name]
    else:
        metadata[name] = value
    response.write_text("".join(f"META {key}={value}\n" for key, value in metadata.items()))
    with pytest.raises(ValueError):
        read_geant4_reference(response, case, seed=2, wall_time_s=1.0)
