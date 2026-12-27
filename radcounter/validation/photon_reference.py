"""Independent Geant4 photon reference and matching Embree primary calculation.

The reference uses analog isotropic emission, full environmental secondary
transport, and an ideal gamma-entry counter. It does not fit a detector or a
material to RadInterAct output. Uncollided, interacted and secondary responses
remain separate. This benchmark is numerical validation, not laboratory data.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import trimesh
from scipy.stats import chi2

from radcounter.core.radiation.data import load_isotope_data, load_material_data
from radcounter.core.radiation.embree_native import EmbreeNativeScene, TriangleMesh
from radcounter.core.radiation.materials import MaterialTable


@dataclass(frozen=True, slots=True)
class PhotonReferenceCase:
    case_id: str
    distance_m: float
    slab_material: str
    slab_thickness_m: float
    slab_angle_deg: float
    source_activity_bq: float = 1e7
    detector_radius_m: float = 0.038
    slab_width_m: float = 2.0
    acquisition_s: float = 1.0

    def __post_init__(self) -> None:
        values = (
            self.distance_m,
            self.slab_thickness_m,
            self.slab_angle_deg,
            self.source_activity_bq,
            self.detector_radius_m,
            self.slab_width_m,
            self.acquisition_s,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("reference-case parameters must be finite")
        if (
            self.distance_m <= 4 * self.detector_radius_m
            or self.slab_thickness_m < 0
            or not 0 <= self.slab_angle_deg < 80
            or self.source_activity_bq <= 0
            or not 0 < self.detector_radius_m < 1.0
            or self.slab_width_m <= 0
            or self.acquisition_s <= 0
            or self.slab_material not in {"lead", "steel", "concrete"}
        ):
            raise ValueError("invalid independent photon-reference geometry")


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _line(tag: str, **fields: object) -> str:
    return tag + " " + " ".join(f"{name}={value}" for name, value in fields.items())


def write_reference_inputs(
    case: PhotonReferenceCase, directory: Path, *, seed: int, repository_root: Path
) -> tuple[Path, Path]:
    """Serialize the exact shared experiment geometry to the native reference."""

    isotope = load_isotope_data(
        repository_root / "configs/isotopes/cs137.yaml", required_status="authoritative_reference"
    )
    line = isotope.value.emission_lines[0]
    material = load_material_data(
        repository_root / f"configs/materials/{case.slab_material}.yaml",
        required_status="authoritative_reference",
    )
    geometry = asdict(case)
    radius = case.detector_radius_m
    reference_acceptance = 0.5 * (1.0 - math.sqrt(1.0 - radius * radius))
    # In the native isotropic_emission_equivalent mode this quantity is divided
    # by the constant 1-m spherical acceptance before photon emission. The
    # emitted mean is therefore A * yield * acquisition_s, independent of range.
    native_source_scale = case.source_activity_bq * reference_acceptance
    source_description = {"position_m": [0, 0, 0], "activity_bq": case.source_activity_bq}
    rows = [
        _line(
            "SCENE",
            scene_hash=_digest(geometry),
            surface_source_contract_sha256=_digest(source_description),
            nuclide_catalog_sha256=_digest(
                {"isotope_id": isotope.data_id, "emission_lines": [
                    asdict(emission) for emission in isotope.value.emission_lines
                ]}
            ),
            usd_path="-",
            room_x=20,
            room_y=20,
            room_z=20,
        ),
        _line(
            "DETECTOR",
            crystal_radius_m=radius,
            crystal_length_m=2 * radius,
            housing_thickness_m=0.000001,
            crystal_shape="sphere",
            crystal_material="cebr3",
            housing_material="air",
        ),
        _line(
            "NUCLIDE",
            isotope="Cs-137",
            atomic_number=55,
            mass_number=137,
            geant4_excitation_keV=0,
            half_life_s=947296036.8,
            prompt_cascade_model="geant4_radioactive_decay",
        ),
        _line(
            "GAMMA",
            isotope="Cs-137",
            line_index=0,
            energy_keV=line.energy_keV,
            photons_per_decay=line.photons_per_decay,
        ),
        _line(
            "TRANSPORT_GAMMA",
            isotope="Cs-137",
            line_index=0,
            energy_keV=line.energy_keV,
            relative_weight=line.photons_per_decay,
        ),
        _line(
            "SOURCE",
            isotope="Cs-137",
            x=0,
            y=0,
            z=0,
            intensity_cps_1m=native_source_scale,
            anchor_x=0,
            anchor_y=0,
            anchor_z=0,
        ),
    ]
    if case.slab_thickness_m > 0:
        angle = math.radians(case.slab_angle_deg)
        preset = "iron" if case.slab_material == "steel" else case.slab_material
        density = float(material.provenance["density_g_cm3"])
        rows.append(
            _line(
                "VOLUME",
                path="/Reference/Slab",
                shape="box",
                tx=case.distance_m / 2,
                ty=0,
                tz=0,
                qw=math.cos(angle / 2),
                qx=0,
                qy=0,
                qz=math.sin(angle / 2),
                material_name=preset,
                density_g_cm3=density,
                preset_name=preset,
                transport_group="slab",
                transport_mode="geant4",
                sx=case.slab_thickness_m,
                sy=case.slab_width_m,
                sz=case.slab_width_m,
                radius_m="-",
            )
        )
    scene = directory / "scene.txt"
    scene.write_text("\n".join(rows) + "\n")
    request = directory / "request.txt"
    action = {"seed": seed, "distance_m": case.distance_m, "duration_s": case.acquisition_s}
    poses = [
        f"POSE kind={kind} x={case.distance_m:.17g} y=0 z=0 qw=1 qx=0 qy=0 qz=0"
        for kind in ("detector", "fe", "pb")
    ]
    request.write_text(
        f"STEP step_id=1 dwell_time_s={case.acquisition_s:.17g} seed={seed} "
        "shield_pose_contract_id=spherical_octant_axis_aligned_incoming_index_v2 "
        "shield_pose_contract_sha256="
        "11b577827237d1ade1ee949849d54adb0ed59370d6af38f81d5a77e80c15f051 "
        "native_action_contract_id=geant4_native_action_identity_v1 "
        f"native_action_sha256={_digest(action)} "
        "fe_orientation_index=7 pb_orientation_index=7\n" + "\n".join(poses) + "\n"
    )
    return scene, request


def run_geant4_reference(
    case: PhotonReferenceCase,
    directory: Path,
    *,
    seed: int,
    repository_root: Path,
    executable: Path,
    threads: int = 4,
    timeout_s: float = 1200,
) -> dict[str, object]:
    """Run true analog photon histories and retain the input and output files."""

    directory.mkdir(parents=True, exist_ok=False)
    scene, request = write_reference_inputs(
        case, directory, seed=seed, repository_root=repository_root
    )
    response = directory / "response.txt"
    command = [
        str(executable),
        "--scene",
        str(scene),
        "--request",
        str(request),
        "--response",
        str(response),
        "--threads",
        str(threads),
        "--dead-time-tau-s",
        "0",
        "--background-cps",
        "0",
        "--source-rate-model",
        "isotropic_emission_equivalent",
        "--source-bias-mode",
        "analog",
        "--detector-scoring-mode",
        "incident_gamma_energy",
        "--secondary-transport-mode",
        "full_transport",
        "--primary-sampling-fraction",
        "1",
    ]
    (directory / "invocation.json").write_text(
        json.dumps({"argv": command, "case": asdict(case), "seed": seed}, indent=2) + "\n"
    )
    started = time.perf_counter()
    with (directory / "runtime.log").open("wb") as log:
        completed = subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=dict(os.environ),
            timeout=timeout_s,
            check=False,
        )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Geant4 reference failed (exit {completed.returncode}); "
            f"see {directory / 'runtime.log'}"
        )
    return read_geant4_reference(
        response, case, seed=seed, wall_time_s=time.perf_counter() - started
    )


def _reference_count(metadata: dict[str, str], name: str) -> int:
    value = float(metadata.get(name, "nan"))
    if not value.is_integer() or value < 0:
        raise ValueError(f"independent reference has an invalid unit-weight count: {name}")
    return int(value)


def read_geant4_reference(
    response: Path, case: PhotonReferenceCase, *, seed: int, wall_time_s: float
) -> dict[str, object]:
    """Decode a raw analog response from a new or retained realization."""

    if not math.isfinite(wall_time_s) or wall_time_s < 0:
        raise ValueError("independent reference has invalid wall time")
    metadata = {}
    for row in response.read_text().splitlines():
        if row.startswith("META "):
            name, value = row[5:].split("=", 1)
            if not name or name in metadata:
                raise ValueError(f"independent reference has invalid or repeated metadata: {name}")
            metadata[name] = value
    for name, expected in {
        "backend": "geant4",
        "engine_mode": "external",
        "native_action_seed": str(seed),
        "primary_emission_model": "independent_gamma_lines",
        "source_rate_model": "isotropic_emission_equivalent",
        "source_bias_mode": "analog",
        "transport_history_mode": "full_unit_weight",
        "secondary_transport_mode": "full_transport",
        "detector_scoring_mode": "incident_gamma_energy",
        "detector_fast_scoring_volume": "detector_assembly_entry",
        "detector_response_applied_in_native": "false",
        "scene_hash": _digest(asdict(case)),
    }.items():
        if metadata.get(name) != expected:
            raise ValueError(f"independent reference has incompatible {name}")
    for name, expected in {
        "primary_sampling_fraction": 1.0,
        "primary_history_weight": 1.0,
        "background_cps": 0.0,
        "dead_time_tau_s": 0.0,
        "acquisition_window_s": case.acquisition_s,
    }.items():
        if float(metadata.get(name, "nan")) != expected:
            raise ValueError(f"independent reference has incompatible {name}")

    entries = _reference_count(metadata, "detector_hit_events")
    histories = _reference_count(metadata, "num_primaries")
    count_fields = (
        "transport_detected_counts_Cs-137",
        "transport_uncollided_primary_counts_Cs-137",
        "transport_interacted_primary_counts_Cs-137",
        "transport_secondary_counts_Cs-137",
    )
    # The sidecar omits the complete isotope breakdown when there are no hits.
    if entries == 0 and all(name not in metadata for name in count_fields):
        total = primary = interacted = secondary = 0
    else:
        total, primary, interacted, secondary = (
            _reference_count(metadata, name) for name in count_fields
        )
    if total != entries or total != primary + interacted + secondary or primary > histories:
        raise ValueError("independent reference count totals do not agree")
    confidence = 0.95

    def interval(count: float) -> list[float]:
        alpha = 1 - confidence
        lower = 0.0 if count == 0 else float(chi2.ppf(alpha / 2, 2 * count)) / 2
        upper = float(chi2.ppf(1 - alpha / 2, 2 * (count + 1))) / 2
        return [lower / case.acquisition_s, upper / case.acquisition_s]

    return {
        "primary_rate_cps": primary / case.acquisition_s,
        "total_rate_cps": total / case.acquisition_s,
        "nonprimary_rate_cps": (total - primary) / case.acquisition_s,
        "primary_rate_interval": interval(primary),
        "total_rate_interval": None,
        "primary_interval_method": "garwood_poisson_thinning",
        "total_interval_method": "independent_seed_replication_required",
        "wall_time_s": wall_time_s,
        "metadata": metadata,
        "evidence_class": "independent_transport_reference",
        "detector_model": "ideal_gamma_entry_counter",
    }


def reference_comparison_metrics(
    reference: dict[str, object], prediction: dict[str, float]
) -> dict[str, float]:
    """Compare rates and report relative differences where they are defined."""

    metrics = {
        f"reference_{name}": float(reference[name])
        for name in ("primary_rate_cps", "total_rate_cps", "nonprimary_rate_cps", "wall_time_s")
    }
    metrics.update({f"embree_{name}": value for name, value in prediction.items()})
    predicted = prediction["primary_rate_cps"]
    primary = metrics["reference_primary_rate_cps"]
    total = metrics["reference_total_rate_cps"]
    metrics["primary_difference_cps"] = predicted - primary
    if primary > 0:
        metrics["primary_relative_error"] = (predicted - primary) / primary
    if total > 0:
        metrics["primary_model_relative_difference_from_total"] = (predicted - total) / total
    return metrics


def embree_primary_prediction(
    case: PhotonReferenceCase, *, repository_root: Path
) -> dict[str, float]:
    """Trace the same finite slab with Embree and authoritative NIST tables."""

    isotope = load_isotope_data(
        repository_root / "configs/isotopes/cs137.yaml", required_status="authoritative_reference"
    )
    line = isotope.value.emission_lines[0]
    air = load_material_data(
        repository_root / "configs/materials/air.reference.yaml",
        required_status="authoritative_reference",
    ).value
    material = load_material_data(
        repository_root / f"configs/materials/{case.slab_material}.yaml",
        required_status="authoritative_reference",
    ).value
    energy = np.array([line.energy_keV])
    material_table = MaterialTable((air, material))
    mu_air = float(material_table.attenuation_m_inv("air", energy)[0])
    mu_slab = float(material_table.attenuation_m_inv(case.slab_material, energy)[0])
    scene = EmbreeNativeScene()
    if case.slab_thickness_m > 0:
        mesh = trimesh.creation.box(
            extents=[case.slab_thickness_m, case.slab_width_m, case.slab_width_m]
        )
        transform = trimesh.transformations.rotation_matrix(
            math.radians(case.slab_angle_deg), [0, 0, 1]
        )
        transform[0, 3] = case.distance_m / 2
        scene.add_mesh(
            TriangleMesh(
                np.asarray(mesh.vertices),
                np.asarray(mesh.faces, dtype=np.uint32),
                0,
                mesh_id="reference-slab",
                world_transform=transform,
            )
        )
    scene.commit()
    started = time.perf_counter()
    paths = scene.trace_path_lengths(
        np.array([[0.0, 0.0, 0.0]]), np.array([[case.distance_m, 0.0, 0.0]])
    )
    slab_path = float(np.sum(paths))
    transmission = math.exp(-mu_slab * slab_path - mu_air * (case.distance_m - slab_path))
    geometric_area = math.pi * case.detector_radius_m**2
    expected = (
        case.source_activity_bq
        * line.photons_per_decay
        * geometric_area
        / (4 * math.pi * case.distance_m**2)
        * transmission
    )
    return {
        "primary_rate_cps": expected,
        "slab_path_m": slab_path,
        "transmission": transmission,
        "trace_and_project_s": time.perf_counter() - started,
        "mu_slab_m_inv": mu_slab,
        "mu_air_m_inv": mu_air,
    }
