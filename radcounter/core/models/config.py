"""Versioned Pydantic scenario configuration."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from radcounter.core.environment.models import EnvironmentImportConfig


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EmissionLineConfig(StrictModel):
    energy_keV: float = Field(gt=0)
    photons_per_decay: float = Field(ge=0)


class IsotopeConfig(StrictModel):
    isotope_id: str = Field(min_length=1)
    emission_lines: tuple[EmissionLineConfig, ...] = Field(min_length=1)


class PointSourceConfig(StrictModel):
    source_id: str = Field(min_length=1)
    isotope_id: str = Field(min_length=1)
    position_world_m: tuple[float, float, float]
    activity_bq: float = Field(ge=0)
    enabled: bool = True
    hidden_from_estimator: bool = False


class DetectorConfig(StrictModel):
    detector_id: str = Field(min_length=1)
    energy_bin_edges_keV: tuple[float, ...] = Field(min_length=2)
    response_energy_keV: tuple[float, ...] = Field(min_length=2)
    effective_area_m2_per_bin: tuple[tuple[float, ...], ...] = Field(min_length=2)
    background_cps_per_bin: tuple[float, ...]
    dead_time_s: float = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def validate_dimensions(self) -> DetectorConfig:
        if tuple(sorted(self.energy_bin_edges_keV)) != self.energy_bin_edges_keV:
            raise ValueError("energy_bin_edges_keV must be increasing")
        if tuple(sorted(self.response_energy_keV)) != self.response_energy_keV:
            raise ValueError("response_energy_keV must be increasing")
        expected_bins = len(self.energy_bin_edges_keV) - 1
        if len(self.effective_area_m2_per_bin) != len(self.response_energy_keV) or any(
            len(row) != expected_bins for row in self.effective_area_m2_per_bin
        ):
            raise ValueError(
                "effective_area_m2_per_bin dimensions do not match response energies/bins"
            )
        if any(value < 0.0 for row in self.effective_area_m2_per_bin for value in row):
            raise ValueError("effective-area response must be nonnegative")
        if len(self.background_cps_per_bin) != len(self.energy_bin_edges_keV) - 1:
            raise ValueError("background_cps_per_bin must match energy bins")
        return self


class MeasurementPoseConfig(StrictModel):
    position_world_m: tuple[float, float, float]
    orientation_world_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    duration_s: float = Field(gt=0)


class RuntimeConfig(StrictModel):
    seed: int = Field(ge=0)
    output_directory: str = "outputs"


class EmissionCone(StrictModel):
    """Sample more launch directions here, preserving an isotropic source."""

    axis_world: tuple[float, float, float]
    half_angle_deg: float = Field(gt=0, lt=180)
    mixture_fraction: float = Field(default=0.4, gt=0, lt=1)

    @model_validator(mode="after")
    def check_axis(self) -> EmissionCone:
        length = math.hypot(*self.axis_world)
        if not math.isfinite(length) or length == 0:
            raise ValueError("importance cone axis must be finite and nonzero")
        return self


Density = Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)]


class PhotonDensities(StrictModel):
    """Bulk density in g/cm³ at fixed elemental composition."""

    air: Density | None = None
    water: Density | None = None
    concrete: Density | None = None
    aluminum: Density | None = None
    steel: Density | None = None
    lead: Density | None = None


class RadiationConfig(StrictModel):
    transport_backend: Literal["analytic", "embree"] = "analytic"
    scatter_model: Literal[
        "primary_only",
        "uncollided",
        "multiple_scatter",
        "reference_calibrated_optical_depth_buildup",
    ] = "primary_only"
    minimum_distance_m: float = Field(default=0.01, gt=0)
    scatter_histories: int = Field(default=4096, ge=1)
    scatter_workers: int = Field(default=4, ge=1)
    first_flight_bias: float = Field(default=0.0, ge=0, lt=1)
    rayleigh_samples: int = Field(default=0, ge=0, strict=True)
    paired_aperture: bool = Field(default=False, strict=True)
    separate_line_streams: bool = Field(default=False, strict=True)
    importance_cone: EmissionCone | None = None
    density_g_cm3: PhotonDensities | None = None
    local_bremsstrahlung: bool = False
    probe_radius_m: float = Field(default=0.038, ge=0)
    world_bounds_m: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None

    @model_validator(mode="after")
    def validate_transport(self) -> RadiationConfig:
        if self.density_g_cm3 is not None and self.scatter_model not in (
            "uncollided",
            "multiple_scatter",
        ):
            raise ValueError("density_g_cm3 requires uncollided or multiple_scatter")
        if (
            self.scatter_model in ("uncollided", "multiple_scatter")
            and self.transport_backend != "embree"
        ):
            raise ValueError(f"{self.scatter_model} requires transport_backend: embree")
        if self.scatter_model != "multiple_scatter":
            for key in (
                "local_bremsstrahlung", "first_flight_bias", "importance_cone", "rayleigh_samples",
                "paired_aperture", "separate_line_streams",
            ):
                if getattr(self, key):
                    raise ValueError(f"{key} requires multiple_scatter")
        if self.rayleigh_samples and not self.probe_radius_m:
            raise ValueError("rayleigh_samples requires a finite probe")
        if self.paired_aperture and not self.probe_radius_m:
            raise ValueError("paired_aperture requires a finite probe")
        return self


class ScenarioConfig(StrictModel):
    schema_version: Literal["1.0"]
    scenario_id: str = Field(min_length=1)
    runtime: RuntimeConfig
    radiation: RadiationConfig = RadiationConfig()
    environment: EnvironmentImportConfig | None = None
    isotopes: tuple[IsotopeConfig, ...] = Field(min_length=1)
    point_sources: tuple[PointSourceConfig, ...] = ()
    detector: DetectorConfig
    measurement_poses: tuple[MeasurementPoseConfig, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_references(self) -> ScenarioConfig:
        isotope_ids = {item.isotope_id for item in self.isotopes}
        if len(isotope_ids) != len(self.isotopes):
            raise ValueError("isotope_id values must be unique")
        source_ids = {item.source_id for item in self.point_sources}
        if len(source_ids) != len(self.point_sources):
            raise ValueError("source_id values must be unique")
        missing = {source.isotope_id for source in self.point_sources} - isotope_ids
        if missing:
            raise ValueError(f"source isotope references are missing: {sorted(missing)}")
        return self


def load_scenario(path: str | Path) -> ScenarioConfig:
    """Load and strictly validate a scenario YAML file."""

    scenario_path = Path(path).expanduser().resolve()
    with scenario_path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ValueError("scenario root must be a mapping")
    return ScenarioConfig.model_validate(raw)
