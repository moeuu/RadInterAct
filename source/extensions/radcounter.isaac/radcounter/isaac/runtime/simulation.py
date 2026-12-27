"""Executable radiation runtime backed by a live USD stage and Embree."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from radcounter.isaac.runtime.scene_prim_index import RadiationPrimIndex
from radcounter.isaac.usd.streaming_runtime import LargeEnvironmentRuntime, RadiationTileLease

from radcounter.core.models.radiation import DetectorSpec, DirectionalDetectorSpec, MaterialSpec
from radcounter.core.radiation.backend import PathLengthBatch
from radcounter.core.radiation.materials import MaterialTable, interpolate_attenuation_m_inv
from radcounter.core.radiation.multiple_scatter import MultipleScatterModel
from radcounter.core.radiation.partial_cache import segment_indices_in_bounds
from radcounter.core.radiation.sampling import sample_surface_triangles
from radcounter.core.radiation.scatter import (
    PhotonBuildupModel,
    PrimaryOnlyPhotonModel,
    ReferenceCalibratedBuildupModel,
    load_buildup_data,
)
from radcounter.core.scene import SurfaceActivityMap, VolumeActivityMap, resolve_asset_uri

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
MeshVertices = NDArray[np.float32 | np.float64]
MeshTriangles = NDArray[np.uint32 | np.int64]
MaterialSignature = tuple[str, str, float, float]
_NATIVE_ROUNDOFF = 8 * np.finfo(np.float32).eps


@dataclass(frozen=True, slots=True)
class RuntimeLine:
    energy_keV: float
    yield_per_decay: float


# The simulator and the public forward model must use the same channel
# definitions, interpolation and validation for a given calibration.
RuntimeDetector = DetectorSpec


def _runtime_detector(detector_id: str, spec: Mapping[str, Any], directory: Path) -> DetectorSpec:
    if "response_npz" in spec:
        if any(k in spec for k in (
            "response_energy_keV", "effective_area_m2_per_bin", "angular_area_m2_per_bin"
        )):
            raise ValueError("choose one detector response, inline or response_npz")
        return DetectorSpec.from_response_npz(
            detector_id,
            directory / spec["response_npz"],
            energy_bin_edges_keV=spec.get("energy_bin_edges_keV"),
            background_cps_per_bin=spec["background_cps_per_bin"],
            dead_time_s=float(spec["dead_time_s"]),
            front_local=spec.get("front_local"),
        )
    if "front_local" in spec or "angular_area_m2_per_bin" in spec:
        raise ValueError("a directional counter requires response_npz and front_local")
    return DetectorSpec(
        detector_id,
        spec["energy_bin_edges_keV"],
        spec["response_energy_keV"],
        spec["effective_area_m2_per_bin"],
        spec["background_cps_per_bin"],
        float(spec["dead_time_s"]),
    )


@dataclass(frozen=True, slots=True)
class RuntimeSource:
    prim_path: str
    isotope_id: str
    source_type: str
    positions_m: FloatArray
    activity_bq: FloatArray
    element_indices: IntArray
    hidden_from_estimator: bool

    def __post_init__(self) -> None:
        positions = np.asarray(self.positions_m, dtype=np.float64)
        activity = np.asarray(self.activity_bq, dtype=np.float64)
        elements = np.asarray(self.element_indices, dtype=np.int64)
        if not self.prim_path.startswith("/") or not self.isotope_id:
            raise ValueError("runtime source requires an absolute prim path and isotope ID")
        if self.source_type not in {"point", "surface", "volume"}:
            raise ValueError(f"unsupported runtime source type: {self.source_type!r}")
        if positions.ndim != 2 or positions.shape[1:] != (3,) or len(positions) == 0:
            raise ValueError("runtime source positions must have nonempty shape (N, 3)")
        if activity.shape != (len(positions),) or elements.shape != (len(positions),):
            raise ValueError("runtime source activity/elements must match its sample count")
        if (
            not np.all(np.isfinite(positions))
            or not np.all(np.isfinite(activity))
            or np.any(activity < 0.0)
            or np.any(elements < -1)
        ):
            raise ValueError("runtime source samples must be finite and nonnegative")
        object.__setattr__(self, "positions_m", positions)
        object.__setattr__(self, "activity_bq", activity)
        object.__setattr__(self, "element_indices", elements)

    @property
    def total_activity_bq(self) -> float:
        return float(np.sum(self.activity_bq))


@dataclass(frozen=True, slots=True)
class DetectorLocation:
    prim_path: str
    detector_id: str
    position_m: FloatArray
    front_world: FloatArray | None = None


def _evaluation_fronts(
    detector: DetectorSpec, positions: FloatArray, fronts_world: FloatArray | None
) -> Sequence[FloatArray | None]:
    """Virtual stations have identity transforms unless given explicit world axes."""
    if not isinstance(detector, DirectionalDetectorSpec):
        if fronts_world is not None:
            raise ValueError("fronts_world requires a directional detector")
        return [None] * len(positions)
    if fronts_world is None:
        return np.broadcast_to(detector.front_local, positions.shape)
    fronts = np.asarray(fronts_world, dtype=float)
    if fronts.shape != positions.shape:
        raise ValueError("each virtual probe requires one front direction")
    lengths = np.linalg.norm(fronts, axis=1)
    if np.any(lengths == 0) or not np.isfinite(lengths).all():
        raise ValueError("invalid front direction for a virtual probe")
    return fronts / lengths[:, None]


@dataclass(frozen=True, slots=True)
class MeasurementRecord:
    detector_path: str
    detector_id: str
    duration_s: float
    energy_bin_edges_keV: FloatArray
    expected_rate_cps_per_bin: FloatArray
    counts_per_bin: IntArray
    buildup_model_name: str = "primary_only"
    started_sim_s: float | None = None
    completed_sim_s: float | None = None
    integration_rule: str = "stationary_snapshot"
    public_exposure: PublicExposure | None = None

    @property
    def expected_rate_cps(self) -> float:
        return float(np.sum(self.expected_rate_cps_per_bin))

    @property
    def counts(self) -> int:
        return int(np.sum(self.counts_per_bin))

    @property
    def measured_rate_cps(self) -> float:
        return self.counts / self.duration_s

    def as_dict(self) -> dict[str, object]:
        return {
            "detector_path": self.detector_path,
            "detector_id": self.detector_id,
            "duration_s": self.duration_s,
            "expected_rate_cps": self.expected_rate_cps,
            "counts": self.counts,
            "measured_rate_cps": self.measured_rate_cps,
            "energy_bin_edges_keV": self.energy_bin_edges_keV.tolist(),
            "expected_rate_cps_per_bin": self.expected_rate_cps_per_bin.tolist(),
            "counts_per_bin": self.counts_per_bin.tolist(),
            "buildup_model_name": self.buildup_model_name,
            "started_sim_s": self.started_sim_s,
            "completed_sim_s": self.completed_sim_s,
            "integration_rule": self.integration_rule,
        }


@dataclass(frozen=True, slots=True)
class RuntimeSpectrumPrediction:
    """Auditable primary, corrected, background, and electronics components."""

    total_cps_per_bin: FloatArray
    primary_cps_per_bin: FloatArray
    corrected_source_cps_per_bin: FloatArray
    background_cps_per_bin: FloatArray
    live_fraction: float
    buildup_model_name: str


@dataclass(frozen=True, slots=True)
class RuntimePublicResponse:
    """Truth-independent source templates evaluated through the live scene."""

    detector_paths: tuple[str, ...]
    source_paths: tuple[str, ...]
    source_positions_world_m: FloatArray
    source_rate_cps_per_bq: FloatArray
    background_rate_cps: FloatArray
    dead_time_s: FloatArray
    template_kinds: tuple[str, ...]

    def __post_init__(self) -> None:
        detector_count = len(self.detector_paths)
        source_count = len(self.source_paths)
        positions = np.asarray(self.source_positions_world_m, dtype=np.float64)
        response = np.asarray(self.source_rate_cps_per_bq, dtype=np.float64)
        background = np.asarray(self.background_rate_cps, dtype=np.float64)
        dead_time = np.asarray(self.dead_time_s, dtype=np.float64)
        if (
            positions.shape != (source_count, 3)
            or response.shape != (detector_count, source_count)
            or background.shape != (detector_count,)
            or dead_time.shape != (detector_count,)
            or len(self.template_kinds) != source_count
            or len(set(self.detector_paths)) != detector_count
            or len(set(self.source_paths)) != source_count
            or not np.all(np.isfinite(positions))
            or not np.all(np.isfinite(response))
            or not np.all(np.isfinite(background))
            or not np.all(np.isfinite(dead_time))
            or np.any(response < 0.0)
            or np.any(background < 0.0)
            or np.any(dead_time < 0.0)
        ):
            raise ValueError("public response dimensions or values are invalid")
        object.__setattr__(self, "source_positions_world_m", positions)
        object.__setattr__(self, "source_rate_cps_per_bq", response)
        object.__setattr__(self, "background_rate_cps", background)
        object.__setattr__(self, "dead_time_s", dead_time)


@dataclass(frozen=True, slots=True)
class PublicExposure:
    """Time weights and per-Bq public kernels, with no inventory or expected counts."""

    response: RuntimePublicResponse
    start_s: float
    end_s: float
    durations_s: FloatArray
    kernels: FloatArray


class _ExposureSampler:
    """Use the same quadrature as the counter, including a partially used last step."""

    def __init__(self, paths: Sequence[str], start: float, end: float) -> None:
        self.paths = paths
        self.start = self.previous = start
        self.end = end
        self.kernels: list[FloatArray] = []
        self.weights: list[float] = []
        self.response: RuntimePublicResponse | None = None
        self.pose: tuple | None = None

    def sample(self, sim: IsaacRadiationSimulation, t: float, changed: bool) -> None:
        # A rotation affects the final flight even when the detector
        # position and every material mesh remain unchanged.
        pose = (
            # Another acquisition can already have synchronized the same
            # tick. Its commit still invalidates our last unit response.
            sim.transport.geometry_revision if isinstance(sim.transport, NativeStageTransport)
            else None,
            tuple(
                (d.prim_path, d.detector_id, d.position_m.tobytes(),
                 None if d.front_world is None else d.front_world.tobytes())
                for d in sim.detectors if d.prim_path in self.paths
            ),
            tuple(
                (s.prim_path, s.isotope_id, s.positions_m.tobytes(), s.element_indices.tobytes())
                for s in (*sim.sources, *sim.point_hypotheses.values())
                if not s.hidden_from_estimator
            ),
        )
        old = len(self.weights) - 1
        if changed or pose != self.pose:
            current = sim.public_source_response(detector_paths=self.paths)
            prior = self.response
            if prior is not None and (
                current.source_paths != prior.source_paths
                or current.detector_paths != prior.detector_paths
                or current.template_kinds != prior.template_kinds
                or not np.array_equal(current.dead_time_s, prior.dead_time_s)
                or not np.array_equal(current.background_rate_cps, prior.background_rate_cps)
            ):
                raise ValueError("public basis or electronics changed during the window")
            if not self.kernels or not np.array_equal(
                current.source_rate_cps_per_bq, self.kernels[-1]
            ):
                self.kernels.append(current.source_rate_cps_per_bq)
                self.weights.append(0.0)
            self.response, self.pose = current, pose
        if old >= 0:
            elapsed = min(t, self.end) - self.previous
            right = 0.5 * elapsed**2 / (t - self.previous)
            self.weights[old] += elapsed - right
            self.weights[-1] += right
        self.previous = t

    def finish(self) -> PublicExposure:
        if self.response is None or self.previous < self.end:
            raise ValueError("public response did not span the observation window")
        weights = np.asarray(self.weights)
        kernels = np.stack(self.kernels)
        mean = kernels[0] if len(weights) == 1 else np.average(kernels, axis=0, weights=weights)
        return PublicExposure(
            replace(self.response, source_rate_cps_per_bq=mean),
            self.start, self.end, weights, kernels,
        )


@dataclass(frozen=True, slots=True)
class RuntimeConfiguration:
    materials: Mapping[str, tuple[FloatArray, FloatArray]]
    isotopes: Mapping[str, tuple[RuntimeLine, ...]]
    detectors: Mapping[str, RuntimeDetector]
    duration_s: float
    minimum_distance_m: float
    seed: int
    buildup_model: PhotonBuildupModel = PrimaryOnlyPhotonModel()
    direct_fit: bool = False

    def __post_init__(self) -> None:
        if self.direct_fit and (
            not isinstance(self.buildup_model, MultipleScatterModel)
            or self.buildup_model.uncollided_only
        ):
            raise ValueError("direct_fit needs a multiple_scatter detector")
        if not isinstance(self.buildup_model, MultipleScatterModel) and any(
            isinstance(d, DirectionalDetectorSpec) for d in self.detectors.values()
        ):
            raise ValueError("a directional detector needs uncollided or multiple_scatter")

    @property
    def photon_settings(self) -> dict[str, Any]:
        if isinstance(self.buildup_model, MultipleScatterModel):
            settings = self.buildup_model.settings
            if self.direct_fit:
                settings["public_transport"] = "uncollided"
            return settings
        return {"mode": self.buildup_model.model_name}

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        *,
        photon_transport: str | None = None,
        scatter_histories: int | None = None,
    ) -> RuntimeConfiguration:
        config_path = Path(path).expanduser().resolve()
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != 2:
            raise ValueError("radiation runtime configuration requires schema_version 2")
        materials = {
            material_id: (
                np.asarray(spec["energy_keV"], dtype=np.float64),
                np.asarray(spec["mu_m_inv"], dtype=np.float64),
            )
            for material_id, spec in payload["materials"].items()
        }
        isotopes = {
            isotope_id: tuple(
                RuntimeLine(float(line["energy_keV"]), float(line["yield_per_decay"]))
                for line in spec["lines"]
            )
            for isotope_id, spec in payload["isotopes"].items()
        }
        detectors = {
            detector_id: _runtime_detector(detector_id, spec, config_path.parent)
            for detector_id, spec in payload["detectors"].items()
        }
        measurement = payload["measurement"]
        buildup_payload = payload.get("photon_buildup")
        if not isinstance(buildup_payload, Mapping):
            raise ValueError("radiation runtime configuration requires photon_buildup")
        configured = str(buildup_payload.get("mode", ""))
        mode = photon_transport if photon_transport is not None else configured
        if scatter_histories is not None and mode != "multiple_scatter":
            raise ValueError("scatter_histories requires multiple_scatter transport")
        if mode == "primary_only":
            buildup_model: PhotonBuildupModel = PrimaryOnlyPhotonModel()
        elif mode in ("uncollided", "multiple_scatter"):
            options = dict(buildup_payload) if mode == configured else {}
            options.pop("mode", None)
            if mode != configured and configured in ("uncollided", "multiple_scatter"):
                for key in (
                    "workers",
                    "probe_radius_m",
                    "world_bounds_m",
                    "cache_mib",
                    "density_g_cm3",
                ):
                    if key in buildup_payload:
                        options[key] = buildup_payload[key]
            if scatter_histories is not None:
                options["histories"] = scatter_histories
            try:
                buildup_model = MultipleScatterModel(
                    uncollided_only=mode == "uncollided", **options
                )
            except TypeError as exc:
                raise ValueError(f"invalid {mode} configuration: {exc}") from exc
        elif mode == "reference_calibrated_optical_depth_buildup":
            data_path = Path(str(buildup_payload.get("data_path", "")))
            if not data_path.is_absolute():
                data_path = (config_path.parent / data_path).resolve()
            required_status = (
                None
                if payload.get("physics_data_class") == "synthetic_validation_only"
                else "reference_calibrated_correction"
            )
            loaded_buildup = load_buildup_data(
                data_path,
                required_status=required_status,
            )
            material_table = MaterialTable(
                tuple(
                    MaterialSpec(material_id, energy, attenuation)
                    for material_id, (energy, attenuation) in materials.items()
                )
            )
            buildup_model = ReferenceCalibratedBuildupModel(
                material_table,
                loaded_buildup.surfaces,
            )
        else:
            raise ValueError(f"unsupported photon_buildup mode: {mode!r}")
        return cls(
            materials=materials,
            isotopes=isotopes,
            detectors=detectors,
            duration_s=float(measurement["duration_s"]),
            minimum_distance_m=float(measurement["minimum_distance_m"]),
            seed=int(measurement["seed"]),
            buildup_model=buildup_model,
        )


@dataclass(slots=True)
class _GeometryRecord:
    prim_path: str
    geometry_id: int
    local_vertices: MeshVertices
    local_triangles: MeshTriangles
    world_transform: FloatArray
    world_bounds: tuple[FloatArray, FloatArray]
    material_signature: MaterialSignature


@dataclass(frozen=True, slots=True)
class _TransportDefinition:
    prim_path: str
    local_vertices: MeshVertices
    local_triangles: MeshTriangles
    world_transform: FloatArray
    material_signature: MaterialSignature


@dataclass(slots=True)
class _CachedRayPaths:
    origins: FloatArray
    targets: FloatArray
    path_lengths: FloatArray
    geometry_revision: int

    @property
    def nbytes(self) -> int:
        return self.origins.nbytes + self.targets.nbytes + self.path_lengths.nbytes


def _ensure_material_columns(paths: FloatArray, material_count: int) -> FloatArray:
    """Pad native path lengths for configured materials absent from the current stage."""

    values = np.asarray(paths, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("native path lengths must be a two-dimensional array")
    if values.shape[1] > material_count:
        raise ValueError(
            f"native scene returned {values.shape[1]} material columns for "
            f"{material_count} configured materials"
        )
    if values.shape[1] == material_count:
        return values
    return np.pad(values, ((0, 0), (0, material_count - values.shape[1])))


class NativeStageTransport:
    """Mirror attenuation geometry from USD into the native Embree scene."""

    _ray_cache_budget_bytes = 128 * 1024**2
    _ray_cache_entry_limit = 4096

    _local_mesh_attributes = frozenset(
        {
            "points",
            "faceVertexCounts",
            "faceVertexIndices",
            "orientation",
            "holeIndices",
            "rad:material:mode",  # solid and thin sheet handle USD holes differently
            "size",
            "radius",
            "height",
            "axis",
            "rad:transport:radialSegments",
            "rad:transport:polarSegments",
        }
    )

    def __init__(self, stage: Any, config: RuntimeConfiguration) -> None:
        native = importlib.import_module("_radcounter_embree")
        self._stage = stage
        self._config = config
        self.streaming_runtime = LargeEnvironmentRuntime.discover(stage)
        self._streaming_revision = (
            0 if self.streaming_runtime is None else self.streaming_runtime.physics_revision
        )
        self._local_meshes: dict[str, tuple[MeshVertices, MeshTriangles]] = {}
        self._material_signatures: dict[str, MaterialSignature] = {}
        self._pending_geometry: set[str] = set()
        self._under_transform: dict[str, list[Any]] = {}
        self._rigid_prims: tuple[Any, ...] = ()
        self._prim_index = RadiationPrimIndex(
            stage,
            on_change=partial(
                self._invalidate_geometry_inputs,
                self._local_meshes,
                self._material_signatures,
                self._pending_geometry,
            ),
        )
        self._material_ids = tuple(config.materials)
        self._material_index = {name: index for index, name in enumerate(self._material_ids)}
        self._scene = native.EmbreeTransportScene()
        self._geometry: dict[str, _GeometryRecord] = {}
        self._ray_cache: OrderedDict[bytes, _CachedRayPaths] = OrderedDict()
        self._ray_cache_bytes = 0
        self._geometry_revision = 0
        self._ray_cache_changes: deque[list[tuple[FloatArray, FloatArray]]] = deque(maxlen=16)
        self.latest_photon_edit: tuple[int, int, tuple] | None = None
        self._statistics = {
            "native_trace_calls": 0,
            "traced_rays": 0,
            "cache_hits": 0,
            "selectively_patched_rays": 0,
        }
        self._build()

    @property
    def geometry_revision(self) -> int:
        return self._geometry_revision

    def photon_scene(self) -> tuple[Any, tuple[str, ...]]:
        """A scattering path can visit tiles away from every direct ray."""
        if self._scene is None:
            raise RuntimeError("synchronize the scene after the failed geometry update")
        stream = self.streaming_runtime
        if stream is not None:
            levels = stream.loaded_tiles
            if (len(levels) != len(stream.index.tiles) or any(levels.values())
                    or self._streaming_revision != stream.physics_revision):
                raise ValueError("multiple scattering requires fully resident LOD0 geometry")
        return self._scene, self._material_ids

    @property
    def geometry_paths(self) -> tuple[str, ...]:
        return tuple(self._geometry)

    @property
    def statistics(self) -> Mapping[str, int]:
        return {
            **self._statistics,
            **(
                {f"scatter_{k}": v for k, v in self._config.buildup_model.statistics.items()}
                if isinstance(self._config.buildup_model, MultipleScatterModel)
                else {}
            ),
            "ray_cache_entries": len(self._ray_cache),
            "ray_cache_payload_bytes": self._ray_cache_bytes,
        }

    @staticmethod
    def _attribute(prim: Any, name: str, default: object = None) -> object:
        attr = prim.GetAttribute(name)
        if not attr or not attr.HasAuthoredValueOpinion():
            return default
        value = attr.Get()
        return default if value is None else value

    @staticmethod
    def _world_transform(
        prim: Any, xform_cache: Any, previous: FloatArray | None = None
    ) -> FloatArray:
        matrix = np.asarray(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        transform = matrix.T
        if previous is not None and np.array_equal(transform, previous):
            return previous
        if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
            raise ValueError(f"invalid world transform for {prim.GetPath()}")
        if np.max(np.abs(transform[3] - [0.0, 0.0, 0.0, 1.0])) > 1.0e-12:
            raise ValueError(f"world transform must be affine for {prim.GetPath()}")
        determinant = float(np.linalg.det(transform[:3, :3]))
        if abs(determinant) <= 1.0e-15:
            raise ValueError(f"singular world transform for {prim.GetPath()}")
        return np.ascontiguousarray(transform)

    @staticmethod
    def _world_bounds(
        vertices: MeshVertices, transform: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        # Enclose the transformed local box used by the grazing-aperture
        # test, including its empty corners on nonrectangular CAD parts.
        # Discard a cached quadrature whenever that test could change.
        lo = vertices.min(axis=0).astype(float)
        hi = vertices.max(axis=0).astype(float)
        linear, offset = transform[:3, :3], transform[:3, 3]
        center = linear @ ((lo + hi) * 0.5) + offset
        extent = np.abs(linear) @ ((hi - lo) * 0.5)
        # Embree builds instances in single precision. Bound the rounding
        # against each transform contribution, including near cancellation.
        local_extent = np.maximum(-lo, hi)
        scale = np.abs(linear) @ local_extent + np.abs(offset)
        padding = _NATIVE_ROUNDOFF * np.maximum(1.0, scale)
        return center - extent - padding, center + extent + padding

    @staticmethod
    def _union_bounds(
        first: tuple[FloatArray, FloatArray],
        second: tuple[FloatArray, FloatArray],
    ) -> tuple[FloatArray, FloatArray]:
        return np.minimum(first[0], second[0]), np.maximum(first[1], second[1])

    @classmethod
    def _photon_edit_bounds(
        cls, paths: list[str], boxes: list[tuple[FloatArray, FloatArray]]
    ) -> tuple[tuple[FloatArray, FloatArray], ...]:
        """Keep the old and new volumes of a multipart load in one envelope.

        A larger rejection region may cost a retrace but can never validate
        a new flight. Preserve separate bounds for unrelated top-level prims.
        """
        if len(boxes) < 2:
            return tuple(boxes)
        groups: dict[str, tuple[FloatArray, FloatArray]] = {}
        for path, bounds in zip(paths, boxes, strict=True):
            parent = path.rpartition("/")[0]
            name = parent if parent and parent != "/World" else path
            groups[name] = (
                cls._union_bounds(groups[name], bounds) if name in groups else bounds
            )
        return tuple(groups.values())

    @staticmethod
    def _triangulate_mesh(prim: Any) -> tuple[FloatArray, IntArray]:
        from pxr import UsdGeom

        mesh = UsdGeom.Mesh(prim)
        vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        if vertices.ndim != 2 or vertices.shape[1:] != (3,) or len(vertices) < 3:
            raise ValueError(f"USD mesh {prim.GetPath()} has invalid or empty points")
        if not np.all(np.isfinite(vertices)):
            raise ValueError(f"USD mesh {prim.GetPath()} contains non-finite points")
        if counts.ndim != 1 or len(counts) == 0 or np.any(counts < 3):
            raise ValueError(
                f"USD mesh {prim.GetPath()} contains a face with fewer than 3 vertices"
            )
        if int(np.sum(counts)) != len(indices):
            raise ValueError(f"USD mesh {prim.GetPath()} face counts and indices disagree")
        if np.any(indices < 0) or np.any(indices >= len(vertices)):
            raise ValueError(f"USD mesh {prim.GetPath()} has an out-of-range face index")
        holes = mesh.GetHoleIndicesAttr().Get()
        if holes is not None and len(holes):
            excluded = np.asarray(holes, dtype=np.int64)
            if np.any(excluded < 0) or np.any(excluded >= len(counts)):
                raise ValueError(f"USD mesh {prim.GetPath()} has an invalid hole index")
            keep = np.ones(len(counts), dtype=bool)
            keep[excluded] = False
            if not keep.any():
                raise ValueError(f"USD mesh {prim.GetPath()} has no non-hole faces")
            indices, counts = indices[np.repeat(keep, counts)], counts[keep]
        if np.all(counts == 3):
            triangle_array = indices.reshape((-1, 3))
        else:
            triangles: list[tuple[int, int, int]] = []
            offset = 0
            for count in counts:
                face = indices[offset : offset + int(count)]
                triangles.extend(
                    (int(face[0]), int(face[i]), int(face[i + 1])) for i in range(1, len(face) - 1)
                )
                offset += int(count)
            triangle_array = np.asarray(triangles, dtype=np.int64)
        orientation = mesh.GetOrientationAttr().Get()
        if orientation == UsdGeom.Tokens.leftHanded:
            triangle_array = triangle_array[:, (0, 2, 1)]
        elif orientation != UsdGeom.Tokens.rightHanded:
            raise ValueError(f"USD mesh {prim.GetPath()} has invalid orientation {orientation!r}")
        points = vertices[triangle_array]
        doubled_area = np.linalg.norm(
            np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1
        )
        if np.any(doubled_area <= 1.0e-15):
            raise ValueError(f"USD mesh {prim.GetPath()} contains a degenerate triangle")
        return np.ascontiguousarray(vertices), np.ascontiguousarray(triangle_array)

    @staticmethod
    def _cube_mesh(prim: Any) -> tuple[FloatArray, IntArray]:
        from pxr import UsdGeom

        half = float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0) / 2.0
        if not np.isfinite(half) or half <= 0.0:
            raise ValueError(f"USD cube {prim.GetPath()} requires a positive finite size")
        vertices = np.asarray(
            [
                (-half, -half, -half),
                (half, -half, -half),
                (half, half, -half),
                (-half, half, -half),
                (-half, -half, half),
                (half, -half, half),
                (half, half, half),
                (-half, half, half),
            ],
            dtype=np.float64,
        )
        triangles = np.asarray(
            [
                (0, 2, 1),
                (0, 3, 2),
                (4, 5, 6),
                (4, 6, 7),
                (0, 1, 5),
                (0, 5, 4),
                (1, 2, 6),
                (1, 6, 5),
                (2, 3, 7),
                (2, 7, 6),
                (3, 0, 4),
                (3, 4, 7),
            ],
            dtype=np.int64,
        )
        return vertices, triangles

    @staticmethod
    def _sphere_mesh_values(
        radius_m: float, *, radial_segments: int = 64, polar_segments: int = 32
    ) -> tuple[FloatArray, IntArray]:
        """Create a deterministic outward-wound tessellation of a USD sphere."""

        if not np.isfinite(radius_m) or radius_m <= 0.0:
            raise ValueError("sphere radius must be positive and finite")
        if radial_segments < 8 or polar_segments < 4:
            raise ValueError("sphere tessellation requires >=8 radial and >=4 polar segments")
        vertices: list[tuple[float, float, float]] = [(0.0, 0.0, radius_m)]
        for polar_index in range(1, polar_segments):
            theta = math.pi * polar_index / polar_segments
            radial = radius_m * math.sin(theta)
            z = radius_m * math.cos(theta)
            for radial_index in range(radial_segments):
                phi = 2.0 * math.pi * radial_index / radial_segments
                vertices.append((radial * math.cos(phi), radial * math.sin(phi), z))
        bottom_index = len(vertices)
        vertices.append((0.0, 0.0, -radius_m))

        triangles: list[tuple[int, int, int]] = []
        first_ring = 1
        for radial_index in range(radial_segments):
            next_index = (radial_index + 1) % radial_segments
            triangles.append((0, first_ring + radial_index, first_ring + next_index))
        for polar_index in range(polar_segments - 2):
            upper = 1 + polar_index * radial_segments
            lower = upper + radial_segments
            for radial_index in range(radial_segments):
                next_index = (radial_index + 1) % radial_segments
                triangles.append((upper + radial_index, lower + radial_index, lower + next_index))
                triangles.append((upper + radial_index, lower + next_index, upper + next_index))
        last_ring = 1 + (polar_segments - 2) * radial_segments
        for radial_index in range(radial_segments):
            next_index = (radial_index + 1) % radial_segments
            triangles.append((bottom_index, last_ring + next_index, last_ring + radial_index))
        return np.asarray(vertices, dtype=np.float64), np.asarray(triangles, dtype=np.int64)

    @staticmethod
    def _cylinder_mesh_values(
        radius_m: float,
        height_m: float,
        *,
        radial_segments: int = 64,
        axis: str = "Z",
    ) -> tuple[FloatArray, IntArray]:
        """Create a closed, outward-wound tessellation of a USD cylinder."""

        if not np.isfinite(radius_m) or radius_m <= 0.0:
            raise ValueError("cylinder radius must be positive and finite")
        if not np.isfinite(height_m) or height_m <= 0.0:
            raise ValueError("cylinder height must be positive and finite")
        if radial_segments < 8:
            raise ValueError("cylinder tessellation requires at least 8 radial segments")
        axis = axis.upper()
        if axis not in {"X", "Y", "Z"}:
            raise ValueError("cylinder axis must be X, Y, or Z")
        half_height = height_m / 2.0
        vertices: list[tuple[float, float, float]] = []
        for z in (-half_height, half_height):
            for radial_index in range(radial_segments):
                phi = 2.0 * math.pi * radial_index / radial_segments
                vertices.append((radius_m * math.cos(phi), radius_m * math.sin(phi), z))
        bottom_center = len(vertices)
        top_center = bottom_center + 1
        vertices.extend(((0.0, 0.0, -half_height), (0.0, 0.0, half_height)))
        triangles: list[tuple[int, int, int]] = []
        for radial_index in range(radial_segments):
            next_index = (radial_index + 1) % radial_segments
            bottom = radial_index
            bottom_next = next_index
            top = radial_segments + radial_index
            top_next = radial_segments + next_index
            triangles.extend(
                (
                    (bottom, bottom_next, top_next),
                    (bottom, top_next, top),
                    (bottom_center, bottom_next, bottom),
                    (top_center, top, top_next),
                )
            )
        vertex_array = np.asarray(vertices, dtype=np.float64)
        if axis == "X":
            vertex_array = vertex_array[:, (2, 0, 1)]
        elif axis == "Y":
            vertex_array = vertex_array[:, (1, 2, 0)]
        return np.ascontiguousarray(vertex_array), np.asarray(triangles, dtype=np.int64)

    @classmethod
    def _mesh_for_prim(cls, prim: Any) -> tuple[FloatArray, IntArray]:
        from pxr import UsdGeom

        if prim.IsA(UsdGeom.Mesh):
            return cls._triangulate_mesh(prim)
        elif prim.IsA(UsdGeom.Cube):
            return cls._cube_mesh(prim)
        elif prim.IsA(UsdGeom.Sphere):
            radius = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get() or 1.0)
            radial_segments = int(cls._attribute(prim, "rad:transport:radialSegments", 64))
            polar_segments = int(cls._attribute(prim, "rad:transport:polarSegments", 32))
            return cls._sphere_mesh_values(
                radius, radial_segments=radial_segments, polar_segments=polar_segments
            )
        elif prim.IsA(UsdGeom.Cylinder):
            cylinder = UsdGeom.Cylinder(prim)
            radius = float(cylinder.GetRadiusAttr().Get() or 1.0)
            height = float(cylinder.GetHeightAttr().Get() or 2.0)
            axis = str(cylinder.GetAxisAttr().Get() or "Z")
            radial_segments = int(cls._attribute(prim, "rad:transport:radialSegments", 64))
            return cls._cylinder_mesh_values(
                radius, height, radial_segments=radial_segments, axis=axis
            )
        raise ValueError(
            f"radiation material prim {prim.GetPath()} has unsupported USD type "
            f"{prim.GetTypeName()!r}; convert it to Mesh, Cube, Sphere, or Cylinder"
        )

    @classmethod
    def _invalidate_geometry_inputs(
        cls,
        local_meshes: dict[str, tuple[MeshVertices, MeshTriangles]],
        material_signatures: dict[str, MaterialSignature],
        pending: set[str],
        notice: Any,
    ) -> None:
        """Discard only the authored inputs affected by a USD edit."""

        for path in (*notice.GetResyncedPaths(), *notice.GetChangedInfoOnlyPaths()):
            if path.IsPropertyPath():
                if path.name.startswith("xformOp"):
                    pending.add(str(path.GetPrimPath()))
                if path.name in cls._local_mesh_attributes:
                    # Point clouds and tool overlays can change every frame
                    # without touching any tagged attenuation mesh.
                    edited = str(path.GetPrimPath())
                    if local_meshes.pop(edited, None) is not None:
                        pending.add(edited)
                if path.name.startswith("rad:material:") or path.name == "rad:stream:lod":
                    material_signatures.pop(str(path.GetPrimPath()), None)
                    pending.add("/")
            elif path.IsAbsoluteRootPath():
                pending.add("/")
                local_meshes.clear()
                material_signatures.clear()
                return
            elif path.IsPrimPath():
                pending.add("/")
                prim_path = str(path)
                prefix = f"{prim_path}/"
                for inputs in (local_meshes, material_signatures):
                    for candidate in tuple(inputs):
                        if candidate == prim_path or candidate.startswith(prefix):
                            del inputs[candidate]

    def _read_material_signature(self, prim: Any) -> MaterialSignature | None:
        """Validate the authored material contract for one geometry prim."""
        from pxr import UsdGeom

        if int(self._attribute(prim, "rad:stream:lod", 0)) > 0:
            return None
        material_attribute = prim.GetAttribute("rad:material:id")
        if not material_attribute or not material_attribute.HasAuthoredValueOpinion():
            return None
        material_id = str(material_attribute.Get() or "")
        if not material_id:
            raise ValueError(f"radiation material prim {prim.GetPath()} has an empty material ID")
        if material_id not in self._material_index:
            raise ValueError(
                f"radiation material prim {prim.GetPath()} references unconfigured "
                f"material {material_id!r}"
            )
        container_only = bool(self._attribute(prim, "rad:material:containerOnly", False))
        if container_only:
            if prim.IsA(UsdGeom.Gprim):
                raise ValueError(
                    f"geometry prim {prim.GetPath()} cannot be marked material:containerOnly"
                )
            tagged_descendant = False
            descendants = list(prim.GetChildren())
            while descendants:
                descendant = descendants.pop()
                descendant_material = descendant.GetAttribute("rad:material:id")
                if (
                    descendant_material
                    and descendant_material.HasAuthoredValueOpinion()
                    and str(descendant_material.Get() or "")
                ):
                    tagged_descendant = True
                    break
                descendants.extend(descendant.GetChildren())
            if not tagged_descendant:
                raise ValueError(
                    f"material container {prim.GetPath()} has no tagged geometry descendant"
                )
            return None
        mode = str(self._attribute(prim, "rad:material:mode", "solid"))
        thickness = float(self._attribute(prim, "rad:material:thicknessM", 0.0))
        grazing_floor = float(self._attribute(prim, "rad:material:minGrazingCosine", 0.05))
        if mode not in {"solid", "thin_sheet"}:
            raise ValueError(f"invalid radiation material mode {mode!r} on {prim.GetPath()}")
        if mode == "thin_sheet" and (not np.isfinite(thickness) or thickness <= 0.0):
            raise ValueError(f"thin-sheet prim {prim.GetPath()} requires positive thicknessM")
        if not np.isfinite(grazing_floor) or not 0.0 < grazing_floor <= 1.0:
            raise ValueError(
                f"prim {prim.GetPath()} requires minGrazingCosine in the interval (0, 1]"
            )
        return material_id, mode, thickness, grazing_floor

    def _definition(self, prim: Any, xform_cache: Any) -> _TransportDefinition | None:
        from pxr import UsdGeom

        prim_path = str(prim.GetPath())
        signature = self._material_signatures.get(prim_path)
        if signature is None:
            signature = self._read_material_signature(prim)
            if signature is None:
                return None
            if self._prim_index.observes_changes:
                self._material_signatures[prim_path] = signature
        mesh = self._local_meshes.get(prim_path)
        if mesh is None:
            if signature[1] == "solid" and prim.IsA(UsdGeom.Mesh):
                holes = UsdGeom.Mesh(prim).GetHoleIndicesAttr().Get()
                if holes is not None and len(holes):
                    raise ValueError(
                        f"solid {prim_path} has USD hole faces; mesh the aperture as a closed solid"
                    )
            vertices, triangles = self._mesh_for_prim(prim)
            if prim.IsA(UsdGeom.Mesh):
                # USD points are float32. Keep their original precision and the
                # native index width instead of retaining a second wide copy.
                mesh = (
                    np.ascontiguousarray(vertices, dtype=np.float32),
                    np.ascontiguousarray(triangles, dtype=np.uint32),
                )
            else:
                mesh = (np.ascontiguousarray(vertices), np.ascontiguousarray(triangles))
            if self._prim_index.observes_changes:
                self._local_meshes[prim_path] = mesh
        previous = self._geometry.get(prim_path)
        # The native inverse-transpose normal map handles affine placement,
        # including reflected instances, without rewriting the local winding.
        transform = self._world_transform(
            prim, xform_cache, None if previous is None else previous.world_transform
        )
        return _TransportDefinition(prim_path, *mesh, transform, signature)

    def _add_definition(self, definition: _TransportDefinition) -> None:
        material_id, mode, thickness, grazing_floor = definition.material_signature
        geometry_id = self._scene.add_triangle_mesh(
            definition.local_vertices,
            definition.local_triangles,
            self._material_index[material_id],
            mode,
            thickness,
            grazing_floor,
        )
        self._scene.update_instance_transform(geometry_id, definition.world_transform)
        self._geometry[definition.prim_path] = _GeometryRecord(
            definition.prim_path,
            geometry_id,
            definition.local_vertices,
            definition.local_triangles,
            definition.world_transform,
            self._world_bounds(definition.local_vertices, definition.world_transform),
            definition.material_signature,
        )

    def _motion_index(self, prims: tuple[Any, ...]) -> None:
        """Poll simulated bodies even if the physics runtime suppresses USD notices."""
        from pxr import UsdPhysics

        self._under_transform.clear()
        moving = []
        for prim in prims:
            parent = prim
            while parent and not parent.IsPseudoRoot():
                if parent.HasAPI(UsdPhysics.RigidBodyAPI):
                    moving.append(prim)
                    break
                self._under_transform.setdefault(str(parent.GetPath()), []).append(prim)
                parent = parent.GetParent()
        self._rigid_prims = tuple(moving)

    def _definitions(self, *, full: bool = True) -> dict[str, _TransportDefinition]:
        from pxr import UsdGeom

        if full:
            prims = self._prim_index.prims("geometry")
            if self._prim_index.observes_changes:
                self._motion_index(prims)
        else:
            # Camera and detector transforms do not invalidate static CAD.
            # An ancestor xform edit affects all tagged descendants.
            touched = dict.fromkeys(self._rigid_prims)
            for path in self._pending_geometry:
                touched.update(dict.fromkeys(self._under_transform.get(path, ())))
            prims = tuple(touched)
        if not prims:
            return {}
        xform_cache = UsdGeom.XformCache()
        return {
            definition.prim_path: definition
            for prim in prims
            if (definition := self._definition(prim, xform_cache)) is not None
        }

    def _build(self) -> None:
        for definition in self._definitions().values():
            self._add_definition(definition)
        self._scene.commit()

    def synchronize_transforms(self) -> tuple[str, ...]:
        rebuilding = self._scene is None
        full = (
            rebuilding
            or not self._prim_index.observes_changes
            or "/" in self._pending_geometry
            or (
                self.streaming_runtime is not None
                and self._streaming_revision != self.streaming_runtime.physics_revision
            )
        )
        # Complete USD validation before touching Embree. A corrected input
        # can still use the last committed scene if validation alone failed.
        definitions = self._definitions(full=full)
        try:
            if rebuilding:
                # A failed native edit may have touched several instances.
                # A fresh scene also separates all old collision caches.
                previous = tuple(self._geometry)
                self._geometry.clear()
                self._scene = importlib.import_module("_radcounter_embree").EmbreeTransportScene()
                for definition in definitions.values():
                    self._add_definition(definition)
                self._scene.commit()
                if self.streaming_runtime is not None:
                    self._streaming_revision = self.streaming_runtime.physics_revision
                self._pending_geometry.clear()
                self._geometry_revision += 1
                return tuple(dict.fromkeys((*previous, *self._geometry)))
            return self._synchronize_geometry(definitions, full)
        except Exception:
            self._scene = None
            self.latest_photon_edit = None
            self._ray_cache_changes.clear()
            self._ray_cache.clear()
            self._ray_cache_bytes = 0
            raise

    def _synchronize_geometry(
        self, definitions: dict[str, _TransportDefinition], full: bool
    ) -> tuple[str, ...]:
        changed: list[str] = []
        changed_bounds: list[tuple[FloatArray, FloatArray]] = []
        if full:
            for path, record in tuple(self._geometry.items()):
                if path not in definitions:
                    self._scene.remove_geometry(record.geometry_id)
                    changed_bounds.append(record.world_bounds)
                    del self._geometry[path]
                    self._local_meshes.pop(path, None)
                    self._material_signatures.pop(path, None)
                    changed.append(path)
        for path, definition in definitions.items():
            record = self._geometry.get(path)
            if record is None:
                self._add_definition(definition)
                changed.append(path)
                changed_bounds.append(self._geometry[path].world_bounds)
                continue
            mesh_reloaded = (
                definition.local_vertices is not record.local_vertices
                or definition.local_triangles is not record.local_triangles
            )
            geometry_changed = mesh_reloaded and (
                definition.local_vertices.shape != record.local_vertices.shape
                or definition.local_triangles.shape != record.local_triangles.shape
                or not np.allclose(
                    definition.local_vertices, record.local_vertices, rtol=0.0, atol=1.0e-12
                )
                or not np.array_equal(definition.local_triangles, record.local_triangles)
            )
            if definition.material_signature != record.material_signature or geometry_changed:
                old_bounds = record.world_bounds
                self._scene.remove_geometry(record.geometry_id)
                del self._geometry[path]
                self._add_definition(definition)
                changed_bounds.append(
                    self._union_bounds(old_bounds, self._geometry[path].world_bounds)
                )
                changed.append(path)
                continue
            if mesh_reloaded and self._prim_index.observes_changes:
                self._local_meshes[path] = (record.local_vertices, record.local_triangles)
            transform = definition.world_transform
            if transform is not record.world_transform and not np.allclose(
                transform, record.world_transform, rtol=0.0, atol=1.0e-10
            ):
                old_bounds = record.world_bounds
                self._scene.update_instance_transform(record.geometry_id, transform)
                record.world_transform = transform
                record.world_bounds = self._world_bounds(record.local_vertices, transform)
                changed_bounds.append(self._union_bounds(old_bounds, record.world_bounds))
                changed.append(path)
        streaming_runtime = self.streaming_runtime
        if changed:
            previous_revision = self._scene.revision
            self._scene.commit()
            self._geometry_revision += 1
            self.latest_photon_edit = None
            if streaming_runtime is None:
                self._ray_cache_changes.append(changed_bounds)
                self.latest_photon_edit = (
                    previous_revision,
                    self._scene.revision,
                    self._photon_edit_bounds(changed, changed_bounds),
                )
            else:
                self._ray_cache.clear()
                self._ray_cache_bytes = 0
        if streaming_runtime is not None:
            self._streaming_revision = streaming_runtime.physics_revision
        self._pending_geometry.clear()
        return tuple(changed)

    @staticmethod
    def _cache_key(origins: FloatArray, targets: FloatArray) -> bytes:
        digest = hashlib.blake2b(digest_size=20)
        digest.update(np.asarray(origins.shape, dtype=np.int64).tobytes())
        digest.update(origins)
        digest.update(targets)
        return digest.digest()

    def _trace_paths(self, origins: FloatArray, targets: FloatArray) -> FloatArray:
        self._statistics["native_trace_calls"] += 1
        self._statistics["traced_rays"] += len(origins)
        paths = np.asarray(self._scene.trace_path_lengths(origins, targets), dtype=np.float64)
        if paths.ndim == 1:
            paths = paths.reshape(len(origins), -1)
        return _ensure_material_columns(paths, len(self._material_ids))

    def _refresh_cached_rays(self, cached: _CachedRayPaths) -> None:
        """Revalidate only requested rays, retracing when older bounds were dropped."""

        pending = self._geometry_revision - cached.geometry_revision
        if pending == 0:
            return
        if pending > len(self._ray_cache_changes):
            cached.path_lengths[:] = self._trace_paths(cached.origins, cached.targets)
        else:
            # Native rays round the origin, unit direction and intersection
            # parameter to float32. Adjacent parallel rays that round onto a
            # boundary must also invalidate when that boundary moves.
            scale_m = max(
                cached.origins.max(initial=1.0),
                -cached.origins.min(initial=0.0),
                cached.targets.max(initial=1.0),
                -cached.targets.min(initial=0.0),
            )
            padding_m = _NATIVE_ROUNDOFF * scale_m
            affected = np.zeros(len(cached.origins), dtype=np.bool_)
            for changed_bounds in tuple(self._ray_cache_changes)[-pending:]:
                for lower, upper in changed_bounds:
                    affected[
                        segment_indices_in_bounds(
                            cached.origins, cached.targets, lower - padding_m, upper + padding_m
                        )
                    ] = True
            if np.any(affected):
                cached.path_lengths[affected] = self._trace_paths(
                    cached.origins[affected], cached.targets[affected]
                )
                self._statistics["selectively_patched_rays"] += int(np.count_nonzero(affected))
        cached.geometry_revision = self._geometry_revision

    def path_lengths(self, origins: FloatArray, targets: FloatArray) -> FloatArray:
        if self._scene is None:
            raise RuntimeError("synchronize the scene after the failed geometry update")
        origins = np.ascontiguousarray(origins, dtype=np.float64)
        targets = np.ascontiguousarray(targets, dtype=np.float64)
        if origins.ndim != 2 or origins.shape[1] != 3 or targets.shape != origins.shape:
            raise ValueError("ray origins and targets must have equal shape (R, 3)")
        runtime = self.streaming_runtime
        if runtime is None:
            return self._cached_path_lengths(origins, targets)
        with RadiationTileLease(runtime, origins, targets):
            if self._streaming_revision != runtime.physics_revision:
                self.synchronize_transforms()
            return self._cached_path_lengths(origins, targets)

    def _cached_path_lengths(self, origins: FloatArray, targets: FloatArray) -> FloatArray:
        key = self._cache_key(origins, targets)
        cached = self._ray_cache.get(key)
        if cached is not None:
            self._refresh_cached_rays(cached)
            self._ray_cache.move_to_end(key)
            self._statistics["cache_hits"] += 1
            return cached.path_lengths
        paths = self._trace_paths(origins, targets)
        size = origins.nbytes + targets.nbytes + paths.nbytes
        if size > self._ray_cache_budget_bytes:
            return paths
        while (
            self._ray_cache_bytes + size > self._ray_cache_budget_bytes
            or len(self._ray_cache) >= self._ray_cache_entry_limit
        ):
            _, evicted = self._ray_cache.popitem(last=False)
            self._ray_cache_bytes -= evicted.nbytes
        self._ray_cache[key] = _CachedRayPaths(
            origins.copy(), targets.copy(), paths, self._geometry_revision
        )
        self._ray_cache_bytes += size
        return paths

    def trace_path_lengths(self, origins: FloatArray, targets: FloatArray) -> PathLengthBatch:
        """Expose the same cached material paths used by transmission."""

        paths = self.path_lengths(origins, targets)
        return PathLengthBatch(
            self._material_ids,
            paths,
            np.zeros(len(paths), dtype=np.bool_),
        )

    def transmission(
        self, origins: FloatArray, targets: FloatArray, energies_keV: FloatArray
    ) -> FloatArray:
        return self.transmission_from_paths(self.path_lengths(origins, targets), energies_keV)

    def transmission_from_paths(self, paths: FloatArray, energies_keV: FloatArray) -> FloatArray:
        attenuation = np.empty((len(self._material_ids), len(energies_keV)), dtype=np.float64)
        for material_index, material_id in enumerate(self._material_ids):
            grid_energy, grid_mu = self._config.materials[material_id]
            attenuation[material_index] = interpolate_attenuation_m_inv(
                energies_keV,
                grid_energy,
                grid_mu,
                material_id=material_id,
            )
        return np.exp(-(paths @ attenuation))

    def trace_transmission(
        self, origins: FloatArray, targets: FloatArray, energies_keV: FloatArray
    ) -> FloatArray:
        return self.transmission(origins, targets, energies_keV)


class VacuumTransport:
    """Explicit no-attenuation transport for portable scene/content tests only."""

    def synchronize_transforms(self) -> tuple[str, ...]:
        return ()

    def transmission(
        self, origins: FloatArray, targets: FloatArray, energies_keV: FloatArray
    ) -> FloatArray:
        return np.ones((len(origins), len(energies_keV)), dtype=np.float64)

    def trace_path_lengths(self, origins: FloatArray, targets: FloatArray) -> PathLengthBatch:
        if np.asarray(origins).shape != np.asarray(targets).shape:
            raise ValueError("vacuum ray endpoints must have matching shapes")
        return PathLengthBatch(
            (),
            np.zeros((len(origins), 0), dtype=np.float64),
            np.zeros(len(origins), dtype=np.bool_),
        )

    def trace_transmission(
        self, origins: FloatArray, targets: FloatArray, energies_keV: FloatArray
    ) -> FloatArray:
        return self.transmission(origins, targets, energies_keV)


class IsaacRadiationSimulation:
    """Truth-side measurement runtime; estimators receive only its observations."""

    def __init__(
        self,
        stage: Any,
        configuration: RuntimeConfiguration,
        *,
        transport: NativeStageTransport | VacuumTransport | None = None,
        require_native: bool = True,
    ) -> None:
        self.stage = stage
        self.configuration = configuration
        self.rng = np.random.default_rng(configuration.seed)
        if transport is None:
            transport = (
                NativeStageTransport(stage, configuration) if require_native else VacuumTransport()
            )
        self.transport = transport
        self._prim_index = (
            transport._prim_index
            if isinstance(transport, NativeStageTransport) and transport._stage is stage
            else RadiationPrimIndex(stage)
        )
        self.sources: tuple[RuntimeSource, ...] = ()
        # Explicit public hypotheses live outside the emitter list. A fitted
        # nuisance component can neither generate counts nor be manipulated.
        self.point_hypotheses: dict[str, RuntimeSource] = {}
        self._candidate_panels: dict[str, tuple[str, str]] = {}
        self.detectors: tuple[DetectorLocation, ...] = ()
        self._response_ids: dict[str, tuple[bytes, object, str]] = {}
        self._surface_maps: dict[str, tuple[tuple, SurfaceActivityMap]] = {}
        self.refresh_scene_state()

    @classmethod
    def from_config(
        cls,
        stage: Any,
        config_path: str | Path,
        *,
        require_native: bool = True,
        photon_transport: str | None = None,
        scatter_histories: int | None = None,
    ) -> IsaacRadiationSimulation:
        configuration = RuntimeConfiguration.from_json(
            config_path, photon_transport=photon_transport, scatter_histories=scatter_histories
        )
        return cls(stage, configuration, require_native=require_native)

    @staticmethod
    def _attribute(prim: Any, name: str, default: object = None) -> object:
        attr = prim.GetAttribute(name)
        if not attr or not attr.HasAuthoredValueOpinion():
            return default
        value = attr.Get()
        return default if value is None else value

    @staticmethod
    def _world_position(prim: Any) -> FloatArray:
        from pxr import Gf, UsdGeom

        value = (
            UsdGeom.XformCache().GetLocalToWorldTransform(prim).Transform(Gf.Vec3d(0.0, 0.0, 0.0))
        )
        return np.asarray(value, dtype=np.float64)

    @staticmethod
    def _world_points(prim: Any, points: FloatArray) -> FloatArray:
        from pxr import Gf, UsdGeom

        matrix = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
        # Gf applies the transform on the right of a row vector. Refresh the
        # current parent transform on every tick, also for attached sources.
        rows = np.asarray(matrix, dtype=np.float64)
        if np.array_equal(rows[:, 3], (0, 0, 0, 1)):
            return points @ rows[:3, :3] + rows[3, :3]
        return np.asarray(
            [matrix.Transform(Gf.Vec3d(*map(float, point))) for point in points],
            dtype=np.float64,
        )

    @classmethod
    def _world_mesh(cls, prim: Any) -> tuple[FloatArray, IntArray]:
        from radcounter.isaac.usd.registry import require_face_indexed_surface

        require_face_indexed_surface(prim)
        vertices, triangles = NativeStageTransport._triangulate_mesh(prim)
        return cls._world_points(prim, vertices), triangles

    def _source_rng(self, prim_path: str) -> np.random.Generator:
        digest = hashlib.blake2b(prim_path.encode("utf-8"), digest_size=8).digest()
        path_seed = int.from_bytes(digest, "little", signed=False)
        seed = (int(self.configuration.seed) ^ path_seed) % np.iinfo(np.int64).max
        return np.random.default_rng(seed)

    def _activity_base_directory(self) -> Path:
        real_path = str(self.stage.GetRootLayer().realPath or "")
        if not real_path:
            raise ValueError("activity-map sources require a file-backed USD root layer")
        return Path(real_path).resolve().parent

    def _surface_map(self, prim: Any) -> SurfaceActivityMap:
        """Reuse validated data until an edit or atomic sidecar replacement."""
        name = str(prim.GetPath())
        uri = str(self._attribute(prim, "rad:source:activityMapUri", ""))
        base = self._activity_base_directory()
        path = resolve_asset_uri(uri, base)
        info = path.stat()
        version = (
            path, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns,
            self._attribute(prim, "rad:source:activityRevision", 0),
        )
        cached = self._surface_maps.get(name)
        if cached is not None and cached[0] == version:
            return cached[1]
        data = SurfaceActivityMap.load(uri, base_directory=base)
        self._surface_maps[name] = version, data
        return data

    def _read_surface_source(
        self,
        prim: Any,
        isotope_id: str,
        hidden: bool,
        detector_positions_m: FloatArray,
    ) -> RuntimeSource:
        vertices, triangles = self._world_mesh(prim)
        activity_map = self._surface_map(prim)
        expected_triangles = np.arange(len(triangles), dtype=np.int64)
        if not np.array_equal(np.sort(activity_map.triangle_indices), expected_triangles):
            raise ValueError(
                f"surface source {prim.GetPath()} activity map must cover exactly the "
                "triangles of the visible source mesh"
            )
        selected = triangles[activity_map.triangle_indices]
        mode = str(self._attribute(prim, "rad:source:samplingMode", "centroid"))
        if mode not in {"centroid", "stratified", "adaptive"}:
            raise ValueError(f"surface source {prim.GetPath()} has invalid samplingMode {mode!r}")
        samples_per_triangle = int(self._attribute(prim, "rad:source:samplesPerTriangle", 4))
        maximum_samples = int(self._attribute(prim, "rad:source:maxSamplesPerTriangle", 16))
        sampled = sample_surface_triangles(
            vertices_world_m=vertices,
            triangles=selected,
            activity_bq_per_triangle=activity_map.activity_bq,
            isotope_index=0,
            source_id_index=0,
            mode=mode,  # type: ignore[arg-type]
            samples_per_triangle=samples_per_triangle,
            detector_positions_world_m=(
                detector_positions_m if len(detector_positions_m) else None
            ),
            maximum_samples_per_triangle=maximum_samples,
            rng=self._source_rng(str(prim.GetPath())) if mode != "centroid" else None,
        )
        element_indices = activity_map.triangle_indices[sampled.triangle_index]
        return RuntimeSource(
            prim_path=str(prim.GetPath()),
            isotope_id=isotope_id,
            source_type="surface",
            positions_m=sampled.positions_world_m,
            activity_bq=sampled.activity_bq,
            element_indices=element_indices,
            hidden_from_estimator=hidden,
        )

    @staticmethod
    def _halton(count: int, base: int) -> FloatArray:
        values = np.empty(count, dtype=np.float64)
        for row in range(count):
            index = row + 1
            factor = 1.0
            value = 0.0
            while index:
                factor /= base
                value += factor * (index % base)
                index //= base
            values[row] = value
        return values

    def _read_volume_source(self, prim: Any, isotope_id: str, hidden: bool) -> RuntimeSource:
        from pxr import UsdGeom

        distribution = str(self._attribute(prim, "rad:source:volumeDistribution", ""))
        if distribution not in {"uniform", "voxel_map"}:
            raise ValueError(
                f"volume source {prim.GetPath()} requires volumeDistribution="
                "'uniform' or 'voxel_map'"
            )
        count = int(self._attribute(prim, "rad:source:sampleCount", 0))
        if distribution == "uniform" and count < 1:
            raise ValueError(f"uniform volume source {prim.GetPath()} requires sampleCount >= 1")
        u = self._halton(count, 2) if distribution == "uniform" else np.empty(0)
        v = self._halton(count, 3) if distribution == "uniform" else np.empty(0)
        w = self._halton(count, 5) if distribution == "uniform" else np.empty(0)
        primitive_parameters: tuple[str, tuple[float, ...]]
        if prim.IsA(UsdGeom.Cube):
            half = float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0) / 2.0
            primitive_parameters = ("cube", (half,))
            uniform_local = np.column_stack(
                (
                    (2.0 * u - 1.0) * half,
                    (2.0 * v - 1.0) * half,
                    (2.0 * w - 1.0) * half,
                )
            )
        elif prim.IsA(UsdGeom.Sphere):
            radius = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get() or 1.0)
            primitive_parameters = ("sphere", (radius,))
            radial = radius * np.cbrt(u)
            cosine = 1.0 - 2.0 * v
            sine = np.sqrt(np.maximum(0.0, 1.0 - cosine**2))
            azimuth = 2.0 * math.pi * w
            uniform_local = np.column_stack(
                (radial * sine * np.cos(azimuth), radial * sine * np.sin(azimuth), radial * cosine)
            )
        elif prim.IsA(UsdGeom.Cylinder):
            cylinder = UsdGeom.Cylinder(prim)
            radius = float(cylinder.GetRadiusAttr().Get() or 1.0)
            half_height = float(cylinder.GetHeightAttr().Get() or 2.0) / 2.0
            axis = str(cylinder.GetAxisAttr().Get() or "Z").upper()
            primitive_parameters = ("cylinder", (radius, half_height, float("XYZ".index(axis))))
            radial = radius * np.sqrt(u)
            azimuth = 2.0 * math.pi * v
            uniform_local = np.column_stack(
                (radial * np.cos(azimuth), radial * np.sin(azimuth), (2.0 * w - 1.0) * half_height)
            )
            if axis == "X":
                uniform_local = uniform_local[:, (2, 0, 1)]
            elif axis == "Y":
                uniform_local = uniform_local[:, (1, 2, 0)]
        else:
            raise ValueError(
                f"volume source {prim.GetPath()} has unsupported USD type "
                f"{prim.GetTypeName()!r}; use Cube, Sphere, or Cylinder"
            )

        if distribution == "uniform":
            local = uniform_local
            total_activity = float(self._attribute(prim, "rad:source:activityBq", -1.0))
            if not np.isfinite(total_activity) or total_activity < 0.0:
                raise ValueError(
                    f"uniform volume source {prim.GetPath()} requires nonnegative activityBq"
                )
            activity = np.full(count, total_activity / count, dtype=np.float64)
        else:
            uri = str(self._attribute(prim, "rad:source:activityMapUri", ""))
            digest = str(self._attribute(prim, "rad:source:activityMapSha256", ""))
            volume_map = VolumeActivityMap.load(
                uri,
                base_directory=self._activity_base_directory(),
                expected_sha256=digest,
            )
            local = volume_map.voxel_centers_local_m
            activity = volume_map.activity_bq_per_voxel
            if not self._volume_points_inside(local, primitive_parameters):
                raise ValueError(
                    f"volume source {prim.GetPath()} contains voxel centers outside its visible "
                    "USD primitive"
                )
            count = len(local)
        positions = self._world_points(prim, local)
        return RuntimeSource(
            prim_path=str(prim.GetPath()),
            isotope_id=isotope_id,
            source_type="volume",
            positions_m=positions,
            activity_bq=activity,
            element_indices=np.arange(count, dtype=np.int64),
            hidden_from_estimator=hidden,
        )

    @staticmethod
    def _volume_points_inside(
        points: FloatArray, primitive_parameters: tuple[str, tuple[float, ...]]
    ) -> bool:
        shape, parameters = primitive_parameters
        points = np.asarray(points, dtype=np.float64)
        tolerance = 1.0e-10
        if shape == "cube":
            return bool(np.all(np.abs(points) <= parameters[0] + tolerance))
        if shape == "sphere":
            return bool(np.all(np.linalg.norm(points, axis=1) <= parameters[0] + tolerance))
        radius, half_height, axis_index_value = parameters
        axis_index = int(axis_index_value)
        axial = np.abs(points[:, axis_index])
        radial_axes = [index for index in range(3) if index != axis_index]
        radial = np.linalg.norm(points[:, radial_axes], axis=1)
        return bool(
            np.all(axial <= half_height + tolerance) and np.all(radial <= radius + tolerance)
        )

    def refresh_scene_state(self) -> None:
        sources: list[RuntimeSource] = []
        detectors: list[DetectorLocation] = []
        for prim in self._prim_index.prims("detectors"):
            role = str(self._attribute(prim, "rad:role", ""))
            detector_id = str(self._attribute(prim, "rad:detector:id", ""))
            if role in {"detector", "detector_station"} and detector_id:
                if detector_id not in self.configuration.detectors:
                    raise ValueError(
                        f"detector prim {prim.GetPath()} references unconfigured detector "
                        f"{detector_id!r}"
                    )
                detector = self.configuration.detectors[detector_id]
                front = None
                if isinstance(detector, DirectionalDetectorSpec):
                    from pxr import UsdGeom

                    # Gf uses row vectors. Apply the entire parent transform,
                    # excluding translation, to the declared outward axis.
                    pose = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
                    position = pose[3, :3].copy()
                    front = detector.front_local @ pose[:3, :3]
                    length = np.linalg.norm(front)
                    if not (0 < length < np.inf):
                        raise ValueError(f"invalid detector orientation at {prim.GetPath()}")
                    front /= length
                else:
                    position = self._world_position(prim)
                detectors.append(
                    DetectorLocation(str(prim.GetPath()), detector_id, position, front)
                )
        detector_positions = np.asarray(
            [detector.position_m for detector in detectors], dtype=np.float64
        ).reshape(len(detectors), 3)
        for prim in self._prim_index.prims("sources"):
            source_type = str(self._attribute(prim, "rad:source:type", ""))
            role = str(self._attribute(prim, "rad:role", ""))
            if not source_type:
                if role in {"source", "contaminated_surface"}:
                    raise ValueError(f"source prim {prim.GetPath()} is missing rad:source:type")
                continue
            if source_type not in {"point", "surface", "volume"}:
                raise ValueError(f"source prim {prim.GetPath()} has invalid type {source_type!r}")
            if not bool(self._attribute(prim, "rad:source:enabled", True)):
                continue
            isotope_id = str(self._attribute(prim, "rad:source:isotopeId", ""))
            if isotope_id not in self.configuration.isotopes:
                raise ValueError(
                    f"source prim {prim.GetPath()} references unconfigured isotope {isotope_id!r}"
                )
            hidden = bool(self._attribute(prim, "rad:source:hiddenFromEstimator", False))
            if source_type == "point":
                activity = float(self._attribute(prim, "rad:source:activityBq", -1.0))
                if not np.isfinite(activity) or activity < 0.0:
                    raise ValueError(
                        f"point source {prim.GetPath()} requires nonnegative activityBq"
                    )
                sources.append(
                    RuntimeSource(
                        prim_path=str(prim.GetPath()),
                        isotope_id=isotope_id,
                        source_type="point",
                        positions_m=self._world_position(prim).reshape(1, 3),
                        activity_bq=np.asarray([activity]),
                        element_indices=np.asarray([-1], dtype=np.int64),
                        hidden_from_estimator=hidden,
                    )
                )
            elif source_type == "surface":
                sources.append(
                    self._read_surface_source(prim, isotope_id, hidden, detector_positions)
                )
            else:
                sources.append(self._read_volume_source(prim, isotope_id, hidden))
        self.sources = tuple(sources)
        self.detectors = tuple(detectors)
        if self._surface_maps:
            active = {s.prim_path for s in sources if s.source_type == "surface"}
            for name in self._surface_maps.keys() - active:
                del self._surface_maps[name]

    @property
    def belief_source_paths(self) -> tuple[str, ...]:
        return tuple(
            source.prim_path for source in self.sources if not source.hidden_from_estimator
        ) + tuple(self.point_hypotheses)

    def add_point_hypothesis(
        self, name: str, position_m: Sequence[float], isotope_id: str
    ) -> None:
        """Fit an unknown strength at an independently supplied, fixed site.

        Only the one-Bq response enters the likelihood. The site is a public
        model component, separate from USD sources and intervention targets.
        """
        path = f"/Candidates/{name}"
        if not name.isidentifier() or isotope_id not in self.configuration.isotopes:
            raise ValueError("a candidate needs a simple name and a configured isotope")
        if path in self.point_hypotheses or self.stage.GetPrimAtPath(path):
            raise ValueError("candidate name already in use")
        self.point_hypotheses[path] = self._unit_point(path, position_m, isotope_id)

    @staticmethod
    def _unit_point(path: str, position_m: Sequence[float], isotope_id: str) -> RuntimeSource:
        return RuntimeSource(
            path,
            isotope_id,
            "point",
            np.array([position_m], dtype=float),
            np.array([1.0]),
            np.array([-1]),
            False,
        )

    def public_point_rate(
        self, position_m: Sequence[float], isotope_id: str, location: DetectorLocation
    ) -> float:
        """Forecast cps/Bq before electronics without registering a new source."""
        point = self._unit_point("/Candidates/Forecast", position_m, isotope_id)
        ((_, direct, total),) = self._linear_rates(point, point.activity_bq, (location,))
        return float(np.sum(direct if self.configuration.direct_fit else total))

    def _panel_midpoint(self, panels: tuple[str, str]) -> FloatArray:
        """Use two observable housing parts, independent of any emitter."""
        from pxr import UsdGeom

        prims = [self.stage.GetPrimAtPath(path) for path in panels]
        if panels[0] == panels[1] or any(
            not prim
            or not prim.IsActive()
            or not prim.IsA(UsdGeom.Cube)
            or not prim.HasAttribute("rad:material:id")
            or prim.HasAttribute("rad:source:type")
            for prim in prims
        ):
            raise ValueError("candidate requires two distinct housing panels")
        return np.mean([self._world_position(p) for p in prims], axis=0)

    def add_carrier_hypothesis(
        self, name: str, panel_a: str, panel_b: str, isotope_id: str
    ) -> None:
        """Track a possible contribution at the center of a visible case."""
        panels = (panel_a, panel_b)
        self.add_point_hypothesis(name, self._panel_midpoint(panels), isotope_id)
        self._candidate_panels[f"/Candidates/{name}"] = panels

    def _linear_rates(
        self,
        source: RuntimeSource,
        activity_bq: FloatArray,
        locations: Sequence[DetectorLocation],
    ) -> Iterator[tuple[int, FloatArray, FloatArray]]:
        """Score identical receiver types in a batch, before electronics."""
        model = self.configuration.buildup_model
        if not isinstance(model, MultipleScatterModel):
            for i, location in enumerate(locations):
                detector = self.configuration.detectors[location.detector_id]
                direct, total = self._linear_source_spectra(source, activity_bq, location, detector)
                yield i, direct, total
            return
        if (activity_bq.shape != source.activity_bq.shape or np.any(activity_bq < 0.0)
                or not np.isfinite(activity_bq).all()):
            raise ValueError("source template activity must match source samples")
        groups: dict[str, list[int]] = {}
        for i, location in enumerate(locations):
            groups.setdefault(location.detector_id, []).append(i)
        lines = self.configuration.isotopes[source.isotope_id]
        for detector_id, indices in groups.items():
            detector = self.configuration.detectors[detector_id]
            fronts = None
            if isinstance(detector, DirectionalDetectorSpec):
                fronts = np.asarray([locations[i].front_world for i in indices], dtype=float)
            primary, total = model.kernel(
                self.transport,
                source.positions_m,
                np.asarray([locations[i].position_m for i in indices]),
                [line.energy_keV for line in lines],
                [line.yield_per_decay for line in lines],
                detector,
                self.configuration.minimum_distance_m,
                fronts_world=fronts,
            )
            yield from zip(
                indices,
                np.einsum("s,sdb->db", activity_bq, primary),
                np.einsum("s,sdb->db", activity_bq, total),
                strict=True,
            )

    def _linear_source_spectra(
        self,
        source: RuntimeSource,
        activity_bq: FloatArray,
        location: DetectorLocation,
        detector: RuntimeDetector,
    ) -> tuple[FloatArray, FloatArray]:
        """Return primary and buildup-corrected spectra before electronics."""

        activity = np.asarray(activity_bq, dtype=np.float64)
        if activity.shape != source.activity_bq.shape or np.any(activity < 0.0):
            raise ValueError("source template activity must match source samples")
        lines = self.configuration.isotopes[source.isotope_id]
        energies = np.asarray([line.energy_keV for line in lines], dtype=np.float64)
        yields = np.asarray([line.yield_per_decay for line in lines], dtype=np.float64)
        response_m2 = detector.effective_area_m2(energies)
        targets = np.repeat(location.position_m.reshape(1, 3), len(source.positions_m), axis=0)
        displacement = targets - source.positions_m
        distance = np.maximum(
            np.linalg.norm(displacement, axis=1),
            self.configuration.minimum_distance_m,
        )
        if isinstance(self.transport, NativeStageTransport):
            paths = self.transport.trace_path_lengths(source.positions_m, targets)
            transmission = self.transport.transmission_from_paths(paths.lengths_m, energies)
        else:
            transmission = self.transport.transmission(source.positions_m, targets, energies)
            paths = self.transport.trace_path_lengths(source.positions_m, targets)
        buildup = self.configuration.buildup_model.factors(paths, energies)
        if buildup.shape != transmission.shape:
            raise ValueError("runtime buildup and transport dimensions do not match")
        primary_incident_line_rate = (
            activity[:, None]
            * transmission
            * yields[None, :]
            / (4.0 * math.pi * distance[:, None] ** 2)
        )
        primary = np.sum(primary_incident_line_rate @ response_m2, axis=0)
        corrected = np.sum((primary_incident_line_rate * buildup) @ response_m2, axis=0)
        return primary, corrected

    def _public_template_activity(
        self,
        source: RuntimeSource,
    ) -> tuple[FloatArray, FloatArray, str]:
        """Build a one-becquerel prior from public geometry, never activity values."""

        if source.source_type == "point":
            weights = np.full(len(source.positions_m), 1.0 / len(source.positions_m))
            return weights, np.average(source.positions_m, axis=0, weights=weights), "point"
        if source.source_type == "surface":
            prim = self.stage.GetPrimAtPath(source.prim_path)
            if not prim or not prim.IsValid():
                raise ValueError(f"public source prim is unavailable: {source.prim_path}")
            vertices, triangles = self._world_mesh(prim)
            points = vertices[triangles]
            triangle_areas = 0.5 * np.linalg.norm(
                np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]),
                axis=1,
            )
            if np.any(source.element_indices < 0) or np.any(
                source.element_indices >= len(triangle_areas)
            ):
                raise ValueError("surface template sample indexes are invalid")
            sample_counts = np.bincount(
                source.element_indices,
                minlength=len(triangle_areas),
            )
            if np.any(sample_counts == 0):
                raise ValueError("surface template must sample every visible triangle")
            weights = triangle_areas[source.element_indices] / sample_counts[source.element_indices]
            weights /= np.sum(weights)
            return (
                weights,
                np.average(source.positions_m, axis=0, weights=weights),
                "uniform_area_on_visible_surface",
            )
        prim = self.stage.GetPrimAtPath(source.prim_path)
        distribution = str(self._attribute(prim, "rad:source:volumeDistribution", ""))
        if distribution != "uniform":
            raise ValueError(
                "voxel-map activity support is not a public estimator template; "
                "author a separate public volume prior"
            )
        weights = np.full(len(source.positions_m), 1.0 / len(source.positions_m))
        return (
            weights,
            np.average(source.positions_m, axis=0, weights=weights),
            "uniform_volume_samples",
        )

    def public_source_response(
        self,
        *,
        source_paths: Iterable[str] | None = None,
        detector_paths: Iterable[str] | None = None,
    ) -> RuntimePublicResponse:
        """Evaluate public one-becquerel source templates in the mutable scene."""

        requested_sources = set(self.belief_source_paths if source_paths is None else source_paths)
        for path, panels in self._candidate_panels.items():
            if path in requested_sources:
                self.point_hypotheses[path] = replace(
                    self.point_hypotheses[path],
                    positions_m=self._panel_midpoint(panels)[None, :],
                )
        selected_sources = [
            source for source in (*self.sources, *self.point_hypotheses.values())
            if source.prim_path in requested_sources
        ]
        if len(selected_sources) != len({s.prim_path for s in selected_sources}):
            raise ValueError("point hypothesis collides with a scene source")
        if {source.prim_path for source in selected_sources} != requested_sources:
            raise ValueError("one or more public response source paths are unavailable")
        if any(source.hidden_from_estimator for source in selected_sources):
            raise ValueError("hidden sources cannot be used as public response candidates")
        requested_detectors = (
            {location.prim_path for location in self.detectors}
            if detector_paths is None
            else set(detector_paths)
        )
        selected_detectors = [
            location for location in self.detectors if location.prim_path in requested_detectors
        ]
        if {location.prim_path for location in selected_detectors} != requested_detectors:
            raise ValueError("one or more public response detector paths are unavailable")
        if not selected_sources or not selected_detectors:
            raise ValueError("public response requires at least one source and detector")

        templates = [self._public_template_activity(source) for source in selected_sources]
        response = np.empty((len(selected_detectors), len(selected_sources)), dtype=np.float64)
        background = np.empty(len(selected_detectors), dtype=np.float64)
        dead_time = np.empty(len(selected_detectors), dtype=np.float64)
        for detector_index, location in enumerate(selected_detectors):
            detector = self.configuration.detectors[location.detector_id]
            background[detector_index] = float(np.sum(detector.background_cps_per_bin))
            dead_time[detector_index] = detector.dead_time_s
        for source_index, source in enumerate(selected_sources):
            for detector_index, primary, corrected in self._linear_rates(
                source, templates[source_index][0], selected_detectors
            ):
                # Keep the real count generator and electronic response intact.
                # Only the per-Bq columns used for public inference change.
                value = primary if self.configuration.direct_fit else corrected
                response[detector_index, source_index] = float(np.sum(value))
        return RuntimePublicResponse(
            detector_paths=tuple(location.prim_path for location in selected_detectors),
            source_paths=tuple(source.prim_path for source in selected_sources),
            source_positions_world_m=np.asarray(
                [template[1] for template in templates], dtype=np.float64
            ),
            source_rate_cps_per_bq=response,
            background_rate_cps=background,
            dead_time_s=dead_time,
            template_kinds=tuple(template[2] for template in templates),
        )

    def synchronize(self) -> tuple[str, ...]:
        changed = self.transport.synchronize_transforms()
        self.refresh_scene_state()
        return changed

    def expected_spectrum_components(
        self,
        *,
        detector_paths: Iterable[str] | None = None,
        source_paths: Iterable[str] | None = None,
    ) -> dict[str, RuntimeSpectrumPrediction]:
        """Return primary, buildup-corrected, background, and dead-time components."""

        detector_filter = None if detector_paths is None else set(detector_paths)
        source_filter = None if source_paths is None else set(source_paths)
        selected_sources = [
            source
            for source in self.sources
            if source_filter is None or source.prim_path in source_filter
        ]
        locations = [
            loc for loc in self.detectors
            if detector_filter is None or loc.prim_path in detector_filter
        ]
        rates = [
            np.zeros((2, self.configuration.detectors[loc.detector_id].energy_bin_count))
            for loc in locations
        ]
        for source in selected_sources:
            for i, primary, total in self._linear_rates(source, source.activity_bq, locations):
                rates[i][0] += primary
                rates[i][1] += total
        spectra: dict[str, RuntimeSpectrumPrediction] = {}
        for location, (primary_rate, corrected_source_rate) in zip(locations, rates, strict=True):
            detector = self.configuration.detectors[location.detector_id]
            background = detector.background_cps_per_bin.copy()
            total_rate = corrected_source_rate + background
            live_fraction = 1.0
            if detector.dead_time_s > 0:
                live_fraction = 1.0 / (1.0 + np.sum(total_rate) * detector.dead_time_s)
                total_rate *= live_fraction
                primary_rate *= live_fraction
                corrected_source_rate *= live_fraction
                background *= live_fraction
            spectra[location.prim_path] = RuntimeSpectrumPrediction(
                total_rate,
                primary_rate,
                corrected_source_rate,
                background,
                live_fraction,
                self.configuration.buildup_model.model_name,
            )
        return spectra

    def expected_spectra(
        self,
        *,
        detector_paths: Iterable[str] | None = None,
        source_paths: Iterable[str] | None = None,
    ) -> dict[str, FloatArray]:
        return {
            path: prediction.total_cps_per_bin.copy()
            for path, prediction in self.expected_spectrum_components(
                detector_paths=detector_paths,
                source_paths=source_paths,
            ).items()
        }

    def expected_rates(
        self,
        *,
        detector_paths: Iterable[str] | None = None,
        source_paths: Iterable[str] | None = None,
    ) -> dict[str, float]:
        """Return total rates derived from the canonical binned calculation."""

        return {
            path: float(np.sum(rate))
            for path, rate in self.expected_spectra(
                detector_paths=detector_paths,
                source_paths=source_paths,
            ).items()
        }

    def measure(
        self,
        *,
        duration_s: float | None = None,
        detector_paths: Sequence[str] | None = None,
        source_paths: Sequence[str] | None = None,
        advance_physics: Callable[[], None] | None = None,
        simulation_time_s: Callable[[], float] | None = None,
        sample_period_s: float = 0.1,
        commit_callbacks: Sequence[Callable[[], object]] = (),
        capture_public_response: bool | None = None,
    ) -> tuple[MeasurementRecord, ...]:
        duration = self.configuration.duration_s if duration_s is None else float(duration_s)
        if duration <= 0:
            raise ValueError("duration_s must be positive")
        if advance_physics is not None or simulation_time_s is not None:
            if advance_physics is None or simulation_time_s is None:
                raise ValueError("live measurement requires both a physics step and clock")
            if source_paths is not None:
                raise ValueError("live public measurements cannot select simulator-only sources")
            return self._measure_live(
                duration,
                detector_paths=detector_paths,
                advance_physics=advance_physics,
                simulation_time_s=simulation_time_s,
                sample_period_s=sample_period_s,
                commit_callbacks=commit_callbacks,
                capture_public_response=capture_public_response,
            )
        spectra = self.expected_spectra(detector_paths=detector_paths, source_paths=source_paths)
        by_path = {detector.prim_path: detector for detector in self.detectors}
        return tuple(
            MeasurementRecord(
                detector_path=path,
                detector_id=by_path[path].detector_id,
                duration_s=duration,
                energy_bin_edges_keV=self.configuration.detectors[
                    by_path[path].detector_id
                ].energy_bin_edges_keV.copy(),
                expected_rate_cps_per_bin=rate.copy(),
                counts_per_bin=self.rng.poisson(rate * duration).astype(np.int64),
                buildup_model_name=self.configuration.buildup_model.model_name,
            )
            for path, rate in spectra.items()
        )

    def _measure_live(
        self,
        duration_s: float,
        *,
        detector_paths: Sequence[str] | None,
        advance_physics: Callable[[], None],
        simulation_time_s: Callable[[], float],
        sample_period_s: float,
        commit_callbacks: Sequence[Callable[[], object]],
        capture_public_response: bool | None,
    ) -> tuple[MeasurementRecord, ...]:
        """Advance physical time and observe rates throughout one acquisition."""

        from radcounter.isaac.runtime.acquisition import IsaacTimeResolvedAcquisition

        sequence = getattr(self, "_live_measurement_sequence", 0)
        self._live_measurement_sequence = sequence + 1
        acquisition = IsaacTimeResolvedAcquisition(
            self,
            integration_time_s=duration_s,
            maximum_sample_interval_s=min(sample_period_s, duration_s),
            seed=int(self.rng.integers(0, np.iinfo(np.int64).max)),
            detector_paths=detector_paths,
            commit_callbacks=commit_callbacks,
            measurement_prefix=f"live-{sequence}",
        )
        current = float(simulation_time_s())
        deadline = current + duration_s
        if capture_public_response is None:
            capture_public_response = any(
                getattr(d, "front_world", None) is not None for d in self.detectors
            )
        exposure = (
            _ExposureSampler(acquisition.detector_paths, current, deadline)
            if capture_public_response and self.belief_source_paths else None
        )

        def observe() -> None:
            n = len(acquisition.rate_samples)
            acquisition.sample(current, force=current >= deadline)
            if exposure is not None and len(acquisition.rate_samples) != n:
                moved = bool(acquisition.rate_samples[-1]["changed_geometry_paths"])
                exposure.sample(self, current, moved)

        observe()
        while current < deadline:
            advance_physics()
            updated = float(simulation_time_s())
            if not math.isfinite(updated) or updated <= current:
                raise RuntimeError("physical clock did not advance during measurement")
            current = updated
            observe()
        acquisition.finish(current)
        public = exposure.finish() if exposure is not None else None
        by_path = {location.prim_path: location for location in self.detectors}
        windows = [row for row in acquisition.evaluation_windows if row["complete"]]
        if len(windows) != len(acquisition.detector_paths):
            raise RuntimeError("live measurement did not finish exactly one window per detector")
        return tuple(
            MeasurementRecord(
                detector_path=str(row["detector_id"]),
                detector_id=by_path[str(row["detector_id"])].detector_id,
                duration_s=float(row["duration_s"]),
                energy_bin_edges_keV=np.asarray(row["energy_bin_edges_keV"], dtype=np.float64),
                expected_rate_cps_per_bin=(
                    np.asarray(row["expected_counts_by_component"]["total"], dtype=np.float64)
                    / float(row["duration_s"])
                ),
                counts_per_bin=np.asarray(row["counts_per_bin"], dtype=np.int64),
                buildup_model_name=self.configuration.buildup_model.model_name,
                started_sim_s=float(row["timestamp_sim_s"]),
                completed_sim_s=float(row["completed_sim_s"]),
                integration_rule="piecewise_linear_rate",
                public_exposure=public,
            )
            for row in windows
        )

    def fixed_response_snapshot(
        self, positions_world_m: FloatArray, detector_id: str = "gamma-counter",
        *, fronts_world: FloatArray | None = None,
    ) -> Any:
        """Evaluate one immutable pose set for offline countermeasure comparison."""

        from radcounter.core.experiments.effectiveness import FixedResponseSnapshot

        positions = np.asarray(positions_world_m, dtype=np.float64)
        if positions.ndim != 2 or positions.shape[1:] != (3,) or not len(positions):
            raise ValueError("fixed evaluation positions require nonempty shape (N, 3)")
        if not np.all(np.isfinite(positions)):
            raise ValueError("fixed evaluation positions must be finite")
        detector = self.configuration.detectors[detector_id]
        response_values = {
            "detector_id": detector_id,
            "energy_bin_edges_keV": detector.energy_bin_edges_keV.tolist(),
            "response_energy_keV": detector.response_energy_keV.tolist(),
            "effective_area_m2_per_bin": detector.effective_area_m2_per_bin.tolist(),
            "background_cps_per_bin": detector.background_cps_per_bin.tolist(),
            "dead_time_s": detector.dead_time_s,
        }
        model = self.configuration.buildup_model
        if isinstance(model, MultipleScatterModel):
            # A fixed comparison must use the same energy transport and probe.
            response_values["transport"] = {
                "name": model.model_name,
                "probe_radius_m": model.probe_radius_m,
                "world_bounds_m": model.world_bounds_m,
            }
            if model.local_bremsstrahlung:
                response_values["transport"]["local_bremsstrahlung"] = True
            if model.density_g_cm3 is not None:
                response_values["transport"]["density_g_cm3"] = model.settings["density_g_cm3"]
        fronts = _evaluation_fronts(detector, positions, fronts_world)
        table = None
        if isinstance(detector, DirectionalDetectorSpec):
            if fronts_world is None:
                response_values["front_world"] = detector.front_local.tolist()
            else:
                response_values["fronts_world"] = np.asarray(fronts).tolist()
            table = detector.angular_area_m2_per_bin
        # Keep the published response ID for isotropic detectors. Include
        # all angular slices once per fixed layout, even when two tables have
        # identical front responses. The table is immutable after loading.
        description = json.dumps(response_values, sort_keys=True).encode()
        cached = self._response_ids.get(detector_id)
        if cached is None or cached[0] != description or cached[1] is not table:
            key = hashlib.sha256(description)
            if table is not None:
                key.update(table)
            cached = (description, table, key.hexdigest())
            self._response_ids[detector_id] = cached
        digest = cached[2]
        original = self.detectors
        try:
            self.detectors = tuple(
                DetectorLocation(
                    f"/Evaluation/Fixed/{index}", detector_id, position.copy(), fronts[index]
                )
                for index, position in enumerate(positions)
            )
            responses = self.expected_spectrum_components()
            values = list(responses.values())
            return FixedResponseSnapshot(
                positions_world_m=positions,
                primary_cps=np.asarray([np.sum(value.primary_cps_per_bin) for value in values]),
                source_cps=np.asarray(
                    [np.sum(value.corrected_source_cps_per_bin) for value in values]
                ),
                background_cps=np.asarray(
                    [np.sum(value.background_cps_per_bin) for value in values]
                ),
                total_cps=np.asarray([np.sum(value.total_cps_per_bin) for value in values]),
                detector_response_id=digest,
            )
        finally:
            self.detectors = original

    def dose_proxy_map(
        self, positions_m: FloatArray, detector_id: str = "gamma-counter",
        *, fronts_world: FloatArray | None = None,
    ) -> FloatArray:
        if detector_id not in self.configuration.detectors:
            raise KeyError(f"unknown detector ID: {detector_id!r}")
        positions = np.asarray(positions_m, dtype=np.float64)
        if positions.ndim != 2 or positions.shape[1:] != (3,) or not np.isfinite(positions).all():
            raise ValueError("map positions require finite shape (N, 3)")
        fronts = _evaluation_fronts(
            self.configuration.detectors[detector_id], positions, fronts_world
        )
        original = self.detectors
        try:
            self.detectors = tuple(
                DetectorLocation(f"/DoseMap/{index}", detector_id, position, fronts[index])
                for index, position in enumerate(positions)
            )
            predictions = self.expected_spectrum_components()
            return np.asarray(
                [
                    float(np.sum(predictions[f"/DoseMap/{index}"].corrected_source_cps_per_bin))
                    for index in range(len(positions_m))
                ]
            )
        finally:
            self.detectors = original


def measurement_payload(
    records: Sequence[MeasurementRecord], *, evaluation: bool = False
) -> dict[str, object]:
    """Expose simulated expectations only when the evaluator explicitly requests them."""
    rows = [record.as_dict() for record in records]
    if not evaluation:
        for row in rows:
            row.pop("expected_rate_cps", None)
            row.pop("expected_rate_cps_per_bin", None)
    return {"measurements": rows}
