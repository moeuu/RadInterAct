"""Linear photon response from native collision histories and next-event scoring.

A cloud depends on the committed Embree scene and the emitting sites. Scoring
depends additionally on receiver pose and energy response. Activities enter
only after both steps, so contact treatment never invalidates a geometric
kernel or creates a new transport random stream on its own.
"""

from __future__ import annotations

import importlib
import math
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np
from numpy.typing import ArrayLike, NDArray

from radcounter.core.models.config import EmissionCone, PhotonDensities
from radcounter.core.models.radiation import DirectionalDetectorSpec, MaterialSpec
from radcounter.core.radiation.materials import MaterialTable
from radcounter.core.radiation.partial_cache import segment_indices_in_bounds

_TABLE = Path(__file__).with_name("photon_interactions.npz")


def _densities(data, override: PhotonDensities | None) -> NDArray[np.float64]:
    base = data["density_g_cm3"]
    if override is None:
        return base
    values = PhotonDensities.model_validate(override).model_dump(exclude_none=True)
    names = data["materials"].tolist()
    adjusted = base.copy()
    for name, value in values.items():
        adjusted[names.index(name)] = value
    if adjusted[0] >= adjusted[1:].min():
        raise ValueError("air density must be below all solid densities")
    return adjusted


def photon_materials(density_g_cm3: PhotonDensities | None = None) -> MaterialTable:
    """Return tabulated primary coefficients for the same named materials."""
    with np.load(_TABLE, allow_pickle=False) as data:
        scale = _densities(data, density_g_cm3) / data["density_g_cm3"]
        energy = data["energy_keV"]
        return MaterialTable(
            tuple(
                MaterialSpec(str(name), energy, rates[:, 0] * factor)
                for name, rates, factor in zip(
                    data["materials"], data["coefficients_m_inv"], scale, strict=True
                )
            )
        )


@lru_cache(maxsize=256)
def _line_seed(root: int, energy_keV: float) -> int:
    """Assign one reproducible stream per line, independent of spectrum ordering."""
    bits = int(np.float64(energy_keV).view(np.uint64))
    sequence = np.random.SeedSequence(root, spawn_key=(bits & 0xFFFFFFFF, bits >> 32))
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


@lru_cache(maxsize=2)
def _interaction_tables(
    local_bremsstrahlung: bool = False, density_g_cm3: PhotonDensities | None = None
) -> tuple[tuple[str, ...], Any]:
    native = importlib.import_module("_radcounter_embree")
    if not hasattr(native, "InteractionTables"):
        raise RuntimeError("rebuild the RadInterAct native backend with scripts/build_native.sh")
    with np.load(_TABLE, allow_pickle=False) as data:
        materials = tuple(data["materials"].tolist())
        if materials[0] != "air" or len(set(materials)) != len(materials):
            raise ValueError("invalid photon material index")
        # A denser solid displaces a lighter one at coincident CAD volumes.
        # The native path sweep uses the row order as the material priority.
        density = data["density_g_cm3"]
        if (
            density.shape != (len(materials),)
            or not np.isfinite(density).all()
            or density[0] <= 0
            or (np.diff(density) <= 0).any()
        ):
            raise ValueError("photon materials must be ordered by increasing density")
        coefficients = data["coefficients_m_inv"]
        order = slice(None)
        actual = _densities(data, density_g_cm3)
        scale = actual / density
        if density_g_cm3 is not None:
            coefficients *= scale[:, None, None]
            order = np.argsort(actual, kind="stable")
        extra = ()
        if local_bremsstrahlung:
            with np.load(_TABLE.with_name("electron_stopping.npz"), allow_pickle=False) as values:
                if tuple(values["materials"]) != materials or not np.array_equal(
                    values["density_g_cm3"], density
                ):
                    raise ValueError("electron and photon materials differ")
                stopping = values["stopping"]
                # The tabulated CSDA range is a length. Energy and the
                # radiative fraction are unchanged at fixed composition.
                stopping[:, :, 1] /= scale[:, None]
                extra = (stopping[order],)
        tables = native.InteractionTables(
            data["energy_keV"],
            coefficients[order],
            data["fluorescence_keV"][order],
            data["angular_probability"][order],
            *extra,
        )
        return tuple(data["materials"][order].tolist()), tables


class _Cache:
    def __init__(self, identity: tuple, budget: int) -> None:
        self.identity = identity
        self.budget = budget
        self.entries: OrderedDict[tuple, tuple[Any, int, tuple | None]] = OrderedDict()
        self.probes: OrderedDict[tuple, tuple[Any, int, tuple | None]] = OrderedDict()
        self.profiles: dict[tuple, tuple[tuple, int]] = {}
        self.size = 0
        self.probe_bytes = 0
        self.edits: tuple = ()

    def retain_for_motion(self, previous: _Cache, edit: tuple) -> None:
        """Only the immediately preceding USD revision can supply candidate paths."""
        before, after, boxes = edit
        scene, revision, materials = self.identity
        if previous.identity != (scene, before, materials) or after != revision or not boxes:
            return
        self.edits = boxes
        for key, (item, size, profile) in previous.probes.items():
            if key[0] == "probe":
                self.add(("direct", *key[1:]), item[0].copy(), size - item.nbytes, profile)
        for key, (item, size, profile) in previous.entries.items():
            if key[0] in ("paths", "blocks") and len(boxes) <= 8:
                self.add(("previous", key), item, size - item.nbytes, profile)

    def take_previous(self, key: tuple) -> Any:
        entry = self.entries.pop(("previous", key), None)
        if entry is None:
            return None
        self._release(entry)
        return entry[0]

    def profile(self, grid: NDArray, area: NDArray) -> tuple | None:
        """Share one content key across probes, including later calls and other sources."""
        if grid.nbytes + area.nbytes > self.budget:
            return None
        storage = area.base
        if not (
            isinstance(storage, bytes) and len(storage) == area.nbytes and area.flags.c_contiguous
        ):
            storage = area.tobytes()
        key = (grid.tobytes(), area.shape, storage)
        return self.profiles.get(key, (key, 0))[0]

    def _release(self, entry: tuple[Any, int, tuple | None]) -> None:
        _, size, profile = entry
        self.size -= size
        if profile is not None:
            shared, count = self.profiles[profile]
            if count == 1:
                del self.profiles[profile]
                self.size -= len(shared[0]) + len(shared[2])
            else:
                self.profiles[profile] = (shared, count - 1)

    def unchanged_apertures(self, origins: NDArray, probe: NDArray, radius: float) -> NDArray:
        # Every ray ending on a scoring sphere lies within radius of the
        # center segment. Include Embree's single-precision ray roundoff.
        scale = max(1.0, np.abs(origins).max(), np.abs(probe).max())
        margin = radius + 8 * np.finfo(np.float32).eps * scale
        targets = np.broadcast_to(probe, origins.shape)
        clear = np.ones(len(origins), dtype=bool)
        for lo, hi in self.edits:
            clear[segment_indices_in_bounds(origins, targets, lo - margin, hi + margin)] = False
        return clear

    def _queue(self, key: tuple) -> OrderedDict:
        return self.probes if key[0] in ("probe", "direct") else self.entries

    def get(self, key: tuple) -> Any:
        queue = self._queue(key)
        value = queue.get(key)
        if value is None:
            return None
        queue.move_to_end(key)
        return value[0]

    def _remove(self, queue: OrderedDict, key: tuple) -> None:
        entry = queue.pop(key)
        if queue is self.probes:
            self.probe_bytes -= entry[1]
        self._release(entry)

    def add(
        self,
        key: tuple,
        value: Any,
        key_bytes: int,
        profile: tuple | None = None,
        *,
        streaming: bool = False,
    ) -> None:
        if self.budget == 0:
            return
        size = value.nbytes + key_bytes
        shared_bytes = 0 if profile is None else len(profile[0]) + len(profile[2])
        if size + shared_bytes > self.budget:
            return
        queue = self._queue(key)
        if key in queue:
            self._remove(queue, key)
        if profile is not None:
            # Pin this table before evicting anything that may be its last user.
            shared, count = self.profiles.get(profile, (profile, 0))
            if count == 0:
                self.size += shared_bytes
            self.profiles[profile] = (shared, count + 1)
        # A spectrum may span more collision clouds than fit in memory.
        # Protect small response columns from a sequential scan of those
        # clouds. Both queues may borrow all space when the other is empty.
        probe_bytes = size if queue is self.probes else 0
        under_pressure = self.size + size > self.budget
        while self.size + size > self.budget:
            prefer_history = self.probe_bytes + probe_bytes <= self.budget // 4
            if self.entries and (prefer_history or not self.probes):
                self._remove(self.entries, next(iter(self.entries)))
            else:
                self._remove(self.probes, next(iter(self.probes)))
        queue[key] = (value, size, profile)
        if streaming and under_pressure:
            # LRU insertion policy for a long line spectrum. A scan larger
            # than memory would otherwise evict each cloud just before its
            # turn at the next probe pose. A real hit promotes it as usual.
            queue.move_to_end(key, last=False)
        self.probe_bytes += probe_bytes
        self.size += size


@dataclass(frozen=True)
class MultipleScatterModel:
    """Photon transport in a finite volume of air with closed solid meshes.

    Histories are divided equally among quadrature elements, rounded up to
    whole histories. The same seed is used for repeated predictions. Every
    emission line must be covered by the instrument response. Secondary
    photons below its lowest knot are treated as undetectable.
    A positive probe radius switches from the point kernel to finite aperture
    scoring, with area normalization applied before folding the response.
    Local bremsstrahlung is an optional solid-state continuum approximation,
    without explicit electron tracking or transport across interfaces.
    With paired_aperture, the random directions used for scoring restart
    at each emission so identical paths use identical samples across poses.
    With separate_line_streams, distinct photon energies get separate draws
    while each line retains its own stream as the scene changes.
    """

    histories: int = 4096
    seed: int = 96487
    workers: int = 4
    probe_radius_m: float = 0.038
    world_bounds_m: tuple[tuple[float, ...], ...] | None = None
    cache_mib: int = 96
    first_flight_bias: float = 0.0
    local_bremsstrahlung: bool = False
    uncollided_only: bool = False
    importance_cone: EmissionCone | None = None
    density_g_cm3: PhotonDensities | None = None
    rayleigh_samples: int = 0
    paired_aperture: bool = False
    separate_line_streams: bool = False
    # Matched motion controls. Static queries always use the same kernels.
    motion_reuse: str = "scores"
    measure_reuse: bool = False
    _scenes: WeakKeyDictionary = field(
        default_factory=WeakKeyDictionary, init=False, repr=False, compare=False
    )
    _stats: dict[str, int] = field(default_factory=dict, init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.motion_reuse not in ("direct", "flights", "scores"):
            raise ValueError("motion_reuse must be direct, flights or scores")
        if any(type(n) is not int or n < 1 for n in (self.histories, self.workers)):
            raise ValueError("positive integer histories and workers required")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError("invalid transport seed")
        if type(self.cache_mib) is not int or self.cache_mib < 0:
            raise ValueError("invalid scatter cache budget")
        if not np.isfinite(self.probe_radius_m) or self.probe_radius_m < 0:
            raise ValueError("invalid probe radius")
        if not 0 <= self.first_flight_bias < 1:
            raise ValueError("first_flight_bias must be in [0,1)")
        if type(self.rayleigh_samples) is not int or self.rayleigh_samples < 0:
            raise ValueError("rayleigh_samples must be a nonnegative integer")
        if self.rayleigh_samples and self.probe_radius_m == 0:
            raise ValueError("rayleigh_samples requires a finite probe")
        if type(self.paired_aperture) is not bool:
            raise ValueError("paired_aperture must be a boolean")
        if type(self.separate_line_streams) is not bool:
            raise ValueError("separate_line_streams must be a boolean")
        if self.paired_aperture and self.probe_radius_m == 0:
            raise ValueError("paired_aperture requires a finite probe")
        if type(self.local_bremsstrahlung) is not bool:
            raise ValueError("local_bremsstrahlung must be a boolean")
        if type(self.uncollided_only) is not bool:
            raise ValueError("uncollided_only must be a boolean")
        if self.density_g_cm3 is not None:
            object.__setattr__(
                self, "density_g_cm3", PhotonDensities.model_validate(self.density_g_cm3)
            )
        if self.importance_cone is not None:
            object.__setattr__(
                self, "importance_cone", EmissionCone.model_validate(self.importance_cone)
            )
        if self.uncollided_only and (
            self.local_bremsstrahlung or self.first_flight_bias or self.importance_cone
            or self.rayleigh_samples or self.paired_aperture or self.separate_line_streams
        ):
            raise ValueError("uncollided transport has no sampled collision processes")
        if self.world_bounds_m is not None:
            box = np.asarray(self.world_bounds_m, dtype=float)
            if box.shape != (2, 3) or not np.isfinite(box).all() or (box[0] >= box[1]).any():
                raise ValueError("world_bounds_m requires two ordered finite XYZ corners")
            object.__setattr__(self, "world_bounds_m", tuple(map(tuple, box)))
        self._stats.update(
            histories=0,
            collisions=0,
            scored_probes=0,
            cached_probes=0,
            reused_apertures=0,
            blocks=0,
            reused_blocks=0,
        )
        if self.measure_reuse:
            self._stats.update(relaunched_histories=0, rescored_pairs=0)

    @property
    def model_name(self) -> str:
        """The matched direct control has a distinct measurement identity."""
        return "uncollided" if self.uncollided_only else "multiple_scatter"

    @property
    def settings(self) -> dict[str, Any]:
        """Runtime configuration with the transport seed separate from counting noise."""
        geometry = {
            "mode": self.model_name,
            "workers": self.workers,
            "probe_radius_m": self.probe_radius_m,
            "world_bounds_m": self.world_bounds_m,
            "cache_mib": self.cache_mib,
        }
        if self.motion_reuse != "scores":
            geometry["motion_reuse"] = self.motion_reuse
        if self.density_g_cm3 is not None:
            geometry["density_g_cm3"] = self.density_g_cm3.model_dump(exclude_none=True)
        if self.uncollided_only:
            return geometry
        if self.importance_cone is not None:
            geometry["importance_cone"] = self.importance_cone.model_dump(mode="json")
        if self.rayleigh_samples:
            geometry["rayleigh_samples"] = self.rayleigh_samples
        if self.paired_aperture:
            geometry["paired_aperture"] = True
        if self.separate_line_streams:
            geometry["separate_line_streams"] = True
        return {
            **geometry,
            "histories": self.histories,
            "seed": self.seed,
            "first_flight_bias": self.first_flight_bias,
            "local_bremsstrahlung": self.local_bremsstrahlung,
        }

    @property
    def statistics(self) -> dict[str, int]:
        """Return cumulative transport effort and current cache occupancy."""
        return {**self._stats, "cached_bytes": sum(c.size for c in self._scenes.values())}

    def clear(self) -> None:
        """Drop all clouds and response matrices without modifying the scene."""
        self._scenes.clear()

    def factors(self, *_args: Any, **_kwargs: Any) -> NDArray[np.float64]:
        raise ValueError("multiple scattering requires 3D geometry and a detector response curve")

    def _scene_cache(self, transport: Any, identity: tuple) -> _Cache:
        cache = self._scenes.get(transport)
        if cache is None or cache.identity != identity:
            previous = cache
            cache = _Cache(identity, self.cache_mib * 1024**2)
            edit = getattr(transport, "latest_photon_edit", None)
            if previous is not None and edit is not None:
                cache.retain_for_motion(previous, edit)
            self._scenes[transport] = cache
        return cache

    def _line(
        self,
        cache: _Cache,
        bounds: Any,
        origins: NDArray,
        site_key: bytes,
        detectors: NDArray,
        poses: NDArray,
        fronts: NDArray | None,
        multiline: bool,
        energy: float,
        response: tuple[NDArray, NDArray, tuple | None],
        minimum: float,
        *,
        scatter_only: bool = False,
    ) -> NDArray[np.float64]:
        scene, _, materials = cache.identity
        names, physics = _interaction_tables(self.local_bremsstrahlung, self.density_g_cm3)
        grid, area, profile = response
        source_key = (energy, float(grid[0]), site_key)
        response_key = (source_key, minimum, profile)
        key_bytes = origins.nbytes + poses.strides[0]
        result = np.empty((2, len(origins), len(detectors), area.shape[-1]))
        missing = []
        if profile is None:
            missing = list(range(len(poses)))
        else:
            for j, location in enumerate(poses):
                item = cache.get(("probe", response_key, location.tobytes()))
                if item is None:
                    missing.append(j)
                else:
                    result[:, :, j, :] = item
        self._stats["cached_probes"] += len(detectors) - len(missing)
        if not missing:
            return result
        # Arm path retention at the first geometry edit. Static CAD and
        # moving receivers only need the compact collision cloud.
        track = (
            bool(cache.edits)
            and self.motion_reuse != "direct"
            and len(cache.edits) <= 8
            and not self.uncollided_only
            and not self.first_flight_bias
            and not self.local_bremsstrahlung
            and max(len(origins), self.histories) * 1024 <= cache.budget
        )
        path_key = ("paths", source_key)
        cloud = cache.get(path_key)
        if cloud is None:
            # Stage configurations can list materials unused by active
            # geometry. Missing rows are rejected by the native scene only
            # when a resident attenuator actually references that material.
            mapping = [names.index(name) if name in names else len(names) for name in materials]
            world: ArrayLike | None = self.world_bounds_m
            if world is None:
                # A receiver query must not change the scattering volume of
                # other receivers. Derive the box only from resident geometry.
                world = (
                    np.array(bounds) + np.array([[-5.0], [5.0]])
                    if bounds
                    else np.array([[-50.0] * 3, [50.0] * 3])
                )
            cone = self.importance_cone
            cloud = scene.launch_photons(
                physics,
                mapping,
                origins,
                np.asarray(world),
                energy,
                self.histories,
                _line_seed(self.seed, energy) if self.separate_line_streams else self.seed,
                self.workers,
                float(grid[0]),
                self.first_flight_bias,
                trace_collisions=not self.uncollided_only,
                record_flights=track,
                prior=cache.take_previous(path_key) if track else None,
                edits=np.asarray(cache.edits) if track and cache.edits else None,
                importance_cone=(
                    (*cone.axis_world, cone.half_angle_deg, cone.mixture_fraction)
                    if cone is not None
                    else None
                ),
            )
            self._stats["histories"] += cloud.histories
            self._stats["collisions"] += cloud.collisions
            self._stats["blocks"] += cloud.block_count
            self._stats["reused_blocks"] += cloud.reused_blocks
            if self.measure_reuse:
                self._stats["relaunched_histories"] += cloud.relaunched_histories
            cache.add(path_key, cloud, origins.nbytes, streaming=multiline and not cache.edits)
        # Bound temporary storage when a map requests many receiver poses.
        for i in range(0, len(missing), 64):
            indices = missing[i : i + 64]
            previous_columns = {}
            reuse = None
            if cache.edits and profile is not None:
                for k, j in enumerate(indices):
                    prior = cache.get(("direct", response_key, poses[j].tobytes()))
                    if prior is not None:
                        if reuse is None:
                            reuse = np.zeros((len(origins), len(indices)), dtype=bool)
                        previous_columns[k] = prior
                        reuse[:, k] = cache.unchanged_apertures(
                            origins, detectors[j], self.probe_radius_m
                        )
            # Block scores have a fixed reduction order. Both the complete
            # detector response and the order of these receiver positions
            # must match before any previous contributions may be kept.
            block_scores = None
            has_scores = False
            if track and profile is not None and self.motion_reuse == "scores":
                knots = area.size // area.shape[-1]
                width = knots if area.shape[-1] > 2 * knots else area.shape[-1]
                shape = (cloud.block_count, len(indices), width)
                storage = 8 * math.prod(shape) + key_bytes + grid.nbytes + area.nbytes
                if storage <= cache.budget // 4:
                    block_key = ("blocks", response_key, poses[indices].tobytes())
                    block_scores = cache.take_previous(block_key)
                    has_scores = block_scores is not None
                    if not has_scores:
                        block_scores = np.empty(shape, dtype=float)
            counts = np.zeros(cloud.block_count, dtype=np.uintp) if self.measure_reuse else None
            values = scene.score_photons(
                cloud,
                detectors[indices],
                grid,
                area,
                minimum,
                self.probe_radius_m,
                self.workers,
                np.ones((len(origins), len(indices)), dtype=bool) if scatter_only else reuse,
                block_scores=block_scores,
                previous_scores=has_scores,
                **({"rescore_counts": counts} if counts is not None else {}),
                **({"rayleigh_samples": self.rayleigh_samples} if self.rayleigh_samples else {}),
                **({"paired_aperture": True} if self.paired_aperture else {}),
                **({"fronts": fronts[indices]} if fronts is not None else {}),
            )
            if counts is not None:
                self._stats["rescored_pairs"] += int(counts.sum())
            if reuse is not None:
                for k, prior in previous_columns.items():
                    np.copyto(values[0, :, k], prior, where=reuse[:, k, None])
                self._stats["reused_apertures"] += int(reuse.sum())
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError("invalid native scattering response")
            self._stats["scored_probes"] += len(indices)
            if block_scores is not None:
                cache.add(block_key, block_scores, origins.nbytes + len(block_key[-1]), profile)
            result[:, :, indices, :] = values
            if profile is None:
                continue
            for k, j in enumerate(indices):
                cache.add(
                    ("probe", response_key, poses[j].tobytes()),
                    values[:, :, k, :].copy(),
                    key_bytes,
                    profile,
                )
        return result

    def kernel(
        self,
        transport: Any,
        origins_m: ArrayLike,
        detectors_m: ArrayLike,
        energies_keV: ArrayLike,
        yields: ArrayLike,
        detector: Any,
        minimum_distance_m: float = 0.01,
        *,
        fronts_world: ArrayLike | None = None,
        angular_area_m2_per_bin: ArrayLike | None = None,
        scatter_only: bool = False,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return primary and total kernels (source, detector, bin) in cps/Bq.

        This linear operation excludes background, dead time and sampling
        noise. Sites can be reweighted or combined before electronics.

        For an axisymmetric instrument specify one outward front vector per
        probe and areas of shape (cosine, incident energy, pulse bin). The
        first axis spans [-1, 1] uniformly, from back to front. Include the
        projected area in these values; the last slice must be the on-axis
        response in detector. Each incoming ray is scored independently.

        For extra independent batches on a fixed scene, scatter_only skips
        deterministic aperture quadrature. It returns zero and the scattered
        term. Add the original primary once when combining those batches.
        """
        if type(scatter_only) is not bool or (scatter_only and self.uncollided_only):
            raise ValueError("scatter_only requires a scattering model and a boolean flag")
        sites = np.ascontiguousarray(origins_m, dtype=float)
        positions = np.ascontiguousarray(detectors_m, dtype=float)
        energy = np.asarray(energies_keV, dtype=float)
        lines = np.asarray(yields, dtype=float)
        if sites.ndim != 2 or sites.shape[1] != 3 or positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError("source and detector positions must have three coordinates")
        if (
            energy.ndim != 1
            or not len(energy)
            or lines.shape not in ((len(energy),), (len(sites), len(energy)))
        ):
            raise ValueError("photon yields must align with the source and energy axes")
        if not all(np.isfinite(a).all() for a in (sites, positions, energy, lines)):
            raise ValueError("nonfinite spectral kernel input")
        if np.any(lines < 0) or np.any(energy <= 0):
            raise ValueError("photon yields must be nonnegative and energies positive")
        if not np.isfinite(minimum_distance_m) or minimum_distance_m <= 0:
            raise ValueError("a positive minimum distance is required")
        fronts = angular_area = None
        calibrated = isinstance(detector, DirectionalDetectorSpec)
        if calibrated:
            if angular_area_m2_per_bin is not None:
                raise ValueError("cannot override the detector's angular calibration")
            angular_area_m2_per_bin = detector.angular_area_m2_per_bin
        if (fronts_world is None) != (angular_area_m2_per_bin is None):
            raise ValueError("receiver fronts and angular response must be supplied together")
        if fronts_world is not None:
            fronts = np.ascontiguousarray(fronts_world, dtype=float)
            if (
                fronts.shape != positions.shape
                or not np.isfinite(fronts).all()
                or np.any(~np.any(fronts != 0, axis=1))
            ):
                raise ValueError("one finite nonzero front direction is required per receiver")
            angular_area = np.ascontiguousarray(angular_area_m2_per_bin, dtype=float)
            if not calibrated and (
                angular_area.ndim != 3
                or len(angular_area) < 2
                or not np.isfinite(angular_area).all()
                or angular_area.min() < 0
                or not np.array_equal(angular_area[-1], detector.effective_area_m2_per_bin)
            ):
                raise ValueError("invalid angular response or inconsistent on-axis effective area")
        output = np.zeros((2, len(sites), len(positions), detector.energy_bin_count))
        if len(sites) and len(positions) and np.any(lines):
            if not hasattr(transport, "photon_scene"):
                raise ValueError("multiple scattering requires the native Embree scene")
            # One acquisition must never mix a cached line at one pose with
            # a fresh line at a later pose. The caller still serializes edits.
            scene, materials = transport.photon_scene()
            revision, bounds = scene.scatter_state
            identity = (scene, revision, materials)
            # Never read or overwrite cached full responses with partial scores.
            cache = _Cache(identity, 0) if scatter_only else self._scene_cache(transport, identity)
            # Share one snapshot of the response and poses across the entire
            # spectrum. Oversized tables still benefit from cached paths.
            grid = np.ascontiguousarray(detector.response_energy_keV, dtype=float)
            area = np.ascontiguousarray(detector.effective_area_m2_per_bin, dtype=float)
            if (
                grid.ndim != 1
                or area.ndim != 2
                or len(grid) < 2
                or len(grid) != len(area)
                or area.shape[1] != detector.energy_bin_count
            ):
                raise ValueError("detector response grid and areas must align")
            poses = positions
            if angular_area is not None:
                poses = np.column_stack((positions, fronts))
                area = angular_area
            response = (grid, area, cache.profile(grid, area))
            site_key = sites.tobytes()
            for e, scales in zip(energy, lines.T, strict=True):
                if not np.any(scales):
                    continue
                rates = self._line(
                    cache,
                    bounds,
                    sites,
                    site_key,
                    positions,
                    poses,
                    fronts,
                    len(energy) > 1,
                    float(e),
                    response,
                    minimum_distance_m,
                    **({"scatter_only": True} if scatter_only else {}),
                )
                output += rates * np.reshape(scales, (-1, 1, 1))
            current, names = transport.photon_scene()
            if current is not scene or current.scatter_state[0] != revision or names != materials:
                self._scenes.pop(transport, None)
                raise RuntimeError("radiation geometry changed during spectrum calculation")
        output[1] += output[0]
        return output[0], output[1]
