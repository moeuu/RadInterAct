"""Out-of-core tiling, LOD generation, and working-set selection.

The conversion step may consume the source reader's normal memory footprint,
but the generated cache is independently loadable per tile and per LOD. Runtime
code never needs to materialize the complete normalized environment.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from .models import EnvironmentStreamingConfig

_INDEX_SCHEMA = "radcounter.environment-streaming.v2"
_LEGACY_SCHEMA = "radcounter.environment-streaming.v1"


@dataclass(frozen=True)
class TileLod:
    level: int
    uri: str
    triangle_count: int
    vertex_count: int


@dataclass(frozen=True)
class EnvironmentTile:
    tile_id: str
    grid: tuple[int, int, int]
    bounds_min_m: tuple[float, float, float]
    bounds_max_m: tuple[float, float, float]
    lods: tuple[TileLod, ...]

    @property
    def center_m(self) -> np.ndarray:
        return (
            np.asarray(self.bounds_min_m, dtype=np.float64)
            + np.asarray(self.bounds_max_m, dtype=np.float64)
        ) * 0.5

    def lod(self, level: int) -> TileLod:
        return min(self.lods, key=lambda item: (abs(item.level - level), item.level))


@dataclass(frozen=True)
class EnvironmentStreamingIndex:
    environment_id: str
    source_digest: str
    tile_size_m: float
    config: Mapping[str, Any]
    tiles: tuple[EnvironmentTile, ...]
    schema: str = _INDEX_SCHEMA

    @cached_property
    def _spatial(self) -> _TileBoundsIndex:
        return _TileBoundsIndex(self.tiles)

    def save(self, path: str | Path) -> Path:
        target = Path(path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": self.schema,
            "environment_id": self.environment_id,
            "source_digest": self.source_digest,
            "tile_size_m": self.tile_size_m,
            "config": dict(self.config),
            "tiles": [
                {
                    "tile_id": tile.tile_id,
                    "grid": list(tile.grid),
                    "bounds_min_m": list(tile.bounds_min_m),
                    "bounds_max_m": list(tile.bounds_max_m),
                    "lods": [asdict(lod) for lod in tile.lods],
                }
                for tile in self.tiles
            ],
        }
        target.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> EnvironmentStreamingIndex:
        source = Path(path).expanduser().resolve()
        payload = json.loads(source.read_text(encoding="utf-8"))
        if payload.get("schema") not in {_INDEX_SCHEMA, _LEGACY_SCHEMA}:
            raise ValueError(f"Unsupported streaming index: {payload.get('schema')!r}")
        tiles = []
        for item in payload["tiles"]:
            lods = tuple(TileLod(**lod) for lod in item["lods"])
            resolved_lods = tuple(
                TileLod(
                    level=lod.level,
                    uri=str(source.parent / lod.uri),
                    triangle_count=lod.triangle_count,
                    vertex_count=lod.vertex_count,
                )
                for lod in lods
            )
            tiles.append(
                EnvironmentTile(
                    tile_id=item["tile_id"],
                    grid=tuple(item["grid"]),
                    bounds_min_m=tuple(item["bounds_min_m"]),
                    bounds_max_m=tuple(item["bounds_max_m"]),
                    lods=resolved_lods,
                )
            )
        return cls(
            environment_id=payload["environment_id"],
            source_digest=payload["source_digest"],
            tile_size_m=float(payload["tile_size_m"]),
            config=payload["config"],
            tiles=tuple(tiles),
            schema=payload["schema"],
        )

    def intersecting_segments(
        self,
        origins_m: np.ndarray,
        targets_m: np.ndarray,
        padding_m: float = 0.0,
    ) -> set[str]:
        origins = np.atleast_2d(np.asarray(origins_m, dtype=np.float64))
        targets = np.atleast_2d(np.asarray(targets_m, dtype=np.float64))
        if origins.shape != targets.shape or origins.ndim != 2 or origins.shape[1] != 3:
            raise ValueError("origins_m and targets_m must both have shape (N, 3)")
        if not np.isfinite(origins).all() or not np.isfinite(targets).all():
            raise ValueError("radiation segment coordinates must be finite")
        if not np.isfinite(padding_m) or padding_m < 0.0:
            raise ValueError("radiation segment padding must be finite and nonnegative")
        if not len(origins):
            return set()
        if self.schema == _LEGACY_SCHEMA:
            raise ValueError(
                "Rebuild the legacy streaming index and its USD before radiation tracing. "
                "Legacy tiles could split solid geometry and omit cross-cell bounds."
            )
        hits = self._spatial.intersections(origins, targets, padding_m)
        return {self.tiles[i].tile_id for i in hits}


@dataclass(frozen=True)
class TileMesh:
    name: str
    vertices_m: np.ndarray
    triangles: np.ndarray
    metadata: Mapping[str, Any]


def load_tile_lod(uri: str | Path) -> tuple[TileMesh, ...]:
    with np.load(Path(uri), allow_pickle=False) as archive:
        count = int(np.asarray(archive["mesh_count"]).reshape(-1)[0])
        meshes = []
        for index in range(count):
            raw_metadata = str(np.asarray(archive[f"mesh_{index}_metadata"]).item())
            meshes.append(
                TileMesh(
                    name=str(np.asarray(archive[f"mesh_{index}_name"]).item()),
                    vertices_m=np.asarray(archive[f"mesh_{index}_vertices"], dtype=np.float64),
                    triangles=np.asarray(archive[f"mesh_{index}_triangles"], dtype=np.int64),
                    metadata=json.loads(raw_metadata),
                )
            )
    return tuple(meshes)


class LargeEnvironmentBuilder:
    """Builds independently loadable 3-D tiles and deterministic visual LODs."""

    def build(
        self,
        scene: Any,
        config: EnvironmentStreamingConfig,
        output_directory: str | Path,
    ) -> Path:
        if not config.enabled:
            raise ValueError("Environment streaming must be enabled")
        output = Path(output_directory).expanduser().resolve()
        tile_directory = output / "tiles"
        tile_directory.mkdir(parents=True, exist_ok=True)
        buckets: dict[tuple[int, int, int], list[TileMesh]] = {}
        collision = getattr(getattr(scene, "import_config", None), "collision", None)

        for mesh_index, mesh in enumerate(scene.meshes):
            vertices = _mesh_vertices(mesh)
            triangles = _mesh_triangles(mesh)
            if len(triangles) == 0:
                continue
            metadata = _mesh_metadata(mesh)
            if collision is not None:
                metadata["collision"] = collision.enabled and metadata.get("collision", True)
                metadata["collision_approximation"] = collision.approximation.value
            name = _mesh_name(mesh, mesh_index)
            if metadata.get("radiation_enabled", False):
                # Embree interprets intervals per mesh. Splitting a solid into
                # open tile fragments breaks that interval pairing.
                compact_vertices, compact_triangles = _compact_mesh(vertices, triangles)
                center = (compact_vertices.min(axis=0) + compact_vertices.max(axis=0)) * 0.5
                key = tuple(int(value) for value in np.floor(center / config.tile_size_m))
                buckets.setdefault(key, []).append(
                    TileMesh(name, compact_vertices, compact_triangles, metadata)
                )
                continue
            centroids = vertices[triangles].mean(axis=1)
            keys = np.floor(centroids / config.tile_size_m).astype(np.int64)
            unique_keys, inverse, counts = np.unique(
                keys, axis=0, return_inverse=True, return_counts=True
            )
            order = np.argsort(inverse, kind="stable")
            groups = np.split(order, counts.cumsum()[:-1])
            for key_array, group in zip(unique_keys, groups, strict=True):
                selected = triangles[group]
                compact_vertices, compact_triangles = _compact_mesh(vertices, selected)
                key = tuple(int(value) for value in key_array)
                buckets.setdefault(key, []).append(
                    TileMesh(
                        name=f"{name}_{len(buckets.get(key, [])):03d}",
                        vertices_m=compact_vertices,
                        triangles=compact_triangles,
                        metadata=metadata,
                    )
                )

        tiles: list[EnvironmentTile] = []
        for grid in sorted(buckets):
            shards = _pack_shards(buckets[grid], config.max_tile_triangles)
            for shard_index, shard in enumerate(shards):
                tile_id = f"x{grid[0]:+07d}_y{grid[1]:+07d}_z{grid[2]:+07d}_s{shard_index:03d}"
                lods = []
                for level, cluster_m in enumerate(config.lod_vertex_cluster_m):
                    lod_meshes = (
                        shard
                        if level == 0 or cluster_m <= 0
                        else tuple(_cluster_mesh(mesh, cluster_m) for mesh in shard)
                    )
                    relative = Path("tiles") / f"{tile_id}.lod{level}.npz"
                    _write_tile(output / relative, lod_meshes)
                    lods.append(
                        TileLod(
                            level=level,
                            uri=relative.as_posix(),
                            triangle_count=sum(len(mesh.triangles) for mesh in lod_meshes),
                            vertex_count=sum(len(mesh.vertices_m) for mesh in lod_meshes),
                        )
                    )
                lower, upper = _shard_bounds(shard)
                tiles.append(
                    EnvironmentTile(
                        tile_id=tile_id,
                        grid=grid,
                        bounds_min_m=tuple(float(value) for value in lower),
                        bounds_max_m=tuple(float(value) for value in upper),
                        lods=tuple(lods),
                    )
                )

        environment_id = getattr(scene, "environment_id", None)
        if environment_id is None:
            environment_id = scene.id
        source_digest = getattr(scene, "source_sha256", None)
        if source_digest is None:
            source_digest = scene.source_digest
        index = EnvironmentStreamingIndex(
            environment_id=str(environment_id),
            source_digest=str(source_digest),
            tile_size_m=config.tile_size_m,
            config=config.model_dump(mode="json"),
            tiles=tuple(tiles),
        )
        return index.save(output / "streaming-index.json")


class WorkingSetSelector:
    """Selects a bounded tile/LOD working set around robots and sensors."""

    def __init__(self, index: EnvironmentStreamingIndex) -> None:
        self.index = index
        self.config = EnvironmentStreamingConfig.model_validate(index.config)
        self._tile_numbers = {tile.tile_id: i for i, tile in enumerate(index.tiles)}

    def select(
        self,
        focus_points_m: Sequence[Sequence[float]],
        *,
        visual_focus_points_m: Sequence[Sequence[float]] = (),
        loaded: Mapping[str, int] | None = None,
        pinned_lod0: Iterable[str] = (),
        overview: bool = False,
    ) -> dict[str, int]:
        physics_points = _focus_array(focus_points_m)
        camera_points = _focus_array(visual_focus_points_m)
        if len(physics_points) == 0 and len(camera_points) == 0:
            physics_points = np.asarray([self.config.initial_focus_world_m], dtype=np.float64)
        loaded = loaded or {}
        forced = {self._tile_numbers[tile_id] for tile_id in pinned_lod0}
        physics = self.index._spatial.nearby(physics_points, self.config.physics_radius_m)
        visual_points = np.concatenate((physics_points, camera_points))
        visual = self.index._spatial.nearby(visual_points, self.config.visual_radius_m)
        if loaded and self.config.unload_hysteresis_m > 0.0:
            # Hysteresis applies only to the existing working set. Avoid
            # searching the enlarged radius for every other tile.
            resident = np.asarray([self._tile_numbers[tile_id] for tile_id in loaded])
            distances = self.index._spatial.distances(visual_points, resident)
            keep_radius = self.config.visual_radius_m + self.config.unload_hysteresis_m
            visual.update(
                (int(number), float(distance))
                for number, distance in zip(resident, distances, strict=True)
                if distance <= keep_radius
            )
        ranked: list[tuple[int, float, str, int, int]] = []
        for number in forced | physics.keys() | visual.keys():
            tile = self.index.tiles[number]
            distance = visual.get(number, float("inf"))
            priority = 0 if number in forced else 1 if number in physics else 2
            if priority < 2:
                info = tile.lod(0)
                if info.level != 0:
                    raise ValueError(f"Physical tile {tile.tile_id} has no LOD0")
            else:
                display_lods = (lod for lod in tile.lods if lod.level > 0)
                if overview:
                    # Favor broad coverage when the camera frames the whole site.
                    info = max(display_lods, key=lambda lod: lod.level, default=None)
                else:
                    desired = max(1, self._lod_for_distance(distance))
                    info = min(
                        display_lods,
                        key=lambda lod: (abs(lod.level - desired), lod.level),
                        default=None,
                    )
                if info is None:
                    continue
            ranked.append((priority, distance, tile.tile_id, info.level, info.triangle_count))

        ranked.sort()
        selected: dict[str, int] = {}
        triangles = 0
        for priority, _distance, tile_id, lod, count in ranked:
            if priority == 2 and len(selected) >= self.config.max_loaded_tiles:
                continue
            if priority == 2 and triangles + count > self.config.max_loaded_triangles:
                continue
            selected[tile_id] = lod
            triangles += count
        return selected

    def _lod_for_distance(self, distance_m: float) -> int:
        level = 0
        for threshold in self.config.lod_distances_m:
            if distance_m >= threshold:
                level += 1
        return min(level, len(self.config.lod_vertex_cluster_m) - 1)


def _mesh_vertices(mesh: Any) -> np.ndarray:
    for name in ("vertices_m", "vertices"):
        if hasattr(mesh, name):
            value = np.asarray(getattr(mesh, name), dtype=np.float64)
            if value.ndim == 2 and value.shape[1] == 3:
                return value
    raise ValueError("Environment mesh does not expose Nx3 vertices")


def _mesh_triangles(mesh: Any) -> np.ndarray:
    for name in ("triangles", "faces"):
        if hasattr(mesh, name):
            value = np.asarray(getattr(mesh, name), dtype=np.int64)
            if value.ndim == 2 and value.shape[1] == 3:
                return value
    raise ValueError("Environment mesh does not expose Mx3 triangles")


def _mesh_name(mesh: Any, fallback: int) -> str:
    return str(getattr(mesh, "name", f"mesh_{fallback:04d}"))


def _mesh_metadata(mesh: Any) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    aliases = {
        "material_id": "material_id",
        "visual": "visual",
        "visual_enabled": "visual",
        "collision": "collision",
        "collision_enabled": "collision",
        "radiation_enabled": "radiation_enabled",
        "source_node": "source_node",
    }
    for name, output_name in aliases.items():
        if hasattr(mesh, name):
            value = getattr(mesh, name)
            if isinstance(value, (str, int, float, bool)) or value is None:
                metadata[output_name] = value
    extra = getattr(mesh, "metadata", None)
    if isinstance(extra, Mapping):
        metadata.update(
            {
                str(key): value
                for key, value in extra.items()
                if isinstance(value, (str, int, float, bool)) or value is None
            }
        )
    return metadata


def _compact_mesh(
    vertices: np.ndarray,
    triangles: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    used, inverse = np.unique(triangles.reshape(-1), return_inverse=True)
    return vertices[used], inverse.reshape((-1, 3)).astype(np.int64)


def _pack_shards(
    meshes: Sequence[TileMesh],
    maximum_triangles: int,
) -> tuple[tuple[TileMesh, ...], ...]:
    pieces: list[TileMesh] = []
    for mesh in meshes:
        if mesh.metadata.get("radiation_enabled", False):
            pieces.append(mesh)
            continue
        for start in range(0, len(mesh.triangles), maximum_triangles):
            vertices, triangles = _compact_mesh(
                mesh.vertices_m,
                mesh.triangles[start : start + maximum_triangles],
            )
            pieces.append(TileMesh(mesh.name, vertices, triangles, mesh.metadata))
    shards: list[list[TileMesh]] = []
    current: list[TileMesh] = []
    count = 0
    for piece in pieces:
        piece_count = len(piece.triangles)
        if current and count + piece_count > maximum_triangles:
            shards.append(current)
            current = []
            count = 0
        current.append(piece)
        count += piece_count
    if current:
        shards.append(current)
    return tuple(tuple(shard) for shard in shards)


def _shard_bounds(
    shard: Sequence[TileMesh],
) -> tuple[np.ndarray, np.ndarray]:
    # Bounds must also include any rounding introduced by the float32 payload.
    lower = np.min([mesh.vertices_m.min(axis=0) for mesh in shard], axis=0).astype(np.float32)
    upper = np.max([mesh.vertices_m.max(axis=0) for mesh in shard], axis=0).astype(np.float32)
    return lower, upper


def _cluster_mesh(mesh: TileMesh, cell_m: float) -> TileMesh:
    if len(mesh.vertices_m) == 0:
        return mesh
    keys = np.floor(mesh.vertices_m / cell_m + 0.5).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    clustered = np.zeros((int(inverse.max()) + 1, 3), dtype=np.float64)
    counts = np.bincount(inverse)
    np.add.at(clustered, inverse, mesh.vertices_m)
    clustered /= counts[:, None]
    triangles = inverse[mesh.triangles]
    valid = (
        (triangles[:, 0] != triangles[:, 1])
        & (triangles[:, 1] != triangles[:, 2])
        & (triangles[:, 0] != triangles[:, 2])
    )
    triangles = triangles[valid]
    if len(triangles):
        canonical = np.sort(triangles, axis=1)
        _, keep = np.unique(canonical, axis=0, return_index=True)
        triangles = triangles[np.sort(keep)]
        clustered, triangles = _compact_mesh(clustered, triangles)
    return TileMesh(mesh.name, clustered, triangles, mesh.metadata)


def _write_tile(path: Path, meshes: Sequence[TileMesh]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"mesh_count": np.asarray([len(meshes)], dtype=np.int32)}
    for index, mesh in enumerate(meshes):
        payload[f"mesh_{index}_name"] = np.asarray(mesh.name)
        payload[f"mesh_{index}_vertices"] = np.asarray(mesh.vertices_m, dtype=np.float32)
        payload[f"mesh_{index}_triangles"] = np.asarray(mesh.triangles, dtype=np.int32)
        payload[f"mesh_{index}_metadata"] = np.asarray(
            json.dumps(dict(mesh.metadata), sort_keys=True)
        )
    np.savez_compressed(path, **payload)


def _focus_array(points: Sequence[Sequence[float]]) -> np.ndarray:
    values = np.asarray(points, dtype=np.float64)
    if values.shape == (0,):
        return values.reshape((0, 3))
    values = np.atleast_2d(values)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError("focus point coordinates must be a finite (N, 3) array")
    return values


@dataclass(frozen=True)
class _BoundsNode:
    lower: np.ndarray
    upper: np.ndarray
    tiles: np.ndarray | None
    children: tuple[_BoundsNode, ...] = ()


class _TileBoundsIndex:
    """Static AABB hierarchy; tiles may span several cells or share one grid key."""

    def __init__(self, tiles: Sequence[EnvironmentTile]) -> None:
        self.lower = np.asarray([tile.bounds_min_m for tile in tiles]).reshape((-1, 3))
        self.upper = np.asarray([tile.bounds_max_m for tile in tiles]).reshape((-1, 3))
        if not np.isfinite(self.lower).all() or not np.isfinite(self.upper).all():
            raise ValueError("tile bounds must be finite")
        if np.any(self.lower > self.upper):
            raise ValueError("tile lower bounds must not exceed upper bounds")
        centers = (self.lower + self.upper) * 0.5

        def split(numbers: np.ndarray) -> _BoundsNode:
            lower = self.lower[numbers].min(axis=0)
            upper = self.upper[numbers].max(axis=0)
            if len(numbers) <= 24:
                return _BoundsNode(lower, upper, numbers)
            axis = int(np.ptp(centers[numbers], axis=0).argmax())
            middle = len(numbers) // 2
            order = np.argpartition(centers[numbers, axis], middle)
            left, right = numbers[order[:middle]], numbers[order[middle:]]
            return _BoundsNode(lower, upper, None, (split(left), split(right)))

        self.root = split(np.arange(len(tiles))) if tiles else None

    @staticmethod
    def _distances(points: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
        delta = np.maximum(np.maximum(lower - points, points - upper), 0.0)
        return np.linalg.norm(delta, axis=-1)

    def distances(self, points: np.ndarray, tiles: np.ndarray) -> np.ndarray:
        return self._distances(
            points[:, None, :], self.lower[tiles], self.upper[tiles]
        ).min(axis=0)

    def nearby(self, points: np.ndarray, radius: float) -> dict[int, float]:
        nearby: dict[int, float] = {}

        def visit(node: _BoundsNode, candidates: np.ndarray) -> None:
            relevant = candidates[self._distances(candidates, node.lower, node.upper) <= radius]
            if not len(relevant):
                return
            if node.children:
                for child in node.children:
                    visit(child, relevant)
            else:
                assert node.tiles is not None
                distances = self.distances(relevant, node.tiles)
                nearby.update(
                    (int(number), float(distance))
                    for number, distance in zip(node.tiles, distances, strict=True)
                    if distance <= radius
                )

        if self.root is not None and len(points):
            visit(self.root, points)
        return nearby

    def intersections(
        self, origins: np.ndarray, targets: np.ndarray, padding: float
    ) -> set[int]:
        intersected: set[int] = set()
        directions = targets - origins
        parallel = directions == 0.0
        slope = np.where(parallel, 1.0, directions)

        def hits(numbers: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
            start = origins[numbers]
            lo, hi = lower - padding, upper + padding
            along = parallel[numbers]
            first = (lo - start) / slope[numbers]
            second = (hi - start) / slope[numbers]
            entry = np.where(along, 0.0, np.minimum(first, second)).max(axis=1)
            exit_ = np.where(along, 1.0, np.maximum(first, second)).min(axis=1)
            outside = np.any(along & ((start < lo) | (start > hi)), axis=1)
            return ~outside & (np.maximum(entry, 0.0) <= np.minimum(exit_, 1.0))

        def visit(node: _BoundsNode, numbers: np.ndarray) -> None:
            numbers = numbers[hits(numbers, node.lower, node.upper)]
            if not len(numbers):
                return
            if node.children:
                for child in node.children:
                    visit(child, numbers)
            else:
                assert node.tiles is not None
                intersected.update(
                    int(tile)
                    for tile in node.tiles
                    if hits(numbers, self.lower[tile], self.upper[tile]).any()
                )

        if self.root is not None:
            visit(self.root, np.arange(len(origins)))
        return intersected
