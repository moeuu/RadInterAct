"""Rate-limited USD payload streaming around active robots and radiation rays."""

from __future__ import annotations

import weakref
from collections.abc import Sequence
from functools import cached_property
from itertools import product

import numpy as np

from radcounter.core.environment.streaming import (
    EnvironmentStreamingIndex,
    WorkingSetSelector,
)


class LargeEnvironmentRuntime:
    """Maintain USD payloads on the Kit main thread using session-layer edits."""

    def __init__(self, stage, environment_prim_path: str = "/World/Environment") -> None:
        from pxr import Sdf, Tf, Usd

        self._stage = stage
        self._root_path = Sdf.Path(environment_prim_path)
        root = stage.GetPrimAtPath(self._root_path)
        index_uri = self._asset_uri(root.GetAttribute("rad:stream:indexUri"))
        self.index = EnvironmentStreamingIndex.load(index_uri)
        schema = root.GetAttribute("rad:stream:indexSchema").Get()
        if schema and schema != self.index.schema:
            raise ValueError("The streaming USD and its tile index have different schemas")
        self.selector = WorkingSetSelector(self.index)
        self._tile_by_id = {tile.tile_id: tile for tile in self.index.tiles}
        self._prim_by_id = {}
        for prim in root.GetChildren():
            tile_id = prim.GetAttribute("rad:stream:tileId").Get()
            if tile_id:
                self._prim_by_id[str(tile_id)] = prim
        if self._tile_by_id.keys() != self._prim_by_id.keys():
            raise ValueError("The streaming USD and its tile index have different tile IDs")
        self._loaded: dict[str, int] = {}
        self._focus_points: list[tuple[float, float, float]] | None = None
        self._visual_focus_points: list[tuple[float, float, float]] = []
        self._visual_overview = False
        self._focus_paths: tuple = ()
        self._discovered_focus_paths: tuple | None = None
        self._radiation_pins: set[str] = set()
        self._radiation_leases: dict[object, set[str]] = {}
        self._subscription = None
        self._frame = 0
        self.revision = 0
        self.physics_revision = 0

        reference = weakref.ref(self)

        def changed(notice, _sender):
            runtime = reference()
            if runtime is not None:
                runtime._invalidate_focus_paths(notice)

        self._notice_callback = changed
        self._notice = Tf.Notice.Register(Usd.Notice.ObjectsChanged, changed, stage)
        self._notice_finalizer = weakref.finalize(self, self._notice.Revoke)

    @classmethod
    def discover(
        cls, stage, environment_prim_path: str = "/World/Environment"
    ) -> LargeEnvironmentRuntime | None:
        prim = stage.GetPrimAtPath(environment_prim_path)
        if not prim or not prim.IsValid():
            return None
        enabled = prim.GetAttribute("rad:stream:enabled").Get()
        return cls(stage, environment_prim_path) if enabled else None

    def start(self) -> None:
        import omni.kit.app

        if self._subscription is None:
            stream = omni.kit.app.get_app().get_update_event_stream()
            self._subscription = stream.create_subscription_to_pop(
                self._on_update,
                name="radcounter-large-environment-streaming",
            )

    def stop(self) -> None:
        self._subscription = None

    def close(self) -> None:
        self.stop()
        self._notice_finalizer()
        for tile_id in tuple(self._loaded):
            self._unload(tile_id)
        self._radiation_pins.clear()
        self._radiation_leases.clear()

    @property
    def stage(self):
        return self._stage

    @property
    def world_bounds(self) -> tuple[np.ndarray, np.ndarray] | None:
        if not len(self._bounds_corners):
            return None
        transform = self._environment_transform()
        world = self._bounds_corners @ transform[:3, :3] + transform[3, :3]
        return world.min(axis=0), world.max(axis=0)

    @cached_property
    def _bounds_corners(self) -> np.ndarray:
        if not self.index.tiles:
            return np.empty((0, 3))
        lower = np.min([tile.bounds_min_m for tile in self.index.tiles], axis=0)
        upper = np.max([tile.bounds_max_m for tile in self.index.tiles], axis=0)
        return np.asarray(list(product(*zip(lower, upper, strict=True))))

    def set_focus_points(self, points_m: Sequence[Sequence[float]]) -> None:
        self._focus_points = [tuple(float(value) for value in point) for point in points_m]

    def set_focus_paths(self, paths: Sequence[str]) -> None:
        from pxr import Sdf

        self._focus_points = None
        self._focus_paths = tuple(Sdf.Path(path) for path in paths)
        self._discovered_focus_paths = None

    def set_visual_focus_points(
        self, points_m: Sequence[Sequence[float]], *, overview: bool = False
    ) -> None:
        self._visual_focus_points = [tuple(float(value) for value in point) for point in points_m]
        self._visual_overview = overview

    def _segment_tiles(self, origins_m: np.ndarray, targets_m: np.ndarray) -> set[str]:
        return self.index.intersecting_segments(
            self._local_points(origins_m),
            self._local_points(targets_m),
            padding_m=self.selector.config.radiation_segment_padding_m,
        )

    def _load_pins(self, tiles: set[str]) -> None:
        for tile_id in sorted(tiles):
            if self._loaded.get(tile_id) != 0:
                self._load(tile_id, 0)

    def pin_radiation_segments(
        self,
        origins_m: np.ndarray,
        targets_m: np.ndarray,
    ) -> None:
        pins = self._segment_tiles(origins_m, targets_m)
        self._load_pins(pins)
        self._radiation_pins = pins

    def clear_radiation_pins(self) -> None:
        self._radiation_pins.clear()

    @property
    def _pinned_tiles(self) -> set[str]:
        return self._radiation_pins.union(*self._radiation_leases.values())

    @property
    def loaded_tiles(self) -> dict[str, int]:
        return dict(self._loaded)

    @property
    def statistics(self) -> dict[str, int]:
        return {
            "loaded_tiles": len(self._loaded),
            "loaded_triangles": sum(
                self._triangle_count(tile_id, level)
                for tile_id, level in self._loaded.items()
            ),
            "radiation_pinned_tiles": len(self._pinned_tiles),
        }

    def _triangle_count(self, tile_id: str, level: int) -> int:
        return self._tile_by_id[tile_id].lod(level).triangle_count

    def update(self) -> None:
        physics = self._focus_points
        if physics is None:
            physics = self._points_at_paths(
                tuple(dict.fromkeys((*self._focus_paths, *self._discover_focus_paths())))
            )
        desired = self.selector.select(
            self._local_points(physics),
            visual_focus_points_m=self._local_points(self._visual_focus_points),
            loaded=self._loaded,
            pinned_lod0=self._pinned_tiles,
            overview=self._visual_overview,
        )
        self._load_pins({tile_id for tile_id, level in desired.items() if level == 0})
        budget = self.selector.config.max_changes_per_update
        for tile_id in sorted(self._loaded.keys() - desired.keys())[:budget]:
            self._unload(tile_id)
            budget -= 1

        def growth(tile_id: str) -> int:
            current = self._loaded.get(tile_id)
            previous = self._triangle_count(tile_id, current) if current is not None else 0
            return self._triangle_count(tile_id, desired[tile_id]) - previous

        triangles = self.statistics["loaded_triangles"]
        changes = (tile_id for tile_id in desired if self._loaded.get(tile_id) != desired[tile_id])
        # Shrink existing display payloads before adding or upgrading others.
        for tile_id in sorted(changes, key=lambda key: growth(key) > 0):
            if budget == 0:
                break
            lod = desired[tile_id]
            additional = growth(tile_id)
            config = self.selector.config
            if (
                (tile_id not in self._loaded and len(self._loaded) >= config.max_loaded_tiles)
                or (additional > 0 and triangles + additional > config.max_loaded_triangles)
            ):
                continue
            self._load(tile_id, lod)
            triangles += additional
            budget -= 1

    def _on_update(self, _event) -> None:
        self._frame += 1
        if self._frame % self.selector.config.update_interval_frames == 0:
            self.update()

    @staticmethod
    def _asset_uri(attribute) -> str:
        from pxr import Sdf

        asset = attribute.Get()
        if not asset or not asset.path:
            raise ValueError(f"Missing streaming asset: {attribute.GetPath()}")
        if asset.resolvedPath:
            return asset.resolvedPath
        stack = attribute.GetPropertyStack()
        return Sdf.ComputeAssetPathRelativeToLayer(stack[0].layer, asset.path)

    def _load(self, tile_id: str, lod: int) -> None:
        from pxr import Sdf, Usd

        prim = self._prim_by_id[tile_id]
        path = prim.GetPath()
        uri = self._asset_uri(prim.GetAttribute(f"rad:stream:lod{lod}Uri"))
        payload_path = Sdf.Path("/EnvironmentTile")
        layer = Sdf.Layer.FindOrOpen(uri)
        if layer is None or layer.GetPrimAtPath(payload_path) is None:
            raise RuntimeError(f"Cannot load streaming tile {tile_id} LOD {lod} from {uri}")
        prior = self._loaded.get(tile_id)
        with Usd.EditContext(self._stage, self._stage.GetSessionLayer()):
            self._stage.Unload(path)
            try:
                if not prim.GetPayloads().SetPayloads([Sdf.Payload(uri, payload_path)]):
                    raise RuntimeError(f"Cannot author streaming payload at {path}")
                self._stage.Load(path)
                if not any(spec.layer == layer for spec in prim.GetPrimStack()):
                    raise RuntimeError(f"Streaming payload {uri} did not compose at {path}")
            except Exception:
                self._unload(tile_id)
                raise
        self._loaded[tile_id] = lod
        self.revision += 1
        if lod == 0 or prior == 0:
            self.physics_revision += 1

    def _unload(self, tile_id: str) -> None:
        from pxr import Usd

        prim = self._prim_by_id[tile_id]
        with Usd.EditContext(self._stage, self._stage.GetSessionLayer()):
            self._stage.Unload(prim.GetPath())
            prim.GetPayloads().ClearPayloads()
        prior = self._loaded.pop(tile_id, None)
        if prior is not None:
            self.revision += 1
            if prior == 0:
                self.physics_revision += 1

    def _invalidate_focus_paths(self, notice) -> None:
        if any(
            not path.HasPrefix(self._root_path)
            for path in notice.GetResyncedPaths()
        ) or any(
            path.name in {"rad:stream:focus", "rad:robot:id", "rad:role"}
            for path in notice.GetChangedInfoOnlyPaths()
        ):
            self._discovered_focus_paths = None

    def _discover_focus_paths(self) -> tuple:
        from pxr import Usd

        if self._discovered_focus_paths is None:
            paths = []
            iterator = iter(Usd.PrimRange.Stage(self._stage))
            for prim in iterator:
                path = prim.GetPath()
                if path == self._root_path:
                    iterator.PruneChildren()
                    continue
                role = prim.GetAttribute("rad:role").Get()
                is_robot = bool(prim.GetAttribute("rad:robot:id").Get())
                tagged = bool(prim.GetAttribute("rad:stream:focus").Get())
                if is_robot:
                    tagged = not self._focus_paths
                if tagged or role in {"detector", "detector_station"}:
                    paths.append(path)
            self._discovered_focus_paths = tuple(paths)
        return self._discovered_focus_paths

    def _points_at_paths(self, paths: tuple) -> list[tuple[float, float, float]]:
        from pxr import UsdGeom

        cache = UsdGeom.XformCache()
        points = []
        for path in paths:
            prim = self._stage.GetPrimAtPath(path)
            if prim and prim.IsA(UsdGeom.Xformable):
                points.append(tuple(cache.GetLocalToWorldTransform(prim).ExtractTranslation()))
        return points

    def _environment_transform(self) -> np.ndarray:
        from pxr import UsdGeom

        root = self._stage.GetPrimAtPath(self._root_path)
        return np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(root))

    def _local_points(self, points) -> np.ndarray:
        values = np.asarray(points, dtype=np.float64)
        if values.size == 0:
            return values.reshape((0, 3))
        world_to_local = np.linalg.inv(self._environment_transform())
        return values @ world_to_local[:3, :3] + world_to_local[3, :3]


class RadiationTileLease:
    """Load all intersected LOD0 payloads before tracing, including nested leases."""

    def __init__(
        self,
        runtime: LargeEnvironmentRuntime,
        origins_m: np.ndarray,
        targets_m: np.ndarray,
    ) -> None:
        self.runtime = runtime
        self.origins_m = origins_m
        self.targets_m = targets_m

    def __enter__(self) -> LargeEnvironmentRuntime:
        if self in self.runtime._radiation_leases:
            raise RuntimeError("A radiation tile lease is already active")
        pins = self.runtime._segment_tiles(self.origins_m, self.targets_m)
        self.runtime._load_pins(pins)
        self.runtime._radiation_leases[self] = pins
        return self.runtime

    def __exit__(self, *_exc_info: object) -> None:
        self.runtime._radiation_leases.pop(self, None)
