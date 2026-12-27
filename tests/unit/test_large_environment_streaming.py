from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest

from radcounter.core.environment.models import EnvironmentStreamingConfig
from radcounter.core.environment.streaming import (
    EnvironmentStreamingIndex,
    LargeEnvironmentBuilder,
    WorkingSetSelector,
    load_tile_lod,
)


@dataclass(frozen=True)
class _Mesh:
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    material_id: str = "concrete"
    collision: bool = True
    radiation_enabled: bool = False


@dataclass(frozen=True)
class _Scene:
    id: str
    source_digest: str
    meshes: tuple[_Mesh, ...]


def _scene() -> _Scene:
    vertices = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [20.0, 0.0, 0.0],
            [21.0, 0.0, 0.0],
            [20.0, 1.0, 0.0],
        ]
    )
    return _Scene(
        id="site",
        source_digest="abc",
        meshes=(_Mesh("floor", vertices, np.asarray([[0, 1, 2], [3, 4, 5]])),),
    )


def test_builder_creates_independent_tile_lods(tmp_path: Path) -> None:
    config = EnvironmentStreamingConfig(
        enabled=True,
        tile_size_m=10.0,
        lod_distances_m=(5.0,),
        lod_vertex_cluster_m=(0.0, 0.5),
    )
    path = LargeEnvironmentBuilder().build(_scene(), config, tmp_path)
    index = EnvironmentStreamingIndex.load(path)
    assert len(index.tiles) == 2
    assert all(len(tile.lods) == 2 for tile in index.tiles)
    assert len(load_tile_lod(index.tiles[0].lod(0).uri)) == 1


def test_campus_obstacles_force_a_detour_inside_the_road() -> None:
    usd = pytest.importorskip("pxr.Usd")
    from radcounter.isaac.planning.scene_candidates import (
        IsaacSceneFeasibilityProbe,
        SceneCandidateConfig,
    )

    from scripts.build_decommissioning_campus import (
        ROAD_CLEARANCE_M,
        ROAD_Y_M,
        author_transit_road,
    )

    stage = usd.Stage.CreateInMemory()
    author_transit_road(stage, "/World/Environment")
    probe = IsaacSceneFeasibilityProbe(
        stage, SceneCandidateConfig(mobile_clearance_m=ROAD_CLEARANCE_M)
    )
    start = np.asarray((16.0, -10.4, 0.0))
    goal = np.asarray((60.0, -10.4, 0.0))

    route = probe.plan_mobile_route(start, goal)

    assert route is not None and len(route) > 4
    assert all(ROAD_Y_M[0] < point[1] < ROAD_Y_M[1] for point in route)
    assert min(point[1] for point in route) < -10.8
    assert max(point[1] for point in route) > -8.0
    np.testing.assert_array_equal(route[-1], goal)


def test_work_hall_reroutes_through_its_second_portal(tmp_path: Path) -> None:
    usd = pytest.importorskip("pxr.Usd")
    from pxr import Gf, UsdGeom, UsdPhysics
    from radcounter.isaac.planning.scene_candidates import (
        IsaacSceneFeasibilityProbe,
        SceneCandidateConfig,
    )

    from scripts.build_decommissioning_campus import (
        HALL_DIVIDERS,
        HALL_Y_M,
        ROAD_CLEARANCE_M,
        author_campus_treatment_spots,
        author_transit_road,
        author_work_hall,
    )

    stage = usd.Stage.CreateInMemory()
    root = "/World/Environment"
    author_transit_road(stage, root)
    author_work_hall(stage, root)
    spots = author_campus_treatment_spots(stage, root, tmp_path, 11)
    probe = IsaacSceneFeasibilityProbe(
        stage, SceneCandidateConfig(mobile_clearance_m=ROAD_CLEARANCE_M)
    )
    start = np.asarray((59.55, -8.7, 0.0))
    centers = [spot["center_m"] for spot in spots]
    staging = [np.asarray((x - 1.25, y, 0.0)) for x, y, _ in centers]
    for departure, arrival in zip((start, *staging[:-1]), staging, strict=True):
        route = probe.plan_mobile_route(departure, arrival)
        assert route is not None and len(route) > 1
        assert all(HALL_Y_M[0] < point[1] < HALL_Y_M[1] for point in route)

    _, divider_x, (south, north) = HALL_DIVIDERS[0]

    def crossing_y(route):
        points = (start, *route)
        for a, b in zip(points, points[1:], strict=False):
            if a[0] < divider_x <= b[0]:
                return a[1] + (b[1] - a[1]) * (divider_x - a[0]) / (b[0] - a[0])
        pytest.fail("route did not cross the first divider")

    route = probe.plan_mobile_route(start, staging[-1])
    assert route is not None and north[0] < crossing_y(route) < north[1]

    obstruction = UsdGeom.Cube.Define(stage, root + "/VehicleBlockingNorthPortal")
    obstruction.CreateSizeAttr(2.0)
    obstruction.AddTranslateOp().Set(Gf.Vec3d(divider_x, sum(north) / 2, 1.0))
    obstruction.AddScaleOp().Set(Gf.Vec3f(0.8, (north[1] - north[0]) / 2, 1.0))
    UsdPhysics.CollisionAPI.Apply(obstruction.GetPrim())
    probe.invalidate_collision_cache()
    alternate = probe.plan_mobile_route(start, staging[-1])

    assert alternate is not None and south[0] < crossing_y(alternate) < south[1]
    assert all(HALL_Y_M[0] < point[1] < HALL_Y_M[1] for point in alternate)


def test_campus_spots_have_distinct_sourced_surfaces(tmp_path: Path) -> None:
    usd = pytest.importorskip("pxr.Usd")
    from pxr import Gf, UsdGeom, UsdPhysics
    from radcounter.isaac.planning.scene_candidates import (
        IsaacSceneFeasibilityProbe,
        SceneCandidateConfig,
    )
    from radcounter.isaac.robot.disposal import DisposalDisposition, disposal_configuration

    from scripts.build_decommissioning_campus import (
        author_campus_treatment_spots,
        author_work_hall,
        campus_treatment_spots,
    )

    spots = campus_treatment_spots(11)
    assert spots == campus_treatment_spots(11)
    assert tuple(spot.center_m for spot in spots) != tuple(
        spot.center_m for spot in campus_treatment_spots(12)
    )
    stage = usd.Stage.CreateInMemory()
    author_work_hall(stage, "/World/Environment")
    storage = disposal_configuration(stage, "/World/DisposalZone")
    assert storage.disposition is DisposalDisposition.SHIELDED_STORAGE
    assert len(storage.storage_geometry_paths) == 6
    records = author_campus_treatment_spots(stage, "/World/Environment", tmp_path, 11)
    assert len({record["surface_path"] for record in records}) == len(spots) == 3
    for spot, record in zip(spots, records, strict=True):
        prim = stage.GetPrimAtPath(record["surface_path"])
        assert prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI)
        assert prim.GetAttribute("rad:decon:enabled").Get()
        host, = prim.GetRelationship("rad:source:host").GetTargets()
        assert host.pathString == record["host_path"]
        host = UsdGeom.Cube.Get(stage, host)
        host_transform = host.ComputeLocalToWorldTransform(usd.TimeCode.Default()).GetInverse()
        points = np.asarray([host_transform.Transform(Gf.Vec3d(*point))
                             for point in UsdGeom.Mesh(prim).GetPointsAttr().Get()])
        np.testing.assert_allclose(points[:, 0], -0.5 - 0.010 / 0.46, atol=1e-4)
        assert np.all(np.abs(points[:, 1:]) < 0.5)
        map_path = prim.GetAttribute("rad:source:activityMapUri").Get()
        with np.load(map_path) as activity:
            faces = UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get()
            assert len(activity["activity_bq"]) == len(faces)
            assert np.sum(activity["activity_bq"]) == pytest.approx(spot.activity_bq)

    root = "/World/CountermeasureRobot"
    x, y, _ = spots[0].center_m
    base = UsdGeom.Xform.Define(stage, root + "/Base")
    base.AddTranslateOp().Set(Gf.Vec3d(x - 0.75, y, 0.0))
    arm = UsdGeom.Xform.Define(stage, root + "/ArmMount")
    arm.AddTranslateOp().Set(Gf.Vec3d(x - 0.45, y, 0.28))
    probe = IsaacSceneFeasibilityProbe(stage, SceneCandidateConfig(
        countermeasure_pose_path=str(arm.GetPath()),
        countermeasure_base_pose_path=str(base.GetPath()),
        mobile_clearance_m=0.55,
    ))
    start = probe.countermeasure_base_position()
    np.testing.assert_allclose(start, (x - 0.75, y, 0.0))
    next_x, next_y, _ = spots[1].center_m
    route = probe.plan_mobile_route(start, np.asarray((next_x - 0.75, next_y, 0.0)))
    assert route is not None and len(route) > 1


def test_campus_deposits_follow_floor_equipment_and_curved_pipe_hosts(tmp_path: Path) -> None:
    usd = pytest.importorskip("pxr.Usd")
    from pxr import UsdGeom, UsdPhysics
    from radcounter.isaac.runtime.simulation import IsaacRadiationSimulation

    from scripts.build_decommissioning_campus import (
        HALL_PIPES,
        author_campus_background_sources,
        author_transit_road,
        author_work_hall,
    )

    stage = usd.Stage.CreateNew(str(tmp_path / "campus.usda"))
    root = "/World/Environment"
    author_transit_road(stage, root)
    author_work_hall(stage, root)
    records = author_campus_background_sources(stage, root, tmp_path, 11)
    assert {record["kind"] for record in records} == {
        "runoff", "floor_cover", "equipment_face", "pipe_surface", "wheel_track",
    }
    assert len(records) > 15
    config = Path(__file__).resolve().parents[2] / "configs/scenarios/vertical_slice.runtime.json"
    simulation = IsaacRadiationSimulation.from_config(stage, config, require_native=False)
    sources_by_path = {source.prim_path: source for source in simulation.sources}
    for record in records:
        prim = stage.GetPrimAtPath(record["surface_path"])
        mesh = UsdGeom.Mesh(prim)
        host, = prim.GetRelationship("rad:source:host").GetTargets()
        assert str(host) == record["host_path"]
        assert stage.GetPrimAtPath(host).HasAPI(UsdPhysics.CollisionAPI)
        assert not prim.HasAPI(UsdPhysics.CollisionAPI)
        assert not prim.GetAttribute("rad:decon:enabled")
        assert np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3)
        source = sources_by_path[record["surface_path"]]
        assert len(source.positions_m) == len(mesh.GetFaceVertexCountsAttr().Get())
        assert source.activity_bq.sum() == pytest.approx(record["activity_bq"])
        if record["kind"] == "pipe_surface":
            name = host.GetParentPath().name
            _, (x, _, z), _, radius, _ = next(pipe for pipe in HALL_PIPES if pipe[0] == name)
            radial = np.linalg.norm(source.positions_m[:, (0, 2)] - (x, z), axis=1)
            assert np.all((radial > radius) & (radial < radius + 0.0031))


def test_campus_crosses_cable_cover_but_routes_around_low_broken_slab() -> None:
    usd = pytest.importorskip("pxr.Usd")
    from pxr import UsdPhysics
    from radcounter.isaac.planning.scene_candidates import (
        IsaacSceneFeasibilityProbe,
        SceneCandidateConfig,
    )

    from scripts.build_decommissioning_campus import author_work_hall

    stage = usd.Stage.CreateInMemory()
    root = "/World/Environment"
    author_work_hall(stage, root)
    probe = IsaacSceneFeasibilityProbe(stage, SceneCandidateConfig(mobile_clearance_m=0.55))
    terrain = root + "/WorkHall/FloorFeatures"
    cover = stage.GetPrimAtPath(terrain + "/CableCover")
    broken = terrain + "/BrokenSlab"
    start = np.asarray((61.0, -8.65, 0.0))
    after_cover = np.asarray((67.0, -8.65, 0.0))
    assert cover.HasAPI(UsdPhysics.CollisionAPI)
    assert len(probe.plan_mobile_route(start, after_cover)) == 1
    assert probe.bounds(broken)[1][2] == pytest.approx(0.064)
    assert not probe.mobile_base_pose_available(np.asarray((68.7, -7.65, 0.0)))
    route = probe.plan_mobile_route(after_cover, np.asarray((70.8, -8.65, 0.0)))
    assert route is not None and len(route) > 1
    assert min(point[1] for point in route) < -9.0


def test_selector_pins_radiation_segment_at_lod_zero(tmp_path: Path) -> None:
    config = EnvironmentStreamingConfig(
        enabled=True,
        tile_size_m=10.0,
        physics_radius_m=2.0,
        visual_radius_m=3.0,
        lod_distances_m=(2.0,),
        lod_vertex_cluster_m=(0.0, 0.5),
        max_loaded_tiles=1,
        max_loaded_triangles=1,
    )
    path = LargeEnvironmentBuilder().build(_scene(), config, tmp_path)
    index = EnvironmentStreamingIndex.load(path)
    pins = index.intersecting_segments(
        np.asarray([[-1.0, 0.5, 0.0]]),
        np.asarray([[25.0, 0.5, 0.0]]),
    )
    selected = WorkingSetSelector(index).select([[0.0, 0.0, 0.0]], pinned_lod0=pins)
    assert pins <= selected.keys()
    assert set(selected.values()) == {0}


def _wide_solid() -> _Mesh:
    return _Mesh(
        "solid",
        np.asarray([[0, 0, 0], [30, 0, 0], [0, 2, 0], [0, 0, 2]]),
        np.asarray([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]),
        collision=False,
        radiation_enabled=True,
    )


def test_tiles_preserve_solid_mesh_and_intersect_outside_centroid_cell(tmp_path: Path) -> None:
    solid = _wide_solid()
    scene = _Scene("site", "abc", (solid,))
    config = EnvironmentStreamingConfig(enabled=True, tile_size_m=5.0, max_tile_triangles=2)
    index = EnvironmentStreamingIndex.load(LargeEnvironmentBuilder().build(scene, config, tmp_path))
    (tile,) = index.tiles
    assert tile.grid == (3, 0, 0)
    assert tile.bounds_max_m == (30.0, 2.0, 2.0)
    (mesh,) = load_tile_lod(tile.lod(0).uri)
    np.testing.assert_array_equal(mesh.vertices_m[mesh.triangles], solid.vertices[solid.faces])
    assert index.intersecting_segments([[1.0, 0.2, -1.0]], [[1.0, 0.2, 3.0]]) == {tile.tile_id}
    assert index.intersecting_segments([[1.0, -0.2, -1.0]], [[1.0, -0.2, 3.0]]) == set()
    assert index.intersecting_segments(
        [[1.0, -0.2, -1.0]], [[1.0, -0.2, 3.0]], padding_m=0.25
    ) == {tile.tile_id}


def test_camera_uses_only_coarse_tiles_and_physics_keeps_exact_geometry(tmp_path: Path) -> None:
    config = EnvironmentStreamingConfig(
        enabled=True,
        tile_size_m=10.0,
        physics_radius_m=3.0,
        visual_radius_m=4.0,
        lod_distances_m=(100.0,),
        lod_vertex_cluster_m=(0.0, 0.25),
        max_loaded_tiles=1,
        max_loaded_triangles=1,
    )
    index_path = LargeEnvironmentBuilder().build(_scene(), config, tmp_path)
    index = EnvironmentStreamingIndex.load(index_path)
    first, second = index.tiles
    selector = WorkingSetSelector(index)
    assert selector.select([], visual_focus_points_m=[[20.0, 0.0, 0.0]]) == {second.tile_id: 1}
    assert selector.select([[0.0, 0.0, 0.0]], visual_focus_points_m=[[20.0, 0.0, 0.0]]) == {
        first.tile_id: 0
    }
    assert selector.select([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]]) == {
        first.tile_id: 0,
        second.tile_id: 0,
    }
    legacy_path = replace(index, schema="radcounter.environment-streaming.v1").save(
        tmp_path / "legacy.json"
    )
    legacy = EnvironmentStreamingIndex.load(legacy_path)
    assert WorkingSetSelector(legacy).select([], visual_focus_points_m=[[20.0, 0.0, 0.0]]) == {
        second.tile_id: 1
    }
    with pytest.raises(ValueError, match="Rebuild the legacy streaming index"):
        legacy.intersecting_segments(np.asarray([[0, 0, 0]]), np.asarray([[21, 1, 0]]))


def test_overview_keeps_more_tiles_within_the_triangle_budget(tmp_path: Path) -> None:
    config = EnvironmentStreamingConfig(
        enabled=True,
        tile_size_m=10.0,
        physics_radius_m=1.0,
        visual_radius_m=30.0,
        lod_distances_m=(2.0, 29.0),
        lod_vertex_cluster_m=(0.0, 0.25, 0.5),
        max_loaded_triangles=15,
    )
    path = LargeEnvironmentBuilder().build(_scene(), config, tmp_path)
    index = EnvironmentStreamingIndex.load(path)
    index = replace(
        index,
        tiles=tuple(
            replace(
                tile,
                lods=tuple(
                    replace(lod, triangle_count=count)
                    for lod, count in zip(tile.lods, (12, 10, 3), strict=True)
                ),
            )
            for tile in index.tiles
        ),
    )
    first, second = (tile.tile_id for tile in index.tiles)
    selector = WorkingSetSelector(index)
    camera = {"visual_focus_points_m": [(0.0, 0.0, 0.0)]}
    assert selector.select([], **camera) == {first: 1}
    assert selector.select([], overview=True, **camera) == {first: 2, second: 2}
    assert selector.select([], overview=True, pinned_lod0=[second], **camera) == {
        first: 2,
        second: 0,
    }


def test_usd_leases_preserve_exact_geometry_and_use_session_layer(tmp_path: Path) -> None:
    pytest.importorskip("pxr.Usd")
    from pxr import Usd, UsdGeom, UsdPhysics
    from radcounter.isaac.usd.large_environment import LargeEnvironmentUsdWriter
    from radcounter.isaac.usd.streaming_runtime import LargeEnvironmentRuntime, RadiationTileLease

    config = EnvironmentStreamingConfig(
        enabled=True,
        tile_size_m=5.0,
        physics_radius_m=1.0,
        visual_radius_m=8.0,
        max_changes_per_update=1,
        max_loaded_tiles=1,
    )
    scene = _Scene("site", "abc", (*_scene().meshes, _wide_solid()))
    index_path = LargeEnvironmentBuilder().build(scene, config, tmp_path)
    usd_path = LargeEnvironmentUsdWriter().write(index_path, tmp_path / "site.usda")
    stage = Usd.Stage.Open(str(usd_path))
    runtime = LargeEnvironmentRuntime.discover(stage)
    assert runtime is not None
    runtime.set_focus_points([])
    runtime.set_visual_focus_points([(18.0, 0.5, 0.0)])
    runtime.update()
    assert len(runtime.loaded_tiles) == 1
    assert min(runtime.loaded_tiles.values()) > 0
    assert runtime.physics_revision == 0
    coarse = [prim for prim in stage.Traverse() if prim.IsA(UsdGeom.Mesh)]
    assert coarse and all(not prim.HasAPI(UsdPhysics.CollisionAPI) for prim in coarse)
    assert all(not prim.GetAttribute("rad:material:id") for prim in coarse)

    near = np.asarray([[0.5, 0.5, 0.0]])
    far = np.asarray([[25.0, 0.5, 0.0]])
    with RadiationTileLease(runtime, near, near):
        assert runtime.statistics["radiation_pinned_tiles"] == 2
        with RadiationTileLease(runtime, near, far):
            assert len(runtime.loaded_tiles) == len(runtime.index.tiles) == 3
            assert set(runtime.loaded_tiles.values()) == {0}
            assert runtime.physics_revision == 3
            radiation = [prim for prim in stage.Traverse() if prim.GetAttribute("rad:material:id")]
            (solid,) = radiation
            assert not solid.HasAPI(UsdPhysics.CollisionAPI)
            assert solid.GetAttribute("rad:material:mode").Get() == "solid"
        assert runtime.statistics["radiation_pinned_tiles"] == 2
    assert runtime.statistics["radiation_pinned_tiles"] == 0
    np.testing.assert_allclose(runtime.world_bounds, [[0.0, 0.0, 0.0], [30.0, 2.0, 2.0]])
    stage.GetRootLayer().Save()
    reopened = Usd.Stage.Open(str(usd_path))
    assert all(not prim.HasAuthoredPayloads() for prim in reopened.Traverse())
    runtime.close()
    assert runtime.loaded_tiles == {}
    assert all(not prim.HasAuthoredPayloads() for prim in stage.Traverse())


def test_usd_auto_focus_tracks_live_bases_and_detectors(tmp_path: Path) -> None:
    pytest.importorskip("pxr.Usd")
    from pxr import Gf, Sdf, Usd, UsdGeom
    from radcounter.isaac.usd.large_environment import LargeEnvironmentUsdWriter
    from radcounter.isaac.usd.streaming_runtime import LargeEnvironmentRuntime

    config = EnvironmentStreamingConfig(
        enabled=True,
        tile_size_m=5.0,
        physics_radius_m=1.0,
        visual_radius_m=2.0,
        unload_hysteresis_m=0.0,
        max_changes_per_update=1,
    )
    index_path = LargeEnvironmentBuilder().build(_scene(), config, tmp_path)
    usd_path = LargeEnvironmentUsdWriter().write(index_path, tmp_path / "site.usda")
    stage = Usd.Stage.Open(str(usd_path))
    robot = UsdGeom.Xform.Define(stage, "/World/Robot")
    robot.GetPrim().CreateAttribute("rad:robot:id", Sdf.ValueTypeNames.String).Set("robot")
    base = UsdGeom.Xform.Define(stage, "/World/Robot/Base")
    base_position = base.AddTranslateOp()
    base_position.Set(Gf.Vec3d(20.5, 0.0, 0.0))
    runtime = LargeEnvironmentRuntime.discover(stage)
    assert runtime is not None
    runtime.set_focus_paths([str(base.GetPath())])
    first, second = (tile.tile_id for tile in runtime.index.tiles)
    runtime.update()
    assert runtime.loaded_tiles == {second: 0}

    detector = UsdGeom.Xform.Define(stage, "/World/Detector")
    detector.GetPrim().CreateAttribute("rad:role", Sdf.ValueTypeNames.String).Set("detector")
    runtime.update()
    assert runtime.loaded_tiles == {first: 0, second: 0}
    base_position.Set(Gf.Vec3d(0.5, 0.0, 0.0))
    runtime.update()
    assert runtime.loaded_tiles == {first: 0}
    runtime.close()
