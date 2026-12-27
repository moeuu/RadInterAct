"""Check the app's streamed stage and exact Embree transport with actual USD."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import trimesh
from pxr import Usd
from radcounter.isaac.runtime.simulation import NativeStageTransport, RuntimeConfiguration
from radcounter.isaac.system_profile import prepare_environment_stage
from radcounter.isaac.usd.large_environment import LargeEnvironmentUsdWriter

from radcounter.core.environment.models import EnvironmentImportConfig, EnvironmentStreamingConfig
from radcounter.core.environment.streaming import LargeEnvironmentBuilder

ROOT = Path(__file__).resolve().parents[2]


def prepare(path, cache, streaming):
    selection = SimpleNamespace(
        environment_ready=True,
        environment_config=EnvironmentImportConfig(
            uri=str(path), cache_directory=str(cache), streaming=streaming
        ),
        environment_descriptor_path=path,
    )
    result, manifest = prepare_environment_stage(selection)
    assert result.is_file() and manifest.is_file()
    return result


with TemporaryDirectory() as scratch:
    root = Path(scratch)
    streaming = EnvironmentStreamingConfig(
        enabled=True,
        tile_size_m=5.0,
        physics_radius_m=0.5,
        visual_radius_m=3.0,
        lod_distances_m=(1.0,),
        lod_vertex_cluster_m=(0.0, 1.0),
        unload_hysteresis_m=0.0,
        max_loaded_tiles=1,
        max_changes_per_update=1,
    )
    meshes = []
    for x, y, width in ((10, 0, 8), (20, 0, 2), (30, 10, 2)):
        box = trimesh.creation.box(extents=(width, 2, 2))
        box.apply_translation((x, y, 0))
        meshes.append(
            SimpleNamespace(
                name=f"block_{x}",
                vertices=box.vertices,
                faces=box.faces,
                material_id="concrete",
                radiation_enabled=True,
            )
        )
    # The portable mesh import and the pre-tiled USD descriptor both use
    # the catalog's normal environment preparation path.
    obj = root / "block.obj"
    box.export(obj)
    portable = prepare(obj, root / "portable-cache", streaming)
    portable_stage = Usd.Stage.Open(str(portable))
    assert portable_stage.GetPrimAtPath("/World/Environment").GetAttribute(
        "rad:stream:enabled"
    ).Get()
    portable_stage.DefinePrim("/World/PreviousRobot")
    assert prepare(obj, root / "portable-cache", streaming) == portable
    assert not portable_stage.GetPrimAtPath("/World/PreviousRobot")
    scene = SimpleNamespace(id="test-site", source_digest="synthetic", meshes=tuple(meshes))
    index = LargeEnvironmentBuilder().build(scene, streaming, root / "tile-cache")
    original = LargeEnvironmentUsdWriter().write(index, root / "site.usda")
    result = prepare(original, root / "usd-cache", streaming)
    stage = Usd.Stage.Open(str(result))
    config = RuntimeConfiguration.from_json(ROOT / "configs/scenarios/vertical_slice.runtime.json")
    transport = NativeStageTransport(stage, config)
    runtime = transport.streaming_runtime
    runtime.set_focus_points(((0, 0, 0),))
    runtime.set_visual_focus_points(((10, 0, 0),))
    runtime.update()
    assert list(runtime.loaded_tiles.values()) == [1]
    assert not transport.geometry_paths

    origins = np.array([[0.0, 0.0, 0.0], [9.0, 0.0, 0.0]])
    targets = np.array([[24.0, 0.0, 0.0], [11.0, 0.0, 0.0]])
    paths = transport.trace_path_lengths(origins, targets)
    concrete = paths.material_ids.index("concrete")
    np.testing.assert_allclose(paths.lengths_m[:, concrete], [10.0, 2.0], atol=2e-5)
    assert list(runtime.loaded_tiles.values()) == [0, 0]

    for _ in range(3):
        runtime.update()
    assert list(runtime.loaded_tiles.values()) == [1]
    after_eviction = transport.trace_path_lengths(origins, targets)
    np.testing.assert_array_equal(after_eviction.lengths_m, paths.lengths_m)
    runtime.close()
    assert not stage.GetLoadSet()
    assert not any(prim.HasPayload() for prim in stage.Traverse())

print("Catalog → streamed USD → Embree: exact rays across tiles, LOD swap, and eviction passed")
