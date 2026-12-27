"""Analytic lengths under affine instancing, independent of world-space meshing."""

import numpy as np
import pytest
import trimesh

from radcounter.core.radiation.embree_native import (
    EmbreeNativeScene,
    TriangleMesh,
    native_embree_available,
)

pytestmark = pytest.mark.skipif(not native_embree_available(), reason="native transport required")


@pytest.mark.parametrize("reflected", [False, True])
@pytest.mark.parametrize("yaw", [1.1, 2.2])
def test_affine_solid_has_correct_entry_exit_and_start_inside(reflected, yaw):
    mesh = trimesh.creation.box(extents=(0.4, 0.8, 1.6))
    scene = EmbreeNativeScene()
    geometry = scene.add_mesh(TriangleMesh(mesh.vertices, mesh.faces, 0))
    transform = trimesh.transformations.euler_matrix(0.47, 0.31, yaw)
    transform[:3, :3] = transform[:3, :3] @ np.diag([-2.0 if reflected else 2.0, 0.5, 1.7])
    transform[:3, 3] = (1.2, -0.4, 0.8)
    scene.update_instance_transform(geometry, transform)
    scene.commit()
    local_start = np.asarray([[-2.0, 0, 0], [0, 0, 0], [2.0, 0, 0]])
    local_end = np.asarray([[2.0, 0, 0], [2.0, 0, 0], [-2.0, 0, 0]])
    start = local_start @ transform[:3, :3].T + transform[:3, 3]
    end = local_end @ transform[:3, :3].T + transform[:3, 3]
    np.testing.assert_allclose(
        scene.trace_path_lengths(start, end)[:, 0], [0.8, 0.4, 0.8], atol=3e-5, rtol=1e-5
    )


def test_rotated_scaled_thin_sheet_uses_world_incidence():
    scene = EmbreeNativeScene()
    geometry = scene.add_mesh(
        TriangleMesh(
            np.asarray([(0, -5, -5), (0, 5, -5), (0, 5, 5), (0, -5, 5)], dtype=float),
            np.asarray([(0, 1, 2), (0, 2, 3)]),
            0,
            geometry_mode="thin_sheet",
            explicit_thickness_m=0.1,
        )
    )
    for angle in (0.0, 0.6, 1.1):
        transform = trimesh.transformations.rotation_matrix(angle, [0, 0, 1])
        transform[:3, :3] = transform[:3, :3] @ np.asarray([[1.0, 0.2, 0], [0, 2, 0], [0, 0, 0.5]])
        scene.update_instance_transform(geometry, transform)
        scene.commit()
        normal = np.linalg.inv(transform[:3, :3]).T @ np.asarray([1.0, 0, 0])
        normal /= np.linalg.norm(normal)
        expected = 0.1 / abs(normal[0])
        observed = scene.trace_path_lengths(np.asarray([[-3.0, 0, 0]]), np.asarray([[3.0, 0, 0]]))
        assert observed[0, 0] == pytest.approx(expected, rel=2e-6, abs=2e-6)


def test_native_rejects_singular_or_projective_instance_transform():
    mesh = trimesh.creation.box()
    scene = EmbreeNativeScene()
    geometry = scene.add_mesh(TriangleMesh(mesh.vertices, mesh.faces, 0))
    singular = np.eye(4)
    singular[0, 0] = 0
    with pytest.raises(ValueError, match="nonsingular"):
        scene.update_instance_transform(geometry, singular)
    projective = np.eye(4)
    projective[3, 1] = 0.5
    with pytest.raises(ValueError, match="affine"):
        scene.update_instance_transform(geometry, projective)


def test_touching_material_boundaries_retain_both_exit_and_entry():
    scene = EmbreeNativeScene()
    for material, extent, center in ((0, 0.4, 0.0), (1, 0.6, 0.5)):
        mesh = trimesh.creation.box(extents=(extent, 1, 1))
        transform = np.eye(4)
        transform[0, 3] = center
        scene.add_mesh(TriangleMesh(mesh.vertices, mesh.faces, material, world_transform=transform))
    scene.commit()
    start = np.asarray([[-1.0, 0, 0], [1.0, 0, 0]])
    np.testing.assert_allclose(
        scene.trace_path_lengths(start, -start), [[0.4, 0.6], [0.4, 0.6]], atol=2e-6, rtol=1e-5
    )


def test_touching_nested_shells_and_triangle_edges_preserve_material_lengths():
    scene = EmbreeNativeScene()
    for material, inner, outer in ((0, 0.6, 0.8), (1, 0.8, 1.0)):
        outside = trimesh.creation.box(extents=(outer * 2,) * 3)
        inside = trimesh.creation.box(extents=(inner * 2,) * 3)
        vertices = np.concatenate((outside.vertices, inside.vertices))
        triangles = np.concatenate((outside.faces, inside.faces[:, ::-1] + len(outside.vertices)))
        scene.add_mesh(TriangleMesh(vertices, triangles, material))
    scene.commit()
    origins = np.asarray([[2.0, 0, 0], [-2.0, 0, 0], [0, 2.0, 0], [0, 0, -2.0]])
    np.testing.assert_allclose(
        scene.trace_path_lengths(origins, np.zeros_like(origins)),
        np.full((4, 2), 0.2),
        atol=2e-6,
        rtol=1e-5,
    )


def test_native_parallel_packets_match_single_packet_for_touching_shells():
    scene = EmbreeNativeScene()
    for material, inner, outer in ((0, 0.6, 0.8), (1, 0.8, 1.0)):
        outside = trimesh.creation.box(extents=(outer * 2,) * 3)
        inside = trimesh.creation.box(extents=(inner * 2,) * 3)
        scene.add_mesh(
            TriangleMesh(
                np.concatenate((outside.vertices, inside.vertices)),
                np.concatenate((outside.faces, inside.faces[:, ::-1] + len(outside.vertices))),
                material,
            )
        )
    scene.commit()
    single = np.asarray([[2.0, 0, 0], [-2.0, 0, 0], [0, 2.0, 0], [0, 0, -2.0]])
    serial = scene.trace_path_lengths(single, np.zeros_like(single))
    repeated = np.tile(single, (16384, 1))
    parallel = scene.trace_path_lengths(repeated, np.zeros_like(repeated))
    np.testing.assert_array_equal(parallel, np.tile(serial, (16384, 1)))


@pytest.mark.parametrize("reflected", [False, True])
def test_fully_internal_segments_and_reciprocity_under_affine_placement(reflected):
    mesh = trimesh.creation.box(extents=(2, 2, 2))
    transform = trimesh.transformations.euler_matrix(0.3, -0.6, 1.1)
    transform[:3, :3] = transform[:3, :3] @ np.diag([-1.3 if reflected else 1.3, 0.7, 1.8])
    transform[:3, 3] = (4, -3, 2)
    scene = EmbreeNativeScene()
    scene.add_mesh(TriangleMesh(mesh.vertices, mesh.faces, 0, world_transform=transform))
    scene.commit()
    local = np.asarray([[0, 0, 0], [0.25, 0.2, -0.1]])
    world = local @ transform[:3, :3].T + transform[:3, 3]
    observed = scene.trace_path_lengths(world, world[::-1])[:, 0]
    np.testing.assert_allclose(observed, np.linalg.norm(world[1] - world[0]), atol=2e-6)


def test_internal_segment_does_not_count_later_solids_or_sheets():
    scene = EmbreeNativeScene()
    enclosing = trimesh.creation.box(extents=(2, 2, 2))
    scene.add_mesh(TriangleMesh(enclosing.vertices, enclosing.faces, 0))
    later = trimesh.creation.box(extents=(0.2, 0.4, 0.4))
    transform = np.eye(4)
    transform[0, 3] = 0.7
    scene.add_mesh(TriangleMesh(later.vertices, later.faces, 1, world_transform=transform))
    scene.add_mesh(
        TriangleMesh(
            np.asarray([(0.5, -1, -1), (0.5, 1, -1), (0.5, 1, 1), (0.5, -1, 1)]),
            np.asarray([(0, 1, 2), (0, 2, 3)]),
            2,
            geometry_mode="thin_sheet",
            explicit_thickness_m=0.05,
        )
    )
    scene.commit()
    np.testing.assert_allclose(
        scene.trace_path_lengths(np.asarray([[0.0, 0, 0]]), np.asarray([[0.25, 0, 0]])),
        [[0.25, 0, 0]],
        atol=2e-6,
    )


def test_internal_shell_void_and_overlapping_materials():
    scene = EmbreeNativeScene()
    outside, inside = trimesh.creation.box(extents=(2, 2, 2)), trimesh.creation.box()
    shell = TriangleMesh(
        np.concatenate((outside.vertices, inside.vertices)),
        np.concatenate((outside.faces, inside.faces[:, ::-1] + len(outside.vertices))),
        0,
    )
    scene.add_mesh(shell)
    scene.add_mesh(TriangleMesh(outside.vertices, outside.faces, 1))
    scene.commit()
    origins = np.asarray([[0, 0, 0], [0.6, 0, 0], [0.6, 0, 0], [-1.5, 0, 0]])
    targets = np.asarray([[0.25, 0, 0], [0.9, 0, 0], [-0.6, 0, 0], [0, 0, 0]])
    expected = np.asarray([[0, 0.25], [0.3, 0.3], [0.2, 1.2], [0.5, 1.0]])
    np.testing.assert_allclose(scene.trace_path_lengths(origins, targets), expected, atol=3e-6)
    np.testing.assert_allclose(scene.trace_path_lengths(targets, origins), expected, atol=3e-6)


def test_random_affine_box_chords_match_independent_slab_interval_oracle():
    rng = np.random.default_rng(90473)
    mesh = trimesh.creation.box(extents=(2, 2, 2))
    transform = trimesh.transformations.euler_matrix(0.4, -0.7, 1.2)
    transform[:3, :3] = transform[:3, :3] @ np.asarray(
        [[-1.2, 0.3, 0.1], [0, 0.7, 0.2], [0, 0, 1.4]]
    )
    transform[:3, 3] = (2.1, -3.2, 0.8)
    scene = EmbreeNativeScene()
    scene.add_mesh(TriangleMesh(mesh.vertices, mesh.faces, 0, world_transform=transform))
    scene.commit()
    start, end = rng.uniform(-2, 2, (2, 2000, 3))
    start[:500], end[:500] = rng.uniform(-0.9, 0.9, (2, 500, 3))
    delta = end - start
    crossings = np.stack(((-1 - start) / delta, (1 - start) / delta))
    entry = np.maximum(0, np.max(np.min(crossings, axis=0), axis=1))
    leave = np.minimum(1, np.min(np.max(crossings, axis=0), axis=1))
    world_start = start @ transform[:3, :3].T + transform[:3, 3]
    world_end = end @ transform[:3, :3].T + transform[:3, 3]
    expected = np.maximum(0, leave - entry) * np.linalg.norm(world_end - world_start, axis=1)
    np.testing.assert_allclose(
        scene.trace_path_lengths(world_start, world_end)[:, 0],
        expected,
        atol=7e-6,
        rtol=3e-5,
    )
