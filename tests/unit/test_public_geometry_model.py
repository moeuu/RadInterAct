"""Native forward boundary checks independent of the acquisition scene."""

from types import SimpleNamespace

import numpy as np
import pytest

from radcounter.core.models.radiation import DetectorSpec, EmissionLine, IsotopeSpec, MaterialSpec
from radcounter.core.radiation.embree_native import RadiationTriangleMesh, native_embree_available
from radcounter.core.radiation.materials import MaterialTable
from radcounter.core.radiation.public_geometry_model import PublicGeometryModel
from radcounter.core.radiation.scatter import PrimaryOnlyPhotonModel


@pytest.mark.skipif(not native_embree_available(), reason="requires built native transport")
def test_hypothetical_payload_restores_on_exception_and_never_moves_input():
    mesh = RadiationTriangleMesh(
        np.asarray([(0, -5, -5), (0, 5, -5), (0, 5, 5), (0, -5, 5)], dtype=float),
        np.asarray([(0, 1, 2), (0, 2, 3)]),
        "test",
        mesh_id="/shield/panel",
        geometry_mode="thin_sheet",
        explicit_thickness_m=0.1,
    )
    detector = DetectorSpec(
        "test", np.asarray([0, 1000]), np.asarray([100, 1000]), np.ones((2, 1)), np.zeros(1)
    )
    model = PublicGeometryModel(
        [mesh],
        MaterialTable((MaterialSpec("test", np.asarray([100, 1000]), np.asarray([10, 10])),)),
        {"X": IsotopeSpec("X", (EmissionLine(500, 1),))},
        [detector],
        PrimaryOnlyPhotonModel(),
    )
    source, target = np.asarray([[-1.0, 0, 0]]), np.asarray([[1.0, 0, 0]])
    baseline = model.kernel(source, ["X"], target)
    np.testing.assert_allclose(baseline, np.exp(-1) / (16 * np.pi), rtol=1e-7)
    moved = np.eye(4)
    moved[1, 3] = 20
    with (
        pytest.raises(RuntimeError, match="injected"),
        model.hypothetical_root_pose("/shield", np.eye(4), moved),
    ):
        np.testing.assert_allclose(model.kernel(source, ["X"], target), 1 / (16 * np.pi))
        raise RuntimeError("injected forecast failure")
    np.testing.assert_array_equal(model.kernel(source, ["X"], target), baseline)
    np.testing.assert_array_equal(mesh.world_transform, np.eye(4))


def test_public_export_reads_geometry_without_source_truth():
    from radcounter.isaac.runtime.public_scene import export_geometry

    class NoTruth:
        def __init__(self):
            self._geometry = {
                "/plate": SimpleNamespace(
                    local_vertices=np.asarray([(0, 0, 0), (0, 1, 0), (0, 0, 1)]),
                    local_triangles=np.asarray([(0, 1, 2)]),
                    material_signature=("lead", "thin_sheet", 0.01, 0.05),
                    prim_path="/plate",
                    world_transform=np.eye(4),
                )
            }

        def __getattr__(self, name):
            raise AssertionError(f"unauthorized truth access: {name}")

    transport = NoTruth()
    exported = export_geometry(transport)
    assert exported[0].material_id == "lead"
    exported[0].world_transform[0, 3] = 10
    assert transport._geometry["/plate"].world_transform[0, 3] == 0
