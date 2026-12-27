"""Allowlisted USD exports for intervention inference; no source activity access."""

from __future__ import annotations

import numpy as np

from radcounter.core.models.radiation import (
    DetectorSpec,
    DirectionalDetectorSpec,
    EmissionLine,
    IsotopeSpec,
    MaterialSpec,
)
from radcounter.core.radiation.embree_native import RadiationTriangleMesh
from radcounter.core.radiation.materials import MaterialTable

from .simulation import NativeStageTransport


def export_geometry(transport):
    """Copy attenuation geometry already validated by the native USD adapter.

    Geometry identity, material and observed pose are public scene inputs. This
    boundary intentionally does not accept the truth-side simulation object or
    enumerate source attributes, activity files, efficiencies or detector rates.
    """
    if isinstance(transport, NativeStageTransport) and transport.streaming_runtime is not None:
        raise ValueError(
            "A complete geometry snapshot requires a non-streamed stage. "
            "Use the live streamed transport for finite source-detector paths."
        )
    return tuple(
        RadiationTriangleMesh(
            record.local_vertices.copy(),
            record.local_triangles.copy(),
            record.material_signature[0],
            mesh_id=record.prim_path,
            geometry_mode=record.material_signature[1],
            explicit_thickness_m=record.material_signature[2] or None,
            grazing_cosine_floor=record.material_signature[3],
            world_transform=record.world_transform.copy(),
        )
        for record in transport._geometry.values()
    )


def response_library(configuration):
    """Convert public material and isotope libraries without changing their units."""
    materials = MaterialTable(
        tuple(
            MaterialSpec(name, energy.copy(), attenuation.copy())
            for name, (energy, attenuation) in configuration.materials.items()
        )
    )
    isotopes = {
        name: IsotopeSpec(
            name,
            tuple(EmissionLine(line.energy_keV, line.yield_per_decay) for line in lines),
        )
        for name, lines in configuration.isotopes.items()
    }
    return materials, isotopes


def detector_response_spec(detector):
    """Copy a public runtime calibration into the shared response value type."""
    extras = {}
    if isinstance(detector, DirectionalDetectorSpec):
        extras = dict(
            front_local=detector.front_local,
            angular_area_m2_per_bin=detector.angular_area_m2_per_bin,
        )
    factory = DirectionalDetectorSpec if extras else DetectorSpec
    return factory(
        detector.detector_id,
        detector.energy_bin_edges_keV.copy(),
        detector.response_energy_keV.copy(),
        detector.effective_area_m2_per_bin.copy(),
        detector.background_cps_per_bin.copy(),
        detector.dead_time_s,
        **extras,
    )


def visible_surface_basis(stage, path):
    """Use only rendered triangle positions and areas as an uncalibrated prior.

    Equal activity per square metre is a stated inference assumption, not a copy
    of the simulator's irregular per-face deposition amplitudes.
    """
    from pxr import UsdGeom

    prim = stage.GetPrimAtPath(path)
    mesh = UsdGeom.Mesh(prim)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
    if not len(counts) or np.any(counts != 3):
        raise ValueError("public contamination support requires visible triangles")
    if UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
        raise ValueError("hidden geometry cannot define the public surface prior")
    vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    transform = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim)).T
    world = (transform @ np.column_stack((vertices, np.ones(len(vertices)))).T).T[:, :3]
    faces = world[np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)]
    area = (
        np.linalg.norm(np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]), axis=1) / 2
    )
    if np.any(area <= 0) or not np.all(np.isfinite(area)):
        raise ValueError("public surface contains degenerate faces")
    return np.mean(faces, axis=1), area / np.sum(area)
