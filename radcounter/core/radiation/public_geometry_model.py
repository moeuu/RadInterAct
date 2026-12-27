"""Independent mutable ray scene for public countermeasure hypotheses.

The host exports geometry/material/detector descriptions only. This class has
no simulator, activity-map, true-source, treatment-efficiency or renderer handle.
Hypothetical placements never mutate the acquisition scene.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace

import numpy as np

from radcounter.core.models.radiation import DirectionalDetectorSpec
from radcounter.core.radiation.embree_native import EmbreeTransportBackend
from radcounter.core.radiation.hypothesis_response import spectral_response_kernel
from radcounter.core.radiation.multiple_scatter import MultipleScatterModel


class PublicGeometryModel:
    """Build hypothesis response kernels with the existing native transport backend."""

    def __init__(
        self,
        meshes,
        materials,
        isotopes,
        detector_specs,
        buildup_model,
        *,
        minimum_distance_m: float = 0.01,
        fronts_world=None,
    ) -> None:
        """Own an isolated geometric scene; source hypotheses arrive per query."""
        if not meshes or not detector_specs or not isotopes:
            raise ValueError("public forward model needs geometry, detectors and isotope library")
        self._meshes = {mesh.mesh_id: mesh for mesh in meshes}
        if None in self._meshes or len(self._meshes) != len(meshes):
            raise ValueError("public geometry requires explicit unique primitive identities")
        self._materials = materials
        self._isotopes = dict(isotopes)
        self._detectors = tuple(detector_specs)
        # Copy only transport parameters. Never retain the acquisition
        # stage or its collision cache in a public hypothesis object.
        self._buildup = (
            replace(buildup_model) if isinstance(buildup_model, MultipleScatterModel)
            else buildup_model
        )
        self._minimum_distance_m = minimum_distance_m
        self._fronts = self._receiver_fronts(fronts_world)
        self._transport = EmbreeTransportBackend()
        self._transport.build_scene(tuple(self._meshes.values()), materials)
        self.revision = 0

    def _receiver_fronts(self, fronts):
        requested = [isinstance(d, DirectionalDetectorSpec) for d in self._detectors]
        if fronts is None:
            fronts = [None] * len(requested)
        if len(fronts) != len(requested) or [x is not None for x in fronts] != requested:
            raise ValueError("provide a front direction for each directional detector only")
        if not any(requested):
            return None
        if not isinstance(self._buildup, MultipleScatterModel):
            raise ValueError("angular response requires directional photon transport")
        values = []
        for front in fronts:
            if front is None:
                values.append(None)
                continue
            axis = np.asarray(front, dtype=float)
            norm = np.linalg.norm(axis)
            if axis.shape != (3,) or not 0 < norm < np.inf:
                raise ValueError("invalid public detector orientation")
            values.append(tuple(axis / norm))
        return tuple(values)

    def update_detector_fronts(self, fronts_world) -> None:
        """Invalidate cached forecasts on rotation while keeping the collision paths."""
        fronts = self._receiver_fronts(fronts_world)
        if fronts != self._fronts:
            self._fronts = fronts
            self.revision += 1

    @property
    def receiver_fronts(self):
        """Immutable world directions in detector order, or None for isotropic arrays."""
        return self._fronts

    @contextmanager
    def hypothetical_fronts(self, fronts_world):
        """A proposed pose never becomes the current measured orientation."""
        previous = self._fronts
        try:
            self._fronts = self._receiver_fronts(fronts_world)
            yield
        finally:
            self._fronts = previous

    def update_observed_geometry(self, meshes) -> None:
        """Apply a host-observed mesh snapshot, including appearance/removal of storage."""
        updated = {mesh.mesh_id: mesh for mesh in meshes}
        if None in updated or len(updated) != len(meshes):
            raise ValueError("observed geometry requires explicit unique identities")
        geometry_changed = set(updated) != set(self._meshes) or any(
            mesh.material_id != self._meshes[name].material_id
            or mesh.geometry_mode != self._meshes[name].geometry_mode
            or mesh.explicit_thickness_m != self._meshes[name].explicit_thickness_m
            or mesh.grazing_cosine_floor != self._meshes[name].grazing_cosine_floor
            or not np.array_equal(mesh.vertices_m, self._meshes[name].vertices_m)
            or not np.array_equal(mesh.triangles, self._meshes[name].triangles)
            for name, mesh in updated.items()
            if name in self._meshes
        )
        if geometry_changed:
            self._transport.build_scene(tuple(updated.values()), self._materials)
            self.revision += 1
        else:
            changed = False
            for name, mesh in updated.items():
                if not np.array_equal(mesh.world_transform, self._meshes[name].world_transform):
                    self._transport.update_instance_transform(name, mesh.world_transform)
                    changed = True
            if changed:
                self._transport.commit_updates()
                self.revision += 1
        self._meshes = updated

    @contextmanager
    def hypothetical_root_pose(self, root_path, observed_root_transform, proposed_root_transform):
        """Move a complete hypothetical payload hierarchy and always restore it."""
        current = np.asarray(observed_root_transform, dtype=float)
        proposed = np.asarray(proposed_root_transform, dtype=float)
        if (
            current.shape != (4, 4)
            or proposed.shape != (4, 4)
            or not np.all(np.isfinite(current))
            or not np.all(np.isfinite(proposed))
        ):
            raise ValueError("hypothetical root poses must be finite transforms")
        delta = proposed @ np.linalg.inv(current)
        selected = {
            name: mesh
            for name, mesh in self._meshes.items()
            if name == root_path or name.startswith(root_path.rstrip("/") + "/")
        }
        if not selected:
            raise ValueError("the hypothetical payload has no public attenuation geometry")
        try:
            for name, mesh in selected.items():
                changed = replace(mesh, world_transform=delta @ mesh.world_transform)
                self._transport.update_instance_transform(name, changed.world_transform)
            self._transport.commit_updates()
            yield self
        finally:
            for name, mesh in selected.items():
                self._transport.update_instance_transform(name, mesh.world_transform)
            self._transport.commit_updates()

    def kernel(self, source_positions_world_m, source_isotope_ids, detector_positions_world_m):
        """Return cps/Bq for caller-supplied source hypotheses, never simulator sources."""
        source_positions = np.asarray(source_positions_world_m, dtype=float)
        if len(source_isotope_ids) != len(source_positions):
            raise ValueError("each public source hypothesis requires an isotope")
        if any(isotope not in self._isotopes for isotope in source_isotope_ids):
            raise ValueError("source hypothesis isotope is outside the declared library")
        detectors = np.asarray(detector_positions_world_m, dtype=float)
        if len(detectors) != len(self._detectors):
            raise ValueError("detector positions and declared responses differ")
        energies = np.asarray(
            sorted(
                {
                    line.energy_keV
                    for isotope in set(source_isotope_ids)
                    for line in self._isotopes[isotope].emission_lines
                }
            )
        )
        energy_index = {energy: index for index, energy in enumerate(energies)}
        yield_by_isotope = {}
        for isotope in set(source_isotope_ids):
            row = np.zeros(len(energies))
            for line in self._isotopes[isotope].emission_lines:
                row[energy_index[line.energy_keV]] += line.photons_per_decay
            yield_by_isotope[isotope] = row
        yields = np.asarray([yield_by_isotope[isotope] for isotope in source_isotope_ids])
        area = np.asarray([detector.front_area_m2(energies) for detector in self._detectors])
        return spectral_response_kernel(
            self._transport,
            self._buildup,
            source_positions_world_m=source_positions,
            detector_positions_world_m=detectors,
            energies_keV=energies,
            photons_per_decay_by_source_line=yields,
            effective_area_m2=area,
            detector_specs=self._detectors,
            fronts_world=self._fronts,
            minimum_distance_m=self._minimum_distance_m,
        )[1]
