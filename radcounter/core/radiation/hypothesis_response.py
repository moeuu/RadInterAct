"""Batched public-hypothesis spectral kernels using the shared ray backend."""

from __future__ import annotations

import numpy as np

from radcounter.core.models.radiation import DirectionalDetectorSpec
from radcounter.core.radiation.multiple_scatter import MultipleScatterModel


def spectral_response_kernel(
    transport,
    buildup_model,
    *,
    source_positions_world_m: np.ndarray,
    detector_positions_world_m: np.ndarray,
    energies_keV: np.ndarray,
    photons_per_decay_by_source_line: np.ndarray,
    effective_area_m2: np.ndarray,
    minimum_distance_m: float = 0.01,
    detector_specs=None,
    fronts_world=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return primary/corrected cps/Bq kernels with source/detector/bin axes.

    The caller supplies public source hypotheses and detector calibration. The
    native backend remains the only authority for attenuation paths; the
    established buildup model remains the only authority for its correction.
    Background and dead time are applied after hypotheses combine their sources.
    """
    sources = np.asarray(source_positions_world_m, dtype=np.float64)
    detectors = np.asarray(detector_positions_world_m, dtype=np.float64)
    energy = np.asarray(energies_keV, dtype=np.float64)
    yields = np.asarray(photons_per_decay_by_source_line, dtype=np.float64)
    area = np.asarray(effective_area_m2, dtype=np.float64)
    if (
        sources.ndim != 2
        or sources.shape[1:] != (3,)
        or detectors.ndim != 2
        or detectors.shape[1:] != (3,)
    ):
        raise ValueError("source and detector positions must have three world coordinates")
    if not len(sources) or not len(detectors) or energy.ndim != 1 or not len(energy):
        raise ValueError("source, detector and energy axes must be nonempty")
    if (
        yields.shape != (len(sources), len(energy))
        or area.ndim != 3
        or area.shape[:2] != (len(detectors), len(energy))
    ):
        raise ValueError(
            "isotope yields and detector effective areas must align with the energy axis"
        )
    if not np.isfinite(minimum_distance_m) or minimum_distance_m <= 0:
        raise ValueError("minimum response distance must be positive")
    if any(not np.all(np.isfinite(value)) for value in (sources, detectors, energy, yields, area)):
        raise ValueError("public response inputs must be finite")
    if np.any(energy <= 0) or np.any(yields < 0) or np.any(area < 0):
        raise ValueError("energy must be positive and spectral yields/areas nonnegative")
    if fronts_world is not None and (
        len(fronts_world) != len(detectors) or not isinstance(buildup_model, MultipleScatterModel)
    ):
        raise ValueError("directions must align with the native photon receivers")
    if isinstance(buildup_model, MultipleScatterModel):
        if detector_specs is None or len(detector_specs) != len(detectors):
            raise ValueError("scattered spectra require the full public response curves")
        shape = (len(sources), len(detectors), area.shape[-1])
        primary = np.zeros(shape)
        corrected = np.zeros(shape)
        groups = {}
        for j, spec in enumerate(detector_specs):
            if spec.energy_bin_count != area.shape[-1]:
                raise ValueError("incompatible detector channel count")
            angular = isinstance(spec, DirectionalDetectorSpec)
            if angular != (fronts_world is not None and fronts_world[j] is not None):
                raise ValueError("missing or unexpected public receiver direction")
            # Two instruments with the same front area may have different
            # back and side sensitivities. Never group them on that row alone.
            key = (
                spec.response_energy_keV.tobytes(),
                spec.effective_area_m2_per_bin.tobytes(),
                id(spec.angular_area_m2_per_bin) if angular else None,
            )
            groups.setdefault(key, []).append(j)
        for poses in groups.values():
            axes = None
            if fronts_world is not None and fronts_world[poses[0]] is not None:
                axes = [fronts_world[j] for j in poses]
            first, total = buildup_model.kernel(
                transport, sources, detectors[poses], energy, yields,
                detector_specs[poses[0]], minimum_distance_m, fronts_world=axes,
            )
            primary[:, poses], corrected[:, poses] = first, total
        return primary, corrected
    origins = np.tile(sources, (len(detectors), 1))
    targets = np.repeat(detectors, len(sources), axis=0)
    distance = np.maximum(np.linalg.norm(targets - origins, axis=1), minimum_distance_m)
    transmission = transport.trace_transmission(origins, targets, energy)
    paths = transport.trace_path_lengths(origins, targets)
    buildup = buildup_model.factors(paths, energy)
    if transmission.shape != (len(origins), len(energy)) or buildup.shape != transmission.shape:
        raise ValueError("backend and buildup spectral response axes differ")
    line_rates = (transmission / (4 * np.pi * distance[:, None] ** 2)).reshape(
        len(detectors), len(sources), len(energy)
    )
    line_rates *= yields[None, :, :]
    primary = np.einsum("dse,deb->sdb", line_rates, area, optimize=True)
    corrected = np.einsum(
        "dse,deb->sdb", line_rates * buildup.reshape(line_rates.shape), area, optimize=True
    )
    if not np.all(np.isfinite(corrected)) or np.any(corrected < 0):
        raise ValueError("public forward model produced an invalid rate")
    return primary, corrected
