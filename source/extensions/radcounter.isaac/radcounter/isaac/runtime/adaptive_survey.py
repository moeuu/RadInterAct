"""Optional truth-side comparisons between stationary Isaac surveys."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

import numpy as np
from numpy.typing import ArrayLike

from radcounter.core.models.radiation import DirectionalDetectorSpec
from radcounter.core.radiation import (
    CountRateChanges,
    CountRateState,
    EmbreeTransportBackend,
    MultipleScatterModel,
    SourceSampleBatch,
    estimate_count_rate_changes,
)

from .public_scene import export_geometry, response_library
from .simulation import IsaacRadiationSimulation, NativeStageTransport, _evaluation_fronts


class AdaptiveSurvey:
    """Freeze realized states without changing the simulator's observation stream.

    Capture after each action on a non-streamed stage. The fixed probes evaluate
    expected rates. Neither source weights nor future states go to the controller.
    Discard the survey after the task to release the saved scenes.
    """

    def __init__(self, simulation: IsaacRadiationSimulation) -> None:
        self._sim = simulation
        self._cfg = simulation.configuration
        self._model = self._cfg.buildup_model
        if not isinstance(self._model, MultipleScatterModel) or self._model.uncollided_only:
            raise ValueError("adaptive surveys require multiple scattering")
        if not isinstance(simulation.transport, NativeStageTransport):
            raise ValueError("adaptive surveys require native USD transport")
        self._transport = simulation.transport
        self._materials, isotopes = response_library(self._cfg)
        self._isotopes = tuple(isotopes.values())
        self._indices = {key: i for i, key in enumerate(isotopes)}
        self._ids: dict[str, int] = {}
        self._states: list[CountRateState] = []
        self._revision = -1
        self._backend: EmbreeTransportBackend | None = None

    def capture(self) -> int:
        """Record the current emitter samples and a copy of the committed geometry."""
        if self._sim.configuration is not self._cfg or self._sim.transport is not self._transport:
            raise ValueError("start a new survey after changing the radiation configuration")
        self._sim.synchronize()
        transport = self._transport
        if self._backend is None or self._revision != transport.geometry_revision:
            frozen = EmbreeTransportBackend()
            frozen.build_scene(export_geometry(transport), self._materials)
            self._backend = frozen
            self._revision = transport.geometry_revision
        # Stable IDs even if a point source first appears after a transfer.
        sources = sorted(self._sim.sources, key=lambda s: s.prim_path)
        sizes = [len(s.activity_bq) for s in sources]
        src = [self._ids.setdefault(s.prim_path, len(self._ids)) for s in sources]
        iso = [self._indices[s.isotope_id] for s in sources]
        samples = SourceSampleBatch(
            np.concatenate([s.positions_m for s in sources]) if sources else np.empty((0, 3)),
            np.concatenate([s.activity_bq for s in sources]) if sources else np.empty(0),
            np.repeat(iso, sizes),
            np.repeat(src, sizes),
            np.concatenate([s.element_indices for s in sources]) if sources else np.empty(0, int),
        )
        self._states.append(CountRateState(self._backend, samples))
        return len(self._states) - 1

    def compare(
        self,
        positions_m: ArrayLike,
        comparisons: Sequence[tuple[int, int]],
        detector_id: str = "gamma-counter",
        *,
        batch_histories: int = 4096,
        looks: tuple[int, ...] = (8, 16, 32, 64),
        alpha: float = 0.05,
        fronts_world: ArrayLike | None = None,
        window_s: float | None = None,
        initial_seeds: Mapping[tuple[str, str], int] | None = None,
    ) -> CountRateChanges:
        """Use capture indices in (before, after) order.

        For a matched first pass, supply the original disjoint photon seeds
        keyed by (source prim path, isotope name). Counts are never resampled.
        """
        positions = np.asarray(positions_m, dtype=float)
        detector = self._cfg.detectors[detector_id]
        axes = _evaluation_fronts(detector, positions, fronts_world)
        seeds = None
        if initial_seeds is not None:
            seeds = {
                (self._ids[path], self._indices[isotope]): seed
                for (path, isotope), seed in initial_seeds.items()
            }
        return estimate_count_rate_changes(
            self._states,
            comparisons,
            positions,
            self._isotopes,
            detector,
            replace(self._model, histories=batch_histories),
            looks=looks,
            alpha=alpha,
            window_s=window_s,
            initial_seeds=seeds,
            minimum_distance_m=self._cfg.minimum_distance_m,
            fronts_world=axes if isinstance(detector, DirectionalDetectorSpec) else None,
        )
