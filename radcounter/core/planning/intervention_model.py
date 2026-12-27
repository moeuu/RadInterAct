"""Finite joint source/effect model with public geometric and process inputs.

This operational approximation preserves complete correlated hypotheses. A
continuous source posterior can be imported through source_posterior_bridge;
the explicit finite prior used by the integration experiment is not SMC/RJ.
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import ExitStack
from dataclasses import dataclass, field

import numpy as np

from radcounter.core.planning.intervention_response import predict_joint_rates
from radcounter.core.planning.joint_intervention import JointInterventionPosterior


@dataclass(frozen=True)
class PublicInterventionState:
    """Observed geometry/process state, with no activity or effect realization."""

    positions_world_m: np.ndarray
    exposure_s: np.ndarray
    root_poses: dict[str, np.ndarray]
    root_commands: dict[str, np.ndarray] = field(default_factory=dict)


class JointSourceEffectModel:
    """Combine native geometry kernels with a finite joint intervention posterior."""

    def __init__(
        self,
        geometry,
        posterior: JointInterventionPosterior,
        *,
        activity_bq,
        coefficients_s_inv,
        isotope_ids,
        detector_positions_m,
        background_cps,
        dead_time_s,
        waste_position_m,
        surface_count,
        attachment_source_index=None,
        residual_source_index=None,
        uncertain_shield_path=None,
    ):
        self.geometry = geometry
        self.posterior = posterior
        self.activity_bq = np.asarray(activity_bq, dtype=float)
        self.coefficients = np.asarray(coefficients_s_inv, dtype=float)
        self.isotope_ids = tuple(isotope_ids)
        self.detector_positions = np.asarray(detector_positions_m, dtype=float)
        self.background = np.asarray(background_cps, dtype=float)
        self.dead_time = np.asarray(dead_time_s, dtype=float)
        self.waste_position = np.asarray(waste_position_m, dtype=float)
        self.surface_count = surface_count
        self.attachment_source_index = attachment_source_index
        self.residual_source_index = residual_source_index
        self.uncertain_shield_path = uncertain_shield_path
        if uncertain_shield_path is None:
            self.offsets = np.zeros((1, 3))
            self.geometry_indices = np.zeros(len(posterior.weights), dtype=int)
        else:
            self.offsets, self.geometry_indices = np.unique(
                posterior.parameters["shield_offset_m"], axis=0, return_inverse=True
            )
        if self.activity_bq.shape != self.coefficients.shape or self.activity_bq.shape != (
            len(posterior.weights),
            len(self.isotope_ids),
        ):
            raise ValueError("joint source/effect arrays must preserve complete-state axes")
        if not 0 < surface_count <= len(self.isotope_ids):
            raise ValueError("the visible treatment support must be nonempty")
        if np.any(self.activity_bq < 0) or np.any(self.coefficients < 0):
            raise ValueError("source activity and effect coefficients must be nonnegative")
        # Exact equivalence only: nuisance states may differ in pose while
        # sharing source/effect/gain rows. Compute their decay once without
        # deleting complete hypotheses or introducing prior correlations.
        gain = posterior.parameters.get("response_gain", np.ones(len(posterior.weights)))
        _, self._response_rows, self._response_state_index = np.unique(
            np.column_stack((self.activity_bq, self.coefficients, gain)),
            axis=0,
            return_index=True,
            return_inverse=True,
        )
        self._activity = self.activity_bq[self._response_rows]
        self._coefficients = self.coefficients[self._response_rows]
        self._kernel_cache = OrderedDict()
        self._kernel_bytes = 0

    def _kernel(self, positions, detectors, *, surface_count=0):
        """Distribute one budget over the wall and one per distinct point source."""
        if np.shape(positions) != (len(self.isotope_ids), 3):
            raise ValueError("source positions must align with the intervention basis")
        columns = []
        if surface_count:
            columns.append(
                self.geometry.kernel(
                    positions[:surface_count], self.isotope_ids[:surface_count], detectors
                )
            )
        # At the same waste site, all contributions of one isotope share a spectrum.
        points = {}
        for i in range(surface_count, len(positions)):
            label = self.isotope_ids[i], tuple(positions[i])
            if label not in points:
                points[label] = self.geometry.kernel(
                    positions[i : i + 1], [self.isotope_ids[i]], detectors
                )
            columns.append(points[label])
        return np.concatenate(columns)

    def _kernels(self, state, proposed, positions, detectors):
        """Avoid editing and committing the public scene on exact cache hits."""
        poses = [
            (path, np.asarray(state.root_poses[path], dtype=float), target)
            for path, target in sorted(proposed.items())
        ]
        key = (
            self.geometry.revision,
            getattr(self.geometry, "receiver_fronts", None),
            tuple((p, a.shape, a.tobytes(), b.shape, b.tobytes()) for p, a, b in poses),
            positions.shape,
            positions.tobytes(),
            self.waste_position.tobytes(),
            detectors.shape,
            detectors.tobytes(),
        )
        cached = self._kernel_cache.get(key)
        if cached is not None:
            self._kernel_cache.move_to_end(key)
            return cached[0]
        waste_positions = np.tile(self.waste_position, (len(positions), 1))
        with ExitStack() as stack:
            for path, observed, target in poses:
                stack.enter_context(self.geometry.hypothetical_root_pose(path, observed, target))
            # Keep one committed placement while scoring consecutive blocks.
            # This reuses the exact photon histories at the next route points.
            pair = tuple(
                (
                    self._kernel(positions, block, surface_count=self.surface_count),
                    self._kernel(waste_positions, block),
                )
                for block in detectors
            )
        # Channel counts vary by instrument. Limit the retained bytes, not
        # just the number of poses, and cache only after a successful restore.
        size = positions.nbytes + detectors.nbytes + sum(a.nbytes + b.nbytes for a, b in pair)
        budget = 32 * 1024**2
        if size <= budget:
            while self._kernel_bytes + size > budget or len(self._kernel_cache) >= 128:
                self._kernel_bytes -= self._kernel_cache.popitem(last=False)[1][1]
            self._kernel_cache[key] = (pair, size)
            self._kernel_bytes += size
        return pair

    def rates(
        self,
        state,
        *,
        root_targets=None,
        extra_exposure_s=None,
        detector_positions_m=None,
        attached_target_m=None,
        progress=None,
    ):
        """Predict from public state; optional future actions edit an isolated scene."""
        positions = np.array(state.positions_world_m, dtype=float, copy=True)
        exposure = np.array(state.exposure_s, dtype=float, copy=True)
        if extra_exposure_s is not None:
            exposure += np.asarray(extra_exposure_s)
        if attached_target_m is not None:
            if self.attachment_source_index is None:
                raise ValueError("this source prior has no attached-object hypothesis")
            positions[self.attachment_source_index] = attached_target_m
        detectors = np.asarray(
            self.detector_positions if detector_positions_m is None else detector_positions_m,
            dtype=float,
        )
        if detectors.ndim == 2:
            detectors = detectors[None, :, :]
        if detectors.ndim != 3 or detectors.shape[1:] != self.detector_positions.shape:
            raise ValueError("each detector block must match the physical detector order")
        targets = {**state.root_commands, **({} if root_targets is None else root_targets)}
        kernels = []
        # The offsets describe error in a commanded placement. They have
        # identical predictions until that shield is actually commanded.
        uncertain = self.uncertain_shield_path in targets
        for offset in self.offsets if uncertain else self.offsets[:1]:
            proposed = {p: np.array(v, dtype=float, copy=True) for p, v in targets.items()}
            if uncertain:
                proposed[self.uncertain_shield_path][:3, 3] += offset
            kernels.append(self._kernels(state, proposed, positions, detectors))
            if progress is not None:
                progress()
        result = []
        for block in zip(*kernels, strict=True):
            source_kernels, waste_kernels = zip(*block, strict=True)
            rates, _ = predict_joint_rates(
                source_activity_bq=self._activity,
                removal_coefficient_s_inv=self._coefficients,
                cumulative_exposure_s=exposure,
                geometry_hypothesis_index=(
                    self.geometry_indices if uncertain else np.zeros_like(self.geometry_indices)
                ),
                source_kernel_cps_per_bq=np.asarray(source_kernels),
                waste_kernel_cps_per_bq=np.asarray(waste_kernels),
                background_cps_per_bin=self.background,
                detector_dead_time_s=self.dead_time,
                source_response_gain=(
                    None
                    if "response_gain" not in self.posterior.parameters
                    else self.posterior.parameters["response_gain"][self._response_rows]
                ),
                response_state_index=self._response_state_index,
                return_audit=False,
            )
            result.append(rates)
        return result[0] if len(result) == 1 else np.concatenate(result, axis=1)

    def route_losses(self, state, route_positions_m, dwell_s, **future):
        """Evaluate the same declared route under every complete hypothesis.

        Detector response identities remain fixed. Route points are batched in
        groups of that size; duplicated padding receives zero dwell.
        """
        positions = np.asarray(route_positions_m, dtype=float)
        dwell = np.asarray(dwell_s, dtype=float)
        if positions.shape != (len(dwell), 3) or np.any(dwell < 0):
            raise ValueError("route positions and dwell must align")
        count = len(self.detector_positions)
        total = np.zeros(len(self.posterior.weights))
        # Bound temporary arrays on long routes. Preserve the former block
        # order and zero dwell of padding when accumulating each route loss.
        for start in range(0, len(positions), 4 * count):
            block = positions[start : start + 4 * count]
            duration = dwell[start : start + len(block)]
            pad = -len(block) % count
            if pad:
                block = np.concatenate((block, np.repeat(block[-1:], pad, axis=0)))
                duration = np.pad(duration, (0, pad))
            rates = self.rates(state, detector_positions_m=block.reshape(-1, count, 3), **future)
            for i in range(0, len(block), count):
                total += np.sum(rates[:, i : i + count], axis=-1) @ duration[i : i + count]
        return total
