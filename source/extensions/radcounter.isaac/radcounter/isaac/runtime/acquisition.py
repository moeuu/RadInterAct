"""Time-resolved detector acquisition from the live, synchronized scene."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from radcounter.core.sensors.time_resolved import DetectorRateSample, TimeResolvedCounter


def detector_rng(seed: int, path: str) -> np.random.Generator:
    """Published per-detector random stream, independent of iteration order."""
    digest = hashlib.sha256(path.encode()).digest()
    sequence = np.random.SeedSequence([seed, int.from_bytes(digest[:8], "little")])
    return np.random.default_rng(sequence)


class IsaacTimeResolvedAcquisition:
    """Record physics-clock observations and public execution telemetry.

    The host calls ``sample`` after all state changes for a physics tick have
    completed (or immediately before the next tick), independently of rendering.
    Commit callbacks publish live treatment state to its authoritative sidecar
    before USD/Embree synchronization. Evaluation expectations are held in a
    separate record from the observations available to a controller.
    """

    def __init__(
        self,
        simulation: Any,
        *,
        integration_time_s: float,
        maximum_sample_interval_s: float,
        seed: int,
        detector_paths: Sequence[str] | None = None,
        commit_callbacks: Sequence[Callable[[], object]] = (),
        telemetry: Callable[[], Mapping[str, object]] | None = None,
        measurement_prefix: str = "continuous",
    ) -> None:
        if not math.isfinite(maximum_sample_interval_s) or maximum_sample_interval_s <= 0:
            raise ValueError("sample interval must be finite and positive")
        if seed < 0:
            raise ValueError("acquisition seed must be nonnegative")
        locations = {location.prim_path: location for location in simulation.detectors}
        self.detector_paths = tuple(sorted(locations if detector_paths is None else detector_paths))
        if not self.detector_paths or len(set(self.detector_paths)) != len(self.detector_paths):
            raise ValueError("acquisition requires unique detector paths")
        if set(self.detector_paths).difference(locations):
            raise ValueError("acquisition contains an unavailable detector")
        self.simulation = simulation
        self.maximum_sample_interval_s = maximum_sample_interval_s
        self.commit_callbacks = tuple(commit_callbacks)
        self.telemetry = telemetry
        self._counters = {}
        for path in self.detector_paths:
            detector = simulation.configuration.detectors[locations[path].detector_id]
            self._counters[path] = TimeResolvedCounter(
                detector_id=path,
                energy_bin_edges_keV=detector.energy_bin_edges_keV,
                integration_time_s=integration_time_s,
                rng=detector_rng(seed, path),
                measurement_prefix=measurement_prefix,
            )
        self._last_sample_sim_s: float | None = None
        self._last_call_sim_s: float | None = None
        self._finished = False
        self._largest_sample_gap_s = 0.0
        self.observations: list[dict[str, object]] = []
        self.evaluation_windows: list[dict[str, object]] = []
        self.rate_samples: list[dict[str, object]] = []
        self.execution_telemetry: list[dict[str, object]] = []

    def sample(self, timestamp_sim_s: float, *, force: bool = False) -> None:
        """Sample completed physical state, respecting a bounded sampling grid."""

        if self._finished:
            raise RuntimeError("acquisition has ended")
        if not math.isfinite(timestamp_sim_s) or timestamp_sim_s < 0:
            raise ValueError("simulation clock must be finite and nonnegative")
        if self._last_call_sim_s is not None and timestamp_sim_s < self._last_call_sim_s:
            raise ValueError("simulation clock moved backwards")
        self._last_call_sim_s = timestamp_sim_s
        if self._last_sample_sim_s is not None:
            elapsed = timestamp_sim_s - self._last_sample_sim_s
            if elapsed == 0:
                return
            if not force and elapsed < self.maximum_sample_interval_s - 1e-10:
                return
            self._largest_sample_gap_s = max(self._largest_sample_gap_s, elapsed)
        for commit in self.commit_callbacks:
            commit()
        changed = tuple(self.simulation.synchronize())
        spectra = self.simulation.expected_spectrum_components(detector_paths=self.detector_paths)
        if set(spectra) != set(self.detector_paths):
            raise ValueError("live detector set changed during acquisition")
        telemetry = dict(self.telemetry() if self.telemetry is not None else {})
        allowed = {
            "action_id",
            "phase",
            "poses_world",
            "accepted_contacts",
            "contact_dwell_s",
            "contact_dwell_increment_s",
        }
        if set(telemetry).difference(allowed):
            raise ValueError("execution telemetry contains fields outside the public allowlist")
        self.execution_telemetry.append({"timestamp_sim_s": timestamp_sim_s, **telemetry})
        rate_row: dict[str, object] = {
            "timestamp_sim_s": timestamp_sim_s,
            "changed_geometry_paths": list(changed),
            "detectors": {},
        }
        for location in self.simulation.detectors:
            front = getattr(location, "front_world", None)
            if front is not None and location.prim_path in self._counters:
                rate_row.setdefault("fronts_world", {})[location.prim_path] = front.tolist()
        for path in self.detector_paths:
            response = spectra[path]
            sample = DetectorRateSample(
                timestamp_sim_s=timestamp_sim_s,
                total_cps_per_bin=response.total_cps_per_bin,
                primary_cps_per_bin=response.primary_cps_per_bin,
                source_cps_per_bin=response.corrected_source_cps_per_bin,
                background_cps_per_bin=response.background_cps_per_bin,
            )
            rate_row["detectors"][path] = {  # type: ignore[index]
                "components_cps_per_bin": sample.matrix().tolist(),
                "buildup_model_name": response.buildup_model_name,
            }
            for window in self._counters[path].add_sample(sample):
                self.observations.append(window.public_observation())
                self.evaluation_windows.append(window.evaluation_record())
        self.rate_samples.append(rate_row)
        self._last_sample_sim_s = timestamp_sim_s

    def finish(self, timestamp_sim_s: float) -> None:
        """Retain the exact final state and any partially acquired window."""

        self.sample(timestamp_sim_s, force=True)
        for counter in self._counters.values():
            partial = counter.finish()
            if partial is not None:
                self.observations.append(partial.public_observation())
                self.evaluation_windows.append(partial.evaluation_record())
        self._finished = True

    def audit(self) -> dict[str, object]:
        """Produce the offline evidence bundle; never a policy input."""

        return {
            "clock": "simulation_time_s",
            "integration_rule": "piecewise_linear_rate",
            "count_model": "poisson_effective_rate",
            "role": "evaluation_instrumentation",
            "requested_sample_interval_s": self.maximum_sample_interval_s,
            "largest_sample_gap_s": self._largest_sample_gap_s,
            "finished": self._finished,
            "detector_paths": list(self.detector_paths),
            "observations": list(self.observations),
            "execution_telemetry": list(self.execution_telemetry),
            "evaluation_windows": list(self.evaluation_windows),
            "evaluation_rate_samples": list(self.rate_samples),
        }
