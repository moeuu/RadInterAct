"""Simulation-clock integration of changing detector response.

Rates are the output of the detector's transport/response/electronics path.
Linear interpolation is integrated exactly within each acquisition window.
Poisson draws occur once per completed window, never once per render frame.
This is an effective-rate Poisson observation model, not an exact renewal
process for a high-rate detector with dead time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
COMPONENTS = ("total", "primary", "source", "background")


def _immutable_vector(value: object, *, name: str) -> FloatArray:
    array = np.array(value, dtype=np.float64, copy=True)
    if array.ndim != 1 or not len(array) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a nonempty finite vector")
    array.flags.writeable = False
    return array


@dataclass(frozen=True, slots=True)
class DetectorRateSample:
    """Evaluator-only instantaneous rates after detector electronics."""

    timestamp_sim_s: float
    total_cps_per_bin: FloatArray
    primary_cps_per_bin: FloatArray
    source_cps_per_bin: FloatArray
    background_cps_per_bin: FloatArray

    def __post_init__(self) -> None:
        if not math.isfinite(self.timestamp_sim_s) or self.timestamp_sim_s < 0:
            raise ValueError("sample time must be finite and nonnegative")
        vectors = []
        for component in COMPONENTS:
            name = f"{component}_cps_per_bin"
            array = _immutable_vector(getattr(self, name), name=name)
            if np.any(array < 0):
                raise ValueError(f"{name} must be nonnegative")
            object.__setattr__(self, name, array)
            vectors.append(array)
        if len({array.shape for array in vectors}) != 1:
            raise ValueError("all response components must have the same bin shape")
        if not np.allclose(vectors[0], vectors[2] + vectors[3], rtol=1e-9, atol=1e-12):
            raise ValueError("total response must equal source plus background")
        if np.any(vectors[1] > vectors[2] + 1e-12):
            raise ValueError("primary response cannot exceed corrected source response")

    def matrix(self) -> FloatArray:
        return np.stack([getattr(self, f"{component}_cps_per_bin") for component in COMPONENTS])


@dataclass(frozen=True, slots=True)
class IntegratedDetectorWindow:
    """A public observation and separately accessible evaluation expectations."""

    measurement_id: str
    detector_id: str
    started_sim_s: float
    completed_sim_s: float
    energy_bin_edges_keV: FloatArray
    counts_per_bin: IntArray
    expected_counts_by_component: FloatArray
    integration_segments: int
    complete: bool

    @property
    def duration_s(self) -> float:
        return self.completed_sim_s - self.started_sim_s

    def public_observation(self) -> dict[str, object]:
        """Expose measured counts/timing, never expected rates or source truth."""

        return {
            "measurement_id": self.measurement_id,
            "detector_id": self.detector_id,
            "timestamp_sim_s": self.started_sim_s,
            "completed_sim_s": self.completed_sim_s,
            "duration_s": self.duration_s,
            "energy_bin_edges_keV": self.energy_bin_edges_keV.tolist(),
            "counts_per_bin": self.counts_per_bin.tolist(),
            "complete": self.complete,
        }

    def evaluation_record(self) -> dict[str, object]:
        """Return an offline audit, which must not be passed to a controller."""

        return {
            **self.public_observation(),
            "expected_counts_by_component": {
                name: self.expected_counts_by_component[index].tolist()
                for index, name in enumerate(COMPONENTS)
            },
            "integration_segments": self.integration_segments,
            "integration_rule": "piecewise_linear_rate",
            "count_model": "poisson_effective_rate",
        }


class TimeResolvedCounter:
    """Integrate a continuous rate history on fixed, non-overlapping windows.

    Call ``add_sample`` with the initial response, then with each physical
    sample. The caller must bound the physical sampling interval and perform a
    convergence study when geometry or activity changes rapidly. A discontinuity
    may be declared explicitly with ``replace_boundary_sample``; this avoids
    smoothing an instantaneous change over the preceding interval.
    """

    def __init__(
        self,
        *,
        detector_id: str,
        energy_bin_edges_keV: FloatArray,
        integration_time_s: float,
        rng: np.random.Generator,
        measurement_prefix: str = "continuous",
    ) -> None:
        edges = _immutable_vector(energy_bin_edges_keV, name="energy bin edges")
        if len(edges) < 2 or np.any(np.diff(edges) <= 0):
            raise ValueError("energy bin edges must be strictly increasing")
        if not detector_id or not measurement_prefix:
            raise ValueError("detector ID and measurement prefix are required")
        if not math.isfinite(integration_time_s) or integration_time_s <= 0:
            raise ValueError("integration time must be finite and positive")
        self.detector_id = detector_id
        self.energy_bin_edges_keV = edges
        self.integration_time_s = float(integration_time_s)
        self._rng = rng
        self._prefix = measurement_prefix
        self._previous: DetectorRateSample | None = None
        self._started_sim_s = 0.0
        self._origin_sim_s = 0.0
        self._index = 0
        self._expected = np.zeros((len(COMPONENTS), len(edges) - 1))
        self._segments = 0
        self._closed = False

    def _validate_sample(self, sample: DetectorRateSample) -> None:
        if self._closed:
            raise RuntimeError("acquisition has ended")
        if sample.total_cps_per_bin.shape != (len(self.energy_bin_edges_keV) - 1,):
            raise ValueError("sample bin count does not match the detector")

    def _finalize(self, completed_sim_s: float, *, complete: bool) -> IntegratedDetectorWindow:
        expectation = self._expected.copy()
        expectation.flags.writeable = False
        counts = self._rng.poisson(expectation[0]).astype(np.int64)
        counts.flags.writeable = False
        result = IntegratedDetectorWindow(
            measurement_id=f"{self._prefix}:{self.detector_id}:{self._index:08d}",
            detector_id=self.detector_id,
            started_sim_s=self._started_sim_s,
            completed_sim_s=completed_sim_s,
            energy_bin_edges_keV=self.energy_bin_edges_keV,
            counts_per_bin=counts,
            expected_counts_by_component=expectation,
            integration_segments=self._segments,
            complete=complete,
        )
        self._index += 1
        self._started_sim_s = completed_sim_s
        self._expected.fill(0.0)
        self._segments = 0
        return result

    def add_sample(self, sample: DetectorRateSample) -> tuple[IntegratedDetectorWindow, ...]:
        """Integrate through a physical sample and return completed windows."""

        self._validate_sample(sample)
        previous = self._previous
        if previous is None:
            self._previous = sample
            self._origin_sim_s = self._started_sim_s = sample.timestamp_sim_s
            return ()
        if sample.timestamp_sim_s <= previous.timestamp_sim_s:
            raise ValueError("acquisition sample times must increase strictly")
        start = previous.timestamp_sim_s
        end = sample.timestamp_sim_s
        rate = previous.matrix()
        slope = (sample.matrix() - rate) / (end - start)
        cursor = start
        completed = []
        while cursor < end:
            boundary = self._origin_sim_s + (self._index + 1) * self.integration_time_s
            stop = min(end, boundary)
            if stop <= cursor:
                raise ValueError("integration window is below simulation-clock resolution")
            first_rate = rate + slope * (cursor - start)
            last_rate = rate + slope * (stop - start)
            # Nonnegative endpoints imply nonnegative integrals; clamp roundoff only.
            self._expected += np.maximum(0.0, (first_rate + last_rate) * 0.5 * (stop - cursor))
            self._segments += 1
            cursor = stop
            if stop == boundary:
                completed.append(self._finalize(stop, complete=True))
        self._previous = sample
        return tuple(completed)

    def replace_boundary_sample(self, sample: DetectorRateSample) -> None:
        """Declare an instantaneous change after integrating to its exact time."""

        self._validate_sample(sample)
        if self._previous is None or sample.timestamp_sim_s != self._previous.timestamp_sim_s:
            raise ValueError("a discontinuity must be at the last integrated time")
        self._previous = sample

    def finish(self) -> IntegratedDetectorWindow | None:
        """End acquisition, retaining any partial window with complete=False."""

        if self._closed:
            raise RuntimeError("acquisition has already ended")
        self._closed = True
        if self._previous is None or self._previous.timestamp_sim_s <= self._started_sim_s:
            return None
        return self._finalize(self._previous.timestamp_sim_s, complete=False)
