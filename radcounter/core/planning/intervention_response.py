"""Activity-conserving source/effect predictions conditioned on public tool logs.

Geometry kernels are supplied by the host's public hypothetical-scene response
API in cps/Bq. They include isotope yield and detector response. The model does
not read USD activity maps, private efficiencies, or realized disturbance data.
"""

from __future__ import annotations

import math

import numpy as np

from radcounter.core.planning.joint_intervention import probability_mass


def predict_joint_rates(
    *,
    source_activity_bq: np.ndarray,
    removal_coefficient_s_inv: np.ndarray,
    cumulative_exposure_s: np.ndarray,
    geometry_hypothesis_index: np.ndarray,
    source_kernel_cps_per_bq: np.ndarray,
    waste_kernel_cps_per_bq: np.ndarray,
    background_cps_per_bin: np.ndarray,
    detector_dead_time_s: np.ndarray,
    source_response_gain: np.ndarray | None = None,
    response_state_index: np.ndarray | None = None,
    return_audit: bool = True,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Predict all joint states in batches, preserving removed isotope activity.

    Activity and removal coefficients have axes (hypothesis, source basis).
    Kernels have axes (geometry hypothesis, source basis, detector, bin).
    Each source basis retains its isotope identity in its waste kernel. Tool
    exposure is a measured geometric/process input, not inferred source removal.
    """
    activity = np.asarray(source_activity_bq, dtype=np.float64)
    coefficient = np.asarray(removal_coefficient_s_inv, dtype=np.float64)
    exposure = np.asarray(cumulative_exposure_s, dtype=np.float64)
    geometry = np.asarray(geometry_hypothesis_index)
    source = np.asarray(source_kernel_cps_per_bq, dtype=np.float64)
    waste = np.asarray(waste_kernel_cps_per_bq, dtype=np.float64)
    background = np.asarray(background_cps_per_bin, dtype=np.float64)
    dead_time = np.asarray(detector_dead_time_s, dtype=np.float64)
    if (
        activity.ndim != 2
        or coefficient.shape != activity.shape
        or exposure.shape != activity.shape[1:]
    ):
        raise ValueError("source/effect state and public exposure axes differ")
    if source.ndim != 4 or waste.shape != source.shape or source.shape[1] != activity.shape[1]:
        raise ValueError(
            "source/waste kernels must preserve geometry, source, detector and bin axes"
        )
    if background.shape != source.shape[2:] or dead_time.shape != (source.shape[2],):
        raise ValueError("background and dead-time axes must match physical detectors")
    states = (
        np.arange(len(activity))
        if response_state_index is None
        else np.asarray(response_state_index)
    )
    if (
        states.ndim != 1
        or not np.issubdtype(states.dtype, np.integer)
        or np.any(states < 0)
        or np.any(states >= len(activity))
    ):
        raise ValueError("response equivalence indices must select declared source/effect rows")
    if geometry.shape != states.shape or not np.issubdtype(geometry.dtype, np.integer):
        raise ValueError("each complete state needs an integer geometry-hypothesis index")
    if np.any(geometry < 0) or np.any(geometry >= len(source)):
        raise ValueError("geometry hypothesis is outside the declared model support")
    gain = (
        np.ones(len(activity))
        if source_response_gain is None
        else np.asarray(source_response_gain, dtype=float)
    )
    if gain.shape != (len(activity),):
        raise ValueError("response gain must have one value per joint state")
    for array in (activity, coefficient, exposure, source, waste, background, dead_time, gain):
        if not np.all(np.isfinite(array)) or np.any(array < 0):
            raise ValueError("response inputs must be finite and nonnegative")
    remaining = activity * np.exp(-coefficient * exposure)
    removed = activity - remaining
    # Native response kernels are shared, but source/effect hypotheses remain
    # correlated. This matrix contraction never expands a geometry per particle.
    all_source_rates = np.einsum("ns,gsdb->ngdb", remaining, source, optimize=True)
    all_waste_rates = np.einsum("ns,gsdb->ngdb", removed, waste, optimize=True)
    source_rates = gain[states, None, None] * (
        all_source_rates[states, geometry] + all_waste_rates[states, geometry]
    )
    input_total = source_rates + background
    live_fraction = 1 / (1 + dead_time[None, :] * np.sum(input_total, axis=-1))
    total = input_total * live_fraction[..., None]
    if not return_audit:
        # The online loop only needs the detector tensor. Expanding a full
        # wall inventory per correlated hypothesis here can cost tens of MB.
        return total, {}
    return total, {
        "remaining_activity_bq": remaining[states],
        "transferred_waste_activity_bq": removed[states],
        "activity_balance_error_bq": np.sum(activity - remaining - removed, axis=-1)[states],
        "source_cps_per_bin": source_rates * live_fraction[..., None],
        "background_cps_per_bin": background[None, :, :] * live_fraction[..., None],
    }


def conservative_exposure_s(
    remaining_fraction: float,
    coefficient_s_inv: np.ndarray,
    weights: np.ndarray,
    *,
    lower_tail_probability: float = 0.05,
) -> float | None:
    """Size treatment from a lower credible coefficient; zero support stays unresolved.

    This concerns exposure of a contacted region. It cannot certify full-surface
    coverage or removal of sources inaccessible to the tool.
    """
    coefficient = np.asarray(coefficient_s_inv, dtype=np.float64)
    mass = probability_mass(weights)
    if (
        coefficient.shape != mass.shape
        or not np.all(np.isfinite(coefficient))
        or np.any(coefficient < 0)
    ):
        raise ValueError("coefficient hypotheses must be nonnegative and aligned")
    if not 0 < remaining_fraction < 1 or not 0 < lower_tail_probability < 1:
        raise ValueError("remaining fraction and lower-tail probability must be in (0,1)")
    order = np.argsort(coefficient)
    cutoff = min(
        int(np.searchsorted(np.cumsum(mass[order]), lower_tail_probability)), len(order) - 1
    )
    lower = float(coefficient[order[cutoff]])
    return -math.log(remaining_fraction) / lower if lower > 0 else None


class PredictionWindowIntegrator:
    """Integrate batched hypothetical rates on the real observation time grid."""

    def __init__(self, duration_s: float) -> None:
        """Configure a positive common acquisition window without an RNG."""
        if not math.isfinite(duration_s) or duration_s <= 0:
            raise ValueError("prediction integration duration must be positive")
        self.duration_s = duration_s
        self._last_time = None
        self._last_rates = None
        self._started = None
        self._accumulated = None

    def add(
        self, timestamp_sim_s: float, rates: np.ndarray
    ) -> list[tuple[float, float, np.ndarray]]:
        """Integrate linear response segments and return completed predictions only."""
        value = np.array(rates, dtype=np.float64, copy=True)
        if value.ndim != 3 or not np.all(np.isfinite(value)) or np.any(value < 0):
            raise ValueError("prediction rates require nonnegative hypothesis/detector/bin axes")
        if not math.isfinite(timestamp_sim_s) or timestamp_sim_s < 0:
            raise ValueError("prediction time must be finite and nonnegative")
        if self._last_time is None:
            self._last_time, self._started = timestamp_sim_s, timestamp_sim_s
            self._last_rates = value
            self._accumulated = np.zeros_like(value)
            return []
        if timestamp_sim_s <= self._last_time or value.shape != self._last_rates.shape:
            raise ValueError("prediction time must increase and axes must stay fixed")
        beginning = self._last_time
        cursor = beginning
        windows = []
        while cursor < timestamp_sim_s - 1e-12:
            end = min(timestamp_sim_s, self._started + self.duration_s)
            left = (cursor - beginning) / (timestamp_sim_s - beginning)
            right = (end - beginning) / (timestamp_sim_s - beginning)
            delta = value - self._last_rates
            self._accumulated += (end - cursor) * (self._last_rates + 0.5 * (left + right) * delta)
            cursor = end
            if cursor >= self._started + self.duration_s - 1e-10:
                windows.append(
                    (self._started, self._started + self.duration_s, self._accumulated.copy())
                )
                self._started += self.duration_s
                self._accumulated.fill(0)
        self._last_rates = value
        self._last_time = timestamp_sim_s
        return windows
