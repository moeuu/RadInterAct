"""Paired photon estimates for changes at fixed detectors.

Use separate committed scenes when a shield moves. States with only an activity
change can share a scene and its per-emitter responses. A batch uses the same
random numbers at all stages and independent streams across emitters and batches.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from radcounter.core.models.radiation import DetectorSpec, IsotopeSpec
from radcounter.core.radiation.multiple_scatter import MultipleScatterModel
from radcounter.core.radiation.sampling import SourceSampleBatch

FloatArray = NDArray[np.float64]


def _identity(transport: Any) -> tuple[Any, int, tuple[str, ...]]:
    scene, materials = transport.photon_scene()
    return scene, scene.scatter_state[0], tuple(materials)


@dataclass(frozen=True)
class CountRateState:
    """Fixed source quadrature on a committed transport scene.

    Preserve source, isotope and element indices from one state to the next.
    The source arrays are copied. Keep both transport scenes alive. The
    estimator rejects geometry edits in place.
    """

    transport: Any
    samples: SourceSampleBatch
    _scene: tuple[Any, int, tuple[str, ...]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # A later wipe may overwrite the caller's activity and position arrays.
        object.__setattr__(self, "samples", deepcopy(self.samples))
        object.__setattr__(self, "_scene", _identity(self.transport))

    def check(self) -> None:
        if self._scene != _identity(self.transport):
            raise RuntimeError("photon geometry changed after the count-rate state was recorded")


@dataclass(frozen=True)
class CountRateChanges:
    """Expected cps per (state, probe) and contrasts per (operation, probe).

    A sign of zero means unresolved, except for identical input states where
    the predicted difference is exactly zero. Uncertainty concerns simulated photon
    transport only. It excludes physical counting fluctuations and model error.
    With an initial count-window screen, one-batch signs are provisional
    and the Monte Carlo half-width for those probes is masked.
    """

    rates_cps: FloatArray
    change_cps: FloatArray
    half_width_cps: FloatArray
    direction: NDArray[np.int8]
    batches_per_probe: NDArray[np.int64]
    launched_histories: int
    history_probe_pairs: int
    identical_inputs: NDArray[np.bool_]


@dataclass
class _Emitter:
    transport: Any
    sites: FloatArray
    weights: FloatArray
    source: int
    isotope: int


def _emitters(states: Sequence[CountRateState], isotopes: Sequence[IsotopeSpec]) -> list[_Emitter]:
    """Keep an entire quadrature together, including faces of zero activity."""
    groups: dict[tuple[int, int], list[_Emitter]] = {}
    for index, state in enumerate(states):
        state.check()
        sample = state.samples
        keys = np.column_stack((sample.source_id_index, sample.isotope_index))
        for src, iso in np.unique(keys, axis=0):
            if iso >= len(isotopes):
                raise ValueError("source isotope index is out of range")
            chosen = (sample.source_id_index == src) & (sample.isotope_index == iso)
            activity = sample.activity_bq[chosen]
            if not np.any(activity):
                continue
            origins = sample.positions_world_m[chosen]
            entries = groups.setdefault((int(src), int(iso)), [])
            for entry in entries:
                if entry.transport is state.transport and np.array_equal(entry.sites, origins):
                    break
            else:
                entry = _Emitter(
                    state.transport,
                    origins,
                    np.zeros((len(states), len(origins))),
                    int(src),
                    int(iso),
                )
                entries.append(entry)
            entry.weights[index] = activity
    return [e for group in groups.values() for e in group]


@lru_cache(maxsize=64)
def _critical_value(looks: int, n: int, alpha: float) -> float:
    # Split the error allowance over the scheduled looks for one contrast
    # at one probe. A t interval is approximate for Monte Carlo batch means.
    from scipy.special import stdtrit

    return float(stdtrit(n - 1, 1 - alpha / (2 * looks)))


def _refine(
    draw: Callable[[int, NDArray[np.int64]], tuple[FloatArray, int]],
    n_states: int,
    n_probes: int,
    pairs: NDArray[np.int64],
    dead_time_s: float,
    looks: tuple[int, ...],
    alpha: float,
    identical: NDArray[np.bool_] | None = None,
    window_s: float | None = None,
) -> CountRateChanges:
    """Accumulate only new paired samples at the still ambiguous probes."""
    first, last = pairs.T
    if identical is None:
        identical = np.zeros(len(pairs), dtype=bool)
    rates = np.zeros((n_states, n_probes))
    width = np.zeros((len(pairs), n_probes))
    differences = np.zeros_like(width)
    mean = np.zeros_like(width)
    m2 = np.zeros_like(width)
    counts = np.zeros(n_probes, dtype=np.int64)
    active = np.arange(n_probes)
    photons = work = previous = 0

    def record(x: FloatArray) -> FloatArray:
        return x / (1.0 + dead_time_s * x)

    schedule = looks if window_s is None else (1, *looks)
    for n in schedule:
        for b in range(previous, n):
            linear, launched = draw(b, active)
            if (
                linear.shape != (n_states, len(active))
                or not np.isfinite(linear).all()
                or (linear < 0).any()
            ):
                raise ValueError("invalid paired photon rates")
            photons += launched
            work += launched * len(active)
            rates[:, active] += (linear - rates[:, active]) / (b + 1)
            observed = record(linear)
            diff = observed[last] - observed[first]
            step = diff - mean[:, active]
            mean[:, active] += step / (b + 1)
            m2[:, active] += step * (diff - mean[:, active])
        counts[active] = n
        # The point estimate applies electronics once to the mean linear
        # rate at each endpoint. The paired differences estimate its spread.
        estimate = record(rates[:, active])
        effect = estimate[last] - estimate[first]
        differences[:, active] = effect
        if n == 1 and window_s is not None:
            # A workload screen, not a test of transport uncertainty. Do not
            # spend extra photons on large differences at the chosen dwell.
            from scipy.special import ndtri

            noise = np.sqrt((estimate[first] + estimate[last]) / window_s)
            unclear = abs(effect) <= -ndtri(alpha / 2) * noise
        else:
            stderr = np.sqrt(np.maximum(m2[:, active], 0) / (n * (n - 1)))
            width[:, active] = _critical_value(len(looks), n, alpha) * stderr
            # All batches might have missed the same rare interaction.
            unclear = (abs(effect) <= width[:, active]) | (stderr == 0)
        active = active[unclear[~identical].any(axis=0)]
        previous = n
        if not len(active):
            break
    sign = np.where((abs(differences) > width) & (width > 0), np.sign(differences), 0)
    if window_s is not None:
        single = counts == 1
        sign[:, single] = np.sign(differences[:, single])
        width = np.ma.array(width, mask=np.broadcast_to(single, width.shape))
    return CountRateChanges(
        record(rates), differences, width, sign.astype(np.int8), counts, photons, work, identical
    )


def estimate_count_rate_changes(
    states: Sequence[CountRateState],
    comparisons: Sequence[tuple[int, int]],
    detectors_m: ArrayLike,
    isotopes: Sequence[IsotopeSpec],
    detector: DetectorSpec,
    model: MultipleScatterModel,
    *,
    looks: tuple[int, ...] = (8, 16, 32, 64),
    alpha: float = 0.05,
    minimum_distance_m: float = 0.01,
    fronts_world: ArrayLike | None = None,
    window_s: float | None = None,
    initial_seeds: Mapping[tuple[int, int], int] | None = None,
) -> CountRateChanges:
    """Estimate after minus before for each (before, after) pair of state indices.

    model.histories is the requested budget per emitting object, line and
    independent batch. With 4096 histories the default looks request 32768
    through 262144 histories. Native quadrature rounds up per emitting site.
    Only probes with at least one unresolved requested contrast continue.
    All states at that probe advance together so the changes telescope.

    Set window_s to screen using the expected counting noise of two
    independent equal-duration Poisson windows. Large changes keep the
    first batch unchanged. Small ones continue to the scheduled Monte
    Carlo checks, including that first batch. To reproduce a conventional
    first pass, initial_seeds maps (source, isotope) indices to its seeds.

    The sign test is a sampling diagnostic at each probe and contrast. The
    t cutoffs split alpha over the planned looks, not across probes. Neither
    optional stopping nor these approximate intervals guarantee a sign.
    The comparison uses fixed detector poses and a common response model.
    """
    positions = np.asarray(detectors_m, dtype=float)
    if (
        positions.ndim != 2
        or positions.shape[1] != 3
        or not len(positions)
        or not np.isfinite(positions).all()
    ):
        raise ValueError("expected finite detector positions (N, 3)")
    fronts = None if fronts_world is None else np.asarray(fronts_world, dtype=float)
    if fronts is not None and fronts.shape != positions.shape:
        raise ValueError("expected one front per detector")
    pairs = np.asarray(comparisons)
    if (
        pairs.ndim != 2
        or pairs.shape[1] != 2
        or not len(pairs)
        or pairs.dtype.kind not in "iu"
        or np.any(pairs < 0)
        or np.any(pairs >= len(states))
        or np.any(pairs[:, 0] == pairs[:, 1])
    ):
        raise ValueError("expected distinct valid state indices in each contrast")
    if (
        not looks
        or any(type(n) is not int or n < 2 for n in looks)
        or any(i >= j for i, j in zip(looks, looks[1:], strict=False))
        or not 0 < alpha < 1
    ):
        raise ValueError("looks must increase from at least two batches and 0 < alpha < 1")
    if model.uncollided_only:
        raise ValueError("adaptive photon sampling requires scattering")
    if window_s is not None and (not np.isfinite(window_s) or window_s <= 0):
        raise ValueError("window_s must be finite and positive")
    emitters = _emitters(states, isotopes)
    if initial_seeds is not None:
        sizes: dict[tuple[int, int], int] = {}
        for e in emitters:
            key = (e.source, e.isotope)
            sizes[key] = max(sizes.get(key, 0), len(e.sites))
        if not sizes.keys() <= initial_seeds.keys():
            raise ValueError("missing initial seed for an emitter")
        end = 0
        for start, size in sorted((initial_seeds[key], n) for key, n in sizes.items()):
            if type(start) is not int or start < end or start + size > 2**64:
                raise ValueError("invalid or overlapping initial photon streams")
            end = start + size
    primary = np.zeros((len(states), len(positions)))
    background = float(np.sum(detector.background_cps_per_bin))

    def draw(b: int, selected: NDArray[np.int64]) -> tuple[FloatArray, int]:
        result = primary[:, selected] + background
        photons = 0
        for group in emitters:
            # Separate object streams, matched over the before and after
            # states. Filtering the probe list does not change an emitter's seed.
            if b == 0 and initial_seeds is not None:
                seed = initial_seeds[group.source, group.isotope]
            else:
                rng = np.random.SeedSequence([model.seed, b, group.source, group.isotope])
                seed = int(rng.generate_state(1, dtype=np.uint64)[0])
            lines = isotopes[group.isotope].emission_lines
            sample = replace(
                model,
                seed=seed,
                cache_mib=0,
                paired_aperture=model.probe_radius_m > 0,
                separate_line_streams=len(lines) > 1,
            )
            direct, total = sample.kernel(
                group.transport,
                group.sites,
                positions[selected],
                [line.energy_keV for line in lines],
                [line.photons_per_decay for line in lines],
                detector,
                minimum_distance_m,
                fronts_world=None if fronts is None else fronts[selected],
                scatter_only=b > 0,
            )
            if b == 0:
                primary[:, selected] += group.weights @ direct.sum(axis=-1)
            result += group.weights @ total.sum(axis=-1)
            photons += sample.statistics["histories"]
        return result, photons

    # An exact null requires the same committed geometry, sites AND weights.
    # Equal rates from a few random draws are insufficient.
    identical = np.array(
        [all(np.array_equal(e.weights[i], e.weights[j]) for e in emitters) for i, j in pairs]
    )
    answer = _refine(
        draw,
        len(states),
        len(positions),
        pairs,
        detector.dead_time_s,
        looks,
        alpha,
        identical,
        window_s,
    )
    for state in states:
        state.check()
    return answer
