"""Joint finite-hypothesis inference and information-valued interventions.

This implements the countermeasure part of the October 2026 meeting proposal.
A hypothesis is a complete correlated source/effect/cause state supplied by a
public forward model. It can be initialized from a particle estimator. This
finite-support update is not a replacement for continuous source exact-RJ.

Real observations and hypothetical planning observations have distinct entry
points. Planning never mutates the scientific posterior or its history.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln, logsumexp, xlogy


def probability_mass(values: np.ndarray) -> np.ndarray:
    """Normalize finite nonnegative masses while preserving absent support."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not len(array) or not np.all(np.isfinite(array)):
        raise ValueError("hypothesis weights must be a nonempty finite vector")
    if np.any(array < 0) or not np.sum(array) > 0:
        raise ValueError("hypothesis weights need positive nonnegative total mass")
    return array / np.sum(array)


def poisson_log_likelihood(counts: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """Return batched complete-spectrum Poisson likelihoods (..., state)."""
    observed = np.asarray(counts)
    rates = np.asarray(expected, dtype=np.float64)
    if observed.ndim < 1 or rates.ndim != 2 or observed.shape[-1] != rates.shape[-1]:
        raise ValueError("counts and expected counts must share the spectral axis")
    if (
        not np.all(np.isfinite(observed))
        or np.any(observed < 0)
        or np.any(observed != np.floor(observed))
    ):
        raise ValueError("observations must contain nonnegative integer counts")
    if not np.all(np.isfinite(rates)) or np.any(rates < 0):
        raise ValueError("hypothesis expected counts must be finite and nonnegative")
    return np.sum(
        xlogy(observed[..., None, :], rates) - rates - gammaln(observed[..., None, :] + 1), axis=-1
    )


def bayes_weights(log_likelihood: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bayes-reweight correlated whole states without adding a probability floor."""
    mass = probability_mass(weights)
    likelihood = np.asarray(log_likelihood, dtype=np.float64)
    if (
        likelihood.shape[-1] != len(mass)
        or np.any(np.isnan(likelihood))
        or np.any(np.isposinf(likelihood))
    ):
        raise ValueError("likelihood must have a valid hypothesis axis")
    log_mass = np.full_like(mass, -np.inf)
    np.log(mass, out=log_mass, where=mass > 0)
    joint = likelihood + log_mass
    evidence = logsumexp(joint, axis=-1, keepdims=True)
    if not np.all(np.isfinite(evidence)):
        raise ValueError("no supported hypothesis explains this observation")
    posterior = np.exp(joint - evidence)
    posterior /= np.sum(posterior, axis=-1, keepdims=True)
    return posterior, np.squeeze(evidence, axis=-1)


@dataclass(frozen=True, slots=True)
class InterventionObservation:
    """One disjoint, jointly modeled detector/spectrum acquisition window."""

    observation_id: str
    started_sim_s: float
    completed_sim_s: float
    counts: np.ndarray
    response_contract_id: str

    def __post_init__(self) -> None:
        """Copy counts and reject clocks or identifiers before assimilation."""
        if not self.observation_id or not self.response_contract_id:
            raise ValueError("observation and response contract identities are required")
        if not (
            math.isfinite(self.started_sim_s)
            and math.isfinite(self.completed_sim_s)
            and 0 <= self.started_sim_s < self.completed_sim_s
        ):
            raise ValueError("a positive simulation-time interval is required")
        counts = np.array(self.counts, copy=True)
        if counts.ndim != 1 or not len(counts) or not np.all(np.isfinite(counts)):
            raise ValueError("observation counts must be a finite vector")
        if np.any(counts < 0) or np.any(counts != np.floor(counts)):
            raise ValueError("observation counts must be nonnegative integers")
        counts = counts.astype(np.int64)
        counts.flags.writeable = False
        object.__setattr__(self, "counts", counts)


class JointInterventionPosterior:
    """Sequential joint update over a declared, fixed set of complete states."""

    def __init__(
        self,
        weights: np.ndarray,
        parameters: Mapping[str, np.ndarray],
        *,
        response_contract_id: str,
    ) -> None:
        """Retain aligned parameter rows, including any source/effect correlation."""
        self.initial_weights = probability_mass(weights)
        self.weights = self.initial_weights.copy()
        self.parameters = {}
        if not parameters or not response_contract_id:
            raise ValueError("a joint hypothesis description and response contract are required")
        for name, value in parameters.items():
            array = np.array(value, copy=True)
            if array.ndim < 1 or len(array) != len(self.weights) or not np.all(np.isfinite(array)):
                raise ValueError("all hypothesis parameters must have the same finite state axis")
            array.flags.writeable = False
            self.parameters[name] = array
        self.response_contract_id = response_contract_id
        self.history: list[dict[str, object]] = []
        self._identifiers: set[str] = set()
        self._last_completed_sim_s = 0.0

    @property
    def effective_hypothesis_count(self) -> float:
        """Report degeneracy without silently rejuvenating or restoring support."""
        return float(1 / np.sum(self.weights**2))

    def assimilate(
        self,
        observation: InterventionObservation,
        expected_counts: np.ndarray,
        *,
        forward_contract_id: str,
    ) -> dict[str, object]:
        """Use one real window once; commit state only after every check passes."""
        if (
            observation.response_contract_id != self.response_contract_id
            or forward_contract_id != self.response_contract_id
        ):
            raise ValueError("observation and hypothesis response contracts differ")
        if observation.observation_id in self._identifiers:
            raise ValueError("an observation cannot be assimilated twice")
        if observation.started_sim_s < self._last_completed_sim_s - 1e-9:
            raise ValueError("overlapping or reversed observation windows would double-count data")
        likelihood = poisson_log_likelihood(observation.counts, expected_counts)
        updated, evidence = bayes_weights(likelihood, self.weights)
        observation_record = {
            "observation_id": observation.observation_id,
            "started_sim_s": observation.started_sim_s,
            "completed_sim_s": observation.completed_sim_s,
            "counts": observation.counts.tolist(),
            "response_contract_id": observation.response_contract_id,
        }
        row = {
            **observation_record,
            "conditional_log_evidence": float(evidence),
            "effective_hypothesis_count": float(1 / np.sum(updated**2)),
            "weights": updated.tolist(),
        }
        self.weights = updated
        self.history.append(row)
        self._identifiers.add(observation.observation_id)
        self._last_completed_sim_s = observation.completed_sim_s
        return row

    def marginal_mass(self, parameter: str) -> dict[float, float]:
        """Sum the correlated joint posterior by a scalar discrete cause label."""
        values = self.parameters[parameter]
        if values.ndim != 1:
            raise ValueError("discrete marginal requires one label per hypothesis")
        return {
            float(value): float(np.sum(self.weights[values == value]))
            for value in np.unique(values)
        }

    def assimilate_pose_error(
        self,
        *,
        observation_id: str,
        timestamp_sim_s: float,
        observed_error_m: np.ndarray,
        covariance_m2: np.ndarray,
        parameter: str = "shield_offset_m",
    ) -> dict[str, object]:
        """Fuse independent public pose telemetry once without reusing gamma counts.

        The host must declare the pose sensor's covariance and separate random
        stream. An evaluator-only true placement error is not a pose observation.
        This channel does not advance the disjoint gamma-window clock.
        """
        if not observation_id or observation_id in self._identifiers:
            raise ValueError("pose observation requires a new unique identity")
        if (
            not math.isfinite(timestamp_sim_s)
            or timestamp_sim_s < self._last_completed_sim_s - 1e-9
        ):
            raise ValueError("pose observation cannot precede already assimilated gamma data")
        observed = np.asarray(observed_error_m, dtype=float)
        covariance = np.asarray(covariance_m2, dtype=float)
        hypotheses = self.parameters[parameter]
        if (
            observed.shape != (3,)
            or covariance.shape != (3, 3)
            or hypotheses.shape != (len(self.weights), 3)
        ):
            raise ValueError("pose evidence needs aligned three-dimensional offsets")
        if (
            not np.all(np.isfinite(observed))
            or not np.all(np.isfinite(covariance))
            or not np.allclose(covariance, covariance.T)
        ):
            raise ValueError("pose evidence/covariance must be finite and symmetric")
        try:
            root = np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError as error:
            raise ValueError("pose covariance must be positive definite") from error
        whitened = np.linalg.solve(root, (hypotheses - observed).T).T
        log_likelihood = (
            -0.5 * np.sum(whitened**2, axis=1)
            - np.sum(np.log(np.diag(root)))
            - 1.5 * math.log(2 * math.pi)
        )
        updated, evidence = bayes_weights(log_likelihood, self.weights)
        record = {
            "observation_id": observation_id,
            "evidence_kind": "independent_pose_telemetry",
            "timestamp_sim_s": timestamp_sim_s,
            "observed_error_m": observed.tolist(),
            "covariance_m2": covariance.tolist(),
            "conditional_log_evidence": float(evidence),
            "weights": updated.tolist(),
            "effective_hypothesis_count": float(1 / np.sum(updated**2)),
        }
        self.weights = updated
        self.history.append(record)
        self._identifiers.add(observation_id)
        return record


def weighted_tail_mean(loss: np.ndarray, weights: np.ndarray, *, tail_mass: float) -> np.ndarray:
    """Compute exact upper-tail CVaR, including fractional boundary mass."""
    values = np.asarray(loss, dtype=np.float64)
    mass = np.asarray(weights, dtype=np.float64)
    if not 0 < tail_mass <= 1 or values.ndim != 2 or mass.shape[-1] != values.shape[-1]:
        raise ValueError("tail loss needs action/state losses and aligned probability masses")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(mass)) or np.any(mass < 0):
        raise ValueError("risk inputs must be finite and weights nonnegative")
    if not np.allclose(np.sum(mass, axis=-1), 1.0):
        raise ValueError("risk weights must sum to one")
    order = np.argsort(-values, axis=-1)
    sorted_loss = np.take_along_axis(values, order, axis=-1)
    expanded_mass = np.broadcast_to(mass[..., None, :], mass.shape[:-1] + values.shape)
    sorted_mass = np.take_along_axis(
        expanded_mass, np.broadcast_to(order, expanded_mass.shape), axis=-1
    )
    preceding = np.cumsum(sorted_mass, axis=-1) - sorted_mass
    included = np.clip(tail_mass - preceding, 0, None)
    included = np.minimum(included, sorted_mass)
    return np.sum(included * sorted_loss, axis=-1) / tail_mass
