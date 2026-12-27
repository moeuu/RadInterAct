"""One-step observation-conditioned countermeasure design from joint beliefs.

Virtual spectra are planning variables, never acquisition observations. A
bounded lookahead chooses one first action; its physically observed outcome must
be assimilated before a subsequent real action can be selected.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from scipy.special import xlogy

from radcounter.core.planning.joint_intervention import (
    bayes_weights,
    poisson_log_likelihood,
    probability_mass,
    weighted_tail_mean,
)


@dataclass(frozen=True, slots=True)
class InterventionDesign:
    """Public-model predictions for one first action and feasible next decisions.

    Losses are aligned by complete hypothesis, not independently combined source,
    efficiency and cause marginals. The caller declares the physical loss units and
    all cost conversion weights. No implicit count-to-Sv conversion is performed.
    """

    action_id: str
    expected_counts: np.ndarray
    followup_ids: tuple[str, ...]
    final_route_loss: np.ndarray
    first_cost: float
    first_resource_cost: np.ndarray
    followup_resource_cost: np.ndarray

    def __post_init__(self) -> None:
        """Validate axes and own copies to prevent changes during selection."""
        fields = (
            "expected_counts",
            "final_route_loss",
            "first_resource_cost",
            "followup_resource_cost",
        )
        for name in fields:
            array = np.array(getattr(self, name), dtype=np.float64, copy=True)
            if not np.all(np.isfinite(array)) or np.any(array < 0):
                raise ValueError(
                    "design predictions and resource costs must be finite and nonnegative"
                )
            array.flags.writeable = False
            object.__setattr__(self, name, array)
        if (
            not self.action_id
            or not self.followup_ids
            or len(set(self.followup_ids)) != len(self.followup_ids)
        ):
            raise ValueError("design needs one action and distinct possible followups")
        if self.expected_counts.ndim != 2 or min(self.expected_counts.shape) < 1:
            raise ValueError("expected counts must have hypothesis/spectral axes")
        if self.final_route_loss.shape != (len(self.followup_ids), len(self.expected_counts)):
            raise ValueError("losses must have followup/hypothesis axes")
        if self.first_resource_cost.ndim != 1 or self.followup_resource_cost.shape != (
            len(self.followup_ids),
            len(self.first_resource_cost),
        ):
            raise ValueError("all first and future actions need the same resource axes")
        if not np.isfinite(self.first_cost) or self.first_cost < 0:
            raise ValueError("the first action cost must be finite and nonnegative")


class InterventionLookaheadPlanner:
    """Evaluate posterior-predictive information and future resource-feasible loss."""

    def __init__(
        self,
        *,
        virtual_observations: int = 128,
        tail_mass: float = 0.1,
        tail_risk_weight: float = 0.5,
        seed: int = 0,
    ) -> None:
        """Declare Monte Carlo precision, upper-tail risk, and independent RNG."""
        if (
            virtual_observations < 2
            or not 0 < tail_mass <= 1
            or not 0 <= tail_risk_weight <= 1
            or seed < 0
        ):
            raise ValueError("invalid lookahead precision, risk, or seed")
        self.virtual_observations = virtual_observations
        self.tail_mass = tail_mass
        self.tail_risk_weight = tail_risk_weight
        self.seed = seed

    def _risk(self, losses: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Combine the posterior mean and the exact finite-distribution tail mean."""
        means = weights @ losses.T
        tail = weighted_tail_mean(losses, weights, tail_mass=self.tail_mass)
        return (1 - self.tail_risk_weight) * means + self.tail_risk_weight * tail

    def select(
        self,
        designs: tuple[InterventionDesign, ...],
        weights: np.ndarray,
        remaining_resources: np.ndarray,
        *,
        decision_index: int = 0,
    ) -> dict[str, object]:
        """Return one executable action; leave inputs and scientific belief unchanged."""
        mass = probability_mass(weights)
        resources = np.asarray(remaining_resources, dtype=np.float64)
        # Positive infinity denotes an explicitly unbounded resource, e.g.
        # elapsed work during live play. Action costs themselves remain finite.
        if resources.ndim != 1 or np.any(np.isnan(resources)) or np.any(resources < 0):
            raise ValueError("remaining resources must be nonnegative or explicitly unbounded")
        if len({design.action_id for design in designs}) != len(designs) or decision_index < 0:
            raise ValueError("action identifiers must be unique and decision index nonnegative")
        rows = []
        latent_rng = np.random.default_rng(
            np.random.SeedSequence([self.seed, decision_index, 0x50524544])
        )
        latent = latent_rng.choice(len(mass), size=self.virtual_observations, p=mass)
        for design in designs:
            if (
                len(design.expected_counts) != len(mass)
                or design.first_resource_cost.shape != resources.shape
            ):
                raise ValueError("design hypotheses/resources differ from the planning problem")
            feasible = np.all(
                design.first_resource_cost + design.followup_resource_cost <= resources + 1e-12,
                axis=1,
            )
            if not np.any(feasible):
                rows.append(
                    {
                        "action_id": design.action_id,
                        "feasible": False,
                        "reason": "no_complete_resource_feasible_first_and_next_action",
                    }
                )
                continue
            digest = hashlib.sha256(design.action_id.encode()).digest()
            rng = np.random.default_rng(
                np.random.SeedSequence(
                    [self.seed, decision_index, int.from_bytes(digest[:8], "little"), 0x56495254]
                )
            )
            # All hypothetical spectra and their complete-state likelihoods are
            # batched. The small outer loop coordinates distinct physical designs.
            spectra = rng.poisson(design.expected_counts[latent])
            likelihood = poisson_log_likelihood(spectra, design.expected_counts)
            updated, _ = bayes_weights(likelihood, mass)
            losses = design.final_route_loss[feasible]
            followup_ids = np.asarray(design.followup_ids)[feasible]
            conditional_risks = self._risk(losses, updated)
            selected = np.argmin(conditional_risks, axis=1)
            realized_risks = conditional_risks[np.arange(len(selected)), selected]
            blind_risks = self._risk(losses, mass)
            kl = np.sum(xlogy(updated, updated) - xlogy(updated, mass), axis=1)
            if not np.all(np.isfinite(kl)) or np.min(kl) < -1e-10:
                raise RuntimeError("invalid posterior-predictive information gain")
            rows.append(
                {
                    "action_id": design.action_id,
                    "feasible": True,
                    "lookahead_loss": design.first_cost + float(np.mean(realized_risks)),
                    "blind_followup_loss": design.first_cost + float(np.min(blind_risks)),
                    "expected_information_gain_nats": float(np.mean(kl)),
                    "information_gain_standard_error": float(np.std(kl, ddof=1) / np.sqrt(len(kl))),
                    "lookahead_standard_error": float(
                        np.std(realized_risks, ddof=1) / np.sqrt(len(realized_risks))
                    ),
                    "value_of_observation": float(np.min(blind_risks) - np.mean(realized_risks)),
                    "followup_selection_counts": {
                        str(name): int(np.sum(followup_ids[selected] == name))
                        for name in followup_ids
                    },
                    "first_resource_cost": design.first_resource_cost.tolist(),
                    "virtual_observation_count": self.virtual_observations,
                }
            )
        valid = [row for row in rows if row["feasible"]]
        if not valid:
            return {
                "selected_action_id": None,
                "termination": "resources_exhausted",
                "candidates": rows,
            }
        selected_row = min(valid, key=lambda row: (row["lookahead_loss"], row["action_id"]))
        return {
            "selected_action_id": selected_row["action_id"],
            "candidates": rows,
            "decision_index": decision_index,
            "method": "one_step_posterior_predictive_risk",
            "seed": self.seed,
            "tail_mass": self.tail_mass,
            "tail_risk_weight": self.tail_risk_weight,
        }


def select_eig_constrained_design(
    eig: np.ndarray, prior_fisher_gain: np.ndarray, *, retained_fraction: float = 0.95
) -> int:
    """Select G among independently confirmed complete designs passing the EIG floor.

    This is the October decision rule, not a search algorithm or a population-EIG
    guarantee. The source planner owns the 64-pair greedy/exchange search and its
    independent re-evaluation; this helper accepts those frozen final scores.
    """
    information = np.asarray(eig, dtype=np.float64)
    gain = np.asarray(prior_fisher_gain, dtype=np.float64)
    if information.ndim != 1 or not len(information) or gain.shape != information.shape:
        raise ValueError("complete-action EIG and prior design gains must align")
    if (
        not np.all(np.isfinite(information))
        or not np.all(np.isfinite(gain))
        or np.any(information < 0)
    ):
        raise ValueError("design scores must be finite and EIG nonnegative")
    if not 0 < retained_fraction <= 1:
        raise ValueError("retained EIG fraction must be in (0,1]")
    feasible = np.flatnonzero(information >= retained_fraction * np.max(information))
    return int(max(feasible, key=lambda index: (gain[index], information[index], -index)))
