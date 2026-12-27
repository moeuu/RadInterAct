"""Predeclared experiment attempts with failure-inclusive statistics."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from statistics import NormalDist

import numpy as np
from scipy.stats import t as student_t

from radcounter.core.experiments.atomic_bundle import (
    EvidenceClass,
    ExperimentArtifactBundle,
)
from radcounter.core.models.actions import ActionStatus


class AttemptStatus(StrEnum):
    SUCCESS = "success"
    OPERATION_FAILURE = "operation_failure"
    INFRASTRUCTURE_FAILURE = "infrastructure_failure"
    INVALID_EVIDENCE = "invalid_evidence"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"


def classify_physical_completion(payload: Mapping[str, object], return_code: int) -> AttemptStatus:
    """Classify a finished child before the campaign validates its metrics."""
    runtime = payload.get("execution_runtime")
    if not isinstance(runtime, Mapping) or not runtime:
        return AttemptStatus.INFRASTRUCTURE_FAILURE
    invariants = payload.get("invariants")
    if (
        payload.get("acquisition_error")
        or payload.get("failure_kind") == AttemptStatus.INVALID_EVIDENCE
        or (
            isinstance(invariants, Mapping)
            and any(value is not True for value in invariants.values())
        )
    ):
        return AttemptStatus.INVALID_EVIDENCE
    failed_statuses = (ActionStatus.FAILED, ActionStatus.PARTIAL, ActionStatus.REJECTED)
    for operation in payload.get("operations") or ():
        result = operation.get("result") if isinstance(operation, Mapping) else None
        if isinstance(result, Mapping) and result.get("status") in failed_statuses:
            return AttemptStatus.OPERATION_FAILURE
    if return_code == 0 and payload.get("success") is True:
        return AttemptStatus.SUCCESS
    return AttemptStatus.INFRASTRUCTURE_FAILURE


@dataclass(frozen=True, slots=True)
class AttemptSpec:
    attempt_id: str
    scenario_id: str
    policy_id: str
    seed: int
    evidence_class: EvidenceClass

    def __post_init__(self) -> None:
        if not self.attempt_id or any(
            character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
            for character in self.attempt_id
        ):
            raise ValueError("attempt ID must be a nonempty filename-safe identifier")
        if (
            not self.scenario_id
            or not self.policy_id
            or type(self.seed) is not int
            or self.seed < 0
        ):
            raise ValueError("attempt requires scenario, policy and nonnegative seed")
        object.__setattr__(self, "evidence_class", EvidenceClass(self.evidence_class))


@dataclass(frozen=True, slots=True)
class AttemptResult:
    spec: AttemptSpec
    status: AttemptStatus
    metrics: Mapping[str, float]
    runtime_identity: Mapping[str, object]
    artifact_paths: tuple[str, ...] = ()
    reason: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", AttemptStatus(self.status))
        for name, value in self.metrics.items():
            if (
                not isinstance(value, (float, int))
                or isinstance(value, bool)
                or not math.isfinite(value)
            ):
                raise ValueError(f"campaign metric {name!r} must be finite and numeric")
        if self.status is not AttemptStatus.SUCCESS and not self.reason:
            raise ValueError("an unsuccessful attempt requires its reason")
        if (
            self.status in {AttemptStatus.SUCCESS, AttemptStatus.OPERATION_FAILURE}
            and not self.runtime_identity
        ):
            raise ValueError("executed attempts require a runtime identity")
        json.dumps(dict(self.runtime_identity), allow_nan=False)


def binomial_interval(successes: int, total: int, confidence: float = 0.95) -> dict[str, object]:
    """Wilson score interval, including all-failure and all-success samples."""

    if total < 0 or successes < 0 or successes > total or not 0 < confidence < 1:
        raise ValueError("invalid binomial counts or confidence level")
    if total == 0:
        return {"n": 0, "successes": 0, "fraction": None, "interval": None}
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    proportion = successes / total
    scale = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / scale
    half = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total**2)) / scale
    return {
        "n": total,
        "successes": successes,
        "fraction": proportion,
        "interval": [max(0.0, center - half), min(1.0, center + half)],
        "confidence": confidence,
        "method": "wilson_score",
    }


def continuous_statistics(values: Sequence[float], confidence: float = 0.95) -> dict[str, object]:
    """Student-t interval for independent trial means; n<2 has no interval."""

    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not np.all(np.isfinite(array)) or not 0 < confidence < 1:
        raise ValueError("statistics require finite values and a valid confidence level")
    if not len(array):
        return {"n": 0, "mean": None, "sample_std": None, "mean_interval": None}
    mean = float(np.mean(array))
    standard_deviation = float(np.std(array, ddof=1)) if len(array) > 1 else None
    interval = None
    if standard_deviation is not None:
        half = (
            float(student_t.ppf(0.5 + confidence / 2, len(array) - 1))
            * standard_deviation
            / math.sqrt(len(array))
        )
        interval = [mean - half, mean + half]
    return {
        "n": len(array),
        "mean": mean,
        "sample_std": standard_deviation,
        "mean_interval": interval,
        "confidence": confidence,
        "method": "student_t",
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
    }


def paired_survey_change(
    rates_cps: np.ndarray,
    *,
    seeds: Sequence[int],
    comparisons: int = 1,
    confidence: float = 0.95,
    weights: Sequence[float] | None = None,
) -> dict[str, object]:
    """Estimate change from paired transport solves, before sampling detector counts.

    Rates have axes (independent stream, before/after, site). Keep the
    sites in the same order and average within a stream. For several planned
    contrasts or looks, supply their total number for Bonferroni adjustment.
    This estimates transport noise only. It cannot detect shared model error.
    """
    rates = np.asarray(rates_cps, dtype=float)
    if (
        rates.ndim != 3 or rates.shape[:2] != (len(seeds), 2) or not rates.shape[-1]
        or not len(seeds) or len(set(seeds)) != len(seeds)
        or not np.isfinite(rates).all() or (rates < 0).any()
    ):
        raise ValueError("expected finite nonnegative rates for each distinct seed and site")
    if type(comparisons) is not int or comparisons < 1 or not 0 < confidence < 1:
        raise ValueError("invalid comparison count or confidence level")
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        if (
            w.shape != (rates.shape[2],) or not np.isfinite(w).all()
            or (w < 0).any() or not w.sum() > 0
        ):
            raise ValueError("survey weights must be nonnegative with a positive sum")
    changes = np.average(rates[:, 1] - rates[:, 0], axis=1, weights=weights)
    summary = continuous_statistics(changes, 1 - (1 - confidence) / comparisons)
    bounds = summary["mean_interval"]
    direction = "unresolved"
    if bounds is not None and summary["sample_std"]:
        if bounds[0] > 0:
            direction = "increase"
        elif bounds[1] < 0:
            direction = "decrease"
    return {**summary, "direction": direction, "comparisons": comparisons}


def _runtime_key(identity: Mapping[str, object]) -> str:
    """Compare recorded runtime settings, ignoring legacy content hashes."""
    return json.dumps(
        {key: value for key, value in identity.items() if not key.endswith("sha256")},
        sort_keys=True,
        allow_nan=False,
    )


def summarize_campaign(
    plan: Sequence[AttemptSpec],
    results: Sequence[AttemptResult],
    *,
    require_complete: bool = True,
) -> dict[str, object]:
    """Keep failures and missing attempts visible in every planned comparison."""

    planned = {item.attempt_id: item for item in plan}
    if not plan or len(planned) != len(plan):
        raise ValueError("campaign plan must contain unique attempts")
    combinations = {(item.scenario_id, item.policy_id, item.seed) for item in plan}
    if len(combinations) != len(plan):
        raise ValueError("a scenario/policy/seed combination cannot be repeated")
    actual = {result.spec.attempt_id: result for result in results}
    if len(actual) != len(results):
        raise ValueError("duplicate campaign result")
    for identifier, result in actual.items():
        if planned.get(identifier) != result.spec:
            raise ValueError(f"result does not match its predeclared attempt: {identifier}")
    missing = sorted(set(planned).difference(actual))
    if require_complete and missing:
        raise ValueError("campaign contains missing attempts: " + ", ".join(missing))
    groups = []
    for scenario, policy in sorted({(item.scenario_id, item.policy_id) for item in plan}):
        group_plan = [
            item for item in plan if (item.scenario_id, item.policy_id) == (scenario, policy)
        ]
        if len({item.evidence_class for item in group_plan}) != 1:
            raise ValueError("different evidence classes cannot be pooled")
        group_results = [
            actual[item.attempt_id] for item in group_plan if item.attempt_id in actual
        ]
        runtime_digests = {
            _runtime_key(result.runtime_identity)
            for result in group_results
            if result.runtime_identity
        }
        if len(runtime_digests) > 1:
            raise ValueError("different execution runtimes cannot be pooled")
        counts = Counter(result.status.value for result in group_results)
        counts["missing"] = len(group_plan) - len(group_results)
        successful = counts[AttemptStatus.SUCCESS.value]
        scientific_count = successful + counts[AttemptStatus.OPERATION_FAILURE.value]
        valid_metrics = [
            result
            for result in group_results
            if result.status is not AttemptStatus.INVALID_EVIDENCE
        ]
        metrics = {
            name: {
                **continuous_statistics(
                    [
                        float(result.metrics[name])
                        for result in valid_metrics
                        if name in result.metrics
                    ]
                ),
                "missing_attempt_count": len(group_plan)
                - sum(name in result.metrics for result in valid_metrics),
                "contributing_outcomes": dict(
                    Counter(
                        result.status.value for result in valid_metrics if name in result.metrics
                    )
                ),
            }
            for name in sorted({name for result in group_results for name in result.metrics})
        }
        groups.append(
            {
                "scenario_id": scenario,
                "policy_id": policy,
                "evidence_class": group_plan[0].evidence_class.value,
                "planned_attempt_count": len(group_plan),
                "recorded_attempt_count": len(group_results),
                "outcomes": {
                    name: counts[name]
                    for name in [*(status.value for status in AttemptStatus), "missing"]
                },
                "success_fraction_all_planned": binomial_interval(successful, len(group_plan)),
                "success_fraction_executed_scientific": binomial_interval(
                    successful, scientific_count
                ),
                "metrics": metrics,
            }
        )
    return {
        "schema_version": 1,
        "complete": not missing,
        "missing_attempt_ids": missing,
        "groups": groups,
    }


class CampaignRecorder:
    """Persist the plan before execution and each outcome immediately afterward."""

    def __init__(
        self, directory: Path, plan: Sequence[AttemptSpec], *, metadata: Mapping[str, object]
    ) -> None:
        summarize_campaign(plan, (), require_complete=False)
        self.path = Path(directory)
        self.path.mkdir(parents=True, exist_ok=False)
        (self.path / "attempts").mkdir()
        self.plan = tuple(plan)
        self.results: list[AttemptResult] = []
        self._atomic_json = ExperimentArtifactBundle._atomic_json
        self._atomic_json(
            self.path / "plan.json",
            {
                "schema_version": 1,
                "attempts": [asdict(item) for item in plan],
                "metadata": dict(metadata),
            },
        )

    def record(self, result: AttemptResult) -> None:
        proposed = [*self.results, result]
        summarize_campaign(self.plan, proposed, require_complete=False)
        for path in result.artifact_paths:
            if not Path(path).is_file():
                raise FileNotFoundError(path)
        self._atomic_json(
            self.path / "attempts" / f"{result.spec.attempt_id}.json",
            asdict(result),
        )
        self.results.append(result)

    def finalize(self) -> Path:
        # Statistics come from the retained records, not mutable in-memory maps.
        records = []
        for item in self.plan:
            path = self.path / "attempts" / f"{item.attempt_id}.json"
            if not path.exists():
                continue
            payload = json.loads(path.read_text())
            records.append(
                AttemptResult(
                    spec=AttemptSpec(**payload["spec"]),
                    status=AttemptStatus(payload["status"]),
                    metrics=payload["metrics"],
                    runtime_identity=payload["runtime_identity"],
                    artifact_paths=tuple(payload["artifact_paths"]),
                    reason=payload["reason"],
                )
            )
        summary = summarize_campaign(self.plan, records)
        self.results = records
        self._atomic_json(self.path / "summary.json", summary)
        return self.path / "summary.json"
