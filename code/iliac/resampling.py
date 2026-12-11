"""Patient-cluster resampling, paired AUROC and site heterogeneity, section 4.15."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit
from scipy.stats import chi2, norm, rankdata

from .arrays import Float, Int, equally_long, integers, vector
from .discrimination import Outcomes


@dataclass(frozen=True)
class IntervalEstimate:
    estimate: float
    low: float
    high: float
    replicates: int


class PatientStrata:
    def __init__(self, outcomes: Outcomes, subjects: Int) -> None:
        outcomes.both_classes()
        ids = integers(subjects, "patient clusters")
        equally_long(outcomes.truth, ids)
        self.members: list[Int] = []
        labels = []
        order = np.argsort(ids, kind="stable")
        blocks = np.split(order, np.flatnonzero(np.diff(ids[order])) + 1)
        for block in blocks:
            observed = outcomes.truth[block]
            if np.any(observed != observed[0]):
                raise ValueError("Mixed patient outcomes require an explicit index study")
            self.members.append(block)
            labels.append(observed[0])
        grouping = np.asarray(labels)
        self.strata = [np.flatnonzero(grouping == y) for y in (0, 1)]

    def draw(self, rng: np.random.Generator) -> Int:
        chosen = np.concatenate([rng.choice(s, len(s), replace=True) for s in self.strata])
        return np.concatenate([self.members[i] for i in chosen])


def clustered_intervals(
    outcomes: Outcomes,
    subjects: Int,
    statistic: Callable[[Outcomes], dict[str, float]],
    repeats: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> dict[str, IntervalEstimate]:
    if repeats < 2 or not 0 < confidence < 1:
        raise ValueError("Invalid bootstrap specification")
    clusters = PatientStrata(outcomes, subjects)
    observed = statistic(outcomes)
    sampled: dict[str, list[float]] = {name: [] for name in observed}
    rng = np.random.default_rng(seed)
    for _ in range(repeats):
        result = statistic(outcomes.subset(clusters.draw(rng)))
        for name in sampled:
            value = result[name]
            if np.isfinite(value):
                sampled[name].append(value)
    tail = (1 - confidence) / 2
    estimates = {}
    for name, values in sampled.items():
        if len(values) != repeats:
            raise ValueError(f"Undefined bootstrap statistic for {name}")
        bounds = np.quantile(values, [tail, 1 - tail])
        estimates[name] = IntervalEstimate(
            observed[name], float(bounds[0]), float(bounds[1]), len(values)
        )
    return estimates


def auc_influences(outcomes: Outcomes) -> tuple[Float, Float]:
    outcomes.both_classes()
    cases = outcomes.score[outcomes.truth == 1]
    controls = outcomes.score[outcomes.truth == 0]
    all_ranks = rankdata(np.r_[cases, controls], method="average")
    v10 = (all_ranks[: len(cases)] - rankdata(cases)) / len(controls)
    v01 = 1 - (all_ranks[len(cases) :] - rankdata(controls)) / len(cases)
    return np.asarray(v10), np.asarray(v01)


@dataclass(frozen=True)
class PairedComparison:
    difference: float
    standard_error: float
    low: float
    high: float
    p_value: float


def paired_delong(outcomes: Outcomes, comparison: Float) -> PairedComparison:
    first_positive, first_negative = auc_influences(outcomes)
    second_positive, second_negative = auc_influences(
        Outcomes.from_arrays(outcomes.truth, comparison)
    )
    event = first_positive - second_positive
    nonevent = first_negative - second_negative
    if min(len(event), len(nonevent)) < 2:
        raise ValueError("Paired variance requires at least two events and nonevents")
    difference = float(event.mean())
    se = float(np.sqrt(event.var(ddof=1) / len(event) + nonevent.var(ddof=1) / len(nonevent)))
    if se == 0:
        p_value = float(difference == 0)
    else:
        p_value = float(2 * norm.sf(abs(difference) / se))
    half = norm.ppf(0.975) * se
    return PairedComparison(difference, se, difference - half, difference + half, p_value)


@dataclass(frozen=True)
class SiteEstimate:
    auc: float
    variance: float

    @classmethod
    def from_outcomes(cls, outcomes: Outcomes) -> "SiteEstimate":
        a, b = auc_influences(outcomes)
        if min(len(a), len(b)) < 2:
            raise ValueError("Site variance requires two observations per class")
        return cls(float(a.mean()), float(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))


@dataclass(frozen=True)
class Heterogeneity:
    pooled_auc: float
    low: float
    high: float
    tau_squared: float
    i_squared_percent: float
    q: float
    p_value: float


def random_effects(sites: list[SiteEstimate]) -> Heterogeneity:
    if len(sites) < 2:
        raise ValueError("At least two independent sites are required")
    auc = vector([s.auc for s in sites], "site AUROCs")
    variance = vector([s.variance for s in sites], "site variances")
    if np.any((auc <= 0) | (auc >= 1) | (variance <= 0)):
        raise ValueError("Logit meta-analysis needs interior estimates and nonzero variance")
    theta = logit(auc)
    within = variance / (auc * (1 - auc)) ** 2
    fixed_weights = 1 / within
    fixed_mean = np.average(theta, weights=fixed_weights)
    q = float(fixed_weights @ (theta - fixed_mean) ** 2)
    df = len(auc) - 1
    scale = fixed_weights.sum() - fixed_weights @ fixed_weights / fixed_weights.sum()
    tau = max(0.0, float((q - df) / scale))
    weights = 1 / (within + tau)
    centre = np.average(theta, weights=weights)
    half = norm.ppf(0.975) / np.sqrt(weights.sum())
    i2 = 100 * max(0.0, (q - df) / q) if q else 0.0
    return Heterogeneity(
        float(expit(centre)),
        float(expit(centre - half)),
        float(expit(centre + half)),
        tau,
        i2,
        q,
        float(chi2.sf(q, df)),
    )


def nested_likelihood_ratio(reduced: float, full: float, parameter_delta: int) -> tuple[float, float]:
    if not np.isfinite([reduced, full]).all() or full < reduced - 1e-7 or parameter_delta < 1:
        raise ValueError("Models must be nested on the same observations")
    statistic = max(0.0, 2 * (full - reduced))
    return statistic, float(chi2.sf(statistic, parameter_delta))
