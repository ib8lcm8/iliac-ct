"""Calibration regressions, reliability summaries and case-mix diagnostics."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import norm

from .arrays import (
    Float,
    binary,
    equally_long,
    finite,
    probability,
    ratio_or_none,
    vector,
)
from .discrimination import Outcomes


@dataclass(frozen=True)
class LogisticFit:
    coefficients: Float
    covariance: Float
    log_likelihood: float

    def interval(self, index: int, confidence: float = 0.95) -> tuple[float, float]:
        if not 0 < confidence < 1:
            raise ValueError("Invalid confidence level")
        half = norm.ppf((1 + confidence) / 2) * np.sqrt(self.covariance[index, index])
        centre = self.coefficients[index]
        return float(centre - half), float(centre + half)

    def fitted(self, design: Float) -> Float:
        x = finite(design, "design matrix")
        return np.asarray(expit(x @ self.coefficients), dtype=np.float64)


def logistic_fit(design: Float, reference: np.ndarray, offset: Float | None = None) -> LogisticFit:
    x = finite(design, "design matrix")
    y = binary(reference, "reference standard")
    if x.ndim != 2 or x.shape[0] != len(y) or not x.shape[1]:
        raise ValueError("Invalid logistic design")
    if len(np.unique(y)) < 2 or np.linalg.matrix_rank(x) != x.shape[1]:
        raise ValueError("Logistic model is not identifiable")
    base = np.zeros(len(y)) if offset is None else vector(offset, "offset")
    equally_long(base, y)

    def objective(beta: Float) -> tuple[float, Float]:
        linear = x @ beta + base
        loss = np.logaddexp(0, linear).sum() - y @ linear
        gradient = x.T @ (expit(linear) - y)
        return float(loss), gradient

    result = minimize(
        objective,
        np.zeros(x.shape[1]),
        jac=True,
        method="BFGS",
        options={"gtol": 1e-7, "maxiter": 400},
    )
    if not result.success and np.linalg.norm(objective(result.x)[1], np.inf) > 1e-6:
        raise ValueError("Calibration fit did not converge")
    beta = result.x
    predicted = expit(x @ beta + base)
    margin = (2 * y.astype(float) - 1) * (x @ beta + base)
    if offset is None and np.min(margin) >= 0 and np.max(margin) > 0:
        raise ValueError("Separated outcomes have no finite maximum likelihood estimate")
    information = x.T @ ((predicted * (1 - predicted))[:, None] * x)
    if np.linalg.matrix_rank(information) < len(beta):
        raise ValueError("Singular logistic information")
    return LogisticFit(
        beta, np.asarray(np.linalg.inv(information), dtype=np.float64), -float(result.fun)
    )


def logits(scores: Float, epsilon: float = 1e-6) -> Float:
    p = probability(scores)
    if not 0 < epsilon < 0.5:
        raise ValueError("Invalid boundary correction")
    return np.asarray(logit(np.clip(p, epsilon, 1 - epsilon)))


def calibration_model(outcomes: Outcomes) -> LogisticFit:
    x = logits(outcomes.score)
    return logistic_fit(np.column_stack((np.ones(len(x)), x)), outcomes.truth)


def calibration_in_large(outcomes: Outcomes) -> LogisticFit:
    x = logits(outcomes.score)
    return logistic_fit(np.ones((len(x), 1)), outcomes.truth, offset=x)


@dataclass(frozen=True)
class ReliabilityBin:
    lower: float
    upper: float
    count: int
    mean_prediction: float | None
    event_fraction: float | None
    observed_expected: float | None


def reliability(outcomes: Outcomes, bins: int, equal_frequency: bool = False) -> list[ReliabilityBin]:
    p = probability(outcomes.score)
    if bins < 2:
        raise ValueError("At least two reliability bins required")
    cuts = np.linspace(0, 1, bins + 1)
    if equal_frequency:
        cuts = np.unique(np.r_[0, np.quantile(p, cuts[1:-1]), 1])
    index = np.searchsorted(cuts[1:-1], p, side="right")
    rows = []
    for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
        take = index == i
        n = int(take.sum())
        total = float(p[take].sum())
        obs = int(outcomes.truth[take].sum())
        rows.append(
            ReliabilityBin(
                float(a),
                float(b),
                n,
                ratio_or_none(total, n),
                ratio_or_none(obs, n),
                ratio_or_none(obs, total),
            )
        )
    return rows


def expected_calibration_error(bins: list[ReliabilityBin]) -> float:
    n = sum(b.count for b in bins)
    if n == 0:
        raise ValueError("No predictions")
    total = 0.0
    for b in bins:
        if b.mean_prediction is not None and b.event_fraction is not None:
            total += b.count * abs(b.event_fraction - b.mean_prediction)
    return total / n


def brier_components(bins: list[ReliabilityBin]) -> dict[str, float]:
    populated = [b for b in bins if b.count]
    n = sum(b.count for b in populated)
    if not n:
        raise ValueError("No occupied calibration bins")
    overall = sum(b.count * float(b.event_fraction or 0) for b in populated) / n
    reliability_term = 0.0
    resolution = 0.0
    for b in populated:
        observed = float(b.event_fraction or 0)
        expected = float(b.mean_prediction or 0)
        reliability_term += b.count * (observed - expected) ** 2 / n
        resolution += b.count * (observed - overall) ** 2 / n
    uncertainty = overall * (1 - overall)
    return {
        "uncertainty": uncertainty,
        "resolution": resolution,
        "reliability": reliability_term,
        "binned_brier": uncertainty - resolution + reliability_term,
    }
