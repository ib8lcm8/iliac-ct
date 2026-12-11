"""Multiple-imputation sensitivity analysis for incomplete numeric covariates, section 4.2."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import t

from .arrays import Float, Int, finite, integers


@dataclass(frozen=True)
class MissingPattern:
    column: int
    observed: int
    missing: int
    fraction: float


def patterns(matrix: Float) -> list[MissingPattern]:
    if matrix.ndim != 2 or min(matrix.shape) < 1 or np.isinf(matrix).any():
        raise ValueError("Missing covariates must use NaN in a nonempty table")
    rows = []
    for index, column in enumerate(matrix.T):
        known = int(np.isfinite(column).sum())
        rows.append(MissingPattern(index, known, len(column) - known, 1 - known / len(column)))
    return rows


@dataclass(frozen=True)
class ImputationDesign:
    datasets: int = 20
    sweeps: int = 10
    neighbours: int = 5
    ridge: float = 1e-5

    def validate(self) -> None:
        if min(self.sweeps, self.neighbours) < 1 or self.datasets < 2 or self.ridge <= 0:
            raise ValueError("Invalid chained-equations design")


def matching_draw(
    design: Float,
    observed: Float,
    observed_rows: np.ndarray,
    rng: np.random.Generator,
    neighbours: int,
    ridge: float,
) -> Float:
    train = design[observed_rows]
    validating = design[~observed_rows]
    if not len(train) or len(train) != len(observed):
        raise ValueError("A matching model requires observed training responses")
    regularisation = np.eye(train.shape[1]) * ridge
    precision = train.T @ train + regularisation
    lower = np.linalg.cholesky(precision)
    beta = np.linalg.solve(precision, train.T @ observed)
    residual = observed - train @ beta
    df = max(1, len(observed) - np.linalg.matrix_rank(train))
    scale = np.sqrt((float(residual @ residual) + ridge) / rng.chisquare(df))
    random_beta = beta + scale * np.linalg.solve(lower.T, rng.normal(size=len(beta)))
    fitted = train @ beta
    targets = validating @ random_beta
    count = min(len(fitted), neighbours)
    replacement = []
    for target in targets:
        distance = np.abs(fitted - target)
        shuffled = rng.permutation(len(distance))
        nearest = shuffled[np.argsort(distance[shuffled], kind="stable")[:count]]
        replacement.append(observed[rng.choice(nearest)])
    return np.asarray(replacement)


def complete_covariates(matrix: Float, design: ImputationDesign, seed: int) -> list[Float]:
    summary = patterns(matrix)
    design.validate()
    if any(row.observed == 0 for row in summary):
        raise ValueError("A completely missing covariate requires external information")
    rng = np.random.default_rng(seed)
    missing = np.isnan(matrix)
    active = [r.column for r in summary if r.missing]
    completed = []
    for _ in range(design.datasets):
        filled = matrix.copy()
        for column in active:
            absent = missing[:, column]
            filled[absent, column] = rng.choice(matrix[~absent, column], absent.sum())
        for _ in range(design.sweeps):
            for column in rng.permutation(active):
                absent = missing[:, column]
                predictors = np.delete(filled, column, axis=1)
                centre = predictors.mean(0)
                scale = predictors.std(0)
                scale[scale == 0] = 1
                predictors = np.column_stack((np.ones(len(filled)), (predictors - centre) / scale))
                filled[absent, column] = matching_draw(
                    predictors, matrix[~absent, column], ~absent, rng, design.neighbours, design.ridge
                )
        completed.append(filled)
    return completed


@dataclass(frozen=True)
class PooledEstimate:
    mean: float
    within_variance: float
    between_variance: float
    total_variance: float
    degrees_of_freedom: float
    low: float
    high: float


def pool_estimates(estimates: Float, variances: Float, confidence: float = 0.95) -> PooledEstimate:
    values = finite(estimates, "imputed estimates")
    within = finite(variances, "within-dataset variances")
    if values.ndim != 1 or within.shape != values.shape or len(values) < 2 or np.any(within < 0):
        raise ValueError("Each completed dataset requires an estimate and its variance")
    if not 0 < confidence < 1:
        raise ValueError("Invalid confidence level")
    m = len(values)
    centre = float(values.mean())
    w = float(within.mean())
    b = float(values.var(ddof=1))
    increment = (1 + 1 / m) * b
    total = w + increment
    df = float((m - 1) * (1 + w / increment) ** 2) if increment else float("inf")
    half = float(t.ppf((1 + confidence) / 2, df) * np.sqrt(total))
    return PooledEstimate(centre, w, b, total, df, centre - half, centre + half)


def nested_label_subsets(labels: Int, fractions: Float, seed: int) -> list[Int]:
    y = integers(labels, "development outcomes")
    levels = finite(fractions, "labelled fractions")
    if (
        levels.ndim != 1
        or not len(levels)
        or np.any(np.diff(levels) <= 0)
        or np.any((levels <= 0) | (levels > 1))
    ):
        raise ValueError("Learning-curve fractions must increase to at most one")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Stratified learning curves require binary outcomes")
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(np.flatnonzero(y == category)) for category in (0, 1)]
    subsets = []
    for fraction in levels:
        selected = np.concatenate([g[: max(1, round(len(g) * fraction))] for g in groups])
        subsets.append(np.sort(selected))
    return subsets
