"""Paired multi-reader multi-case analysis with reader-cluster uncertainty, section 4.14."""

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .arrays import Float, finite, ratio_or_none
from .discrimination import Confusion, OperatingCurve, Outcomes

ARMS = ("unassisted", "score", "score_and_path")


@dataclass(frozen=True)
class Reading:
    case: int
    reader: int
    arm: str
    period: int
    day: int
    reference: int
    decision: int
    confidence: float
    seconds: float

    def __post_init__(self) -> None:
        if self.arm not in ARMS or self.period not in (1, 2, 3):
            raise ValueError("Unknown reading condition")
        if self.reference not in (0, 1) or self.decision not in (0, 1):
            raise ValueError("Reader decisions and reference must be binary")
        finite([self.confidence, self.seconds], "reader measurements")
        if self.seconds < 0 or min(self.case, self.reader, self.day) < 0:
            raise ValueError("Invalid reading time or allocation key")


def validate_crossover(readings: list[Reading]) -> None:
    truths: dict[int, int] = {}
    period_arm: dict[tuple[int, int], str] = {}
    blocks: dict[tuple[int, int], list[Reading]] = defaultdict(list)
    for row in readings:
        if truths.setdefault(row.case, row.reference) != row.reference:
            raise ValueError("Reference label changes across readings")
        key = (row.reader, row.period)
        if period_arm.setdefault(key, row.arm) != row.arm:
            raise ValueError("Multiple conditions within a reader period")
        blocks[key].append(row)
    if not blocks:
        raise ValueError("Empty reader study")
    for reader in {x.reader for x in readings}:
        periods = [blocks[reader, period] for period in (1, 2, 3)]
        if any(not group for group in periods):
            raise ValueError("Missing crossover period")
        if {g[0].arm for g in periods} != set(ARMS):
            raise ValueError("Reader does not cross all conditions")
        for group in periods:
            cases = {r.case for r in group}
            if cases != set(truths) or len(cases) != len(group):
                raise ValueError("Unpaired or duplicate reader-case observation")
        for before, after in zip(periods[:-1], periods[1:], strict=True):
            if min(r.day for r in after) - max(r.day for r in before) < 28:
                raise ValueError("Reader washout shorter than four weeks")


def per_reader(readings: list[Reading]) -> dict[tuple[int, str], dict[str, float]]:
    validate_crossover(readings)
    groups: dict[tuple[int, str], list[Reading]] = defaultdict(list)
    for row in readings:
        groups[row.reader, row.arm].append(row)
    scores = {}
    for key, batch in groups.items():
        y = np.asarray([r.reference for r in batch])
        d = np.asarray([r.decision for r in batch])
        confidence = np.asarray([r.confidence for r in batch])
        confusion = Confusion.from_decisions(y, d)
        curve = OperatingCurve.calculate(Outcomes.from_arrays(y, confidence))
        scores[key] = {
            "auroc": curve.auc(),
            "sensitivity": confusion.tp / (confusion.tp + confusion.fn),
            "specificity": confusion.tn / (confusion.tn + confusion.fp),
            "seconds": float(np.mean([r.seconds for r in batch])),
        }
    return scores


def multireader_kappa(readings: list[Reading], arm: str) -> float | None:
    per_case: dict[int, dict[int, int]] = defaultdict(dict)
    for row in readings:
        if row.arm == arm:
            if row.reader in per_case[row.case]:
                raise ValueError("Duplicate reader decision")
            per_case[row.case][row.reader] = row.decision
    if not per_case:
        raise ValueError("No ratings for this condition")
    shared = set(next(iter(per_case.values())))
    if len(shared) < 2 or any(set(group) != shared for group in per_case.values()):
        raise ValueError("Agreement requires the same readers on every case")
    ones = np.asarray([sum(group.values()) for group in per_case.values()])
    n = len(shared)
    zeros = n - ones
    observed = np.mean((ones * (ones - 1) + zeros * (zeros - 1)) / (n * (n - 1)))
    p = ones.mean() / n
    chance = p**2 + (1 - p) ** 2
    return ratio_or_none(observed - chance, 1 - chance)


def reader_contrast(
    measures: dict[tuple[int, str], dict[str, float]],
    first: str,
    second: str,
    metric: str,
    repeats: int,
    seed: int,
) -> tuple[float, float, float]:
    readers = sorted({r for r, _ in measures})
    if len(readers) < 2 or repeats < 2 or first == second:
        raise ValueError("Paired reader comparison requires distinct conditions and multiple readers")
    difference = np.asarray(
        [measures[i, second][metric] - measures[i, first][metric] for i in readers]
    )
    rng = np.random.default_rng(seed)
    samples = rng.choice(difference, size=(repeats, len(readers)), replace=True).mean(1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(difference.mean()), float(low), float(high)


@dataclass(frozen=True)
class CrossedFit:
    condition_effects: Float
    covariance: Float
    reader_variance: float
    case_variance: float
    residual_variance: float
    log_likelihood: float


def crossed_read_times(readings: list[Reading]) -> CrossedFit:
    validate_crossover(readings)
    _, readers = np.unique([r.reader for r in readings], return_inverse=True)
    _, cases = np.unique([r.case for r in readings], return_inverse=True)
    x = np.asarray([[1, int(r.arm == ARMS[1]), int(r.arm == ARMS[2])] for r in readings], dtype=float)
    y = np.asarray([r.seconds for r in readings])
    if len(np.unique(readers)) < 2 or len(np.unique(cases)) < 2 or np.var(y) == 0:
        raise ValueError("Crossed model requires variability across independent clusters")
    z = np.column_stack((np.eye(readers.max() + 1)[readers], np.eye(cases.max() + 1)[cases]))
    cross = z.T @ z
    sufficient = np.column_stack((x, y))
    zz = z.T @ sufficient
    raw = sufficient.T @ sufficient

    def profile(log_variance: Float) -> tuple[float, Float, Float]:
        reader, case, residual = np.exp(log_variance)
        inverse = np.r_[np.full(readers.max() + 1, 1 / reader), np.full(cases.max() + 1, 1 / case)]
        small = np.diag(inverse) + cross / residual
        corrected = raw / residual - zz.T @ np.linalg.solve(small, zz) / residual**2
        info = corrected[:-1, :-1]
        beta = np.linalg.solve(info, corrected[:-1, -1])
        rss = corrected[-1, -1] - beta @ corrected[:-1, -1]
        logdet = len(y) * np.log(residual) - np.log(inverse).sum() + np.linalg.slogdet(small)[1]
        loss = 0.5 * (logdet + rss + len(y) * np.log(2 * np.pi))
        return float(loss), beta, np.linalg.inv(info)

    scale = max(1e-5, float(np.var(y)))

    def restricted_objective(v: Float) -> float:
        return profile(v)[0]

    result = minimize(
        restricted_objective,
        np.full(3, math.log(scale / 3), dtype=np.float64),
        method="L-BFGS-B",
        jac="2-point",
        bounds=[(math.log(scale) - 16, math.log(scale) + 8)] * 3,
    )
    if not result.success:
        raise ValueError("Crossed random-intercept fit did not converge")
    loss, beta, covariance = profile(result.x)
    a, b, e = np.exp(result.x)
    return CrossedFit(beta, covariance, float(a), float(b), float(e), -loss)
