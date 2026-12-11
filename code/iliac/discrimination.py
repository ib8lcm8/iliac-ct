"""Empirical operating curves and fixed-threshold summaries, table 2."""

from dataclasses import dataclass

import numpy as np

from .arrays import (
    Float,
    Int,
    binary,
    equally_long,
    finite,
    probability,
    ratio_or_none,
    vector,
)


@dataclass(frozen=True)
class Outcomes:
    truth: Int
    score: Float

    @classmethod
    def from_arrays(cls, truth: np.ndarray, score: np.ndarray) -> "Outcomes":
        y = binary(truth, "reference standard")
        p = vector(score, "ranking score")
        equally_long(y, p)
        return cls(y, p)

    def both_classes(self) -> None:
        if np.unique(self.truth).size != 2:
            raise ValueError("A discrimination estimate requires events and nonevents")

    def subset(self, ids: np.ndarray) -> "Outcomes":
        return Outcomes.from_arrays(self.truth[ids], self.score[ids])

    @property
    def prevalence(self) -> float:
        return float(self.truth.mean())


@dataclass(frozen=True)
class OperatingCurve:
    threshold: Float
    true_positive: Int
    false_positive: Int
    events: int
    controls: int

    @classmethod
    def calculate(cls, outcomes: Outcomes) -> "OperatingCurve":
        outcomes.both_classes()
        order = np.argsort(-outcomes.score, kind="stable")
        ordered = outcomes.score[order]
        ends = np.r_[np.flatnonzero(np.diff(ordered)), len(order) - 1]
        cumulative = np.cumsum(outcomes.truth[order])
        positive = cumulative[ends]
        negative = ends + 1 - positive
        return cls(
            np.r_[np.inf, ordered[ends]],
            np.r_[0, positive],
            np.r_[0, negative],
            int(positive[-1]),
            int(negative[-1]),
        )

    @property
    def recall(self) -> Float:
        return self.true_positive / self.events

    @property
    def false_alarm(self) -> Float:
        return self.false_positive / self.controls

    @property
    def precision(self) -> Float:
        denominator = self.true_positive + self.false_positive
        result = np.ones(len(denominator))
        np.divide(self.true_positive, denominator, out=result, where=denominator > 0)
        return result

    def auc(self) -> float:
        return float(np.trapezoid(self.recall, self.false_alarm))

    def pr_area(self) -> float:
        return float(np.trapezoid(self.precision, self.recall))

    def average_precision(self) -> float:
        return float(np.diff(self.recall) @ self.precision[1:])

    def partial_auc(self, max_false_alarm: float) -> float:
        if not 0 < max_false_alarm <= 1:
            raise ValueError("Invalid upper false-positive rate")
        x = self.false_alarm
        y = self.recall
        keep = x <= max_false_alarm
        clipped_x = np.r_[x[keep], max_false_alarm]
        clipped_y = np.r_[y[keep], np.interp(max_false_alarm, x, y)]
        return float(np.trapezoid(clipped_y, clipped_x))


@dataclass(frozen=True)
class Confusion:
    tp: int
    tn: int
    fp: int
    fn: int

    @classmethod
    def from_decisions(cls, truth: np.ndarray, decisions: np.ndarray) -> "Confusion":
        y = binary(truth, "reference standard")
        d = binary(decisions, "decisions")
        equally_long(y, d)
        return cls(
            int(np.sum((d == 1) & (y == 1))),
            int(np.sum((d == 0) & (y == 0))),
            int(np.sum((d == 1) & (y == 0))),
            int(np.sum((d == 0) & (y == 1))),
        )

    @classmethod
    def threshold(cls, outcomes: Outcomes, threshold: float) -> "Confusion":
        if not np.isfinite(threshold):
            raise ValueError("Invalid decision threshold")
        return cls.from_decisions(outcomes.truth, outcomes.score >= threshold)

    @property
    def n(self) -> int:
        return self.tp + self.tn + self.fp + self.fn

    def rates(self) -> dict[str, float | None]:
        return {
            "sensitivity": ratio_or_none(self.tp, self.tp + self.fn),
            "specificity": ratio_or_none(self.tn, self.tn + self.fp),
            "ppv": ratio_or_none(self.tp, self.tp + self.fp),
            "npv": ratio_or_none(self.tn, self.tn + self.fn),
            "flag_fraction": ratio_or_none(self.tp + self.fp, self.n),
            "misses_per_screened": ratio_or_none(self.fn, self.n),
        }

    def net_benefit(self, threshold_probability: float) -> float:
        if not 0 < threshold_probability < 1 or not self.n:
            raise ValueError("Net benefit needs observations and an interior threshold")
        odds = threshold_probability / (1 - threshold_probability)
        return (self.tp - odds * self.fp) / self.n


def clinical_yield(outcomes: Outcomes, threshold: float) -> dict[str, float | None]:
    predicted = probability(outcomes.score)
    curve = OperatingCurve.calculate(outcomes)
    confusion = Confusion.threshold(outcomes, threshold)
    return {
        "observations": len(predicted),
        "events": int(outcomes.truth.sum()),
        "prevalence": outcomes.prevalence,
        "auroc": curve.auc(),
        "auprc_trapezoidal": curve.pr_area(),
        "average_precision": curve.average_precision(),
        "brier": float(np.mean(np.square(predicted - outcomes.truth))),
        "observed_expected": ratio_or_none(float(outcomes.truth.sum()), predicted.sum()),
        **confusion.rates(),
    }


def decision_curve(outcomes: Outcomes, thresholds: Float) -> list[dict[str, float]]:
    probability(outcomes.score)
    rows = []
    for p in vector(thresholds, "decision thresholds"):
        confusion = Confusion.threshold(outcomes, p)
        benefit = confusion.net_benefit(p)
        all_benefit = outcomes.prevalence - (1 - outcomes.prevalence) * p / (1 - p)
        rows.append(
            {
                "threshold_probability": float(p),
                "model": benefit,
                "treat_all": float(all_benefit),
                "treat_none": 0.0,
            }
        )
    return rows


def development_cutoff(outcomes: Outcomes, threshold_probability: float = 0.30) -> float:
    curve = OperatingCurve.calculate(outcomes)
    if not 0 < threshold_probability < 1:
        raise ValueError("Invalid net-benefit tradeoff")
    odds = threshold_probability / (1 - threshold_probability)
    values = curve.true_positive - odds * curve.false_positive
    if np.argmax(values) == 0:
        raise ValueError("Treat-none dominates available finite thresholds")
    return float(curve.threshold[np.argmax(values)])


def reclassification(outcomes: Outcomes, old_score: Float, threshold: float) -> dict[str, float]:
    outcomes.both_classes()
    previous = probability(old_score)
    equally_long(previous, outcomes.score)
    old = previous >= threshold
    new = probability(outcomes.score) >= threshold
    changes = new.astype(int) - old.astype(int)
    events = outcomes.truth == 1
    event_gain = float(changes[events].mean())
    control_gain = float(-changes[~events].mean())
    return {"events": event_gain, "controls": control_gain, "category_nri": event_gain + control_gain}


def ensemble(members: Float) -> tuple[Float, Float]:
    p = finite(members, "ensemble scores")
    if p.ndim != 2 or min(p.shape) == 0 or np.any((p < 0) | (p > 1)):
        raise ValueError("Expected member-by-patient probabilities")
    return p.mean(axis=0), p.var(axis=0)


def retained_by_variance(reference: Float, observed: Float) -> tuple[float, np.ndarray]:
    development = vector(reference, "development variance")
    values = vector(observed, "evaluation variance")
    if np.any(development < 0) or np.any(values < 0):
        raise ValueError("Variance must be nonnegative")
    limit = float(np.quantile(development, 0.95))
    return limit, values <= limit
