"""Retrospective accounting of the consecutive study windows, tables 2 and 6."""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from .arrays import Float, probability, ratio_or_none, vector
from .calibration import calibration_model
from .discrimination import Confusion, OperatingCurve, Outcomes


@dataclass(frozen=True)
class Encounter:
    code: int
    day: int
    month: int
    site: str
    arm: str
    probability: float | None
    abstained: bool
    outcome: int | None
    reference_day: int | None
    latency_seconds: float | None
    acknowledged: bool | None
    under_review: bool
    vascular_indication: bool
    decision: str | None
    decision_days: float | None
    stent_days: float | None

    def __post_init__(self) -> None:
        if self.arm not in {"silent", "open", "preceding"} or self.site not in {"A", "B", "E"}:
            raise ValueError("Unexpected prospective window or site")
        if min(self.code, self.day, self.month) < 0:
            raise ValueError("Negative encounter key or time")
        if self.outcome not in {0, 1, None} or (self.reference_day is None) != (self.outcome is None):
            raise ValueError("Reference result requires an observation day")
        if self.reference_day is not None and self.reference_day < self.day:
            raise ValueError("Reference obtained before index CT")
        if self.probability is not None:
            probability([self.probability])
        if self.probability is None and self.abstained:
            raise ValueError("Variance abstention requires a successful numerical score")
        if self.decision not in {None, "venography", "ivus", "stent", "deferred"}:
            raise ValueError("Unknown management change")
        if self.arm == "silent" and self.decision is not None:
            raise ValueError("Silent flags cannot initiate a change")
        for value in (self.latency_seconds, self.decision_days, self.stent_days):
            if value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError("Intervals must be finite and nonnegative")

    def retained(self) -> bool:
        return self.probability is not None and not self.abstained

    def flagged(self, threshold: float) -> bool:
        return self.retained() and self.probability is not None and self.probability >= threshold

    def reference_known(self, as_of: int | None = None) -> bool:
        if self.reference_day is None or self.reference_day > self.day + 90:
            return False
        return as_of is None or self.reference_day <= as_of


def frequency(numerator: int, denominator: int) -> dict[str, float | int | None]:
    if numerator < 0 or denominator < numerator:
        raise ValueError("Invalid event denominator")
    return {
        "count": numerator,
        "denominator": denominator,
        "fraction": ratio_or_none(numerator, denominator),
    }


def quartiles(values: list[float]) -> dict[str, float | int] | None:
    if not values:
        return None
    a, b, c = np.quantile(vector(values, "intervals"), [0.25, 0.5, 0.75])
    return {"n": len(values), "q1": float(a), "median": float(b), "q3": float(c)}


def retrospective_counts(rows: list[Encounter], threshold: float = 0.42) -> dict[str, object]:
    if not rows or len({r.code for r in rows}) != len(rows) or len({r.arm for r in rows}) != 1:
        raise ValueError("Expected one nonempty window with distinct encounter codes")
    scored = [r for r in rows if r.probability is not None]
    retained = [r for r in scored if r.retained()]
    flags = [r for r in retained if r.flagged(threshold)]
    labelled = [r for r in rows if r.reference_known()]
    evaluable = [r for r in labelled if r.retained()]
    misses = [r for r in evaluable if r.outcome == 1 and not r.flagged(threshold)]
    false_flags = [r for r in evaluable if r.outcome == 0 and r.flagged(threshold)]
    consequential = [r for r in misses if r.stent_days is not None and r.stent_days > 14]
    changes = [r for r in flags if r.decision]
    if any(r.decision is not None and not r.flagged(threshold) for r in rows):
        raise ValueError("Flag-attributed management change without a retained flag")
    latency = [r.latency_seconds for r in scored if r.latency_seconds is not None]
    acknowledgement = [r for r in flags if r.acknowledged is not None]
    procedures = Counter(r.decision for r in changes)
    return {
        "screened": len(rows),
        "scored": frequency(len(scored), len(rows)),
        "segmentation_failures": frequency(len(rows) - len(scored), len(rows)),
        "variance_abstention": frequency(len(scored) - len(retained), len(scored)),
        "retained": frequency(len(retained), len(rows)),
        "references": frequency(len(labelled), len(rows)),
        "retained_with_reference": frequency(len(evaluable), len(labelled)),
        "flags_per_screened": frequency(len(flags), len(rows)),
        "flags_under_review": frequency(sum(r.under_review for r in flags), len(flags)),
        "flags_nonvascular": frequency(sum(not r.vascular_indication for r in flags), len(flags)),
        "acknowledgement_known": frequency(len(acknowledgement), len(flags)),
        "acknowledged_in_time": frequency(
            sum(r.acknowledged is True for r in acknowledgement), len(acknowledgement)
        ),
        "misses_per_reference": frequency(len(misses), len(labelled)),
        "misses_among_retained_positives": frequency(
            len(misses), sum(r.outcome == 1 for r in evaluable)
        ),
        "false_flags": len(false_flags),
        "consequential_misses": frequency(len(consequential), len(misses)),
        "management_changed_per_flag": frequency(len(changes), len(flags)),
        "management_changed_per_screened": frequency(len(changes), len(rows)),
        "procedures": dict(procedures),
        "additional_venograms_per_100": 100 * procedures["venography"] / len(rows),
        "latency_seconds": quartiles(latency),
        "within_five_minutes": frequency(sum(t <= 300 for t in latency), len(latency)),
        "decision_days": quartiles([r.decision_days for r in rows if r.decision_days is not None]),
        "stent_days": quartiles([r.stent_days for r in rows if r.stent_days is not None]),
    }


def total_variation_histogram(reference: Float, recent: Float, edges: Float) -> float:
    a, b = probability(reference), probability(recent)
    bins = vector(edges, "reference histogram edges")
    if len(bins) < 3 or bins[0] != 0 or bins[-1] != 1 or np.any(np.diff(bins) <= 0):
        raise ValueError("Fixed histogram must cover the unit interval")
    ref = np.histogram(a, bins=bins)[0] / len(a)
    current = np.histogram(b, bins=bins)[0] / len(b)
    return float(0.5 * np.abs(ref - current).sum())


def completed_observations(rows: list[Encounter], as_of: int | None) -> Outcomes | None:
    eligible = [r for r in rows if r.retained() and r.reference_known(as_of)]
    if not eligible:
        return None
    return Outcomes.from_arrays(
        np.asarray([r.outcome for r in eligible], dtype=int),
        np.asarray([r.probability for r in eligible], dtype=float),
    )


def monthly_review(
    rows: list[Encounter], reference: Float, bins: Float, threshold: float = 0.42
) -> list[dict[str, object]]:
    groups: dict[int, list[Encounter]] = defaultdict(list)
    for row in rows:
        groups[row.month].append(row)
    reviews: list[dict[str, object]] = []
    for month, series in sorted(groups.items()):
        last_day = max(r.day for r in series)
        outcomes = completed_observations(series, last_day)
        auc = None
        if outcomes is not None and np.unique(outcomes.truth).size == 2:
            auc = OperatingCurve.calculate(outcomes).auc()
        p = np.array([r.probability for r in series if r.probability is not None], dtype=float)
        variation = total_variation_histogram(reference, p, bins) if len(p) else None
        burden = sum(r.flagged(threshold) for r in series) / len(series)
        reviews.append(
            {
                "month": month,
                "screened": len(series),
                "observed_by_last_study": 0 if outcomes is None else len(outcomes.truth),
                "auroc": auc,
                "flag_fraction": burden,
                "above_burden_ceiling": burden > 0.30,
                "total_variation": variation,
                "above_drift_budget": None if variation is None else variation > 0.030,
            }
        )
    return reviews


def fortnight_review(
    rows: list[Encounter], end_day: int, threshold: float = 0.42
) -> dict[str, object]:
    recent = [r for r in rows if end_day - 13 <= r.day <= end_day]
    observed = completed_observations(recent, end_day)
    result: dict[str, object] = {
        "screened": len(recent),
        "labels_available": 0,
        "sensitivity": None,
        "calibration_slope": None,
    }
    if observed is None:
        return result
    result["labels_available"] = len(observed.truth)
    sensitivity = Confusion.threshold(observed, threshold).rates()["sensitivity"]
    result["sensitivity"] = sensitivity
    result["sensitivity_below_floor"] = None if sensitivity is None else sensitivity < 0.80
    try:
        slope = float(calibration_model(observed).coefficients[1])
    except ValueError:
        return result
    result.update(calibration_slope=slope, slope_outside_band=not 0.75 <= slope <= 1.25)
    return result


def recent_recalibration(rows: list[Encounter], as_of_day: int, count: int) -> tuple[float, float]:
    if count < 200:
        raise ValueError("At least 200 completed references required")
    eligible = sorted(
        (r for r in rows if r.retained() and r.reference_known(as_of_day)),
        key=lambda r: (r.day, r.code),
    )
    if len(eligible) < count:
        raise ValueError("Insufficient completed references at the audit date")
    result = completed_observations(eligible[-count:], as_of_day)
    if result is None:
        raise ValueError("No complete cases for recalibration")
    a, b = calibration_model(result).coefficients
    return float(a), float(b)
