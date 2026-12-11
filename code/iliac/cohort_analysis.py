"""Reference-standard complete cases and prespecified retrospective comparisons."""

from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np

from .arrays import Float, Int, equally_long, integers, probability
from .calibration import calibration_in_large, calibration_model, reliability
from .cohorts import Study, index_studies
from .discrimination import (
    Confusion,
    OperatingCurve,
    Outcomes,
    clinical_yield,
    decision_curve,
    reclassification,
)
from .resampling import SiteEstimate, clustered_intervals, paired_delong, random_effects


class MissingReference(ValueError):
    """No reference outcome was observed in the selected studies."""


@dataclass(frozen=True)
class Evaluated:
    rows: list[Study]
    probabilities: Float

    def __post_init__(self) -> None:
        p = probability(self.probabilities)
        equally_long(p, self.rows)
        if len({r.study for r in self.rows}) != len(self.rows):
            raise ValueError("Repeated study in evaluation table")
        if len({r.arm for r in self.rows}) != 1:
            raise ValueError("Summarise each evaluation arm separately")

    def labelled(
        self, window: int = 90, route: str = "either", repeats: bool = False
    ) -> tuple[Outcomes, Int]:
        rows = index_studies(self.rows, allow_repeats=repeats)
        scores = {r.study: p for r, p in zip(self.rows, self.probabilities, strict=True)}
        truth, predictions, subjects = [], [], []
        for row in rows:
            outcome = row.reference.outcome(window, route)
            if outcome is not None:
                truth.append(outcome)
                predictions.append(scores[row.study])
                subjects.append(row.subject)
        if not truth:
            raise MissingReference("No completed reference standards")
        return Outcomes.from_arrays(np.array(truth), np.array(predictions)), np.asarray(subjects)

    def by_site(self) -> dict[str, "Evaluated"]:
        groups: dict[str, list[int]] = defaultdict(list)
        for i, row in enumerate(self.rows):
            groups[row.site].append(i)
        return {
            site: Evaluated([self.rows[i] for i in indexes], self.probabilities[indexes])
            for site, indexes in groups.items()
        }


def interval_statistics(outcomes: Outcomes, threshold: float) -> dict[str, float]:
    curve = OperatingCurve.calculate(outcomes)
    matrix = Confusion.threshold(outcomes, threshold)
    return {
        "auroc": curve.auc(),
        "auprc_trapezoidal": curve.pr_area(),
        "sensitivity": matrix.tp / (matrix.tp + matrix.fn),
        "specificity": matrix.tn / (matrix.tn + matrix.fp),
    }


def assess(table: Evaluated, threshold: float, repeats: int, seed: int) -> dict[str, object]:
    outcomes, ids = table.labelled()
    uncertainty = clustered_intervals(
        outcomes, ids, lambda sample: interval_statistics(sample, threshold), repeats, seed
    )
    calibration: dict[str, object] | None
    try:
        fitted = calibration_model(outcomes)
        calibration = {
            "intercept": float(fitted.coefficients[0]),
            "slope": float(fitted.coefficients[1]),
            "slope_ci": fitted.interval(1),
            "intercept_ci": fitted.interval(0),
            "intercept_fixed_slope": float(calibration_in_large(outcomes).coefficients[0]),
        }
    except ValueError:
        calibration = None
    return {
        "arm": table.rows[0].arm,
        "supplied_scores": len(table.rows),
        "reference_complete": len(outcomes.truth),
        "threshold": threshold,
        "estimates": clinical_yield(outcomes, threshold),
        "stratified_patient_intervals": {k: asdict(v) for k, v in uncertainty.items()},
        "calibration": calibration,
        "reliability": [asdict(row) for row in reliability(outcomes, 10)],
        "decision_curve": decision_curve(outcomes, np.linspace(0.10, 0.60, 51)),
    }


def reference_sensitivity(table: Evaluated) -> list[dict[str, object]]:
    designs = (
        (90, "either", False),
        (30, "either", False),
        (90, "pressure", False),
        (90, "ivus", False),
        (90, "either", True),
    )
    result = []
    for window, route, repeats in designs:
        row: dict[str, object] = {
            "days": window,
            "measurement": route,
            "allow_repeat_after_12_months": repeats,
        }
        try:
            outcomes, subjects = table.labelled(window, route, repeats)
            row.update(
                studies=len(subjects),
                distinct_patients=len(np.unique(subjects)),
                events=int(outcomes.truth.sum()),
                auroc=(
                    OperatingCurve.calculate(outcomes).auc()
                    if len(np.unique(outcomes.truth)) == 2
                    else None
                ),
            )
        except MissingReference:
            row.update(studies=0, distinct_patients=0, events=0, auroc=None)
        result.append(row)
    return result


def site_heterogeneity(table: Evaluated) -> dict[str, object]:
    estimates = []
    results: dict[str, object] = {}
    for site, group in table.by_site().items():
        try:
            outcomes, _ = group.labelled()
            est = SiteEstimate.from_outcomes(outcomes)
            results[site] = asdict(est)
            estimates.append(est)
        except ValueError:
            results[site] = None
    pooled: dict[str, object] | None = None
    if len(estimates) == len(results):
        try:
            pooled = asdict(random_effects(estimates))
        except ValueError:
            pooled = None
    return {"sites": results, "random_effects": pooled}


def compare_strategies(first: Evaluated, second: Evaluated, threshold: float) -> dict[str, object]:
    if {r.study: r for r in first.rows} != {r.study: r for r in second.rows}:
        raise ValueError("Paired strategies must share the same studies and references")
    left, subjects = first.labelled()
    right, other_subjects = second.labelled()
    if not np.array_equal(subjects, other_subjects) or not np.array_equal(left.truth, right.truth):
        raise ValueError("Paired reference ordering differs")
    return {
        "patients": len(subjects),
        "delta_auroc": asdict(paired_delong(left, right.score)),
        "reclassification": reclassification(left, right.score, threshold),
    }


@dataclass(frozen=True)
class PatientFactors:
    sex: str
    age: float
    side: str
    previous_dvt: bool
    prior_ablation: bool
    ceap: int
    vendor: str
    reconstruction: str

    def strata(self, age_boundary: float) -> dict[str, str]:
        if (
            self.side not in {"left", "right"}
            or self.ceap not in range(2, 7)
            or not np.isfinite(self.age)
        ):
            raise ValueError("Invalid anatomical or demographic stratum")
        return {
            "sex": self.sex,
            "age": "below_cut" if self.age < age_boundary else "at_or_above_cut",
            "side": self.side,
            "previous_dvt": str(self.previous_dvt),
            "prior_ablation": str(self.prior_ablation),
            "ceap": "C2-C3" if self.ceap < 4 else "C4-C6",
            "vendor": self.vendor,
            "reconstruction": self.reconstruction,
        }


def subgroup_discrimination(
    table: Evaluated, factors: dict[int, PatientFactors], age_boundary: float = 60.0
) -> list[dict[str, object]]:
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(table.rows):
        if row.study not in factors:
            raise ValueError("Missing study-level subgroup factors")
        for name, value in factors[row.study].strata(age_boundary).items():
            groups[name, value].append(index)
    result = []
    for (name, value), indexes in sorted(groups.items()):
        subset = Evaluated([table.rows[i] for i in indexes], table.probabilities[indexes])
        summary: dict[str, object] = {"factor": name, "level": value}
        try:
            observed, _ = subset.labelled()
            summary.update(
                n=len(observed.truth),
                events=int(observed.truth.sum()),
                auroc=(
                    OperatingCurve.calculate(observed).auc()
                    if len(np.unique(observed.truth)) == 2
                    else None
                ),
            )
        except MissingReference:
            summary.update(n=0, events=0, auroc=None)
        result.append(summary)
    return result


def summarise_baseline(
    rows: list[Study], continuous: dict[str, Float], categorical: dict[str, Int]
) -> dict[str, object]:
    result: dict[str, object] = {"studies": len(rows), "subjects": len({r.subject for r in rows})}
    for name, values in continuous.items():
        observed = np.asarray(values)
        equally_long(observed, rows)
        valid = observed[np.isfinite(observed)]
        result[name] = {
            "observed": len(valid),
            "median_iqr": np.quantile(valid, [0.5, 0.25, 0.75]).tolist() if len(valid) else None,
        }
    for name, flags in categorical.items():
        categories = integers(flags, name)
        equally_long(rows, categories)
        if np.any((categories < -1) | (categories > 1)):
            raise ValueError("Binary characteristics use a negative one for unknown")
        known = categories[categories >= 0]
        result[name] = {
            "observed": len(known),
            "count": int(known.sum()),
            "fraction": float(known.mean()) if len(known) else None,
        }
    return result
