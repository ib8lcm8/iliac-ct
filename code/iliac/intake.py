"""Apply the study eligibility rules and the final fifteen-month sequestration."""

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .cohorts import COLUMNS, Eligibility, Reference, Study, audit_index
from .study_dates import AccrualWindow as AccrualWindow
from .study_dates import Calendar as Calendar


@dataclass(frozen=True)
class ScreeningRow:
    study: int
    subject: int
    admission: int
    site: str
    month: int
    source: str
    eligibility: Eligibility
    reference: Reference
    grade: int | None


@dataclass(frozen=True)
class Flow:
    included: list[Study]
    screened: int
    exclusion_combinations: dict[str, int]
    conflicts_removed_from_development: int


def screen(candidates: list[ScreeningRow], calendar: Calendar) -> Flow:
    if not candidates or len({c.study for c in candidates}) != len(candidates):
        raise ValueError("Screening records need distinct study keys")
    reasons: Counter[str] = Counter()
    accepted = []
    for candidate in candidates:
        excluded = candidate.eligibility.exclusions()
        if excluded:
            reasons["+".join(excluded)] += 1
            continue
        arm = calendar.assign(candidate.source, candidate.month)
        accepted.append(
            Study(
                candidate.study,
                candidate.subject,
                candidate.admission,
                candidate.site,
                candidate.month,
                arm,
                candidate.reference,
                candidate.grade,
            )
        )
    protected = {s.subject for s in accepted if s.arm not in {"development", "additional"}}
    selected = [
        s
        for s in accepted
        if s.subject not in protected or s.arm not in {"development", "additional"}
    ]
    if selected:
        audit_index(selected)
    return Flow(selected, len(candidates), dict(reasons), len(accepted) - len(selected))


def write_eligible(path: Path, flow: Flow) -> None:
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        views = any(row.acquisition is not None for row in flow.included)
        quality = any(row.segmentation_failed for row in flow.included)
        columns = (
            COLUMNS
            + (("acquisition", "reconstruction") if views else ())
            + (("segmentation_failed",) if quality else ())
        )
        writer.writerow(columns)
        for row in flow.included:
            ref = row.reference
            writer.writerow(
                (
                    row.study,
                    row.subject,
                    row.admission,
                    row.site,
                    row.month,
                    row.arm,
                    ref.days_after_ct,
                    ref.gradient_mmhg,
                    ref.area_stenosis,
                    int(ref.adjudicated),
                    row.grade,
                )
                + ((row.acquisition, row.reconstruction) if views else ())
                + ((int(row.segmentation_failed),) if quality else ())
            )
