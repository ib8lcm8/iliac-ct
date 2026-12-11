"""Index study selection and patient-isolated development partitions, sections 4.2–4.6."""

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from .study_dates import STUDY_CALENDAR, month_number

Arm = Literal["development", "temporal", "external", "silent", "open", "additional"]
ARMS = {"development", "temporal", "external", "silent", "open", "additional"}
DEVELOPMENT_SITES = frozenset("ABCD")
EXTERNAL_SITES = frozenset("EF")
PROSPECTIVE_SITES = frozenset("ABE")


@dataclass(frozen=True)
class Eligibility:
    phase: str
    confluence_visible: bool
    prior_procedure: str
    previous_stent: bool
    cava_filter: bool
    mass_at_crossing: bool
    catheter_at_crossing: bool

    def exclusions(self) -> tuple[str, ...]:
        reasons = []
        if self.phase not in {"venous", "venographic"}:
            reasons.append("phase")
        if not self.confluence_visible:
            reasons.append("coverage")
        if self.prior_procedure not in {"ablation", "stripping", "sclerotherapy"}:
            reasons.append("prior_procedure")
        if self.previous_stent:
            reasons.append("stent")
        if self.cava_filter:
            reasons.append("filter")
        if self.mass_at_crossing:
            reasons.append("mass")
        if self.catheter_at_crossing:
            reasons.append("catheter")
        return tuple(reasons)


@dataclass(frozen=True)
class Reference:
    days_after_ct: int | None
    gradient_mmhg: float | None
    area_stenosis: float | None
    adjudicated: bool

    def __post_init__(self) -> None:
        if self.area_stenosis is not None and not 0 <= self.area_stenosis <= 1:
            raise ValueError("IVUS area stenosis must be a fraction")
        if self.gradient_mmhg is not None and not np.isfinite(self.gradient_mmhg):
            raise ValueError("Non-finite pressure gradient")

    def outcome(self, window: int = 90, route: str = "either") -> int | None:
        if window < 0 or route not in {"either", "pressure", "ivus"}:
            raise ValueError("Invalid reference protocol")
        if self.days_after_ct is None or not 0 <= self.days_after_ct <= window:
            return None
        measurements: dict[str, bool] = {}
        if self.gradient_mmhg is not None:
            measurements["pressure"] = self.gradient_mmhg >= 2
        if self.area_stenosis is not None:
            measurements["ivus"] = self.area_stenosis >= 0.5
        if not measurements or (any(measurements.values()) and not self.adjudicated):
            return None
        if route == "either":
            return int(any(measurements.values()))
        return int(measurements[route]) if route in measurements else None


@dataclass(frozen=True)
class Study:
    study: int
    subject: int
    admission: int
    site: str
    month: int
    arm: str
    reference: Reference
    grade: int | None
    acquisition: int | None = None
    reconstruction: int | None = None
    segmentation_failed: bool = False

    def __post_init__(self) -> None:
        if min(self.study, self.subject, self.admission, self.month) < 0:
            raise ValueError("Archive keys and relative month must be nonnegative")
        if (self.acquisition is None) != (self.reconstruction is None):
            raise ValueError("Paired series require acquisition and reconstruction keys together")
        if (
            self.acquisition is not None
            and self.reconstruction is not None
            and min(self.acquisition, self.reconstruction) < 0
        ):
            raise ValueError("Negative paired-series key")
        if self.arm not in ARMS:
            raise ValueError("Unknown study arm")
        if self.arm == "external":
            allowed = EXTERNAL_SITES
        elif self.arm in {"silent", "open"}:
            allowed = PROSPECTIVE_SITES
        else:
            allowed = DEVELOPMENT_SITES
        if self.site not in allowed:
            raise ValueError("Site is inconsistent with the study arm")
        if self.grade is not None and self.grade not in range(3):
            raise ValueError("Severity must use the three ordinal classes")


COLUMNS = (
    "study",
    "subject",
    "admission",
    "site",
    "month",
    "arm",
    "days",
    "gradient",
    "stenosis",
    "adjudicated",
    "grade",
)


def optional_int(value: str) -> int | None:
    return int(value) if value else None


def optional_float(value: str) -> float | None:
    return float(value) if value else None


REGISTER_COLUMNS = {
    "study",
    "subject",
    "admission",
    "site",
    "source",
    "ct_month",
}
REFERENCE_COLUMNS = {"reference_days", "gradient_mmhg", "ivus_stenosis_percent", "adjudicated"}


def register_schema(header: list[str]) -> bool:
    names = set(header)
    if len(header) != len(names):
        raise ValueError("Duplicate study index column")
    paired = {"acquisition", "reconstruction"}
    if names & paired and not paired <= names:
        raise ValueError("Supply acquisition and reconstruction together")
    optional = paired | {"segmentation_failed"}
    if set(COLUMNS) <= names <= set(COLUMNS) | optional:
        return False
    if REGISTER_COLUMNS <= names <= REGISTER_COLUMNS | REFERENCE_COLUMNS | optional | {"grade"}:
        return True
    raise ValueError("Index columns do not match the study schema")


def index_flag(row: dict[str, str], name: str, default: str = "0") -> bool:
    flag = row.get(name, default)
    if flag not in {"0", "1"}:
        raise ValueError(f"Invalid {name} flag")
    return flag == "1"


def read_index(path: Path) -> list[Study]:
    records = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        dated = register_schema(list(reader.fieldnames or ()))
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("Incomplete study index row")
            if dated:
                month = month_number(row["ct_month"])
                arm = STUDY_CALENDAR.assign(row["source"], month)
                days = optional_int(row.get("reference_days", ""))
                gradient = optional_float(row.get("gradient_mmhg", ""))
                percent = optional_float(row.get("ivus_stenosis_percent", ""))
                stenosis = None if percent is None else percent / 100
            else:
                month = int(row["month"])
                arm = row["arm"]
                days = optional_int(row["days"])
                gradient = optional_float(row["gradient"])
                stenosis = optional_float(row["stenosis"])
            if dated and row.get("adjudicated", "") == "":
                adjudicated = False
            else:
                adjudicated = index_flag(row, "adjudicated")
            reference = Reference(days, gradient, stenosis, adjudicated)
            records.append(
                Study(
                    int(row["study"]),
                    int(row["subject"]),
                    int(row["admission"]),
                    row["site"],
                    month,
                    arm,
                    reference,
                    optional_int(row.get("grade", "")),
                    optional_int(row.get("acquisition", "")),
                    optional_int(row.get("reconstruction", "")),
                    index_flag(row, "segmentation_failed"),
                )
            )
    audit_index(records)
    return records


def audit_index(records: list[Study]) -> None:
    if not records or len({r.study for r in records}) != len(records):
        raise ValueError("Expected a nonempty index with distinct studies")
    per_subject: dict[int, set[str]] = defaultdict(set)
    admissions: dict[int, int] = {}
    for r in records:
        per_subject[r.subject].add(r.arm)
        if admissions.setdefault(r.admission, r.subject) != r.subject:
            raise ValueError("Admission belongs to multiple subjects")
    for arms in per_subject.values():
        if len(arms) > 1 and not arms <= {"development", "additional"}:
            raise ValueError("Patient appears across independent study arms")
    earlier = [r.month for r in records if r.arm in {"development", "additional"}]
    temporal = [r.month for r in records if r.arm == "temporal"]
    if earlier and temporal and max(earlier) >= min(temporal):
        raise ValueError("Development records overlap the temporal holdout")
    if temporal and max(temporal) - min(temporal) >= 15:
        raise ValueError("Temporal holdout spans more than fifteen months")


def unique_admissions(records: list[Study]) -> list[Study]:
    first: dict[int, int | None] = {}
    unique: dict[tuple[int, int | None], Study] = {}
    for record in sorted(records, key=lambda item: (item.month, item.study)):
        acquisition = first.setdefault(record.admission, record.acquisition)
        if record.acquisition == acquisition:
            unique.setdefault((record.admission, record.reconstruction), record)
    return list(unique.values())


def index_studies(records: list[Study], allow_repeats: bool = False) -> list[Study]:
    previous: dict[int, int] = {}
    selected = []
    for record in sorted(records, key=lambda item: (item.month, item.study)):
        prior = previous.get(record.subject)
        if prior is None or (allow_repeats and record.month - prior >= 12):
            selected.append(record)
            previous[record.subject] = record.month
    return selected


def holdout_subjects(
    records: list[Study], proportion: float, seed: int, stratified: bool
) -> set[int]:
    if not 0 < proportion < 1:
        raise ValueError("Validation fraction must be interior")
    strata: dict[int, set[int]] = defaultdict(set)
    earliest = index_studies(records)
    for row in earliest:
        value = row.reference.outcome() if stratified else 0
        if value is None:
            raise ValueError("Unlabelled study in supervised split")
        strata[value].add(row.subject)
    if stratified and set(strata) != {0, 1}:
        raise ValueError("Both outcomes are required in the development split")
    rng = np.random.default_rng(seed)
    held: set[int] = set()
    for group in strata.values():
        if len(group) < 2:
            raise ValueError("Too few independent patients for validation")
        count = min(len(group) - 1, max(1, round(len(group) * proportion)))
        held.update(int(i) for i in rng.choice(sorted(group), count, replace=False))
    return held


@dataclass(frozen=True)
class Partition:
    unlabelled_train: list[Study]
    unlabelled_valid: list[Study]
    labelled_train: list[Study]
    labelled_valid: list[Study]

    @classmethod
    def prepare(cls, records: list[Study], seed: int, labelled_fraction: float) -> "Partition":
        audit_index(records)
        development = [r for r in records if r.arm == "development"]
        labelled = [
            r
            for r in index_studies(development)
            if not r.segmentation_failed and r.reference.outcome() is not None
        ]
        selected = holdout_subjects(labelled, labelled_fraction, seed, True)
        corpus = unique_admissions(
            [
                r
                for r in records
                if r.arm in {"development", "additional"}
                and r.subject not in selected
                and not r.segmentation_failed
            ]
        )
        unlabelled = holdout_subjects(corpus, 0.05, seed, False)
        return cls(
            [r for r in corpus if r.subject not in unlabelled],
            [r for r in corpus if r.subject in unlabelled],
            [r for r in labelled if r.subject not in selected],
            [r for r in labelled if r.subject in selected],
        )


def leave_site_out(records: list[Study], site: str) -> tuple[list[Study], list[Study]]:
    if site not in DEVELOPMENT_SITES:
        raise ValueError("Leave-site-out analysis requires a development site")
    available = index_studies([r for r in records if r.arm == "development"])
    held = [r for r in available if r.site == site]
    ids = {r.subject for r in held}
    training = [r for r in available if r.subject not in ids]
    if not training or not held:
        raise ValueError("Site split has an empty partition")
    return training, held
