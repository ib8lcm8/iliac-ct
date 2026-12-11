"""Accrual, verification yield and paired-series support in the study index."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

from .arrays import ratio_or_none
from .cohort_tables import cohort_comparison
from .cohorts import Partition, Study, audit_index, index_studies, unique_admissions


@dataclass(frozen=True)
class ReferenceYield:
    studies: int
    distinct_subjects: int
    index_studies: int
    timely_references: int
    late_or_preindex_references: int
    missing_or_unadjudicated: int
    positive: int
    prevalence_among_verified: float | None
    verification_fraction: float | None


def verification_yield(rows: list[Study], indexes: list[Study] | None = None) -> ReferenceYield:
    if indexes is None:
        indexes = index_studies(rows)
    verified = [r.reference.outcome() for r in indexes]
    count = sum(v is not None for v in verified)
    events = sum(v == 1 for v in verified)
    outside = sum(
        r.reference.days_after_ct is not None and not 0 <= r.reference.days_after_ct <= 90
        for r in indexes
    )
    return ReferenceYield(
        len(rows),
        len({r.subject for r in rows}),
        len(indexes),
        count,
        outside,
        len(indexes) - count - outside,
        events,
        ratio_or_none(events, count),
        ratio_or_none(count, len(indexes)),
    )


def pairing_support(rows: list[Study]) -> dict[str, object]:
    unique = unique_admissions(rows)
    counts = Counter(r.subject for r in unique)
    paired_subjects = [n for n in counts.values() if n > 1]
    by_admission: dict[int, set[int]] = defaultdict(set)
    for r in unique:
        if r.reconstruction is not None:
            by_admission[r.admission].add(r.reconstruction)
    return {
        "indexed_series": len(rows),
        "distinct_series_after_deduplication": len(unique),
        "admissions": len({r.admission for r in unique}),
        "subjects": len(counts),
        "subjects_with_multiple_views": len(paired_subjects),
        "candidate_within_subject_pairs": sum(n * (n - 1) // 2 for n in paired_subjects),
        "same_acquisition_multiple_reconstructions": sum(
            len(group) > 1 for group in by_admission.values()
        ),
    }


def accrual_report(rows: list[Study], seed: int, validation_fraction: float) -> dict[str, object]:
    audit_index(rows)
    by_arm: dict[str, list[Study]] = defaultdict(list)
    by_site: dict[tuple[str, str], list[Study]] = defaultdict(list)
    for row in rows:
        by_arm[row.arm].append(row)
        by_site[(row.arm, row.site)].append(row)
    earliest = {arm: index_studies(group) for arm, group in by_arm.items()}
    sites = []
    for (arm, site), series in sorted(by_site.items()):
        distribution = Counter(r.month for r in series)
        block = {
            "arm": arm,
            "site": site,
            "accrual_first_month": min(distribution),
            "accrual_last_month": max(distribution),
            "occupied_months": len(distribution),
            "reference_yield": asdict(
                verification_yield(series, [r for r in earliest[arm] if r.site == site])
            ),
        }
        sites.append(block)
    summary: dict[str, object] = {
        "sites": sites,
        "published_cohorts": cohort_comparison(rows),
        "arms": {arm: asdict(verification_yield(group)) for arm, group in sorted(by_arm.items())},
    }
    try:
        split = Partition.prepare(rows, seed, validation_fraction)
    except ValueError:
        summary["fitting_partitions"] = None
        return summary
    train_ids = {r.subject for r in split.labelled_train}
    valid_ids = {r.subject for r in split.labelled_valid}
    heldout_ids = {r.subject for r in rows if r.arm not in {"development", "additional"}}
    pretrain_ids = {r.subject for r in split.unlabelled_train + split.unlabelled_valid}
    summary["fitting_partitions"] = {
        "pretraining": pairing_support(split.unlabelled_train),
        "contrastive_validation": pairing_support(split.unlabelled_valid),
        "supervised_training": asdict(verification_yield(split.labelled_train)),
        "supervised_validation": asdict(verification_yield(split.labelled_valid)),
        "supervised_subject_overlap": len(train_ids & valid_ids),
        "heldout_subjects_in_representation_learning": len(pretrain_ids & heldout_ids),
        "supervised_validation_subjects_in_representation_learning": len(valid_ids & pretrain_ids),
    }
    return summary
