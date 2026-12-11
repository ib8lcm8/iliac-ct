"""Study denominators transcribed from the manuscript and compared to a private index."""

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from importlib.resources import files

from .cohorts import Study, index_studies, optional_int


@dataclass(frozen=True)
class PublishedGroup:
    scope: str
    site: str
    counts: dict[str, int]
    source: str

    def selects(self, record: Study) -> bool:
        arms = {"development", "temporal"} if self.scope == "retrospective" else {self.scope}
        return record.arm in arms and (self.site == "all" or self.site == record.site)


def published_groups() -> list[PublishedGroup]:
    groups = []
    with files("iliac").joinpath("published_accrual.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            counts = {}
            for name in ("screened", "reference", "positive", "segmentation_failed"):
                value = optional_int(row[name])
                if value is not None:
                    counts[name] = value
            groups.append(PublishedGroup(row["scope"], row["site"], counts, row["source"]))
    return groups


def subtotal(groups: Iterable[PublishedGroup]) -> dict[str, int]:
    rows = list(groups)
    metrics = set.intersection(*(set(r.counts) for r in rows))
    return {name: sum(r.counts[name] for r in rows) for name in sorted(metrics)}


def manuscript_balance(groups: list[PublishedGroup]) -> list[dict[str, object]]:
    checks: list[dict[str, object]] = []
    for scope in ("retrospective", "external", "silent"):
        arms = {"development", "temporal"} if scope == "retrospective" else {scope}
        aggregate = subtotal(r for r in groups if r.scope in arms and r.site == "all")
        by_site = subtotal(r for r in groups if r.scope == scope and r.site != "all")
        cohort_counts = {metric: aggregate[metric] for metric in by_site}
        checks.append(
            {
                "scope": scope,
                "cohort_table": cohort_counts,
                "sum_across_sites": by_site,
                "difference": {key: count - cohort_counts[key] for key, count in by_site.items()},
            }
        )
    all_sites = subtotal(
        r for r in groups if r.scope in {"retrospective", "external"} and r.site != "all"
    )
    printed = next(r.counts for r in groups if r.scope == "printed_six_site_pool")
    checks.append(
        {
            "scope": "Table 5 printed six-site pool",
            "cohort_table": printed,
            "sum_across_sites": all_sites,
            "difference": {key: all_sites[key] - count for key, count in printed.items()},
        }
    )
    return checks


def screened_counts(rows: list[Study]) -> dict[str, int]:
    outcomes = [r.reference.outcome() for r in rows]
    return {
        "screened": len(rows),
        "reference": sum(y is not None for y in outcomes),
        "positive": sum(y == 1 for y in outcomes),
        "segmentation_failed": sum(r.segmentation_failed for r in rows),
    }


def cohort_comparison(records: list[Study] | None = None) -> dict[str, object]:
    groups = published_groups()
    index_rows = index_studies([r for r in records or [] if r.arm != "additional"])
    comparisons = []
    for group in groups:
        if group.scope == "printed_six_site_pool":
            continue
        entry: dict[str, object] = {
            "scope": group.scope,
            "site": group.site,
            "source": group.source,
            "published": group.counts,
        }
        selected = [row for row in index_rows if group.selects(row)]
        if selected or any(group.selects(row) for row in records or []):
            observed = screened_counts(selected)
            differences = {key: observed[key] - value for key, value in group.counts.items()}
            entry.update(observed=observed, difference=differences)
        else:
            entry.update(observed=None, difference=None)
        comparisons.append(entry)
    return {
        "groups": comparisons,
        "cross_table_arithmetic": manuscript_balance(groups),
    }
