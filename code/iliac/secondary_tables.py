"""Offline reader, phantom and follow-up summaries from adjudicated research files."""

import csv
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from .cohorts import optional_float, optional_int
from .followup import Encounter, fortnight_review, monthly_review, retrospective_counts
from .phantoms import Phantom, PressureRun, bench_summary, reduce_runs
from .reader_study import (
    ARMS,
    Reading,
    crossed_read_times,
    multireader_kappa,
    per_reader,
    reader_contrast,
)

READER_FIELDS = (
    "case",
    "reader",
    "arm",
    "period",
    "day",
    "reference",
    "decision",
    "confidence",
    "seconds",
)
CAST_FIELDS = ("cast", "obstructed", "area_ratio", "ellipticity", "length_mm", "ct_score")
PUMP_FIELDS = (
    "cast",
    "replicate",
    "run_order",
    "proximal_mmhg",
    "distal_mmhg",
    "temperature_c",
    "flow_ml_s",
)
WINDOW_FIELDS = (
    "code",
    "day",
    "month",
    "site",
    "arm",
    "probability",
    "abstained",
    "outcome",
    "reference_day",
    "latency_seconds",
    "acknowledged",
    "under_review",
    "vascular_indication",
    "decision",
    "decision_days",
    "stent_days",
)


def rows_in(path: Path, names: tuple[str, ...]) -> Iterator[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = csv.DictReader(handle)
        if tuple(rows.fieldnames or ()) != names:
            raise ValueError("Unexpected clinical analysis table header")
        for row in rows:
            if None in row or any(s is None for s in row.values()):
                raise ValueError("Encounter row does not match the declared columns")
            yield row


def yes_no(value: str) -> bool:
    if value not in {"0", "1"}:
        raise ValueError("Binary fields must be encoded as 0 or 1")
    return value == "1"


def reader_table(path: Path, replicates: int, seed: int) -> dict[str, object]:
    readings = [
        Reading(
            int(row["case"]),
            int(row["reader"]),
            row["arm"],
            int(row["period"]),
            int(row["day"]),
            int(row["reference"]),
            int(row["decision"]),
            float(row["confidence"]),
            float(row["seconds"]),
        )
        for row in rows_in(path, READER_FIELDS)
    ]
    measures = per_reader(readings)
    summaries: dict[str, object] = {}
    for arm in ARMS:
        values = [v for (_, a), v in measures.items() if a == arm]
        means = {key: float(np.mean([r[key] for r in values])) for key in values[0]}
        summaries[arm] = {"reader_mean": means, "multireader_kappa": multireader_kappa(readings, arm)}
    contrasts = []
    for a, b in ((ARMS[0], ARMS[1]), (ARMS[0], ARMS[2]), (ARMS[1], ARMS[2])):
        for metric in ("auroc", "sensitivity", "specificity", "seconds"):
            diff, low, high = reader_contrast(measures, a, b, metric, replicates, seed)
            contrasts.append(
                {
                    "reference": a,
                    "assisted": b,
                    "metric": metric,
                    "difference": diff,
                    "low": low,
                    "high": high,
                }
            )
    model = crossed_read_times(readings)
    return {
        "readers": len({r.reader for r in readings}),
        "cases": len({r.case for r in readings}),
        "reader_case_visits": len(readings),
        "conditions": summaries,
        "paired_reader_intervals": contrasts,
        "reading_time_model": {
            "coefficients": model.condition_effects.tolist(),
            "fixed_covariance": model.covariance.tolist(),
            "reader_variance": model.reader_variance,
            "case_variance": model.case_variance,
            "residual_variance": model.residual_variance,
        },
    }


def phantom_table(casts: Path, measurements: Path) -> dict[str, object]:
    geometry = [
        Phantom(
            int(row["cast"]),
            yes_no(row["obstructed"]),
            float(row["area_ratio"]),
            float(row["ellipticity"]),
            float(row["length_mm"]),
            float(row["ct_score"]),
        )
        for row in rows_in(casts, CAST_FIELDS)
    ]
    pressures = [
        PressureRun(
            int(row["cast"]),
            int(row["replicate"]),
            int(row["run_order"]),
            float(row["proximal_mmhg"]),
            float(row["distal_mmhg"]),
            float(row["temperature_c"]),
            float(row["flow_ml_s"]),
        )
        for row in rows_in(measurements, PUMP_FIELDS)
    ]
    return bench_summary(reduce_runs(geometry, pressures))


def read_encounters(path: Path) -> list[Encounter]:
    records = []
    for row in rows_in(path, WINDOW_FIELDS):
        ack = row["acknowledged"]
        records.append(
            Encounter(
                int(row["code"]),
                int(row["day"]),
                int(row["month"]),
                row["site"],
                row["arm"],
                optional_float(row["probability"]),
                yes_no(row["abstained"]),
                optional_int(row["outcome"]),
                optional_int(row["reference_day"]),
                optional_float(row["latency_seconds"]),
                yes_no(ack) if ack else None,
                yes_no(row["under_review"]),
                yes_no(row["vascular_indication"]),
                row["decision"] or None,
                optional_float(row["decision_days"]),
                optional_float(row["stent_days"]),
            )
        )
    return records


def window_tables(path: Path, reference: Path, histogram_bins: int) -> dict[str, object]:
    if histogram_bins < 2:
        raise ValueError("A monitoring histogram requires at least two bins")
    calibration = np.array(
        [float(row["probability"]) for row in rows_in(reference, ("probability",))]
    )
    records = read_encounters(path)
    if not records:
        raise ValueError("Empty observational window")
    by_window: dict[str, list[Encounter]] = defaultdict(list)
    by_site: dict[tuple[str, str], list[Encounter]] = defaultdict(list)
    for record in records:
        by_window[record.arm].append(record)
        by_site[record.arm, record.site].append(record)
    summaries = {arm: retrospective_counts(group) for arm, group in by_window.items()}
    site = [
        {"window": arm, "site": code, "summary": retrospective_counts(group)}
        for (arm, code), group in sorted(by_site.items())
    ]
    silent = by_window.get("silent", [])
    bins = np.linspace(0, 1, histogram_bins + 1)
    months = monthly_review(silent, calibration, bins)
    days = sorted({r.day for r in silent})
    fortnights = [{"through_day": day, **fortnight_review(silent, day)} for day in days]
    return {
        "windows": summaries,
        "by_site": site,
        "histogram_edges": bins.tolist(),
        "monthly": months,
        "rolling_fortnights": fortnights,
    }
