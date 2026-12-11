"""Triplicate flow-loop measurements and blinded geometry analysis, section 4.12."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import pearsonr

from .arrays import Float, Int, finite, integers, probability


@dataclass(frozen=True)
class Phantom:
    cast: int
    obstructed: bool
    area_ratio: float
    ellipticity: float
    length_mm: float
    ct_score: float

    def __post_init__(self) -> None:
        finite([self.area_ratio, self.ellipticity, self.length_mm], "cast geometry")
        probability([self.ct_score])
        if self.cast < 0 or self.area_ratio <= 0 or self.ellipticity < 1 or self.length_mm < 0:
            raise ValueError("Invalid cast dimensions")


@dataclass(frozen=True)
class PressureRun:
    cast: int
    replicate: int
    run_order: int
    proximal_mmhg: float
    distal_mmhg: float
    temperature_c: float
    flow_ml_s: float

    @property
    def gradient(self) -> float:
        finite([self.proximal_mmhg, self.distal_mmhg], "transducer readings")
        return self.proximal_mmhg - self.distal_mmhg

    def on_protocol(self, flow_tolerance: float) -> bool:
        if not np.isfinite(flow_tolerance) or flow_tolerance < 0:
            raise ValueError("Invalid flow tolerance")
        return abs(self.temperature_c - 37) <= 0.5 and abs(self.flow_ml_s - 12) <= flow_tolerance


@dataclass(frozen=True)
class CastMeasurement:
    design: Phantom
    gradient: float
    repeat_sd: float
    repeats: int
    in_specification: bool


def reduce_runs(
    geometries: list[Phantom], runs: list[PressureRun], flow_tolerance: float = 0.0
) -> list[CastMeasurement]:
    casts = {p.cast: p for p in geometries}
    if not casts or len(casts) != len(geometries):
        raise ValueError("Distinct source anatomies are required")
    grouped: dict[int, dict[int, PressureRun]] = {key: {} for key in casts}
    order = set()
    for r in runs:
        if r.cast not in casts or r.replicate not in (1, 2, 3):
            raise ValueError("Unknown cast or replicate")
        if r.run_order in order or r.replicate in grouped[r.cast]:
            raise ValueError("Duplicate pump run")
        order.add(r.run_order)
        grouped[r.cast][r.replicate] = r
    rows = []
    for key, records in grouped.items():
        if len(records) != 3:
            raise ValueError("Each cast requires all three planned pressure measurements")
        readings = [r.gradient for r in records.values()]
        valid = all(r.on_protocol(flow_tolerance) for r in records.values())
        rows.append(
            CastMeasurement(
                casts[key],
                float(np.mean(readings)),
                float(np.std(readings, ddof=1)),
                len(readings),
                valid,
            )
        )
    return rows


@dataclass(frozen=True)
class LinearAssociation:
    slopes: Float
    intercept: float
    r_squared: float
    residual_sd: float
    leave_one_out_rmse: float


def regression(design: Float, response: Float) -> LinearAssociation:
    x = finite(design, "explanatory geometry")
    y = finite(response, "measured pressure")
    if x.ndim != 2 or y.shape != (len(x),) or len(y) <= x.shape[1] + 1:
        raise ValueError("Insufficient casts for regression")
    matrix = np.column_stack((np.ones(len(x)), x))
    beta, _, rank, _ = np.linalg.lstsq(matrix, y, rcond=None)
    if rank < matrix.shape[1] or np.ptp(y) == 0:
        raise ValueError("Unidentifiable geometric association")
    residual = y - matrix @ beta
    squared = float(residual @ residual)
    total = float(np.sum((y - y.mean()) ** 2))
    q, _ = np.linalg.qr(matrix, mode="reduced")
    leverage = np.sum(q * q, axis=1)
    if np.any(1 - leverage <= 1e-10):
        raise ValueError("A single cast determines a regression coefficient")
    loo = residual / (1 - leverage)
    return LinearAssociation(
        np.asarray(beta[1:], dtype=np.float64),
        float(beta[0]),
        1 - squared / total,
        float(np.sqrt(squared / (len(y) - rank))),
        float(np.sqrt(np.mean(loo**2))),
    )


def bench_summary(rows: list[CastMeasurement]) -> dict[str, object]:
    if not all(row.in_specification for row in rows):
        raise ValueError("Out-of-protocol experiments require separate adjudication")
    pressure = np.asarray([r.gradient for r in rows])
    y = np.asarray([r.design.obstructed for r in rows])
    score = np.asarray([r.design.ct_score for r in rows])
    geometry = np.asarray(
        [[r.design.area_ratio, r.design.ellipticity, r.design.length_mm] for r in rows]
    )
    if not len(rows) or min(int(y.sum()), int((~y).sum())) < 2:
        raise ValueError("Obstructed and unobstructed groups need independent replicates")
    fit = regression(geometry, pressure)
    score_fit = regression(score[:, None], pressure)
    groups = {}
    for group, take in (("obstructed", y), ("unobstructed", ~y)):
        groups[group] = {
            "casts": int(take.sum()),
            "mean_mmhg": float(pressure[take].mean()),
            "sd_mmhg": float(pressure[take].std(ddof=1)),
        }
    return {
        "casts": len(rows),
        "pump_runs": sum(r.repeats for r in rows),
        "groups": groups,
        "score_r": float(pearsonr(score, pressure).statistic),
        "score_r_squared": score_fit.r_squared,
        "geometry_r_squared": fit.r_squared,
        "ellipticity_r": float(pearsonr(geometry[:, 1], pressure).statistic),
        "geometry_loo_rmse": fit.leave_one_out_rmse,
    }


def randomised_run_order(casts: Int, seed: int) -> list[tuple[int, int]]:
    ids = integers(casts, "cast codes")
    if ids.ndim != 1 or len(np.unique(ids)) != len(ids) or not len(ids):
        raise ValueError("Distinct cast codes required")
    planned = [(int(i), repeat) for i in ids for repeat in (1, 2, 3)]
    order = np.random.default_rng(seed).permutation(len(planned))
    return [planned[i] for i in order]
