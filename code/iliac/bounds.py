"""Conditional calculations for appendix A, equations 2 and 3 and corollary A.4."""

import math
from dataclasses import dataclass

import numpy as np

from .arrays import Float, vector


def entropy(frequencies: Float) -> float:
    counts = vector(frequencies, "nuisance frequencies")
    if np.any(counts < 0) or counts.sum() <= 0:
        raise ValueError("A nuisance distribution needs positive mass")
    probability = counts[counts > 0] / counts.sum()
    return float(-probability @ np.log(probability))


def contrastive_margin(negative_count: int, loss: float) -> float:
    if negative_count < 1 or not math.isfinite(loss) or loss < 0:
        raise ValueError("Invalid InfoNCE margin inputs")
    return math.log(negative_count) - loss


@dataclass(frozen=True)
class ExcessRiskTerms:
    nuisance: float
    finite_sample: float

    @property
    def upper_bound(self) -> float:
        return self.nuisance + self.finite_sample


def conditional_risk(
    margin: float,
    nuisance_entropy: float,
    probe_lipschitz: float,
    covering_constant: float,
    dimension: int,
    labelled: int,
    delta: float,
) -> ExcessRiskTerms:
    numbers = [margin, nuisance_entropy, probe_lipschitz, covering_constant, delta]
    if not np.isfinite(numbers).all() or min(numbers[1:4]) < 0:
        raise ValueError("Unbounded theorem inputs")
    if dimension < 1 or labelled < 1 or not 0 < delta < 1:
        raise ValueError("Invalid probe dimension, sample count or tail probability")
    residual = nuisance_entropy * math.exp(-margin)
    first = probe_lipschitz * math.sqrt(residual / 2)
    second = covering_constant * math.sqrt((dimension + math.log(1 / delta)) / labelled)
    return ExcessRiskTerms(first, second)


def drift_budget(loss_budget: float, lipschitz: float) -> float:
    if not np.isfinite([loss_budget, lipschitz]).all() or loss_budget < 0 or lipschitz <= 0:
        raise ValueError("Invalid clinical utility budget")
    return loss_budget / lipschitz
