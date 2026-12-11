"""Numerical contracts for physical coordinates and statistical observations."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

Float = NDArray[np.float64]
Int = NDArray[np.int64]
Bool = NDArray[np.bool_]


def finite(values: ArrayLike, name: str) -> Float:
    result = np.asarray(values, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains a non-finite measurement")
    return result


def vector(values: ArrayLike, name: str) -> Float:
    result = finite(values, name)
    if result.ndim != 1 or not result.size:
        raise ValueError(f"{name} requires a nonempty vector")
    return result


def integers(values: ArrayLike, name: str) -> Int:
    raw = np.asarray(values)
    if raw.dtype.kind not in "biu":
        raise ValueError(f"{name} requires integer entries")
    return raw.astype(np.int64, copy=False)


def binary(values: ArrayLike, name: str) -> Int:
    raw = integers(values, name)
    if raw.ndim != 1 or not raw.size or np.any((raw != 0) & (raw != 1)):
        raise ValueError(f"{name} requires a vector of binary observations")
    return raw


def probability(values: ArrayLike) -> Float:
    raw = vector(values, "probabilities")
    if np.any((raw < 0) | (raw > 1)):
        raise ValueError("Probability outside the unit interval")
    return raw


def points(values: ArrayLike, name: str, minimum: int = 1) -> Float:
    result = finite(values, name)
    if result.ndim != 2 or result.shape[1] != 3 or len(result) < minimum:
        raise ValueError(f"{name} needs at least {minimum} three-dimensional points")
    return result


def equally_long(*arrays: Sequence[object] | np.ndarray) -> None:
    if len({len(array) for array in arrays}) != 1:
        raise ValueError("Observation vectors have different lengths")


def unit(values: Float) -> Float:
    lengths = np.linalg.norm(values, axis=-1, keepdims=True)
    if np.any(lengths < 1e-10):
        raise ValueError("Direction is undefined for coincident points")
    return np.asarray(values / lengths, dtype=np.float64)


def ratio_or_none(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    return float(numerator / denominator)
