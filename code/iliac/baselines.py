"""Radiomic logistic and volume-only training comparators, table 3."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from torch import Tensor, nn
from torch.nn import functional as F

from .arrays import Bool, Float, Int, binary, finite


def glcm(quantised: Int, mask: Bool, axis: int, levels: int) -> Float:
    if quantised.shape != mask.shape or quantised.ndim != 3 or axis not in (0, 1, 2):
        raise ValueError("Co-occurrence sampling requires a shared three-dimensional grid")
    first = [slice(None)] * 3
    next_voxel = first.copy()
    first[axis] = slice(None, -1)
    next_voxel[axis] = slice(1, None)
    a, b = tuple(first), tuple(next_voxel)
    selected = mask[a] & mask[b]
    left, right = quantised[a][selected], quantised[b][selected]
    if not len(left):
        raise ValueError("No adjacent ROI voxels for texture measurement")
    counts = np.bincount(left * levels + right, minlength=levels**2).reshape(levels, levels)
    symmetric = counts + counts.T
    return np.asarray(symmetric / symmetric.sum(), dtype=np.float64)


def texture(matrix: Float) -> Float:
    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or np.any(matrix < 0)
        or not np.isclose(matrix.sum(), 1)
    ):
        raise ValueError("Invalid normalised co-occurrence matrix")
    a, b = np.indices(matrix.shape)
    difference = a - b
    mean = float((a * matrix).sum())
    variance = float(((a - mean) ** 2 * matrix).sum())
    correlation = ((a - mean) * (b - mean) * matrix).sum() / variance if variance else 1.0
    return np.asarray(
        [
            (difference**2 * matrix).sum(),
            (np.abs(difference) * matrix).sum(),
            np.sum(matrix / (1 + difference**2)),
            np.square(matrix).sum(),
            correlation,
        ]
    )


def radiomic_signature(image: Float, mask: Bool, spacing: Float, levels: int = 32) -> Float:
    if image.shape != mask.shape or len(spacing) != 3 or min(spacing) <= 0 or levels < 2:
        raise ValueError("Invalid radiomics inputs")
    values = finite(image[mask], "lumen attenuation")
    if values.size < 2:
        raise ValueError("Lumen mask contains too few voxels")
    low, high = values.min(), values.max()
    scaled = (image - low) / max(high - low, 1e-8)
    quantised = np.floor(np.clip(scaled, 0, 1) * (levels - 1)).astype(np.int64)
    moments = np.array(
        [values.mean(), values.std(), low, high, *np.quantile(values, [0.10, 0.5, 0.90])]
    )
    distribution = np.bincount(quantised[mask], minlength=levels) / len(values)
    occupied = distribution > 0
    entropy = -(distribution[occupied] * np.log(distribution[occupied])).sum()
    volume = len(values) * np.prod(spacing)
    features = np.mean([texture(glcm(quantised, mask, axis, levels)) for axis in range(3)], axis=0)
    return np.asarray(np.r_[moments, volume, entropy, features], dtype=np.float64)


@dataclass(frozen=True)
class RadiomicFit:
    centre: Float
    scale: Float
    coefficients: Float

    @classmethod
    def train(cls, design: Float, labels: Int, penalty: float = 1.0) -> "RadiomicFit":
        x = finite(design, "training features")
        y = binary(labels, "radiomics outcomes")
        if x.ndim != 2 or len(x) != len(y) or np.unique(y).size != 2 or penalty <= 0:
            raise ValueError("Invalid logistic comparator inputs")
        mean, scale = x.mean(0), x.std(0)
        scale[scale == 0] = 1
        matrix = np.column_stack((np.ones(len(x)), (x - mean) / scale))

        def objective(beta: Float) -> tuple[float, Float]:
            linear = matrix @ beta
            nll = np.logaddexp(0, linear).sum() - linear @ y
            prior = penalty * beta[1:]
            gradient = matrix.T @ (expit(linear) - y) + np.r_[0.0, prior]
            return float(nll + 0.5 * prior @ beta[1:]), gradient

        result = minimize(objective, np.zeros(matrix.shape[1]), jac=True, method="L-BFGS-B")
        if not result.success:
            raise ValueError("Radiomic comparator optimisation failed")
        return cls(mean, scale, result.x)

    def evaluate_probabilities(self, values: Float) -> Float:
        x = finite(values, "held-out radiomic features")
        if x.ndim != 2 or x.shape[1] != len(self.centre):
            raise ValueError("Feature dimensions differ between partitions")
        return np.asarray(
            expit(self.coefficients[0] + ((x - self.centre) / self.scale) @ self.coefficients[1:])
        )


class VolumeComparator(nn.Module):
    def __init__(self, width: int = 16) -> None:
        super().__init__()
        stages: list[nn.Module] = []
        previous = 1
        for channels in (width, 2 * width, 4 * width):
            stages.extend(
                (
                    nn.Conv3d(previous, channels, 3, padding=1),
                    nn.GroupNorm(1, channels),
                    nn.SiLU(),
                    nn.AvgPool3d(2),
                )
            )
            previous = channels
        self.stages = nn.Sequential(*stages)
        self.output = nn.Linear(previous, 1)

    def forward(self, volume: Tensor) -> Tensor:
        if volume.ndim != 5 or volume.shape[1] != 1 or min(volume.shape[-3:]) < 8:
            raise ValueError(
                "Volume comparator expects one CT channel and at least eight voxels per axis"
            )
        features = self.stages(volume).mean(dim=(2, 3, 4))
        logits: Tensor = self.output(features).flatten()
        return logits


def volume_training_step(
    model: VolumeComparator, images: Tensor, outcomes: Tensor, optimiser: torch.optim.Optimizer
) -> float:
    model.train()
    optimiser.zero_grad(set_to_none=True)
    logits = model(images)
    if outcomes.shape != logits.shape or torch.any((outcomes != 0) & (outcomes != 1)):
        raise ValueError("Volume batch requires binary CT-level labels")
    loss = F.binary_cross_entropy_with_logits(logits, outcomes.float())
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite comparator objective")
    torch.autograd.backward(loss)
    optimiser.step()
    return float(loss.detach())
