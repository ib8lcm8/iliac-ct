"""Five-fold nnU-Net fitting interface and held-out lumen measurements, section 4.7."""

import json
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

from .arrays import Bool, Float, ratio_or_none, vector


@dataclass(frozen=True)
class MaskAgreement:
    reference_voxels: int
    predicted_voxels: int
    shared_voxels: int
    dice: float | None
    reference_volume_ml: float
    predicted_volume_ml: float
    mean_surface_distance_mm: float | None
    percentile95_surface_mm: float | None


def compare_masks(reference: Bool, predicted: Bool, spacing: Float) -> MaskAgreement:
    grid = vector(spacing, "voxel spacing")
    if (
        reference.shape != predicted.shape
        or reference.ndim != 3
        or len(grid) != 3
        or np.any(grid <= 0)
    ):
        raise ValueError("Mask geometry differs")
    if reference.dtype != bool or predicted.dtype != bool:
        raise ValueError("Compare binary segment masks")
    n = int(reference.sum())
    m = int(predicted.sum())
    shared = int((reference & predicted).sum())
    volume = float(np.prod(grid)) / 1000
    distances = None
    if n and m:
        a = reference & ~ndimage.binary_erosion(reference)
        b = predicted & ~ndimage.binary_erosion(predicted)
        ab = ndimage.distance_transform_edt(~b, sampling=grid)[a]
        ba = ndimage.distance_transform_edt(~a, sampling=grid)[b]
        distances = np.r_[ab, ba]
    return MaskAgreement(
        n,
        m,
        shared,
        ratio_or_none(2 * shared, n + m),
        n * volume,
        m * volume,
        float(distances.mean()) if distances is not None else None,
        float(np.quantile(distances, 0.95)) if distances is not None else None,
    )


@dataclass(frozen=True)
class AnnotationCase:
    case: str
    subject: int

    def __post_init__(self) -> None:
        if not self.case.isascii() or not self.case.isdecimal() or self.subject < 0:
            raise ValueError("Use numeric archive codes for annotation cases")


def five_folds(cases: list[AnnotationCase], seed: int) -> list[dict[str, list[str]]]:
    if len({c.case for c in cases}) != len(cases):
        raise ValueError("Repeated segmentation study")
    subjects = sorted({c.subject for c in cases})
    if len(subjects) < 5:
        raise ValueError("Five-fold fitting requires at least five independent patients")
    groups = np.array_split(np.random.default_rng(seed).permutation(subjects), 5)
    folds = []
    for group in groups:
        valid = set(group)
        folds.append(
            {
                "train": [c.case for c in cases if c.subject not in valid],
                "val": [c.case for c in cases if c.subject in valid],
            }
        )
    return folds


def register_folds(directory: Path, folds: list[dict[str, list[str]]]) -> None:
    if not directory.is_dir():
        raise ValueError("The preprocessed nnU-Net dataset directory must exist")
    destination = directory / "splits_final.json"
    if destination.exists():
        if json.loads(destination.read_text()) != folds:
            raise ValueError("Existing annotated folds disagree with the requested split")
        return
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(folds, handle, indent=2)


def segmentation_commands(dataset: int, configuration: str, folds: Sequence[int]) -> list[list[str]]:
    if not 1 <= dataset <= 999 or configuration not in {"3d_fullres", "3d_lowres", "2d"}:
        raise ValueError("Invalid nnU-Net dataset number or configuration")
    if len(set(folds)) != len(folds) or not folds or any(f not in range(5) for f in folds):
        raise ValueError("Invalid five-fold subset")
    return [["nnUNetv2_train", str(dataset), configuration, str(fold)] for fold in folds]


def fit_segmentation(dataset: int, configuration: str, folds: Sequence[int]) -> None:
    commands = segmentation_commands(dataset, configuration, folds)
    if shutil.which(commands[0][0]) is None:
        raise RuntimeError("Install the official nnU-Net training package")
    for command in commands:
        subprocess.run(command, check=True)
