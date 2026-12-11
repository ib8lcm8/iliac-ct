"""Held-out development selection for the image and radiomic comparators in table 3."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .anatomy import Grid
from .archive import atomic_binary
from .arrays import Float, Int, finite
from .baselines import RadiomicFit, VolumeComparator, radiomic_signature, volume_training_step
from .cohort_analysis import Evaluated, assess
from .cohorts import Partition, Study, index_studies
from .discrimination import OperatingCurve, Outcomes
from .fitting import set_seed
from .protocol import Protocol
from .volumes import mask


@dataclass(frozen=True)
class ImageCases:
    training: list[Study]
    validation: list[Study]
    evaluation: list[Study]

    @classmethod
    def select(cls, records: list[Study], protocol: Protocol, arm: str) -> "ImageCases":
        if arm not in {"temporal", "external", "silent"}:
            raise ValueError("Comparator evaluation requires a sequestered arm")
        e = protocol.engineering
        partition = Partition.prepare(records, e.seed, e.supervised_validation)
        target = index_studies([r for r in records if r.arm == arm])
        labelled = [
            row
            for row in target
            if not row.segmentation_failed and row.reference.outcome() is not None
        ]
        if not labelled:
            raise ValueError("No evaluable reference standard for the comparator")
        return cls(partition.labelled_train, partition.labelled_valid, labelled)


def labels(cases: list[Study]) -> Int:
    y = [row.reference.outcome() for row in cases]
    if any(value is None for value in y):
        raise ValueError("Comparator training requires an observed reference outcome")
    return np.asarray(y, dtype=np.int64)


def extract_signature(directory: Path, rows: list[Study]) -> Float:
    features = []
    for row in rows:
        with np.load(directory / f"{row.study}.npz", allow_pickle=False) as raw:
            if raw["study"].item() != row.study:
                raise ValueError("Raw volume and comparator study keys differ")
            ct = finite(raw["ct_hu"], "venous CT")
            roi = mask(raw["lumen"], ct.shape)
            grid = Grid(raw["affine"])
            features.append(radiomic_signature(ct, roi, grid.spacing))
    return np.stack(features)


def fit_radiomics(
    cases: ImageCases, directory: Path, destination: Path, protocol: Protocol
) -> dict[str, object]:
    training = extract_signature(directory, cases.training)
    valid = extract_signature(directory, cases.validation)
    y = labels(cases.training)
    truth = labels(cases.validation)
    best_metric = -1.0
    best_fit = None
    chosen = None
    for penalty in (0.1, 1.0, 10.0):
        fitted = RadiomicFit.train(training, y, penalty)
        scores = fitted.evaluate_probabilities(valid)
        curve = OperatingCurve.calculate(Outcomes.from_arrays(truth, scores))
        value = curve.pr_area()
        if value > best_metric:
            best_metric = value
            best_fit = fitted
            chosen = penalty
    if best_fit is None or chosen is None:
        raise ValueError("No identifiable radiomics model")
    with atomic_binary(destination) as handle:
        np.savez_compressed(
            handle,
            centre=best_fit.centre,
            scale=best_fit.scale,
            coefficients=best_fit.coefficients,
            penalty=chosen,
        )
    evaluated = extract_signature(directory, cases.evaluation)
    predictions = best_fit.evaluate_probabilities(evaluated)
    opts = protocol.paper
    summary = assess(
        Evaluated(cases.evaluation, predictions),
        opts.decision_threshold,
        opts.bootstrap_replicates,
        protocol.engineering.seed,
    )
    summary.update(
        comparator="radiomics_logistic", selected_penalty=chosen, validation_auprc=best_metric
    )
    return summary


def volume_tensor(directory: Path, row: Study, shape: tuple[int, int, int]) -> Tensor:
    if min(shape) < 8:
        raise ValueError("Image comparator requires at least eight voxels per axis")
    with np.load(directory / f"{row.study}.npz", allow_pickle=False) as raw:
        if int(raw["study"].item()) != row.study:
            raise ValueError("Raw volume key differs from study index")
        values = finite(raw["ct_hu"], "CT intensity")
    if values.ndim != 3:
        raise ValueError("Expected a three-dimensional CT array")
    tensor = torch.from_numpy(values).float().unsqueeze(0).unsqueeze(0)
    windowed = tensor.clamp(-200, 400)
    scaled = (windowed - 100) / 300
    return F.interpolate(scaled, size=shape, mode="trilinear", align_corners=False)[0]


def volume_batches(
    rows: list[Study],
    directory: Path,
    indexes: Int,
    batch_size: int,
    shape: tuple[int, int, int],
    device: torch.device,
) -> Iterator[tuple[Tensor, Tensor]]:
    for start in range(0, len(indexes), batch_size):
        batch = [rows[i] for i in indexes[start : start + batch_size]]
        target = torch.as_tensor(labels(batch), device=device)
        images = torch.stack([volume_tensor(directory, row, shape) for row in batch])
        yield images.to(device), target


def volume_statistics(
    model: VolumeComparator,
    rows: list[Study],
    directory: Path,
    batch_size: int,
    shape: tuple[int, int, int],
    device: torch.device,
) -> Outcomes:
    model.eval()
    indexes = np.arange(len(rows), dtype=np.int64)
    scores, observed = [], []
    with torch.no_grad():
        for images, target in volume_batches(rows, directory, indexes, batch_size, shape, device):
            scores.extend(model(images).sigmoid().tolist())
            observed.extend(target.tolist())
    return Outcomes.from_arrays(np.asarray(observed), np.asarray(scores))


def fit_volume(
    cases: ImageCases,
    directory: Path,
    destination: Path,
    protocol: Protocol,
    device: torch.device,
    shape: tuple[int, int, int] = (48, 48, 48),
    width: int = 16,
) -> dict[str, object]:
    opts = protocol.engineering
    rng = set_seed(opts.seed)
    model = VolumeComparator(width).to(device)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=protocol.paper.finetune_lr, weight_decay=opts.weight_decay
    )
    best = -1.0
    misses = 0
    selected_epoch = None
    for epoch in range(protocol.paper.finetune_epochs):
        indexes = rng.permutation(len(cases.training))
        for images, target in volume_batches(
            cases.training, directory, indexes, opts.supervised_batch, shape, device
        ):
            volume_training_step(model, images, target, optimiser)
        valid = volume_statistics(
            model, cases.validation, directory, opts.supervised_batch, shape, device
        )
        value = OperatingCurve.calculate(valid).pr_area()
        if value > best:
            best = value
            misses = 0
            selected_epoch = epoch + 1
            with atomic_binary(destination) as handle:
                torch.save(
                    {
                        "model": model.state_dict(),
                        "seed": opts.seed,
                        "shape": shape,
                        "width": width,
                        "epoch": selected_epoch,
                    },
                    handle,
                )
        else:
            misses += 1
        if misses >= opts.patience:
            break
    if selected_epoch is None:
        raise ValueError("Volume comparator did not produce a selected state")
    saved = torch.load(destination, weights_only=True, map_location=device)
    model.load_state_dict(saved["model"])
    scores = volume_statistics(
        model, cases.evaluation, directory, opts.supervised_batch, shape, device
    )
    summary = assess(
        Evaluated(cases.evaluation, scores.score),
        protocol.paper.decision_threshold,
        protocol.paper.bootstrap_replicates,
        opts.seed,
    )
    summary.update(comparator="volume_cnn", validation_auprc=best, selected_epoch=selected_epoch)
    return summary
