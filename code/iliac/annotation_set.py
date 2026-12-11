"""Prepare development-only manual masks and the independent annotation assessment."""

import json
import os
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .anatomy import Grid
from .arrays import Float, Int, finite, integers
from .cohorts import Study
from .segmentation import AnnotationCase, compare_masks, five_folds

LABELS = {
    "background": 0,
    "iliofemoral_lumen": 1,
    "aorta": 2,
    "common_iliac_artery": 3,
    "vertebral_body": 4,
    "psoas": 5,
}


@dataclass(frozen=True)
class AnnotatedCT:
    values: Float
    anatomy: Int
    grid: Grid

    @classmethod
    def read(cls, source: Path, row: Study) -> "AnnotatedCT":
        with np.load(source / f"{row.study}.npz", allow_pickle=False) as contents:
            if int(contents["study"].item()) != row.study:
                raise ValueError("Annotation archive key differs from the cohort index")
            values = finite(contents["ct_hu"], "CT intensity")
            anatomy = integers(contents["anatomy_labels"], "manual delineations")
            grid = Grid(finite(contents["affine"], "voxel orientation"))
        if values.ndim != 3 or anatomy.shape != values.shape or min(values.shape) < 2:
            raise ValueError("CT and annotation arrays must occupy the same 3D grid")
        if not np.isin(anatomy, list(LABELS.values())).all() or not np.any(anatomy == 1):
            raise ValueError("Unknown anatomical label or empty venous annotation")
        return cls(values, anatomy, grid)

    def write_pair(self, images: Path, labels: Path, case: str) -> None:
        nifti = import_module("nibabel")
        for array, destination in (
            (self.values.astype(np.float32), images / f"{case}_0000.nii.gz"),
            (self.anatomy.astype(np.uint8), labels / f"{case}.nii.gz"),
        ):
            volume = nifti.Nifti1Image(array, self.grid.affine)
            volume.header.set_xyzt_units("mm")
            volume.set_qform(self.grid.affine, code=1)
            volume.set_sform(self.grid.affine, code=1)
            nifti.save(volume, destination)


def segmentation_partitions(
    rows: list[Study], held_annotation_cases: set[int]
) -> tuple[list[Study], list[Study]]:
    if not rows or len({r.study for r in rows}) != len(rows):
        raise ValueError("Manual annotations require distinct studies")
    if any(r.arm != "development" for r in rows):
        raise ValueError("Segmentation preparation requires development annotations only")
    annotated_ids = {r.study for r in rows}
    if not held_annotation_cases or not held_annotation_cases <= annotated_ids:
        raise ValueError("Identify the independent held-out annotations explicitly")
    held_subjects = {r.subject for r in rows if r.study in held_annotation_cases}
    reserved = [r for r in rows if r.subject in held_subjects]
    fitting = [r for r in rows if r.subject not in held_subjects]
    if len({r.subject for r in fitting}) < 5:
        raise ValueError("Insufficient fitting subjects after reserving the annotation assessment")
    return fitting, reserved


def materialise_annotations(
    rows: list[Study],
    reserved: set[int],
    source: Path,
    raw_root: Path,
    dataset_number: int,
    seed: int,
) -> dict[str, int | str]:
    if dataset_number not in range(1, 1000):
        raise ValueError("nnU-Net dataset numbers must use three digits")
    training, held = segmentation_partitions(rows, reserved)
    dataset_name = f"Dataset{dataset_number:03d}_IliofemoralAnatomy"
    destination = raw_root / dataset_name
    raw_root.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError("The nnU-Net training dataset already exists")
    with TemporaryDirectory(dir=raw_root) as staging:
        root = Path(staging) / dataset_name
        image_dir = root / "imagesTr"
        mask_dir = root / "labelsTr"
        image_dir.mkdir(parents=True)
        mask_dir.mkdir()
        cases = []
        for row in training:
            case = f"{row.study:08d}"
            AnnotatedCT.read(source, row).write_pair(image_dir, mask_dir, case)
            cases.append(AnnotationCase(case, row.subject))
        metadata = {
            "channel_names": {"0": "CT"},
            "labels": LABELS,
            "numTraining": len(cases),
            "file_ending": ".nii.gz",
        }
        (root / "dataset.json").write_text(json.dumps(metadata, indent=2) + "\n")
        (root / "splits_final.json").write_text(json.dumps(five_folds(cases, seed), indent=2) + "\n")
        os.rename(root, destination)
    return {
        "dataset": dataset_name,
        "training_volumes": len(training),
        "reserved_volumes": len(held),
        "independent_folds": 5,
    }


def compare_annotation_set(
    rows: list[Study], reserved: set[int], source: Path, estimates: Path
) -> dict[str, object]:
    _, held = segmentation_partitions(rows, reserved)
    results: dict[str, list[float]] = {name: [] for name in LABELS if name != "background"}
    regions: dict[str, list[float]] = {"iliac": [], "below_inguinal_ligament": []}
    regional_denominators = {name: 0 for name in regions}
    for row in held:
        manual = AnnotatedCT.read(source, row)
        with np.load(estimates / f"{row.study}.npz", allow_pickle=False) as file:
            if int(file["study"].item()) != row.study:
                raise ValueError("Held-out mask and reference study keys differ")
            predicted = integers(file["segmentation"], "estimated anatomy")
            if (
                not np.allclose(file["affine"], manual.grid.affine)
                or predicted.shape != manual.anatomy.shape
            ):
                raise ValueError("Held-out masks occupy different physical coordinates")
            if not np.isin(predicted, list(LABELS.values())).all():
                raise ValueError("Unknown tissue label in held-out estimate")
        for name, code in LABELS.items():
            if code:
                overlap = compare_masks(
                    manual.anatomy == code, predicted == code, manual.grid.spacing
                )
                if overlap.dice is not None:
                    results[name].append(overlap.dice)
        with np.load(source / f"{row.study}.npz", allow_pickle=False) as archive:
            if "lumen_region" not in archive:
                continue
            region = integers(archive["lumen_region"], "evaluation territory")
            if region.shape != predicted.shape or not np.isin(region, [0, 1, 2]).all():
                raise ValueError("Invalid segmentation evaluation territory")
        for index, name in enumerate(regions, start=1):
            roi = region == index
            if roi.any():
                regional_denominators[name] += 1
                overlap = compare_masks(
                    (manual.anatomy == 1) & roi, (predicted == 1) & roi, manual.grid.spacing
                )
                if overlap.dice is not None:
                    regions[name].append(overlap.dice)

    def summarise(group: dict[str, list[float]]) -> dict[str, object]:
        return {
            name: {"evaluable": len(values), "mean_dice": float(np.mean(values)) if values else None}
            for name, values in group.items()
        }

    return {
        "held_out_annotations": len(held),
        "tissue": summarise(results),
        "venous_regions": summarise(regions),
        "supplied_territories": regional_denominators,
    }
