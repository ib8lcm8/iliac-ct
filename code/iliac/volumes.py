"""Measured graph preparation from physical CT, masks and anatomical annotations."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .anatomy import Grid, Plane, Surface, Voxel, cumulative_length, lumen_path
from .archive import Specimen, save_specimen
from .arrays import Bool, Float, Int, finite, integers, points
from .calibre import geometry_for_grade
from .cohorts import Study
from .sections import Intervals, MeasuredPath, Quality, measure_path
from .topology import Branch, build_graph


def voxel(values: np.ndarray) -> Voxel:
    v = integers(values, "voxel coordinates")
    if v.shape != (3,):
        raise ValueError("Voxel coordinates must have three components")
    return int(v[0]), int(v[1]), int(v[2])


def mask(values: np.ndarray, shape: tuple[int, ...]) -> Bool:
    if values.shape != shape or not np.isin(values, [0, 1]).all():
        raise ValueError("Expected a binary mask on the CT image grid")
    return values.astype(bool)


@dataclass(frozen=True)
class Scan:
    ct: Float
    grid: Grid
    lumen: Bool
    artery: Bool
    vertebra: Bool
    peripheral: Voxel
    confluence: Voxel
    arterial_axis: Float | None
    aortic_diameter_mm: float
    enhancement_hu: float
    motion_grade: int
    lumen_artery_ratio: float

    @classmethod
    def read(cls, archive: np.lib.npyio.NpzFile) -> "Scan":
        ct = finite(archive["ct_hu"], "CT intensity")
        if ct.ndim != 3 or min(ct.shape) < 2:
            raise ValueError("Expected a three-dimensional CT volume")
        grid = Grid(finite(archive["affine"], "voxel affine"))
        axis = (
            points(archive["arterial_axis"], "arterial axis", 2)
            if "arterial_axis" in archive
            else None
        )
        motion = integers(archive["motion_grade"], "motion grade").item()
        return cls(
            ct,
            grid,
            mask(archive["lumen"], ct.shape),
            mask(archive["artery"], ct.shape),
            mask(archive["vertebra"], ct.shape),
            voxel(archive["peripheral"]),
            voxel(archive["confluence"]),
            axis,
            float(archive["aortic_diameter_mm"].item()),
            float(archive["enhancement_hu"].item()),
            int(motion),
            float(archive["lumen_artery_ratio"].item()),
        )


def intervals(archive: np.lib.npyio.NpzFile, prefix: str) -> Intervals:
    boundaries = finite(archive[prefix + "_mm"], prefix)
    codes = integers(archive[prefix + "_codes"], prefix)
    return Intervals(boundaries, codes)


def annotate_sections(length: int, annotations: Int, venous: np.ndarray) -> Int:
    result = np.full(length, -1, dtype=np.int64)
    if annotations.ndim != 2 or annotations.shape[1] != 2:
        raise ValueError("Section adjudications need node index and binary label")
    ids, values = annotations.T
    if len(np.unique(ids)) != len(ids) or np.any((ids < 0) | (ids >= length)):
        raise ValueError("Invalid or repeated adjudicated node")
    if np.any(~venous[ids]) or np.any((values != 0) & (values != 1)):
        raise ValueError("Invalid venous annotation")
    result[ids] = values
    return result


def construct_study(source: Path, record: Study, plane: Plane, modes: int) -> Specimen:
    with np.load(source, allow_pickle=False) as contents:
        if int(contents["study"].item()) != record.study:
            raise ValueError("Volume and cohort index keys differ")
        image = Scan.read(contents)
        centreline = lumen_path(image.lumen, image.grid, image.peripheral, image.confluence)
        length = cumulative_length(centreline)[-1]
        qc = Quality(
            image.enhancement_hu, image.motion_grade, float(length), True, image.lumen_artery_ratio
        )
        failures = qc.reasons()
        if failures:
            raise ValueError("Review required for " + ", ".join(failures))
        artery = Surface.from_mask(image.artery, image.grid)
        spine = Surface.from_mask(image.vertebra, image.grid)

        def measure(curve: Float, name: str, lumen: Bool) -> MeasuredPath:
            return measure_path(
                image.ct,
                lumen,
                image.grid,
                curve,
                artery,
                spine,
                image.arterial_axis,
                intervals(contents, name + "segment"),
                intervals(contents, name + "landmark"),
                plane,
            )

        trunk = measure(centreline, "", image.lumen)
        branches = []
        if "attachments" in contents:
            attachments = integers(contents["attachments"], "collateral insertion sites")
            if attachments.ndim != 2 or attachments.shape[1] != 2:
                raise ValueError("Each collateral requires a parent path and attachment section")
            for i, (parent, attachment) in enumerate(attachments):
                prefix = f"branch_{i + 1}_"
                branch_lumen = mask(contents[prefix + "lumen"], image.ct.shape)
                curve = lumen_path(
                    branch_lumen,
                    image.grid,
                    voxel(contents[prefix + "distal"]),
                    voxel(contents[prefix + "proximal"]),
                )
                branches.append(
                    Branch(measure(curve, prefix, branch_lumen), int(parent), int(attachment))
                )
        graph = build_graph(trunk, branches, image.aortic_diameter_mm, modes)
        if "annotations" in contents:
            annotations = integers(contents["annotations"], "section adjudications")
            labels = annotate_sections(len(graph.xyz), annotations, graph.sections)
        else:
            labels = np.full(len(graph.xyz), -1, dtype=np.int64)
        supplied = ("area_ratio" in contents, "narrowing_mm" in contents)
        if supplied == (True, True):
            ratio = float(contents["area_ratio"].item())
            extent = float(contents["narrowing_mm"].item())
        elif supplied == (False, False):
            ratio, extent = geometry_for_grade(graph)
        else:
            raise ValueError("Supply both CT-derived severity inputs or neither")
        item = Specimen(record, graph, labels, ratio, extent)
    item.validate()
    return item


def prepare_archive(
    rows: list[Study], source: Path, destination: Path, plane: Plane, modes: int
) -> None:
    if source.resolve() == destination.resolve():
        raise ValueError("Raw volume and graph archives need distinct directories")
    for row in rows:
        if row.segmentation_failed:
            continue
        item = construct_study(source / f"{row.study}.npz", row, plane, modes)
        save_specimen(destination / f"{row.study}.npz", item)
