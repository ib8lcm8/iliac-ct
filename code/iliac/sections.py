"""Measured sections, surface contacts and quality review, sections 4.7–4.8."""

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from .anatomy import (
    Grid,
    Plane,
    Surface,
    curvature,
    resample,
    scan_sections,
    tangents,
    tortuosity,
)
from .arrays import Bool, Float, Int, finite, integers, points, unit


class Relation(IntEnum):
    DRAINAGE = 0
    COLLATERAL = 1
    COMPRESSION = 2


class Tissue(IntEnum):
    TRUNK = 0
    BRANCH = 1
    ARTERY = 2
    VERTEBRA = 3


MEASUREMENTS = (
    "area_mm2",
    "perimeter_mm",
    "major_axis_mm",
    "minor_axis_mm",
    "ellipticity",
    "mean_hu",
    "sd_hu",
    "curvature_per_mm",
    "tortuosity",
    "arterial_distance_mm",
    "vertebral_distance_mm",
    "equivalent_diameter_mm",
)


@dataclass(frozen=True)
class Quality:
    enhancement_hu: float
    motion: int
    length_mm: float
    reaches_confluence: bool
    lumen_artery_ratio: float

    def reasons(self) -> tuple[str, ...]:
        finite([self.enhancement_hu, self.length_mm, self.lumen_artery_ratio], "QC")
        if self.motion not in range(4) or min(self.length_mm, self.lumen_artery_ratio) < 0:
            raise ValueError("Invalid motion grade, length or lumen/artery ratio")
        rules = {
            "low_enhancement": self.enhancement_hu < 60,
            "motion": self.motion >= 3,
            "short_lumen": self.length_mm < 40,
            "disconnect": not self.reaches_confluence,
            "lumen_artery_ratio": self.lumen_artery_ratio > 3,
        }
        return tuple(name for name, failed in rules.items() if failed)


@dataclass(frozen=True)
class Contact:
    coordinates: Float
    distance: Float
    tissue: Tissue


@dataclass(frozen=True)
class MeasuredPath:
    xyz: Float
    arc: Float
    features: Float
    contacts: tuple[Contact, ...]
    axis_angle: Float
    segment: Int
    landmark: Int

    def __post_init__(self) -> None:
        n = len(points(self.xyz, "drainage path", 2))
        if self.arc.shape != (n,) or self.arc[0] != 0 or not np.all(np.diff(self.arc) > 0):
            raise ValueError("Arc coordinate must increase from the distal endpoint")
        if self.features.shape != (n, len(MEASUREMENTS)):
            raise ValueError("Section measurement schema mismatch")
        if np.isinf(self.features).any() or not np.isfinite(self.features[:, :9]).all():
            raise ValueError("Invalid measured cross-section")
        if not np.isfinite(self.features[:, 11]).all() or np.any(self.features[:, 0] <= 0):
            raise ValueError("Invalid calibre")
        for name, values in (("segment", self.segment), ("landmark", self.landmark)):
            if integers(values, name).shape != (n,) or np.any(values < 0):
                raise ValueError(f"Invalid {name} code per section")
        if self.axis_angle.shape != (n,) or np.isinf(self.axis_angle).any():
            raise ValueError("Invalid arterial axis angles")


def label_positions(arc: Float, boundaries: Float, codes: Int) -> Int:
    if boundaries.ndim != 1 or np.any(np.diff(boundaries) <= 0):
        raise ValueError("Interval boundaries must be ordered")
    if len(codes) != len(boundaries) + 1 or codes.ndim != 1:
        raise ValueError("One code is required for each anatomical interval")
    if not np.isfinite(boundaries).all() or np.any((boundaries <= 0) | (boundaries > arc[-1])):
        raise ValueError("Anatomical boundary outside the centreline")
    return codes[np.searchsorted(boundaries, arc, side="right")]


@dataclass(frozen=True)
class Intervals:
    boundaries: Float
    codes: Int

    def assign(self, arc: Float) -> Int:
        return label_positions(arc, self.boundaries, self.codes)


def measure_path(
    image: Float,
    lumen: Bool,
    grid: Grid,
    curve: Float,
    artery: Surface | None,
    vertebra: Surface | None,
    arterial_axis: Float | None,
    segments: Intervals,
    landmarks: Intervals,
    plane: Plane,
) -> MeasuredPath:
    xyz, arc = resample(curve)
    readings = scan_sections(image, lumen, grid, xyz, plane)
    contacts = []
    distances = []
    for surface, tissue in ((artery, Tissue.ARTERY), (vertebra, Tissue.VERTEBRA)):
        if surface is None:
            distances.append(np.full(len(xyz), np.nan))
            continue
        distance, neighbour = surface.nearest(xyz)
        distances.append(distance)
        contacts.append(Contact(neighbour, distance, tissue))
    angle = np.full(len(xyz), np.nan)
    if arterial_axis is not None:
        axis = points(arterial_axis, "arterial centreline", 2)
        from scipy.spatial import cKDTree

        _, near = cKDTree(axis).query(xyz)
        product = (tangents(xyz) * unit(np.gradient(axis, axis=0))[near]).sum(1)
        angle = np.arccos(np.clip(np.abs(product), 0, 1))
    area = np.array([s.area for s in readings])
    features = np.column_stack(
        (
            area,
            [s.perimeter for s in readings],
            [s.major for s in readings],
            [s.minor for s in readings],
            [s.ellipticity for s in readings],
            [s.density for s in readings],
            [s.dispersion for s in readings],
            curvature(xyz, 1),
            tortuosity(xyz, 2),
            *distances,
            2 * np.sqrt(area / np.pi),
        )
    )
    return MeasuredPath(
        xyz, arc, features, tuple(contacts), angle, segments.assign(arc), landmarks.assign(arc)
    )
