"""Physical-space sampling of segmented venous CT, sections 4.7 and 4.8."""

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import product

import numpy as np
from numpy.typing import ArrayLike
from scipy import ndimage
from scipy.spatial import cKDTree

from .arrays import Bool, Float, finite, points, unit


@dataclass(frozen=True)
class Grid:
    affine: Float

    def __post_init__(self) -> None:
        a = finite(self.affine, "voxel affine")
        if a.shape != (4, 4) or not np.allclose(a[3], [0, 0, 0, 1]):
            raise ValueError("Expected a homogeneous voxel-to-mm transform")
        norms = np.linalg.norm(a[:3, :3], axis=0)
        if np.any(norms <= 0):
            raise ValueError("Degenerate voxel axes")
        axes = a[:3, :3] / norms
        if not np.allclose(axes.T @ axes, np.eye(3), atol=1e-6):
            raise ValueError("Regrid sheared acquisitions before measuring sections")

    @property
    def spacing(self) -> Float:
        return np.asarray(np.linalg.norm(self.affine[:3, :3], axis=0))

    def physical(self, index: Float) -> Float:
        return np.asarray(index @ self.affine[:3, :3].T + self.affine[:3, 3])

    def indices(self, world: Float) -> Float:
        rotation = self.affine[:3, :3]
        return np.asarray((world - self.affine[:3, 3]) @ np.linalg.inv(rotation).T)


def cumulative_length(curve: Float) -> Float:
    path = points(curve, "centreline", 2)
    step = np.linalg.norm(np.diff(path, axis=0), axis=1)
    if np.any(step == 0):
        raise ValueError("Adjacent centreline coordinates must differ")
    return np.asarray(np.r_[0.0, np.cumsum(step)], dtype=np.float64)


def resample(curve: Float, interval: float = 2.0) -> tuple[Float, Float]:
    if not np.isfinite(interval) or interval <= 0:
        raise ValueError("Spacing must be positive in millimetres")
    arc = cumulative_length(curve)
    location = np.arange(0.0, arc[-1] + 1e-8, interval)
    if len(location) < 2:
        raise ValueError("Centreline is shorter than one sampling interval")
    xyz = np.column_stack([np.interp(location, arc, dim) for dim in curve.T])
    return xyz, location


def plane_axes(tangents: Float) -> tuple[Float, Float]:
    tangent = unit(tangents)
    cardinal = np.eye(3)[np.argmin(np.abs(tangent), axis=1)]
    first = unit(np.cross(tangent, cardinal))
    second = unit(np.cross(tangent, first))
    return first, second


def tangents(curve: Float) -> Float:
    return unit(np.gradient(curve, axis=0))


def curvature(curve: Float, radius: int) -> Float:
    if radius < 1:
        raise ValueError("Curvature scale must be a positive sample count")
    arc = cumulative_length(curve)
    ids = np.arange(len(curve))
    left = np.maximum(0, ids - radius)
    right = np.minimum(len(ids) - 1, ids + radius)
    valid = (left < ids) & (ids < right)
    bends = np.zeros(len(curve))
    incoming = unit(curve[valid] - curve[left[valid]])
    outgoing = unit(curve[right[valid]] - curve[valid])
    angles = np.arccos(np.clip((incoming * outgoing).sum(1), -1, 1))
    bends[valid] = 2 * angles / (arc[right[valid]] - arc[left[valid]])
    return bends


def tortuosity(curve: Float, radius: int) -> Float:
    arc = cumulative_length(curve)
    if radius < 1:
        raise ValueError("Invalid tortuosity scale")
    ids = np.arange(len(curve))
    left = np.maximum(0, ids - radius)
    right = np.minimum(len(ids) - 1, ids + radius)
    chord = np.linalg.norm(curve[right] - curve[left], axis=1)
    if np.any(chord <= 0):
        raise ValueError("Closed local centreline interval")
    return np.asarray((arc[right] - arc[left]) / chord)


Voxel = tuple[int, int, int]


def lumen_path(mask: Bool, grid: Grid, distal: Voxel, confluence: Voxel) -> Float:
    if mask.ndim != 3 or distal == confluence:
        raise ValueError("A 3D lumen and distinct annotated endpoints are required")
    for end in (distal, confluence):
        if any(i < 0 or i >= size for i, size in zip(end, mask.shape, strict=True)):
            raise ValueError("Path endpoint outside image")
        if not mask[end]:
            raise ValueError("Path endpoint outside venous lumen")
    padded = np.pad(mask, 1)
    radius = ndimage.distance_transform_edt(padded, sampling=grid.spacing)[1:-1, 1:-1, 1:-1]
    offsets = [d for d in product(range(-1, 2), repeat=3) if any(d)]
    lengths = np.linalg.norm(np.asarray(offsets) * grid.spacing, axis=1)
    costs = {distal: 0.0}
    parents: dict[Voxel, Voxel] = {}
    frontier = [(0.0, distal)]
    while frontier:
        cost, here = heappop(frontier)
        if here == confluence:
            break
        if cost != costs[here]:
            continue
        for (dx, dy, dz), length in zip(offsets, lengths, strict=True):
            there = (here[0] + dx, here[1] + dy, here[2] + dz)
            if any(i < 0 or i >= size for i, size in zip(there, mask.shape, strict=True)):
                continue
            if not mask[there]:
                continue
            trial = cost + float(2 * length / (radius[here] + radius[there]))
            if trial < costs.get(there, np.inf):
                costs[there] = trial
                parents[there] = here
                heappush(frontier, (trial, there))
    if confluence not in parents:
        raise ValueError("Venous lumen is disconnected from the confluence")
    backward = [confluence]
    while backward[-1] != distal:
        backward.append(parents[backward[-1]])
    return grid.physical(np.asarray(backward[::-1], dtype=float))


@dataclass(frozen=True)
class Plane:
    half_width_mm: float = 18.0
    pixel_mm: float = 0.5

    def offsets(self) -> tuple[Float, Float]:
        if not 0 < self.pixel_mm <= self.half_width_mm:
            raise ValueError("Invalid cross-section field of view")
        n = int(np.ceil(self.half_width_mm / self.pixel_mm))
        ticks = self.pixel_mm * np.arange(-n, n + 1)
        return tuple(np.meshgrid(ticks, ticks, indexing="ij"))


@dataclass(frozen=True)
class Section:
    area: float
    perimeter: float
    major: float
    minor: float
    density: float
    dispersion: float

    @property
    def ellipticity(self) -> float:
        return self.major / self.minor


def measure_section(mask: Bool, intensity: Float, pixel: float) -> Section:
    if mask.ndim != 2 or mask.shape != intensity.shape or min(mask.shape) < 3 or pixel <= 0:
        raise ValueError("Invalid cross-section samples")
    labelled, _ = ndimage.label(mask)
    component = labelled[mask.shape[0] // 2, mask.shape[1] // 2]
    if component == 0:
        raise ValueError("Centreline lies outside sampled cross-section")
    selected = labelled == component
    if selected[[0, -1], :].any() or selected[:, [0, -1]].any():
        raise ValueError("Cross-section extends beyond sampling window")
    xy = np.argwhere(selected) * pixel
    covariance = np.cov(xy.T, bias=True) if len(xy) > 1 else np.zeros((2, 2))
    moments = np.linalg.eigvalsh(covariance) + pixel * pixel / 12
    minor, major = 4 * np.sqrt(moments)
    boundary = np.count_nonzero(np.diff(selected, axis=0)) + np.count_nonzero(
        np.diff(selected, axis=1)
    )
    values = finite(intensity[selected], "intraluminal HU")
    return Section(
        len(xy) * pixel**2,
        boundary * pixel,
        float(major),
        float(minor),
        float(values.mean()),
        float(values.std()),
    )


def scan_sections(image: Float, lumen: Bool, grid: Grid, curve: Float, plane: Plane) -> list[Section]:
    if image.shape != lumen.shape or image.ndim != 3:
        raise ValueError("CT and venous lumen must share a 3D grid")
    u, v = plane.offsets()
    axes, ortho = plane_axes(tangents(curve))
    records = []
    for xyz, first, second in zip(curve, axes, ortho, strict=True):
        world = xyz + u[..., None] * first + v[..., None] * second
        coords = grid.indices(world).transpose(2, 0, 1)
        contour = ndimage.map_coordinates(lumen, coords, order=0, mode="constant")
        hu = ndimage.map_coordinates(image, coords, order=1, mode="constant", cval=np.nan)
        records.append(measure_section(contour, hu, plane.pixel_mm))
    return records


@dataclass(frozen=True)
class Surface:
    coordinates: Float
    tree: cKDTree

    @classmethod
    def from_mask(cls, mask: Bool, grid: Grid) -> "Surface | None":
        if mask.ndim != 3:
            raise ValueError("A surface requires a 3D mask")
        if not mask.any():
            return None
        rim = mask & ~ndimage.binary_erosion(mask)
        coords = grid.physical(np.argwhere(rim).astype(float))
        return cls(coords, cKDTree(coords))

    def nearest(self, centres: Float) -> tuple[Float, Float]:
        distance, index = self.tree.query(centres)
        return np.asarray(distance), self.coordinates[index]


def local_median(values: ArrayLike, neighbours: int = 4) -> Float:
    data = np.asarray(values, dtype=float)
    if data.ndim not in (1, 2) or len(data) < 2 or neighbours < 1:
        raise ValueError("Adjacent measurements required")
    result = np.empty_like(data)
    indexes = np.arange(len(data))
    for i in indexes:
        others = indexes[indexes != i]
        chosen = others[np.argsort(np.abs(others - i), kind="stable")[:neighbours]]
        result[i] = np.median(data[chosen], axis=0)
    return result
