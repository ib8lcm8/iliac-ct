"""CT-derived focal area deficit and segment extent in physical coordinates."""

from dataclasses import dataclass

import numpy as np

from .anatomy import cumulative_length, local_median
from .arrays import Float, Int, equally_long, integers, vector
from .topology import AnatomyGraph


@dataclass(frozen=True)
class Narrowing:
    path: int
    segment: int
    peak_node: int
    distal_mm: float
    proximal_mm: float
    minimum_ratio: float
    mean_ratio: float
    deficit_integral_mm: float

    @property
    def length_mm(self) -> float:
        return self.proximal_mm - self.distal_mm


def reference_profile(area: Float, neighbours: int) -> Float:
    values = vector(area, "sectional area")
    if np.any(values <= 0) or len(values) < 2:
        raise ValueError("Positive areas required for local reference calibre")
    return values / local_median(values, neighbours)


def crossing(arc_a: float, value_a: float, arc_b: float, value_b: float, cut: float) -> float:
    if arc_b <= arc_a or (value_a - cut) * (value_b - cut) > 0:
        raise ValueError("Calibre crossing must be bracketed by adjacent samples")
    if value_a == value_b:
        raise ValueError("Flat interval has no unique crossing")
    return arc_a + (arc_b - arc_a) * (cut - value_a) / (value_b - value_a)


def narrowing_runs(
    path: int, nodes: Int, arc: Float, ratio: Float, segment: Int, cut: float
) -> list[Narrowing]:
    ids = integers(nodes, "path nodes")
    section = integers(segment, "segment code")
    x = vector(arc, "arc coordinates")
    y = vector(ratio, "area ratio")
    equally_long(ids, x, y, section)
    if not 0 < cut < 1 or np.any(np.diff(x) <= 0) or np.any(y <= 0):
        raise ValueError("Invalid calibre profile or cutoff")
    active = np.flatnonzero(y <= cut)
    if not len(active):
        return []
    gap = np.diff(active) > 1
    new_segment = section[active[1:]] != section[active[:-1]]
    groups = np.split(active, np.flatnonzero(gap | new_segment) + 1)
    measurements = []
    for group in groups:
        first, last = int(group[0]), int(group[-1])
        x_samples = list(x[group])
        y_samples = list(y[group])
        if first > 0 and section[first - 1] == section[first] and y[first] < cut:
            left = crossing(x[first - 1], y[first - 1], x[first], y[first], cut)
            x_samples.insert(0, left)
            y_samples.insert(0, cut)
        if last + 1 < len(x) and section[last + 1] == section[last] and y[last] < cut:
            right = crossing(x[last], y[last], x[last + 1], y[last + 1], cut)
            x_samples.append(right)
            y_samples.append(cut)
        extent = x_samples[-1] - x_samples[0]
        integral = float(np.trapezoid(1 - np.asarray(y_samples), x_samples))
        mean = 1 - integral / extent if extent > 0 else float(y[first])
        peak = group[np.argmin(y[group])]
        measurements.append(
            Narrowing(
                path,
                int(section[first]),
                int(ids[peak]),
                float(x_samples[0]),
                float(x_samples[-1]),
                float(y[peak]),
                mean,
                integral,
            )
        )
    return measurements


def geometry_for_grade(graph: AnatomyGraph, cut: float = 0.75) -> tuple[float, float]:
    trunk = np.flatnonzero(graph.path_id == 0)
    order = trunk[np.argsort(graph.arc[trunk])]
    ratios = reference_profile(graph.raw[order, 0], 4)
    arc = cumulative_length(graph.xyz[order])
    lesions = narrowing_runs(0, order, arc, ratios, graph.segment[order], cut)
    if not lesions:
        return float(ratios.min()), 0.0
    focal = min(lesions, key=lambda r: (r.minimum_ratio, -r.length_mm, r.peak_node))
    return focal.minimum_ratio, focal.length_mm
