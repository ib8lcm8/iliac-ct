"""Typed directed graphs and centreline encoding, sections 4.8 and 4.9."""

from dataclasses import dataclass

import numpy as np

from .anatomy import curvature, local_median
from .arrays import Float, Int, finite, integers, points
from .sections import MeasuredPath, Relation, Tissue


@dataclass(frozen=True)
class Branch:
    path: MeasuredPath
    parent_path: int
    attachment: int


@dataclass(frozen=True)
class AnatomyGraph:
    xyz: Float
    raw: Float
    normal: Float
    shape: Float
    arc: Float
    path_id: Int
    tissue: Int
    landmark: Int
    segment: Int
    source: Int
    target: Int
    relation: Int
    edge: Float
    diameter: float

    @property
    def sections(self) -> np.ndarray:
        return self.tissue <= Tissue.BRANCH

    def validate(self) -> None:
        n = len(points(self.xyz, "graph coordinates", 2))
        if not np.isfinite(self.diameter) or self.diameter <= 0:
            raise ValueError("A positive aortic diameter is required")
        for name in ("tissue", "landmark", "segment", "path_id"):
            if integers(getattr(self, name), name).shape != (n,):
                raise ValueError(f"Node attribute length differs for {name}")
        if np.any((self.tissue < 0) | (self.tissue > 3)) or not (self.tissue == Tissue.TRUNK).any():
            raise ValueError("Unknown tissue or missing trunk")
        if self.raw.shape != (n, 12) or self.normal.shape != (n, 12):
            raise ValueError("Invalid section measurements")
        known = np.r_[0:9, 11]
        if not np.isfinite(self.raw[:, known]).all() or not np.isfinite(self.normal[:, known]).all():
            raise ValueError("Only landmark measurements may be missing")
        if np.isinf(self.raw).any() or np.isinf(self.normal).any():
            raise ValueError("Unbounded section measurement")
        if (
            not np.isfinite(self.arc).all()
            or self.arc.shape != (n,)
            or np.any((self.arc < 0) | (self.arc > 1))
        ):
            raise ValueError("Invalid normalised arc coordinate")
        if self.shape.ndim != 2 or self.shape.shape[0] != n or not np.isfinite(self.shape).all():
            raise ValueError("Invalid structural descriptors")
        count = len(self.source)
        for name in ("source", "target", "relation"):
            if integers(getattr(self, name), name).shape != (count,):
                raise ValueError("Invalid edge index")
        if (
            count == 0
            or min(self.source.min(), self.target.min()) < 0
            or max(self.source.max(), self.target.max()) >= n
        ):
            raise ValueError("Edge endpoints outside graph")
        if np.any(self.source == self.target) or np.any((self.relation < 0) | (self.relation > 2)):
            raise ValueError("Invalid anatomical relation")
        if self.edge.shape != (count, 5) or not np.isfinite(self.edge).all():
            raise ValueError("Invalid edge quantities")
        triples = np.column_stack((self.source, self.target, self.relation))
        if len(np.unique(triples, axis=0)) != count:
            raise ValueError("Duplicate anatomical edge")
        chain = self.relation == Relation.DRAINAGE
        a, b = self.source[chain], self.target[chain]
        if np.any(self.path_id[a] != self.path_id[b]) or np.any(self.arc[a] >= self.arc[b]):
            raise ValueError("Drainage edges must follow increasing arc on the same path")
        surface = self.relation == Relation.COMPRESSION
        if np.any(self.sections[self.source[surface]]) or np.any(
            ~self.sections[self.target[surface]]
        ):
            raise ValueError("Surface contacts must deliver context to a venous node")


def path_spectrum(length: int, modes: int) -> Float:
    if length < 2 or modes < 1:
        raise ValueError("Invalid spectral dimensions")
    order = np.arange(1, min(length, modes + 1))
    position = (np.arange(length) + 0.5)[:, None]
    modes_on_path = np.sqrt(2 / length) * np.cos(np.pi * position * order / length)
    return np.pad(modes_on_path, ((0, 0), (0, modes - len(order))))


def normalise_path(raw: Float) -> Float:
    result = np.zeros_like(raw)
    for column in range(raw.shape[1]):
        series = raw[:, column]
        if np.isnan(series).all():
            result[:, column] = np.nan
            continue
        if not np.isfinite(series).all():
            raise ValueError("A landmark must be measured over a complete path or marked absent")
        median = local_median(series)
        np.divide(series, median, out=result[:, column], where=np.abs(median) > 1e-8)
        fallback = np.abs(median) <= 1e-8
        result[fallback, column] = series[fallback]
    return result


def build_graph(
    trunk: MeasuredPath, branches: list[Branch], diameter: float, modes: int = 8
) -> AnatomyGraph:
    paths = [trunk, *(branch.path for branch in branches)]
    offsets = np.r_[0, np.cumsum([len(path.xyz) for path in paths])]
    xyz = list(np.concatenate([p.xyz for p in paths]))
    raw = list(np.concatenate([p.features for p in paths]))
    normal = list(np.concatenate([normalise_path(p.features) for p in paths]))
    arc = list(np.concatenate([p.arc / p.arc[-1] for p in paths]))
    segment = list(np.concatenate([p.segment for p in paths]))
    landmark = list(np.concatenate([p.landmark for p in paths]))
    path_ids: list[int] = np.repeat(np.arange(len(paths)), np.diff(offsets)).tolist()
    tissue = [int(Tissue.TRUNK if i == 0 else Tissue.BRANCH) for i in path_ids]
    descriptors: list[Float] = []
    connections: list[tuple[int, int, int]] = []
    attributes: list[list[float]] = []
    depths = [0]
    for i, path in enumerate(paths):
        n = len(path.xyz)
        base = int(offsets[i])
        spectrum = path_spectrum(n, modes)
        bends = np.column_stack([curvature(path.xyz, k) for k in (1, 2, 4)])
        descriptors.extend(np.column_stack((spectrum, bends)))
        for j in range(n - 1):
            connections.append((base + j, base + j + 1, Relation.DRAINAGE))
            attributes.append([path.arc[j + 1] - path.arc[j], path.features[j, 8], 0, 0, 0])
        if i:
            branch = branches[i - 1]
            if not 0 <= branch.parent_path < i:
                raise ValueError("Branches must follow their parent in the archive")
            parent = paths[branch.parent_path]
            if depths[branch.parent_path] >= 2 or not 0 <= branch.attachment < len(parent.xyz):
                raise ValueError("Invalid first- or second-order collateral attachment")
            depths.append(depths[branch.parent_path] + 1)
            target = int(offsets[branch.parent_path]) + branch.attachment
            connections.append((base + n - 1, target, Relation.COLLATERAL))
            gap = np.linalg.norm(path.xyz[-1] - parent.xyz[branch.attachment])
            attributes.append([float(gap), path.features[-1, 8], 0, 0, 0])
    for i, path in enumerate(paths):
        for contact in path.contacts:
            for j, point in enumerate(contact.coordinates):
                idx = len(xyz)
                xyz.append(point)
                tissue.append(int(contact.tissue))
                raw.append(np.zeros(12))
                normal.append(np.zeros(12))
                descriptors.append(np.zeros(modes + 3))
                path_ids.append(-1)
                arc.append(0.0)
                segment.append(-1)
                landmark.append(-1)
                angle = path.axis_angle[j]
                connections.append((idx, int(offsets[i]) + j, Relation.COMPRESSION))
                attributes.append(
                    [
                        0,
                        0,
                        contact.distance[j],
                        angle if np.isfinite(angle) else 0,
                        float(np.isnan(angle)),
                    ]
                )
    source, target, relation = np.asarray(connections, dtype=np.int64).T
    graph = AnatomyGraph(
        np.asarray(xyz),
        np.asarray(raw),
        np.asarray(normal),
        np.asarray(descriptors),
        np.asarray(arc),
        np.asarray(path_ids),
        np.asarray(tissue),
        np.asarray(landmark),
        np.asarray(segment),
        source,
        target,
        relation,
        np.asarray(attributes),
        diameter,
    )
    graph.validate()
    return graph


@dataclass(frozen=True)
class LandmarkMedians:
    normal: Float
    distance: Float

    @classmethod
    def fit(cls, graphs: list[AnatomyGraph]) -> "LandmarkMedians":
        if not graphs:
            raise ValueError("Training graphs required for landmark imputation")
        values = []
        for field in ("normal", "raw"):
            rows = np.concatenate([getattr(g, field)[g.sections, 9:11] for g in graphs])
            if np.any(~np.isfinite(rows).any(axis=0)):
                raise ValueError("No visible training landmarks for median estimation")
            values.append(np.nanmedian(rows, axis=0))
        return cls(*values)

    def matrix(self, graph: AnatomyGraph) -> Float:
        normal = graph.normal.copy()
        distance = graph.raw[:, 9:11]
        missing = np.isnan(distance)
        normal[:, 9:11] = np.where(missing, self.normal, normal[:, 9:11])
        restored = np.where(missing, self.distance, distance)
        tissue = np.eye(len(Tissue))[graph.tissue]
        return finite(
            np.column_stack((normal, restored, restored / graph.diameter, missing, tissue)),
            "model features",
        )
