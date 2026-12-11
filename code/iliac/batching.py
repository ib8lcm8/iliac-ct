"""Disjoint unions of patient graphs with explicit section and outcome masks."""

from dataclasses import dataclass, fields

import numpy as np
import torch
from torch import Tensor

from .archive import Specimen
from .topology import LandmarkMedians


@dataclass(frozen=True)
class Batch:
    features: Tensor
    geometry: Tensor
    edges: Tensor
    kind: Tensor
    attributes: Tensor
    section: Tensor
    graph: Tensor
    patient: Tensor
    study: Tensor
    path: Tensor
    position: Tensor
    landmark: Tensor
    segment: Tensor
    label: Tensor
    grade: Tensor
    severity_inputs: Tensor
    node_label: Tensor

    def to(self, device: torch.device) -> "Batch":
        return Batch(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})

    @property
    def size(self) -> int:
        return len(self.label)


def pack(
    items: list[Specimen],
    medians: LandmarkMedians,
    excluded_relation: int | None = None,
    *,
    include_targets: bool = True,
) -> Batch:
    if not items:
        raise ValueError("Empty graph batch")
    if len({s.record.study for s in items}) != len(items):
        raise ValueError("Duplicate study in graph batch")
    graphs = [item.graph for item in items]
    sizes = [len(g.arc) for g in graphs]
    offsets = np.r_[0, np.cumsum(sizes)[:-1]]
    edges = np.concatenate(
        [
            np.stack((g.source + offset, g.target + offset))
            for g, offset in zip(graphs, offsets, strict=True)
        ],
        axis=1,
    )
    types = np.concatenate([g.relation for g in graphs])
    keep = (
        np.ones_like(types, dtype=bool) if excluded_relation is None else types != excluded_relation
    )
    sections = np.concatenate([g.sections for g in graphs])
    labels = [s.record.reference.outcome() for s in items] if include_targets else [None] * len(items)
    grades = [s.record.grade for s in items] if include_targets else [None] * len(items)
    node_labels = (
        np.concatenate([s.node_label for s in items])
        if include_targets
        else np.full(len(sections), -1, dtype=np.int64)
    )
    return Batch(
        torch.from_numpy(np.concatenate([medians.matrix(g) for g in graphs])).float(),
        torch.from_numpy(np.concatenate([g.shape for g in graphs])).float(),
        torch.from_numpy(edges[:, keep].copy()).long(),
        torch.from_numpy(types[keep]).long(),
        torch.from_numpy(np.concatenate([g.edge for g in graphs])[keep]).float(),
        torch.from_numpy(sections),
        torch.from_numpy(np.repeat(np.arange(len(items)), sizes)).long(),
        torch.tensor([s.record.subject for s in items]).long(),
        torch.tensor([s.record.study for s in items]).long(),
        torch.from_numpy(np.concatenate([g.path_id for g in graphs])).long(),
        torch.from_numpy(np.concatenate([g.arc for g in graphs])).float(),
        torch.from_numpy(np.concatenate([g.landmark for g in graphs])).long(),
        torch.from_numpy(np.concatenate([g.segment for g in graphs])).long(),
        torch.tensor([-1 if label is None else label for label in labels]).long(),
        torch.tensor([-1 if grade is None else grade for grade in grades]).long(),
        torch.tensor([[s.area_ratio, s.narrowing_mm] for s in items], dtype=torch.float32),
        torch.from_numpy(node_labels).long(),
    )
