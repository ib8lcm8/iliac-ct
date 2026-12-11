"""Patient, cross-section, and ordered severity objectives, section 4.10."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .batching import Batch
from .encoder import VenousEncoder, grouped_softmax


@dataclass(frozen=True)
class Readout:
    patient: Tensor
    node: Tensor
    ordinal: Tensor
    contribution: Tensor


class GraphStudy(nn.Module):
    def __init__(self, width: int, layers: int, modes: int) -> None:
        super().__init__()
        self.encoder = VenousEncoder(width, layers, modes)
        self.pool_weight = nn.Sequential(nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))
        self.patient = nn.Linear(width, 1)
        self.section = nn.Linear(width, 2)
        self.severity = nn.Linear(2, 1)
        self.first_cut = nn.Parameter(torch.zeros(()))
        self.cut_gap = nn.Parameter(torch.zeros(()))

    def forward(self, batch: Batch) -> Readout:
        hidden = self.encoder(batch)
        mask = batch.section
        index = batch.graph[mask]
        venous = hidden[mask]
        weights = grouped_softmax(self.pool_weight(venous).flatten(), index, batch.size)
        pooled = hidden.new_zeros((batch.size, hidden.shape[1])).index_add_(
            0, index, venous * weights[:, None]
        )
        contribution = hidden.new_zeros(len(hidden))
        contribution[mask] = (venous @ self.patient.weight.T).flatten() * weights
        ordinal_score = self.severity(batch.severity_inputs)
        cuts = torch.stack((self.first_cut, self.first_cut + F.softplus(self.cut_gap)))
        return Readout(
            self.patient(pooled).flatten(), self.section(hidden), ordinal_score - cuts, contribution
        )


@dataclass(frozen=True)
class Losses:
    total: Tensor
    patient: Tensor
    node: Tensor
    grade: Tensor


def composite_loss(result: Readout, batch: Batch, segment_head: bool = True) -> Losses:
    patient = batch.label >= 0
    if not patient.any():
        raise ValueError("Supervised training needs a catheter reference")
    patient_loss = F.binary_cross_entropy_with_logits(
        result.patient[patient], batch.label[patient].float()
    )
    labelled = batch.section & (batch.node_label >= 0)
    node = patient_loss.new_zeros(())
    if segment_head and labelled.any():
        node = F.cross_entropy(result.node[labelled], batch.node_label[labelled])
    known = batch.grade >= 0
    grade = patient_loss.new_zeros(())
    if known.any():
        thresholds = torch.arange(2, device=batch.grade.device)
        targets = batch.grade[known, None] > thresholds
        grade = F.binary_cross_entropy_with_logits(result.ordinal[known], targets.float())
    return Losses(patient_loss + 0.5 * node + 0.3 * grade, patient_loss, node, grade)


def grade_distribution(logits: Tensor) -> Tensor:
    if logits.ndim != 2 or logits.size(1) != 2 or (logits[:, 1] > logits[:, 0]).any():
        raise ValueError("Expected ordered logits at two cutpoints")
    upper = logits.sigmoid()
    return torch.stack((1 - upper[:, 0], upper[:, 0] - upper[:, 1], upper[:, 1]), 1)
