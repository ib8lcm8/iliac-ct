"""Spectral and local representations with relation-specific attention, section 4.9."""

import math

import torch
from torch import Tensor, nn

from .batching import Batch


def grouped_softmax(values: Tensor, group: Tensor, count: int) -> Tensor:
    if values.ndim != 1 or group.shape != values.shape:
        raise ValueError("Expected one attention weight per group index")
    maximum = values.new_full((count,), -torch.inf)
    maximum.scatter_reduce_(0, group, values.detach(), reduce="amax", include_self=True)
    unscaled = (values - maximum[group]).exp()
    total = values.new_zeros(count).index_add_(0, group, unscaled)
    return unscaled / total[group]


class ContactAttention(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width)
        self.geometry = nn.Sequential(nn.Linear(5, width), nn.SiLU(), nn.Linear(width, width))
        self.scale = math.sqrt(width)

    def forward(self, hidden: Tensor, source: Tensor, target: Tensor, attributes: Tensor) -> Tensor:
        n = len(hidden)
        shape = self.geometry(attributes)
        key = self.key(hidden[source]) + shape
        score = (self.query(hidden[target]) * key).sum(dim=-1) / self.scale
        weight = grouped_softmax(score, target, n)
        message = self.value(hidden[source]) + shape
        return hidden.new_zeros(hidden.shape).index_add_(0, target, message * weight[:, None])


class DrainageLayer(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.relations = nn.ModuleList([ContactAttention(width) for _ in range(3)])
        self.preference = nn.Linear(width, 3)
        self.update = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)

    def forward(self, hidden: Tensor, batch: Batch) -> Tensor:
        source, target = batch.edges
        preference = self.preference(hidden)
        available = torch.zeros_like(preference, dtype=torch.bool)
        messages = []
        for relation, layer in enumerate(self.relations):
            take = batch.kind == relation
            receive = target[take]
            available[receive, relation] = True
            messages.append(layer(hidden, source[take], receive, batch.attributes[take]))
        preference = preference.masked_fill(~available, torch.finfo(hidden.dtype).min)
        mixing = preference.softmax(dim=1) * available
        context = (torch.stack(messages, dim=1) * mixing.unsqueeze(-1)).sum(dim=1)
        updated: Tensor = self.norm(hidden + self.update(torch.cat((hidden, context), dim=1)))
        return updated


class VenousEncoder(nn.Module):
    def __init__(self, width: int, layers: int, modes: int) -> None:
        super().__init__()
        if min(width, layers, modes) <= 0:
            raise ValueError("Invalid encoder dimensions")
        self.measurements = nn.Sequential(nn.Linear(22, width), nn.LayerNorm(width))
        self.topology = nn.Linear(modes, width)
        self.bending = nn.Linear(3, width)
        self.balance = nn.Linear(3 * width, 2)
        self.layers = nn.ModuleList([DrainageLayer(width) for _ in range(layers)])

    def forward(self, batch: Batch) -> Tensor:
        measured = self.measurements(batch.features)
        spectral = self.topology(batch.geometry[:, :-3])
        bend = self.bending(batch.geometry[:, -3:])
        gate = self.balance(torch.cat((measured, spectral, bend), dim=1)).softmax(-1)
        h: Tensor = measured + gate[:, :1] * spectral + gate[:, 1:] * bend
        for layer in self.layers:
            h = layer(h, batch)
        return h
