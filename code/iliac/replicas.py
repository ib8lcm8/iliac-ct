"""Shard a logical supervised graph batch while preserving all three loss denominators."""

import os
from collections.abc import Iterator
from contextlib import contextmanager

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel

from .batching import Batch
from .objectives import GraphStudy, composite_loss


def active() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


@contextmanager
def training_group(device: torch.device) -> Iterator[torch.device]:
    size = int(os.environ.get("WORLD_SIZE", "1"))
    if size <= 1 or active():
        yield device
        return
    if device.type == "cuda":
        ordinal = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(ordinal)
        device = torch.device("cuda", ordinal)
    dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        yield device
    finally:
        dist.destroy_process_group()


class LocalObjective(nn.Module):
    def __init__(self, study: GraphStudy, segment_head: bool) -> None:
        super().__init__()
        self.study = study
        self.segment_head = segment_head

    def forward(self, batch: Batch, weights: Tensor) -> Tensor:
        result = self.study(batch)
        parts = composite_loss(result, batch, self.segment_head)
        return (
            weights[0] * parts.patient
            + 0.5 * weights[1] * parts.node
            + 0.3 * weights[2] * parts.grade
        )


def replica_objective(
    study: GraphStudy, segment_head: bool, device: torch.device
) -> DistributedDataParallel:
    arguments = [device.index] if device.type == "cuda" and device.index is not None else None
    return DistributedDataParallel(
        LocalObjective(study, segment_head), device_ids=arguments, find_unused_parameters=True
    )


def loss_weights(batch: Batch, participates: bool) -> Tensor:
    counts = torch.stack(
        (
            (batch.label >= 0).sum(),
            (batch.section & (batch.node_label >= 0)).sum(),
            (batch.grade >= 0).sum(),
        )
    ).to(dtype=torch.float64)
    if not participates:
        counts.zero_()
    global_counts = counts.clone()
    dist.all_reduce(global_counts, op=dist.ReduceOp.SUM)
    return (counts * dist.get_world_size() / global_counts.clamp_min(1)).float()


def mean_objective(local: Tensor) -> float:
    value = local.detach().clone()
    dist.all_reduce(value, op=dist.ReduceOp.SUM)
    return float(value / dist.get_world_size())
