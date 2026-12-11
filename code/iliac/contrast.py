"""Anatomical correspondence sampling and the cosine partition function, equation 1."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .arrays import Int
from .batching import Batch
from .sections import Relation

FAMILIES = ("reconstruction", "position", "flow")


@dataclass(frozen=True)
class PairSet:
    anchors: Int
    partners: Int
    alternatives: Int
    family: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.anchors)


class Correspondences:
    def __init__(self, batch: Batch, tolerance: float) -> None:
        if not 0 <= tolerance < 1:
            raise ValueError("Position tolerance must be in normalised arc units")
        self.tolerance = tolerance
        self.position = batch.position.detach().cpu().numpy()
        self.landmark = batch.landmark.detach().cpu().numpy()
        group = batch.graph.detach().cpu().numpy()
        self.subject = batch.patient.detach().cpu().numpy()[group]
        self.acquisition = batch.study.detach().cpu().numpy()[group]
        self.section = np.flatnonzero(batch.section.detach().cpu().numpy())
        self.by_landmark: dict[int, list[int]] = defaultdict(list)
        for node in self.section:
            self.by_landmark[int(self.landmark[node])].append(int(node))
        self.ordered: dict[int, Int] = {}
        self.locations: dict[int, np.ndarray] = {}
        for code, indexes in self.by_landmark.items():
            ids = np.asarray(indexes)
            ordered = ids[np.argsort(self.position[ids], kind="stable")]
            self.ordered[code] = ordered
            self.locations[code] = self.position[ordered]
        self.downstream: dict[int, list[int]] = defaultdict(list)
        edge = batch.edges[:, batch.kind == Relation.DRAINAGE].detach().cpu().numpy()
        segments = batch.segment.detach().cpu().numpy()
        for a, b in edge.T:
            if segments[a] == segments[b]:
                self.downstream[int(a)].append(int(b))

    def matches(self, node: int) -> Int:
        key = int(self.landmark[node])
        position = self.position[node]
        lower = np.searchsorted(self.locations[key], position - self.tolerance, side="left")
        upper = np.searchsorted(self.locations[key], position + self.tolerance, side="right")
        return self.ordered[key][lower:upper]

    def positives(self, node: int, family: str, matches: Int) -> Int:
        if family == "flow":
            return np.asarray(self.downstream[node], dtype=np.int64)
        if family == "reconstruction":
            allowed = (self.subject[matches] == self.subject[node]) & (
                self.acquisition[matches] != self.acquisition[node]
            )
        elif family == "position":
            allowed = self.subject[matches] != self.subject[node]
        else:
            raise ValueError("Unknown anatomical positive family")
        return np.asarray(matches[allowed], dtype=np.int64)

    def negatives(self, node: int) -> Int:
        different_person = self.subject[self.section] != self.subject[node]
        different_position = (
            np.abs(self.position[self.section] - self.position[node]) > self.tolerance
        )
        different_landmark = self.landmark[self.section] != self.landmark[node]
        return np.asarray(
            self.section[different_person & (different_position | different_landmark)], dtype=np.int64
        )


def sample_pairs(
    batch: Batch,
    rng: np.random.Generator,
    families: tuple[str, ...],
    tolerance: float,
    negatives: int,
) -> PairSet:
    if (
        negatives < 1
        or not families
        or len(set(families)) != len(families)
        or not set(families) <= set(FAMILIES)
    ):
        raise ValueError("Invalid positive families or negative count")
    lookup = Correspondences(batch, tolerance)
    references = []
    partners = []
    alternatives = []
    names = []
    for node in lookup.section:
        close = lookup.matches(int(node))
        selected = {}
        for family in families:
            candidates = lookup.positives(int(node), family, close)
            if len(candidates):
                selected[family] = int(rng.choice(candidates))
        if len(selected) != len(families):
            continue
        negative_pool = lookup.negatives(int(node))
        if not len(negative_pool):
            continue
        shared = rng.choice(negative_pool, min(negatives, len(negative_pool)), replace=False)
        for family, positive in selected.items():
            extra = [
                value for name, value in selected.items() if name != family and value != positive
            ]
            other = list(dict.fromkeys([*shared.tolist(), *extra]))
            references.append(node)
            partners.append(positive)
            alternatives.append(other)
            names.append(family)
    width = max(map(len, alternatives), default=0)
    padded = np.full((len(references), width), -1, dtype=np.int64)
    for row, members in enumerate(alternatives):
        padded[row, : len(members)] = members
    return PairSet(
        np.asarray(references, dtype=np.int64),
        np.asarray(partners, dtype=np.int64),
        padded,
        tuple(names),
    )


def info_nce(embedding: Tensor, pairs: PairSet, temperature: float = 0.10) -> Tensor:
    if not len(pairs) or temperature <= 0 or not np.isfinite(temperature):
        raise ValueError("A nonempty contrast set and positive temperature are required")
    z = F.normalize(embedding, dim=-1)
    device = z.device
    anchors = torch.as_tensor(pairs.anchors, device=device)
    partners = torch.as_tensor(pairs.partners, device=device)
    alternatives = torch.as_tensor(pairs.alternatives, device=device)
    positive = (z[anchors] * z[partners]).sum(-1, keepdim=True)
    negative = torch.einsum("bd,bkd->bk", z[anchors], z[alternatives.clamp_min(0)])
    logits = (
        torch.cat((positive, negative.masked_fill(alternatives < 0, -torch.inf)), dim=1) / temperature
    )
    return (logits.logsumexp(dim=1) - logits[:, 0]).mean()


def subject_batches(subjects: list[int], size: int, rng: np.random.Generator) -> list[list[int]]:
    if size < 2:
        raise ValueError("Contrastive batches need at least two graphs")
    by_subject: dict[int, list[int]] = defaultdict(list)
    for index, subject in enumerate(subjects):
        by_subject[subject].append(index)
    shuffled = rng.permutation(list(by_subject))
    groups: list[list[int]] = []
    for subject in shuffled:
        group = rng.permutation(by_subject[int(subject)]).tolist()
        groups.extend(group[i : i + 2] for i in range(0, len(group), 2))
    batches: list[list[int]] = []
    active: list[int] = []
    for group in groups:
        if len(active) + len(group) > size:
            batches.append(active)
            active = []
        active.extend(group)
    if active:
        batches.append(active)
    return batches
