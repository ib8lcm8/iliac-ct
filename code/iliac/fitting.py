"""Fitting and validation over disjoint graph batches, sections 4.9–4.10."""

import hashlib
import json
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor
from torch.nn import functional as F

from .archive import Specimen, atomic_binary
from .batching import Batch, pack
from .contrast import info_nce, sample_pairs, subject_batches
from .discrimination import OperatingCurve, Outcomes
from .objectives import GraphStudy, composite_loss
from .protocol import VARIANTS, Protocol, Variant
from .replicas import active, loss_weights, mean_objective, replica_objective
from .topology import LandmarkMedians


def set_seed(seed: int) -> np.random.Generator:
    random.seed(seed)
    torch.manual_seed(seed)
    return np.random.default_rng(seed)


@dataclass(frozen=True)
class Fold:
    train: list[Specimen]
    valid: list[Specimen]

    def check(self) -> None:
        if not self.train or not self.valid:
            raise ValueError("Both fitting and validation graphs are required")
        train_ids = {i.record.subject for i in self.train}
        valid_ids = {i.record.subject for i in self.valid}
        if train_ids & valid_ids:
            raise ValueError("Subject overlap in fitting and validation")
        if any(s.record.arm not in {"development", "additional"} for s in self.train + self.valid):
            raise ValueError("Evaluation data in a fitting fold")


def generic_objective(
    model: GraphStudy, batch: Batch, rng: np.random.Generator, temperature: float
) -> Tensor:
    if batch.size < 2:
        raise ValueError("Generic contrast needs at least two studies")
    mask = torch.as_tensor(rng.random(batch.features.shape) >= 0.10, device=batch.features.device)
    perturbed = replace(batch, features=batch.features * mask)
    summaries = []
    group = batch.graph[batch.section]
    count = group.bincount(minlength=batch.size).clamp_min(1)
    for view in (batch, perturbed):
        embedding = model.encoder(view)[view.section]
        pooled = embedding.new_zeros((batch.size, embedding.shape[1])).index_add_(0, group, embedding)
        summaries.append(F.normalize(pooled / count[:, None], dim=-1))
    logits = summaries[0] @ summaries[1].T / temperature
    same_patient = batch.patient[:, None] == batch.patient[None, :]
    diagonal = torch.eye(batch.size, dtype=torch.bool, device=logits.device)
    logits = logits.masked_fill(same_patient & ~diagonal, -torch.inf)
    return F.cross_entropy(logits, torch.arange(batch.size, device=logits.device))


@dataclass(frozen=True)
class Epoch:
    objective: float
    observations: int
    updates: int
    family_counts: dict[str, int]
    auprc: float | None


def cycle(
    model: GraphStudy,
    data: list[Specimen],
    medians: LandmarkMedians,
    variant: Variant,
    config: Protocol,
    rng: np.random.Generator,
    stage: str,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> Epoch:
    model.train(optimizer is not None)
    paper, settings = config.paper, config.engineering
    if stage == "pretrain":
        groups = subject_batches([s.record.subject for s in data], paper.pretrain_batch, rng)
    elif stage == "supervised":
        order = rng.permutation(len(data)).tolist()
        groups = [
            order[i : i + settings.supervised_batch]
            for i in range(0, len(order), settings.supervised_batch)
        ]
    else:
        raise ValueError("Unknown fitting stage")
    truth = []
    scores = []
    total = 0.0
    observations = 0
    updates = 0
    family_counts: dict[str, int] = {}
    replica = (
        replica_objective(model, variant.segment_head, device)
        if active() and stage == "supervised" and optimizer is not None
        else None
    )
    with torch.set_grad_enabled(optimizer is not None):
        for indexes in groups:
            weight = len(indexes)
            local = indexes if replica is None else indexes[dist.get_rank() :: dist.get_world_size()]
            chosen = local or indexes[:1]
            batch = pack(
                [data[i] for i in chosen],
                medians,
                variant.excluded_relation,
                include_targets=stage == "supervised",
            ).to(device)
            if replica is not None:
                loss = replica(batch, loss_weights(batch, bool(local)))
            elif stage == "supervised":
                result = model(batch)
                loss = composite_loss(result, batch, variant.segment_head).total
                if optimizer is None:
                    known = batch.label >= 0
                    truth.extend(batch.label[known].tolist())
                    scores.extend(result.patient[known].detach().sigmoid().tolist())
            elif variant.generic_views:
                if len(indexes) < 2:
                    continue
                loss = generic_objective(model, batch, rng, paper.temperature)
            else:
                pairs = sample_pairs(
                    batch, rng, variant.families, settings.position_tolerance, settings.negative_count
                )
                if not len(pairs):
                    continue
                for family in pairs.family:
                    family_counts[family] = family_counts.get(family, 0) + 1
                weight = len(pairs)
                loss = info_nce(model.encoder(batch), pairs, paper.temperature)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training objective")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                torch.autograd.backward(loss)
                for parameter in model.parameters():
                    if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                        raise FloatingPointError("Non-finite parameter gradient")
                optimizer.step()
                updates += 1
            value = mean_objective(loss) if replica is not None else float(loss.detach())
            total += weight * value
            observations += weight
    if observations == 0:
        raise ValueError("No eligible observations for the requested positive families or targets")
    if (
        stage == "pretrain"
        and not variant.generic_views
        and set(family_counts) != set(variant.families)
    ):
        raise ValueError("Partition lacks one or more requested positive families")
    auprc = None
    if truth and optimizer is None:
        outcomes = Outcomes.from_arrays(np.asarray(truth), np.asarray(scores))
        auprc = OperatingCurve.calculate(outcomes).pr_area()
    return Epoch(total / observations, observations, updates, family_counts, auprc)


def design_digest(
    fold: Fold, config: Protocol, variant: Variant, stage: str, seed: int, medians: LandmarkMedians
) -> str:
    digest = hashlib.sha256()
    design = [
        asdict(config),
        asdict(variant),
        stage,
        seed,
        medians.normal.tolist(),
        medians.distance.tolist(),
    ]
    digest.update(json.dumps(design, sort_keys=True).encode())
    for partition in (fold.train, fold.valid):
        digest.update(len(partition).to_bytes(8, "big"))
        for specimen in partition:
            fields = asdict(specimen.record)
            if not fields["segmentation_failed"]:
                del fields["segmentation_failed"]
            digest.update(json.dumps(fields, sort_keys=True).encode())
            for array in vars(specimen.graph).values():
                a = np.asarray(array)
                digest.update(str((a.shape, a.dtype)).encode())
                digest.update(a.tobytes())
            digest.update(specimen.node_label.tobytes())
            digest.update(np.asarray([specimen.area_ratio, specimen.narrowing_mm]).tobytes())
    return digest.hexdigest()


def snapshot(model: GraphStudy) -> dict[str, Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def fit_stage(
    model: GraphStudy,
    fold: Fold,
    medians: LandmarkMedians,
    config: Protocol,
    variant: Variant,
    stage: str,
    seed: int,
    destination: Path,
    device: torch.device,
    resume: bool,
) -> list[dict[str, object]]:
    fold.check()
    settings, paper = config.engineering, config.paper
    unsupervised = stage == "pretrain"
    rate = settings.pretrain_lr if unsupervised else paper.finetune_lr
    epochs = paper.pretrain_epochs if unsupervised else paper.finetune_epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=settings.weight_decay)
    signature = design_digest(fold, config, variant, stage, seed, medians)
    rng = set_seed(seed)
    best = float("inf")
    best_state = snapshot(model)
    start = 0
    misses = 0
    history: list[dict[str, object]] = []
    if destination.exists():
        if not resume:
            raise FileExistsError("A fitting state already exists")
        saved = torch.load(destination, weights_only=True, map_location="cpu")
        if saved["signature"] != signature:
            raise ValueError("Saved state belongs to a different training design")
        model.load_state_dict(saved["current"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["numpy_state"]
        random.setstate(saved["python_state"])
        torch.set_rng_state(saved["torch_state"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(saved["cuda_states"])
        best, best_state = saved["best"], saved["selected"]
        start, misses, history = saved["epoch"], saved["misses"], saved["history"]
    for epoch in range(start, epochs):
        if misses >= settings.patience:
            break
        learned = cycle(model, fold.train, medians, variant, config, rng, stage, optimizer, device)
        validated = cycle(
            model,
            fold.valid,
            medians,
            variant,
            config,
            np.random.default_rng(seed + 1),
            stage,
            None,
            device,
        )
        if unsupervised:
            metric = validated.objective
        elif validated.auprc is not None:
            metric = -validated.auprc
        else:
            raise ValueError("Missing supervised validation AUPRC")
        if metric < best:
            best = metric
            best_state = snapshot(model)
            misses = 0
        else:
            misses += 1
        history.append(
            {"epoch": epoch + 1, "training": asdict(learned), "validation": asdict(validated)}
        )
        state = {
            "current": snapshot(model),
            "selected": best_state,
            "optimizer": optimizer.state_dict(),
            "epoch": epoch + 1,
            "misses": misses,
            "best": best,
            "seed": seed,
            "signature": signature,
            "training_subjects": sorted({s.record.subject for s in fold.train}),
            "validation_subjects": sorted({s.record.subject for s in fold.valid}),
            "history": history,
            "numpy_state": rng.bit_generator.state,
            "torch_state": torch.get_rng_state(),
            "python_state": random.getstate(),
            "cuda_states": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            "normal_medians": medians.normal.tolist(),
            "distance_medians": medians.distance.tolist(),
            "protocol": asdict(config),
            "variant": asdict(variant),
            "stage": stage,
        }
        distributed_stage = active() and not unsupervised
        if not distributed_stage or dist.get_rank() == 0:
            with atomic_binary(destination) as handle:
                torch.save(state, handle)
        if distributed_stage:
            dist.barrier()
    model.load_state_dict(best_state)
    return history


def fit_members(
    pretraining: Fold | None,
    labelled: Fold,
    config: Protocol,
    variant_name: str,
    output: Path,
    device: torch.device,
    resume: bool = False,
) -> None:
    config.validate()
    variant = VARIANTS[variant_name]
    labelled.check()
    settings = config.engineering
    needs_pretraining = bool(variant.families or variant.generic_views)
    if needs_pretraining and pretraining is None:
        raise ValueError("The selected design requires an unlabelled partition")
    if pretraining is not None and needs_pretraining:
        pretraining.check()
        protected = {item.record.subject for item in labelled.valid}
        if protected & {x.record.subject for x in pretraining.train + pretraining.valid}:
            raise ValueError("Supervised validation subject in pretraining")
    members = 1 if variant.single_member else config.paper.members
    for member in range(members):
        seed = settings.seed + member
        set_seed(seed)
        model = GraphStudy(settings.width, config.paper.layers, settings.spectral_modes).to(device)
        directory = output / variant_name / f"member-{member + 1}"
        if pretraining is not None and needs_pretraining:
            medians = LandmarkMedians.fit([s.graph for s in pretraining.train])
            if not active() or dist.get_rank() == 0:
                fit_stage(
                    model,
                    pretraining,
                    medians,
                    config,
                    variant,
                    "pretrain",
                    seed,
                    directory / "anatomy.pt",
                    device,
                    resume,
                )
            if active():
                dist.barrier()
                if dist.get_rank() != 0:
                    saved = torch.load(
                        directory / "anatomy.pt", weights_only=True, map_location="cpu"
                    )
                    model.load_state_dict(saved["selected"])
        medians = LandmarkMedians.fit([s.graph for s in labelled.train])
        fit_stage(
            model,
            labelled,
            medians,
            config,
            variant,
            "supervised",
            seed,
            directory / "labelled.pt",
            device,
            resume,
        )
