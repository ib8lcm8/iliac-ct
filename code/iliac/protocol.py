"""Experiment profiles for tables 3–4 and the validation-selected training state."""

import tomllib
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from .contrast import FAMILIES


@dataclass(frozen=True)
class Reported:
    layers: int
    pretrain_epochs: int
    pretrain_batch: int
    temperature: float
    finetune_epochs: int
    finetune_lr: float
    members: int
    decision_threshold: float
    decision_cost_probability: float
    bootstrap_replicates: int


@dataclass(frozen=True)
class Engineering:
    width: int
    spectral_modes: int
    negative_count: int
    position_tolerance: float
    seed: int
    supervised_batch: int
    pretrain_lr: float
    supervised_validation: float
    patience: int
    weight_decay: float


@dataclass(frozen=True)
class Protocol:
    paper: Reported
    engineering: Engineering

    @classmethod
    def read(cls, path: Path) -> "Protocol":
        with path.open("rb") as handle:
            doc = tomllib.load(handle)
        if set(doc) != {"paper", "engineering"}:
            raise ValueError("Expected reported values and engineering defaults")
        for key, spec in (("paper", Reported), ("engineering", Engineering)):
            if set(doc[key]) != {f.name for f in fields(spec)}:
                raise ValueError(f"Invalid {key} configuration keys")
        value = cls(Reported(**doc["paper"]), Engineering(**doc["engineering"]))
        value.validate()
        return value

    def validate(self) -> None:
        p, e = self.paper, self.engineering
        values = [*asdict(p).values(), *asdict(e).values()]
        if not np.isfinite(values).all():
            raise ValueError("Non-finite protocol parameter")
        counts = (
            p.pretrain_epochs,
            p.pretrain_batch,
            p.finetune_epochs,
            p.members,
            p.bootstrap_replicates,
            e.width,
            p.layers,
            e.spectral_modes,
            e.negative_count,
            e.supervised_batch,
            e.patience,
        )
        if any(type(x) is not int or x < 1 for x in counts):
            raise ValueError("Counts must be positive integers")
        if p.pretrain_batch < 2 or p.bootstrap_replicates < 2:
            raise ValueError("Insufficient graphs or bootstrap replicates")
        if not 0 < e.supervised_validation < 1 or not 0 <= e.position_tolerance < 1:
            raise ValueError("Invalid validation fraction or position window")
        if not 0 < p.decision_threshold < 1 or not 0 < p.decision_cost_probability < 1:
            raise ValueError("Invalid threshold")
        if min(p.temperature, p.finetune_lr, e.pretrain_lr) <= 0 or e.weight_decay < 0 or e.seed < 0:
            raise ValueError("Invalid optimisation settings")


@dataclass(frozen=True)
class Variant:
    families: tuple[str, ...] = FAMILIES
    excluded_relation: int | None = None
    segment_head: bool = True
    single_member: bool = False
    generic_views: bool = False


VARIANTS = {
    "anatomical": Variant(),
    "no_pretraining": Variant(families=()),
    "reconstruction_only": Variant(families=("reconstruction",)),
    "without_flow": Variant(families=("reconstruction", "position")),
    "without_collaterals": Variant(excluded_relation=1),
    "without_contacts": Variant(excluded_relation=2),
    "without_localisation": Variant(segment_head=False),
    "individual": Variant(single_member=True),
    "generic_ssl": Variant(families=(), generic_views=True),
}
