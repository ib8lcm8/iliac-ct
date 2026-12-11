"""Numeric graph archives and section annotations for retrospective fitting."""

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, fields
from pathlib import Path
from typing import BinaryIO, cast

import numpy as np

from .arrays import Int, finite, integers
from .cohorts import Study
from .topology import AnatomyGraph


@contextmanager
def atomic_binary(destination: Path) -> Iterator[BinaryIO]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        staging = Path(handle.name)
        try:
            yield cast(BinaryIO, handle)
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(staging, destination)
        finally:
            staging.unlink(missing_ok=True)


@dataclass(frozen=True)
class Specimen:
    record: Study
    graph: AnatomyGraph
    node_label: Int
    area_ratio: float
    narrowing_mm: float

    def validate(self) -> None:
        self.graph.validate()
        nodes = integers(self.node_label, "section labels")
        if nodes.shape != self.graph.arc.shape or np.any((nodes < -1) | (nodes > 1)):
            raise ValueError("Invalid section annotations")
        if np.any(nodes[~self.graph.sections] != -1):
            raise ValueError("Surface vertices cannot carry a lesion target")
        finite([self.area_ratio, self.narrowing_mm], "grade inputs")
        if min(self.area_ratio, self.narrowing_mm) < 0:
            raise ValueError("Negative ratio or lesion length")


def save_specimen(path: Path, item: Specimen) -> None:
    item.validate()
    values = {f.name: getattr(item.graph, f.name) for f in fields(AnatomyGraph)}
    with atomic_binary(path) as handle:
        np.savez_compressed(
            handle,
            **values,
            format_version=1,
            study=item.record.study,
            node_label=item.node_label,
            area_ratio=item.area_ratio,
            narrowing_mm=item.narrowing_mm,
        )


def read_specimen(root: Path, row: Study) -> Specimen:
    with np.load(root / f"{row.study}.npz", allow_pickle=False) as record:
        if record["format_version"].item() != 1 or record["study"].item() != row.study:
            raise ValueError("Graph archive does not match its index")
        fields_in_archive = {f.name: record[f.name] for f in fields(AnatomyGraph)}
        fields_in_archive["diameter"] = float(record["diameter"].item())
        item = Specimen(
            row,
            AnatomyGraph(**fields_in_archive),
            (
                record["node_label"]
                if "node_label" in record
                else np.full(len(fields_in_archive["arc"]), -1, dtype=np.int64)
            ),
            float(record["area_ratio"].item()),
            float(record["narrowing_mm"].item()),
        )
    item.validate()
    return item


def read_partition(root: Path, rows: list[Study]) -> list[Specimen]:
    return [read_specimen(root, row) for row in rows]
