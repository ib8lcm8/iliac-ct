"""Offline preparation, fitting and aggregate cohort analysis."""

import argparse
import json
from pathlib import Path

import torch

from .accrual import accrual_report
from .anatomy import Plane
from .annotation_set import compare_annotation_set, materialise_annotations
from .archive import atomic_binary, read_partition
from .cohort_tables import cohort_comparison, screened_counts
from .cohorts import Partition, Study, index_studies, read_index
from .comparison_fit import ImageCases, fit_radiomics, fit_volume
from .fitting import Fold, fit_members
from .protocol import VARIANTS, Protocol
from .replicas import training_group
from .secondary_tables import phantom_table, reader_table, window_tables
from .segmentation import fit_segmentation
from .validation import evaluate_fold
from .volumes import prepare_archive


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(prog="iliac-study")
    cli.add_argument("--protocol", type=Path, default=Path("protocol.toml"))
    actions = cli.add_subparsers(dest="action", required=True)
    inventory = actions.add_parser("accrual")
    inventory.add_argument(
        "index", type=Path, nargs="?", help="Omit to inspect published aggregate counts only"
    )
    inventory.add_argument("--output", type=Path, required=True)
    prepare = actions.add_parser("sections", help="Prepare masked CT volumes as 2 mm drainage graphs")
    prepare.add_argument("index", type=Path)
    prepare.add_argument("volumes", type=Path)
    prepare.add_argument("graphs", type=Path)
    segment = actions.add_parser(
        "segment-fit", help="Train the five official nnU-Net folds on a prepared annotation dataset"
    )
    segment.add_argument("dataset", type=int)
    segment.add_argument("--configuration", default="3d_fullres")
    for name in ("fit", "evaluate"):
        command = actions.add_parser(name)
        command.add_argument("index", type=Path)
        command.add_argument("graphs", type=Path)
        command.add_argument("states", type=Path)
        command.add_argument("--variant", choices=sorted(VARIANTS), default="anatomical")
        command.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        if name == "fit":
            command.add_argument("--resume", action="store_true")
        else:
            command.add_argument("--arm", choices=["temporal", "external", "silent"], required=True)
            command.add_argument("--output", required=True, type=Path)
    for action in ("annotation-set", "annotation-agreement"):
        anatomy = actions.add_parser(action)
        anatomy.add_argument("index", type=Path)
        anatomy.add_argument("volumes", type=Path)
        anatomy.add_argument("reserved", type=Path, help="Numeric study keys, one per line")
        anatomy.add_argument("--output", type=Path, required=True)
        if action == "annotation-set":
            anatomy.add_argument("raw_root", type=Path)
            anatomy.add_argument("dataset", type=int)
        else:
            anatomy.add_argument("estimates", type=Path)
    readers = actions.add_parser("reader-table")
    readers.add_argument("readings", type=Path)
    phantom = actions.add_parser("bench-table")
    phantom.add_argument("casts", type=Path)
    phantom.add_argument("pressures", type=Path)
    windows = actions.add_parser("window-table")
    windows.add_argument("encounters", type=Path)
    windows.add_argument("development_scores", type=Path)
    windows.add_argument("--histogram-bins", type=int, default=10)
    comparator = actions.add_parser("comparator")
    comparator.add_argument("index", type=Path)
    comparator.add_argument("volumes", type=Path)
    comparator.add_argument("state", type=Path)
    comparator.add_argument("--strategy", choices=["radiomics", "volume"], required=True)
    comparator.add_argument("--arm", choices=["temporal", "external", "silent"], required=True)
    comparator.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    for subparser in (readers, phantom, windows, comparator):
        subparser.add_argument("--output", type=Path, required=True)
    return cli


def write_table(metrics: dict[str, object], destination: Path) -> None:
    payload = json.dumps(metrics, allow_nan=False, indent=2).encode()
    with atomic_binary(destination) as handle:
        handle.write(payload + bytes([10]))


def main(arguments: list[str] | None = None) -> None:
    args = parser().parse_args(arguments)
    if args.action == "accrual" and args.index is None:
        write_table(cohort_comparison(), args.output)
        return
    config = Protocol.read(args.protocol)
    if args.action == "segment-fit":
        fit_segmentation(args.dataset, args.configuration, list(range(5)))
        return
    if args.action == "reader-table":
        write_table(
            reader_table(args.readings, config.paper.bootstrap_replicates, config.engineering.seed),
            args.output,
        )
        return
    if args.action == "bench-table":
        write_table(phantom_table(args.casts, args.pressures), args.output)
        return
    if args.action == "window-table":
        write_table(
            window_tables(args.encounters, args.development_scores, args.histogram_bins), args.output
        )
        return
    rows = read_index(args.index)
    if args.action == "accrual":
        write_table(
            accrual_report(rows, config.engineering.seed, config.engineering.supervised_validation),
            args.output,
        )
        return
    if args.action in {"annotation-set", "annotation-agreement"}:
        held = {int(line) for line in args.reserved.read_text().splitlines() if line.strip()}
        if args.action == "annotation-set":
            preparation = materialise_annotations(
                rows, held, args.volumes, args.raw_root, args.dataset, config.engineering.seed
            )
            write_table(dict(preparation), args.output)
        else:
            write_table(compare_annotation_set(rows, held, args.volumes, args.estimates), args.output)
        return
    if args.action == "comparator":
        cases = ImageCases.select(rows, config, args.arm)
        if args.strategy == "radiomics":
            result = fit_radiomics(cases, args.volumes, args.state, config)
        else:
            result = fit_volume(cases, args.volumes, args.state, config, torch.device(args.device))
        write_table(result, args.output)
        return
    if args.action == "sections":
        prepare_archive(rows, args.volumes, args.graphs, Plane(), config.engineering.spectral_modes)
        return
    scored: list[Study] = []
    counts: dict[str, int] = {}
    if args.action == "evaluate":
        screened = index_studies([s for s in rows if s.arm == args.arm])
        counts = screened_counts(screened)
        scored = [row for row in screened if not row.segmentation_failed]
        if not scored:
            write_table(
                {
                    "arm": args.arm,
                    "screening": counts,
                    "graphs_in_evaluation": 0,
                    "estimates": None,
                },
                args.output,
            )
            return
    partitions = Partition.prepare(
        rows, config.engineering.seed, config.engineering.supervised_validation
    )
    device = torch.device(args.device)
    if args.action == "fit":
        variant = VARIANTS[args.variant]
        upstream = None
        if variant.families or variant.generic_views:
            upstream = Fold(
                read_partition(args.graphs, partitions.unlabelled_train),
                read_partition(args.graphs, partitions.unlabelled_valid),
            )
        supervised = Fold(
            read_partition(args.graphs, partitions.labelled_train),
            read_partition(args.graphs, partitions.labelled_valid),
        )
        with training_group(device) as member_device:
            fit_members(
                upstream, supervised, config, args.variant, args.states, member_device, args.resume
            )
    else:
        cohort = read_partition(args.graphs, scored)
        reference = read_partition(args.graphs, partitions.labelled_valid)
        metrics = evaluate_fold(args.states, args.variant, cohort, reference, device)
        metrics["screening"] = counts
        write_table(metrics, args.output)


if __name__ == "__main__":
    main()
