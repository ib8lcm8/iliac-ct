"""Aggregate evaluation on sequestered research folds, sections 4.10 and 4.15."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .archive import Specimen
from .attribution import localisation_summary, ordinal_agreement
from .batching import pack
from .cohort_analysis import (
    Evaluated,
    assess,
    reference_sensitivity,
    site_heterogeneity,
)
from .discrimination import ensemble, retained_by_variance
from .objectives import GraphStudy, grade_distribution
from .protocol import VARIANTS, Engineering, Protocol, Reported
from .topology import LandmarkMedians


def evaluate_fold(
    fit_directory: Path,
    variant_name: str,
    cohort: list[Specimen],
    calibration: list[Specimen],
    device: torch.device,
) -> dict[str, object]:
    variant = VARIANTS[variant_name]
    if not cohort or not calibration:
        raise ValueError("Both independent evaluation and development variance calibration required")
    if any(s.record.arm != "development" for s in calibration) or any(
        s.record.arm not in {"temporal", "external", "silent"} for s in cohort
    ):
        raise ValueError("Invalid variance reference or evaluation partition")
    if len({s.record.arm for s in cohort}) != 1:
        raise ValueError("Evaluate one held-out setting at a time")
    if {s.record.subject for s in calibration} & {s.record.subject for s in cohort}:
        raise ValueError("Evaluation overlaps the variance reference")
    member_dir = fit_directory / variant_name
    paths = sorted(member_dir.glob("member-*/labelled.pt"))
    if not paths:
        raise ValueError("No fitted members found")
    joined = calibration + cohort
    probabilities, node_scores, grades = [], [], []
    design = None
    seeds = set()
    evaluation_ids = {s.record.subject for s in cohort}
    reference_ids = {s.record.subject for s in calibration}
    for path in paths:
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state["variant"] != asdict(variant) or state["stage"] != "supervised":
            raise ValueError("State does not belong to the requested experimental arm")
        if state["seed"] in seeds:
            raise ValueError("Ensemble members require independent initialisations")
        seeds.add(state["seed"])
        if evaluation_ids.intersection(state["training_subjects"]) or evaluation_ids.intersection(
            state["validation_subjects"]
        ):
            raise ValueError("Held-out subject was used to fit or select a member")
        if reference_ids != set(state["validation_subjects"]):
            raise ValueError(
                "Variance reference must match the saved development validation patients"
            )
        if variant.families or variant.generic_views:
            upstream = torch.load(path.with_name("anatomy.pt"), weights_only=True, map_location="cpu")
            if evaluation_ids.intersection(
                upstream["training_subjects"]
            ) or evaluation_ids.intersection(upstream["validation_subjects"]):
                raise ValueError("Held-out subject occurred in representation learning")
        spec = Protocol(
            Reported(**state["protocol"]["paper"]), Engineering(**state["protocol"]["engineering"])
        )
        if design is not None and spec != design:
            raise ValueError("Ensemble members use different designs")
        design = spec
        if len(paths) != (1 if variant.single_member else spec.paper.members):
            raise ValueError("Incomplete ensemble for the selected variant")
        model = GraphStudy(
            spec.engineering.width, spec.paper.layers, spec.engineering.spectral_modes
        ).to(device)
        model.load_state_dict(state["selected"])
        model.eval()
        medians = LandmarkMedians(
            np.asarray(state["normal_medians"]), np.asarray(state["distance_medians"])
        )
        patient, section, ordinal = [], [], []
        with torch.no_grad():
            for record in joined:
                batch = pack([record], medians, variant.excluded_relation).to(device)
                output = model(batch)
                patient.append(float(output.patient.sigmoid().item()))
                section.append(output.node.softmax(dim=1)[:, 1].cpu().numpy())
                ordinal.append(grade_distribution(output.ordinal).squeeze(0).cpu().numpy())
        probabilities.append(patient)
        node_scores.append(section[len(calibration) :])
        grades.append(ordinal[len(calibration) :])
    if design is None:
        raise ValueError("Missing ensemble design")
    mean, variance = ensemble(np.asarray(probabilities))
    split = len(calibration)
    limit, retain = retained_by_variance(variance[:split], variance[split:])
    indexes = np.flatnonzero(retain)
    retained = [cohort[i].record for i in indexes]
    outcomes = [row.reference.outcome() for row in retained]
    measured = [value for value in outcomes if value is not None]
    result: dict[str, object] = {
        "arm": cohort[0].record.arm,
        "graphs_in_evaluation": len(cohort),
        "retained_scores": len(retained),
        "reference_complete": len(measured),
        "variance_abstentions": int((~retain).sum()),
        "variance_cutoff": limit,
    }
    if set(measured) != {0, 1}:
        result["estimates"] = None
        return result
    table = Evaluated(retained, mean[split:][retain])
    result.update(
        assess(
            table,
            design.paper.decision_threshold,
            design.paper.bootstrap_replicates,
            design.engineering.seed,
        )
    )
    result.update(
        sensitivity_analyses=reference_sensitivity(table),
        site_summary=site_heterogeneity(table),
    )
    if variant.segment_head:
        result["localisation"] = localisation_summary(
            [cohort[i].graph for i in indexes],
            [np.mean([member[i] for member in node_scores], axis=0) for i in indexes],
            [cohort[i].node_label for i in indexes],
            [cohort[i].record.reference.outcome() == 1 for i in indexes],
        )
    labels = np.array(
        [s.record.grade if s.record.grade is not None else -1 for s in cohort], dtype=int
    )
    available = retain & (labels >= 0)
    if available.any():
        predicted = np.mean(grades, axis=0).argmax(1)
        result["ordinal"] = ordinal_agreement(labels[available], predicted[available])
    return result
