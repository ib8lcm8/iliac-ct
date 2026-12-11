"""Drainage-path explanations, localisation and ordinal agreement, sections 2.6 and 4.11."""

from dataclasses import dataclass

import numpy as np

from .arrays import Float, Int, equally_long, integers, vector
from .discrimination import OperatingCurve, Outcomes
from .sections import Relation
from .topology import AnatomyGraph


@dataclass(frozen=True)
class Trace:
    origin: int
    nodes: tuple[int, ...]
    area_ratios: tuple[float, ...]
    summed_contribution: float
    collateral: int | None


def trace_outflow(graph: AnatomyGraph, node_score: Float, contributions: Float) -> Trace:
    score = vector(node_score, "section probabilities")
    contribution = vector(contributions, "logit contributions")
    equally_long(graph.arc, score, contribution)
    section_ids = np.flatnonzero(graph.sections)
    origin = int(section_ids[np.argmax(score[section_ids])])
    threshold = float(np.median(contribution[section_ids]))
    drainage: dict[int, list[int]] = {}
    branches: dict[int, list[int]] = {}
    for a, b, kind in zip(graph.source, graph.target, graph.relation, strict=True):
        if kind == Relation.DRAINAGE:
            drainage.setdefault(int(a), []).append(int(b))
        elif kind == Relation.COLLATERAL:
            branches.setdefault(int(b), []).append(int(a))
            drainage.setdefault(int(a), []).append(int(b))
    candidates = [([origin], contribution[origin])]
    finished: list[tuple[list[int], float, int | None]] = []
    while candidates:
        visited, total = candidates.pop()
        node = visited[-1]
        qualifying = [
            b for b in branches.get(node, ()) if b not in visited and contribution[b] > threshold
        ]
        if qualifying:
            branch = max(qualifying, key=lambda b: contribution[b])
            finished.append((visited + [branch], float(total + contribution[branch]), branch))
            continue
        children = [i for i in drainage.get(node, ()) if i not in visited]
        if not children:
            finished.append((visited, float(total), None))
        candidates.extend((visited + [i], total + contribution[i]) for i in children)
    eligible = [p for p in finished if p[2] is not None]
    nodes, value, contact = max(eligible or finished, key=lambda p: p[1])
    return Trace(
        origin, tuple(nodes), tuple(float(graph.normal[i, 0]) for i in nodes), value, contact
    )


@dataclass(frozen=True)
class Localisation:
    distance_sections: int | None
    distance_mm: float | None
    same_path: bool
    within_one: bool


def peak_location(graph: AnatomyGraph, scores: Float, annotations: Int) -> Localisation:
    p = vector(scores, "node scores")
    y = integers(annotations, "node annotation")
    equally_long(p, y, graph.arc)
    targets = np.flatnonzero(graph.sections & (y == 1))
    if not len(targets):
        raise ValueError("Localisation requires an adjudicated positive cross-section")
    candidates = np.flatnonzero(graph.sections)
    peak = int(candidates[np.argmax(p[candidates])])
    same = targets[graph.path_id[targets] == graph.path_id[peak]]
    if not len(same):
        return Localisation(None, None, False, False)
    path = np.flatnonzero(graph.path_id == graph.path_id[peak])
    ordered = path[np.argsort(graph.arc[path])]
    ranks = {int(index): i for i, index in enumerate(ordered)}
    difference = min(abs(ranks[peak] - ranks[i]) for i in same)
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(graph.xyz[ordered], axis=0), axis=1))]
    mm = min(abs(distance[ranks[peak]] - distance[ranks[i]]) for i in same)
    return Localisation(int(difference), float(mm), True, difference <= 1)


def localisation_summary(
    graphs: list[AnatomyGraph],
    probabilities: list[Float],
    labels: list[Int],
    positive_cases: list[bool],
) -> dict[str, float | int | None]:
    truths, predictions, successes = [], [], []
    for g, p, y, positive in zip(graphs, probabilities, labels, positive_cases, strict=True):
        y = integers(y, "node adjudications")
        equally_long(y, p, g.arc)
        known = g.sections & (y >= 0)
        truths.extend(y[known].tolist())
        predictions.extend(p[known].tolist())
        if positive and (y[known] == 1).any():
            successes.append(peak_location(g, p, y).within_one)
    auc = None
    if len(set(truths)) == 2:
        auc = OperatingCurve.calculate(
            Outcomes.from_arrays(np.asarray(truths), np.asarray(predictions))
        ).auc()
    return {
        "adjudicated_nodes": len(truths),
        "node_auroc": auc,
        "localisable_positive_cases": len(successes),
        "within_one_fraction": float(np.mean(successes)) if successes else None,
    }


def ordinal_agreement(truth: Int, predicted: Int, classes: int = 3) -> dict[str, float | None]:
    y = integers(truth, "severity reference")
    p = integers(predicted, "severity predictions")
    equally_long(y, p)
    if (
        classes < 2
        or y.ndim != 1
        or not len(y)
        or np.any((y < 0) | (p < 0) | (y >= classes) | (p >= classes))
    ):
        raise ValueError("Invalid ordinal categories")
    observed = np.zeros((classes, classes))
    np.add.at(observed, (y, p), 1)
    expected = np.outer(observed.sum(0), observed.sum(1)).T / len(y)
    levels = np.arange(classes)
    penalty = (levels[:, None] - levels[None, :]) ** 2 / (classes - 1) ** 2
    denominator = (penalty * expected).sum()
    kappa = float(1 - (penalty * observed).sum() / denominator) if denominator else None
    return {
        "exact_agreement": float(np.mean(y == p)),
        "mean_absolute_error": float(np.mean(np.abs(y - p))),
        "quadratic_kappa": kappa,
    }
