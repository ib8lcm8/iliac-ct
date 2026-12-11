"""Integer feasibility checks for rounded clinical summaries and denominators."""

from dataclasses import dataclass
from decimal import Decimal

from .discrimination import Confusion


@dataclass(frozen=True)
class RoundedValue:
    centre: Decimal
    digits: int

    @classmethod
    def parse(cls, text: str) -> "RoundedValue":
        value = Decimal(text)
        if not value.is_finite() or not 0 <= value <= 1:
            raise ValueError("Published rates must be finite fractions")
        return cls(value, max(0, -int(value.as_tuple().exponent)))

    def accepts(self, numerator: int, denominator: int) -> bool:
        if denominator <= 0 or numerator < 0 or numerator > denominator:
            return False
        tolerance = Decimal(5).scaleb(-self.digits - 1)
        rate = Decimal(numerator) / Decimal(denominator)
        return self.centre - tolerance <= rate <= self.centre + tolerance

    def numerators(self, denominator: int) -> list[int]:
        if denominator <= 0:
            raise ValueError("A positive published denominator is required")
        return [n for n in range(denominator + 1) if self.accepts(n, denominator)]


@dataclass(frozen=True)
class DiagnosticRow:
    observations: int
    events: int
    sensitivity: RoundedValue
    specificity: RoundedValue
    ppv: RoundedValue | None = None
    npv: RoundedValue | None = None

    def enumerate_counts(self, predictive_values: bool) -> list[Confusion]:
        controls = self.observations - self.events
        if controls < 1 or self.events < 1:
            raise ValueError("Published row requires events and controls")
        positives = self.sensitivity.numerators(self.events)
        negatives = self.specificity.numerators(controls)
        candidates = []
        for tp in positives:
            for tn in negatives:
                fp = controls - tn
                fn = self.events - tp
                if predictive_values:
                    if self.ppv and not self.ppv.accepts(tp, tp + fp):
                        continue
                    if self.npv and not self.npv.accepts(tn, tn + fn):
                        continue
                candidates.append(Confusion(tp, tn, fp, fn))
        return candidates


def reconcile_misses(
    row: DiagnosticRow, reported_misses: int, reported_false_flags: int
) -> dict[str, object]:
    counts = row.enumerate_counts(False)
    compatible = [c for c in counts if c.fn == reported_misses and c.fp == reported_false_flags]
    return {
        "admissible_false_negatives": sorted({c.fn for c in counts}),
        "admissible_false_positives": sorted({c.fp for c in counts}),
        "same_denominator_feasible": bool(compatible),
        "reported_misses": reported_misses,
        "reported_false_flags": reported_false_flags,
    }
