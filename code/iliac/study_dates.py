"""Acquisition windows for the private cohorts in section 4.2."""

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class AccrualWindow:
    first: int
    last: int

    def __post_init__(self) -> None:
        if self.first < 0 or self.last < self.first:
            raise ValueError("Invalid accrual window in integer months")

    def contains(self, month: int) -> bool:
        return self.first <= month <= self.last


@dataclass(frozen=True)
class Calendar:
    development: AccrualWindow
    external: AccrualWindow
    silent: AccrualWindow
    open_label: AccrualWindow

    def __post_init__(self) -> None:
        if self.development.last - self.development.first < 15:
            raise ValueError("Development window is too short for a temporal holdout")
        if (
            self.silent.last - self.silent.first != 9
            or self.open_label.last - self.open_label.first != 5
        ):
            raise ValueError("Prospective arm needs ten silent and six open months")
        if self.silent.last + 1 != self.open_label.first:
            raise ValueError("Prospective windows must be consecutive")

    def assign(self, source: str, month: int) -> str:
        if source == "retrospective" and self.development.contains(month):
            return "temporal" if month >= self.development.last - 14 else "development"
        if source == "independent" and self.external.contains(month):
            return "external"
        if source == "consecutive":
            if self.silent.contains(month):
                return "silent"
            if self.open_label.contains(month):
                return "open"
        if source == "additional" and month <= self.development.last - 15:
            return "additional"
        raise ValueError("Accrual record is outside its source window")


def month_number(value: str) -> int:
    if len(value) != 7:
        raise ValueError("Expected an acquisition month in YYYY-MM format")
    first = date.fromisoformat(value + "-01")
    return (first.year - 1) * 12 + first.month - 1


STUDY_CALENDAR = Calendar(
    AccrualWindow(month_number("2016-01"), month_number("2024-06")),
    AccrualWindow(month_number("2021-03"), month_number("2025-02")),
    AccrualWindow(month_number("2025-09"), month_number("2026-06")),
    AccrualWindow(month_number("2026-07"), month_number("2026-12")),
)
