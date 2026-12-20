"""Count row and cell decisions against injected ground truth."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import struct
from typing import Any

import numpy as np
import polars as pl

from app.services.row_intelligence import RowTriageResult, RowVerdict

from .generate import FaultyDataset


@dataclass
class Counts:
    true_positive: int = 0
    false_positive: int = 0
    false_negative: int = 0

    def observe(self, actual: set[Any], expected: set[Any]) -> None:
        self.true_positive += len(actual & expected)
        self.false_positive += len(actual - expected)
        self.false_negative += len(expected - actual)

    def report(self) -> dict[str, int | float]:
        precision = _ratio(self.true_positive, self.true_positive + self.false_positive)
        recall = _ratio(self.true_positive, self.true_positive + self.false_negative)
        return {
            "true_positive": self.true_positive,
            "false_positive": self.false_positive,
            "false_negative": self.false_negative,
            "precision": precision,
            "recall": recall,
            "f1": _ratio(2 * precision * recall, precision + recall),
        }


def _ratio(numerator: float, denominator: float, empty: float = 0.0) -> float:
    return numerator / denominator if denominator else empty


def _exact_row(row: tuple[Any, ...]) -> tuple[Any, ...]:
    return tuple(struct.pack("!d", value) if isinstance(value, float) else value for value in row)


class Evaluation:
    def __init__(self) -> None:
        self.row_codes: dict[str, Counts] = defaultdict(Counts)
        self.cell_codes: dict[str, Counts] = defaultdict(Counts)
        self.verdicts: Counter[str] = Counter()
        self.fault_verdicts: Counter[str] = Counter()
        self.fix_count = 0
        self.false_fix_count = 0
        self.protect_count = 0
        self.intact_protect_count = 0

    def observe(self, dataset: FaultyDataset, result: RowTriageResult, cleaned: pl.DataFrame) -> None:
        expected_rows: dict[str, set[int]] = defaultdict(set)
        expected_cells: dict[str, set[tuple[int, str]]] = defaultdict(set)
        expected_fix = set()
        for fault in dataset.faults:
            expected_rows[fault.code].add(fault.position)
            expected_cells[fault.code].update((fault.position, name) for name in fault.columns)
            if fault.verdict is RowVerdict.FIX:
                expected_fix.add(fault.position)
            actual_verdict = ("PROTECT", "REVIEW", "FIX", "EXCLUDE")[result.severity[fault.position]]
            self.fault_verdicts[f"{fault.kind}:{actual_verdict}"] += 1
        actual_rows: dict[str, set[int]] = defaultdict(set)
        actual_cells: dict[str, set[tuple[int, str]]] = defaultdict(set)
        for flag in result.flags:
            positions = np.flatnonzero(flag.mask).tolist()
            actual_rows[flag.code].update(positions)
            if flag.column is not None:
                actual_cells[flag.code].update((position, flag.column) for position in positions)
        for code in sorted(expected_rows.keys() | actual_rows.keys()):
            self.row_codes[code].observe(actual_rows[code], expected_rows[code])
        for code in sorted(expected_cells.keys() | actual_cells.keys()):
            if actual_cells[code] or expected_cells[code]:
                self.cell_codes[code].observe(actual_cells[code], expected_cells[code])

        self.verdicts.update(result.summary()["verdicts"])
        predicted_fix = set(np.flatnonzero(result.fix_mask).tolist())
        self.fix_count += len(predicted_fix)
        self.false_fix_count += len(predicted_fix - expected_fix)
        held = dataset.frame.filter(pl.Series(result.protect_mask))
        self.protect_count += held.height
        if held.schema == cleaned.schema:
            expected_held = Counter(map(_exact_row, held.iter_rows()))
            actual_held = Counter(map(_exact_row, cleaned.iter_rows()))
            self.intact_protect_count += sum((expected_held & actual_held).values())

    def report(self) -> dict[str, Any]:
        rows_scanned = sum(self.verdicts.values())
        return {
            "per_code": {code: counts.report() for code, counts in sorted(self.row_codes.items())},
            "per_cell_code": {code: counts.report() for code, counts in sorted(self.cell_codes.items())},
            "verdict_counts": dict(sorted(self.verdicts.items())),
            "fault_verdict_counts": dict(sorted(self.fault_verdicts.items())),
            "fix_rows": self.fix_count,
            "rows_scanned": rows_scanned,
            "false_fix_rows": self.false_fix_count,
            "false_fix_rate": _ratio(self.false_fix_count, self.fix_count),
            "false_fix_rate_all_rows": _ratio(self.false_fix_count, rows_scanned),
            "protect_rows": self.protect_count,
            "protect_rows_intact": self.intact_protect_count,
            "protect_integrity_rate": _ratio(self.intact_protect_count, self.protect_count, 1.0),
        }
