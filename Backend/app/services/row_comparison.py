"""Trace row identity outside the datasets and build bounded, masked examples."""

from __future__ import annotations

import ast
import math
import re
from bisect import bisect_left, bisect_right
from itertools import islice
from typing import Any

import numpy as np
import polars as pl

from app.services.row_intelligence import _is_id_column, _is_sensitive_column

SAMPLE_LIMIT = 20
CELL_LIMIT = 6
_RULE_NOTE_LIMIT = SAMPLE_LIMIT * CELL_LIMIT
_MEASURE_NAME = re.compile(
    r"(?:^|_)(amount|quantity|qty|price|cost|count|revenue|sales|units|score|rate|percent|tax)(?:_|$)"
)


def _is_measure(name: str) -> bool:
    name = re.sub(r"\W+", "_", name.casefold())
    return bool(
        _MEASURE_NAME.search(name)
        and not _is_id_column(name)
        and not _is_sensitive_column(name)
    )


def _display_value(value: Any, show_number: bool) -> str:
    if value is None:
        return "Missing"
    if (
        show_number
        and type(value) in (int, float)
        and math.isfinite(value)
        and abs(value) < 100_000_000
    ):
        return str(value)
    return "Masked"


def _changed_mask(before: pl.Series, after: pl.Series) -> np.ndarray:
    differences = (
        before.ne_missing(after)
        if before.dtype == after.dtype
        else before.is_not_null() | after.is_not_null()
    )
    return differences.to_numpy()


def _column_label(name: str) -> str:
    return name if len(name) <= 120 else f"{name[:119]}…"


def _remediation_call(code: str) -> ast.Call | None:
    """Recognize one dataframe operation without evaluating remediation code."""
    statements = ast.parse(code).body
    if len(statements) != 1 or not isinstance(statements[0], ast.Assign):
        return None
    assignment = statements[0]
    if (
        len(assignment.targets) != 1
        or not isinstance(assignment.targets[0], ast.Name)
        or assignment.targets[0].id != "df"
    ):
        return None
    call = assignment.value
    if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
        if isinstance(call.func.value, ast.Name) and call.func.value.id == "df":
            return call
    return None


def _selected_positions(
    before: pl.DataFrame, after: pl.DataFrame, *, ordered: bool, keep: str | None
) -> list[int] | None:
    if before.schema != after.schema or after.height > before.height:
        return None
    if after.is_empty():
        return []

    candidates: dict[int, list[int]] = {}
    for index, fingerprint in enumerate(before.hash_rows()):
        candidates.setdefault(fingerprint, []).append(index)
    matches = [candidates.get(fingerprint, []) for fingerprint in after.hash_rows()]
    if any(not matches_for_row for matches_for_row in matches):
        return None

    if keep in {"first", "last"}:
        positions = [
            matches_for_row[0 if keep == "first" else -1] for matches_for_row in matches
        ]
    elif ordered:
        # A filter preserves order. Both ends must agree on the same source row.
        positions = []
        previous = -1
        for choices in matches:
            offset = bisect_right(choices, previous)
            if offset == len(choices):
                return None
            previous = choices[offset]
            positions.append(previous)
        following = before.height
        for position, choices in zip(reversed(positions), reversed(matches)):
            offset = bisect_left(choices, following) - 1
            if offset < 0 or choices[offset] != position:
                return None
            following = position
    elif all(len(matches_for_row) == 1 for matches_for_row in matches):
        positions = [matches_for_row[0] for matches_for_row in matches]
    else:
        return None

    if len(set(positions)) != after.height or not before[positions].equals(after):
        return None
    return positions


class RowComparison:
    def __init__(self, source: pl.DataFrame):
        self.source = source
        self.row_ids: np.ndarray | None = np.arange(source.height, dtype=np.int64)
        self.column_names: dict[str, str] | None = {
            name: name for name in source.columns
        }
        self.removed: dict[int, str] = {}
        self.approved_cell_rules: dict[tuple[int, str], str] = {}

    def update_columns(
        self, after: pl.DataFrame, renamed: dict[str, str] | None = None
    ) -> None:
        if self.column_names is not None:
            rename_map = renamed or {}
            remaining = set(after.columns)
            self.column_names = {
                original: current
                for original, prior in self.column_names.items()
                if (current := rename_map.get(prior, prior)) in remaining
            }

    def keep_rows(self, mask: np.ndarray, reason: str) -> None:
        if self.row_ids is None:
            return
        if len(mask) != len(self.row_ids):
            self.row_ids = None
            return
        for row_id in islice(np.sort(self.row_ids[~mask]), SAMPLE_LIMIT):
            self.removed[int(row_id)] = reason
        self.removed = dict(islice(sorted(self.removed.items()), SAMPLE_LIMIT))
        self.row_ids = self.row_ids[mask]

    def select_rows(
        self,
        before: pl.DataFrame,
        after: pl.DataFrame,
        reason: str,
        *,
        ordered: bool,
        keep: str | None = None,
    ) -> None:
        if self.row_ids is None or before is after:
            return
        try:
            positions = _selected_positions(before, after, ordered=ordered, keep=keep)
        except (pl.exceptions.PolarsError, TypeError, ValueError, OverflowError):
            positions = None
        if positions is None or len(self.row_ids) != before.height:
            self.row_ids = None
            return
        mask = np.zeros(before.height, dtype=bool)
        mask[positions] = True
        original_ids = self.row_ids
        self.keep_rows(mask, reason)
        self.row_ids = original_ids[positions]

    def record_remediation(
        self,
        before: pl.DataFrame,
        after: pl.DataFrame,
        code: str,
        *,
        column: str | None = None,
        issue_type: str = "cleaning",
    ) -> None:
        if before is after:
            return
        call = _remediation_call(code)
        method = call.func.attr if call is not None else None
        if method in {"filter", "drop_nulls"}:
            self.select_rows(
                before,
                after,
                f"Approved {issue_type.replace('_', ' ')[:48]} rule removed the row",
                ordered=True,
            )
        elif method == "unique":
            keep = next(
                (
                    arg.value.value
                    for arg in call.keywords
                    if arg.arg == "keep" and isinstance(arg.value, ast.Constant)
                ),
                None,
            )
            self.select_rows(
                before, after, "Approved duplicate removal", ordered=False, keep=keep
            )
        elif method == "sort":
            self.select_rows(before, after, "Approved sort", ordered=False)
        elif method in {"with_columns", "drop"} and before.height == after.height:
            if (
                method == "with_columns"
                and column in before.columns
                and column in after.columns
            ):
                self._note_approved_edits(before[column], after[column], issue_type)
            self.update_columns(after)
        elif (
            method == "rename"
            and before.height == after.height
            and before.width == after.width
        ):
            self.update_columns(after, dict(zip(before.columns, after.columns)))
        else:
            self.row_ids = None
            self.column_names = None

    def _note_approved_edits(
        self, before: pl.Series, after: pl.Series, issue_type: str
    ) -> None:
        if (
            self.row_ids is None
            or not self.column_names
            or len(self.approved_cell_rules) >= _RULE_NOTE_LIMIT
        ):
            return
        original = next(
            (
                name
                for name, current in self.column_names.items()
                if current == before.name
            ),
            None,
        )
        if original is None:
            return
        try:
            positions = np.flatnonzero(_changed_mask(before, after))[:SAMPLE_LIMIT]
        except (pl.exceptions.PolarsError, TypeError, ValueError):
            return
        for position in positions:
            key = (int(self.row_ids[position]), original)
            if (
                key in self.approved_cell_rules
                or len(self.approved_cell_rules) < _RULE_NOTE_LIMIT
            ):
                self.approved_cell_rules[key] = (
                    f"Approved {issue_type.replace('_', ' ')[:48]} rule applied"
                )

    def build_preview(self, cleaned: pl.DataFrame) -> dict[str, Any] | None:
        if (
            self.row_ids is None
            or self.column_names is None
            or len(self.row_ids) != cleaned.height
        ):
            return None

        row_map = pl.Series(self.row_ids, dtype=pl.UInt64)
        columns = [
            (before, after)
            for before, after in self.column_names.items()
            if after in cleaned.columns
        ]
        changed_rows = np.zeros(cleaned.height, dtype=bool)
        for before, after in columns:
            original = self.source[before].gather(row_map)
            updated = cleaned[after]
            changed_rows |= _changed_mask(original, updated)

        edited: list[dict[str, Any]] = []
        # Sort sample rows by their position in the input, independently of any approved sort.
        changed_positions = np.flatnonzero(changed_rows)
        order = np.argsort(self.row_ids[changed_positions])[:SAMPLE_LIMIT]
        for position in changed_positions[order]:
            row_id = int(self.row_ids[position])
            cells = []
            changed_count = 0
            for before, after in columns:
                original = self.source[before]
                updated = cleaned[after]
                left, right = original[row_id], updated[int(position)]
                if left is None and right is None:
                    continue
                if original.dtype == updated.dtype and original.slice(row_id, 1).equals(
                    updated.slice(int(position), 1), check_names=False
                ):
                    continue
                changed_count += 1
                if len(cells) < CELL_LIMIT:
                    show_number = _is_measure(before) and _is_measure(after)
                    cell = {
                        "column": _column_label(after),
                        "before": _display_value(left, show_number),
                        "after": _display_value(right, show_number),
                    }
                    rule = self.approved_cell_rules.get((row_id, before))
                    if rule:
                        cell["rule"] = rule
                    cells.append(cell)
            edited.append(
                {
                    "source_row": row_id + 1,
                    "cells": cells,
                    "changed_cells": changed_count,
                }
            )

        removed_columns = sorted(
            self.source.columns, key=lambda name: not _is_measure(name)
        )[:CELL_LIMIT]
        removed = [
            {
                "source_row": row_id + 1,
                "reason": reason,
                "cells": [
                    {
                        "column": _column_label(name),
                        "before": _display_value(
                            self.source[name][row_id], _is_measure(name)
                        ),
                    }
                    for name in removed_columns
                ],
            }
            for row_id, reason in self.removed.items()
        ]
        return {
            "edited_count": int(changed_rows.sum()),
            "removed_count": self.source.height - cleaned.height,
            "edited": edited,
            "removed": removed,
        }
