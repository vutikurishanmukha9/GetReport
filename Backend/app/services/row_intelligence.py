"""
Row Intelligence
================
Authoritative row- and cell-level triage engine deciding whether the cleaning
pipeline may touch any datum in an uploaded dataset.

Each row receives a single winning verdict:

    PROTECT  passes every check; must stay bit-identical through cleaning
    REVIEW   suspicious or anomalous (outliers, sparse rows, rule/type/conflict violations); flag, never auto-change
    FIX      safe deterministic cell-level remediation only (masked null -> null, imputable null)
    EXCLUDE  non-data row (blank row, repeated header, total row, footer note, exact duplicate)

Design rules:
    1. Pure decision engine: nothing is mutated here.
    2. Untouchable columns (identifiers, user-protected columns, sensitive PII/credentials, emails,
       temporal/boolean types) never have synthetic values fabricated or statistics/models corrupted by them.
    3. REVIEW outranks FIX in verdict precedence: a row carrying any human-review signal is never auto-fixed.
    4. Consumers query ``touchable_mask`` / ``fix_mask`` / ``untouchable_columns`` rather than re-inventing heuristics.
"""
from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from functools import lru_cache
from typing import Any

import numpy as np
import polars as pl

logger = logging.getLogger(__name__)

ROW_ID = "__row_id__"


class RowVerdict(str, Enum):
    PROTECT = "PROTECT"
    REVIEW = "REVIEW"
    FIX = "FIX"
    EXCLUDE = "EXCLUDE"


# Numeric codes exposed in RowTriageResult.severity (kept stable for callers/tests:
# 0=PROTECT, 1=REVIEW, 2=FIX, 3=EXCLUDE).
_SEVERITY: dict[RowVerdict, int] = {
    RowVerdict.PROTECT: 0,
    RowVerdict.REVIEW: 1,
    RowVerdict.FIX: 2,
    RowVerdict.EXCLUDE: 3,
}
_BY_SEVERITY: dict[int, RowVerdict] = {v: k for k, v in _SEVERITY.items()}

# Conflict precedence when a row carries multiple flags: REVIEW outranks FIX on purpose
# so a row carrying any human-review signal is never classified or auto-acted on as FIX.
_PRECEDENCE: dict[RowVerdict, int] = {
    RowVerdict.PROTECT: 0,
    RowVerdict.FIX: 1,
    RowVerdict.REVIEW: 2,
    RowVerdict.EXCLUDE: 3,
}
_BY_PRECEDENCE: dict[int, RowVerdict] = {v: k for k, v in _PRECEDENCE.items()}
_PREC_TO_SEVERITY = np.array([_SEVERITY[_BY_PRECEDENCE[i]] for i in range(4)], dtype=np.int8)

_ID_TOKENS = frozenset({
    "id", "ids", "uuid", "guid", "pk", "fk", "code", "sku", "upc", "ean", "isbn", "vin", "imei",
    "serial", "zip", "zipcode", "postal", "postcode", "pin", "pincode",
    "phone", "mobile", "tel", "telephone", "fax", "cell", "key",
})
_SENSITIVE_TOKENS = frozenset({
    "ssn", "pan", "aadhaar", "aadhar", "passport", "license", "licence",
    "tin", "ein", "itin", "nid", "cvv", "cvc", "iban", "swift", "bic", "routing",
    "password", "passwd", "pwd", "secret", "token", "salt", "hash", "apikey",
    "ipv4", "ipv6", "creditcard", "ccnum",
})
_ID_ENTITY_TOKENS = frozenset({
    "order", "customer", "cust", "user", "client", "member", "account", "acct", "invoice",
    "receipt", "ticket", "case", "record", "row", "line", "item", "batch", "lot", "serial",
    "policy", "claim", "employee", "emp", "staff", "student", "patient", "doctor", "vendor",
    "supplier", "reference", "tracking", "shipment", "contract", "doc", "document",
    "transaction", "txn", "unit", "booking", "reservation", "payment",
})
_ID_SUFFIX_TOKENS = frozenset({"no", "num", "number", "ref"})
_AGE_NON_PERSON_TOKENS = frozenset({
    "days", "day", "months", "month", "weeks", "week", "hours", "hour",
    "minutes", "seconds", "bucket", "bin", "tier", "group", "code",
})
# Columns where a negative value is legitimate (refunds, deltas, balances...).
_SIGNED_OK_TOKENS = frozenset({
    "refund", "refunds", "return", "returns", "credit", "credits", "adjustment", "adjustments",
    "discount", "delta", "change", "diff", "difference", "balance", "profit", "net", "margin", "variance",
})
_MONETARY_TOKENS = frozenset({"price", "cost", "revenue", "amount"})
_QUANTITY_TOKENS = frozenset({"qty", "quantity", "count", "units"})
_START_TOKENS = frozenset({"start", "started", "order", "ordered", "create", "created", "begin", "began", "open", "opened"})
_END_TOKENS = frozenset({
    "end", "ended", "ship", "shipped", "shipment", "close", "closed", "finish", "finished",
    "deliver", "delivered", "delivery", "complete", "completed", "expire", "expires", "expiry", "expiration",
})

_CURRENCY_PCT = "[$\u20ac\u00a3\u20b9\u00a5%]"
_ODD_SPACES = "[\u00a0\u202f]"
_PLAIN_NUMBER = r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?$"
# Thousands grouping: 1,234,567 | 12,34,567 (Indian) | 1 234 567. Anything else with commas/spaces is NOT a number.
_GROUPED_NUMBER = r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3}|\d{1,3}(?: \d{3})+)(?:\.\d+)?$"

_SUMMARY_LABEL = re.compile(
    r"^\s*(grand\s+total|sub\s*-?\s*total|total|sum|average|avg|mean|median|summary|count|overall)\s*:?\s*$",
    re.IGNORECASE,
)
_NOTE_LABEL = re.compile(
    r"^\s*(?:(?:sources?|notes?|report|disclaimer|footer|rows\s+exported)\s*:|"
    r"(?:generated|printed|exported|prepared)\s+(?:by|on|at)\b|page\s+\d+\b|"
    r"end\s+of\s+(?:file|report|export)\b|eof\s*$|copyright\s+\d{4}\b)",
    re.IGNORECASE,
)


# ─── Config ──────────────────────────────────────────────────────────────────
@dataclass
class RowTriageConfig:
    protected_columns: frozenset[str] = frozenset()
    placeholders: frozenset[str] = frozenset({
        "", "n/a", "na", "null", "none", "-", "--", "---", "?", "??", "-999", "-9999",
        "#null!", "#n/a", "nan", "missing", "unknown", "tbd", "(blank)", "<null>",
        "nil", "undefined", "#ref!", "#div/0!"
    })
    sparse_fill_ratio: float = 0.10       # row with <= 10% of cells filled is "sparse"
    sparse_min_columns: int = 5
    footer_scan_rows: int = 5
    type_majority: float = 0.90           # share of values that must parse for a column to count as numeric
    max_impute_null_rate: float = 0.30    # never impute a column that is missing more than this
    outlier_iqr_k: float = 3.0
    min_rows_for_stats: int = 20
    summary_column_scan: int = 5
    summary_max_share: float = 0.05       # a "Total" label on >5% of rows is a category, not a total row
    dedupe_exact: bool = True
    # learned layer: each numeric column is predicted from the others (self-supervised, per dataset)
    learned_enabled: bool = True
    learned_min_rows: int = 300
    learned_z_threshold: float = 6.0      # robust residual z-score needed to flag a cell
    learned_min_r2: float = 0.30          # a column is only judged if the others explain at least this much of it
    learned_folds: int = 3
    learned_fit_sample: int = 15_000
    learned_max_targets: int = 8
    learned_max_predictors: int = 30
    learned_max_categories: int = 50
    learned_max_flag_share: float = 0.01  # if more than 1% of a column trips the test, keep only the worst 1%
    learned_tail_multiple: float = 2.5    # threshold is also at least this multiple of the column's own 99th percentile z
    learned_min_group: int = 50           # smallest missing-data pattern that gets its own error scale
    # text layer (see text_intelligence.py)
    text_enabled: bool = True
    text_min_rows: int = 100
    text_max_classes: int = 20            # categorical targets with more classes are not modelled
    text_max_targets: int = 10
    text_min_accuracy: float = 0.97       # a dependency must hold for ~all rows before violations are flagged
    text_min_lift: float = 0.15           # and must beat always guessing the most common value by this much
    text_p_low: float = 0.05              # actual value must be this unlikely given the rest of the row
    text_confident: float = 0.90          # while the model is at least this sure of another value
    text_shape_coverage: float = 0.95     # established formats must cover this share of a column
    text_shape_max_established: int = 3   # more than this many formats means the column has no fixed format
    text_shape_established: float = 0.05  # a format used by fewer than this share of values is a stray format
    text_fixed_width_share: float = 0.90  # if one exact shape holds this share, the column is fixed width
    text_coherent_group: float = 0.80     # rare values whose rows all point to the same context are real categories
    text_rare_class_share: float = 0.02   # a value used by fewer than this share of rows counts as rare
    text_free_text_len: float = 60.0      # columns with longer average text are free text and never judged
    text_max_distinct: int = 5000
    text_variant_similarity: float = 0.84
    random_state: int = 0

    def __post_init__(self) -> None:
        # Matching is done on stripped, lower-cased text, so the configured set must be normalised the same way.
        self.placeholders = frozenset(str(p).strip().lower() for p in self.placeholders)
        self.protected_columns = frozenset(self.protected_columns)
        for name in (
            "sparse_fill_ratio", "type_majority", "max_impute_null_rate", "learned_max_flag_share",
            "text_min_accuracy", "text_p_low", "text_confident", "summary_max_share",
            "learned_min_r2", "text_min_lift", "text_shape_coverage", "text_shape_established",
            "text_fixed_width_share", "text_coherent_group", "text_rare_class_share", "text_variant_similarity",
        ):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {value!r}")
        if self.learned_folds < 2:
            raise ValueError("learned_folds must be at least 2")
        for name in ("outlier_iqr_k", "learned_z_threshold", "learned_tail_multiple", "text_free_text_len"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.footer_scan_rows < 0 or self.summary_column_scan < 0:
            raise ValueError("Structural scan limits must be non-negative")


# ─── Flag / Result ───────────────────────────────────────────────────────────
@dataclass
class RowFlag:
    verdict: RowVerdict
    code: str
    column: str | None
    mask: np.ndarray  # bool, length n_rows
    context_column: str | None = None

    @property
    def label(self) -> str:
        label = f"{self.code}:{self.column}" if self.column else self.code
        return f"{label} (by {self.context_column})" if self.context_column else label

    @property
    def count(self) -> int:
        return int(self.mask.sum())


@dataclass
class RowTriageResult:
    row_ids: np.ndarray
    flags: list[RowFlag]
    severity: np.ndarray                      # int8 per row, see _SEVERITY for the precedence values
    non_imputable_columns: dict[str, float]   # column -> null rate among valid rows
    column_roles: dict[str, str]              # column -> "id" | "protected" | "numeric" | "numeric_text" | "text" | "other"
    explanations: dict[int, list[dict[str, Any]]] = field(default_factory=dict)  # row position -> drivers
    learned: dict[str, Any] = field(default_factory=lambda: {"ran": False, "reason": "not_run"})
    date_formats: dict[str, dict[str, Any]] = field(default_factory=dict, repr=False)

    @property
    def n_rows(self) -> int:
        return int(self.row_ids.shape[0])

    # ---- masks -------------------------------------------------------------
    def mask(self, verdict: RowVerdict) -> np.ndarray:
        return self.severity == _SEVERITY[verdict]

    @property
    def exclude_mask(self) -> np.ndarray:
        return self.mask(RowVerdict.EXCLUDE)

    def exclude_mask_without(self, *codes: str) -> np.ndarray:
        """Rows excluded for any reason other than ``codes`` (used to leave dedupe to its own step)."""
        out = np.zeros(self.n_rows, dtype=bool)
        for f in self.flags:
            if f.verdict is RowVerdict.EXCLUDE and f.code not in codes:
                out |= f.mask
        return out

    @property
    def protect_mask(self) -> np.ndarray:
        return self.mask(RowVerdict.PROTECT)

    @property
    def review_mask(self) -> np.ndarray:
        return self.mask(RowVerdict.REVIEW)

    @property
    def fix_mask(self) -> np.ndarray:
        return self.mask(RowVerdict.FIX)

    @property
    def untouchable_mask(self) -> np.ndarray:
        """Rows whose existing/missing cell values must NOT be auto-modified (PROTECT, REVIEW, EXCLUDE)."""
        return ~self.fix_mask

    @property
    def protected_columns(self) -> frozenset[str]:
        """Columns marked strictly protected (user-protected or detected sensitive PII/credentials)."""
        return frozenset(c for c, r in self.column_roles.items() if r == "protected")

    @property
    def untouchable_columns(self) -> frozenset[str]:
        """Columns that must never be auto-imputed or altered by general cleaning."""
        return frozenset(c for c, r in self.column_roles.items() if r in ("id", "protected"))

    def is_untouchable_column(self, column: str) -> bool:
        return self.column_roles.get(column) in ("id", "protected")

    def _align_positions(self, row_ids: np.ndarray | None) -> tuple[np.ndarray, np.ndarray] | None:
        """Map requested ``row_ids`` to positions in ``self.row_ids``.

        Returns ``(dest_idx, src_idx)`` or ``None`` for trivial identity mapping.
        """
        if row_ids is None:
            return None
        row_ids = np.asarray(row_ids)
        if row_ids.ndim != 1 or (row_ids.size and row_ids.dtype.kind not in "iu"):
            raise ValueError("Row selection must contain one-dimensional integer identifiers")
        if np.array_equal(row_ids, self.row_ids):
            return None
        if row_ids.size == 0 or self.n_rows == 0:
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
        # Fast path when self.row_ids is dense 0..n-1 or strictly sorted.
        if np.array_equal(self.row_ids, np.arange(self.n_rows, dtype=self.row_ids.dtype)):
            valid_src = (row_ids >= 0) & (row_ids < self.n_rows)
            dest = np.flatnonzero(valid_src)
            src = row_ids[valid_src].astype(np.intp)
            return dest, src
        pos_map = {int(rid): i for i, rid in enumerate(self.row_ids)}
        dest_list: list[int] = []
        src_list: list[int] = []
        for dest_i, rid in enumerate(row_ids):
            src_i = pos_map.get(int(rid))
            if src_i is not None:
                dest_list.append(dest_i)
                src_list.append(src_i)
        return np.array(dest_list, dtype=np.intp), np.array(src_list, dtype=np.intp)

    def _remap(self, mask: np.ndarray, row_ids: np.ndarray | None) -> np.ndarray:
        aligned = self._align_positions(row_ids)
        if aligned is None:
            return mask
        assert row_ids is not None
        dest, src = aligned
        out = np.zeros(len(row_ids), dtype=bool)
        if dest.size:
            out[dest] = mask[src]
        return out

    def touchable_row_mask(
        self, allow_codes: tuple[str, ...] | None = None, row_ids: np.ndarray | None = None
    ) -> np.ndarray:
        """Rows authorized for automatic cell-level modification (FIX verdict only, never REVIEW/PROTECT/EXCLUDE)."""
        base = self.fix_mask
        if allow_codes is not None:
            code_mask = np.zeros(self.n_rows, dtype=bool)
            allowed = set(allow_codes)
            for f in self.flags:
                if f.verdict is RowVerdict.FIX and f.code in allowed and (f.code == "format_phone" or not self.is_untouchable_column(f.column or "")):
                    code_mask |= f.mask
            base = base & code_mask
        return self._remap(base, row_ids)

    def touchable_mask(
        self, column: str, code: str | None = None, row_ids: np.ndarray | None = None
    ) -> np.ndarray:
        """Per-row mask of cells in ``column`` that the engine authorizes touching for ``code`` (or any FIX code)."""
        n_out = len(row_ids) if row_ids is not None else self.n_rows
        if self.is_untouchable_column(column) and code not in (None, "format_phone"):
            return np.zeros(n_out, dtype=bool)
        if code == "impute" and column in self.non_imputable_columns:
            return np.zeros(n_out, dtype=bool)
        cells = np.zeros(self.n_rows, dtype=bool)
        for f in self.flags:
            if f.verdict is RowVerdict.FIX and f.column == column and (code is None or f.code == code):
                cells |= f.mask
        authorized = cells & self.fix_mask
        return self._remap(authorized, row_ids)

    def can_touch(self, position: int, column: str | None = None) -> bool:
        """Return True iff the engine authorizes mutating ``position`` (and ``column``, if provided)."""
        if position < 0 or position >= self.n_rows or self.severity[position] != _SEVERITY[RowVerdict.FIX]:
            return False
        if column is None:
            return True
        return any(
            f.verdict is RowVerdict.FIX and f.column == column and bool(f.mask[position])
            for f in self.flags
        )

    def cell_mask(self, code: str, column: str | None = None) -> np.ndarray:
        out = np.zeros(self.n_rows, dtype=bool)
        for f in self.flags:
            if f.code == code and (column is None or f.column == column):
                out |= f.mask
        return out

    def ids_with(self, code: str) -> np.ndarray:
        return self.row_ids[self.cell_mask(code)]

    # ---- reporting ---------------------------------------------------------
    def reasons_by_row(self) -> dict[int, list[str]]:
        reasons: dict[int, list[str]] = {}
        for f in self.flags:
            for pos in np.flatnonzero(f.mask):
                reasons.setdefault(int(pos), []).append(f.label)
        return reasons

    def audit_frame(self, include_protected: bool = False) -> pl.DataFrame:
        reasons = self.reasons_by_row()
        positions = np.arange(self.n_rows) if include_protected else np.array(sorted(reasons), dtype=int)
        return pl.DataFrame(
            {
                "row_id": [int(self.row_ids[p]) for p in positions],
                "verdict": [_BY_SEVERITY[int(self.severity[p])].value for p in positions],
                "reasons": [reasons.get(int(p), []) for p in positions],
                "why": [self.explain(int(p), reasons.get(int(p), [])) for p in positions],
                "authorized_edits": [
                    reasons.get(int(p), []) if self.severity[p] == _SEVERITY[RowVerdict.FIX] else []
                    for p in positions
                ],
            },
            schema={"row_id": pl.Int64, "verdict": pl.Utf8, "reasons": pl.List(pl.Utf8), "why": pl.Utf8,
                    "authorized_edits": pl.List(pl.Utf8)},
        )

    def explain(self, position: int, reasons: list[str] | None = None) -> str:
        drivers = self.explanations.get(position)
        if not drivers:
            verdict = _BY_SEVERITY[int(self.severity[position])]
            if verdict == RowVerdict.PROTECT:
                return "No automatic edit is warranted."
            if reasons is None:
                reasons = [f.label for f in self.flags if f.mask[position]]
            if any(label.startswith("contextual_missingness:") for label in reasons):
                return "This measure is missing throughout one category and usually present elsewhere. Preserve the record for review."
            if any(label.startswith("possible_summary:") for label in reasons):
                return "The label suggests a summary, but the surrounding records do not confirm it. Preserve the row for review."
            if any(label.startswith("possible_footer:") for label in reasons):
                return "Footer-like wording occurs in a narrative field. Preserve the entry for review."
            prefix = {
                RowVerdict.FIX: "Only the listed cell edits are eligible",
                RowVerdict.REVIEW: "Automatic edits are withheld",
                RowVerdict.EXCLUDE: "Omit this row from the cleaned copy",
            }[verdict]
            return f"{prefix} ({', '.join(reasons)})."
        parts = [
            f"{d['column']}={d['value']} ({d['note']})" if "note" in d
            else f"{d['column']}={d['value']} (expected about {d['expected']} given the rest of the row)"
            for d in drivers
        ]
        return "; ".join(parts)

    def summary(self) -> dict[str, Any]:
        n = self.n_rows
        counts = {v.value: int((self.severity == _SEVERITY[v]).sum()) for v in RowVerdict}
        by_reason: dict[str, int] = {}
        for f in self.flags:
            by_reason[f.code] = by_reason.get(f.code, 0) + f.count
        return {
            "rows_scanned": n,
            "verdicts": counts,
            "untouched_pct": round(counts["PROTECT"] / n * 100, 2) if n else 100.0,
            "touchable_rows": int(counts["FIX"]),
            "untouchable_rows": int(n - counts["FIX"]),
            "protected_columns": sorted(self.protected_columns),
            "id_columns": sorted(c for c, r in self.column_roles.items() if r == "id"),
            "numeric_text_columns": [c for c, role in self.column_roles.items() if role == "numeric_text"],
            "by_reason": dict(sorted(by_reason.items(), key=lambda kv: -kv[1])),
            "non_imputable_columns": {k: round(v, 4) for k, v in self.non_imputable_columns.items()},
            "learned": self.learned,
        }

    def to_dict(self, max_examples: int = 25) -> dict[str, Any]:
        """Render a bounded preview while retaining counts across the entire dataset."""
        if max_examples < 0:
            raise ValueError("max_examples must be non-negative")
        examples = []
        for start in range(0, self.n_rows, 4096):
            remaining = max_examples - len(examples)
            if not remaining:
                break
            positions = start + np.flatnonzero(self.severity[start:start + 4096])[:remaining]
            reasons = [[] for _ in positions]
            for flag in self.flags:
                for index in np.flatnonzero(flag.mask[positions]):
                    reasons[index].append(flag.label)
            for pos, labels in zip(positions, reasons):
                examples.append({
                    "row_id": int(self.row_ids[pos]),
                    "verdict": _BY_SEVERITY[int(self.severity[pos])].value,
                    "reasons": labels,
                    "why": self.explain(int(pos), labels),
                    "authorized_edits": labels if self.severity[pos] == _SEVERITY[RowVerdict.FIX] else [],
                })
        out = self.summary()
        out["examples"] = examples
        return out


# ─── Helpers ─────────────────────────────────────────────────────────────────
def _tokens(name: str) -> set[str]:
    split = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    split = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", split)
    return {t for t in re.split(r"[^a-z0-9]+", split.lower()) if t}


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _is_email_column(name: str) -> bool:
    toks = _tokens(name)
    return "email" in toks or ("e" in toks and "mail" in toks)


def _is_sensitive_column(name: str) -> bool:
    toks = _tokens(name)
    if toks & _SENSITIVE_TOKENS:
        return True
    if "card" in toks and (
        len(toks) == 1 or bool(toks & {"credit", "debit", "payment", "pay", "bank", "pan", "no", "num", "number"})
    ):
        return True
    if "social" in toks and "security" in toks:
        return True
    if "ip" in toks and (
        len(toks) == 1 or bool(toks & {"addr", "address", "client", "user", "remote", "src", "dst", "source"})
    ):
        return True
    if "mac" in toks and bool(toks & {"addr", "address"}):
        return True
    if bool(toks & {"account", "acct"}) and bool(toks & {"no", "num", "number", "iban", "routing", "swift", "bank"}):
        return True
    if "key" in toks and bool(toks & {"api", "auth", "access", "private", "signing", "encryption", "bearer", "oauth", "webhook", "master"}):
        return True
    return False


def _is_id_column(name: str) -> bool:
    toks = _tokens(name)
    if (toks & _ID_TOKENS) or _is_email_column(name):
        return True
    if "of" not in toks and (toks & _ID_SUFFIX_TOKENS) and (toks & _ID_ENTITY_TOKENS):
        return True
    return False


def _is_text(dtype: pl.DataType) -> bool:
    return dtype in (pl.Utf8, pl.String)


def _is_datetime_dtype(dtype: pl.DataType) -> bool:
    return dtype in (pl.Date, pl.Datetime)


@lru_cache(maxsize=64)
def _numeric_sentinels(placeholders: frozenset[str]) -> tuple[float, ...]:
    """Placeholders that are numbers (e.g. -999, -9999) are missing-value sentinels in numeric columns."""
    out: set[float] = set()
    for p in placeholders:
        try:
            v = float(p)
        except ValueError:
            continue
        if math.isfinite(v):
            out.add(v)
    return tuple(sorted(out))


def _null_float(n: int) -> pl.Series:
    return pl.Series(np.full(n, np.nan)).fill_nan(None)


def _null_where(s: pl.Series, mask: np.ndarray) -> pl.Series:
    """Float series with ``mask`` positions set to null."""
    if not mask.any():
        return s
    return s.zip_with(pl.Series(~mask), _null_float(len(s)))


def _sentinel_mask(s: pl.Series, sentinels: tuple[float, ...]) -> np.ndarray:
    if not sentinels or len(s) == 0:
        return np.zeros(len(s), dtype=bool)
    return s.is_in(list(sentinels)).fill_null(False).to_numpy().astype(bool)


def _parse_numeric_text(s: pl.Series) -> pl.Series:
    """Strict text -> Float64. Null when the text is not unambiguously a number.

    Accepts currency/percent symbols, accounting negatives ``(100)`` / ``100-``, and well-formed
    thousands grouping. Rejects ``"1 2"``, ``"1,5"``, ``"nan"``, ``"inf"`` and other lookalikes.
    """
    t = (
        s.str.replace_all(_ODD_SPACES, " ")
        .str.replace_all(_CURRENCY_PCT, "")
        .str.strip_chars()
        .str.replace(r"^\(\s*(.*?)\s*\)$", "-${1}")
        .str.replace(r"^(.*?)\s*-$", "-${1}")
        .str.strip_chars()
        .str.replace(r"^\+", "")
    )
    well_formed = t.str.contains(_PLAIN_NUMBER) | t.str.contains(_GROUPED_NUMBER)
    out = t.str.replace_all(r"[, ]", "").cast(pl.Float64, strict=False)
    keep = (well_formed & out.is_finite()).fill_null(False)
    return out.zip_with(keep, _null_float(len(s)))


def _blank_mask(
    s: pl.Series, placeholders: frozenset[str] | None = None, parsed: pl.Series | None = None
) -> np.ndarray:
    """True where a cell is missing: null/NaN/empty, a text placeholder, or a numeric sentinel."""
    dtype = s.dtype
    placeholders = placeholders or frozenset()
    sentinels = _numeric_sentinels(placeholders)
    if _is_text(dtype):
        stripped = s.str.strip_chars()
        m = s.is_null() | (stripped == "")
        if placeholders:
            m = m | stripped.str.to_lowercase().is_in(list(placeholders))
        out = m.fill_null(False).to_numpy().astype(bool)
        if sentinels:  # e.g. "-9,999" or "-999.0" in a text column
            p = parsed if parsed is not None else _parse_numeric_text(s)
            out = out | _sentinel_mask(p, sentinels)
        return out
    m = s.is_null() | s.is_nan() if dtype.is_float() else s.is_null()
    out = m.fill_null(False).to_numpy().astype(bool)
    if sentinels and dtype.is_numeric():
        out = out | _sentinel_mask(s.cast(pl.Float64, strict=False), sentinels)
    return out


def _to_model_array(vals: pl.Series) -> np.ndarray:
    """Float array for modelling: null, inf and absurd magnitudes all become NaN."""
    arr = vals.fill_null(float("nan")).to_numpy().astype(float)
    with np.errstate(invalid="ignore"):
        arr[~np.isfinite(arr) | (np.abs(arr) > 1e12)] = np.nan
    return arr


def _epoch_us(s: pl.Series) -> pl.Series:
    """Microseconds since epoch (UTC) for Date or Datetime of any unit / time zone."""
    if s.dtype == pl.Date:
        s = s.cast(pl.Datetime("us"))
    return s.dt.epoch("us")


# ─── Learned layer ───────────────────────────────────────────────────────────
def _model_matrix(
    data: pl.DataFrame,
    roles: dict[str, str],
    valid: np.ndarray,
    cfg: RowTriageConfig,
    *,
    blanks: dict[str, np.ndarray] | None = None,
    numeric_arrays: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Returns (numeric_features, categorical_codes). NaN marks missing; the model handles NaN natively."""
    numeric: dict[str, np.ndarray] = {}
    categorical: dict[str, np.ndarray] = {}
    n = data.height
    placeholders = cfg.placeholders if data.width >= 3 else frozenset()
    for c in data.columns:
        role = roles.get(c)
        if role in ("id", "protected"):
            continue
        s = data[c]
        if role in ("numeric", "numeric_text"):
            arr = numeric_arrays.get(c) if numeric_arrays is not None else None
            if arr is None:
                if role == "numeric":
                    raw_num = s.cast(pl.Float64, strict=False).fill_nan(None)
                else:
                    raw_num = _parse_numeric_text(s)
                if blanks is not None and c in blanks:
                    raw_num = _null_where(raw_num, blanks[c])
                else:
                    raw_num = _null_where(raw_num, _blank_mask(s, placeholders))
                arr = _to_model_array(raw_num)
            numeric[c] = arr
        elif _is_datetime_dtype(s.dtype):
            try:
                arr = _epoch_us(s).cast(pl.Float64).fill_null(float("nan")).to_numpy().astype(float) / 86_400_000_000.0
            except Exception as exc:
                logger.warning("Learned layer: date column %r skipped (%s)", c, exc)
                continue
            arr[~np.isfinite(arr)] = np.nan
            numeric[c] = arr
        elif role == "text":
            b_mask = blanks[c] if (blanks is not None and c in blanks) else _blank_mask(s, placeholders)
            keep = valid & ~b_mask
            sub = s.filter(pl.Series(keep))
            if 2 <= sub.n_unique() <= cfg.learned_max_categories:
                cats = sub.unique().sort()
                lookup = pl.DataFrame({"v": cats, "code": np.arange(cats.len(), dtype=np.float64)})
                frame = pl.DataFrame({"v": s, "__i": np.arange(n)})
                joined = frame.join(lookup, on="v", how="left").sort("__i")
                codes = joined["code"].fill_null(float("nan")).to_numpy().astype(float)
                codes[~keep] = np.nan  # missing categories are NaN (portable across scikit-learn versions)
                categorical[c] = codes
    return numeric, categorical


def _oof_predictions(
    F: np.ndarray, y: np.ndarray, cat_mask: np.ndarray, valid_pos: np.ndarray, cfg: RowTriageConfig,
    exclude_from_training: np.ndarray | None = None,
):
    """Out-of-fold predictions so a row is never judged by a model that memorised it."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    # SeedSequence with a salt: fold labels can never coincide with a user's own seeded data
    rng = np.random.default_rng([cfg.random_state, 0x5EED])
    # Only finite targets are usable (HistGradientBoostingRegressor rejects inf/-inf)
    known = valid_pos[np.isfinite(y[valid_pos])]
    folds = rng.integers(0, cfg.learned_folds, known.size)
    pred = np.full(y.shape[0], np.nan)
    # NaN is supported natively, inf raises ValueError
    F_clean = np.where(np.isinf(F), np.nan, F)
    for k in range(cfg.learned_folds):
        train = known[folds != k]
        if exclude_from_training is not None:
            train = train[~exclude_from_training[train]]
        test = known[folds == k]
        if train.size > cfg.learned_fit_sample:
            train = rng.choice(train, cfg.learned_fit_sample, replace=False)
        if train.size < 30 or test.size == 0:
            continue
        model = HistGradientBoostingRegressor(
            max_iter=40,
            early_stopping=True,
            n_iter_no_change=5,
            learning_rate=0.1,
            max_leaf_nodes=15,
            categorical_features=cat_mask if cat_mask.any() else None,
            random_state=cfg.random_state,
        )
        model.fit(F_clean[train], y[train])
        pred[test] = model.predict(F_clean[test])
    return pred, known


def _robust_sigma(r: np.ndarray) -> float:
    if r.size == 0:
        return 0.0
    r_finite = r[np.isfinite(r) & (np.abs(r) < 1e12)]
    if r_finite.size == 0:
        return 0.0
    med = np.median(r_finite)
    sig = float(np.median(np.abs(r_finite - med))) * 1.4826
    with np.errstate(all="ignore"):
        return sig if sig > 0 else float(np.std(r_finite))


def _scaled_residuals(
    resid: np.ndarray, F_rows: np.ndarray, base_sigma: float, cfg: RowTriageConfig,
    fit_mask: np.ndarray | None = None,
) -> np.ndarray:
    """|residual| / error scale, where the scale depends on which predictors were missing for that row.

    ``fit_mask`` marks the rows allowed to define each scale, so the global scale and the per-pattern
    scales are all estimated from the same (outlier-free) population.
    """
    if fit_mask is None:
        fit_mask = np.ones(resid.shape[0], dtype=bool)
    sigma = np.full(resid.shape[0], base_sigma)
    nan = np.isnan(F_rows)
    cols = np.flatnonzero(nan.any(axis=0))
    if cols.size:
        cols = cols[np.argsort(-nan[:, cols].sum(axis=0), kind="stable")][:20]
        pattern = np.zeros(len(resid), dtype=np.uint32)
        for bit, column in enumerate(cols):
            pattern |= nan[:, column].astype(np.uint32) << bit
        # Visit each missingness group once. A full row scan per pattern becomes
        # quadratic on wide datasets with many distinct missingness patterns.
        order = np.argsort(pattern, kind="stable")
        sorted_patterns = pattern[order]
        starts = np.r_[0, np.flatnonzero(np.diff(sorted_patterns)) + 1]
        ends = np.r_[starts[1:], order.size]
        for group in np.flatnonzero(ends - starts >= cfg.learned_min_group):
            members = order[starts[group]:ends[group]]
            fit = members[fit_mask[members]]
            if fit.size >= cfg.learned_min_group:
                scale = _robust_sigma(resid[fit])
                if scale > 0:
                    sigma[members] = scale
    return np.abs(resid) / sigma


def _r2(y: np.ndarray, resid: np.ndarray) -> float:
    with np.errstate(all="ignore"):
        var_y = float(np.var(y))
        return 1.0 - float(np.mean(np.square(resid))) / var_y if var_y > 0 else 0.0


def _learned_layer(
    data: pl.DataFrame,
    roles: dict[str, str],
    blanks: dict[str, np.ndarray],
    valid: np.ndarray,
    numeric_arrays: dict[str, np.ndarray],
    cfg: RowTriageConfig,
    flags: list[RowFlag],
    explanations: dict[int, list[dict[str, Any]]],
) -> dict[str, Any]:
    """
    Cross-column consistency. Each numeric column is predicted from the others; a cell is flagged when its
    actual value is far from what the rest of the row implies. Adds REVIEW flags only, never FIX or EXCLUDE.
    Columns the others cannot explain (R2 below the gate) are skipped, so ordinary spread is not treated as error.
    """
    n_valid = int(valid.sum())
    if n_valid < cfg.learned_min_rows:
        return {"ran": False, "reason": f"too_few_rows ({n_valid} < {cfg.learned_min_rows})"}
    try:
        import sklearn  # noqa: F401
    except ImportError:
        logger.warning("scikit-learn not installed; learned row layer skipped")
        return {"ran": False, "reason": "scikit-learn_not_installed"}

    numeric, categorical = _model_matrix(
        data, roles, valid, cfg, blanks=blanks, numeric_arrays=numeric_arrays
    )
    if not numeric or len(numeric) + len(categorical) < 2:
        return {"ran": False, "reason": "too_few_usable_columns"}

    names = list(numeric)[: cfg.learned_max_predictors] + list(categorical)[: max(0, cfg.learned_max_predictors - len(numeric))]
    full = np.column_stack([numeric[c] if c in numeric else categorical[c] for c in names])
    is_cat = np.array([c in categorical for c in names])
    valid_pos = np.flatnonzero(valid)

    skipped: dict[str, str] = {}

    def _is_learnable_target(col: str) -> bool:
        arr = numeric[col][valid_pos]
        with np.errstate(all="ignore"):
            finite = arr[np.isfinite(arr) & (np.abs(arr) < 1e12)]
            if finite.size < cfg.learned_min_rows or float(np.var(finite)) <= 0.0:
                return False
        # Skip binary/constant columns as regression targets while keeping them as predictors.
        sample = finite[:2048]
        if np.unique(sample).size <= 2 and np.unique(finite).size <= 2:
            return False
        return True

    learnable_numeric = []
    for c in numeric:
        if c not in names:
            continue
        if _is_learnable_target(c):
            learnable_numeric.append(c)
        else:
            skipped[c] = "constant_or_binary_target"

    # judge columns with the fewest gaps first
    targets = sorted(
        learnable_numeric,
        key=lambda c: float(np.isnan(numeric[c][valid_pos]).mean()),
    )[: cfg.learned_max_targets]

    judged: dict[str, dict[str, float]] = {}
    total_mask = np.zeros(data.height, dtype=bool)
    for c in targets:
        j = names.index(c)
        keep_cols = [i for i in range(len(names)) if i != j]
        F = full[:, keep_cols]
        y = numeric[c]
        pred, known = _oof_predictions(F, y, is_cat[keep_cols], valid_pos, cfg)
        ok = known[~np.isnan(pred[known])]
        if ok.size < cfg.learned_min_rows:
            skipped[c] = "too_few_known_values"
            continue
        with np.errstate(all="ignore"):
            finite_mask = np.isfinite(y[ok]) & (np.abs(y[ok]) < 1e12) & np.isfinite(pred[ok]) & (np.abs(pred[ok]) < 1e12)
        if finite_mask.sum() < cfg.learned_min_rows:
            skipped[c] = "too_few_finite_values"
            continue
        ok = ok[finite_mask]
        resid = y[ok] - pred[ok]
        r2 = _r2(y[ok], resid)
        if r2 < cfg.learned_min_r2:
            skipped[c] = f"not_explained_by_other_columns (r2={r2:.2f})"
            continue
        sigma = _robust_sigma(resid)
        if sigma <= 0:
            skipped[c] = "zero_residual_spread"
            continue

        # Refit once without the rows that look wrong, so bad rows cannot teach the model that bad is normal.
        fit = np.ones(ok.size, dtype=bool)
        first = np.zeros(data.height, dtype=bool)
        first[ok[np.abs(resid) / sigma >= cfg.learned_z_threshold]] = True
        if first.any():
            pred2, _ = _oof_predictions(F, y, is_cat[keep_cols], valid_pos, cfg, exclude_from_training=first)
            ok2 = known[~np.isnan(pred2[known])]
            with np.errstate(all="ignore"):
                ok2 = ok2[np.isfinite(pred2[ok2]) & (np.abs(pred2[ok2]) < 1e12)]
            if ok2.size >= cfg.learned_min_rows:
                pred, ok = pred2, ok2
                resid = y[ok] - pred[ok]
                fit = ~first[ok]
                if fit.sum() < cfg.learned_min_rows:
                    fit = np.ones(ok.size, dtype=bool)
                sigma_fit = _robust_sigma(resid[fit])
                if sigma_fit > 0:
                    sigma = sigma_fit
                r2 = _r2(y[ok][fit], resid[fit])  # report/gate on the final model, not the first pass
                if r2 < cfg.learned_min_r2:
                    skipped[c] = f"not_explained_by_other_columns (r2={r2:.2f})"
                    continue

        z = _scaled_residuals(resid, F[ok], sigma, cfg, fit)
        z = np.where(np.isfinite(z), z, 0.0)
        threshold = max(cfg.learned_z_threshold, cfg.learned_tail_multiple * float(np.percentile(z, 99)))
        hit = z >= threshold
        cap = int(cfg.learned_max_flag_share * ok.size)
        if hit.sum() > cap:
            # keep exactly the `cap` worst cells (ties must not push the count past the cap)
            idx = np.flatnonzero(hit)
            idx = idx[np.argsort(-z[idx], kind="stable")[:cap]]
            hit = np.zeros_like(hit)
            hit[idx] = True
        judged[c] = {"r2": round(r2, 3), "flagged": int(hit.sum()), "threshold": round(float(threshold), 1)}
        if not hit.any():
            continue
        mask = np.zeros(data.height, dtype=bool)
        mask[ok[hit]] = True
        flags.append(RowFlag(RowVerdict.REVIEW, "relationship_violation", c, mask))
        total_mask |= mask
        is_date_col = _is_datetime_dtype(data[c].dtype)
        for pos, zz in zip(ok[hit], z[hit]):
            exp = pred[pos]
            if is_date_col and math.isfinite(float(exp)) and -719162 <= float(exp) <= 2932896:
                dt_exp = datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(days=float(exp))
                exp_txt: Any = dt_exp.date().isoformat() if data[c].dtype == pl.Date else dt_exp.strftime("%Y-%m-%d %H:%M")
            else:
                exp_txt = int(round(exp)) if float(exp).is_integer() or abs(exp) >= 100 else round(float(exp), 2)
            explanations.setdefault(int(pos), []).append(
                {"column": c, "value": data[c][int(pos)], "expected": exp_txt, "z": round(float(zz), 1)}
            )

    for pos in explanations:
        explanations[pos].sort(key=lambda d: -d["z"])
        del explanations[pos][3:]

    logger.info("Learned layer: judged %d columns, %d rows flagged", len(judged), int(total_mask.sum()))
    return {
        "ran": True,
        "reason": "ok",
        "method": "cross_column_prediction",
        "judged_columns": judged,
        "skipped_columns": skipped,
        "rows_flagged": int(total_mask.sum()),
    }


def _run_layer(
    name: str,
    fn: Callable[[list[RowFlag], dict[int, list[dict[str, Any]]]], Any],
    flags: list[RowFlag],
    explanations: dict[int, list[dict[str, Any]]],
) -> Any:
    """Run an optional layer atomically: any failure leaves flags/explanations exactly as they were."""
    work_flags = list(flags)
    work_expl = {k: [dict(d) for d in v] for k, v in explanations.items()}
    try:
        info = fn(work_flags, work_expl)
    except Exception as exc:  # optional layers must never take the whole triage down
        logger.exception("%s layer failed; continuing without it", name)
        return {"ran": False, "reason": "error", "error": type(exc).__name__}
    flags[:] = work_flags
    explanations.clear()
    explanations.update(work_expl)
    return info


# ─── Sparse rows ─────────────────────────────────────────────────────────────
def _sparse_limit(ncols: int, cfg: RowTriageConfig) -> int:
    """Max filled cells for a row to count as sparse. Never below 1, so an id-only row is always sparse."""
    return max(1, int(cfg.sparse_fill_ratio * ncols))


def _apply_pii_protection(data: pl.DataFrame, roles: dict[str, str], protected_explicit: frozenset[str]) -> None:
    """Promote unnamed or numeric columns carrying real PII/credentials (SSN, PAN/Card, API key, IPv4) to 'protected'."""
    try:
        from app.services.pii_guard import PIIGuard, verify_luhn_checksum
    except Exception:
        return

    for c in data.columns:
        if roles.get(c) in ("id", "protected") or c in protected_explicit:
            continue
        s = data[c]
        if _is_text(s.dtype):
            nn = s.drop_nulls()
            if nn.len() == 0:
                continue
            sample = nn.head(150).to_list()
            counts: dict[str, int] = {}
            for val in sample:
                kind = PIIGuard.classify_value(val)
                if kind in ("SSN", "CREDIT_CARD", "API_KEY", "IPV4"):
                    counts[kind] = counts.get(kind, 0) + 1
            if counts:
                top_cnt = max(counts.values())
                if top_cnt >= 3 or (top_cnt / len(sample)) >= 0.20:
                    roles[c] = "protected"
        elif s.dtype.is_integer():
            nn = s.drop_nulls()
            if nn.len() < 5:
                continue
            sample = nn.head(50).to_list()
            big = [str(int(v)) for v in sample if isinstance(v, int) and 10**13 <= v <= 10**19]
            if len(big) >= 5 and sum(verify_luhn_checksum(x) for x in big) / len(sample) >= 0.50:
                roles[c] = "protected"


def sparse_row_mask(df: pl.DataFrame, config: RowTriageConfig | None = None) -> np.ndarray:
    """Rows with almost nothing filled. The pipeline must never impute these (it would invent a record)."""
    cfg = config or RowTriageConfig()
    cols = [c for c in df.columns if c != ROW_ID]
    if df.height == 0 or len(cols) < cfg.sparse_min_columns:
        return np.zeros(df.height, dtype=bool)
    placeholders = cfg.placeholders if len(cols) >= 3 else frozenset()
    col_blank = {c: _blank_mask(df[c], placeholders) for c in cols}
    filled = np.zeros(df.height, dtype=np.int32)
    payload_cols = [
        c for c in cols
        if c not in cfg.protected_columns and not _is_sensitive_column(c) and not _is_id_column(c)
    ]
    payload_filled = np.zeros(df.height, dtype=np.int32)
    for c in cols:
        present = (~col_blank[c]).astype(np.int32)
        filled += present
        if c in payload_cols:
            payload_filled += present
    sparse = (filled > 0) & (filled <= _sparse_limit(len(cols), cfg))
    if len(payload_cols) >= 4:
        sparse |= (filled > 0) & (payload_filled == 0)
    return sparse


def _flag_contextual_missingness(
    data: pl.DataFrame, roles: dict[str, str], blanks: dict[str, np.ndarray],
    valid: np.ndarray, cfg: RowTriageConfig, flags: list[RowFlag], date_formats: dict,
) -> None:
    # A missing measure can be inapplicable to one entire class of records.
    # For example, sales may never have a refund amount. Global missingness
    # alone would authorize filling those sales with the median refund.
    n = data.height
    n_valid = int(valid.sum())
    imputations = [f for f in flags if f.code == "impute" and roles.get(f.column) in ("numeric", "numeric_text")]
    if imputations and n_valid >= max(20, cfg.min_rows_for_stats):
        contexts = 0
        for context in data.columns:
            if roles[context] != "text" or context in date_formats or data[context].n_unique() > 33:
                continue
            categories = data[context].cast(pl.Categorical).to_physical().to_numpy()
            known = valid & ~blanks[context]
            levels, codes = np.unique(categories[known], return_inverse=True)
            if not 2 <= len(levels) <= 32:
                continue
            contexts += 1
            sizes = np.bincount(codes)
            for flag in imputations:
                missing = blanks[flag.column][known]
                missing_counts = np.bincount(codes[missing], minlength=len(sizes))
                observed = sizes - missing_counts
                outside = sizes.sum() - sizes
                group = ((sizes >= 5) & (missing_counts == sizes) & (outside >= 15)
                         & (observed.sum() - observed >= 0.95 * outside))
                if group.any():
                    hold = np.zeros(n, dtype=bool)
                    hold[known] = group[codes]
                    hold &= flag.mask
                    if hold.any():
                        flags.append(RowFlag(RowVerdict.REVIEW, "contextual_missingness", flag.column, hold, context))
            if contexts == 8:
                break


# ─── Engine ──────────────────────────────────────────────────────────────────
def triage_rows(df: pl.DataFrame, config: RowTriageConfig | None = None) -> RowTriageResult:
    """Classify every row of ``df``. ``df`` may carry a ROW_ID column to keep ids stable across steps."""
    cfg = config or RowTriageConfig()
    n = df.height
    if ROW_ID in df.columns and n:
        identity = df[ROW_ID]
        if not identity.dtype.is_integer() or identity.null_count() or identity.n_unique() != n:
            raise ValueError(f"{ROW_ID} must contain unique, non-null integer row identifiers")
        ids = identity.cast(pl.Int64, strict=True).to_numpy()
    else:
        ids = np.arange(n, dtype=np.int64)
    data = df.drop(ROW_ID) if ROW_ID in df.columns else df
    cols = data.columns
    flags: list[RowFlag] = []
    roles: dict[str, str] = {}

    def add(verdict: RowVerdict, code: str, column: str | None, mask: np.ndarray) -> None:
        if mask.any():
            flags.append(RowFlag(verdict, code, column, mask.astype(bool)))

    if n == 0 or not cols:
        return RowTriageResult(ids, [], np.zeros(n, dtype=np.int8), {}, {})

    ncols = len(cols)
    # One rule for placeholders everywhere: on tables with fewer than 3 columns they are not trusted.
    placeholders = cfg.placeholders if ncols >= 3 else frozenset()
    sentinels = _numeric_sentinels(placeholders)

    text_cols = [c for c in cols if _is_text(data[c].dtype)]
    for c in cols:
        if c in cfg.protected_columns or _is_sensitive_column(c):
            roles[c] = "protected"
        elif _is_id_column(c):
            roles[c] = "id"
        elif data[c].dtype.is_numeric():
            roles[c] = "numeric"
        elif _is_text(data[c].dtype):
            roles[c] = "text"
        else:
            roles[c] = "other"

    _apply_pii_protection(data, roles, cfg.protected_columns)

    # strict numeric view of every text column (a stray header row can turn numeric columns into text)
    parsed: dict[str, pl.Series] = {}
    parsed_ok: dict[str, np.ndarray] = {}
    raw_parsed: dict[str, pl.Series] = {}
    for c in text_cols:
        raw = _parse_numeric_text(data[c])
        raw_parsed[c] = raw
        parsed_ok[c] = raw.is_not_null().to_numpy().astype(bool)

    # blank matrix, one bool array per column (null/NaN/empty, text placeholders, numeric sentinels)
    blanks: dict[str, np.ndarray] = {}
    placeholder_np: dict[str, np.ndarray] = {}  # text cells that are non-null but stand in for "missing"
    for c in cols:
        if c in raw_parsed:
            blanks[c] = _blank_mask(data[c], placeholders, parsed=raw_parsed[c])
            placeholder_np[c] = blanks[c] & ~data[c].is_null().to_numpy().astype(bool)
            parsed[c] = _null_where(raw_parsed[c], blanks[c])
        else:
            blanks[c] = _blank_mask(data[c], placeholders)
        # Codes such as "NA" or -999 may be literal identifiers. Their presence
        # keeps a sparse record alive even when every measurement is missing.
        if roles[c] in ("id", "protected"):
            blanks[c] = _blank_mask(data[c], frozenset())

    # clean numeric view of numeric columns: NaN -> null, sentinels -> null
    num_vals: dict[str, pl.Series] = {}
    sentinel_np: dict[str, np.ndarray] = {}
    for c in cols:
        if roles[c] == "numeric":
            v = data[c].cast(pl.Float64, strict=False).fill_nan(None)
            sentinel_np[c] = _sentinel_mask(v, sentinels)
            num_vals[c] = _null_where(v, sentinel_np[c])

    filled = np.zeros(n, dtype=np.int32)
    payload_cols = [c for c in cols if roles[c] not in ("id", "protected")]
    payload_filled = np.zeros(n, dtype=np.int32)
    for c in cols:
        present = (~blanks[c]).astype(np.int32)
        filled += present
        if roles[c] not in ("id", "protected"):
            payload_filled += present

    # 1. Structural: blank rows
    add(RowVerdict.EXCLUDE, "blank_row", None, filled == 0)

    # 2. Structural: footer notes (single text cell among the last non-blank rows, note-like)
    if ncols >= 3 and cfg.footer_scan_rows:
        tail = np.zeros(n, dtype=bool)
        non_blank_pos = np.flatnonzero(filled > 0)
        if non_blank_pos.size:
            tail[non_blank_pos[-cfg.footer_scan_rows :]] = True
        single = filled == 1
        for c in text_cols:
            s = data[c]
            looks_like_note = s.str.contains("(?i)" + _NOTE_LABEL.pattern).fill_null(False).to_numpy()
            candidate = single & tail & ~blanks[c] & looks_like_note
            if _tokens(c) & {"description", "comment", "comments", "note", "notes", "memo", "message", "feedback"}:
                add(RowVerdict.REVIEW, "possible_footer", c, candidate)
            else:
                add(RowVerdict.EXCLUDE, "footer_note", c, candidate)

    # 3. Structural: repeated header rows
    if len(text_cols) >= 2:
        needed = max(2, math.ceil(len(text_cols) / 2))
        hits = np.zeros(n, dtype=np.int32)
        for c in text_cols:
            target = _norm(c)
            if not target:
                continue
            m = (
                data[c].str.to_lowercase().str.replace_all(r"[^a-z0-9]+", "").fill_null("") == target
            ).to_numpy()
            hits += m.astype(np.int32)
        # A populated measurement or a different text value is evidence of a record.
        add(RowVerdict.EXCLUDE, "repeated_header", None, (hits >= needed) & (hits == filled))

    # 4. Structural: summary / total rows
    for c in text_cols[: cfg.summary_column_scan]:
        s = data[c]
        label = s.str.contains("(?i)" + _SUMMARY_LABEL.pattern).fill_null(False)
        label = label & s.str.len_chars().fill_null(0).le(40)
        label_np = label.to_numpy().astype(bool)
        if not label_np.any():
            continue
        if n >= cfg.min_rows_for_stats and label_np.sum() > cfg.summary_max_share * n:
            continue  # frequent label: it is a category value, not a total row
        other_non_measure_filled = np.zeros(n, dtype=bool)
        for o in cols:
            if o == c:
                continue
            if roles[o] in ("id", "protected") or _is_datetime_dtype(data[o].dtype) or data[o].dtype in (pl.Boolean, pl.Categorical):
                other_non_measure_filled |= ~blanks[o]
            elif o in parsed_ok:
                other_non_measure_filled |= ~blanks[o] & ~parsed_ok[o]
        others_filled = filled - (~blanks[c]).astype(np.int32)
        candidates = label_np & ~other_non_measure_filled & (others_filled >= 1)
        if not candidates.any():
            continue
        # In exports with a regular record key, a total usually replaces or omits
        # that key. In narrow category/measure tables the label alone is ambiguous.
        supported = np.full(n, roles[c] == "id", dtype=bool)
        for key in cols:
            if key != c and roles[key] == "id" and (~blanks[key]).sum() >= 0.9 * n:
                supported |= blanks[key]
        # Reconcile sum labels against the immediately preceding block of detail.
        # Missing observations are ignored; every populated measure must agree.
        start = 0
        for pos in np.flatnonzero(candidates):
            if not supported[pos] and pos - start >= 2 and re.fullmatch(
                r"(?:grand\s+total|sub\s*-?\s*total|total|sum)\s*:?", str(s[int(pos)]).strip(), re.I
            ):
                matches = []
                for measure in cols:
                    if measure == c or blanks[measure][pos]:
                        continue
                    values = num_vals.get(measure)
                    if values is None:
                        values = parsed.get(measure)
                    if values is None:
                        matches.append(False)
                        break
                    detail = values.slice(start, int(pos) - start).drop_nulls()
                    total = values[int(pos)]
                    matches.append(total is not None and abs(total) < 2**53 and detail.len() >= 2 and
                                   detail.abs().max() < 2**53 and
                                   math.isclose(detail.sum(), total, rel_tol=0.0, abs_tol=1e-8))
                supported[pos] = bool(matches) and all(matches)
            start = int(pos) + 1
        add(RowVerdict.EXCLUDE, "summary_row", c, candidates & supported)
        add(RowVerdict.REVIEW, "possible_summary", c, candidates & ~supported)

    # 5. Structural: exact duplicates (later copies only)
    if cfg.dedupe_exact:
        try:
            key_expr = pl.col(cols[0]).is_first_distinct() if ncols == 1 else pl.struct(pl.all()).is_first_distinct()
            dup = ~data.select(key_expr).to_series().to_numpy().astype(bool)
            add(RowVerdict.EXCLUDE, "exact_duplicate", None, dup & (filled > 0))
        except Exception as exc:  # unsupported dtype inside struct
            logger.warning("Duplicate check skipped: %s", exc)

    # 6. Sparse rows (REVIEW, and barred from FIX mutations below)
    sparse_mask = np.zeros(n, dtype=bool)
    if ncols >= cfg.sparse_min_columns:
        already_footer = np.zeros(n, dtype=bool)
        for f in flags:
            if f.code == "footer_note":
                already_footer |= f.mask
        sparse_mask = (
            (filled > 0)
            & ((filled <= _sparse_limit(ncols, cfg)) | ((len(payload_cols) >= 4) & (payload_filled == 0)))
            & ~already_footer
        )
        add(RowVerdict.REVIEW, "sparse_row", None, sparse_mask)

    # valid rows = not structurally excluded; all statistics use them
    excluded_so_far = np.zeros(n, dtype=bool)
    for f in flags:
        if f.verdict is RowVerdict.EXCLUDE:
            excluded_so_far |= f.mask
    valid = ~excluded_so_far
    n_valid = int(valid.sum())
    non_imputable: dict[str, float] = {}
    numeric_arrays: dict[str, np.ndarray] = {}

    from app.services.date_cleaning import analyze_date_column, canonical_date_text_mask, parse_date_series
    date_formats = {}

    # 7. Column-level checks
    for c in cols:
        role = roles[c]
        s = data[c]

        tokens = _tokens(c)
        named_phone = bool(tokens & {"phone", "mobile", "cell", "tel", "telephone", "fax", "whatsapp"})
        named_phone |= "contact" in tokens and bool(tokens & {"number", "no", "num"})
        if role != "protected" and named_phone:
            roles[c] = "id"
            if _is_text(s.dtype):
                dirty = s.str.contains(r"^[\s\-‐‑‒–—−]|\s$").fill_null(False).to_numpy()
            elif s.dtype.is_numeric():
                dirty = (s < 0).fill_null(False).to_numpy()
            else:
                dirty = np.zeros(n, dtype=bool)
            add(RowVerdict.FIX, "format_phone", c, dirty & valid & ~sparse_mask)
            continue

        if role == "text":
            date_info = analyze_date_column(s, col_name=c, placeholders=cfg.placeholders)
            if date_info.get("is_date_column"):
                date_formats[c] = date_info
                canonical = canonical_date_text_mask(s, date_info["kind"]).to_numpy()
                if date_info.get("needs_standardization") or (valid & ~blanks[c] & ~canonical).any():
                    date_info["needs_standardization"] = True
                    converted, _ = parse_date_series(s, col_name=c, kind=date_info["kind"],
                        day_first=date_info["day_first"], allow_numeric_dates=date_info["allow_numeric_dates"],
                        placeholders=cfg.placeholders)
                    parsed_dates = converted.is_not_null().to_numpy()
                    invalid = ~parsed_dates & ~blanks[c]
                    add(RowVerdict.REVIEW, "unparsed_date", c, invalid & valid)
                    add(RowVerdict.FIX, "format_date", c, parsed_dates & ~canonical & valid & ~sparse_mask)
                continue

        # id / protected columns are never modified, imputed, or outlier-clipped.
        # Non-protected email columns still get format REVIEW validation (no FIX).
        if role in ("id", "protected"):
            if (
                role == "id"
                and _is_email_column(c)
                and c not in cfg.protected_columns
                and _is_text(s.dtype)
            ):
                bad = (~s.str.contains(r"^[^@\s]+@(?:[^@\s.]+\.)+[^@\s.]+$").fill_null(True)).to_numpy().astype(bool)
                add(RowVerdict.REVIEW, "invalid_email", c, bad & ~placeholder_np[c] & valid)
            continue

        numeric_text = False
        if role == "text":
            cand = valid & ~blanks[c]
            total = int(cand.sum())
            if total >= 5:
                rate = float((parsed_ok[c] & cand).sum()) / total
                if rate >= cfg.type_majority:
                    numeric_text = True
                    roles[c] = "numeric_text"
                    if rate < 1.0:
                        add(RowVerdict.REVIEW, "type_violation", c, cand & ~parsed_ok[c])

        is_num = role == "numeric" or numeric_text
        vals = num_vals[c] if role == "numeric" else (parsed[c] if numeric_text else None)
        if is_num and vals is not None:
            numeric_arrays[c] = _to_model_array(vals)

        # 7a. masked nulls: cells that are not null but stand in for "missing" (placeholders / sentinels).
        # Never auto-rewrite sparse rows.
        if placeholders:
            if role == "text":
                add(RowVerdict.FIX, "masked_null", c, placeholder_np[c] & valid & ~sparse_mask)
            elif role == "numeric":
                add(RowVerdict.FIX, "masked_null", c, sentinel_np[c] & valid & ~sparse_mask)

        # 7b. missing values: safe to impute only when the column is mostly present, and never in sparse rows
        if (is_num or role == "text") and n_valid:
            null_rate = float((blanks[c] & valid).sum()) / n_valid
            if null_rate > 0:
                if null_rate <= cfg.max_impute_null_rate:
                    add(RowVerdict.FIX, "impute", c, blanks[c] & valid & ~sparse_mask)
                else:
                    non_imputable[c] = null_rate

        # 7b-extra. Date/Datetime and all-Null columns: track high null rate for the imputation gate
        if role == "other" and (_is_datetime_dtype(s.dtype) or s.dtype == pl.Null) and n_valid:
            null_rate = float((blanks[c] & valid).sum()) / n_valid
            if null_rate > cfg.max_impute_null_rate:
                non_imputable[c] = null_rate

        # 7c. outliers (flag only, never changed here); nulls (incl. former NaN / sentinels) are never outliers
        if is_num and vals is not None and n_valid >= cfg.min_rows_for_stats:
            valid_vals = vals.filter(pl.Series(valid)).drop_nulls()
            finite_vals = valid_vals.filter(valid_vals.is_finite())
            if finite_vals.len() >= cfg.min_rows_for_stats:
                q1, q3 = finite_vals.quantile(0.25), finite_vals.quantile(0.75)
                if q1 is not None and q3 is not None and q3 > q1:
                    iqr = q3 - q1
                    lo, hi = q1 - cfg.outlier_iqr_k * iqr, q3 + cfg.outlier_iqr_k * iqr
                    out = ((vals < lo) | (vals > hi)).fill_null(False).to_numpy().astype(bool) & valid
                    add(RowVerdict.REVIEW, "outlier", c, out)

        # 7d. business rules (flag only)
        toks = _tokens(c)
        signed_ok = bool(toks & _SIGNED_OK_TOKENS)
        if role == "text" and not numeric_text and _is_email_column(c):
            bad = (~s.str.contains(r"^[^@\s]+@(?:[^@\s.]+\.)+[^@\s.]+$").fill_null(True)).to_numpy().astype(bool)
            add(RowVerdict.REVIEW, "invalid_email", c, bad & ~blanks[c] & valid)
        if is_num and vals is not None and "age" in toks and not (toks & _AGE_NON_PERSON_TOKENS):
            bad = ((vals < 0) | (vals > 120)).fill_null(False).to_numpy().astype(bool)
            add(RowVerdict.REVIEW, "age_out_of_range", c, bad & valid)
        if is_num and vals is not None and toks & _MONETARY_TOKENS and not signed_ok:
            bad = (vals < 0).fill_null(False).to_numpy().astype(bool) & valid
            bad_cnt = int(bad.sum())
            non_null_cnt = int((~blanks[c] & valid).sum())
            # If >5% (>=5 rows) of a generic accounting amount/total/subtotal/revenue column is negative,
            # signed values reflect debits/adjustments rather than stray typos.
            is_generic_amt = bool(toks & {"amount", "total", "subtotal", "revenue"})
            if bad_cnt > 0 and not (is_generic_amt and bad_cnt >= 5 and non_null_cnt > 0 and (bad_cnt / non_null_cnt) > 0.05):
                add(RowVerdict.REVIEW, "negative_monetary", c, bad)
        if is_num and vals is not None and toks & _QUANTITY_TOKENS and not signed_ok:
            bad = (vals < 0).fill_null(False).to_numpy().astype(bool)
            add(RowVerdict.REVIEW, "negative_quantity", c, bad & valid)

    _flag_contextual_missingness(data, roles, blanks, valid, cfg, flags, date_formats)

    # 8. Cross-column rule: an end-type date earlier than the start-type date
    date_cols = [c for c in cols if _is_datetime_dtype(data[c].dtype)]
    if len(date_cols) >= 2:
        start = next((c for c in date_cols if _tokens(c) & _START_TOKENS), None)
        if start is not None:
            try:
                start_us = _epoch_us(data[start])
                for end in date_cols:
                    if end == start or not (_tokens(end) & _END_TOKENS):
                        continue
                    bad = (_epoch_us(data[end]) < start_us).fill_null(False).to_numpy().astype(bool)
                    add(RowVerdict.REVIEW, "chronology_violation", end, bad & valid)
            except Exception as exc:  # incompatible temporal types must not abort the triage
                logger.warning("Chronology check skipped: %s", exc)

    # 9. Optional layers: each runs atomically and can never abort the triage
    explanations: dict[int, list[dict[str, Any]]] = {}
    learned_info: dict[str, Any] = {"ran": False, "reason": "disabled"}
    if cfg.learned_enabled:
        learned_info = _run_layer(
            "learned",
            lambda fl, ex: _learned_layer(data, roles, blanks, valid, numeric_arrays, cfg, fl, ex),
            flags,
            explanations,
        )

    if cfg.text_enabled:
        def _text_layer(fl: list[RowFlag], ex: dict[int, list[dict[str, Any]]]) -> Any:
            from app.services.text_intelligence import run_text_layer  # local import: text layer imports this module

            return run_text_layer(data, roles, valid, cfg, fl, ex)

        learned_info["text"] = _run_layer("text", _text_layer, flags, explanations)

    prec = np.zeros(n, dtype=np.int8)
    for f in flags:
        np.maximum(prec, np.where(f.mask, _PRECEDENCE[f.verdict], 0).astype(np.int8), out=prec)
    severity = _PREC_TO_SEVERITY[prec]

    result = RowTriageResult(ids, flags, severity, non_imputable, roles, explanations, learned_info, date_formats)
    logger.info("Row triage: %s", result.summary()["verdicts"])
    return result
