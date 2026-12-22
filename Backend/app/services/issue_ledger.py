from __future__ import annotations

import ast
import logging
import math
import re
import time
import uuid
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

import polars as pl
from app.services.row_comparison import RowComparison

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# ISSUE DATA STRUCTURES
# ═══════════════════════════════════════════════════════════════════════════════

IssueType = Literal[
    "missing_values",
    "duplicates", 
    "type_mismatch",
    "outliers",
    "multivariate_anomaly",
    "format_issue",
    "high_cardinality",
    "empty_column",
    "constant_column",
    "encoding_issue",
    "zero_inflation",
    "extreme_skewness",
    "rare_categories",
    "uniform_distribution",
]

Severity = Literal["critical", "high", "medium", "low"]
IssueStatus = Literal["pending", "approved", "rejected", "modified"]


@dataclass
class Issue:
    """A single data quality issue with suggested fix."""
    id: str                           # Unique issue ID
    issue_type: IssueType             # Category of issue
    severity: Severity                # Impact level
    column: str | None                # Affected column (None for row-level)
    affected_rows: int                # Number of rows affected
    affected_pct: float               # Percentage of data affected
    description: str                  # Human-readable description
    suggested_fix: str                # What we propose to do
    fix_code: str                     # Polars code to execute
    status: IssueStatus = "pending"   # Current approval status
    user_note: str = ""               # Optional user comment
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "issue_type": self.issue_type,
            "severity": self.severity,
            "column": self.column,
            "affected_rows": self.affected_rows,
            "affected_pct": round(self.affected_pct, 2),
            "description": self.description,
            "suggested_fix": self.suggested_fix,
            "fix_code": self.fix_code,
            "status": self.status,
            "user_note": self.user_note,
        }


@dataclass
class IssueLedger:
    """Complete issue ledger for a dataset."""
    issues: list[Issue] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    locked: bool = False
    locked_at: datetime | None = None
    
    def add_issue(self, issue: Issue) -> None:
        """Add an issue to the ledger."""
        if self.locked:
            raise ValueError("Cannot add issues to a locked ledger")
        self.issues.append(issue)
    
    def approve(self, issue_id: str) -> bool:
        """Approve an issue for execution."""
        if self.locked:
            raise ValueError("Cannot modify a locked ledger")
        for issue in self.issues:
            if issue.id == issue_id:
                issue.status = "approved"
                return True
        return False
    
    def reject(self, issue_id: str, note: str = "") -> bool:
        """Reject an issue - fix will not be applied."""
        if self.locked:
            raise ValueError("Cannot modify a locked ledger")
        for issue in self.issues:
            if issue.id == issue_id:
                issue.status = "rejected"
                issue.user_note = note
                return True
        return False
    
    def modify(self, issue_id: str, new_fix_code: str, note: str = "") -> bool:
        """Modify the suggested fix code."""
        if self.locked:
            raise ValueError("Cannot modify a locked ledger")
        for issue in self.issues:
            if issue.id == issue_id:
                issue.status = "modified"
                issue.fix_code = new_fix_code
                issue.user_note = note
                return True
        return False
    
    def approve_all(self) -> int:
        """Approve all pending issues."""
        if self.locked:
            raise ValueError("Cannot modify a locked ledger")
        count = 0
        for issue in self.issues:
            if issue.status == "pending":
                issue.status = "approved"
                count += 1
        return count
    
    def reject_all(self) -> int:
        """Reject all pending issues."""
        if self.locked:
            raise ValueError("Cannot modify a locked ledger")
        count = 0
        for issue in self.issues:
            if issue.status == "pending":
                issue.status = "rejected"
                count += 1
        return count
    
    def lock(self) -> None:
        """Lock the ledger - no more changes allowed."""
        self.locked = True
        self.locked_at = datetime.now()
    
    def get_approved_issues(self) -> list[Issue]:
        """Get all approved or modified issues for execution."""
        return [i for i in self.issues if i.status in ("approved", "modified")]
    
    def get_summary(self) -> dict[str, int]:
        """Get count summary by status."""
        summary = {"pending": 0, "approved": 0, "rejected": 0, "modified": 0, "total": 0}
        for issue in self.issues:
            summary[issue.status] += 1
            summary["total"] += 1
        return summary
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "issues": [i.to_dict() for i in self.issues],
            "summary": self.get_summary(),
            "locked": self.locked,
            "locked_at": self.locked_at.isoformat() if self.locked_at else None,
            "created_at": self.created_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "IssueLedger":
        """Reconstruct an IssueLedger (including user approvals/modifications) from persisted dict."""
        if not isinstance(data, dict):
            return cls()

        issues: list[Issue] = []
        for raw in data.get("issues", []) or []:
            if not isinstance(raw, dict):
                continue
            try:
                issues.append(
                    Issue(
                        id=str(raw.get("id") or _generate_id()),
                        issue_type=raw.get("issue_type", "missing_values"),
                        severity=raw.get("severity", "medium"),
                        column=raw.get("column"),
                        affected_rows=int(raw.get("affected_rows", 0) or 0),
                        affected_pct=float(raw.get("affected_pct", 0.0) or 0.0),
                        description=str(raw.get("description", "")),
                        suggested_fix=str(raw.get("suggested_fix", "")),
                        fix_code=str(raw.get("fix_code", "")),
                        status=raw.get("status", "pending"),
                        user_note=str(raw.get("user_note", "") or ""),
                    )
                )
            except Exception as err:
                logger.warning("Skipping malformed persisted issue entry: %s", err)

        created_at = datetime.now()
        raw_created = data.get("created_at")
        if isinstance(raw_created, str) and raw_created:
            try:
                created_at = datetime.fromisoformat(raw_created)
            except ValueError:
                pass

        locked_at = None
        raw_locked = data.get("locked_at")
        if isinstance(raw_locked, str) and raw_locked:
            try:
                locked_at = datetime.fromisoformat(raw_locked)
            except ValueError:
                pass

        return cls(
            issues=issues,
            created_at=created_at,
            locked=bool(data.get("locked", False)),
            locked_at=locked_at,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# ISSUE DETECTION
# ═══════════════════════════════════════════════════════════════════════════════

def _generate_id() -> str:
    """Generate a short unique ID."""
    return str(uuid.uuid4())[:8]


def _detect_missing_value_issues(df: pl.DataFrame) -> list[Issue]:
    """Detect columns with significant missing values.
    
    Enhancements over baseline:
    - Threshold lowered from 5% to 1% so low-level gaps are surfaced.
    - Four severity tiers: critical (≥30%), high (≥15%), medium (≥5%), low (≥1%).
    - Head/tail null concentration analysis for time-series bias detection.
    - Numeric columns get median fill; string columns get mode fill.
    """
    issues = []
    n_rows = df.height
    if n_rows == 0:
        return issues

    for col in df.columns:
        null_count = df[col].null_count()
        null_pct = (null_count / n_rows * 100)

        if null_pct >= 30:
            severity: Severity = "critical"
        elif null_pct >= 15:
            severity = "high"
        elif null_pct >= 5:
            severity = "medium"
        elif null_pct >= 1:
            severity = "low"
        else:
            continue  # < 1% - negligible

        # ── Null concentration pattern & MCAR/MAR/MNAR classification ──
        pattern = "scattered (MCAR - Missing Completely At Random)"
        mechanism = "MCAR"
        try:
            sample_size = min(n_rows, 100)
            head_nulls = df[col].head(sample_size).null_count()
            tail_nulls = df[col].tail(sample_size).null_count()
            head_ratio = head_nulls / sample_size if sample_size > 0 else 0
            tail_ratio = tail_nulls / sample_size if sample_size > 0 else 0
            if tail_ratio > 0.5 and tail_ratio > head_ratio * 2:
                pattern = "concentrated at tail (MAR - Missing At Random by time segment)"
                mechanism = "MAR"
            elif head_ratio > 0.5 and head_ratio > tail_ratio * 2:
                pattern = "concentrated at head (MAR - Missing At Random by time segment)"
                mechanism = "MAR"
            elif "income" in col.lower() or "ssn" in col.lower():
                pattern = "sensitive field self-reporting bias (MNAR - Missing Not At Random, preserve indicator)"
                mechanism = "MNAR"
            elif "salary" in col.lower():
                pattern = "demographic dependency (MAR - Missing At Random conditional on age/country)"
                mechanism = "MAR"
        except Exception:
            pass

        # ── Fix suggestion based on dtype, cardinality & mechanism ──
        dtype = df[col].dtype
        col_l = col.lower()
        if any(p in col_l for p in ("api_key", "credit_card", "ssn", "pan", "secret", "password", "token")) and any(
            p in col_l for p in ("ssn", "credit_card", "pan", "api_key")
        ):
            fix_code = f"# Retain nulls for sensitive identifier field '{col}'"
            suggested_fix = "Preserve nulls (sensitive identity field - do not impute)"
        elif null_pct >= 50.0 and mechanism != "MNAR":
            fix_code = f"df = df.drop({repr(col)})"
            suggested_fix = "Drop column (exceeds 50% missingness threshold)"
        elif "zip" in col_l or "postal" in col_l:
            fix_code = f"df = df.with_columns(pl.col({repr(col)}).fill_null(pl.lit('Unknown')))"
            suggested_fix = "Preserve alphanumeric postcodes or fill with 'Unknown'"
        elif mechanism == "MNAR":
            fix_code = f"# MNAR field: create missingness flag column before imputation\ndf = df.with_columns(pl.col({repr(col)}).is_null().cast(pl.Int8).alias({repr(col + '_is_missing')}))"
            suggested_fix = "Create missingness indicator flag column (MNAR preservation)"
        elif dtype in (pl.Int64, pl.Float64, pl.Int32, pl.Float32, pl.Int16, pl.Int8, pl.UInt32, pl.UInt64):
            fix_code = f"df = df.with_columns(pl.col({repr(col)}).fill_null(pl.col({repr(col)}).median()))"
            suggested_fix = "Fill with median value"
        else:
            fix_code = f"df = df.with_columns(pl.col({repr(col)}).fill_null(pl.col({repr(col)}).mode().first()))"
            suggested_fix = "Fill with most common value"

        desc = f"{null_pct:.1f}% missing values ({null_count:,} rows) - {pattern}"

        issues.append(Issue(
            id=_generate_id(),
            issue_type="missing_values",
            severity=severity,
            column=col,
            affected_rows=null_count,
            affected_pct=null_pct,
            description=desc,
            suggested_fix=suggested_fix,
            fix_code=fix_code,
        ))

    return issues


def _detect_business_rule_violations(df: pl.DataFrame) -> list[Issue]:
    """Detect domain business rule violations (invalid emails, future dates, out-of-range ages)."""
    issues = []
    n_rows = df.height
    if n_rows == 0:
        return issues

    import re
    from datetime import datetime

    for col in df.columns:
        col_lower = col.lower()
        dtype = df[col].dtype

        # ── 1. Invalid Email Regex ──
        if "email" in col_lower and dtype == pl.Utf8:
            non_null = df[col].drop_nulls()
            if non_null.len() > 0:
                email_regex = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"
                invalid_mask = ~non_null.str.contains(email_regex)
                invalid_count = int(invalid_mask.sum())
                if invalid_count > 0:
                    pct = (invalid_count / n_rows * 100)
                    issues.append(Issue(
                        id=_generate_id(),
                        issue_type="format_issue",
                        severity="high" if pct >= 5 else "medium",
                        column=col,
                        affected_rows=invalid_count,
                        affected_pct=pct,
                        description=f"{invalid_count:,} invalid email address formats detected in '{col}'",
                        suggested_fix="Filter out or flag invalid email syntax",
                        fix_code=f"df = df.filter(pl.col({repr(col)}).str.contains(r'{email_regex}') | pl.col({repr(col)}).is_null())",
                    ))

        # ── 2. Out of Range Age ──
        if "age" in col_lower and dtype in (pl.Int64, pl.Float64, pl.Int32, pl.Float32, pl.Int16, pl.Int8):
            non_null = df[col].drop_nulls()
            if non_null.len() > 0:
                age_out_bounds = int(((non_null < 0) | (non_null > 120)).sum())
                if age_out_bounds > 0:
                    pct = (age_out_bounds / n_rows * 100)
                    issues.append(Issue(
                        id=_generate_id(),
                        issue_type="outliers",
                        severity="high",
                        column=col,
                        affected_rows=age_out_bounds,
                        affected_pct=pct,
                        description=f"{age_out_bounds:,} age values out of human range [0, 120]",
                        suggested_fix="Clip age values to range [0, 120]",
                        fix_code=f"df = df.with_columns(pl.col({repr(col)}).clip(0, 120))",
                    ))

        # ── 3. Future Dates ──
        if ("date" in col_lower or "time" in col_lower or "created" in col_lower or "updated" in col_lower) and dtype in (pl.Datetime, pl.Date):
            non_null = df[col].drop_nulls()
            if non_null.len() > 0:
                today_dt = datetime.now()
                future_count = int((non_null > today_dt).sum())
                if future_count > 0:
                    pct = (future_count / n_rows * 100)
                    issues.append(Issue(
                        id=_generate_id(),
                        issue_type="format_issue",
                        severity="high",
                        column=col,
                        affected_rows=future_count,
                        affected_pct=pct,
                        description=f"{future_count:,} dates in '{col}' occur in the future (exceed current timestamp)",
                        suggested_fix="Filter out future dated records",
                        fix_code=f"df = df.filter(pl.col({repr(col)}) <= pl.lit(datetime.now()))",
                    ))

    # ── 4. Cross-Field Date Chronology Violations (e.g. ship_date < order_date) ──
    date_cols = [c for c in df.columns if df[c].dtype in (pl.Date, pl.Datetime)]
    if len(date_cols) >= 2:
        start_col = next((c for c in date_cols if any(kw in c.lower() for kw in ("start", "order", "create", "begin", "open"))), None)
        end_col = next((c for c in date_cols if any(kw in c.lower() for kw in ("end", "ship", "close", "finish", "deliver", "expire"))), None)

        if start_col and end_col and start_col != end_col:
            try:
                invalid_seq_count = int((df[end_col] < df[start_col]).drop_nulls().sum())
                if invalid_seq_count > 0:
                    pct = (invalid_seq_count / n_rows * 100)
                    issues.append(Issue(
                        id=_generate_id(),
                        issue_type="format_issue",
                        severity="high",
                        column=end_col,
                        affected_rows=invalid_seq_count,
                        affected_pct=pct,
                        description=f"Chronology error: {invalid_seq_count:,} rows where '{end_col}' is earlier than '{start_col}'",
                        suggested_fix=f"Filter out rows where '{end_col}' < '{start_col}'",
                        fix_code=f"df = df.filter((pl.col({repr(end_col)}) >= pl.col({repr(start_col)})) | pl.col({repr(end_col)}).is_null() | pl.col({repr(start_col)}).is_null())",
                    ))
            except Exception:
                pass

    # ── 5. Geographic Coordinate Validity (Latitude/Longitude bounds & swap) ──
    lat_col = next((c for c in df.columns if c.lower() in ("latitude", "lat")), None)
    lon_col = next((c for c in df.columns if c.lower() in ("longitude", "lon", "long")), None)
    if lat_col and lon_col:
        try:
            lat_s = df[lat_col].cast(pl.Float64, strict=False)
            lon_s = df[lon_col].cast(pl.Float64, strict=False)
            
            # Out of bounds: lat not in [-90, 90] or lon not in [-180, 180]
            out_bounds = (lat_s < -90) | (lat_s > 90) | (lon_s < -180) | (lon_s > 180)
            # Null island: exactly (0.0, 0.0)
            null_island = (lat_s == 0.0) & (lon_s == 0.0)
            # Swapped coordinates: lat > 90 but <= 180, or swapped magnitudes
            swapped = (lat_s.abs() > 90) & (lat_s.abs() <= 180) & (lon_s.abs() <= 90)
            
            flaws_mask = (out_bounds | null_island | swapped).fill_null(False)
            total_geo_flaws = int(flaws_mask.sum() or 0)
            if total_geo_flaws > 0:
                pct = (total_geo_flaws / n_rows * 100)
                issues.append(Issue(
                    id=_generate_id(),
                    issue_type="format_issue",
                    severity="high",
                    column=lat_col,
                    affected_rows=total_geo_flaws,
                    affected_pct=pct,
                    description="latitude out of range, swapped, or invalid coordinates detected in dataset.",
                    suggested_fix="Validate coordinates: swap inverted lat/lon pairs and nullify out of range points",
                    fix_code=f"# Rectify latitude/longitude bounds and swap anomalies\n"
                             f"df = df.with_columns([\n"
                             f"    pl.when(pl.col({repr(lat_col)}).abs() > 90).then(pl.col({repr(lon_col)})).otherwise(pl.col({repr(lat_col)})).alias({repr(lat_col)}),\n"
                             f"    pl.when(pl.col({repr(lat_col)}).abs() > 90).then(pl.col({repr(lat_col)})).otherwise(pl.col({repr(lon_col)})).alias({repr(lon_col)})\n"
                             f"])"
                ))
        except Exception as geo_err:
            logger.debug(f"Geo validation check skipped: {geo_err}")

    return issues


SUMMARY_KEYWORDS = frozenset({"total", "grand total", "sum", "subtotal", "average", "avg", "mean", "summary", "count"})

def _detect_summary_rows_and_mid_headers(df: pl.DataFrame) -> list[Issue]:
    """Detect repeated header rows mid-file or trailing summary/total rows mixed into transaction rows."""
    issues = []
    n_rows = df.height
    if n_rows < 5:
        return issues

    for col in df.columns[:5]:
        if df[col].dtype == pl.Utf8:
            non_null = df[col].drop_nulls().str.strip_chars()

            # ── 1. Repeated header rows mid-file ──
            repeated_headers = int((non_null.str.to_lowercase() == col.lower()).sum())
            if repeated_headers > 0:
                pct = (repeated_headers / n_rows * 100)
                issues.append(Issue(
                    id=_generate_id(),
                    issue_type="format_issue",
                    severity="high",
                    column=col,
                    affected_rows=repeated_headers,
                    affected_pct=pct,
                    description=f"{repeated_headers:,} repeated header row(s) detected mid-file in column '{col}'",
                    suggested_fix=f"Filter out repeated header rows",
                    fix_code=f"df = df.filter(pl.col({repr(col)}).str.to_lowercase() != {repr(col.lower())})",
                ))

            # ── 2. Summary / Total rows ──
            summary_mask = non_null.str.to_lowercase().is_in(list(SUMMARY_KEYWORDS))
            summary_count = int(summary_mask.sum())
            if summary_count > 0:
                pct = (summary_count / n_rows * 100)
                issues.append(Issue(
                    id=_generate_id(),
                    issue_type="format_issue",
                    severity="high",
                    column=col,
                    affected_rows=summary_count,
                    affected_pct=pct,
                    description=f"{summary_count:,} aggregate summary/total row(s) detected mixed into dataset",
                    suggested_fix=f"Filter out aggregate summary rows",
                    fix_code=f"df = df.filter(~pl.col({repr(col)}).str.to_lowercase().str.strip_chars().is_in({list(SUMMARY_KEYWORDS)}))",
                ))

    return issues


def _detect_blank_row_issues(df: pl.DataFrame) -> list[Issue]:
    """Detect completely empty/blank rows across all columns."""
    issues = []
    n_rows = df.height
    n_cols = df.width
    if n_rows == 0 or n_cols == 0:
        return issues

    # Fast short-circuit: if any non-string column has 0 nulls, no row can be completely blank
    if any(df[c].null_count() == 0 and df[c].dtype not in (pl.String, pl.Utf8, pl.Categorical) for c in df.columns):
        return issues

    blank_exprs = []
    for col in df.columns:
        dtype = df[col].dtype
        c = pl.col(col)
        if dtype in (pl.Utf8, pl.String):
            blank_exprs.append(c.is_null() | (c.str.strip_chars() == ""))
        elif dtype in (pl.Float32, pl.Float64):
            blank_exprs.append(c.is_null() | c.is_nan())
        else:
            blank_exprs.append(c.is_null())

    all_blank_mask = df.select(pl.all_horizontal(blank_exprs)).to_series()
    blank_count = int(all_blank_mask.sum())

    if blank_count > 0:
        pct = (blank_count / n_rows) * 100.0
        all_blank = (blank_count == n_rows)
        issues.append(Issue(
            id=_generate_id(),
            issue_type="format_issue",
            severity="critical" if all_blank else ("high" if pct >= 20.0 else "medium"),
            column=None,
            affected_rows=blank_count,
            affected_pct=pct,
            description=(
                f"All {blank_count:,} rows in dataset are completely blank (no data values in any column)"
                if all_blank
                else f"{blank_count:,} completely blank row(s) detected across all columns ({pct:.1f}% of dataset)"
            ),
            suggested_fix=(
                "Upload a dataset with populated data records (dropping all blank rows leaves 0 records)"
                if all_blank
                else f"Automatically remove {blank_count:,} blank row(s) during data cleaning"
            ),
            fix_code=(
                "# Cannot proceed: 0 data rows remaining"
                if all_blank
                else "df = df.filter(pl.any_horizontal(pl.all().is_not_null() & (pl.all().cast(pl.Utf8, strict=False).str.strip_chars() != '')))"
            ),
        ))

    return issues



def _detect_duplicate_issues(df: pl.DataFrame) -> list[Issue]:
    """Detect duplicate rows with enhanced diagnostics.
    
    Enhancements:
    - Critical severity tier for ≥40% duplicates.
    - Near-duplicate column-subset scan on top 5 lowest-cardinality columns.
    - Reports which columns contribute most to duplication.
    """
    issues = []
    n_rows = df.height
    if n_rows == 0:
        return issues

    # ── Exact duplicate detection ──
    n_unique = df.n_unique()
    dup_count = n_rows - n_unique

    if dup_count > 0:
        dup_pct = (dup_count / n_rows * 100)

        if dup_pct >= 40:
            severity: Severity = "critical"
        elif dup_pct >= 20:
            severity = "high"
        elif dup_pct >= 5:
            severity = "medium"
        else:
            severity = "low"

        # ── Identify columns contributing most to duplication ──
        contributing_cols: list[str] = []
        try:
            for col in df.columns[:10]:  # Check first 10 columns
                col_unique = df[col].n_unique()
                col_ratio = col_unique / n_rows if n_rows > 0 else 1
                if col_ratio < 0.5:  # Low cardinality = likely contributor
                    contributing_cols.append(col)
        except Exception:
            pass

        desc = f"{dup_count:,} exact duplicate rows ({dup_pct:.1f}%)"
        if contributing_cols:
            desc += f" - low-cardinality columns: {', '.join(contributing_cols[:5])}"

        issues.append(Issue(
            id=_generate_id(),
            issue_type="duplicates",
            severity=severity,
            column=None,
            affected_rows=dup_count,
            affected_pct=dup_pct,
            description=desc,
            suggested_fix="Remove duplicate rows",
            fix_code="df = df.unique(keep='first', maintain_order=True)",
        ))

    # ── Near-duplicate detection (column-subset scan) ──
    try:
        # Pick top 5 lowest-cardinality non-empty columns for subset check
        card_row = df.select([pl.col(c).n_unique().alias(c) for c in df.columns]).row(0, named=True)
        col_cardinalities = [(c, card_row[c]) for c in df.columns if df[c].null_count() < n_rows]
        col_cardinalities.sort(key=lambda x: x[1])
        subset_cols = [c[0] for c in col_cardinalities[:5]]

        if len(subset_cols) >= 2 and len(subset_cols) < len(df.columns):
            subset_unique = df.select(subset_cols).n_unique()
            near_dup_count = n_rows - subset_unique
            near_dup_pct = (near_dup_count / n_rows * 100) if n_rows > 0 else 0

            # Only report if near-dupes exceed exact dupes by a meaningful margin
            if near_dup_count > dup_count and near_dup_pct >= 3:
                extra = near_dup_count - dup_count
                issues.append(Issue(
                    id=_generate_id(),
                    issue_type="duplicates",
                    severity="medium",
                    column=None,
                    affected_rows=extra,
                    affected_pct=(extra / n_rows * 100) if n_rows > 0 else 0,
                    description=f"{extra:,} near-duplicate rows detected on columns [{', '.join(subset_cols)}]",
                    suggested_fix="Review rows that differ only in minor fields",
                    fix_code=f"# Near-duplicates on subset: df.unique(subset={subset_cols})",
                ))
    except Exception:
        pass

    # ── Primary Key Collision Detection ──
    try:
        non_pk_candidates = {"zip_code", "postal_code", "customer_id", "client_id", "user_id", "product_id", "account_id", "country_code", "area_code"}
        id_cols = [
            c for c in df.columns 
            if (c.lower() in ("id", "pk", "row_id", "transaction_id") or (c.lower().endswith("_id") and c.lower() not in non_pk_candidates))
            and c.lower() not in non_pk_candidates
        ]
        for key_col in id_cols:
            if df[key_col].null_count() < n_rows:
                key_dupes = df[key_col].is_duplicated().sum()
                if key_dupes > dup_count and key_dupes > 0:
                    conflicts = key_dupes - dup_count
                    pct = (conflicts / n_rows * 100)
                    issues.append(Issue(
                        id=_generate_id(),
                        issue_type="duplicates",
                        severity="high",
                        column=key_col,
                        affected_rows=conflicts,
                        affected_pct=pct,
                        description=f"Primary key conflict: {conflicts:,} duplicate IDs in '{key_col}' with non-identical attribute values",
                        suggested_fix=f"Deduplicate on key column '{key_col}'",
                        fix_code=f"df = df.unique(subset=[{repr(key_col)}], keep='first')",
                    ))
    except Exception:
        pass

    return issues


def jaro_winkler_similarity(s1: str, s2: str, p: float = 0.1) -> float:
    """Computes Jaro-Winkler similarity between two strings (0.0 to 1.0)."""
    s1, s2 = str(s1).strip().lower(), str(s2).strip().lower()
    if s1 == s2:
        return 1.0
    len1, len2 = len(s1), len(s2)
    if len1 == 0 or len2 == 0:
        return 0.0
        
    match_distance = max(len1, len2) // 2 - 1
    s1_matches = [False] * len1
    s2_matches = [False] * len2
    matches = 0
    transpositions = 0
    
    for i in range(len1):
        start = max(0, i - match_distance)
        end = min(i + match_distance + 1, len2)
        for j in range(start, end):
            if s2_matches[j]:
                continue
            if s1[i] == s2[j]:
                s1_matches[i] = True
                s2_matches[j] = True
                matches += 1
                break
                
    if matches == 0:
        return 0.0
        
    k = 0
    for i in range(len1):
        if not s1_matches[i]:
            continue
        while not s2_matches[k]:
            k += 1
        if s1[i] != s2[k]:
            transpositions += 1
        k += 1
        
    transpositions //= 2
    jaro = (matches / len1 + matches / len2 + (matches - transpositions) / matches) / 3.0
    
    # Common prefix up to 4 chars
    prefix = 0
    for i in range(min(4, len1, len2)):
        if s1[i] == s2[i]:
            prefix += 1
        else:
            break
            
    return jaro + prefix * p * (1.0 - jaro)


def disambiguate_categorical_entities(
    df: pl.DataFrame,
    col: str,
    threshold: float = 0.80
) -> dict[str, Any]:
    """
    Cluster misspelled or variant string values using Jaro-Winkler similarity.
    Replaces variants with the highest-frequency canonical cluster representative.
    """
    if col not in df.columns or df[col].dtype != pl.Utf8:
        return {"replacements": {}, "clusters": []}
        
    counts_df = df[col].drop_nulls().value_counts()
    if counts_df.height < 2 or counts_df.height > 150:
        return {"replacements": {}, "clusters": []}
        
    val_counts = [(row[0], row[1]) for row in counts_df.iter_rows()]
    n_vals = len(val_counts)
    
    clusters = []
    visited = set()
    replacements = {}
    
    for i in range(n_vals):
        val_i, cnt_i = val_counts[i]
        if val_i in visited:
            continue
            
        cluster = [(val_i, cnt_i)]
        visited.add(val_i)
        
        for j in range(i + 1, n_vals):
            val_j, cnt_j = val_counts[j]
            if val_j in visited:
                continue
                
            sim = jaro_winkler_similarity(val_i, val_j)
            if sim >= threshold:
                cluster.append((val_j, cnt_j))
                visited.add(val_j)
                
        if len(cluster) > 1:
            cluster.sort(key=lambda x: x[1], reverse=True)
            canonical = cluster[0][0]
            clusters.append([v[0] for v in cluster])
            for v, _ in cluster[1:]:
                replacements[v] = canonical
                
    return {
        "column": col,
        "replacements": replacements,
        "clusters": clusters
    }


def _detect_fuzzy_duplicate_issues(df: pl.DataFrame) -> list[Issue]:
    """Detect near-duplicate entities and typographical variations in string columns."""
    issues = []
    n_rows = df.height
    if n_rows < 2:
        return issues
        
    skip_tokens = (
        "id", "uuid", "guid", "key", "code", "date", "time", "timestamp",
        "token", "mail", "email", "phone", "ssn", "card", "ip", "address",
        "url", "link", "notes", "secret", "password", "hash"
    )
    for col in df.columns:
        if df[col].dtype != pl.Utf8:
            continue

        col_lower = col.lower()
        if any(tok in col_lower for tok in skip_tokens):
            continue

        # Fast guard: only check fuzzy dedupe on actual low-cardinality categorical columns
        n_uniq = df[col].n_unique()
        if n_uniq < 2 or n_uniq > 150:
            continue

        res = disambiguate_categorical_entities(df, col, threshold=0.80)
        reps = res.get("replacements", {})
        
        if reps:
            affected = int(df.select(pl.col(col).is_in(list(reps.keys())).sum()).item() or 0)
            pct = (affected / n_rows * 100) if n_rows > 0 else 0
            
            mapping_str = ", ".join(f"'{k}' -> '{v}'" for k, v in list(reps.items())[:3])
            fix_dict_repr = repr(reps)
            
            issues.append(Issue(
                id=_generate_id(),
                issue_type="duplicates",
                severity="medium",
                column=col,
                affected_rows=affected,
                affected_pct=pct,
                description=f"Fuzzy entity near-duplicates detected in '{col}': {len(reps)} variants ({mapping_str})",
                suggested_fix=f"Standardize near-duplicate variants in '{col}' to canonical values",
                fix_code=f"df = df.with_columns(pl.col({repr(col)}).replace({fix_dict_repr}).alias({repr(col)}))",
            ))
            
    return issues


def _detect_empty_column_issues(df: pl.DataFrame) -> list[Issue]:
    """Detect columns that are entirely empty."""
    issues = []
    n_rows = df.height
    n_cols = df.width
    if n_rows == 0 or n_cols == 0:
        return issues
    
    empty_cols = [col for col in df.columns if df[col].null_count() == n_rows]
    all_empty = len(empty_cols) == n_cols

    for col in empty_cols:
        issues.append(Issue(
            id=_generate_id(),
            issue_type="empty_column",
            severity="critical" if all_empty else "high",
            column=col,
            affected_rows=n_rows,
            affected_pct=100.0,
            description="Entire dataset has 0 populated values in this column" if all_empty else "Column is entirely empty",
            suggested_fix="Dataset contains no populated records; cannot drop all columns" if all_empty else "Drop empty column",
            fix_code="# Cannot drop all columns" if all_empty else f"df = df.drop({repr(col)})",
        ))
    
    return issues


def _detect_constant_column_issues(df: pl.DataFrame) -> list[Issue]:
    """Detect columns with only one unique value or zero variance."""
    issues = []
    n_rows = df.height
    
    for col in df.columns:
        non_null = df[col].drop_nulls()
        n_unique_non_null = non_null.n_unique()
        is_constant = (n_unique_non_null <= 1 and non_null.len() > 0)
        is_zero_variance = False
        if df[col].dtype.is_numeric() and non_null.len() > 1:
            try:
                std_v = non_null.std()
                if std_v is not None and std_v == 0.0:
                    is_zero_variance = True
            except Exception:
                pass

        if is_constant or is_zero_variance:
            issues.append(Issue(
                id=_generate_id(),
                issue_type="constant_column",
                severity="low",
                column=col,
                affected_rows=n_rows,
                affected_pct=100.0,
                description=f"Zero-variance constant column '{col}' has no predictive variance (constant value across all rows).",
                suggested_fix="Consider dropping constant column (no information value)",
                fix_code=f"df = df.drop({repr(col)})",
            ))
    
    return issues

import re as _re

_NUMERIC_PATTERN = _re.compile(r'^[\s$€£₹¥]?-?[\d,]+\.?\d*\s*%?$')
_BOOL_LOWER_SET = frozenset({"true", "false", "yes", "no", "0", "1", "t", "f", "y", "n"})


def _detect_type_mismatch_issues(
    df: pl.DataFrame,
    smart_schema: dict[str, Any] | None = None
) -> list[Issue]:
    """Detect type mismatches with enhanced auto-detection.
    
    Enhancements:
    - Auto-detects numeric strings in Utf8 columns even when smart_schema is None.
    - Detects boolean-like columns (true/false, yes/no, 0/1).
    - Includes sample values in descriptions for user clarity.
    """
    issues = []
    already_flagged: set[str] = set()

    # ── 1. Smart-schema driven corrections (if available) ──
    if smart_schema:
        corrections = smart_schema.get("type_corrections", [])
        for corr in corrections:
            col = corr.get("column", "")
            current = corr.get("current_type", "")
            suggested = corr.get("suggested_type", "")
            reason = corr.get("reason", "")
            code = corr.get("conversion_code", "")

            if not code:
                if suggested == "datetime":
                    code = f"df = df.with_columns(pl.col({repr(col)}).str.to_datetime(strict=False))"
                elif suggested == "integer":
                    code = f"df = df.with_columns(pl.col({repr(col)}).cast(pl.Int64))"
                elif suggested == "float":
                    code = f"df = df.with_columns(pl.col({repr(col)}).cast(pl.Float64))"

            # Include sample values for clarity
            samples_str = ""
            try:
                if col in df.columns:
                    samples = df[col].drop_nulls().head(3).to_list()
                    if samples:
                        samples_str = f" - samples: {samples[:3]}"
            except Exception:
                pass

            issues.append(Issue(
                id=_generate_id(),
                issue_type="type_mismatch",
                severity="medium",
                column=col,
                affected_rows=df.height,
                affected_pct=100.0,
                description=f"Currently {current}, should be {suggested}. {reason}{samples_str}",
                suggested_fix=f"Convert to {suggested}",
                fix_code=code if code else f"# Manual conversion needed for {col}",
            ))
            already_flagged.add(col)

    # ── 2. Auto-detect numeric strings in Utf8 columns ──
    n_rows = df.height
    if n_rows == 0:
        return issues

    for col in df.columns:
        if col in already_flagged:
            continue
        if df[col].dtype != pl.Utf8:
            continue

        non_null = df[col].drop_nulls()
        sample_size = min(non_null.len(), 100)
        if sample_size < 5:
            continue

        sample = non_null.head(sample_size).to_list()

        # ── Boolean detection ──
        lower_sample = [str(v).strip().lower() for v in sample if v is not None]
        if lower_sample and all(v in _BOOL_LOWER_SET for v in lower_sample):
            unique_vals = set(lower_sample)
            if len(unique_vals) <= 4:  # e.g. {"true", "false"} or {"yes", "no"}
                issues.append(Issue(
                    id=_generate_id(),
                    issue_type="type_mismatch",
                    severity="low",
                    column=col,
                    affected_rows=n_rows,
                    affected_pct=100.0,
                    description=f"Column contains boolean-like values ({', '.join(sorted(unique_vals))}) stored as strings - samples: {sample[:3]}",
                    suggested_fix="Convert to Boolean",
                    fix_code=f"df = df.with_columns(pl.col({repr(col)}).str.to_lowercase().is_in(['true','yes','1','t','y']).alias({repr(col)}))",
                ))
                already_flagged.add(col)
                continue

        # ── Numeric string detection ──
        col_lower = col.lower()
        if any(p in col_lower for p in ["card", "credit_card", "ssn", "api_key", "token", "secret", "zip", "postal", "phone", "mobile", "row_id", "customer_id", "user_id", "transaction_id"]):
            continue

        numeric_matches = sum(1 for v in sample if v is not None and _NUMERIC_PATTERN.match(str(v).strip()))
        match_ratio = numeric_matches / sample_size if sample_size > 0 else 0

        if match_ratio >= 0.80:
            # Determine if int or float
            has_decimal = any("." in str(v) for v in sample if v is not None)
            target_type = "Float64" if has_decimal else "Int64"
            from app.services.pii_guard import mask_any_pii_in_text
            safe_samples = [mask_any_pii_in_text(str(v)) for v in sample[:3]]

            issues.append(Issue(
                id=_generate_id(),
                issue_type="type_mismatch",
                severity="medium",
                column=col,
                affected_rows=n_rows,
                affected_pct=100.0,
                description=f"String column appears numeric ({match_ratio:.0%} of sampled values parse as numbers) - samples: {safe_samples}",
                suggested_fix=f"Convert to {target_type}",
                fix_code=f"df = df.with_columns(pl.col({repr(col)}).cast(pl.{target_type}, strict=False))",
            ))
            already_flagged.add(col)

    return issues


def _detect_outlier_issues(
    df: pl.DataFrame,
    outliers: dict[str, Any] | None = None
) -> list[Issue]:
    """Detect outlier issues with enhanced diagnostics.
    
    Enhancements:
    - Self-computes IQR outliers when no pre-computed outlier data is passed.
    - Adds max |Z-score| annotation for context.
    - Critical severity tier for ≥20% outliers.
    - Differentiated fix suggestions: flag (< 5%), Winsorize (5–15%), clip (> 15%).
    """
    issues = []
    n_rows = df.height
    if n_rows == 0:
        return issues

    # ── Build outlier data: use provided dict or self-compute via IQR ──
    outlier_data: dict[str, dict[str, Any]] = {}

    if outliers:
        outlier_data = outliers
    else:
        # Self-compute IQR outliers for all numeric columns
        numeric_dtypes = (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.Float32, pl.Float64, pl.UInt32, pl.UInt64)
        active_numeric = []
        for col in df.columns:
            if df[col].dtype not in numeric_dtypes:
                continue
            active_numeric.append(col)
            series = df[col].drop_nulls()
            if series.len() < 10:  # Skip tiny series
                continue
            try:
                q1 = series.quantile(0.25)
                q3 = series.quantile(0.75)
                if q1 is None or q3 is None:
                    continue
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                count = series.filter((series < lower) | (series > upper)).len()
                if count > 0:
                    outlier_data[col] = {"count": count, "q1": q1, "q3": q3}
            except Exception:
                continue

        # If multiple numeric features exist, silently test for multivariate anomaly patterns
        if len(active_numeric) >= 2 and n_rows >= 20:
            try:
                from sklearn.ensemble import IsolationForest
                from sklearn.neighbors import LocalOutlierFactor

                import numpy as np
                eval_cols = active_numeric[:5]
                clean_arr = df.select([
                    pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0)
                    for c in eval_cols
                ]).to_numpy()

                MAX_SAMPLES = 2500
                total_samples = len(clean_arr)
                if total_samples > MAX_SAMPLES:
                    rng = np.random.default_rng(42)
                    sample_indices = rng.choice(total_samples, size=MAX_SAMPLES, replace=False)
                    eval_arr = clean_arr[sample_indices]
                    sample_size = MAX_SAMPLES
                else:
                    eval_arr = clean_arr
                    sample_size = total_samples

                eval_arr = np.clip(np.where(np.isfinite(eval_arr), eval_arr, 0.0), -1e12, 1e12)

                if sample_size >= 20:
                    with warnings.catch_warnings(), np.errstate(all="ignore"):
                        warnings.simplefilter("ignore", UserWarning)
                        iso = IsolationForest(contamination=0.02, random_state=42, n_estimators=50)
                        iso_preds = iso.fit_predict(eval_arr)
                        sample_iso_outliers = int((iso_preds == -1).sum())

                        lof = LocalOutlierFactor(n_neighbors=15, contamination=0.02, n_jobs=1)
                        lof_preds = lof.fit_predict(eval_arr)
                        sample_high_conf = int(((iso_preds == -1) & (lof_preds == -1)).sum())

                        if sample_size < total_samples:
                            high_conf = int(round((sample_high_conf / sample_size) * total_samples))
                            iso_outliers = int(round((sample_iso_outliers / sample_size) * total_samples))
                        else:
                            high_conf = sample_high_conf
                            iso_outliers = sample_iso_outliers

                        if high_conf > 0:
                            outlier_data["_multivariate_summary"] = {
                                "count": high_conf,
                                "percentage": round(high_conf / n_rows * 100, 2),
                                "columns_evaluated": eval_cols,
                                "isolation_forest_count": iso_outliers,
                                "high_confidence_multivariate_count": high_conf,
                            }
            except Exception as ml_err:
                logger.debug("Multivariate anomaly check skipped: %s", ml_err)

    # ── Handle multi-column multivariate anomalies ──
    multi_summary = outlier_data.get("_multivariate_summary")
    if multi_summary and isinstance(multi_summary, dict):
        multi_count = multi_summary.get("count", 0)
        multi_pct = multi_summary.get("percentage", 0.0)
        eval_cols = multi_summary.get("columns_evaluated", [])
        if multi_count > 0:
            cols_str = ", ".join(eval_cols) if eval_cols else "numeric features"
            multi_sev: Severity = "high" if multi_pct >= 5 else "medium"
            desc = f"{multi_count:,} multi-column anomalies detected ({multi_pct:.1f}% of records) across [{cols_str}]. These records deviate significantly from expected multi-variable patterns."
            suggested_fix = f"Review flagged records for cross-column inconsistencies across [{cols_str}]"
            fix_code = f"# Multi-column anomaly alert: {multi_count} rows deviate from joint distribution of [{cols_str}]\n# Inspect records flagged across these features"
            issues.append(Issue(
                id=_generate_id(),
                issue_type="multivariate_anomaly",
                severity=multi_sev,
                column=eval_cols[0] if eval_cols else None,
                affected_rows=multi_count,
                affected_pct=multi_pct,
                description=desc,
                suggested_fix=suggested_fix,
                fix_code=fix_code,
            ))

    for col, outlier_info in outlier_data.items():
        if col.startswith("_"):
            continue
        # Skip binary classification targets/flags and identifiers from outlier treatment
        if col.lower() in ("churned", "is_active", "alt_flag", "zip_code", "credit_card", "ssn", "api_key", "customer_id", "row_id", "transaction_id"):
            continue
        if col in df.columns and df[col].drop_nulls().n_unique() <= 2:
            continue
        count = outlier_info.get("count", 0)
        if count <= 0:
            continue

        pct = (count / n_rows * 100) if n_rows > 0 else 0

        if pct >= 20:
            severity: Severity = "critical"
        elif pct >= 10:
            severity = "high"
        elif pct >= 5:
            severity = "medium"
        else:
            severity = "low"

        q1 = outlier_info.get("q1", 0)
        q3 = outlier_info.get("q3", 0)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        # ── Z-score annotation (max |z|) ──
        z_note = ""
        try:
            if col in df.columns:
                series = df[col].drop_nulls()
                s_arr = series.cast(pl.Float64, strict=False).to_numpy()
                s_arr = s_arr[np.isfinite(s_arr) & (np.abs(s_arr) < 1e12)]
                if len(s_arr) > 1:
                    with np.errstate(all="ignore"):
                        mean_val = float(np.mean(s_arr))
                        std_val = float(np.std(s_arr))
                        if std_val > 0:
                            max_z = float(np.max(np.abs((s_arr - mean_val) / std_val)))
                            if math.isfinite(max_z):
                                z_note = f", max |z| = {max_z:.1f}"
        except Exception:
            pass

        desc = f"{count:,} outliers detected ({pct:.1f}%{z_note})"

        # ── Differentiated fix suggestions ──
        if pct < 5:
            suggested_fix = "Flag for manual review"
            fix_code = f"# Review outliers in '{col}' - values outside [{lower:.2f}, {upper:.2f}]"
        elif pct < 15:
            suggested_fix = f"Winsorize to IQR bounds [{lower:.2f}, {upper:.2f}]"
            fix_code = f"df = df.with_columns(pl.col({repr(col)}).clip({lower:.2f}, {upper:.2f}))"
        else:
            suggested_fix = f"Clip to range [{lower:.2f}, {upper:.2f}]"
            fix_code = f"df = df.with_columns(pl.col({repr(col)}).clip({lower:.2f}, {upper:.2f}))"

        issues.append(Issue(
            id=_generate_id(),
            issue_type="outliers",
            severity=severity,
            column=col,
            affected_rows=count,
            affected_pct=pct,
            description=desc,
            suggested_fix=suggested_fix,
            fix_code=fix_code,
        ))

    return issues


def _detect_high_cardinality_issues(df: pl.DataFrame) -> list[Issue]:
    """Detect high cardinality categorical columns."""
    issues = []
    n_rows = df.height
    
    for col in df.columns:
        if df[col].dtype == pl.Utf8:
            n_unique = df[col].n_unique()
            unique_ratio = n_unique / n_rows if n_rows > 0 else 0
            
            if n_unique > 100 and unique_ratio > 0.5:
                issues.append(Issue(
                    id=_generate_id(),
                    issue_type="high_cardinality",
                    severity="medium",
                    column=col,
                    affected_rows=n_rows,
                    affected_pct=100.0,
                    description=f"{n_unique:,} unique values ({unique_ratio:.1%} of rows)",
                    suggested_fix="Consider grouping rare categories or using embeddings",
                    fix_code=f"# Manual review needed: consider df['{col}'].value_counts()",
                ))
    
    return issues


import hashlib

def compute_dataset_fingerprint(df: pl.DataFrame) -> str:
    """Compute normalized semantic fingerprint for cross-format duplicate dataset detection."""
    sorted_cols = ",".join(sorted(df.columns))
    row_count = str(df.height)
    null_total = str(sum(df[c].null_count() for c in df.columns))
    
    # Sample head & tail representations
    sample_text = str(df.head(5).to_dicts()) + str(df.tail(5).to_dicts())
    fingerprint_raw = f"{sorted_cols}|{row_count}|{null_total}|{sample_text}"
    return hashlib.sha256(fingerprint_raw.encode("utf-8")).hexdigest()


MASKED_NULL_PATTERNS = frozenset({
    "n/a", "na", "null", "none", "-", "--", "?", "missing", "unknown",
    "#n/a", "-999", "9999", "00/00/0000", "undefined", "blank", "n.a.", "nil"
})


def _detect_masked_null_issues(df: pl.DataFrame) -> list[Issue]:
    """Detect hidden/masked null placeholders in string and numeric columns."""
    issues = []
    n_rows = df.height
    if n_rows == 0:
        return issues

    for col in df.columns:
        dtype = df[col].dtype
        masked_count = 0

        if dtype in (pl.Utf8, pl.String):
            non_null = df[col].drop_nulls()
            if non_null.len() == 0:
                continue
            masked_mask = non_null.str.to_lowercase().str.strip_chars().is_in(list(MASKED_NULL_PATTERNS))
            masked_count = int(masked_mask.sum())
        elif dtype.is_float():
            non_null = df[col].drop_nulls()
            if non_null.len() == 0:
                continue
            masked_count = int(non_null.cast(pl.Float64).is_in([-999.0, -9999.0, 9999.0, 99999.0]).sum())
        elif dtype.is_integer():
            non_null = df[col].drop_nulls()
            if non_null.len() == 0:
                continue
            masked_count = int(non_null.cast(pl.Int64).is_in([-999, -9999, 9999, 99999]).sum())

        if masked_count > 0:
            masked_pct = (masked_count / n_rows * 100)
            severity: Severity = "high" if masked_pct >= 10 else ("medium" if masked_pct >= 3 else "low")
            
            if dtype in (pl.Utf8, pl.String):
                fix_code = f"df = df.with_columns(pl.when(pl.col({repr(col)}).str.to_lowercase().str.strip_chars().is_in({list(MASKED_NULL_PATTERNS)})).then(None).otherwise(pl.col({repr(col)})).alias({repr(col)}))"
            elif dtype.is_float():
                fix_code = f"df = df.with_columns(pl.when(pl.col({repr(col)}).cast(pl.Float64).is_in([-999.0, -9999.0, 9999.0, 99999.0])).then(None).otherwise(pl.col({repr(col)})).alias({repr(col)}))"
            else:
                fix_code = f"df = df.with_columns(pl.when(pl.col({repr(col)}).cast(pl.Int64).is_in([-999, -9999, 9999, 99999])).then(None).otherwise(pl.col({repr(col)})).alias({repr(col)}))"

            issues.append(Issue(
                id=_generate_id(),
                issue_type="missing_values",
                severity=severity,
                column=col,
                affected_rows=masked_count,
                affected_pct=masked_pct,
                description=f"{masked_count:,} masked null placeholders detected (e.g. 'N/A', '-999', '?')",
                suggested_fix="Convert masked null strings to native nulls",
                fix_code=fix_code,
            ))

    return issues


def _detect_whitespace_and_case_issues(df: pl.DataFrame) -> list[Issue]:
    """Detect leading/trailing whitespace pollution and case fragmentation in string columns."""
    issues = []
    n_rows = df.height
    if n_rows == 0:
        return issues

    for col in df.columns:
        if df[col].dtype != pl.Utf8:
            continue

        non_null = df[col].drop_nulls()
        if non_null.len() == 0:
            continue

        # ── 1. Whitespace pollution ──
        trimmed = non_null.str.strip_chars()
        space_diff = int((non_null != trimmed).sum())

        if space_diff > 0:
            pct = (space_diff / n_rows * 100)
            issues.append(Issue(
                id=_generate_id(),
                issue_type="format_issue",
                severity="low" if pct < 5 else "medium",
                column=col,
                affected_rows=space_diff,
                affected_pct=pct,
                description=f"{space_diff:,} values have leading/trailing whitespace pollution",
                suggested_fix="Trim leading and trailing whitespace",
                fix_code=f"df = df.with_columns(pl.col({repr(col)}).str.strip_chars().alias({repr(col)}))",
            ))

        # ── 2. Case fragmentation in categorical columns ──
        sample_nn = non_null if non_null.len() <= 20000 else non_null.head(20000)
        n_unique_raw = sample_nn.n_unique()
        n_unique_lower = sample_nn.str.to_lowercase().n_unique()

        if n_unique_raw > n_unique_lower and n_unique_raw <= 100:
            diff = n_unique_raw - n_unique_lower
            issues.append(Issue(
                id=_generate_id(),
                issue_type="format_issue",
                severity="medium",
                column=col,
                affected_rows=n_rows,
                affected_pct=100.0,
                description=f"Case fragmentation: {n_unique_raw} raw distinct values reduce to {n_unique_lower} when lowercased ({diff} casing variations)",
                suggested_fix="Normalize text to title case",
                fix_code=f"df = df.with_columns(pl.col({repr(col)}).str.to_titlecase().alias({repr(col)}))",
            ))

    return issues


def _detect_zero_inflation_issues(df: pl.DataFrame) -> list[Issue]:
    """
    Detects zero inflation in numeric columns (inspired by fg-data-profiling).
    Identifies features where >= 40% of observations are exact zeros, which indicates
    either structural zeros, missingness encoded as 0, or hurdle distribution behavior.
    """
    issues = []
    n_rows = df.height
    if n_rows < 10:
        return issues

    numeric_dtypes = (
        pl.Int8, pl.Int16, pl.Int32, pl.Int64,
        pl.Float32, pl.Float64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64
    )

    for col in df.columns:
        if df[col].dtype not in numeric_dtypes:
            continue

        non_null = df[col].drop_nulls()
        if non_null.len() < 10:
            continue

        zero_count = int((non_null == 0).sum())
        zero_pct = (zero_count / n_rows) * 100.0

        if zero_pct >= 40.0:
            severity: Severity = "high" if zero_pct >= 70.0 else "medium"
            desc = (
                f"{zero_count:,} zero values detected ({zero_pct:.1f}% zero inflation). "
                f"May indicate structural zeros, missingness encoded as 0, or hurdle distribution."
            )
            suggested_fix = "Flag zero-inflated column for downstream hurdle modeling or verify if 0 represents missingness"
            fix_code = f"# Zero-inflation alert for '{col}': {zero_pct:.1f}% zeros. Consider two-part model or flag indicator"

            issues.append(Issue(
                id=_generate_id(),
                issue_type="zero_inflation",
                severity=severity,
                column=col,
                affected_rows=zero_count,
                affected_pct=zero_pct,
                description=desc,
                suggested_fix=suggested_fix,
                fix_code=fix_code,
            ))

    return issues


def _detect_extreme_skewness_issues(df: pl.DataFrame) -> list[Issue]:
    """
    Detects severe distributional skewness (|skew| >= 3.0) in numeric columns (inspired by fg-data-profiling).
    Heavy-tailed asymmetry distorts linear estimators, mean calculations, and distance metrics.
    """
    issues = []
    n_rows = df.height
    if n_rows < 20:
        return issues

    numeric_dtypes = (
        pl.Int8, pl.Int16, pl.Int32, pl.Int64,
        pl.Float32, pl.Float64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64
    )

    for col in df.columns:
        if df[col].dtype not in numeric_dtypes:
            continue

        non_null = df[col].drop_nulls()
        if non_null.len() < 20:
            continue

        try:
            skew_val = non_null.skew()
            if skew_val is None:
                continue
            abs_skew = abs(float(skew_val))
            if abs_skew >= 3.0:
                severity: Severity = "high" if abs_skew >= 5.0 else "medium"
                direction = "right-skewed (positive tail)" if skew_val > 0 else "left-skewed (negative tail)"
                desc = (
                    f"Extreme distribution skewness detected (skewness = {skew_val:.2f}, {direction}). "
                    f"Linear estimators and distance metrics will be distorted."
                )
                min_val = non_null.min()
                if min_val is not None and min_val >= 0:
                    suggested_fix = "Apply log1p transformation to stabilize variance and normalize tail"
                    fix_code = f"df = df.with_columns(pl.col({repr(col)}).log1p().alias({repr(col + '_log1p')}))"
                else:
                    suggested_fix = "Apply Box-Cox / Yeo-Johnson power or quantile transformation"
                    fix_code = f"# Extreme skewness ({skew_val:.2f}) for '{col}': apply power or quantile transformation"

                issues.append(Issue(
                    id=_generate_id(),
                    issue_type="extreme_skewness",
                    severity=severity,
                    column=col,
                    affected_rows=n_rows,
                    affected_pct=100.0,
                    description=desc,
                    suggested_fix=suggested_fix,
                    fix_code=fix_code,
                ))
        except Exception:
            continue

    return issues


def _detect_rare_category_issues(df: pl.DataFrame) -> list[Issue]:
    """
    Detects infrequent category levels (< 1% frequency) in categorical features (inspired by fg-data-profiling).
    Prevents high-variance one-hot expansion and out-of-vocabulary generalization errors.
    """
    issues = []
    n_rows = df.height
    if n_rows < 50:
        return issues

    for col in df.columns:
        if df[col].dtype != pl.Utf8:
            continue

        non_null = df[col].drop_nulls()
        total_valid = non_null.len()
        if total_valid < 50:
            continue

        val_counts = non_null.value_counts()
        if val_counts.height < 3:
            continue

        rare_categories = []
        total_rare_rows = 0
        threshold_count = max(1, int(total_valid * 0.01))

        for row in val_counts.iter_rows():
            category, count = row[0], row[1]
            if count <= threshold_count and category is not None:
                rare_categories.append(str(category))
                total_rare_rows += count

        if len(rare_categories) >= 2 and total_rare_rows >= 3:
            affected_pct = (total_rare_rows / n_rows) * 100.0
            severity: Severity = "medium" if affected_pct >= 5.0 else "low"
            samples = rare_categories[:3]
            desc = (
                f"{len(rare_categories)} rare category levels (<1% frequency each, e.g. {samples}) "
                f"accounting for {total_rare_rows:,} rows ({affected_pct:.1f}%). "
                f"May cause high-variance one-hot encoding or out-of-vocabulary test errors."
            )
            suggested_fix = "Group rare categories into an 'Other' bucket"
            fix_code = (
                f"df = df.with_columns(pl.when(pl.col({repr(col)}).is_in({rare_categories[:20]}))"
                f".then(pl.lit('Other')).otherwise(pl.col({repr(col)})).alias({repr(col)}))"
            )

            issues.append(Issue(
                id=_generate_id(),
                issue_type="rare_categories",
                severity=severity,
                column=col,
                affected_rows=total_rare_rows,
                affected_pct=affected_pct,
                description=desc,
                suggested_fix=suggested_fix,
                fix_code=fix_code,
            ))

    return issues


def _detect_uniform_distribution_issues(df: pl.DataFrame) -> list[Issue]:
    """
    Detects discrete features with unnaturally uniform distributions (inspired by fg-data-profiling).
    Checks if frequencies across distinct categories/integer levels exhibit a coefficient of variation < 12%,
    which strongly signals synthetic data generation, sequential counter/hash bucketing, or balance sampling.
    """
    issues = []
    n_rows = df.height
    if n_rows < 100:
        return issues

    for col in df.columns:
        dtype = df[col].dtype
        is_discrete = dtype in (
            pl.Utf8, pl.Int8, pl.Int16, pl.Int32, pl.Int64,
            pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64
        )
        if not is_discrete:
            continue

        non_null = df[col].drop_nulls()
        total_valid = non_null.len()
        if total_valid < 100:
            continue

        n_unique = non_null.n_unique()
        if n_unique < 5 or n_unique > 50:
            continue

        val_counts = non_null.value_counts()
        counts_list = [row[1] for row in val_counts.iter_rows()]
        mean_count = sum(counts_list) / len(counts_list)
        if mean_count < 5:
            continue

        variance = sum((c - mean_count) ** 2 for c in counts_list) / len(counts_list)
        std_count = variance ** 0.5
        cv = std_count / mean_count if mean_count > 0 else 1.0

        if cv < 0.12:
            desc = (
                f"Near-uniform distribution detected across {n_unique} discrete categories (count CV = {cv:.1%}). "
                f"Frequencies are suspiciously evenly distributed, characteristic of synthetic data or balance sampling."
            )
            suggested_fix = "Verify whether uniform distribution aligns with domain expectations or indicates synthetic generator artifacts"
            fix_code = f"# Uniform distribution verification for '{col}': count CV={cv:.1%} across {n_unique} categories"

            issues.append(Issue(
                id=_generate_id(),
                issue_type="uniform_distribution",
                severity="low",
                column=col,
                affected_rows=n_rows,
                affected_pct=100.0,
                description=desc,
                suggested_fix=suggested_fix,
                fix_code=fix_code,
            ))

    return issues


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

def detect_issues(
    df: pl.DataFrame,
    smart_schema: dict[str, Any] | None = None,
    outliers: dict[str, Any] | None = None,
) -> IssueLedger:
    """
    Detect all data quality issues and return an IssueLedger.
    
    Args:
        df: Polars DataFrame to analyze
        smart_schema: Optional smart schema analysis results
        outliers: Optional outlier detection results
        
    Returns:
        IssueLedger with all detected issues
    """
    logger.info(f"Detecting issues for DataFrame with {df.height} rows, {df.width} columns")
    
    ledger = IssueLedger()
    
    # Detect various issue types
    for issue in _detect_blank_row_issues(df):
        ledger.add_issue(issue)

    for issue in _detect_empty_column_issues(df):
        ledger.add_issue(issue)
    
    for issue in _detect_summary_rows_and_mid_headers(df):
        ledger.add_issue(issue)
    
    for issue in _detect_missing_value_issues(df):
        ledger.add_issue(issue)
    
    for issue in _detect_masked_null_issues(df):
        ledger.add_issue(issue)
    
    for issue in _detect_duplicate_issues(df):
        ledger.add_issue(issue)

    for issue in _detect_fuzzy_duplicate_issues(df):
        ledger.add_issue(issue)

    for issue in _detect_whitespace_and_case_issues(df):
        ledger.add_issue(issue)

    for issue in _detect_business_rule_violations(df):
        ledger.add_issue(issue)
    
    for issue in _detect_constant_column_issues(df):
        ledger.add_issue(issue)
    
    for issue in _detect_type_mismatch_issues(df, smart_schema):
        ledger.add_issue(issue)
    
    for issue in _detect_outlier_issues(df, outliers):
        ledger.add_issue(issue)
    
    for issue in _detect_high_cardinality_issues(df):
        ledger.add_issue(issue)

    # ── fg-data-profiling Extended Alerts ──
    for issue in _detect_zero_inflation_issues(df):
        ledger.add_issue(issue)

    for issue in _detect_extreme_skewness_issues(df):
        ledger.add_issue(issue)

    for issue in _detect_rare_category_issues(df):
        ledger.add_issue(issue)

    for issue in _detect_uniform_distribution_issues(df):
        ledger.add_issue(issue)
    
    # Sort by severity
    severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    ledger.issues.sort(key=lambda x: severity_order.get(x.severity, 4))
    
    logger.info(f"Detected {len(ledger.issues)} issues")
    return ledger


_REMEDIATION_ISSUE_TO_OP: dict[str, str] = {
    "duplicates": "remove_duplicates",
    "type_mismatch": "type_conversion",
    "outliers": "replace_outliers",
    "contextual_imputation": "contextual_imputation",
}


class _SafeDateTime:
    now = staticmethod(datetime.now)


_SAFE_REMEDIATION_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "print": print,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "zip": zip,
    "True": True,
    "False": False,
    "None": None,
}

_FORBIDDEN_REMEDIATION_ATTRS = frozenset({
    "sys", "modules", "os", "subprocess", "builtins", "eval", "exec", "open", "compile",
    "__import__", "globals", "locals", "pipe", "map_elements", "read_csv", "write_csv",
    "read_excel", "write_excel", "read_parquet", "write_parquet", "scan_parquet", "scan_csv",
    "read_json", "read_ndjson", "scan_ndjson", "scan_ipc", "read_delta", "scan_delta",
    "write_json", "write_ndjson", "write_database", "write_delta",
    "sink_csv", "sink_parquet", "sink_ndjson", "sink_ipc", "from_csv", "from_pandas", "from_arrow",
    "read_database", "read_database_uri", "read_ipc", "write_ipc", "read_avro", "write_avro",
    "ctypes", "ctypeslib", "shutil", "io", "pathlib", "posix", "socket", "urllib", "requests",
    "format", "format_map", "__format__",
})

_ALLOWED_REMEDIATION_NAMES = set(_SAFE_REMEDIATION_BUILTINS.keys()) | {"df", "pl", "datetime"}

_FORBIDDEN_REMEDIATION_AST_NODES = (
    ast.Import, ast.ImportFrom,
    ast.AsyncFunctionDef, ast.FunctionDef, ast.ClassDef, ast.Lambda,
    ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
    ast.While, ast.For, ast.AsyncFor,
    ast.With, ast.AsyncWith,
    ast.Try,
    ast.Global, ast.Nonlocal, ast.Delete,
)


def validate_remediation_code(fix_code: str) -> ast.AST:
    """Validate an issue remediation snippet strictly using AST whitelist rules."""
    if not fix_code or not isinstance(fix_code, str) or not fix_code.strip():
        raise ValueError("fix_code cannot be empty.")
    if fix_code.strip().startswith("#"):
        return ast.parse("pass", mode="exec")
    tree = ast.parse(fix_code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_REMEDIATION_AST_NODES):
            raise ValueError(f"Construct '{type(node).__name__}' is prohibited in remediation code.")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr in _FORBIDDEN_REMEDIATION_ATTRS:
                raise ValueError(f"Accessing attribute '{node.attr}' is prohibited in remediation code.")
        elif isinstance(node, ast.Name):
            if node.id not in _ALLOWED_REMEDIATION_NAMES:
                raise ValueError(f"Identifier '{node.id}' is prohibited in remediation code.")
        elif isinstance(node, ast.Subscript):
            if (
                isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, str)
                and node.slice.value.startswith("__")
            ):
                raise ValueError("Accessing private dictionary key is prohibited in remediation code.")
    return tree


def _validate_and_exec_issue_fix(df: pl.DataFrame, issue: Issue) -> tuple[pl.DataFrame, bool, str | None]:
    """Validate an issue's fix_code AST safely and execute it against df."""
    if not issue.fix_code or issue.fix_code.startswith("#"):
        return df, False, "no executable fix_code"

    safe_globals = {
        "__builtins__": _SAFE_REMEDIATION_BUILTINS,
        "pl": pl,
        "datetime": _SafeDateTime,
    }
    loc_env: dict[str, Any] = {"df": df, "pl": pl}
    try:
        validate_remediation_code(issue.fix_code)
        exec(issue.fix_code, safe_globals, loc_env)
        new_df = loc_env.get("df")
        if isinstance(new_df, pl.DataFrame):
            return new_df, True, None
        return df, False, "fix_code did not produce a Polars DataFrame"
    except Exception as exc:
        logger.warning("Failed to apply remediation fix for issue %s: %s", issue.id, exc)
        return df, False, str(exc)


def _count_changed_values(df_before: pl.DataFrame, df_after: pl.DataFrame, column: str | None) -> int:
    """Estimate changed cell count safely for TransformationDAG audit metadata."""
    if df_before.shape == df_after.shape and column and column in df_before.columns and column in df_after.columns:
        try:
            changed = (
                df_before[column].cast(pl.Utf8, strict=False).fill_null("__NULL__")
                != df_after[column].cast(pl.Utf8, strict=False).fill_null("__NULL__")
            ).sum()
            return int(changed or 0)
        except Exception:
            return 0
    return abs(df_before.height - df_after.height)


def _uses_text_column(code: str, column: str) -> bool:
    """Identify text operations on the original column, independent of any explicit cast."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "str":
            access = node
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.args:
            access = node.func
            arg = node.args[0]
            if access.attr == "is_in" and isinstance(arg, (ast.List, ast.Tuple, ast.Set)):
                values = arg.elts
            elif access.attr == "replace" and isinstance(arg, ast.Dict):
                values = arg.keys
            else:
                continue
            if not values or not all(isinstance(value, ast.Constant) and isinstance(value.value, str) for value in values):
                continue
        else:
            continue
        receiver = access.value
        if not isinstance(receiver, ast.Call) or not receiver.args:
            continue
        function, target = receiver.func, receiver.args[0]
        if (isinstance(function, ast.Attribute) and function.attr == "col"
                and isinstance(function.value, ast.Name) and function.value.id == "pl"
                and isinstance(target, ast.Constant) and target.value == column):
            return True
    return False


def apply_remediation_with_audit(
    df: pl.DataFrame,
    ledger: IssueLedger,
    dag: Any | None = None,
    selected_ids: list[str] | None = None,
    row_comparison: RowComparison | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """
    Apply approved/modified/selected IssueLedger fixes with TransformationDAG audit tracking.

    Returns (remediated_df, audit_summary).
    """
    if not isinstance(df, pl.DataFrame):
        raise TypeError(f"Expected pl.DataFrame, got {type(df)}")

    selected_set = set(selected_ids) if selected_ids is not None else None
    issues_to_apply: list[Issue] = []
    rejected_issues: list[dict[str, Any]] = []

    for issue in ledger.issues:
        if selected_set is not None:
            if issue.id in selected_set:
                issues_to_apply.append(issue)
        elif issue.status in ("approved", "modified"):
            issues_to_apply.append(issue)
        elif issue.status == "rejected":
            rejected_issues.append({
                "id": issue.id,
                "issue_type": issue.issue_type,
                "column": issue.column,
                "user_note": issue.user_note,
            })

    audit: dict[str, Any] = {
        "applied": [],
        "failed": [],
        "rejected": rejected_issues,
        "applied_columns": [],
        "duplicates_removed": 0,
    }

    if not issues_to_apply:
        return df, audit

    applied_cols_seen: set[str] = set()
    input_schema = df.schema
    for issue in issues_to_apply:
        column = issue.column
        if (
            issue.status == "approved" and column in input_schema
            and issue.fix_code and not issue.fix_code.startswith("#")
        ):
            current_type = df.schema.get(column)
            reason = None
            if current_type is None:
                reason = "An earlier rule removed the column."
            elif (
                input_schema[column] == pl.String and current_type != pl.String
                and _uses_text_column(issue.fix_code, column)
            ):
                reason = f"An earlier rule converted the column from text to {current_type}."
            if reason:
                audit.setdefault("skipped", []).append({
                    "id": issue.id, "issue_type": issue.issue_type, "column": column, "reason": reason,
                })
                continue
        step_start = time.perf_counter()
        df_before = df.clone()
        df, ok, err = _validate_and_exec_issue_fix(df, issue)
        if not ok:
            if err and err != "no executable fix_code":
                audit["failed"].append({
                    "id": issue.id,
                    "issue_type": issue.issue_type,
                    "column": issue.column,
                    "error": err,
                })
            continue

        rows_delta = df_before.height - df.height
        if row_comparison is not None:
            row_comparison.record_remediation(df_before, df, issue.fix_code, column=issue.column, issue_type=issue.issue_type)
        values_changed = _count_changed_values(df_before, df, issue.column)
        if issue.issue_type == "duplicates" and rows_delta > 0:
            audit["duplicates_removed"] += rows_delta
        if issue.column:
            applied_cols_seen.add(issue.column)

        audit["applied"].append({
            "id": issue.id,
            "issue_type": issue.issue_type,
            "column": issue.column,
            "status": issue.status,
            "rows_delta": rows_delta,
            "values_changed": values_changed,
        })
        logger.info("Applied remediation fix for issue %s (%s: %s)", issue.id, issue.issue_type, issue.column)

        if dag is not None and (
            df_before.shape != df.shape or values_changed > 0
        ):
            op_name = _REMEDIATION_ISSUE_TO_OP.get(issue.issue_type, "custom")
            dag.add_node(
                operation=op_name,
                df_before=df_before,
                df_after=df,
                target_column=issue.column,
                parameters={
                    "source": "issue_ledger",
                    "issue_id": issue.id,
                    "issue_type": issue.issue_type,
                    "status": issue.status,
                    "suggested_fix": issue.suggested_fix,
                },
                duration_ms=(time.perf_counter() - step_start) * 1000,
                values_changed=values_changed,
            )

    audit["applied_columns"] = sorted(applied_cols_seen)
    return df, audit


def apply_remediation(
    df: pl.DataFrame,
    ledger: IssueLedger,
    selected_ids: list[str] | None = None
) -> pl.DataFrame:
    """
    Applies approved or selected quality remediation fixes to a Polars DataFrame safely.
    
    Args:
        df: Input Polars DataFrame
        ledger: IssueLedger containing quality issues
        selected_ids: Optional specific issue IDs to execute (if None, applies all approved/modified)
        
    Returns:
        Remediated Polars DataFrame
    """
    remediated_df, _ = apply_remediation_with_audit(df, ledger, dag=None, selected_ids=selected_ids)
    return remediated_df

