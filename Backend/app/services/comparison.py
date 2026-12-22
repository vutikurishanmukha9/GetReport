"""
Comparison Service - Tier 4 Post-Clean Validation Loop

This service calculates the "delta" between the original dataset (before cleaning)
and the final dataset (after cleaning). It provides quantifiable metrics on how much
the data quality has improved.

Key Metrics:
- Completeness Score (100% - % missing)
- Uniqueness Score (100% - % duplicates)
- Value Distribution shifts (mean, std dev changes)
- Schema evolution
"""

import math
import logging
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional
import polars as pl

logger = logging.getLogger(__name__)

@dataclass
class QualityMetric:
    metric: str         # "missing_count", "unique_count", "mean", "std"
    before: float
    after: float
    delta: float        # after - before
    percent_change: float # (after - before) / before * 100
    improvement: bool   # Did clarity improve?

@dataclass
class ColumnComparison:
    column: str
    dtype_before: str
    dtype_after: str
    metrics: List[QualityMetric]
    warnings_resolved: int = 0
    column_before: str | None = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "column": self.column,
            "column_before": self.column_before,
            "dtype_before": self.dtype_before,
            "dtype_after": self.dtype_after,
            "metrics": [asdict(m) for m in self.metrics],
            "warnings_resolved": self.warnings_resolved
        }

@dataclass
class DatasetComparison:
    rows_before: int
    rows_after: int
    cols_before: int
    cols_after: int
    completeness_score_before: float
    completeness_score_after: float
    uniqueness_score_before: float
    uniqueness_score_after: float
    column_changes: Dict[str, ColumnComparison] = field(default_factory=dict)
    missing_cells: tuple[int, int] = (0, 0)
    duplicate_rows: tuple[int, int] = (0, 0)
    removed_columns: dict[str, str] = field(default_factory=dict)
    added_columns: dict[str, str] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        missing_before, missing_after = self.missing_cells
        duplicates_before, duplicates_after = self.duplicate_rows
        return {
            "summary": {
                "rows": {"before": self.rows_before, "after": self.rows_after, "delta": self.rows_after - self.rows_before},
                "cols": {"before": self.cols_before, "after": self.cols_after, "delta": self.cols_after - self.cols_before},
                "missing": {"before": missing_before, "after": missing_after, "delta": missing_after - missing_before},
                "duplicates": {"before": duplicates_before, "after": duplicates_after, "delta": duplicates_after - duplicates_before},
                "completeness": {
                    "before": round(self.completeness_score_before, 2),
                    "after": round(self.completeness_score_after, 2),
                    "delta": round(self.completeness_score_after - self.completeness_score_before, 2)
                },
                "uniqueness": {
                    "before": round(self.uniqueness_score_before, 2),
                    "after": round(self.uniqueness_score_after, 2),
                    "delta": round(self.uniqueness_score_after - self.uniqueness_score_before, 2)
                }
            },
            "columns": {k: v.to_dict() for k, v in self.column_changes.items()},
            "removed_columns": self.removed_columns,
            "added_columns": self.added_columns,
        }

class ComparisonService:
    
    def compare(
        self, df_before: pl.DataFrame, df_after: pl.DataFrame, *,
        column_names: dict[str, str] | None = None, schema_verified: bool = True,
    ) -> DatasetComparison:
        """
        Compare two dataframes and return a comprehensive comparison report.
        """
        if df_before is None:
            df_before = pl.DataFrame()
        if df_after is None:
            df_after = pl.DataFrame()
        rows_before, cols_before = df_before.shape
        rows_after, cols_after = df_after.shape
        nulls_before, comp_before, unique_before = self._measure(df_before)
        nulls_after, comp_after, unique_after = self._measure(df_after)

        comparison = DatasetComparison(
            rows_before=rows_before,
            rows_after=rows_after,
            cols_before=cols_before,
            cols_after=cols_after,
            completeness_score_before=comp_before,
            completeness_score_after=comp_after,
            uniqueness_score_before=unique_before / rows_before * 100 if rows_before and cols_before else 0.0,
            uniqueness_score_after=unique_after / rows_after * 100 if rows_after and cols_after else 0.0,
            missing_cells=(nulls_before, nulls_after),
            duplicate_rows=(rows_before - unique_before, rows_after - unique_after),
        )
        if not schema_verified:
            return comparison
        if column_names is None:
            from app.services.data_processing import _build_unique_snake_columns

            column_names = _build_unique_snake_columns(df_before.columns)
        pairs = {before: after for before, after in column_names.items() if before in df_before.schema and after in df_after.schema}
        comparison.removed_columns = {name: str(dtype) for name, dtype in df_before.schema.items() if name not in pairs}
        mapped_after = set(pairs.values())
        comparison.added_columns = {name: str(dtype) for name, dtype in df_after.schema.items() if name not in mapped_after}
        for before, after in pairs.items():
            column = self._compare_column(df_before[before], df_after[after], after)
            column.column_before = before
            comparison.column_changes[after] = column
        return comparison

    @staticmethod
    def _measure(df: pl.DataFrame) -> tuple[int, float, int]:
        if not df.height or not df.width:
            return 0, 0.0, 0
        nulls = int(df.null_count().sum_horizontal().item())
        return nulls, (1 - nulls / (df.height * df.width)) * 100, df.n_unique()

    def _compare_column(self, s_before: pl.Series, s_after: pl.Series, col_name: str) -> ColumnComparison:
        metrics = []
        
        # Metric: Missing Count
        missing_before = s_before.null_count()
        missing_after = s_after.null_count()
        metrics.append(self._make_metric("missing_count", missing_before, missing_after, lower_is_better=True))
        
        # Metric: Unique Count
        unique_before = s_before.n_unique()
        unique_after = s_after.n_unique()
        # Higher uniqueness isn't always "better" (e.g. categorical), but meaningful change is noted
        metrics.append(self._make_metric("unique_count", unique_before, unique_after, lower_is_better=False)) 
        
        # Metric: Mean (if numeric)
        if s_after.dtype.is_numeric() and s_before.dtype.is_numeric():
            mean_before = s_before.mean() or 0.0
            mean_after = s_after.mean() or 0.0
            metrics.append(self._make_metric("mean", mean_before, mean_after, lower_is_better=None))
            
            std_before = s_before.std() or 0.0
            std_after = s_after.std() or 0.0
            metrics.append(self._make_metric("std", std_before, std_after, lower_is_better=True)) # Generally less variance *might* imply cleaner data (outliers removed)

        return ColumnComparison(
            column=col_name,
            dtype_before=str(s_before.dtype),
            dtype_after=str(s_after.dtype),
            metrics=metrics,
            warnings_resolved=0 # Placeholder logic, could count resolved rules
        )

    def _make_metric(self, name: str, before: float, after: float, lower_is_better: Optional[bool]) -> QualityMetric:
        # Check for NaN/None and handle gracefully
        import math
        if before is None or not math.isfinite(before): before = 0.0
        if after is None or not math.isfinite(after): after = 0.0
        
        delta = after - before
        
        if before != 0:
            pct_change = (delta / before) * 100
        else:
            pct_change = 0.0 if delta == 0 else 100.0 # Arbitrary 100% if starting from 0 to something
            
        # Determine improvement
        improved = False
        if lower_is_better is True:
            improved = after < before
        elif lower_is_better is False:
            improved = after > before
        else:
            # Neutral metric (like Mean), just tracking change
            improved = abs(delta) > 0 
            
        return QualityMetric(
            metric=name,
            before=before,
            after=after,
            delta=delta,
            percent_change=round(pct_change, 2),
            improvement=improved
        )

    def _empty_comparison(self) -> DatasetComparison:
        return DatasetComparison(0,0,0,0,0.0,0.0,0.0,0.0)

# Singleton instance
comparison_service = ComparisonService()
