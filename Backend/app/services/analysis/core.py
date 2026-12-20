from __future__ import annotations
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import polars as pl
from app.services.analysis_config import AnalysisConfig
from app.services.insight_ranking import rank_insights

# Import modularized components
from app.services.analysis.validation import validate_input, EmptyDatasetError, InsufficientDataError, AnalysisError
from app.services.analysis.classification import classify_numeric_columns
from app.services.analysis.statistics import compute_summary, compute_correlation
from app.services.analysis.correlations import compute_phik_matrix
from app.services.analysis.outliers import detect_outliers
from app.services.analysis.time_series import analyze_time_series
from app.services.analysis.missing import analyze_missing_patterns

logger = logging.getLogger(__name__)

@dataclass
class AnalysisResult:
    metadata:                  dict[str, Any]                  = field(default_factory=dict)
    summary:                   dict[str, dict[str, float]]     = field(default_factory=dict)
    correlation:               dict[str, dict[str, float]]     = field(default_factory=dict)
    strong_correlations:       list[dict[str, Any]]            = field(default_factory=list)
    phik_matrix:               dict[str, dict[str, float]]     = field(default_factory=dict)
    phik_strong_associations:  list[dict[str, Any]]            = field(default_factory=list)
    outliers:                  dict[str, dict[str, Any]]       = field(default_factory=dict)
    categorical_distribution:  dict[str, dict[str, Any]]       = field(default_factory=dict)
    column_quality_flags:      dict[str, list[str]]            = field(default_factory=dict)
    ranked_insights:           list[dict[str, Any]]            = field(default_factory=list)
    timing_ms:                 float                           = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata":                  self.metadata,
            "summary":                   self.summary,
            "correlation":               self.correlation,
            "strong_correlations":       self.strong_correlations,
            "phik_matrix":               self.phik_matrix,
            "phik_strong_associations":  self.phik_strong_associations,
            "outliers":                  self.outliers,
            "categorical_distribution":  self.categorical_distribution,
            "column_quality_flags":      self.column_quality_flags,
            "ranked_insights":           self.ranked_insights,
            "timing_ms":                 round(self.timing_ms, 2),
        }

def analyze_dataset(df: pl.DataFrame, top_categories: int = 10, config: AnalysisConfig | None = None) -> dict[str, Any]:
    start = time.perf_counter()
    validate_input(df)
    
    # Initialize Config if not provided
    if config is None:
        config = AnalysisConfig.default()
        logger.info("Using default AnalysisConfig")
    else:
        logger.info(f"Using provided AnalysisConfig for domain: {config.domain}")
    
    # Get all numeric columns using Polars is_numeric
    all_numeric_cols = [c for c, t in df.schema.items() if t.is_numeric()]
    raw_cat_cols = [c for c in df.columns if c not in all_numeric_cols]
    
    # Exclude date/time columns and high-cardinality unique text from categorical distributions
    date_patterns = ['date', 'time', 'timestamp', 'created_at', 'updated_at', 'modified_at', 'dob']
    cat_cols = []
    for c in raw_cat_cols:
        c_lower = c.lower()
        is_date_name = any(p in c_lower for p in date_patterns)
        is_date_type = df[c].dtype in (pl.Date, pl.Datetime)
        high_cardinality = (df[c].n_unique() / df.height > 0.85) if df.height > 20 else False
        if not (is_date_name or is_date_type or high_cardinality):
            cat_cols.append(c)
    
    # Semantic column classification - filter out IDs, dates, low-variance
    column_classification = classify_numeric_columns(df, all_numeric_cols)
    analytical_cols = column_classification["analytical"]
    excluded_cols = column_classification["excluded"]
    constant_cols = [
        c for c in df.columns
        if df[c].drop_nulls().n_unique() <= 1
    ]
    
    logger.info(f"Column classification: {len(analytical_cols)} analytical, {len(excluded_cols)} excluded")
    if excluded_cols:
        logger.info(f"Excluded from analysis: {excluded_cols} - Reasons: {column_classification['exclusion_reasons']}")
    
    metadata = {
        "total_rows": df.height,
        "total_columns": df.width,
        "numeric_columns": len(all_numeric_cols),
        "categorical_columns": len(cat_cols),
        "analytical_numeric_columns": len(analytical_cols),
        "excluded_columns": excluded_cols,
        "constant_columns": constant_cols,
        "exclusion_reasons": column_classification["exclusion_reasons"]
    }
    
    # Use analytical columns, or fall back to all numeric columns if all were excluded (e.g. constant/ID columns)
    cols_for_summary = analytical_cols if len(analytical_cols) > 0 else all_numeric_cols
    summary_stats = compute_summary(df, cols_for_summary)
    
    correlation = {}
    strong_pairs = []
    phik_matrix = {}
    phik_strong = []
    if config.enable_correlation:
        if "correlation_strong_threshold" in config.model_fields_set:
            correlation, strong_pairs = compute_correlation(df, analytical_cols, config.correlation_strong_threshold)
        else:
            correlation, strong_pairs = compute_correlation(df, analytical_cols)
        try:
            phik_cols = analytical_cols + cat_cols[:6]
            phik_matrix, phik_strong = compute_phik_matrix(df, columns=phik_cols)
        except Exception as phik_err:
            logger.warning("Phik correlation calculation skipped: %s", phik_err)
    
    outliers = {}
    if config.enable_outliers:
        multiplier = config.outlier_iqr_multiplier if "outlier_iqr_multiplier" in config.model_fields_set else None
        outliers = detect_outliers(df, analytical_cols, iqr_multiplier=multiplier)
    
    # Tier 1: Time Series Analysis (still use all numeric for now, since it looks for datetime cols)
    time_series_analysis = {}
    if config.enable_time_series:
        time_series_analysis = analyze_time_series(df, analytical_cols)
    
    # Tier 1: Missing Value Patterns
    missing_patterns = analyze_missing_patterns(df)
    
    # Categorical Distribution (Top 10 + Information Theoretic Diversity)
    cat_dist = {}
    import math
    for c in (cat_cols if config.enable_categorical else []):
        valid_series = df[c].drop_nulls()
        total_valid = valid_series.len()
        full_counts = valid_series.value_counts(sort=True)
        counts = full_counts.head(top_categories)
        cats = {}
        
        # Information Theoretic calculations over full frequency distribution
        entropy = 0.0
        simpson_sum = 0.0
        rare_categories_count = 0
        n_unique_categories = full_counts.height
        
        if total_valid > 0:
            for row in full_counts.iter_rows():
                cnt = row[1]
                prob = cnt / total_valid
                if prob > 0:
                    entropy -= prob * math.log2(prob)
                    simpson_sum += prob ** 2
                if prob < 0.01:
                    rare_categories_count += 1
                    
        normalized_entropy = round(entropy / math.log2(n_unique_categories), 4) if n_unique_categories > 1 else 0.0
        simpson_diversity = round(1.0 - simpson_sum, 4) if total_valid > 0 else 0.0
        
        for row in counts.iter_rows():
            val, cnt = row
            cats[str(val)] = {"count": cnt, "percentage": round(cnt / df.height * 100, 2)}
            
        cat_dist[c] = {
            "categories": cats,
            "total_unique": df[c].n_unique(),
            "missing_pct": round(df[c].null_count() / df.height * 100, 2),
            "shannon_entropy": round(entropy, 4),
            "normalized_evenness": normalized_entropy,
            "simpson_diversity": simpson_diversity,
            "rare_categories_count": rare_categories_count,
        }
        
    # Tier 5: Insight Ranking
    # Aggregating all partial results to pass to ranking engine
    partial_results_for_ranking = {
        "strong_correlations": strong_pairs,
        "outliers": outliers,
        "missing_patterns": missing_patterns,
        "time_series_analysis": time_series_analysis
    }
    ranked_insights = rank_insights(partial_results_for_ranking)
    logger.info(f"Insight Ranking: Generated {len(ranked_insights)} insights")

    elapsed = (time.perf_counter() - start) * 1000
    
    # Build result with new fields
    result = AnalysisResult(
        metadata=metadata,
        summary=summary_stats,
        correlation=correlation,
        strong_correlations=strong_pairs,
        phik_matrix=phik_matrix,
        phik_strong_associations=phik_strong,
        outliers=outliers,
        categorical_distribution=cat_dist,
        ranked_insights=[i.to_dict() for i in ranked_insights],
        timing_ms=elapsed
    ).to_dict()
    
    # Add Tier 1 enhancements
    result["time_series_analysis"] = time_series_analysis
    result["missing_patterns"] = missing_patterns
    
    # ─── Tier 1 + Tier 2: Pipeline Steps ─────────────────────────────────────────
    # Each step enriches `result` in-place. Only data errors are caught;
    # code bugs (ImportError, AttributeError) propagate immediately.
    from app.services.analysis_pipeline import DEFAULT_STEPS, run_pipeline
    enabled = {"feature_engineering": config.enable_feature_engineering_recs, "smart_schema": config.enable_smart_schema}
    steps = [step for step in DEFAULT_STEPS if enabled.get(step.name, True)]
    pipeline_outcome = run_pipeline(df, result, steps)
    outcomes = {step.name: "completed" if step.success else "failed" for step in pipeline_outcome.steps}
    result["analysis_steps"] = [
        {"name": step.name, "status": outcomes.get(step.name, "disabled")} for step in DEFAULT_STEPS
    ]
    if pipeline_outcome.failed:
        logger.warning(
            "Pipeline: %d step(s) failed: %s",
            len(pipeline_outcome.failed),
            [s.name for s in pipeline_outcome.failed],
        )

    # Re-evaluate ranked insights now that pipeline steps (supervised/unsupervised/kats) have enriched result
    try:
        ranked_insights = rank_insights(result)
        result["ranked_insights"] = [i.to_dict() for i in ranked_insights]
        logger.info(f"Insight Ranking (Enriched): Generated {len(ranked_insights)} executive insights")
    except Exception as exc:
        logger.warning(f"Failed to refresh ranked insights with pipeline data: {exc}")
        
    # Preserve the missing confidence result when its pipeline step failed.
    if "confidence_scores" in result and result["confidence_scores"] is not None:
        result["ml_readiness"] = result["confidence_scores"].get("ml_readiness", {})
    else:
        result["ml_readiness"] = {}
    result["timing_ms"] = round((time.perf_counter() - start) * 1000, 2)
    return result


def build_empty_dataset_analysis(df: pl.DataFrame, duration_s: float = 0.0) -> dict[str, Any]:
    """Build a valid analysis dictionary for a dataset with 0 rows or 0 columns."""
    numeric_cols = [c for c, t in df.schema.items() if t.is_numeric()]
    cat_cols = [c for c in df.columns if c not in numeric_cols]

    try:
        from app.services.analysis_decisions import evaluate_analysis_decisions
        decisions_data = evaluate_analysis_decisions(df).to_dict()
    except Exception:
        decisions_data = {"decisions": [], "summary": {"total": 0, "ran": 0, "skipped": 0}}

    try:
        from app.services.confidence_scoring import calculate_confidence_scores
        conf_scores = calculate_confidence_scores(df)
        confidence_data = conf_scores if isinstance(conf_scores, dict) else conf_scores.to_dict()
    except Exception:
        confidence_data = {
            "columns": [],
            "dataset_confidence": 0.0,
            "dataset_grade": "F",
            "high_confidence_count": 0,
            "low_confidence_count": 0,
            "critical_issues": ["Dataset contains 0 populated rows"],
            "ml_readiness": {"is_ready": False, "score": 0.0, "reasons": ["Dataset contains 0 rows"]},
            "data_quality_index": 0.0,
        }

    return {
        "metadata": {
            "total_rows": df.height,
            "total_columns": df.width,
            "numeric_columns": numeric_cols,
            "categorical_columns": cat_cols,
            "status": "empty_dataset",
            "message": "Dataset contains 0 populated records after cleaning or filtering.",
        },
        "summary": {},
        "correlation": {},
        "strong_correlations": [],
        "phik_matrix": {},
        "phik_strong_associations": [],
        "outliers": {},
        "categorical_distribution": {},
        "column_quality_flags": {},
        "ranked_insights": [],
        "timing_ms": round(duration_s * 1000, 2),
        "time_series_analysis": {},
        "missing_patterns": {},
        "confidence_scores": confidence_data,
        "analysis_decisions": decisions_data,
        "semantic_analysis": {},
        "feature_engineering": {},
        "smart_schema": {},
        "recommendations": {
            "domain_specific": [],
            "data_quality": [{"title": "Populate dataset records", "description": "Dataset contains 0 populated rows; all rows were empty or dropped as blank.", "priority": "high"}],
            "analysis": [],
            "visualization": [],
        },
        "unsupervised_learning": {},
        "supervised_learning": {},
        "ml_readiness": {
            "is_ready": False,
            "score": 0.0,
            "reasons": ["Dataset contains 0 records."],
        },
    }



