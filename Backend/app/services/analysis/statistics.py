from __future__ import annotations
from typing import Any
import polars as pl
import numpy as np
import logging
import math
from app.core.config import settings

logger = logging.getLogger(__name__)

CORRELATION_STRONG_THRESHOLD: float = settings.CORRELATION_STRONG_THRESHOLD
SKEWNESS_THRESHOLD: float = settings.SKEWNESS_THRESHOLD

def compute_summary(df: pl.DataFrame, numeric_cols: list[str]) -> dict[str, dict[str, Any]]:
    """
    Compute comprehensive parametric and non-parametric summary statistics for numeric columns.
    
    Includes:
    - Central Tendency: Mean, Median, 5% Trimmed Mean
    - Dispersion: Standard Deviation, IQR (Q3 - Q1), MAD (Median Absolute Deviation), CV
    - Extremes & Quantiles: Min, Max, 25% (Q1), 75% (Q3)
    - Shape & Tail Behavior: Moment Skewness, Kurtosis, Bowley's Resistant Skewness
    """
    if not numeric_cols:
        return {}
    
    lazy_df = df.lazy()
    
    # Build aggregation expressions in a single Polars execution plan
    # Filter out sentinel values (-999, -9999, 9999, 99999, inf, -inf, nan)
    aggs = []
    for col in numeric_cols:
        c_float = pl.col(col).cast(pl.Float64, strict=False)
        clean_c = (
            pl.when(
                c_float.is_in([-999.0, -9999.0, 9999.0, 99999.0])
                | c_float.is_nan()
                | c_float.is_infinite()
            )
            .then(None)
            .otherwise(c_float)
        )
        aggs.extend([
            clean_c.mean().alias(f"{col}__mean"),
            clean_c.std().alias(f"{col}__std"),
            clean_c.min().alias(f"{col}__min"),
            clean_c.max().alias(f"{col}__max"),
            clean_c.median().alias(f"{col}__50%"),
            clean_c.quantile(0.25).alias(f"{col}__25%"),
            clean_c.quantile(0.75).alias(f"{col}__75%"),
            clean_c.skew().alias(f"{col}__skewness"),
            clean_c.kurtosis().alias(f"{col}__kurtosis")
        ])
        
    try:
        stats_row = lazy_df.select(aggs).collect().row(0, named=True)
        
        result = {}
        for col in numeric_cols:
            mean_raw = stats_row.get(f"{col}__mean")
            std_raw = stats_row.get(f"{col}__std")
            min_raw = stats_row.get(f"{col}__min")
            max_raw = stats_row.get(f"{col}__max")
            med_raw = stats_row.get(f"{col}__50%")
            q25_raw = stats_row.get(f"{col}__25%")
            q75_raw = stats_row.get(f"{col}__75%")
            skew_raw = stats_row.get(f"{col}__skewness")
            kurt_raw = stats_row.get(f"{col}__kurtosis")

            def _clean_val(v):
                if v is None:
                    return None
                try:
                    fv = float(v)
                    if math.isnan(fv) or math.isinf(fv):
                        return None
                    return fv
                except Exception:
                    return None

            mean_val = _clean_val(mean_raw) or 0.0
            std_val = _clean_val(std_raw) or 0.0
            min_val = _clean_val(min_raw)
            max_val = _clean_val(max_raw)
            median_val = _clean_val(med_raw) or 0.0
            q25 = _clean_val(q25_raw) or 0.0
            q75 = _clean_val(q75_raw) or 0.0
            skew_val = _clean_val(skew_raw) or 0.0
            kurt_val = _clean_val(kurt_raw) or 0.0
            
            # Non-Parametric & Robust Measures
            iqr = round(q75 - q25, 6)
            
            # Bowley's Resistant Skewness: (Q3 + Q1 - 2*Q2) / (Q3 - Q1)
            bowley_skew = 0.0
            if iqr > 1e-12:
                bowley_skew = round((q75 + q25 - 2.0 * median_val) / iqr, 4)
                
            # Coefficient of Variation: std / |mean|
            cv = 0.0
            if abs(mean_val) > 1e-9:
                cv = round(std_val / abs(mean_val), 4)
                
            # MAD (Median Absolute Deviation) & 5% Trimmed Mean
            mad_val = 0.0
            trimmed_mean = mean_val
            try:
                c_flt = pl.col(col).cast(pl.Float64, strict=False)
                clean_s = (
                    df.select(
                        pl.when(
                            c_flt.is_in([-999.0, -9999.0, 9999.0, 99999.0])
                            | c_flt.is_nan()
                            | c_flt.is_infinite()
                        )
                        .then(None)
                        .otherwise(c_flt)
                        .alias(col)
                    )
                    .to_series()
                    .drop_nulls()
                )
                if clean_s.len() > 0:
                    dev_series = (clean_s - median_val).abs()
                    mad_val = float(dev_series.median() or 0.0)
                    
                    # Exact 5% trimmed mean calculation
                    sorted_vals = clean_s.sort().to_numpy()
                    sorted_vals = sorted_vals[np.isfinite(sorted_vals) & (np.abs(sorted_vals) < 1e12)]
                    n = len(sorted_vals)
                    k = int(math.floor(n * 0.05))
                    with np.errstate(all="ignore"):
                        if k > 0 and n > 2 * k:
                            trimmed_mean = float(np.mean(sorted_vals[k:-k]))
                        elif n > 2:
                            trimmed_mean = float(np.mean(sorted_vals[1:-1]))
            except Exception as ex:
                logger.debug("Error computing robust stats for %s: %s", col, ex)
            
            result[col] = {
                "mean": round(mean_val, 4) if mean_raw is not None else None,
                "std": round(std_val, 4) if std_raw is not None else None,
                "min": round(min_val, 4) if min_val is not None else None,
                "max": round(max_val, 4) if max_val is not None else None,
                "50%": round(median_val, 4) if med_raw is not None else None,
                "median": round(median_val, 4) if med_raw is not None else None,
                "25%": round(q25, 4) if q25_raw is not None else None,
                "75%": round(q75, 4) if q75_raw is not None else None,
                "iqr": round(iqr, 4),
                "mad": round(mad_val, 4),
                "skewness": round(skew_val, 4) if skew_raw is not None else None,
                "kurtosis": round(kurt_val, 4) if kurt_raw is not None else None,
                "bowley_skewness": bowley_skew,
                "coefficient_of_variation": cv,
                "trimmed_mean_5pct": round(trimmed_mean, 4),
            }
        return result
        
    except Exception as e:
        logger.error(f"Lazy summary computation failed: {e}")
        return {}

def compute_correlation(df: pl.DataFrame, numeric_cols: list[str], strong_threshold: float = CORRELATION_STRONG_THRESHOLD):
    """
    Pairwise Correlation Engine with sentinel filtering, zero-variance protection,
    and Spearman rank-order correlation inference.
    """
    if len(numeric_cols) < 2:
        return {}, []

    try:
        # Pre-clean each column to float, filtering out sentinels and non-finite numbers
        cleaned_series: dict[str, np.ndarray] = {}
        for c in numeric_cols:
            c_flt = pl.col(c).cast(pl.Float64, strict=False)
            clean_s = (
                df.select(
                    pl.when(
                        c_flt.is_in([-999.0, -9999.0, 9999.0, 99999.0])
                        | c_flt.is_nan()
                        | c_flt.is_infinite()
                    )
                    .then(None)
                    .otherwise(c_flt)
                    .alias(c)
                )
                .to_series()
                .to_numpy()
            )
            cleaned_series[c] = clean_s

        corr_dict = {c: {} for c in numeric_cols}
        strong_pairs = []

        for i, col_a in enumerate(numeric_cols):
            corr_dict[col_a][col_a] = 1.0
            arr_a = cleaned_series[col_a]

            for j in range(i + 1, len(numeric_cols)):
                col_b = numeric_cols[j]
                arr_b = cleaned_series[col_b]

                # Pairwise mask where both a and b are valid, finite, and within realistic bounds
                mask = (
                    np.isfinite(arr_a)
                    & np.isfinite(arr_b)
                    & (~np.isnan(arr_a))
                    & (~np.isnan(arr_b))
                    & (np.abs(arr_a) < 1e12)
                    & (np.abs(arr_b) < 1e12)
                )

                val = 0.0
                spearman_val = 0.0
                robust_val = None
                if mask.sum() >= 4:
                    x = arr_a[mask]
                    y = arr_b[mask]
                    with np.errstate(all="ignore"):
                        std_x = float(np.std(x))
                        std_y = float(np.std(y))
                        if std_x > 1e-12 and std_y > 1e-12:
                            r_matrix = np.corrcoef(x, y)
                            v = float(r_matrix[0, 1])
                            val = 0.0 if np.isnan(v) else v
                            # Spearman via tie-averaged ranking
                            try:
                                from scipy.stats import rankdata
                                rx = rankdata(x, method="average")
                                ry = rankdata(y, method="average")
                                sp_matrix = np.corrcoef(rx, ry)
                                sv = float(sp_matrix[0, 1])
                                spearman_val = 0.0 if np.isnan(sv) else sv
                            except Exception:
                                spearman_val = val

                            # If monotonic rank correlation is strong/collinear while extreme unit/decimal typos
                            # distort raw Pearson, evaluate outlier-trimmed (3*IQR fenced) Pearson correlation.
                            if abs(spearman_val) >= 0.85 and abs(val) < 0.90 and len(x) >= 20:
                                try:
                                    qx1, qx3 = np.percentile(x, [25.0, 75.0])
                                    qy1, qy3 = np.percentile(y, [25.0, 75.0])
                                    iqrx = qx3 - qx1
                                    iqry = qy3 - qy1
                                    inlier = np.ones(len(x), dtype=bool)
                                    if iqrx > 0:
                                        inlier &= (x >= qx1 - 3.0 * iqrx) & (x <= qx3 + 3.0 * iqrx)
                                    if iqry > 0:
                                        inlier &= (y >= qy1 - 3.0 * iqry) & (y <= qy3 + 3.0 * iqry)
                                    if inlier.sum() >= max(10, int(0.80 * len(x))):
                                        xin, yin = x[inlier], y[inlier]
                                        if float(np.std(xin)) > 1e-12 and float(np.std(yin)) > 1e-12:
                                            rv = float(np.corrcoef(xin, yin)[0, 1])
                                            if not np.isnan(rv):
                                                robust_val = rv
                                except Exception:
                                    pass

                effective_val = (
                    robust_val
                    if (
                        robust_val is not None
                        and abs(robust_val) >= strong_threshold
                        and abs(robust_val) > abs(val) + 0.15
                    )
                    else val
                )

                corr_dict[col_a][col_b] = round(val, 4)
                corr_dict[col_b][col_a] = round(val, 4)

                # Always enforce |r_value| >= strong_threshold invariant on strong_pairs
                if abs(effective_val) >= strong_threshold:
                    is_collinear = abs(effective_val) >= 0.90 or abs(spearman_val) >= 0.90
                    dir_score = effective_val if abs(effective_val) >= abs(spearman_val) else spearman_val
                    pair_entry = {
                        "column_a": col_a,
                        "column_b": col_b,
                        "r_value": round(effective_val, 4),
                        "spearman_rho": round(spearman_val, 4),
                        "direction": "positive" if dir_score > 0 else "negative",
                        "strength": "very strong" if is_collinear else "strong",
                        "is_multicollinear": is_collinear,
                    }
                    if robust_val is not None:
                        pair_entry["pearson_raw"] = round(val, 4)
                    strong_pairs.append(pair_entry)

        return corr_dict, strong_pairs

    except Exception as e:
        logger.error(f"Vectorized correlation failed: {e}")
        return {}, []
