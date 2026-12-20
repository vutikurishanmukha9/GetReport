from __future__ import annotations

import datetime as _dt
import re
from typing import Any, FrozenSet, Sequence

import polars as pl

_DATE_NAME_HINT = re.compile(
    r"(?:^|_)(?:date|dt|time|timestamp|created|updated|modified|login|signup|joined|ordered|shipped|delivered|dob|birth|expired?|started|ended|closed|at)(?:$|_)",
    re.IGNORECASE,
)

_DEFAULT_PLACEHOLDERS: FrozenSet[str] = frozenset({
    "", "n/a", "na", "null", "none", "nan", "nat", "tbd", "unknown", "missing",
    "-", "--", "---", "?", "??", "-999", "-9999", "#n/a", "#null!", "#ref!",
    "#div/0!", "(blank)", "<null>", "nil", "undefined",
})

_ISO_TZ_DATETIME_FORMATS: tuple[str, ...] = (
    "%Y-%m-%dT%H:%M:%S%.fZ",
    "%Y-%m-%dT%H:%M:%SZ",
    "%Y-%m-%d %H:%M:%S%.fZ",
    "%Y-%m-%d %H:%M:%SZ",
    "%Y-%m-%dT%H:%M:%S%.f%z",
    "%Y-%m-%dT%H:%M:%S%z",
    "%Y-%m-%d %H:%M:%S%.f%z",
    "%Y-%m-%d %H:%M:%S%z",
)

_UNAMBIG_DATETIME_FORMATS: tuple[str, ...] = (
    "%Y-%m-%d %H:%M:%S%.f",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S%.f",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%dT%H:%M",
    "%Y/%m/%d %H:%M:%S%.f",
    "%Y/%m/%d %H:%M:%S",
    "%Y/%m/%d %H:%M",
    "%d-%b-%Y %H:%M:%S",
    "%d-%b-%Y %H:%M",
    "%b %d, %Y %H:%M:%S",
)

_DMY_DATETIME_FORMATS: tuple[str, ...] = (
    "%d/%m/%Y %H:%M:%S",
    "%d/%m/%Y %H:%M",
    "%d-%m-%Y %H:%M:%S",
    "%d-%m-%Y %H:%M",
    "%d.%m.%Y %H:%M:%S",
    "%d.%m.%Y %H:%M",
    "%d/%m/%y %H:%M:%S",
    "%d/%m/%y %H:%M",
    "%d-%m-%y %H:%M",
    "%d.%m.%y %H:%M",
)

_MDY_DATETIME_FORMATS: tuple[str, ...] = (
    "%m/%d/%Y %H:%M:%S",
    "%m/%d/%Y %H:%M",
    "%m-%d-%Y %H:%M:%S",
    "%m-%d-%Y %H:%M",
    "%m.%d.%Y %H:%M:%S",
    "%m.%d.%Y %H:%M",
    "%m/%d/%y %H:%M:%S",
    "%m/%d/%y %H:%M",
    "%m-%d-%y %H:%M",
    "%m.%d.%y %H:%M",
)

_UNAMBIG_DATE_FORMATS: tuple[str, ...] = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%Y.%m.%d",
)

_NAMED_MONTH_DATE_FORMATS: tuple[str, ...] = (
    "%d-%b-%Y",
    "%d-%b-%y",
    "%Y-%b-%d",
    "%b %d, %Y",
    "%b %d %Y",
    "%d %b %Y",
    "%d %b, %Y",
)

_MONTH_ABBR_RULES: tuple[tuple[str, str], ...] = (
    (r"(?i)\bJanuary\b", "Jan"),
    (r"(?i)\bFebruary\b", "Feb"),
    (r"(?i)\bMarch\b", "Mar"),
    (r"(?i)\bApril\b", "Apr"),
    (r"(?i)\bMay\b", "May"),
    (r"(?i)\bJune\b", "Jun"),
    (r"(?i)\bJuly\b", "Jul"),
    (r"(?i)\bAugust\b", "Aug"),
    (r"(?i)\bSept(?:ember)?\b", "Sep"),
    (r"(?i)\bOctober\b", "Oct"),
    (r"(?i)\bNovember\b", "Nov"),
    (r"(?i)\bDecember\b", "Dec"),
)

_DMY_DATE_FORMATS: tuple[str, ...] = (
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%d.%m.%Y",
    "%d/%m/%y",
    "%d-%m-%y",
    "%d.%m.%y",
)

_MDY_DATE_FORMATS: tuple[str, ...] = (
    "%m/%d/%Y",
    "%m-%d-%Y",
    "%m.%d.%Y",
    "%m/%d/%y",
    "%m-%d-%y",
    "%m.%d.%y",
)

# Public lists preserved for compatibility with auto_suggestion_engine exports
DATE_FORMATS: list[str] = [
    *_UNAMBIG_DATE_FORMATS,
    *_DMY_DATE_FORMATS[:3],
    *_MDY_DATE_FORMATS[:3],
    *_NAMED_MONTH_DATE_FORMATS,
    *_DMY_DATE_FORMATS[3:],
    *_MDY_DATE_FORMATS[3:],
]

DATETIME_FORMATS: list[str] = [
    *_ISO_TZ_DATETIME_FORMATS,
    *_UNAMBIG_DATETIME_FORMATS,
    *_DMY_DATETIME_FORMATS,
    *_MDY_DATETIME_FORMATS,
]

_CANONICAL_ISO_DATE_RE = r"^\d{4}-\d{2}-\d{2}$"
_CANONICAL_ISO_DT_RE = r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?$"
_SLASH_PARTS_RE = re.compile(r"^\s*(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2,4})(?:\s+\d{1,2}:\d{2}.*)?$")
_YEAR_MIN = 1800
_YEAR_MAX = 2200


def is_date_column_name(col_name: str) -> bool:
    return bool(col_name and _DATE_NAME_HINT.search(col_name))


def _norm_placeholders(placeholders: FrozenSet[str] | None) -> list[str]:
    merged = set(_DEFAULT_PLACEHOLDERS)
    if placeholders:
        merged.update(str(p).strip().lower() for p in placeholders)
    return sorted(merged)


def _clean_text_date_expr(col_expr: pl.Expr, placeholders: FrozenSet[str] | None = None) -> pl.Expr:
    """Trim whitespace, nullify placeholders, normalize multi-spaces and English ordinals."""
    ph_list = _norm_placeholders(placeholders)
    trimmed = col_expr.cast(pl.String, strict=False).str.strip_chars()
    masked = pl.when(trimmed.str.to_lowercase().is_in(ph_list) | (trimmed == "")).then(None).otherwise(trimmed)
    return (
        masked.str.replace_all(r"\s+", " ")
        .str.replace_all(r"(?i)\b(\d{1,2})(?:st|nd|rd|th)\b", "${1}")
    )


def _normalize_named_months_expr(norm_expr: pl.Expr) -> pl.Expr:
    """Fold full English month names to 3-letter %b abbreviations (avoids Rust %B length panics)."""
    out = norm_expr.str.to_titlecase()
    for pat, abbr in _MONTH_ABBR_RULES:
        out = out.str.replace_all(pat, abbr)
    return out


def _single_format_datetime_expr(norm_expr: pl.Expr, title_expr: pl.Expr, fmt: str) -> pl.Expr:
    """Parse one strftime format to timezone-naive Datetime('us'), guarding 2-digit vs 4-digit years."""
    src = title_expr if "%b" in fmt else norm_expr
    if "%y" in fmt:
        # Never allow 4-digit years (e.g. '2021-09-05') to match a 2-digit %y pattern
        src = pl.when(~src.str.contains(r"\b\d{4}\b")).then(src).otherwise(None)

    is_tz = "%z" in fmt or fmt.endswith("Z")
    is_dt = is_tz or ("%H" in fmt) or ("%I" in fmt)

    if is_tz:
        parsed = src.str.to_datetime(fmt, strict=False).dt.convert_time_zone("UTC").dt.replace_time_zone(None)
    elif is_dt:
        parsed = src.str.to_datetime(fmt, strict=False)
    else:
        parsed = src.str.to_date(fmt, strict=False).cast(pl.Datetime("us"))

    return pl.when(parsed.dt.year().is_between(_YEAR_MIN, _YEAR_MAX)).then(parsed).otherwise(None)


def _numeric_date_expressions(norm_expr: pl.Expr) -> list[pl.Expr]:
    """Expressions decoding Unix seconds, Unix milliseconds, and Excel serial numbers."""
    sec_num = pl.when(norm_expr.str.contains(r"^\d{9,10}(?:\.0+)?$")).then(
        norm_expr.cast(pl.Float64, strict=False)
    ).otherwise(None)
    sec_num = pl.when(sec_num.is_between(100_000_000.0, 4_102_444_800.0)).then(sec_num).otherwise(None)
    epoch_sec = pl.from_epoch((sec_num * 1_000_000.0).round(0).cast(pl.Int64), time_unit="us")

    ms_num = pl.when(norm_expr.str.contains(r"^\d{12,13}(?:\.0+)?$")).then(
        norm_expr.cast(pl.Float64, strict=False)
    ).otherwise(None)
    ms_num = pl.when(ms_num.is_between(100_000_000_000.0, 4_102_444_800_000.0)).then(ms_num).otherwise(None)
    epoch_ms = pl.from_epoch((ms_num * 1_000.0).round(0).cast(pl.Int64), time_unit="us")

    xl_num = pl.when(norm_expr.str.contains(r"^\d{5}(?:\.\d+)?$")).then(
        norm_expr.cast(pl.Float64, strict=False)
    ).otherwise(None)
    xl_num = pl.when(xl_num.is_between(15_000.0, 73_050.0)).then(xl_num).otherwise(None)
    excel_epoch = pl.lit(_dt.datetime(1899, 12, 30), dtype=pl.Datetime("us")) + pl.duration(
        microseconds=(xl_num * 86_400_000_000.0).round(0).cast(pl.Int64)
    )
    return [epoch_sec, epoch_ms, excel_epoch]


def infer_day_first(series: pl.Series) -> tuple[bool, bool]:
    """Infer whether D/M or M/D dominates slash/dash/dot dates. Returns (day_first, is_ambiguous)."""
    sample = series.drop_nulls().cast(pl.String, strict=False).head(5000).to_list()
    dmy_ev = 0
    mdy_ev = 0
    saw_numeric_pairs = False
    for raw in sample:
        if not raw:
            continue
        m = _SLASH_PARTS_RE.match(str(raw))
        if not m:
            continue
        a, b = int(m.group(1)), int(m.group(2))
        if 1 <= a <= 31 and 1 <= b <= 31:
            saw_numeric_pairs = True
        if a > 12 and 1 <= b <= 12:
            dmy_ev += 1
        elif 1 <= a <= 12 and b > 12:
            mdy_ev += 1
    day_first = mdy_ev <= dmy_ev
    ambiguous = saw_numeric_pairs and dmy_ev == 0 and mdy_ev == 0
    return day_first, ambiguous


def _ordered_formats(*, day_first: bool, extra_formats: Sequence[str | None] | None = None) -> list[str]:
    """Build deterministic format precedence list honoring column day/month preference."""
    base: list[str] = [
        *_ISO_TZ_DATETIME_FORMATS,
        *_UNAMBIG_DATETIME_FORMATS,
        *(
            [*_DMY_DATETIME_FORMATS, *_MDY_DATETIME_FORMATS]
            if day_first
            else [*_MDY_DATETIME_FORMATS, *_DMY_DATETIME_FORMATS]
        ),
        *_UNAMBIG_DATE_FORMATS,
        *_NAMED_MONTH_DATE_FORMATS,
        *(
            [*_DMY_DATE_FORMATS, *_MDY_DATE_FORMATS]
            if day_first
            else [*_MDY_DATE_FORMATS, *_DMY_DATE_FORMATS]
        ),
    ]
    if not extra_formats:
        return base
    extras = [f for f in extra_formats if f and f not in base]
    return [*extras, *base]


def parse_date_expr(
    col_expr: pl.Expr,
    *,
    kind: str | None = None,
    day_first: bool = True,
    allow_numeric_dates: bool = True,
    formats: Sequence[str | None] | None = None,
    placeholders: FrozenSet[str] | None = None,
) -> pl.Expr:
    """Polars expression converting mixed string/epoch/serial dates to Date or Datetime('us')."""
    norm = _clean_text_date_expr(col_expr, placeholders)
    title = _normalize_named_months_expr(norm)
    ordered_fmts = _ordered_formats(day_first=day_first, extra_formats=formats)

    exprs = [_single_format_datetime_expr(norm, title, fmt) for fmt in ordered_fmts]
    if allow_numeric_dates:
        exprs.extend(_numeric_date_expressions(norm))

    coalesced = pl.coalesce(exprs)
    if kind == "date":
        return coalesced.cast(pl.Date)
    return coalesced


def analyze_date_column(
    series: pl.Series,
    *,
    col_name: str = "",
    placeholders: FrozenSet[str] | None = None,
) -> dict[str, Any]:
    """Inspect a series to decide if it is a date column, whether it needs cleaning, and target kind."""
    n_total = series.len()
    if n_total == 0:
        return {"is_date_column": False, "needs_standardization": False}

    dtype = series.dtype
    if dtype in (pl.Date, pl.Datetime):
        return {
            "is_date_column": True,
            "needs_standardization": False,
            "kind": "date" if dtype == pl.Date else "datetime",
            "day_first": True,
            "ambiguous_dm": False,
            "allow_numeric_dates": False,
            "has_placeholders": False,
            "parse_ratio": 1.0,
        }

    if dtype not in (pl.Utf8, pl.String, pl.Object):
        return {"is_date_column": False, "needs_standardization": False}

    sample_raw = series.drop_nulls().cast(pl.String, strict=False).head(3000)
    if sample_raw.len() < 3:
        return {"is_date_column": False, "needs_standardization": False}

    norm_s = pl.DataFrame({"raw": sample_raw}).select(
        _clean_text_date_expr(pl.col("raw"), placeholders).alias("norm")
    )["norm"]
    non_masked = norm_s.drop_nulls()
    has_placeholders = non_masked.len() < sample_raw.len()
    n_vals = non_masked.len()
    if n_vals < 3:
        return {"is_date_column": False, "needs_standardization": False}

    # Sub-millisecond pre-screen: non-date prose/category columns almost never contain digits.
    head_s = non_masked.head(200)
    if float(head_s.str.contains(r"\d").mean() or 0.0) < 0.50:
        return {"is_date_column": False, "needs_standardization": False}

    name_hint = is_date_column_name(col_name)
    day_first, ambiguous_dm = infer_day_first(non_masked)
    df_eval = pl.DataFrame({"norm": non_masked}).with_columns(
        _normalize_named_months_expr(pl.col("norm")).alias("title")
    )

    # Fast check: evaluate text date/datetime formats first (no bare epoch/serial matching yet).
    ordered_fmts = _ordered_formats(day_first=day_first)
    text_exprs = [
        _single_format_datetime_expr(pl.col("norm"), pl.col("title"), fmt).alias(f"f{i}")
        for i, fmt in enumerate(ordered_fmts)
    ]
    parsed_text_df = df_eval.select(text_exprs)

    matched_fmts: list[str] = []
    seen_mask = pl.Series([False] * n_vals)
    has_dt_format = False
    for i, fmt in enumerate(ordered_fmts):
        col_parsed = parsed_text_df[f"f{i}"]
        is_hit = col_parsed.is_not_null()
        new_hits = is_hit & ~seen_mask
        hit_cnt = int(new_hits.sum() or 0)
        if hit_cnt > 0:
            matched_fmts.append(fmt)
            seen_mask = seen_mask | is_hit
            if "%H" in fmt or "%I" in fmt or "%z" in fmt or fmt.endswith("Z"):
                has_dt_format = True

    text_hits = int(seen_mask.sum() or 0)
    # Allow numeric epochs/serials when the column already contains explicit date strings OR has a temporal name.
    allow_numeric_dates = name_hint or (text_hits > 0)

    numeric_hits = 0
    has_epoch = False
    has_frac_xl = False
    parsed_all = seen_mask
    if allow_numeric_dates:
        ep_s, ep_ms, ep_xl = _numeric_date_expressions(pl.col("norm"))
        num_df = df_eval.select(
            ep_s.alias("sec"),
            ep_ms.alias("ms"),
            ep_xl.alias("xl"),
        )
        sec_hit = num_df["sec"].is_not_null() & ~parsed_all
        ms_hit = num_df["ms"].is_not_null() & ~parsed_all & ~sec_hit
        xl_hit = num_df["xl"].is_not_null() & ~parsed_all & ~sec_hit & ~ms_hit
        has_epoch = bool((sec_hit | ms_hit).any())
        if bool(xl_hit.any()):
            xl_nonnull = num_df["xl"].filter(xl_hit)
            has_frac_xl = bool((xl_nonnull != xl_nonnull.dt.truncate("1d")).any())
        new_num = sec_hit | ms_hit | xl_hit
        numeric_hits = int(new_num.sum() or 0)
        parsed_all = parsed_all | new_num

    total_hits = int(parsed_all.sum() or 0)
    parse_ratio = total_hits / n_vals if n_vals > 0 else 0.0

    # Safety: never auto-convert pure small numeric IDs/scores if zero text dates parsed and name isn't date-like.
    min_ratio = 0.65 if name_hint else 0.80
    if parse_ratio < min_ratio or total_hits < 3:
        return {
            "is_date_column": False,
            "needs_standardization": False,
            "parse_ratio": round(parse_ratio, 4),
        }
    if text_hits == 0 and not name_hint:
        return {
            "is_date_column": False,
            "needs_standardization": False,
            "parse_ratio": round(parse_ratio, 4),
        }

    # Note: reject if only 5-digit numbers matched without any text date formats (e.g. 'postal_created' or 'order_num' edge)
    if text_hits == 0 and not has_epoch:
        return {
            "is_date_column": False,
            "needs_standardization": False,
            "parse_ratio": round(parse_ratio, 4),
        }

    target_kind = "datetime" if (has_dt_format or has_epoch or has_frac_xl) else "date"
    canonical_rx = _CANONICAL_ISO_DT_RE if target_kind == "datetime" else _CANONICAL_ISO_DATE_RE
    parsed_strings = non_masked.filter(parsed_all)
    all_canonical = bool(parsed_strings.str.contains(canonical_rx).all()) if parsed_strings.len() > 0 else False
    needs_standardization = (
        (not all_canonical)
        or len(matched_fmts) > 1
        or numeric_hits > 0
        or has_placeholders
    )

    return {
        "is_date_column": True,
        "needs_standardization": needs_standardization,
        "kind": target_kind,
        "day_first": day_first,
        "ambiguous_dm": ambiguous_dm,
        "allow_numeric_dates": allow_numeric_dates,
        "has_placeholders": has_placeholders,
        "matched_formats": matched_fmts,
        "has_numeric_dates": numeric_hits > 0,
        "parse_ratio": round(parse_ratio, 4),
        "parsed_sample_count": total_hits,
    }


def is_date_column_like(
    series: pl.Series,
    *,
    col_name: str = "",
    placeholders: FrozenSet[str] | None = None,
) -> bool:
    """Lightweight predicate returning True when a text series represents date/datetime values."""
    return bool(analyze_date_column(series, col_name=col_name, placeholders=placeholders).get("is_date_column"))


def canonical_date_text_mask(series: pl.Series, kind: str) -> pl.Series:
    """Identify source text already in a canonical representation for the target kind."""
    pattern = _CANONICAL_ISO_DT_RE if kind == "datetime" else _CANONICAL_ISO_DATE_RE
    return series.cast(pl.String).str.contains(pattern).fill_null(False)


def format_date_text(parsed: pl.Series) -> pl.Series:
    """Render parsed dates for a column that must keep its source text dtype."""
    pattern = "%Y-%m-%d" if parsed.dtype == pl.Date else "%Y-%m-%d %H:%M:%S%.f"
    return parsed.dt.to_string(pattern)


def parse_date_series(
    series: pl.Series,
    *,
    col_name: str = "",
    kind: str | None = None,
    day_first: bool | None = None,
    allow_numeric_dates: bool = True,
    formats: Sequence[str | None] | None = None,
    placeholders: FrozenSet[str] | None = None,
) -> tuple[pl.Series, dict[str, Any]]:
    """Convert a Series (text, Date, Datetime, or integer/float epoch/serial) to clean Date/Datetime."""
    col = col_name or series.name or "value"
    dtype = series.dtype

    if dtype == pl.Date:
        if kind == "datetime":
            return series.cast(pl.Datetime("us")).alias(col), {"kind": "datetime", "day_first": True, "ambiguous_dm": False}
        return series.alias(col), {"kind": "date", "day_first": True, "ambiguous_dm": False}
    if isinstance(dtype, pl.Datetime):
        s_out = series.dt.replace_time_zone(None) if dtype.time_zone else series
        if kind == "date":
            return s_out.cast(pl.Date).alias(col), {"kind": "date", "day_first": True, "ambiguous_dm": False}
        return s_out.cast(pl.Datetime("us")).alias(col), {"kind": "datetime", "day_first": True, "ambiguous_dm": False}

    # Support explicit parse_date on numeric epoch/Excel serial columns cleanly
    if dtype.is_numeric():
        str_series = series.cast(pl.Int64 if dtype.is_integer() else pl.Float64, strict=False).cast(pl.String).alias(col)
        work_df = pl.DataFrame({col: str_series})
        resolved_kind = kind or "datetime"
        out = work_df.select(
            parse_date_expr(
                pl.col(col),
                kind=resolved_kind,
                day_first=True,
                allow_numeric_dates=True,
                formats=formats,
                placeholders=placeholders,
            ).alias(col)
        )[col]
        return out, {"kind": resolved_kind, "day_first": True, "ambiguous_dm": False}

    info = analyze_date_column(series, col_name=col, placeholders=placeholders)
    resolved_day_first = info.get("day_first", True) if day_first is None else day_first
    if kind in ("date", "datetime"):
        # Upgrade "date" -> "datetime" only when data actually carries time/epoch components unless user explicitly forced "date"
        resolved_kind = kind
    else:
        resolved_kind = info.get("kind") or "date"

    expr = parse_date_expr(
        pl.col(col),
        kind=resolved_kind,
        day_first=resolved_day_first,
        allow_numeric_dates=allow_numeric_dates,
        formats=formats,
        placeholders=placeholders,
    )
    out = pl.DataFrame({col: series}).select(expr.alias(col))[col]
    return out, {
        "kind": resolved_kind,
        "day_first": resolved_day_first,
        "ambiguous_dm": bool(info.get("ambiguous_dm", False)),
        "matched_formats": info.get("matched_formats", []),
    }
