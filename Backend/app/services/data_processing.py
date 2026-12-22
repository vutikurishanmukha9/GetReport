from __future__ import annotations
import logging
import math
import os
import re
import time
from dataclasses import dataclass, field, replace
from typing import Any
from io import BytesIO
import polars as pl
import numpy as np
import zipfile
from fastapi import UploadFile, HTTPException
from app.core.config import settings
from app.services.transformation_dag import TransformationDAG, create_dag
from app.services.row_comparison import RowComparison
from app.services.date_cleaning import (
    analyze_date_column,
    format_date_text,
    is_date_column_like,
    is_date_column_name,
    parse_date_series,
)
from app.services.row_intelligence import (
    RowTriageConfig,
    RowTriageResult,
    _is_id_column,
    _is_sensitive_column,
    _parse_numeric_text,
    sparse_row_mask,
    triage_rows,
)

# ─── Logger ──────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)

# ─── Constants ───────────────────────────────────────────────────────────────
ALLOWED_EXTENSIONS: set[str]  = {".csv", ".xls", ".xlsx", ".parquet", ".json", ".jsonl", ".ndjson", ".tsv", ".feather", ".arrow", ".gz"}
MAX_FILE_SIZE_BYTES: int      = 50 * 1024 * 1024          # 50 MB hard cap (Upload only)
PREVIEW_ROW_COUNT: int        = 10

# ─── Custom Exceptions ───────────────────────────────────────────────────────
class UnsupportedFileTypeError(Exception):
    pass

class FileTooLargeError(Exception):
    pass

class EmptyFileError(Exception):
    pass

class ParseError(Exception):
    pass

class InvalidDataFrameError(TypeError):
    pass

# ─── Cleaning Report ─────────────────────────────────────────────────────────
@dataclass
class CleaningReport:
    """
    Tracks changes made by the Polars cleaning pipeline.
    """
    empty_rows_dropped:       int                              = 0
    empty_columns_dropped:    int                              = 0
    duplicate_rows_removed:   int                              = 0
    non_data_rows_dropped:    int                              = 0
    columns_renamed:          dict[str, str]                   = field(default_factory=dict)
    type_conversions:         list[dict[str, str]]             = field(default_factory=list)
    numeric_nans_filled:      int                              = 0
    categorical_nans_filled:  int                              = 0
    phone_numbers_cleaned:    int                              = 0
    total_changes:            int                              = 0
    timing_ms:                float                            = 0.0
    row_triage:               dict[str, Any]                   = field(default_factory=dict)
    remediation_audit:        dict[str, Any]                   = field(default_factory=dict)
    before_after:             list[dict[str, Any]]             = field(default_factory=list)

    def finalize(self) -> None:
        self.total_changes = (
            self.empty_rows_dropped
            + self.empty_columns_dropped
            + self.duplicate_rows_removed
            + self.non_data_rows_dropped
            + len(self.columns_renamed)
            + len(self.type_conversions)
            + self.numeric_nans_filled
            + self.categorical_nans_filled
            + self.phone_numbers_cleaned
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "empty_rows_dropped":       self.empty_rows_dropped,
            "empty_columns_dropped":    self.empty_columns_dropped,
            "duplicate_rows_removed":   self.duplicate_rows_removed,
            "non_data_rows_dropped":    self.non_data_rows_dropped,
            "columns_renamed":          self.columns_renamed,
            "type_conversions":         self.type_conversions,
            "numeric_nans_filled":      self.numeric_nans_filled,
            "categorical_nans_filled":  self.categorical_nans_filled,
            "phone_numbers_cleaned":    self.phone_numbers_cleaned,
            "total_changes":            self.total_changes,
            "timing_ms":                round(self.timing_ms, 2),
            "row_triage":               self.row_triage,
            "remediation_audit":        self.remediation_audit,
            "before_after":             self.before_after,
        }

# ─── Utility: Snake Case Conversion ──────────────────────────────────────────
def _to_snake_case(name: str) -> str:
    name = name.strip()
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    name = re.sub(r"[^a-zA-Z0-9_]", "_", name)
    name = re.sub(r"_+", "_", name)
    name = name.strip("_").lower()
    return name


def _build_unique_snake_columns(columns: list[str]) -> dict[str, str]:
    """Map raw column headers to unique, non-empty snake_case names."""
    seen: set[str] = set()
    mapping: dict[str, str] = {}
    for idx, col in enumerate(columns):
        raw_str = "" if col is None else str(col)
        clean_name = _to_snake_case(raw_str) if raw_str.strip() else ""
        if not clean_name:
            clean_name = f"column_{idx + 1}"
        base_name = clean_name
        counter = 1
        while clean_name in seen:
            clean_name = f"{base_name}_{counter}"
            counter += 1
        seen.add(clean_name)
        mapping[col] = clean_name
    return mapping

# ─── File Validation ─────────────────────────────────────────────────────────
def _validate_upload(file: UploadFile, content_length: int) -> str:
    # Logic preserved for API validation
    if not file.filename or file.filename.strip() == "":
        raise HTTPException(status_code=400, detail="No filename provided.")
    
    dot_index = file.filename.rfind(".")
    extension = file.filename[dot_index:].lower() if dot_index != -1 else ""

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported format '{extension}'")
        
    # Note: With streaming, we might relax strict memory checks here
    # but for now we keep the 50MB check if content-length is provided.
    if content_length > MAX_FILE_SIZE_BYTES:
        size_mb = content_length / (1024 * 1024)
        raise HTTPException(400, f"File too large ({size_mb:.1f} MB). Limit: 50MB")

    return extension

def _validate_zip_bomb(file_path: str, max_uncompressed_size_mb: int | None = None, max_ratio: float = 100.0) -> None:
    """
    Validate that a zip file (like .xlsx) is not a zip bomb.
    Checks compression ratio and total uncompressed size.
    """
    if max_uncompressed_size_mb is None:
        max_uncompressed_size_mb = settings.MAX_EXCEL_DECOMPRESSED_SIZE_MB
        
    if not zipfile.is_zipfile(file_path):
        return
        
    total_uncompressed_size = 0
    total_compressed_size = 0
    
    try:
        with zipfile.ZipFile(file_path, 'r') as zf:
            infolist = zf.infolist()
            # Check for extreme number of files
            if len(infolist) > 5000:
                raise ParseError("Too many files in archive (potential zip bomb).")
                
            for info in infolist:
                # Prevent directory traversal attacks inside zip extraction
                if "../" in info.filename or info.filename.startswith("/"):
                    raise ParseError("Malicious filename detected in archive.")
                
                total_uncompressed_size += info.file_size
                total_compressed_size += info.compress_size
                    
        # Check total uncompressed size limits
        max_size_bytes = max_uncompressed_size_mb * 1024 * 1024
        if total_uncompressed_size > max_size_bytes:
            raise ParseError(f"Decompressed size ({total_uncompressed_size / (1024*1024):.1f}MB) exceeds safe limit of {max_uncompressed_size_mb}MB.")
            
        # Check compression ratio
        if total_compressed_size > 0:
            ratio = total_uncompressed_size / total_compressed_size
            if ratio > max_ratio and total_uncompressed_size > 10 * 1024 * 1024: # Only enforce ratio if size is > 10MB
                raise ParseError(f"High compression ratio ({ratio:.1f}x) detected (potential zip bomb).")
                
    except zipfile.BadZipFile:
        pass
    except Exception as e:
        if isinstance(e, ParseError):
            raise
        raise ParseError(f"Error checking zip archive safety: {str(e)}")

def _validate_gzip_bomb(file_path: str, max_uncompressed_size_mb: int | None = None, max_ratio: float = 100.0) -> None:
    """
    Validate that a .gz file is not a decompression bomb.
    Streams through the compressed file measuring decompressed byte counts
    against settings.MAX_EXCEL_DECOMPRESSED_SIZE_MB.
    """
    import gzip
    if max_uncompressed_size_mb is None:
        max_uncompressed_size_mb = settings.MAX_EXCEL_DECOMPRESSED_SIZE_MB

    max_bytes = max_uncompressed_size_mb * 1024 * 1024
    total_uncompressed = 0
    compressed_size = os.path.getsize(file_path) if os.path.exists(file_path) else 0

    try:
        with gzip.open(file_path, "rb") as gz:
            while chunk := gz.read(64 * 1024):
                total_uncompressed += len(chunk)
                if total_uncompressed > max_bytes:
                    raise ParseError(
                        f"Decompressed gzip size ({total_uncompressed / (1024*1024):.1f}MB) "
                        f"exceeds safe limit of {max_uncompressed_size_mb}MB."
                    )
        if compressed_size > 0:
            ratio = total_uncompressed / compressed_size
            if ratio > max_ratio and total_uncompressed > 10 * 1024 * 1024:
                raise ParseError(f"High compression ratio ({ratio:.1f}x) detected in gzip archive (potential bomb).")
    except gzip.BadGzipFile:
        pass
    except Exception as e:
        if isinstance(e, ParseError):
            raise
        raise ParseError(f"Error checking gzip safety: {str(e)}")

# Extended Null Values List for Polars CSV parsing and post-processing
EXTENDED_NULL_VALUES: list[str] = [
    "nan", "NaN", "NAN", "N/A", "n/a", "null", "NULL", "None", "none",
    "#N/A", "#REF!", "#VALUE!", "#DIV/0!", "-", "--", "---", "?", "??", "", "  ", "nil",
    "missing", "NA", "N.A.", "<NA>", "<na>", "undefined", "null_value",
    "-999", "-9999", "-999.0", "-9999.0", "<null>", "#null!", "#NULL!",
    "(blank)", "blank", "TBD", "tbd", "unknown", "UNKNOWN", "void", "empty", "n/d", "nd", "nat", "NaT"
]
_LOWER_NULL_SET: set[str] = {v.lower() for v in EXTENDED_NULL_VALUES}
_CURRENCY_CLEAN_REGEX: str = r"[\$,€,£,₹,¥,\s]"
_PAREN_NEG_REGEX: str = r"^\((.*)\)$"
_PHONE_NAME_PATTERN: re.Pattern = re.compile(
    r"(?:^|_)(?:phone|mobile|cell|tel|telephone|contact|fax|call|sms|whatsapp)(?:$|_|no|num|number|numbers)",
    re.IGNORECASE,
)
_IDENTIFIER_OR_TEXT_ONLY_PATTERN: re.Pattern = re.compile(
    r"(?:^|_)(?:id|uuid|guid|zip|zipcode|zip_code|postal|postal_code|postcode|pin|pincode|ssn|social_security|card|credit_card|creditcard|cc_num|pan|account|acct|iban|routing|swift|api_key|apikey|key|token|hash|secret|password|ip|ip_address|mac|mac_address)(?:$|_)",
    re.IGNORECASE,
)
_FINANCIAL_METRIC_PATTERN: re.Pattern = re.compile(
    r"(?:^|_)(?:balance|revenue|profit|loss|price|cost|sales|income|salary|expense|budget|margin|qty|quantity|amount|total|sum|count|score|weight|height|age|rate|fee|tax|discount|val|value)(?:$|_)",
    re.IGNORECASE,
)
_LEADING_DASH_REGEX: str = r"^[\s\-\u2010\u2011\u2012\u2013\u2014\u2212]+"


def _is_phone_column(col_name: str, series: pl.Series) -> bool:
    """
    Determine if a column represents a phone or mobile number using
    column naming semantics and content pattern sampling.
    """
    clean_col = col_name.strip()
    # 1. Negative exclusion for financial/numeric metrics and temporal columns
    if _FINANCIAL_METRIC_PATTERN.search(clean_col):
        return False

    # 2. Positive name match
    if _PHONE_NAME_PATTERN.search(clean_col):
        return True

    if is_date_column_name(clean_col):
        return False

    # 3. Content-based heuristic for string columns
    if series.dtype in (pl.Utf8, pl.Object, pl.String):
        sample = series.drop_nulls().head(40)
        if sample.len() >= 3:
            if is_date_column_like(sample, col_name=clean_col):
                return False
            phone_fmt = re.compile(r"^[\s\-\u2010-\u2015\u2212]*\+?[\d\s\-\(\)\.]{7,25}$")
            iso_date_re = re.compile(r"^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}(?:[T\s].*)?$")
            matches = 0
            for val in sample:
                s = str(val).strip()
                if iso_date_re.match(s):
                    continue
                digit_count = sum(1 for c in s if c.isdigit())
                if 7 <= digit_count <= 15 and phone_fmt.match(s):
                    matches += 1
            if (matches / sample.len()) >= 0.7:
                return True

    return False


def _detect_csv_parameters(file_path: str) -> tuple[str, str, int]:
    """
    Auto-detect encoding, separator, and header row offset for messy CSV files.
    Optimized buffer sampling.
    """
    encodings = ["utf-8-sig", "utf-8", "cp1252", "iso-8859-1", "latin-1"]
    try:
        with open(file_path, "rb") as bf:
            bom = bf.read(4)
        if bom.startswith((b"\xff\xfe", b"\xfe\xff")):
            encodings = ["utf-16", *encodings]
    except Exception:
        pass

    best_encoding = "utf-8"
    sample_text = ""

    # 1. Detect Encoding using strict decoding first so non-UTF8 encodings are probed accurately
    for enc in encodings:
        try:
            with open(file_path, "r", encoding=enc, errors="strict") as f:
                sample_text = "".join([f.readline() for _ in range(30)])
                best_encoding = enc
                break
        except Exception:
            continue

    if not sample_text:
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                sample_text = "".join([f.readline() for _ in range(30)])
        except Exception:
            sample_text = ""

    if not sample_text:
        return "utf-8", ",", 0

    lines = [line.strip() for line in sample_text.splitlines() if line.strip()]
    if not lines:
        return best_encoding, ",", 0

    # 2. Detect Separator
    possible_separators = [",", ";", "\t", "|", ":"]
    sep_counts: dict[str, tuple[int, int]] = {}
    for sep in possible_separators:
        counts = [line.count(sep) for line in lines[:10]]
        if counts and max(counts) > 0:
            mode_count = max(set(counts), key=counts.count)
            sep_counts[sep] = (mode_count, counts.count(mode_count))
            
    best_sep = ","
    if sep_counts:
        best_sep = max(sep_counts.keys(), key=lambda s: (sep_counts[s][0], sep_counts[s][1]))

    # 3. Detect Skip Rows (Header Offset for Metadata text rows)
    skip_rows = 0
    if len(lines) > 2 and best_sep:
        counts = [line.count(best_sep) for line in lines]
        max_sep_in_file = max(counts) if counts else 0
        for idx, cnt in enumerate(counts[:10]):
            if max_sep_in_file > 2 and cnt < (max_sep_in_file * 0.5):
                skip_rows = idx + 1
            else:
                break

    return best_encoding, best_sep, skip_rows


def _sanitize_and_coerce_df(df: pl.DataFrame) -> pl.DataFrame:
    """
    Sanitize dataframe columns:
    1. Replace string null variants with true Null.
    2. Coerce string columns with currency/symbols/percentages into numeric floats.
    3. Ensure clean, unique snake_case column names.
    4. Replace infinity / -infinity float values with Null.
    5. Clean leading '-' symbols from phone/mobile columns and keep as string identifiers.
    """
    if df.width == 0:
        return df

    # Step A: Unique snake_case column names
    df = df.rename(_build_unique_snake_columns(df.columns))

    if df.height == 0:
        return df

    # Step B: Column-level cleaning & vectorized auto coercion
    exprs = []
    null_list = list(_LOWER_NULL_SET)
    for col_name in df.columns:
        col_expr = pl.col(col_name)
        series = df[col_name]
        dtype = series.dtype
        is_phone = _is_phone_column(col_name, series)

        # Phone/Mobile Column Sanitization: Strip leading '-' and convert to clean string
        if is_phone:
            if dtype in (pl.Utf8, pl.Object, pl.String):
                trimmed = col_expr.str.strip_chars()
                null_handled = (
                    pl.when(trimmed.str.to_lowercase().is_in(null_list) | (trimmed == ""))
                    .then(None)
                    .otherwise(trimmed)
                )
                cleaned_phone = null_handled.str.replace(_LEADING_DASH_REGEX, "")
                cleaned_phone = (
                    pl.when((cleaned_phone == "") | cleaned_phone.is_null())
                    .then(None)
                    .otherwise(cleaned_phone)
                )
                exprs.append(cleaned_phone.alias(col_name))
            elif dtype in (pl.Int64, pl.Int32, pl.Int16, pl.Int8, pl.UInt64, pl.UInt32, pl.UInt16, pl.UInt8):
                cleaned_phone = (
                    pl.when(col_expr.is_null())
                    .then(None)
                    .otherwise(col_expr.abs().cast(pl.Utf8))
                )
                exprs.append(cleaned_phone.alias(col_name))
            elif dtype in (pl.Float64, pl.Float32):
                cleaned_phone = (
                    pl.when(col_expr.is_null() | col_expr.is_nan() | col_expr.is_infinite())
                    .then(None)
                    .otherwise(col_expr.abs().cast(pl.Int64, strict=False).cast(pl.Utf8))
                )
                exprs.append(cleaned_phone.alias(col_name))
            else:
                exprs.append(col_expr)
            continue

        # Identifier or Postal Code Column Protection: Never coerce to float, preserve as clean string
        if _is_id_column(col_name) or _is_sensitive_column(col_name) or _IDENTIFIER_OR_TEXT_ONLY_PATTERN.search(col_name):
            # Literal region codes ("NA"), padded keys, and sentinel-looking IDs
            # are meaningful. Preserve text exactly and do not round numeric keys.
            exprs.append(col_expr.cast(pl.String).alias(col_name) if dtype.is_numeric() else col_expr)
            continue

        if dtype in (pl.Utf8, pl.Object, pl.String):
            trimmed = col_expr.str.strip_chars()
            null_handled = (
                pl.when(trimmed.str.to_lowercase().is_in(null_list) | (trimmed == ""))
                .then(None)
                .otherwise(trimmed)
            )

            # Fast sampling: Check if string column is actually numeric (currency $, €, £, %, commas)
            sample = df[col_name].drop_nulls().head(100)
            if sample.len() > 0:
                clean_sample = (
                    sample.str.strip_chars()
                    .str.replace_all(_CURRENCY_CLEAN_REGEX, "")
                    .str.replace_all(r"%", "")
                    .str.replace_all(_PAREN_NEG_REGEX, r"-\1")
                )
                numeric_parsed = clean_sample.cast(pl.Float64, strict=False)
                valid_num_count = numeric_parsed.drop_nulls().len()

                if valid_num_count / float(sample.len()) >= 0.7:
                    coerced = (
                        null_handled
                        .str.replace_all(_CURRENCY_CLEAN_REGEX, "")
                        .str.replace_all(r"%", "")
                        .str.replace_all(_PAREN_NEG_REGEX, r"-\1")
                        .cast(pl.Float64, strict=False)
                    )
                    # A majority is enough to suspect a type, not enough to erase
                    # minority records that failed parsing (including embedded headers).
                    if not df.select((null_handled.is_not_null() & coerced.is_null()).any()).item():
                        exprs.append(coerced.alias(col_name))
                        continue

            exprs.append(null_handled.alias(col_name))

        elif dtype in (pl.Int64, pl.Int32, pl.Int16, pl.Int8, pl.UInt64, pl.UInt32, pl.UInt16, pl.UInt8):
            clean_int = (
                pl.when(col_expr.is_in([-999, -9999]))
                .then(None)
                .otherwise(col_expr)
            )
            exprs.append(clean_int.alias(col_name))

        elif dtype in (pl.Float64, pl.Float32):
            clean_float = (
                pl.when(col_expr.is_infinite() | col_expr.is_nan() | col_expr.is_in([-999.0, -9999.0]))
                .then(None)
                .otherwise(col_expr)
            )
            exprs.append(clean_float.alias(col_name))
        else:
            exprs.append(col_expr)

    df = df.with_columns(exprs)

    # Filter out rows where all cells are null (all-null-token rows + blank rows)
    if df.height > 0 and df.width > 1:
        not_all_null_mask = pl.any_horizontal([pl.col(c).is_not_null() for c in df.columns])
        df = df.filter(not_all_null_mask)

    return df



def _streaming_collect(lf: pl.LazyFrame) -> pl.DataFrame:
    """
    Collect a LazyFrame using Polars native Rust streaming engine.
    Processes data in chunks to cap peak memory at <64MB regardless of file size.
    Gracefully falls back to standard collect if streaming engine is unsupported.
    """
    try:
        return lf.collect(engine="streaming")
    except (TypeError, ValueError):
        try:
            return lf.collect(streaming=True)
        except Exception:
            return lf.collect()


# ─── File Loader (Polars) ────────────────────────────────────────────────────
def _scan_delimited(file_path: str, *, headers_only: bool = False) -> pl.LazyFrame:
    if file_path.lower().endswith(".gz"):
        encoding, sep, skip_rows = "utf8", "\t" if file_path.lower().endswith(".tsv.gz") else ",", 0
    else:
        encoding, sep, skip_rows = _detect_csv_parameters(file_path)
        if file_path.lower().endswith(".tsv"):
            sep = "\t"
    options = dict(separator=sep, skip_rows=skip_rows, truncate_ragged_lines=True,
                   encoding="utf8-lossy" if encoding and encoding.lower() in ("latin-1", "cp1252", "iso-8859-1") else "utf8")
    header_scan = pl.scan_csv(file_path, infer_schema=False, **options)
    if headers_only:
        return header_scan
    headers = header_scan.collect_schema().names()
    protected = {}
    for name in headers:
        normalized = _to_snake_case(name)
        if _is_id_column(normalized) or _is_sensitive_column(normalized) or _IDENTIFIER_OR_TEXT_ONLY_PATTERN.search(normalized):
            protected[name] = pl.String
    return pl.scan_csv(file_path, schema_overrides=protected, infer_schema_length=None, **options)


def _read_excel_dataframe(file_path: str) -> pl.DataFrame:
    """
    Read an Excel workbook via Polars' default calamine engine (`fastexcel`),
    falling back to `openpyxl` (or `pandas`) when `fastexcel` is unavailable.
    """
    try:
        return pl.read_excel(file_path)
    except (ModuleNotFoundError, ImportError) as exc:
        logger.warning("Default Excel engine unavailable (%s); trying fallback reader.", exc)
        if file_path.lower().endswith(".xlsx"):
            try:
                return pl.read_excel(file_path, engine="openpyxl")
            except (ModuleNotFoundError, ImportError):
                pass
        try:
            import pandas as pd

            pdf = pd.read_excel(file_path)
            try:
                return pl.from_pandas(pdf)
            except Exception:
                # Coerce mixed-type object columns to strings so Polars conversion succeeds
                for col in pdf.select_dtypes(include=["object"]).columns:
                    pdf[col] = pdf[col].where(pdf[col].isna(), pdf[col].astype(str))
                return pl.from_pandas(pdf)
        except (ModuleNotFoundError, ImportError) as fallback_exc:
            raise ImportError(
                f"Missing Excel parser dependency ({fallback_exc}). "
                "Install 'fastexcel' or run inside Backend/venv."
            ) from exc


def read_dataset_headers(file_path: str) -> list[str]:
    """Read original column names using the same format conventions as ingestion."""
    lower_path = file_path.lower()
    if lower_path.endswith((".csv", ".tsv", ".gz")):
        if lower_path.endswith(".gz"):
            _validate_gzip_bomb(file_path)
        return _scan_delimited(file_path, headers_only=True).collect_schema().names()
    if lower_path.endswith(".parquet"):
        return list(pl.read_parquet_schema(file_path))
    if lower_path.endswith((".arrow", ".feather")):
        return list(pl.read_ipc_schema(file_path))
    if lower_path.endswith((".jsonl", ".ndjson")):
        return pl.scan_ndjson(file_path).collect_schema().names()
    if lower_path.endswith((".xls", ".xlsx")):
        _validate_zip_bomb(file_path)
        return _read_excel_dataframe(file_path).columns
    if lower_path.endswith(".json"):
        return pl.read_json(file_path).columns
    raise UnsupportedFileTypeError("Unsupported format for header inspection.")


def load_dataframe(file_path: str, *, preserve_values: bool = False) -> pl.DataFrame:
    """
    Load a file from disk into a Polars DataFrame with multi-encoding fallback,
    auto-delimiter detection, dirty string auto-coercion, and zip bomb validation.
    Uses Polars streaming scan/collect to prevent memory spikes on large files.
    """
    logger.info("═══ load_dataframe (Ultra-Robust Streaming) started - '%s' ═══", file_path)
    
    # Pre-validate zip files (Excel) and gzip archives against decompression bombs
    lower_path = file_path.lower()
    if lower_path.endswith((".xls", ".xlsx")):
        _validate_zip_bomb(file_path, max_uncompressed_size_mb=settings.MAX_EXCEL_DECOMPRESSED_SIZE_MB)
    elif lower_path.endswith(".gz"):
        _validate_gzip_bomb(file_path, max_uncompressed_size_mb=settings.MAX_EXCEL_DECOMPRESSED_SIZE_MB)

    # Pre-check empty 0-byte file
    if os.path.exists(file_path) and os.path.getsize(file_path) == 0:
        logger.warning("Empty file '%s' has 0 bytes. Assigning fallback schema.", file_path)
        return pl.DataFrame({"blank_record": []})

    try:
        lower_path = file_path.lower()
        if lower_path.endswith((".csv", ".txt", ".tsv", ".gz")):
            df = _streaming_collect(_scan_delimited(file_path))
        elif lower_path.endswith((".xls", ".xlsx")):
            df = _read_excel_dataframe(file_path)
        elif lower_path.endswith(".parquet"):
            try:
                df = _streaming_collect(pl.scan_parquet(file_path))
            except Exception:
                df = pl.read_parquet(file_path)
        elif lower_path.endswith((".jsonl", ".ndjson")):
            try:
                df = _streaming_collect(pl.scan_ndjson(file_path))
            except Exception:
                df = pl.read_ndjson(file_path)
        elif lower_path.endswith(".json"):
            df = pl.read_json(file_path)
        elif lower_path.endswith((".feather", ".arrow")):
            try:
                df = _streaming_collect(pl.scan_ipc(file_path))
            except Exception:
                df = pl.read_ipc(file_path)
        else:
            raise UnsupportedFileTypeError(f"Unsupported extension for: {file_path}")

        if df.width == 0:
            logger.warning("Empty file '%s' loaded with 0 columns; assigning fallback schema.", file_path)
            df = pl.DataFrame({"blank_record": []})

        # Sanitize column names, coerce currency/percent strings, and clean nulls
        if preserve_values:
            return df.rename(_build_unique_snake_columns(df.columns))
        df = _sanitize_and_coerce_df(df)
            
        logger.info("Loaded DataFrame: %d rows × %d columns", df.height, df.width)
        return df

    except Exception as e:
        err_msg = str(e).lower()
        if "empty" in err_msg or "no data" in err_msg:
            logger.warning("Empty dataset condition encountered for '%s': %s. Returning fallback schema.", file_path, e)
            return pl.DataFrame({"blank_record": []})
        logger.error("Parse failed: %s", e)
        raise ParseError(f"Could not parse file: {str(e)}")


def scan_dataframe_lazy(file_path: str) -> pl.LazyFrame:
    """
    Construct a Polars LazyFrame for zero-copy streaming analysis.
    Supports CSV, Parquet, TSV, Arrow, Feather, and NDJSON.
    """
    lower_path = file_path.lower()
    if lower_path.endswith(".parquet"):
        return pl.scan_parquet(file_path)
    elif lower_path.endswith((".arrow", ".feather")):
        return pl.scan_ipc(file_path)
    elif lower_path.endswith((".jsonl", ".ndjson")):
        return pl.scan_ndjson(file_path)
    elif lower_path.endswith((".csv", ".tsv", ".txt", ".gz")):
        return _scan_delimited(file_path)
    else:
        # Fallback to eager load -> lazy for complex file formats (e.g., Excel)
        eager_df = load_dataframe(file_path)
        return eager_df.lazy()


def compute_streaming_summary_stats(lazy_df: pl.LazyFrame) -> dict[str, Any]:
    """
    Compute numeric summary statistics using Polars native Rust streaming chunk execution.
    Executes in fixed 64KB vector chunks without loading the entire matrix into RAM.
    """
    schema = lazy_df.collect_schema() if hasattr(lazy_df, "collect_schema") else lazy_df.schema
    num_cols = [c for c, t in schema.items() if t in (pl.Int64, pl.Float64, pl.Int32, pl.Float32, pl.UInt64, pl.UInt32)]
    
    if not num_cols:
        return {}
        
    aggs = []
    for c in num_cols:
        aggs.extend([
            pl.col(c).count().alias(f"{c}_count"),
            pl.col(c).mean().alias(f"{c}_mean"),
            pl.col(c).std().alias(f"{c}_std"),
            pl.col(c).min().alias(f"{c}_min"),
            pl.col(c).max().alias(f"{c}_max"),
            pl.col(c).null_count().alias(f"{c}_nulls"),
        ])
        
    stats_df = _streaming_collect(lazy_df.select(aggs))
    
    res = {}
    for c in num_cols:
        res[c] = {
            "count": int(stats_df[f"{c}_count"][0]) if stats_df[f"{c}_count"][0] is not None else 0,
            "mean": float(stats_df[f"{c}_mean"][0]) if stats_df[f"{c}_mean"][0] is not None else 0.0,
            "std": float(stats_df[f"{c}_std"][0]) if stats_df[f"{c}_std"][0] is not None else 0.0,
            "min": float(stats_df[f"{c}_min"][0]) if stats_df[f"{c}_min"][0] is not None else 0.0,
            "max": float(stats_df[f"{c}_max"][0]) if stats_df[f"{c}_max"][0] is not None else 0.0,
            "null_count": int(stats_df[f"{c}_nulls"][0]) if stats_df[f"{c}_nulls"][0] is not None else 0,
        }
    return res


def join_datasets(
    dfs_dict: dict[str, pl.DataFrame],
    join_key: str | None = None,
    how: str = "inner",
    left_on: str | None = None,
    right_on: str | None = None,
    key_mapping: dict[str, str] | None = None,
    preserve_values: bool = False,
) -> pl.DataFrame:
    """
    Polars-optimized multi-dataset join engine.
    Joins multiple datasets on a common key column, asymmetric keys (left_on/right_on),
    or a per-dataset key mapping dictionary.
    
    Features:
    - Auto-detection of common foreign keys (e.g. deliveries.match_id = matches.id)
    - Automatic datatype alignment (e.g. casts Int32 vs Int64 or Int vs String)
    - Numeric suffix disambiguation for overlapping non-key column names
    """
    if not dfs_dict:
        raise ValueError("No datasets provided for join.")
    
    file_names = list(dfs_dict.keys())
    if len(file_names) == 1:
        return dfs_dict[file_names[0]]

    # Helper: resolve a column in a dataframe with fuzzy/snake/case-insensitive/suffix matching
    def _resolve_col(df: pl.DataFrame, col_target: str | None, fallback_candidates: list[str]) -> str | None:
        if col_target:
            clean = _to_snake_case(col_target)
            if clean in df.columns:
                return clean
            if col_target in df.columns:
                return col_target
            lower_map = {c.lower(): c for c in df.columns}
            if clean.lower() in lower_map:
                return lower_map[clean.lower()]
            if col_target.lower() in lower_map:
                return lower_map[col_target.lower()]
            # Suffix match (e.g. if target is "id" and column is "match_id")
            if clean.lower() == "id":
                id_cols = [c for c in df.columns if c.lower().endswith("_id")]
                if len(id_cols) == 1:
                    return id_cols[0]
                # If fallback candidates (e.g. other table names) match
                for cand in fallback_candidates:
                    cand_clean = re.sub(r'[^a-zA-Z0-9]', '', cand.lower())
                    for ic in id_cols:
                        if any(part in cand_clean for part in ic.lower().split("_")):
                            return ic

        # Try fallback candidates (e.g. if another dataset's key exists here)
        for cand in fallback_candidates:
            if cand in df.columns:
                return cand
            cand_clean = _to_snake_case(cand)
            if cand_clean in df.columns:
                return cand_clean
            lower_map = {c.lower(): c for c in df.columns}
            if cand.lower() in lower_map:
                return lower_map[cand.lower()]
            if cand_clean.lower() in lower_map:
                return lower_map[cand_clean.lower()]

        return None

    def _align_key_types(df_a: pl.DataFrame, col_a: str, df_b: pl.DataFrame, col_b: str) -> tuple[pl.DataFrame, pl.DataFrame]:
        dtype_a = df_a[col_a].dtype
        dtype_b = df_b[col_b].dtype
        if dtype_a == dtype_b:
            return df_a, df_b
        # If one is string or categorical, cast both to string
        if dtype_a in (pl.Utf8, pl.Categorical) or dtype_b in (pl.Utf8, pl.Categorical):
            return df_a.with_columns(pl.col(col_a).cast(pl.Utf8)), df_b.with_columns(pl.col(col_b).cast(pl.Utf8))
        # If both are integer types
        if dtype_a.is_integer() and dtype_b.is_integer():
            return df_a.with_columns(pl.col(col_a).cast(pl.Int64)), df_b.with_columns(pl.col(col_b).cast(pl.Int64))
        # If both are numeric
        if dtype_a.is_numeric() and dtype_b.is_numeric():
            return df_a.with_columns(pl.col(col_a).cast(pl.Float64)), df_b.with_columns(pl.col(col_b).cast(pl.Float64))
        # Fallback to string
        return df_a.with_columns(pl.col(col_a).cast(pl.Utf8)), df_b.with_columns(pl.col(col_b).cast(pl.Utf8))

    base_name = file_names[0]
    base_df = dfs_dict[base_name]

    # Resolve base key
    base_key_target = None
    if key_mapping and base_name in key_mapping:
        base_key_target = key_mapping[base_name]
    elif left_on:
        base_key_target = left_on
    elif join_key:
        base_key_target = join_key

    # Collect column names and table names from other datasets for candidate matching
    other_columns_pool: list[str] = []
    other_table_names: list[str] = []
    for fn in file_names[1:]:
        other_table_names.append(os.path.splitext(fn)[0])
        other_columns_pool.extend(dfs_dict[fn].columns)

    resolved_base_key = _resolve_col(base_df, base_key_target, other_columns_pool + other_table_names)
    if not resolved_base_key:
        common = [c for c in base_df.columns if c in other_columns_pool]
        if common:
            id_common = [c for c in common if "id" in c.lower() or "key" in c.lower()]
            resolved_base_key = id_common[0] if id_common else common[0]
        else:
            raise KeyError(
                f"Join key '{base_key_target or join_key or 'id'}' not found in primary dataset '{base_name}'. "
                f"Available columns: {base_df.columns}"
            )

    result_df = base_df

    for idx, fname in enumerate(file_names[1:], start=1):
        other_df = dfs_dict[fname]
        
        other_key_target = None
        if key_mapping and fname in key_mapping:
            other_key_target = key_mapping[fname]
        elif right_on and idx == 1:
            other_key_target = right_on
        elif join_key:
            other_key_target = join_key
        else:
            other_key_target = resolved_base_key

        resolved_other_key = _resolve_col(
            other_df,
            other_key_target,
            [resolved_base_key, "id", f"{os.path.splitext(fname)[0]}_id", f"{os.path.splitext(base_name)[0]}_id"]
        )

        if not resolved_other_key:
            common = [c for c in other_df.columns if c in result_df.columns]
            if common:
                resolved_other_key = common[0]
            else:
                raise KeyError(
                    f"Join key '{other_key_target or join_key or 'id'}' not found in dataset '{fname}'. "
                    f"Available columns: {other_df.columns}"
                )

        # Datatype alignment between result_df[resolved_base_key] and other_df[resolved_other_key]
        result_df, other_df = _align_key_types(result_df, resolved_base_key, other_df, resolved_other_key)

        # Rename overlapping non-key columns in other_df
        col_rename = {}
        for c in other_df.columns:
            if c != resolved_other_key and c in result_df.columns:
                safe_name = f"{c}_{idx+1}"
                col_rename[c] = safe_name
        
        if col_rename:
            other_df = other_df.rename(col_rename)

        how_mode = how.lower()
        if how_mode == "outer":
            how_mode = "full"
        if how_mode not in ("inner", "left", "full", "semi", "anti"):
            how_mode = "inner"

        if resolved_base_key == resolved_other_key:
            result_df = result_df.join(other_df, on=resolved_base_key, how=how_mode, coalesce=True)
        else:
            result_df = result_df.join(
                other_df,
                left_on=resolved_base_key,
                right_on=resolved_other_key,
                how=how_mode,
                coalesce=True,
            )

    return result_df if preserve_values else _sanitize_and_coerce_df(result_df)


def _compute_dynamic_missing_suggestion(
    df: pl.DataFrame,
    col_name: str,
    inferred: str,
    null_count: int,
) -> dict[str, str]:
    """
    Computes an intelligent, distribution-aware dynamic suggestion and rationale
    for missing values in a dataset column.
    """
    n_rows = df.height
    col_lower = col_name.lower()

    # 1. Identifier / Key attributes
    id_indicators = ["id", "uuid", "guid", "pk", "code", "ssn", "phone", "email", "key"]
    is_id = any(
        col_lower == ind
        or col_lower.startswith(f"{ind}_")
        or col_lower.endswith(f"_{ind}")
        or f"_{ind}_" in col_lower
        for ind in id_indicators
    )
    if is_id:
        return {
            "action": "drop_rows",
            "label": "Drop Missing Rows",
            "rationale": "Identifier/key attribute; imputing synthetic values corrupts entity uniqueness.",
            "suggestion": "Drop Rows (Key integrity)",
        }

    # 2. Datetime columns
    if inferred == "datetime":
        return {
            "action": "drop_rows",
            "label": "Drop Missing Rows",
            "rationale": "Temporal timestamps cannot be safely imputed with mean or median without distorting chronology.",
            "suggestion": "Drop Rows (Temporal chronology)",
        }

    # 3. Numeric columns
    if inferred == "numeric":
        series = df[col_name].drop_nulls()
        if series.len() == 0:
            return {
                "action": "drop_rows",
                "label": "Drop Rows",
                "rationale": "All values in column are missing.",
                "suggestion": "Drop Rows (All null)",
            }

        # Check for discrete integer scales (e.g. ratings 1..5, status flags 0/1)
        is_int_dtype = df[col_name].dtype in (
            pl.Int64, pl.Int32, pl.Int16, pl.Int8, pl.UInt64, pl.UInt32, pl.UInt16, pl.UInt8
        )
        n_unique = series.n_unique()
        if is_int_dtype and n_unique <= 7:
            mode_s = series.mode()
            top_mode = mode_s[0] if mode_s.len() > 0 else 0
            return {
                "action": "fill_mode",
                "label": "Fill with Most Frequent",
                "rationale": f"Discrete integer scale ({n_unique} distinct values, mode {top_mode}); avoids invalid fractional counts.",
                "suggestion": f"Fill with Mode ({top_mode})",
            }

        # Check distribution skewness and outliers
        try:
            skew = series.skew()
        except Exception:
            skew = None

        has_outliers = False
        try:
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            if q1 is not None and q3 is not None and (q3 - q1) > 0:
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                outliers = series.filter((pl.col(col_name) < lower) | (pl.col(col_name) > upper)).len()
                has_outliers = outliers > 0
        except Exception:
            pass

        # If symmetric and no outliers -> Mean preserves parametric distribution
        if skew is not None and abs(skew) < 0.5 and not has_outliers:
            return {
                "action": "fill_mean",
                "label": "Fill with Average",
                "rationale": f"Normal distribution (skewness: {skew:.2f}); preserves sample mean and parametric variance.",
                "suggestion": f"Fill with Average (Normal: skew {skew:.2f})",
            }

        # Else skewed or has outliers -> Median is robust
        skew_str = f"skew: {skew:.2f}" if skew is not None else "asymmetric"
        outlier_str = " • outliers present" if has_outliers else ""
        return {
            "action": "fill_median",
            "label": "Fill with Median",
            "rationale": f"Skewed distribution ({skew_str}{outlier_str}); median is robust to extreme tail values.",
            "suggestion": f"Fill with Median ({skew_str})",
        }

    # 4. Categorical / String columns
    non_null = df[col_name].drop_nulls()
    if non_null.len() == 0:
        return {
            "action": "fill_value",
            "label": "Fill with 'Unknown'",
            "rationale": "All values in column are missing.",
            "suggestion": "Fill with 'Unknown'",
        }

    n_unique = non_null.n_unique()
    unique_ratio = n_unique / non_null.len() if non_null.len() > 0 else 1.0

    if n_unique <= 20 or unique_ratio < 0.15:
        mode_s = non_null.mode()
        mode_val = str(mode_s[0]) if mode_s.len() > 0 else "Unknown"
        mode_val_display = mode_val if len(mode_val) <= 15 else f"{mode_val[:12]}..."
        try:
            mode_cnt = non_null.filter(pl.col(col_name) == mode_s[0]).len()
            mode_pct = round((mode_cnt / non_null.len()) * 100, 1)
            pct_str = f" ({mode_pct}% of known)"
        except Exception:
            pct_str = ""

        return {
            "action": "fill_mode",
            "label": "Fill with Most Frequent",
            "rationale": f"Categorical attribute with {n_unique} categories; most frequent class is '{mode_val}'{pct_str}.",
            "suggestion": f"Fill with Most Frequent ('{mode_val_display}')",
        }

    # High cardinality (free text, names, descriptions)
    return {
        "action": "fill_value",
        "label": "Fill with 'Unknown'",
        "rationale": f"High-cardinality text ({n_unique} unique entries); placeholder token prevents falsifying categories.",
        "suggestion": "Fill with 'Unknown' (Placeholder)",
    }


# ─── Inspection (Polars) ─────────────────────────────────────────────────────
def inspect_dataset(df: pl.DataFrame) -> dict[str, Any]:
    """
    Polars-optimized dataset inspection.
    """
    quality_report = {
        "total_rows": df.height,
        "columns": [],
        "row_triage": triage_rows(df).to_dict(),
        "issues": [],
        "preview": [] 
    }
    
    # Generate Preview (Sanitized for JSON)
    rows = df.head(5)
    for row in rows.iter_rows(named=True):
        clean_row = {}
        for k, v in row.items():
            # Handle NaN/Inf -> None
            if isinstance(v, float) and (v != v or v == float('inf') or v == float('-inf')):
                clean_row[k] = None
            else:
                clean_row[k] = v
        quality_report["preview"].append(clean_row)

    # Iterate over columns efficiently
    for col_name in df.columns:
        null_count = df[col_name].null_count()
        dtype_str = str(df[col_name].dtype)
        
        # Inference (simplified)
        inferred = "string"
        if df[col_name].dtype in [pl.Int64, pl.Int32, pl.Float64, pl.Float32]:
            inferred = "numeric"
        elif df[col_name].dtype in [pl.Date, pl.Datetime]:
            inferred = "datetime"
            
        col_info = {
            "name": col_name,
            "dtype": dtype_str,
            "inferred_type": inferred,
            "missing_count": null_count,
            "missing_percentage": round((null_count / df.height) * 100, 1) if df.height > 0 else 0.0
        }
        quality_report["columns"].append(col_info)

    # ─── Comprehensive Auto-Suggestion Generation ─────────────────────────────
    from app.services.auto_suggestion_engine import generate_comprehensive_suggestions
    quality_report["issues"] = generate_comprehensive_suggestions(df)

    # Check for Partial Duplicates (Rule #4)
    # Detect ID columns
    id_patterns = ["id", "code", "sku", "uuid", "pk"]
    potential_ids = [c for c in df.columns if any(p in c.lower() for p in id_patterns)]
    
    if len(potential_ids) > 0 and len(potential_ids) < len(df.columns):
        # Check duplicates on NON-ID columns
        subset_cols = [c for c in df.columns if c not in potential_ids]
        if len(subset_cols) > 0:
            eval_sub = df.select(subset_cols)
            if eval_sub.height > 50000:
                eval_sub = eval_sub.sample(n=50000, seed=42)
            n_dupes = eval_sub.is_duplicated().sum()
            if eval_sub.height < df.height and n_dupes > 0:
                n_dupes = int(round(n_dupes / eval_sub.height * df.height))
            if n_dupes > 0:
                quality_report["issues"].append({
                    "type": "partial_duplicates",
                    "column": "Multiple",
                    "count": n_dupes,
                    "severity": "medium",
                    "suggestion": "investigate",
                    "confidence_score": 90.0,
                    "target_pillar": "Consistency",
                    "impact_estimate": "+8.0% Consistency",
                })

    high_conf_count = sum(1 for i in quality_report["issues"] if i.get("confidence_score", 0) >= 90.0)
    quality_report["suggestion_summary"] = {
        "total": len(quality_report["issues"]),
        "high_confidence_count": high_conf_count,
        "clean_ready": len(quality_report["issues"]) == 0,
    }

    # Calculate Histograms (Mugshots) - Numeric Only
    # LIMIT to first 15 numeric columns to prevent performance bottleneck on wide datasets.
    numeric_cols_for_hist = [c for c, t in df.schema.items() if t in (pl.Int64, pl.Int32, pl.Float64, pl.Float32)]
    
    # Analyze only the first 15 for the preview report
    for col_name in numeric_cols_for_hist[:15]:
        # Skip if empty or mostly null
        if df.height == 0 or df[col_name].null_count() == df.height:
            continue

        try:
            # Use numpy for histogram if available as fallback
            # We convert to numpy array (zero copy often).
            arr = df[col_name].drop_nulls().to_numpy()
            if len(arr) == 0: continue
            # Exclude inf/-inf values to prevent "autodetected range of [-inf, inf] is not finite" warning/crash
            arr = arr[np.isfinite(arr)]
            if len(arr) == 0: continue
            
            counts, bin_edges = np.histogram(arr, bins=15)
            
            dist_data = []
            for i in range(len(counts)):
                label = f"{bin_edges[i]:.1f}-{bin_edges[i+1]:.1f}"
                dist_data.append({
                    "label": label, 
                    "count": int(counts[i]), 
                    "min": float(bin_edges[i]), 
                    "max": float(bin_edges[i+1])
                })
                
            for col in quality_report["columns"]:
                if col["name"] == col_name:
                    col["distribution"] = dist_data
                    break

        except Exception as e:
            logger.warning(f"Failed to compute histogram for {col_name}: {e}")

    return quality_report

# ─── Contextual Missing Value Reconstruction ─────────────────────────────────
def _contextual_impute_series(
    df: pl.DataFrame,
    col: str,
    candidate_cols: list[str],
) -> tuple[pl.Series | None, dict[str, Any] | None]:
    """
    Infers missing numeric values by leveraging multivariate linear relationships
    with correlated numeric features, preserving data variance and covariance structure.
    
    Falls back gracefully to None if:
    - No suitable predictor features exist
    - Correlations are too weak (R^2 < 0.15)
    - Dataset is too small (< 15 rows)
    """
    if df.height < 15 or not candidate_cols:
        return None, None

    valid_candidates = [c for c in candidate_cols if c != col and df[c].null_count() < df.height * 0.5]
    if not valid_candidates:
        return None, None

    try:
        from sklearn.linear_model import Ridge

        target_series = df[col]
        target_np = np.array(target_series.cast(pl.Float64, strict=False), dtype=np.float64)
        target_null_mask = np.array(target_series.is_null())

        if not target_null_mask.any():
            return None, None

        pred_data = {}
        for c in valid_candidates:
            s = df[c]
            med = s.median()
            if med is None:
                continue
            arr = np.array(s.fill_null(med), dtype=np.float64)
            invalid_pred = (~np.isfinite(arr)) | (np.abs(arr) > 1e12)
            arr[invalid_pred] = float(med) if math.isfinite(float(med)) and abs(float(med)) < 1e12 else 0.0
            pred_data[c] = arr

        if not pred_data:
            return None, None

        valid_target_idx = (~target_null_mask) & np.isfinite(target_np) & (np.abs(target_np) < 1e12)
        y_valid = target_np[valid_target_idx].astype(np.float64)

        if len(y_valid) < 10:
            return None, None

        correlations = {}
        with np.errstate(all="ignore"):
            for c, vals in pred_data.items():
                x_valid = vals[valid_target_idx].astype(np.float64)
                std_x = float(np.std(x_valid))
                std_y = float(np.std(y_valid))
                if std_x > 1e-9 and std_y > 1e-9:
                    corr = float(np.corrcoef(x_valid, y_valid)[0, 1])
                    if not np.isnan(corr) and abs(corr) >= 0.35:
                        correlations[c] = abs(corr)

        if not correlations:
            return None, None

        selected_cols = sorted(correlations.keys(), key=lambda c: correlations[c], reverse=True)[:3]
        X_selected = np.column_stack([pred_data[c] for c in selected_cols]).astype(np.float64)

        X_train = X_selected[valid_target_idx]
        y_train = y_valid

        with np.errstate(all="ignore"):
            model = Ridge(alpha=1.0)
            model.fit(X_train, y_train)
            r2 = float(model.score(X_train, y_train))
        if r2 < 0.15 or np.isnan(r2):
            return None, None

        X_missing = X_selected[target_null_mask]
        preds = model.predict(X_missing)

        min_observed = float(np.min(y_train))
        max_observed = float(np.max(y_train))
        preds = np.clip(preds, min_observed, max_observed)

        if df[col].dtype.is_integer():
            preds = np.round(preds)

        reconstructed = target_np.copy()
        reconstructed[target_null_mask] = preds

        clean_vals = [None if not math.isfinite(float(v)) else float(v) for v in reconstructed]
        res_series = pl.Series(name=col, values=clean_vals, dtype=pl.Float64).cast(df[col].dtype, strict=False)
        meta = {
            "method": "contextual_reconstruction",
            "predictor_columns": selected_cols,
            "fit_quality_r2": round(r2, 3),
        }
        return res_series, meta
    except Exception as e:
        logger.debug("Contextual reconstruction skipped for %s: %s", col, e)
        return None, None


# ─── Cleaning Pipeline (Polars) ──────────────────────────────────────────────
def clean_data(
    df: pl.DataFrame, 
    rules: dict[str, Any] | None = None,
    dag: "TransformationDAG | None" = None,
    dataset_name: str = "",
    row_intelligence: bool = True,
    triage_config: RowTriageConfig | None = None,
    row_comparison: RowComparison | None = None,
) -> tuple[pl.DataFrame, CleaningReport, "TransformationDAG"]:
    """
    Clean the dataframe with optional transformation tracking.
    
    Args:
        df: Input DataFrame
        rules: User-specified cleaning rules
        dag: Optional TransformationDAG for audit tracking
        dataset_name: Name for audit trail
        row_intelligence: Classify rows first so only rows that need it are touched
        triage_config: Optional tuning for row triage (protected columns, thresholds)
        
    Returns:
        Tuple of (cleaned_df, cleaning_report, transformation_dag)
    """
    
    if not isinstance(df, pl.DataFrame):
         raise InvalidDataFrameError(f"Expected pl.DataFrame, got {type(df)}")
         
    start_time = time.perf_counter()
    report = CleaningReport()
    
    # Initialize DAG if not provided
    if dag is None:
        dag = create_dag(df, dataset_name)
    
    original_height = df.height
    original_width = df.width
    nulls_before = int(df.null_count().sum_horizontal().item()) if (original_height > 0 and original_width > 0) else 0
    cells_before = original_height * max(1, original_width)
    
    # ─── Step 1: Standardize Names ───────────────────────────────────────────
    step_start = time.perf_counter()
    df_before = df.clone()
    
    new_cols = _build_unique_snake_columns(df.columns)
    df = df.rename(new_cols)
    report.columns_renamed = new_cols
    if row_comparison is not None:
        row_comparison.update_columns(df, new_cols)
    
    # Only add node if columns actually changed
    changed_cols = {k: v for k, v in new_cols.items() if k != v}
    if changed_cols:
        dag.add_node(
            operation="rename_columns",
            df_before=df_before,
            df_after=df,
            parameters={"mappings": changed_cols},
            duration_ms=(time.perf_counter() - step_start) * 1000,
        )

    # ─── Step 1b: Row Intelligence (decide which rows/cells may be touched) ─
    triage_cfg = triage_config or RowTriageConfig()
    if isinstance(rules, dict) and rules.get("skip_duplicates"):
        triage_cfg = replace(triage_cfg, dedupe_exact=False)
    if triage_cfg.protected_columns:
        mapped_protected = frozenset(
            new_cols.get(c, _to_snake_case(c)) for c in triage_cfg.protected_columns
        ) | triage_cfg.protected_columns
        if mapped_protected != triage_cfg.protected_columns:
            triage_cfg = RowTriageConfig(
                **{
                    **triage_cfg.__dict__,
                    "protected_columns": mapped_protected,
                }
            )
    triage: RowTriageResult | None = None
    surviving_ids = np.arange(df.height, dtype=np.int64)
    non_imputable_cols: set[str] = set()
    if row_intelligence and df.height > 0:
        step_start = time.perf_counter()
        triage = triage_rows(df, triage_cfg)
        report.row_triage = triage.to_dict()
        non_imputable_cols = set(triage.non_imputable_columns)

        # Remove rows that are not data (blank, repeated header, total, footer).
        # Exact duplicates are left to Step 3 so existing dedupe accounting is unchanged.
        drop_mask = triage.exclude_mask_without("exact_duplicate")
        if drop_mask.any():
            df_before = df.clone()
            dropped_ids = [int(i) for i in triage.row_ids[drop_mask][:1000]]
            df = df.filter(pl.Series(~drop_mask))
            surviving_ids = surviving_ids[~drop_mask]
            if row_comparison is not None:
                row_comparison.keep_rows(~drop_mask, "Non-data row removed")
            dropped = int(drop_mask.sum())
            report.non_data_rows_dropped = dropped
            dag.add_node(
                operation="drop_non_data_rows",
                df_before=df_before,
                df_after=df,
                parameters={"rows_dropped": dropped, "reasons": triage.summary()["by_reason"]},
                stored_data={"dropped_row_ids": dropped_ids},
                duration_ms=(time.perf_counter() - step_start) * 1000,
            )

    # ─── Step 2: Apply User Rules (Interactive) ──────────────────────────────
    rules_applied_cols: set[str] = set()
    if rules:
        for original_col, rule in rules.items():
            if not isinstance(rule, dict):
                continue
            target_col = new_cols.get(original_col, _to_snake_case(original_col))
            if target_col not in df.columns: 
                continue
            rules_applied_cols.add(target_col)
            
            action = rule.get("action")
            step_start = time.perf_counter()
            df_before = df.clone()

            if action == "skip":
                continue

            if action == "drop_rows":
                row_keep = df.select(pl.col(target_col).is_not_null()).to_series().to_numpy().astype(bool)
                df = df.filter(pl.Series(row_keep))
                if len(surviving_ids) == len(row_keep):
                    surviving_ids = surviving_ids[row_keep]
                if row_comparison is not None:
                    row_comparison.keep_rows(row_keep, "Cleaning rule removed a row with a missing value")
                dag.add_node(
                    operation="drop_null_rows",
                    df_before=df_before,
                    df_after=df,
                    target_column=target_col,
                    duration_ms=(time.perf_counter() - step_start) * 1000,
                )
                
            elif action == "fill_mean":
                if df[target_col].dtype in [pl.Int64, pl.Float64]:
                    mean_val = df[target_col].mean()
                    null_cnt = df[target_col].null_count()
                    if null_cnt > 0:
                        df = df.with_columns(pl.col(target_col).fill_null(mean_val))
                        report.numeric_nans_filled += null_cnt
                        dag.add_node(
                            operation="fill_null_mean",
                            df_before=df_before,
                            df_after=df,
                            target_column=target_col,
                            parameters={"fill_value": mean_val, "nulls_filled": null_cnt},
                            duration_ms=(time.perf_counter() - step_start) * 1000,
                            values_changed=null_cnt,
                        )

            elif action == "fill_median":
                if df[target_col].dtype in [pl.Int64, pl.Float64, pl.Float32, pl.Int32]:
                    median_val = df[target_col].median()
                    if median_val is not None:
                        null_cnt = df[target_col].null_count()
                        if null_cnt > 0:
                            df = df.with_columns(pl.col(target_col).fill_null(median_val))
                            report.numeric_nans_filled += null_cnt
                            dag.add_node(
                                operation="fill_null_median",
                                df_before=df_before,
                                df_after=df,
                                target_column=target_col,
                                parameters={"fill_value": median_val, "nulls_filled": null_cnt},
                                duration_ms=(time.perf_counter() - step_start) * 1000,
                                values_changed=null_cnt,
                            )
            
            elif action == "fill_mode":
                mode_s = df[target_col].mode()
                if mode_s.len() > 0:
                    mode_val = mode_s[0]
                    if mode_val is not None:
                        null_cnt = df[target_col].null_count()
                        if null_cnt > 0:
                            df = df.with_columns(pl.col(target_col).fill_null(mode_val))
                            report.categorical_nans_filled += null_cnt
                            dag.add_node(
                                operation="fill_null_mode",
                                df_before=df_before,
                                df_after=df,
                                target_column=target_col,
                                parameters={"fill_value": mode_val, "nulls_filled": null_cnt},
                                duration_ms=(time.perf_counter() - step_start) * 1000,
                                values_changed=null_cnt,
                            )

            elif action == "fill_value":
                 val = rule.get("value")
                 if val is not None:
                    null_cnt = df[target_col].null_count()
                    if null_cnt > 0:
                        df = df.with_columns(pl.col(target_col).fill_null(val))
                        dag.add_node(
                            operation="fill_null_value",
                            df_before=df_before,
                            df_after=df,
                            target_column=target_col,
                            parameters={"fill_value": val, "nulls_filled": null_cnt},
                            duration_ms=(time.perf_counter() - step_start) * 1000,
                            values_changed=null_cnt,
                        )

            elif action in ("cap_outliers", "replace_outliers_median", "winsorize"):
                if df[target_col].dtype in [pl.Int64, pl.Float64, pl.Int32, pl.Float32]:
                    q1 = df[target_col].quantile(0.25)
                    q3 = df[target_col].quantile(0.75)
                    if q1 is not None and q3 is not None:
                        iqr = q3 - q1
                        lower_bound = q1 - 1.5 * iqr
                        upper_bound = q3 + 1.5 * iqr
                        
                        # Calculate outlier count for impact
                        outlier_mask = (df[target_col] < lower_bound) | (df[target_col] > upper_bound)
                        outliers_replaced = df.filter(outlier_mask).height
                        
                        df = df.with_columns(
                            pl.when(pl.col(target_col) > upper_bound)
                            .then(pl.lit(upper_bound, dtype=df[target_col].dtype))
                            .when(pl.col(target_col) < lower_bound)
                            .then(pl.lit(lower_bound, dtype=df[target_col].dtype))
                            .otherwise(pl.col(target_col))
                            .alias(target_col)
                        )
                        dag.add_node(
                            operation="replace_outliers",
                            df_before=df_before,
                            df_after=df,
                            target_column=target_col,
                            parameters={
                                "method": "winsorization_iqr",
                                "lower_bound": lower_bound,
                                "upper_bound": upper_bound,
                                "outliers_replaced": outliers_replaced,
                            },
                            duration_ms=(time.perf_counter() - step_start) * 1000,
                            values_changed=outliers_replaced,
                        )

            elif action == "coerce_numeric":
                clean_expr = (
                    pl.col(target_col)
                    .cast(pl.Utf8)
                    .str.replace_all(r"[\$€£¥₹,\s%]", "")
                    .cast(pl.Float64, strict=False)
                )
                df = df.with_columns(clean_expr.alias(target_col))
                dag.add_node(
                    operation="coerce_numeric",
                    df_before=df_before,
                    df_after=df,
                    target_column=target_col,
                    parameters={"action": "coerce_numeric"},
                    duration_ms=(time.perf_counter() - step_start) * 1000,
                )

            elif action == "clean_masked_nulls":
                from app.services.auto_suggestion_engine import MASKED_NULL_TOKENS
                clean_s = pl.col(target_col).cast(pl.Utf8).str.strip_chars().str.to_lowercase()
                is_masked = clean_s.is_in(list(MASKED_NULL_TOKENS)) | clean_s.str.contains(r"^[-?.]+$")
                df = df.with_columns(
                    pl.when(is_masked)
                    .then(None)
                    .otherwise(pl.col(target_col))
                    .alias(target_col)
                )
                dag.add_node(
                    operation="clean_masked_nulls",
                    df_before=df_before,
                    df_after=df,
                    target_column=target_col,
                    parameters={"action": "clean_masked_nulls"},
                    duration_ms=(time.perf_counter() - step_start) * 1000,
                )

            elif action == "drop_column":
                if target_col in df.columns:
                    if df.width > 1:
                        df = df.drop(target_col)
                        dag.add_node(
                            operation="drop_column",
                            df_before=df_before,
                            df_after=df,
                            target_column=target_col,
                            parameters={"action": "drop_column"},
                            duration_ms=(time.perf_counter() - step_start) * 1000,
                        )
                    else:
                        logger.warning("Prevented dropping the last remaining column: %s", target_col)

            elif action == "clean_text":
                df = df.with_columns(
                    pl.col(target_col).cast(pl.Utf8).str.strip_chars().alias(target_col)
                )
                dag.add_node(
                    operation="clean_text",
                    df_before=df_before,
                    df_after=df,
                    target_column=target_col,
                    parameters={"action": "clean_text"},
                    duration_ms=(time.perf_counter() - step_start) * 1000,
                )

            elif action == "parse_date":
                from_dtype = str(df[target_col].dtype)
                parsed_series, parsed_meta = parse_date_series(
                    df[target_col],
                    col_name=target_col,
                    kind=rule.get("kind"),
                    day_first=rule.get("day_first"),
                    allow_numeric_dates=bool(rule.get("allow_numeric_dates", True)),
                    formats=rule.get("formats"),
                    placeholders=frozenset(triage_cfg.placeholders),
                )
                df = df.with_columns(parsed_series.alias(target_col))
                report.type_conversions.append({
                    "column": target_col,
                    "from": from_dtype,
                    "to": str(parsed_series.dtype),
                })
                dag.add_node(
                    operation="parse_date",
                    df_before=df_before,
                    df_after=df,
                    target_column=target_col,
                    parameters={
                        "action": "parse_date",
                        "target_kind": parsed_meta.get("kind"),
                        "day_first": parsed_meta.get("day_first"),
                    },
                    duration_ms=(time.perf_counter() - step_start) * 1000,
                )

            elif action:
                try:
                    from app.services.auto_suggestion_engine import apply_suggestion, _EXECUTORS
                    if action in _EXECUTORS:
                        df = apply_suggestion(df, {"action": action, "column": target_col, **rule})
                        if row_comparison is not None:
                            if action in {"drop_rows", "drop_empty_rows", "drop_duplicate_rows", "drop_duplicate_keys"}:
                                row_comparison.select_rows(
                                    df_before, df, "Cleaning rule removed the row", ordered=True,
                                    keep="first" if action == "drop_duplicate_rows" else None,
                                )
                            elif action == "rename_columns":
                                row_comparison.update_columns(df, dict(zip(df_before.columns, df.columns)))
                        dag.add_node(
                            operation=action,
                            df_before=df_before,
                            df_after=df,
                            target_column=target_col,
                            parameters={"action": action, **rule},
                            duration_ms=(time.perf_counter() - step_start) * 1000,
                        )
                except Exception as ex:
                    logger.warning("Failed executing rule %s on %s: %s", action, target_col, ex)

    # ─── Step 3: Remove Duplicates ───────────────────────────────────────────
    skip_duplicates = bool(rules.get("skip_duplicates", False)) if isinstance(rules, dict) else False
    if not skip_duplicates and (not row_intelligence or triage_cfg.dedupe_exact):
        step_start = time.perf_counter()
        df_before = df.clone()
        init_rows = df.height
        if df.height > 0 and df.width > 0:
            try:
                key_expr = pl.col(df.columns[0]).is_first_distinct() if df.width == 1 else pl.struct(pl.all()).is_first_distinct()
                first_mask = df.select(key_expr).to_series().to_numpy().astype(bool)
                if triage is not None:
                    # An explicit edit can make distinct source records look identical.
                    # Remove only confirmed source duplicates that are still redundant.
                    if len(surviving_ids) == df.height:
                        original = triage._remap(triage.cell_mask("exact_duplicate"), surviving_ids)
                        first_mask |= ~original
                    else:
                        first_mask[:] = True
                df = df.filter(pl.Series(first_mask))
                if len(surviving_ids) == len(first_mask):
                    surviving_ids = surviving_ids[first_mask]
                if row_comparison is not None:
                    row_comparison.keep_rows(first_mask, "Exact duplicate removed")
            except Exception:
                if triage is None:
                    df = df.unique(maintain_order=True)
                    if row_comparison is not None:
                        row_comparison.select_rows(df_before, df, "Exact duplicate removed", ordered=True)
                else:
                    logger.warning("Duplicate check unavailable; retaining records", exc_info=True)
        dups_removed = init_rows - df.height
        report.duplicate_rows_removed = dups_removed
        
        if dups_removed > 0:
            dag.add_node(
                operation="remove_duplicates",
                df_before=df_before,
                df_after=df,
                parameters={"duplicates_removed": dups_removed},
                duration_ms=(time.perf_counter() - step_start) * 1000,
            )
    
    # Re-align triage engine if Step 2 custom rules changed row count without mask tracking
    if row_intelligence and df.height > 0 and (triage is None or len(surviving_ids) != df.height):
        triage = triage_rows(df, triage_cfg)
        surviving_ids = triage.row_ids
        non_imputable_cols = set(triage.non_imputable_columns)

    # ─── Step 4: Automated Smart Cleaning & Safe Imputation ─────────────────────
    masked_placeholders = [p for p in triage_cfg.placeholders if p] if triage_cfg.placeholders else [
        "n/a", "na", "-999", "null", "?", "-", "missing", "unknown", "none"
    ]
    id_patterns = ["id", "code", "sku", "zip", "phone"]

    # When row_intelligence is enabled, it acts as the authoritative engine deciding which
    # rows and cells may be touched (never touching PROTECT, REVIEW, EXCLUDE, or protected/ID columns).
    sparse = (
        sparse_row_mask(df, triage_cfg)
        if (row_intelligence and triage is None)
        else np.zeros(df.height, dtype=bool)
    )
    keep_lit = pl.lit(pl.Series(~sparse)) if sparse.any() else None

    def _mask_lit(mask: np.ndarray) -> pl.Expr:
        return pl.lit(pl.Series(mask.astype(bool)))

    def _gated_fill(col_name: str, value: Any, allow_mask: np.ndarray | None = None) -> pl.Expr:
        if allow_mask is not None:
            return pl.when(_mask_lit(allow_mask)).then(pl.lit(value)).otherwise(pl.col(col_name))
        if keep_lit is None:
            return pl.col(col_name).fill_null(value)
        return pl.when(pl.col(col_name).is_null() & keep_lit).then(pl.lit(value)).otherwise(pl.col(col_name))

    def _fillable(col_name: str) -> int:
        expr = pl.col(col_name).is_null()
        if keep_lit is not None:
            expr = expr & keep_lit
        return int(df.select(expr.sum()).item() or 0)
    
    for col in df.columns:
        if col in rules_applied_cols:
            continue
        col_lower = col.lower()
        is_triage_protected = (
            row_intelligence
            and triage is not None
            and triage.column_roles.get(col) == "protected"
        )
        if is_triage_protected:
            continue
        is_id = (
            triage.is_untouchable_column(col)
            if (row_intelligence and triage is not None)
            else any(p in col_lower for p in id_patterns)
        )
        dtype = df[col].dtype
        is_phone = (_is_phone_column(col, df[col]) if triage is None else
                    any(f.code == "format_phone" and f.column == col for f in triage.flags))
        
        # 4a. Sanitize Phone Numbers (Remove leading hyphens/dashes, standardize to Utf8 string)
        if is_phone and col not in triage_cfg.protected_columns:
            step_start = time.perf_counter()
            df_before = df.clone()
            cleaned_count = 0
            allow_phone_row = (triage.touchable_mask(col, "format_phone", surviving_ids)
                               if triage is not None else np.ones(df.height, dtype=bool))
            if not allow_phone_row.any():
                continue

            if dtype in (pl.Utf8, pl.Object, pl.String):
                dashes_mask = (
                    pl.col(col).is_not_null()
                    & pl.col(col).str.contains(r"^[\s\-\u2010\u2011\u2012\u2013\u2014\u2212]|\s$")
                    & _mask_lit(allow_phone_row)
                )
                cleaned_count = df.select(dashes_mask.sum()).item() or 0

                cleaned_phone = (
                    pl.col(col)
                    .str.strip_chars()
                    .str.replace(_LEADING_DASH_REGEX, "")
                )
                cleaned_phone = (
                    pl.when((cleaned_phone == "") | cleaned_phone.is_null())
                    .then(None)
                    .otherwise(cleaned_phone)
                )
                if not allow_phone_row.all():
                    cleaned_phone = pl.when(_mask_lit(allow_phone_row)).then(cleaned_phone).otherwise(pl.col(col))
                df = df.with_columns(cleaned_phone.alias(col))

            elif dtype.is_numeric():
                neg_mask = pl.col(col).is_not_null() & (pl.col(col) < 0) & _mask_lit(allow_phone_row)
                cleaned_count = df.select(neg_mask.sum()).item() or 0

                if dtype in (pl.Float64, pl.Float32):
                    cleaned_phone = (
                        pl.when(pl.col(col).is_null() | pl.col(col).is_nan() | pl.col(col).is_infinite())
                        .then(None)
                        .otherwise(pl.col(col).abs().cast(pl.Int64, strict=False).cast(pl.Utf8))
                    )
                else:
                    cleaned_phone = (
                        pl.when(pl.col(col).is_null())
                        .then(None)
                        .otherwise(pl.col(col).abs().cast(pl.Utf8))
                    )
                if triage is not None and (df[col].is_not_null().to_numpy() & ~allow_phone_row).any():
                    # A string cast would change the representation of held identifiers.
                    continue
                df = df.with_columns(cleaned_phone.alias(col))
                report.type_conversions.append({"column": col, "from": str(dtype), "to": "Utf8"})

            if cleaned_count > 0:
                report.phone_numbers_cleaned += cleaned_count
                dag.add_node(
                    operation="clean_phone_numbers",
                    df_before=df_before,
                    df_after=df,
                    target_column=col,
                    parameters={"leading_dashes_removed": cleaned_count},
                    duration_ms=(time.perf_counter() - step_start) * 1000,
                    values_changed=cleaned_count,
                )
            continue

        use_engine = row_intelligence and triage is not None and df.height > 0

        # 4a-date. Standardize dirty/mixed date strings into clean Date/Datetime columns
        # and prevent missing dates from falling through to string "Unknown" imputation.
        if not is_id and dtype in (pl.Utf8, pl.String, pl.Object):
            ph_set = frozenset(triage_cfg.placeholders)
            date_info = (triage.date_formats.get(col, {}) if use_engine else
                         analyze_date_column(df[col], col_name=col, placeholders=ph_set))
            if date_info.get("is_date_column"):
                if date_info.get("needs_standardization"):
                    if use_engine:
                        eligible = triage.touchable_mask(col, "format_date", surviving_ids)
                        if not eligible.any():
                            continue
                    step_start = time.perf_counter()
                    df_before = df.clone()
                    parsed_series, parsed_meta = parse_date_series(
                        df[col],
                        col_name=col,
                        kind=date_info.get("kind"),
                        day_first=date_info.get("day_first"),
                        allow_numeric_dates=bool(date_info.get("allow_numeric_dates", True)),
                        placeholders=ph_set,
                    )
                    if use_engine:
                        eligible &= parsed_series.is_not_null().to_numpy()
                        if not eligible.any():
                            continue
                        if not eligible.all():
                            parsed_series = df.select(
                                pl.when(_mask_lit(eligible))
                                .then(format_date_text(parsed_series))
                                .otherwise(pl.col(col))
                                .alias(col)
                            ).get_column(col)
                    if parsed_series.drop_nulls().len() > 0:
                        df = df.with_columns(parsed_series.alias(col))
                        if parsed_series.dtype != dtype:
                            report.type_conversions.append({
                                "column": col,
                                "from": str(dtype),
                                "to": str(parsed_series.dtype),
                            })
                        dag.add_node(
                            operation="standardize_dates",
                            df_before=df_before,
                            df_after=df,
                            target_column=col,
                            parameters={
                                "target_kind": parsed_meta.get("kind"),
                                "day_first": parsed_meta.get("day_first"),
                                "formats_matched": len(date_info.get("matched_formats") or []),
                                "numeric_dates_standardized": bool(date_info.get("has_numeric_dates")),
                            },
                            duration_ms=(time.perf_counter() - step_start) * 1000,
                        )
                continue

        # 4b. Strip masked null string placeholders in Utf8/String/Object columns & fill categorical
        if dtype in (pl.Utf8, pl.String, pl.Object):
            step_start = time.perf_counter()
            df_before = df.clone()

            if use_engine:
                norm_mask = triage.touchable_mask(col, "masked_null", row_ids=surviving_ids)
                if norm_mask.any():
                    df = df.with_columns(
                        pl.when(_mask_lit(norm_mask)).then(None).otherwise(pl.col(col)).alias(col)
                    )
                impute_mask = triage.touchable_mask(col, "impute", row_ids=surviving_ids)
                null_cnt = int(impute_mask.sum())
                if null_cnt > 0:
                    fill_value: Any = "Unknown"
                    is_numeric_text = triage.column_roles.get(col) == "numeric_text"
                    if is_numeric_text:
                        parsed_s = _parse_numeric_text(df[col]).drop_nulls()
                        parsed_finite = parsed_s.filter(parsed_s.is_finite())
                        if parsed_finite.len() > 0:
                            med_num = float(parsed_finite.median())
                            fill_value = str(int(round(med_num))) if med_num.is_integer() else str(round(med_num, 4))
                    df = df.with_columns(_gated_fill(col, fill_value, allow_mask=impute_mask).alias(col))
                    if is_numeric_text and fill_value != "Unknown":
                        report.numeric_nans_filled += null_cnt
                    else:
                        report.categorical_nans_filled += null_cnt
                    dag.add_node(
                        operation="fill_null_value",
                        df_before=df_before,
                        df_after=df,
                        target_column=col,
                        parameters={"fill_value": fill_value, "nulls_filled": null_cnt},
                        duration_ms=(time.perf_counter() - step_start) * 1000,
                        values_changed=null_cnt,
                    )
            else:
                # Legacy fallback when row_intelligence=False
                df = df.with_columns(
                    pl.when(pl.col(col).str.strip_chars().str.to_lowercase().is_in(masked_placeholders))
                    .then(None)
                    .otherwise(pl.col(col))
                    .alias(col)
                )
                null_cnt = _fillable(col)
                if null_cnt > 0 and not is_id and col not in non_imputable_cols:
                    df = df.with_columns(_gated_fill(col, "Unknown").alias(col))
                    report.categorical_nans_filled += null_cnt
                    dag.add_node(
                        operation="fill_null_value",
                        df_before=df_before,
                        df_after=df,
                        target_column=col,
                        parameters={"fill_value": "Unknown", "nulls_filled": null_cnt},
                        duration_ms=(time.perf_counter() - step_start) * 1000,
                        values_changed=null_cnt,
                    )

        # 4c. Normalize numeric sentinels & auto-impute numeric missing values
        elif dtype.is_numeric() and not is_id and col not in non_imputable_cols:
            if use_engine:
                norm_mask = triage.touchable_mask(col, "masked_null", row_ids=surviving_ids)
                if norm_mask.any():
                    df = df.with_columns(
                        pl.when(_mask_lit(norm_mask)).then(None).otherwise(pl.col(col)).alias(col)
                    )
                impute_mask = triage.touchable_mask(col, "impute", row_ids=surviving_ids)
                if dtype.is_float() and impute_mask.any():
                    df = df.with_columns(
                        pl.when(_mask_lit(impute_mask) & pl.col(col).is_nan())
                        .then(None)
                        .otherwise(pl.col(col))
                        .alias(col)
                    )
                null_cnt = int(impute_mask.sum())
            else:
                impute_mask = None
                null_cnt = _fillable(col)

            if null_cnt > 0:
                step_start = time.perf_counter()
                df_before = df.clone()
                
                # Contextual reconstruction using correlated numeric metrics
                numeric_candidates = [
                    c for c in df.columns
                    if df[c].dtype.is_numeric()
                    and not (triage.is_untouchable_column(c) if use_engine else any(p in c.lower() for p in id_patterns))
                    and c not in non_imputable_cols
                ]
                reconstructed_series, meta = _contextual_impute_series(df, col, numeric_candidates)

                if reconstructed_series is not None and meta is not None:
                    if use_engine and impute_mask is not None:
                        df = df.with_columns(
                            pl.when(_mask_lit(impute_mask))
                            .then(reconstructed_series)
                            .otherwise(pl.col(col))
                            .alias(col)
                        )
                    elif keep_lit is None:
                        df = df.with_columns(reconstructed_series.alias(col))
                    else:
                        df = df.with_columns(
                            pl.when(pl.col(col).is_null() & keep_lit)
                            .then(reconstructed_series)
                            .otherwise(pl.col(col))
                            .alias(col)
                        )
                    # Handle any residual nulls within authorized cells with median
                    res_med = df[col].median()
                    if res_med is not None and df[col].null_count() > 0:
                        if use_engine and impute_mask is not None:
                            rem_mask = impute_mask & df[col].is_null().to_numpy().astype(bool)
                            if rem_mask.any():
                                df = df.with_columns(_gated_fill(col, res_med, allow_mask=rem_mask).alias(col))
                        else:
                            df = df.with_columns(_gated_fill(col, res_med).alias(col))

                    report.numeric_nans_filled += null_cnt
                    dag.add_node(
                        operation="contextual_imputation",
                        df_before=df_before,
                        df_after=df,
                        target_column=col,
                        parameters={
                            "method": "contextual_reconstruction",
                            "predictors": meta["predictor_columns"],
                            "confidence_r2": meta["fit_quality_r2"],
                            "nulls_filled": null_cnt,
                        },
                        duration_ms=(time.perf_counter() - step_start) * 1000,
                        values_changed=null_cnt,
                    )
                else:
                    med_val = df[col].median()
                    if med_val is not None:
                        df = df.with_columns(_gated_fill(col, med_val, allow_mask=impute_mask).alias(col))
                        report.numeric_nans_filled += null_cnt
                        dag.add_node(
                            operation="fill_null_median",
                            df_before=df_before,
                            df_after=df,
                            target_column=col,
                            parameters={"fill_value": med_val, "nulls_filled": null_cnt},
                            duration_ms=(time.perf_counter() - step_start) * 1000,
                            values_changed=null_cnt,
                        )
        elif dtype.is_numeric() and use_engine:
            # Even in non-imputable columns, normalize explicit FIX masked sentinels (-999/-9999) to None
            # when authorized by the triage engine (so sentinels never pollute stats).
            norm_mask = triage.touchable_mask(col, "masked_null", row_ids=surviving_ids)
            if norm_mask.any():
                df = df.with_columns(
                    pl.when(_mask_lit(norm_mask)).then(None).otherwise(pl.col(col)).alias(col)
                )
                
    nulls_after = int(df.null_count().sum_horizontal().item()) if (df.height > 0 and df.width > 0) else 0
    cells_after = df.height * max(1, df.width)
    comp_before = round(((cells_before - nulls_before) / cells_before) * 100.0, 2) if (original_height > 0 and original_width > 0) else 0.0
    comp_after = round(((cells_after - nulls_after) / cells_after) * 100.0, 2) if (df.height > 0 and df.width > 0) else 0.0
    report.before_after = [
        {
            "metric": "Completeness Score",
            "before": comp_before,
            "after": comp_after,
            "delta": round(comp_after - comp_before, 2),
        },
        {
            "metric": "Row Count",
            "before": original_height,
            "after": df.height,
            "delta": df.height - original_height,
        },
        {
            "metric": "Duplicate Rows Removed",
            "before": report.duplicate_rows_removed,
            "after": 0,
            "delta": -report.duplicate_rows_removed,
        },
        {
            "metric": "Non-Data Junk Rows",
            "before": report.non_data_rows_dropped,
            "after": 0,
            "delta": -report.non_data_rows_dropped,
        },
    ]

    report.timing_ms = (time.perf_counter() - start_time) * 1000
    report.finalize()

    if row_comparison is not None:
        row_comparison.update_columns(df)
    return df, report, dag

# ─── Dataset Info (Polars) ───────────────────────────────────────────────────
def get_dataset_info(df: pl.DataFrame) -> dict[str, Any]:
    if df.width == 0:
        return {
            "rows": df.height,
            "columns": [],
            "dtypes": {},
            "summary": {"statistic": []},
            "preview": [],
            "missing_values": {},
            "duplicate_rows": 0,
            "numeric_columns": [],
            "categorical_columns": [],
            "memory_usage_mb": 0.0,
        }

    # Polars reserves "statistic" for the describe() row labels.
    if "statistic" in df.columns:
        label = "_statistic"
        while label in df.columns:
            label = "_" + label
        summary_df = df.rename({"statistic": label}).describe()
        summary_dict = summary_df.to_dict(as_series=False)
        summary_dict[label], summary_dict["statistic"] = summary_dict["statistic"], summary_dict[label]
    else:
        summary_dict = df.describe().to_dict(as_series=False)

    # Convert DataFrame to dictionaries for preview
    # serialize_rows handles NaN -> None conversion which is safer for JSON
    rows = df.head(PREVIEW_ROW_COUNT)
    preview = []
    for row in rows.iter_rows(named=True):
        clean_row = {}
        for k, v in row.items():
            # Handle NaN/Inf for JSON safety
            if isinstance(v, float) and (v != v or v == float('inf') or v == float('-inf')):
                clean_row[k] = None
            else:
                clean_row[k] = v
        preview.append(clean_row)
    
    missing_per_col = {}
    for col in df.columns:
        c = df[col].null_count()
        missing_per_col[col] = {
            "count": c,
            "percentage": round(c / df.height * 100 if df.height else 0, 2)
        }

    numeric_cols = [c for c, dtype in df.schema.items() if dtype.is_numeric()]
    cat_cols = [c for c in df.columns if c not in numeric_cols]
    
    return {
        "rows": df.height,
        "columns": df.columns,
        "dtypes": {c: str(t) for c, t in df.schema.items()},
        "summary": summary_dict,
        "preview": preview,
        "missing_values": missing_per_col,
        "duplicate_rows": df.height - df.n_unique(),
        "numeric_columns": numeric_cols,
        "categorical_columns": cat_cols,
        "memory_usage_mb": round(df.estimated_size() / (1024*1024), 2)
    }


def impute_multivariate_mice(
    df: pl.DataFrame,
    numeric_cols: list[str] | None = None,
    max_iter: int = 5,
    ridge_alpha: float = 1e-3
) -> pl.DataFrame:
    """
    Multivariate Imputation by Chained Equations (MICE).
    Performs iterative linear/ridge regression to impute missing values in numeric columns,
    preserving joint feature covariances and correlations without variance deflation.
    """
    if numeric_cols is None:
        numeric_cols = [c for c, t in df.schema.items() if t in (pl.Int64, pl.Float64, pl.Int32, pl.Float32, pl.UInt64, pl.UInt32)]
        
    if len(numeric_cols) < 2 or df.height < 3:
        return df
        
    has_nulls = any(df[c].null_count() > 0 for c in numeric_cols)
    if not has_nulls:
        return df
        
    num_df = df.select([pl.col(c).cast(pl.Float64) for c in numeric_cols])
    data = num_df.to_numpy().copy()
    
    missing_masks = np.isnan(data)
    if not missing_masks.any():
        return df
        
    # Initial median imputation
    for j in range(data.shape[1]):
        col_vals = data[:, j]
        nan_mask = missing_masks[:, j]
        if nan_mask.any():
            valid_vals = col_vals[~nan_mask]
            med_val = float(np.median(valid_vals)) if len(valid_vals) > 0 else 0.0
            data[nan_mask, j] = med_val
            
    # Iterative MICE chained regression
    n_samples, n_features = data.shape
    for _ in range(max_iter):
        for j in range(n_features):
            nan_mask = missing_masks[:, j]
            if not nan_mask.any():
                continue
                
            obs_mask = ~nan_mask
            obs_count = int(obs_mask.sum())
            if obs_count < 2:
                continue
                
            feature_indices = [idx for idx in range(n_features) if idx != j]
            X_obs = data[obs_mask][:, feature_indices]
            y_obs = data[obs_mask, j]
            X_miss = data[nan_mask][:, feature_indices]
            
            # Subsample training data if very large to prevent memory ballooning
            if obs_count > 10000:
                sample_idx = np.random.choice(obs_count, size=10000, replace=False)
                X_obs = X_obs[sample_idx]
                y_obs = y_obs[sample_idx]
            
            X_obs_bias = np.c_[np.ones(X_obs.shape[0]), X_obs]
            X_miss_bias = np.c_[np.ones(X_miss.shape[0]), X_miss]
            
            XtX = X_obs_bias.T @ X_obs_bias
            reg = ridge_alpha * np.eye(XtX.shape[0])
            try:
                beta = np.linalg.solve(XtX + reg, X_obs_bias.T @ y_obs)
                y_pred = X_miss_bias @ beta
                data[nan_mask, j] = y_pred
            except Exception:
                pass
                
    imputed_exprs = [
        pl.Series(col_name, data[:, idx]).alias(col_name)
        for idx, col_name in enumerate(numeric_cols)
    ]
    del data, missing_masks
    return df.with_columns(imputed_exprs)


def sanitize_df_for_csv_export(df: pl.DataFrame) -> pl.DataFrame:
    """
    Sanitize DataFrame before CSV export to mitigate CSV Formula Injection (CWE-1236).
    Prepends a single quote (') to any string cell that starts with =, +, -, @, tab, or cr,
    preventing spreadsheet software (Excel, Calc, Sheets) from executing dangerous formulas or DDE commands.
    """
    exprs = []
    for col_name, dtype in zip(df.columns, df.dtypes):
        if dtype in (pl.Utf8, pl.String):
            sanitized = (
                pl.when(pl.col(col_name).str.contains(r"^[=+\-@\t\r]"))
                .then(pl.concat_str([pl.lit("'"), pl.col(col_name)]))
                .otherwise(pl.col(col_name))
            )
            exprs.append(sanitized.alias(col_name))
        else:
            exprs.append(pl.col(col_name))
    return df.with_columns(exprs)
