"""Golden snapshots for the pre-v2 Row Intelligence engine."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import polars as pl
import pytest

from app.services.row_intelligence import ROW_ID, RowTriageConfig, triage_rows


GOLDENS = Path(__file__).with_name("goldens")
CASES = ("clean", "report_export", "formats_and_pii", "tiny", "large", "learned")


def _orders(size: int) -> pl.DataFrame:
    return pl.DataFrame({
        "order_id": [f"O{i:05d}" for i in range(size)],
        "region": [("North", "South", "West")[i % 3] for i in range(size)],
        "quantity": [i % 5 + 1 for i in range(size)],
        "amount": [100.0 + i % 31 for i in range(size)],
        "status": ["Paid"] * size,
    })


def _inputs(case: str) -> tuple[pl.DataFrame, RowTriageConfig]:
    config = RowTriageConfig(learned_enabled=False)
    if case == "tiny":
        return pl.DataFrame({"description": ["café", "東京", None, "café"]}), config
    if case == "large":
        return _orders(10_000), config
    if case == "clean":
        return _orders(40), RowTriageConfig()
    if case == "learned":
        rng = np.random.default_rng(184)
        age = rng.integers(22, 60, 480)
        experience = np.maximum(age - 24, 0)
        salary = 33_000 + experience * 2_500 + rng.normal(0, 500, len(age))
        salary[100:103] += 48_000
        return pl.DataFrame({"age": age, "experience": experience, "salary": salary}), RowTriageConfig()
    if case == "formats_and_pii":
        frame = _orders(40).with_columns(
            pl.Series("order_date", ["2024-02-16", "17/02/2024", "bad"] + ["2024-02-18"] * 37),
            pl.Series("contact_phone", ["(415) 555-0100", "invalid"] + ["4155550101"] * 38),
            pl.Series("access_token", ["synthetic"] * 39 + [None]),
            pl.Series("email", ["invalid.example"] + [f"row{i}@example.test" for i in range(1, 40)]),
        )
        return frame, config

    orders = _orders(60).cast(pl.String)
    rows = orders.rows()
    rows[5] = ("O00005", "N/A", "2", None, "Paid")
    rows[10] = ("O00010", None, None, None, None)
    rows.insert(20, (None,) * orders.width)
    rows.insert(25, tuple(orders.columns))
    rows.extend([
        ("Total", None, "180", "6000", None),
        ("Source: synthetic export", None, None, None, None),
        rows[0],
    ])
    frame = pl.DataFrame(rows, schema=orders.schema, orient="row")
    return frame.with_columns(pl.Series(ROW_ID, range(1000, 1000 + frame.height))), config


def _snapshot(case: str) -> dict[str, Any]:
    frame, config = _inputs(case)
    result = triage_rows(frame, config)
    summary = result.summary()
    summary.pop("profile", None)  # Added public fields do not change the legacy contract.
    return {
        "summary": summary,
        "roles": result.column_roles,
        "flags": [
            {
                "code": flag.code,
                "verdict": flag.verdict.value,
                "column": flag.column,
                "context_column": flag.context_column,
                "positions": np.flatnonzero(flag.mask).tolist(),
            }
            for flag in result.flags
        ],
        "severity": result.severity.tolist(),
        "explanations": {str(pos): drivers for pos, drivers in result.explanations.items()},
        "audit_schema": {name: str(dtype) for name, dtype in result.audit_frame().schema.items()},
        "audit": result.audit_frame(include_protected=True).to_dicts(),
    }


@pytest.mark.parametrize("case", CASES)
def test_legacy_contract(case: str) -> None:
    if case == "learned":
        pytest.importorskip("sklearn")
    filename = GOLDENS / f"{case}.json.gz" if case == "large" else GOLDENS / f"{case}.json"
    content = gzip.decompress(filename.read_bytes()) if case == "large" else filename.read_bytes()
    assert _snapshot(case) == json.loads(content)


if __name__ == "__main__":
    if sys.argv[1:] != ["--record"]:
        raise SystemExit("Pass --record to write the pre-v2 snapshots.")
    GOLDENS.mkdir(exist_ok=True)
    for name in CASES:
        if name == "large":
            serialized = json.dumps(_snapshot(name), separators=(",", ":"), allow_nan=False)
            (GOLDENS / f"{name}.json.gz").write_bytes(gzip.compress(serialized.encode(), mtime=0))
        else:
            serialized = json.dumps(_snapshot(name), indent=2, ensure_ascii=False, allow_nan=False)
            (GOLDENS / f"{name}.json").write_text(serialized + "\n", encoding="utf-8")
