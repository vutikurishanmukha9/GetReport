"""Seeded, labeled faults for the Row Intelligence benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from random import Random
from typing import Any, Iterable

import polars as pl

from app.services.row_intelligence import ROW_ID, RowVerdict


@dataclass(frozen=True)
class Fault:
    kind: str
    position: int
    code: str
    verdict: RowVerdict
    columns: tuple[str, ...] = ()


@dataclass(frozen=True)
class FaultyDataset:
    frame: pl.DataFrame
    faults: tuple[Fault, ...]


_CELL_FAULTS = {
    "swapped_values": ("type_violation", RowVerdict.REVIEW, ("region", "amount")),
    "mixed_date_format": ("format_date", RowVerdict.FIX, ("order_date",)),
    "phone_format": ("format_phone", RowVerdict.FIX, ("phone",)),
    "placeholder": ("masked_null", RowVerdict.FIX, ("region",)),
    "sentinel": ("masked_null", RowVerdict.FIX, ("unit_price",)),
    "outlier": ("outlier", RowVerdict.REVIEW, ("unit_price",)),
    "negative_quantity": ("negative_quantity", RowVerdict.REVIEW, ("quantity",)),
    "chronology": ("chronology_violation", RowVerdict.REVIEW, ("end_date",)),
}
_ROW_FAULTS = {
    "blank": ("blank_row", RowVerdict.EXCLUDE, ()),
    "header": ("repeated_header", RowVerdict.EXCLUDE, ()),
    "correct_total": ("summary_row", RowVerdict.EXCLUDE, ("order_id",)),
    "incorrect_total": ("possible_summary", RowVerdict.REVIEW, ("order_id",)),
    "footer": ("footer_note", RowVerdict.EXCLUDE, ("order_id",)),
    "exact_duplicate": ("exact_duplicate", RowVerdict.EXCLUDE, ()),
    "near_duplicate": ("near_duplicate", RowVerdict.REVIEW, ()),
}
FAULT_KINDS = (*_CELL_FAULTS, *_ROW_FAULTS)


def clean_orders(seed: int, size: int = 400) -> pl.DataFrame:
    rng = Random(seed)
    start = date(2023, 1, 13)
    days = [start + timedelta(days=i) for i in range(size)]
    prices = [rng.randint(20, 100) for _ in days]
    quantities = [rng.randint(1, 8) for _ in days]
    return pl.DataFrame({
        "order_id": [f"ORDER-{i:06}" for i in range(size)],
        "description": [f"Network equipment shipment batch {i:06}" for i in range(size)],
        "region": [("North", "South", "West")[i % 3] for i in range(size)],
        "quantity": quantities,
        "unit_price": [float(price) for price in prices],
        "amount": [str(qty * price) for qty, price in zip(quantities, prices)],
        "order_date": [day.isoformat() for day in days],
        "start_date": days,
        "end_date": [day + timedelta(days=rng.randint(1, 4)) for day in days],
        "phone": [f"415555{i:04}" for i in range(size)],
    })


def inject_faults(
    clean: pl.DataFrame, *, seed: int, kinds: Iterable[str] = FAULT_KINDS
) -> FaultyDataset:
    """Inject the requested faults into a clean order-shaped frame.

    Labels are positions in the final output; the input is never mutated. Extra
    columns are preserved and left null in synthetic structural rows.
    """
    selected = tuple(dict.fromkeys(kinds))
    unknown = set(selected).difference(FAULT_KINDS)
    if unknown:
        raise ValueError(f"Unknown fault kinds: {sorted(unknown)}")
    if not selected:
        return FaultyDataset(clean.clone(), ())
    required = {
        "order_id": pl.String, "description": pl.String, "region": pl.String,
        "quantity": pl.Int64, "unit_price": pl.Float64, "amount": pl.String,
        "order_date": pl.String, "start_date": pl.Date, "end_date": pl.Date, "phone": pl.String,
    }
    if mismatched := [name for name, dtype in required.items() if clean.schema.get(name) != dtype]:
        raise ValueError(f"Fault injection requires the clean order schema: {mismatched}")
    cell_kinds = [kind for kind in _CELL_FAULTS if kind in selected]
    if clean.height < len(cell_kinds) + 3:
        raise ValueError("Too few clean records for the requested faults")

    rng = Random(seed)
    rows = clean.to_dicts()
    labeled: list[tuple[dict[str, Any], str | None]] = [(row.copy(), None) for row in rows]
    targets = rng.sample(range(1, clean.height - 1), len(cell_kinds))
    for kind, position in zip(cell_kinds, targets):
        row, _ = labeled[position]
        if kind == "swapped_values":
            row["region"], row["amount"] = row["amount"], row["region"]
        elif kind == "mixed_date_format":
            row["order_date"] = date.fromisoformat(row["order_date"]).strftime("%d/%m/%Y")
        elif kind == "phone_format":
            row["phone"] = "-" + row["phone"]
        elif kind == "placeholder":
            row["region"] = "N/A"
        elif kind == "sentinel":
            row["unit_price"] = -999.0
        elif kind == "outlier":
            row["unit_price"] = 1_000_000.0
        elif kind == "negative_quantity":
            row["quantity"] = -7
        elif kind == "chronology":
            row["end_date"] = row["start_date"] - timedelta(days=2)
        labeled[position] = row, kind

    source = rows[0]
    header = {name: name for name, dtype in clean.schema.items() if dtype == pl.String}
    records = [row for row, _ in labeled]
    total = {
        "order_id": "Total",
        "quantity": sum(row["quantity"] for row in records),
        "unit_price": sum(row["unit_price"] for row in records),
        "amount": str(sum(int(row["amount"]) for row in records if row["amount"].isdigit())),
    }
    row_faults = {
        "blank": {},
        "header": header,
        "correct_total": total,
        "incorrect_total": {**total, "order_id": "Subtotal", "quantity": total["quantity"] + 1},
        "footer": {"order_id": "Source: synthetic order export"},
        "exact_duplicate": source.copy(),
        "near_duplicate": {**source, "description": source["description"] + " revised"},
    }
    next_id = int(clean[ROW_ID].max()) + 1 if ROW_ID in clean.columns else None
    for kind, row in row_faults.items():
        if kind not in selected:
            continue
        if next_id is not None:
            row[ROW_ID] = next_id
            next_id += 1
        if kind in {"blank", "header"}:
            labeled.insert(len(labeled) // 2, (row, kind))
        else:
            labeled.append((row, kind))
    faults = []
    for position, (_, kind) in enumerate(labeled):
        if kind is not None:
            code, verdict, columns = (_CELL_FAULTS | _ROW_FAULTS)[kind]
            faults.append(Fault(kind, position, code, verdict, columns))
    return FaultyDataset(
        pl.DataFrame([row for row, _ in labeled], schema=clean.schema),
        tuple(faults),
    )
