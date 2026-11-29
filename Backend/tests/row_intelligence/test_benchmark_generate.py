from __future__ import annotations

import polars as pl
from polars.testing import assert_frame_equal
import pytest

from app.services.row_intelligence import ROW_ID
from app.services.row_intelligence_benchmark.generate import FAULT_KINDS, clean_orders, inject_faults


EXPECTED = {
    "swapped_values": ("REVIEW", "type_violation", ("region", "amount")),
    "mixed_date_format": ("FIX", "format_date", ("order_date",)),
    "phone_format": ("FIX", "format_phone", ("phone",)),
    "placeholder": ("FIX", "masked_null", ("region",)),
    "sentinel": ("FIX", "masked_null", ("unit_price",)),
    "outlier": ("REVIEW", "outlier", ("unit_price",)),
    "negative_quantity": ("REVIEW", "negative_quantity", ("quantity",)),
    "chronology": ("REVIEW", "chronology_violation", ("end_date",)),
    "blank": ("EXCLUDE", "blank_row", ()),
    "header": ("EXCLUDE", "repeated_header", ()),
    "correct_total": ("EXCLUDE", "summary_row", ("order_id",)),
    "incorrect_total": ("REVIEW", "possible_summary", ("order_id",)),
    "footer": ("EXCLUDE", "footer_note", ("order_id",)),
    "exact_duplicate": ("EXCLUDE", "exact_duplicate", ()),
    "near_duplicate": ("REVIEW", "near_duplicate", ()),
}


@pytest.mark.parametrize("kind", FAULT_KINDS)
def test_fault_label_matches_injected_position(kind: str) -> None:
    clean = clean_orders(3, size=40)
    generated = inject_faults(clean, seed=0, kinds=(kind,))
    (fault,) = generated.faults
    assert (fault.verdict.value, fault.code, fault.columns) == EXPECTED[kind]
    changed = generated.frame.row(fault.position, named=True)
    before = clean.row(fault.position, named=True) if generated.frame.height == clean.height else None
    match kind:
        case "swapped_values":
            assert (changed["amount"], changed["region"]) == (before["region"], before["amount"])
        case "mixed_date_format":
            assert changed["order_date"] == before["start_date"].strftime("%d/%m/%Y")
        case "phone_format":
            assert changed["phone"] == "-" + before["phone"]
        case "placeholder":
            assert changed["region"] == "N/A"
        case "sentinel":
            assert changed["unit_price"] == -999.0
        case "outlier":
            assert changed["unit_price"] == 1_000_000.0
        case "negative_quantity":
            assert changed["quantity"] < 0
        case "chronology":
            assert changed["end_date"] < changed["start_date"]
        case "blank":
            assert all(value is None for value in changed.values())
        case "header":
            assert changed["order_id"] == "order_id"
            assert changed["amount"] == "amount"
            assert changed["quantity"] is None
        case "correct_total" | "incorrect_total":
            discrepancy = int(kind == "incorrect_total")
            assert changed["quantity"] == clean["quantity"].sum() + discrepancy
            assert float(changed["amount"]) == clean["amount"].cast(pl.Float64).sum()
        case "footer":
            assert changed["order_id"].startswith("Source:")
            assert sum(value is not None for value in changed.values()) == 1
        case "exact_duplicate":
            assert changed == clean.row(0, named=True)
        case "near_duplicate":
            source = clean.row(0, named=True)
            assert changed["description"] == source.pop("description") + " revised"
            changed.pop("description")
            assert changed == source
    if before is not None:
        assert {name for name, value in before.items() if changed[name] != value} == set(fault.columns)
    assert_frame_equal(clean, clean_orders(3, size=40))


def test_labeled_positions_are_stable_after_row_insertion() -> None:
    clean = clean_orders(10, size=40).with_row_index(ROW_ID)
    first = inject_faults(clean, seed=12)
    second = inject_faults(clean, seed=12)
    assert_frame_equal(first.frame, second.frame)
    assert first.faults == second.faults
    assert first.frame[ROW_ID].n_unique() == first.frame.height
    assert len({fault.position for fault in first.faults}) == len(FAULT_KINDS)
    labels = {fault.kind: fault for fault in first.faults}
    assert first.frame["phone"][labels["phone_format"].position].startswith("-")
    assert first.frame["region"][labels["placeholder"].position] == "N/A"
    assert first.frame["order_id"][labels["blank"].position] is None
    assert first.frame["order_id"][labels["header"].position] == "order_id"


def test_fault_injector_rejects_unknown_faults() -> None:
    with pytest.raises(ValueError, match="Unknown fault kinds"):
        inject_faults(clean_orders(0), seed=0, kinds=["nonexistent"])
