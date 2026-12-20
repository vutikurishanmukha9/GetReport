from __future__ import annotations

import polars as pl
from polars.testing import assert_frame_equal

from app.services.data_processing import clean_data
from app.services.row_intelligence import RowTriageConfig, triage_rows


def test_date_repairs_leave_canonical_rows_and_column_dtype_unchanged() -> None:
    frame = pl.DataFrame({
        "order_id": ["A", "B", "C", "D", "E"],
        "order_date": ["2024-01-01", "17/02/2024", "2024-03-01", "bad", None],
    })
    config = RowTriageConfig(learned_enabled=False, text_enabled=False)
    result = triage_rows(frame, config)
    assert result.severity.tolist() == [0, 2, 0, 1, 0]
    assert result.touchable_mask("order_date", "format_date").tolist() == [False, True, False, False, False]
    cleaned, report, _ = clean_data(frame, triage_config=config)
    assert cleaned["order_date"].to_list() == [
        "2024-01-01", "2024-02-17", "2024-03-01", "bad", None,
    ]
    protected = pl.Series(result.protect_mask)
    assert_frame_equal(cleaned.filter(protected), frame.filter(protected), check_exact=True)
    assert report.type_conversions == []


def test_timestamp_repair_keeps_supported_canonical_representations() -> None:
    frame = pl.DataFrame({
        "event_timestamp": [
            "2024-05-01T10:11:12",
            "2024-05-02 10:11:12.100",
            "2024/05/03 10:11:12",
            " 2024-05-04 10:11:12 ",
        ],
    })
    result = triage_rows(frame)
    assert result.touchable_mask("event_timestamp", "format_date").tolist() == [False, False, True, True]
    cleaned, _, _ = clean_data(frame)
    assert cleaned["event_timestamp"].to_list() == [
        "2024-05-01T10:11:12",
        "2024-05-02 10:11:12.100",
        "2024-05-03 10:11:12",
        "2024-05-04 10:11:12",
    ]
