import json

import polars as pl
import pytest

from app.services.comparison import comparison_service
from app.services.data_processing import clean_data
from app.services.issue_ledger import Issue, IssueLedger, apply_remediation_with_audit
from app.services.report_normalizer import (
    extract_before_after_metrics,
    format_comparison_values,
    normalize_analysis_for_reports,
)
from app.services.row_comparison import RowComparison
from app.services.row_comparison_cache import cache_row_preview, load_row_preview


def approved_rule(code: str) -> Issue:
    return Issue(
        id="fixture-rule",
        issue_type="missing_values",
        severity="medium",
        column="Amount",
        affected_rows=1,
        affected_pct=25,
        description="Fixture remediation",
        suggested_fix="Apply rule",
        fix_code=code,
        status="approved",
    )


def test_row_comparison_tracks_approved_filter_edits_and_automatic_deduplication():
    original = pl.DataFrame(
        {
            "Order ID": ["A", "B", "B", "C"],
            "Amount": [None, 10.0, 10.0, 23.0],
            "Notes": [
                "customer@example.test",
                " text with spaces ",
                " text with spaces ",
                "stable",
            ],
        }
    )
    tracking = RowComparison(original)
    ledger = IssueLedger(
        issues=[approved_rule("df = df.filter(pl.col('Amount').is_not_null())")]
    )
    adjusted, _ = apply_remediation_with_audit(
        original, ledger, row_comparison=tracking
    )
    cleaned, _, _ = clean_data(
        adjusted,
        {
            "Notes": {"action": "clean_text"},
            "Amount": {"action": "cap_outliers", "params": {"lower": 0, "upper": 20}},
        },
        row_intelligence=False,
        row_comparison=tracking,
    )

    assert tracking.row_ids.tolist() == [1, 3]
    assert cleaned.columns == ["order_id", "amount", "notes"]
    preview = tracking.build_preview(cleaned)
    assert preview["removed_count"] == 2
    assert [row["source_row"] for row in preview["removed"]] == [1, 3]
    assert (
        preview["removed"][0]["reason"]
        == "Approved missing values rule removed the row"
    )
    assert preview["removed"][1]["reason"] == "Exact duplicate removed"
    assert preview["edited"][0]["source_row"] == 2
    assert preview["edited"][0]["cells"] == [
        {"column": "notes", "before": "Masked", "after": "Masked"}
    ]
    assert "customer@example.test" not in json.dumps(preview)
    assert "text with spaces" not in json.dumps(preview)


def test_reorder_only_and_ambiguous_filters_do_not_fabricate_edits():
    source = pl.DataFrame({"Amount": [10, 20, 30]})
    tracking = RowComparison(source)
    ledger = IssueLedger(
        issues=[approved_rule("df = df.sort('Amount', descending=True)")]
    )
    reordered, _ = apply_remediation_with_audit(source, ledger, row_comparison=tracking)
    assert tracking.row_ids.tolist() == [2, 1, 0]
    assert tracking.build_preview(reordered)["edited_count"] == 0

    duplicates = pl.DataFrame({"Amount": [10, 10, 20]})
    tracking = RowComparison(duplicates)
    tracking.select_rows(duplicates, duplicates.slice(1), "Removed", ordered=True)
    assert tracking.build_preview(duplicates.slice(1)) is None


def test_row_example_attributes_a_verified_cell_rule_and_masks_numeric_identifiers():
    source = pl.DataFrame({"Amount": [None, 17], "customer_id": [1234, 4567]})
    tracking = RowComparison(source)
    ledger = IssueLedger(
        issues=[approved_rule("df = df.with_columns(pl.col('Amount').fill_null(12))")]
    )
    adjusted, _ = apply_remediation_with_audit(source, ledger, row_comparison=tracking)
    preview = tracking.build_preview(adjusted)
    assert preview["edited"] == [
        {
            "source_row": 1,
            "changed_cells": 1,
            "cells": [
                {
                    "column": "Amount",
                    "before": "Missing",
                    "after": "12",
                    "rule": "Approved missing values rule applied",
                }
            ],
        }
    ]
    kept = adjusted.tail(1)
    tracking.select_rows(adjusted, kept, "Removed", ordered=True)
    preview = tracking.build_preview(kept)
    assert {
        cell["column"]: cell["before"] for cell in preview["removed"][0]["cells"]
    } == {
        "Amount": "Missing",
        "customer_id": "Masked",
    }


def test_comparison_uses_verified_schema_and_publishes_the_same_metrics_as_exports():
    before = pl.DataFrame({"Amount": [10.0, None, 10.0], "Notes": ["a", "b", "a"]})
    after = pl.DataFrame({"clean_amount": [10.0, 20.0], "was_missing": [False, True]})
    comparison = comparison_service.compare(
        before, after, column_names={"Amount": "clean_amount"}
    ).to_dict()
    assert comparison["columns"]["clean_amount"]["column_before"] == "Amount"
    assert comparison["removed_columns"] == {"Notes": "String"}
    assert comparison["added_columns"] == {"was_missing": "Boolean"}
    assert comparison["summary"]["duplicates"] == {"before": 1, "after": 0, "delta": -1}

    legacy = {
        "before_after": [{"metric": "Row Count", "before": 2, "after": 2, "delta": 0}]
    }
    metrics = extract_before_after_metrics(legacy, comparison)
    formatted = {
        metric["metric"]: format_comparison_values(metric) for metric in metrics
    }
    assert formatted["Row Count"] == ("3", "2", "-1")
    assert formatted["Completeness Score"] == ("83.33%", "100%", "+16.67 pp")
    report = normalize_analysis_for_reports(
        {"comparison_report": comparison, "cleaning_report": legacy}
    )
    assert report["cleaning_report"]["before_after"] == metrics
    assert extract_before_after_metrics(legacy) == legacy["before_after"]


@pytest.mark.asyncio
async def test_row_preview_cache_expires_and_scopes_examples_to_each_audit():
    preview = {
        "edited_count": 1,
        "edited": [{"source_row": 2}],
        "removed_count": 0,
        "removed": [],
    }
    reference = await cache_row_preview("sample-session", preview)
    assert await load_row_preview("sample-session", reference) == preview
    assert await load_row_preview("other-session", reference) is None
    assert (
        await load_row_preview("sample-session", {**reference, "expires_at": 0}) is None
    )
