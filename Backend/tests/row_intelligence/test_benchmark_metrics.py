from __future__ import annotations

import numpy as np
import polars as pl

from app.services.row_intelligence import RowFlag, RowTriageResult, RowVerdict, triage_rows
from app.services.row_intelligence_benchmark.generate import Fault, FaultyDataset, clean_orders, inject_faults
from app.services.row_intelligence_benchmark.metrics import Evaluation
from app.services.row_intelligence_benchmark.run import safety_failures


def test_benchmark_counts_expected_codes_and_false_fixes() -> None:
    frame = pl.DataFrame({"value": ["clean", "broken", "mutated"]})
    dataset = FaultyDataset(frame, (Fault("placeholder", 1, "masked_null", RowVerdict.FIX, ("value",)),))
    result = RowTriageResult(
        row_ids=np.array([10, 20, 30]),
        flags=[RowFlag(RowVerdict.FIX, "masked_null", "value", np.array([True, True, False]))],
        severity=np.array([2, 2, 0]),
        non_imputable_columns={},
        column_roles={"value": "text"},
    )
    cleaned = pl.DataFrame({"value": [None, None, "changed while protected"]})
    counts = Evaluation()
    counts.observe(dataset, result, cleaned)
    report = counts.report()
    expected = {"true_positive": 1, "false_positive": 1, "false_negative": 0,
                "precision": 0.5, "recall": 1.0, "f1": 2 / 3}
    assert report["per_code"]["masked_null"] == expected
    assert report["per_cell_code"]["masked_null"] == expected
    assert report["false_fix_rate"] == 0.5
    assert report["rows_scanned"] == 3
    assert report["false_fix_rate_all_rows"] == 1 / 3
    assert report["protect_rows"] == 1
    assert report["protect_integrity_rate"] == 0


def test_benchmark_detects_a_missing_detector_flag() -> None:
    dataset = inject_faults(clean_orders(0, size=35), seed=0, kinds=("negative_quantity",))
    result = triage_rows(dataset.frame)
    normal = Evaluation()
    normal.observe(dataset, result, dataset.frame)
    result.flags = [flag for flag in result.flags if flag.code != "negative_quantity"]
    broken = Evaluation()
    broken.observe(dataset, result, dataset.frame)
    assert normal.report()["per_code"]["negative_quantity"]["recall"] == 1
    assert broken.report()["per_code"]["negative_quantity"]["recall"] == 0


def test_benchmark_gate_enforces_the_thresholds() -> None:
    assert safety_failures({"false_fix_rate": 0.005, "protect_integrity_rate": 1.0}) == []
    assert len(safety_failures({"false_fix_rate": 0.00501, "protect_integrity_rate": 1.0})) == 1
    assert len(safety_failures({"false_fix_rate": 0, "protect_integrity_rate": 0.99999})) == 1
