"""Run the offline Row Intelligence benchmark and write a JSON report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
import tracemalloc
from typing import Any

from app.services.data_processing import clean_data
from app.services.row_intelligence import RowTriageConfig, triage_rows

from .generate import FAULT_KINDS, clean_orders, inject_faults
from .metrics import Evaluation


def safety_failures(report: dict[str, Any]) -> list[str]:
    failures = []
    if report["false_fix_rate"] > 0.005:
        failures.append(f"False-FIX rate {report['false_fix_rate']:.2%} exceeds 0.50%.")
    if report["protect_integrity_rate"] != 1.0:
        failures.append(f"PROTECT integrity {report['protect_integrity_rate']:.2%} falls below 100%.")
    return failures


def run_benchmark(seed: int, rows: int = 400) -> dict[str, Any]:
    clean = clean_orders(seed, rows)
    config = RowTriageConfig(random_state=seed)
    evaluation = Evaluation()
    scenarios = []
    for kind in ("clean", *FAULT_KINDS):
        dataset = inject_faults(clean, seed=seed, kinds=() if kind == "clean" else (kind,))
        start = perf_counter()
        result = triage_rows(dataset.frame, config)
        runtime_ms = (perf_counter() - start) * 1000
        tracemalloc.start()
        try:
            triage_rows(dataset.frame, config)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        cleaned, _, _ = clean_data(dataset.frame, triage_config=config)
        evaluation.observe(dataset, result, cleaned)
        scenarios.append({
            "name": kind,
            "rows": dataset.frame.height,
            "triage_ms": round(runtime_ms, 3),
            "peak_python_bytes": peak,
            "frame_bytes": dataset.frame.estimated_size(),
        })
    return {
        "seed": seed,
        "input_rows_per_scenario": rows,
        "scenarios": scenarios,
        "triage_total_ms": round(sum(case["triage_ms"] for case in scenarios), 3),
        "peak_python_bytes": max(case["peak_python_bytes"] for case in scenarios),
        **evaluation.report(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rows", type=int, default=400, help="Clean rows per scenario")
    parser.add_argument("--out", type=Path, default=Path("reports/ri_benchmark.json"))
    parser.add_argument("--check", action="store_true", help="Check the PRD safety thresholds")
    args = parser.parse_args()
    if args.rows < 4:
        parser.error("--rows must be at least 4")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")
    report = run_benchmark(args.seed, args.rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Benchmark saved to {args.out}")
    if args.check:
        failures = safety_failures(report)
        for failure in failures:
            print(failure)
        return int(bool(failures))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
