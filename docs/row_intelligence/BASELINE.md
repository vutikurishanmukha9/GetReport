# Row Intelligence benchmark baseline

The offline benchmark uses seeded synthetic orders. It runs clean data and each of the 15 fault types independently so a detector can be measured without an unrelated fault changing the same row's verdict. No user data is used.

From `Backend/`, run:

```powershell
python -m app.services.row_intelligence_benchmark.run --seed 0 --out reports/ri_benchmark.json
```

Add `--check` to enforce the safety limits. The CLI writes the JSON report before returning a failure, and CI uploads that report even when the check fails.

- The report includes false FIX as a share of FIX rows (`false_fix_rate`) and as a share of all scanned rows (`false_fix_rate_all_rows`). The CI cap applies to the existing FIX-row rate.
- PROTECT integrity compares the exact schema and row values through the real `clean_data` entry point. Duplicate records count separately.
- The report includes precision, recall, and F1 by flag code at row and cell scope. Runtime measures triage wall time. Memory reports the peak traced Python allocation and the frame's estimated storage in bytes. Native allocations are outside Python's traced peak.

## Safety findings

Seed 0 used 400 clean rows per scenario and 6,407 total rows across the 16 scenarios. The baseline ran on Windows with Python 3.12, Polars 1.37.1, and scikit-learn 1.8.0.

| Metric | Baseline | Target |
| --- | ---: | ---: |
| False-FIX rate | 99.75% (399 of 400 FIX rows) | ≤ 0.50% |
| False FIX across all scanned rows | 6.23% (399 of 6,407 rows) | Informational |
| PROTECT integrity | 100% (5,993 of 5,993 rows) | 100% |
| Structural recall for repeated headers, reconciled totals, and footers | 100% (3 of 3 faults) | ≥ 95% |
| Triage runtime across all scenarios | 66.09 seconds | Baseline for comparison |
| Peak traced Python allocation per scenario | 799,256 bytes | Baseline for comparison |

In the mixed-date scenario, the legacy detector attaches `format_date` to all 400 parseable values. An additional REVIEW flag blocks automatic edits on the injected mixed-format date, while the 399 already-standard rows receive FIX. The `format_date` flag has 0.25% precision and 100% recall. The incorrect-total scenario also received EXCLUDE instead of REVIEW.

The 80-row smoke run independently returned a nonzero status under `--check`, with a 95.18% false-FIX rate and 100% PROTECT integrity. The false-FIX cap remains 0.50%, and the PROTECT integrity target remains 100%. Phase 2 is gated on Phase 1 acceptance.

The baseline snapshots were taken from the supplied working tree, which has pending changes to the engine, its cleaning and text callers, and the date-cleaning module. Those pre-existing changes need to be present in the CI checkout to reproduce this baseline.

## Per-cell date repair follow-up

With the date repair applied, seed 0 passed the safety check with zero false FIX decisions across both denominators (one FIX verdict and 6,407 scanned rows). All 6,392 PROTECT rows stayed intact. The date flag was issued on the single injected date cell. That row remained REVIEW because the text layer also flagged its format.

The phone case was held by the same text-format check. The sentinel case was held by a learned relationship flag on `amount`. The clean scenario emitted no flags at this seed.
