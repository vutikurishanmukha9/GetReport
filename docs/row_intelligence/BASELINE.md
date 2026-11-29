# Row Intelligence benchmark baseline

The offline benchmark uses seeded synthetic orders. It runs clean data and each of the 15 fault types independently so a detector can be measured without an unrelated fault changing the same row's verdict. No user data is used.

From `Backend/`, run:

```powershell
python -m app.services.row_intelligence_benchmark.run --seed 0 --out reports/ri_benchmark.json
```

Add `--check` to enforce the safety limits. The CLI writes the JSON report before returning a failure, and CI uploads that report even when the check fails.

- False-FIX rate is the share of rows given FIX without a ground-truth FIX label.
- PROTECT integrity compares the exact schema and row values through the real `clean_data` entry point. Duplicate records count separately.
- The report includes precision, recall, and F1 by flag code at row and cell scope. Runtime measures triage wall time. Memory reports the peak traced Python allocation and the frame's estimated storage in bytes. Native allocations are outside Python's traced peak.

## Safety findings

Seed 0 used 400 clean rows per scenario and 6,407 total rows across the 16 scenarios. The baseline ran on Windows with Python 3.12, Polars 1.37.1, and scikit-learn 1.8.0.

| Metric | Baseline | Target |
| --- | ---: | ---: |
| False-FIX rate | 99.75% (399 of 400 FIX rows) | ≤ 0.50% |
| PROTECT integrity | 100% (5,993 of 5,993 rows) | 100% |
| Structural recall for repeated headers, reconciled totals, and footers | 100% (3 of 3 faults) | ≥ 95% |
| Triage runtime across all scenarios | 66.09 seconds | Baseline for comparison |
| Peak traced Python allocation per scenario | 799,256 bytes | Baseline for comparison |

In the mixed-date scenario, the legacy detector attaches `format_date` to all 400 parseable values. An additional REVIEW flag blocks automatic edits on the injected mixed-format date, while the 399 already-standard rows receive FIX. The `format_date` flag has 0.25% precision and 100% recall. The incorrect-total scenario also received EXCLUDE instead of REVIEW.

The 80-row smoke run independently returned a nonzero status under `--check`, with a 95.18% false-FIX rate and 100% PROTECT integrity. The false-FIX cap remains 0.50%, and the PROTECT integrity target remains 100%. Phase 2 is gated on Phase 1 acceptance.

The baseline snapshots were taken from the supplied working tree, which has pending changes to the engine, its cleaning and text callers, and the date-cleaning module. Those pre-existing changes need to be present in the CI checkout to reproduce this baseline.
