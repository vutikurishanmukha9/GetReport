# Row Intelligence decision log

## Phase 0

- Capture the pre-v2 behavior from the current worktree. The engine and cleaning pipeline already have local changes relative to Git HEAD. Keep the snapshots tied to the behavior present at the start of this work.
- Use synthetic fixtures for the baseline. They cover clean data, export artifacts, phone and date formats, protected fields, learned anomalies, and 10,000 rows. The large audit snapshot is gzip-compressed and compares every row.
- Compare PROTECT integrity through the real cleaning entry point using a unique synthetic record key. Input column names already follow the cleaning pipeline's naming convention so the assertion checks exact schema and values through cleaning.
- Hypothesis, Polars, NumPy, and scikit-learn were already available in the repository environment. Phase 0 adds no dependencies.
- INV-11's confidence-threshold property is deferred until T4.2 introduces the threshold. INV-10's persistence assertion follows the introduction of the feedback store in T6.1. The legacy suite exercises the offline and protected-value logging behavior now.
- Use synthetic data for the initial benchmark corpus. Adding real data requires a dataset explicitly approved for this purpose.

### Existing invariant failures

- **INV-6.** Imputing a missing integer measure can widen the entire column from `Int64` to `Float64`, including intact values belonging to PROTECT records. Hypothesis found this with four rows and one missing value. A strict expected-failure regression captures the integer case, and the generated integrity property still checks exact schema and values for floating-point measures.
- **INV-7.** The optional-layer transaction copies the flag list but shares the existing flags' arrays. A failing layer that changes a mask in place can leak that change. The test suite checks rollback for append-only layers and records the in-place mutation case as a strict expected failure.

## Phase 1

- Score a date cell as an expected FIX only when the injected value departs from the clean source format. A mixed-format column does not itself justify editing rows whose dates are already in the source format.
- Score an incorrect summary total as REVIEW because its values do not reconcile with the detail records.
- Measure the legacy behavior before changing detectors. The benchmark job enforces the published safety targets, so a baseline outside those targets fails visibly and retains its report.
