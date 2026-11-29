# Row Intelligence path mapping

Paths are relative to the repository root.

| PRD path or component | Repository path at the Phase 0 baseline |
| --- | --- |
| `app/services/row_intelligence/` and its public API | `Backend/app/services/row_intelligence.py`. The `app.services.row_intelligence` import path is already in use. |
| `detectors/structural.py`, `sparse.py`, `columns.py`, and `chronology.py` | Inline checks in `Backend/app/services/row_intelligence.py`. Dates delegate to `Backend/app/services/date_cleaning.py`. |
| `detectors/learned.py` and `detectors/text.py` | `_learned_layer` and `_run_layer` in the engine. The text implementation is in `Backend/app/services/text_intelligence.py`. |
| Full cleaning run for PROTECT integrity | `Backend/app/services/data_processing.py`, entry point `clean_data`. |
| PII detection | `Backend/app/services/pii_guard.py`, called from the engine's `_apply_pii_protection`. |
| `tests/row_intelligence/` | `Backend/tests/row_intelligence/` for new PRD tests. Existing coverage remains in `Backend/tests/test_row_intelligence.py`, `Backend/tests/test_text_intelligence.py`, and `Backend/tests/test_date_cleaning.py`. |
| `app/services/row_intelligence/benchmark/` | Phase 1 uses `Backend/app/services/row_intelligence_benchmark/` while the engine is a standalone module. Phase 2 moves the harness into the engine package and enables the PRD's final CLI path. Both commands run from `Backend/`. |
| Other new engine subpackages | Under `Backend/app/services/row_intelligence/` when introduced. |
| CI | `.github/workflows/ci.yml`; the backend job runs from `Backend/`. |
| `docs/row_intelligence/` | `docs/row_intelligence/` at the repository root. |

During the package migration, keep `_parse_numeric_text` available at the existing import path because `Backend/app/tasks_arq.py` imports it directly. The text companion and existing tests also import helpers from the engine.
