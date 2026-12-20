"""Row intelligence: which rows may the pipeline touch, and which must stay untouched."""
import random

import polars as pl
import pytest

from app.services.data_processing import clean_data
from app.services.row_intelligence import RowTriageConfig, RowVerdict, sparse_row_mask, triage_rows


def _base_rows(n=60, seed=1):
    random.seed(seed)
    return [
        {
            "order_id": f"O{i}",
            "customer": f"Cust {i % 9}",
            "region": random.choice(["N", "S", "E"]),
            "amount": float(100 + random.randint(0, 40)),
            "qty": random.randint(1, 5),
            "email": f"c{i}@x.com",
            "age": random.randint(20, 60),
        }
        for i in range(n)
    ]


@pytest.fixture
def messy_df():
    rows = _base_rows()
    rows[5]["amount"] = None                 # imputable null
    rows[6]["region"] = "N/A"                # masked placeholder
    rows[7]["amount"] = 99999.0              # legitimate-looking outlier
    rows[8]["email"] = "not-an-email"
    rows[9]["age"] = 150
    rows.insert(20, {k: None for k in rows[0]})                                  # blank row
    rows.insert(30, {k: k for k in rows[0]})                                     # repeated header
    rows.append({"order_id": "Total", "customer": None, "region": None, "amount": 6000.0,
                 "qty": 150, "email": None, "age": None})                        # total row
    rows.append({"order_id": "Source: ERP export generated 2026-09-01", "customer": None,
                 "region": None, "amount": None, "qty": None, "email": None, "age": None})  # footer
    rows.append(dict(rows[0]))                                                   # exact duplicate
    return pl.DataFrame(rows, strict=False)


def _verdicts(result):
    return {int(i): v for i, v in zip(result.audit_frame()["row_id"], result.audit_frame()["verdict"])}


def test_each_planted_row_gets_the_right_verdict(messy_df):
    r = triage_rows(messy_df)
    v = _verdicts(r)
    assert v[5] == "FIX" and v[6] == "FIX"
    assert v[7] == "REVIEW" and v[8] == "REVIEW" and v[9] == "REVIEW"
    assert v[20] == "EXCLUDE"   # blank
    assert v[30] == "EXCLUDE"   # repeated header
    assert v[62] == "EXCLUDE"   # total
    assert v[63] == "EXCLUDE"   # footer
    assert v[64] == "EXCLUDE"   # duplicate
    s = r.summary()
    assert s["verdicts"]["PROTECT"] == s["rows_scanned"] - len(v)


def test_every_row_has_exactly_one_verdict(messy_df):
    r = triage_rows(messy_df)
    assert sum(r.summary()["verdicts"].values()) == messy_df.height


def test_protect_rows_are_bit_identical_after_cleaning(messy_df):
    r = triage_rows(messy_df)
    before = messy_df.filter(pl.Series(r.protect_mask))     # by row position, not by key
    cleaned, report, _ = clean_data(messy_df, None, None, "t")
    # protected rows keep their order, so they appear in `cleaned` as the rows that were never flagged
    flagged_keys = set(messy_df.filter(pl.Series(~r.protect_mask))["order_id"].to_list())
    after = cleaned.filter(~pl.col("order_id").is_in(list(flagged_keys)))
    before = before.filter(~pl.col("order_id").is_in(list(flagged_keys)))
    assert before.height == after.height > 0
    for col in before.columns:
        assert before[col].to_list() == after[col].to_list(), f"protected rows changed in {col}"
    assert report.row_triage["verdicts"]["PROTECT"] == int(r.protect_mask.sum())


def test_non_data_rows_are_removed_and_review_rows_survive_unchanged(messy_df):
    cleaned, report, dag = clean_data(messy_df, None, None, "t")
    keys = set(cleaned["order_id"].to_list())
    assert "Total" not in keys and "order_id" not in keys
    assert not any(str(k).startswith("Source:") for k in keys)
    assert report.non_data_rows_dropped == 4        # blank, header, total, footer
    assert report.duplicate_rows_removed == 1       # still accounted by the dedupe step
    # outlier row is flagged for review, never altered
    row = cleaned.filter(pl.col("order_id") == "O7")
    assert float(row["amount"].item()) == 99999.0   # the mid-file header makes columns text; value is intact
    assert any(n.operation == "drop_non_data_rows" for n in dag.nodes.values()) if hasattr(dag, "nodes") else True


def test_fix_rows_change_only_the_flagged_cells(messy_df):
    cleaned, _, _ = clean_data(messy_df, None, None, "t")
    before = messy_df.filter(pl.col("order_id") == "O5").row(0, named=True)
    after = cleaned.filter(pl.col("order_id") == "O5").row(0, named=True)
    assert before["amount"] is None and after["amount"] is not None   # the flagged cell
    for col in before:
        if col != "amount":
            assert before[col] == after[col]


def test_sparse_row_is_not_imputed():
    rows = _base_rows(40)
    rows[10] = {**{k: None for k in rows[10]}, "order_id": "O10"}      # only the id is filled
    df = pl.DataFrame(rows, strict=False)
    assert sparse_row_mask(df)[10]
    cleaned, _, _ = clean_data(df, None, None, "t")
    row = cleaned.filter(pl.col("order_id") == "O10").row(0, named=True)
    assert row["amount"] is None and row["customer"] is None and row["age"] is None


def test_mostly_missing_column_is_never_imputed():
    rows = _base_rows(50)
    for i, r in enumerate(rows):
        if i % 2 == 0:
            r["amount"] = None                                         # 50% missing
    df = pl.DataFrame(rows, strict=False)
    r = triage_rows(df)
    assert "amount" in r.non_imputable_columns
    cleaned, report, _ = clean_data(df, None, None, "t")
    assert cleaned["amount"].null_count() == 25


def test_total_label_used_as_a_real_category_is_not_a_summary_row():
    rows = _base_rows(60)
    for i in range(0, 60, 3):
        rows[i]["customer"] = "Total Solutions Inc"                    # real company, many rows
    df = pl.DataFrame(rows, strict=False)
    r = triage_rows(df)
    assert r.cell_mask("summary_row").sum() == 0


def test_id_and_protected_columns_are_never_imputed_or_flagged():
    rows = _base_rows(40)
    rows[3]["qty"] = None
    df = pl.DataFrame(rows, strict=False)
    cfg = RowTriageConfig(protected_columns=frozenset({"qty"}))
    r = triage_rows(df, cfg)
    assert r.cell_mask("impute", "qty").sum() == 0
    assert r.cell_mask("impute", "order_id").sum() == 0


def test_clean_dataset_is_fully_protected():
    df = pl.DataFrame(_base_rows(50), strict=False)
    r = triage_rows(df)
    assert r.summary()["untouched_pct"] == 100.0
    cleaned, report, _ = clean_data(df, None, None, "t")
    assert cleaned.equals(df)
    assert report.non_data_rows_dropped == 0


def test_row_intelligence_can_be_switched_off(messy_df):
    cleaned, report, _ = clean_data(messy_df, None, None, "t", row_intelligence=False)
    assert report.row_triage == {}
    assert report.non_data_rows_dropped == 0


# ─── Learned layer: cross-column consistency ─────────────────────────────────
import sys

import numpy as np


def _people(n=3000, seed=1001, plant=True):
    rng = np.random.default_rng(seed)
    age = rng.integers(22, 60, n)
    exp = np.clip(age - 22 - rng.integers(0, 4, n), 0, None)
    dept = rng.choice(["eng", "sales", "ops"], n, p=[0.5, 0.3, 0.2])
    salary = 30000 + exp * 2500 + rng.normal(0, 2500, n) + np.where(dept == "eng", 8000, 0)
    df = pl.DataFrame({"emp_id": [f"E{i}" for i in range(n)], "age": age, "experience": exp, "salary": salary, "dept": dept})
    bad = []
    if plant:
        bad = sorted(rng.choice(n, 14, replace=False).tolist())
        a, b = bad[:7], bad[7:]
        pos = pl.int_range(pl.len())
        df = df.with_columns(
            pl.when(pos.is_in(a)).then(pl.lit(23)).otherwise(pl.col("age")).alias("age"),
            pl.when(pos.is_in(a)).then(pl.lit(20)).when(pos.is_in(b)).then(pl.lit(1)).otherwise(pl.col("experience")).alias("experience"),
            pl.when(pos.is_in(b)).then(pl.lit(95000.0)).otherwise(pl.col("salary")).alias("salary"),
        )
    return df, bad


def test_learned_layer_catches_combinations_no_single_column_rule_can_see():
    df, bad = _people()
    r = triage_rows(df, RowTriageConfig(learned_enabled=False))
    assert not (set(bad) & set(np.flatnonzero(r.severity > 0)))     # rules alone see nothing
    r = triage_rows(df)
    hit = set(np.flatnonzero(r.cell_mask("relationship_violation")))
    assert len(hit & set(bad)) >= 12                                # recall >= 12/14
    assert len(hit - set(bad)) <= 2                                 # almost no extras
    assert all(r.severity[p] == 1 for p in hit)                     # REVIEW only, never FIX or EXCLUDE


def test_learned_flags_explain_which_column_and_what_was_expected():
    df, bad = _people()
    r = triage_rows(df)
    audit = r.audit_frame().filter(pl.col("reasons").list.eval(pl.element().str.starts_with("relationship_violation")).list.any())
    assert audit.height >= 12 and audit["why"].null_count() == 0
    sample = audit["why"][0]
    print(audit["why"].to_list()[:3])
    assert "expected about" in sample and "given the rest of the row" in sample


def test_clean_structured_data_gets_no_learned_flags():
    for seed in (2001, 2002, 2003):
        df, _ = _people(seed=seed, plant=False)
        assert triage_rows(df).cell_mask("relationship_violation").sum() == 0


def test_bad_rows_do_not_teach_the_model_that_bad_is_normal():
    # planted rows share salary 95000; normal rows near that salary must not be flagged because of them
    df, bad = _people(seed=1001)
    r = triage_rows(df)
    hit = set(np.flatnonzero(r.cell_mask("relationship_violation")))
    near = set(df.with_row_index("i").filter((pl.col("salary") > 93000) & (pl.col("salary") < 97000))["i"].to_list()) - set(bad)
    assert not (hit & near)


def test_independent_columns_are_skipped_not_flagged():
    rng = np.random.default_rng(5)
    df = pl.DataFrame({"a": rng.normal(0, 1, 1000), "b": rng.normal(5, 2, 1000), "c": rng.integers(0, 100, 1000)})
    r = triage_rows(df)
    assert r.cell_mask("relationship_violation").sum() == 0
    assert set(r.learned["skipped_columns"]) == {"a", "b", "c"}


def test_small_datasets_skip_the_learned_layer_and_say_why():
    r = triage_rows(pl.DataFrame(_base_rows(100), strict=False))
    assert r.learned["ran"] is False and "too_few_rows" in r.learned["reason"]


def test_learned_layer_degrades_gracefully_without_scikit_learn(monkeypatch):
    df, _ = _people(n=600)
    monkeypatch.setitem(sys.modules, "sklearn", None)
    r = triage_rows(df)
    assert r.learned["ran"] is False and "scikit-learn" in r.learned["reason"]
    assert r.cell_mask("relationship_violation").sum() == 0           # rule layer still works


def test_learned_flags_never_change_or_drop_data():
    df, bad = _people(n=1500)
    cleaned, report, _ = clean_data(df, None, None, "t")
    assert cleaned.height == df.height                                  # nothing removed
    flagged_ids = df["emp_id"].filter(pl.Series(triage_rows(df).cell_mask("relationship_violation")))
    assert len(flagged_ids) > 0
    for col in ("age", "experience", "salary", "dept"):
        assert cleaned.filter(pl.col("emp_id").is_in(flagged_ids.implode()))[col].to_list() == df.filter(pl.col("emp_id").is_in(flagged_ids.implode()))[col].to_list()
    assert report.row_triage["learned"]["ran"] is True


def test_learned_layer_is_deterministic():
    df, _ = _people(n=1500)
    a = triage_rows(df).cell_mask("relationship_violation")
    b = triage_rows(df).cell_mask("relationship_violation")
    assert (a == b).all()


def test_learned_layer_can_be_disabled():
    df, _ = _people(n=1500)
    r = triage_rows(df, RowTriageConfig(learned_enabled=False))
    assert r.learned["ran"] is False and r.cell_mask("relationship_violation").sum() == 0


def test_missing_predictors_do_not_cause_a_flood_of_false_flags():
    rng = np.random.default_rng(7)
    n = 3000
    x = rng.normal(50, 10, n); y = 2 * x + rng.normal(0, 3, n); w = x + rng.normal(0, 2, n)
    xm, wm = x.copy(), w.copy()
    xm[rng.random(n) < 0.15] = np.nan
    wm[rng.random(n) < 0.15] = np.nan
    bad = rng.choice(n, 10, replace=False)
    y[bad] += 60
    r = triage_rows(pl.DataFrame({"x": xm, "y": y, "w": wm}))
    hit = set(np.flatnonzero(r.cell_mask("relationship_violation")))
    assert len(hit & set(bad.tolist())) >= 8
    assert len(hit - set(bad.tolist())) <= 6


# ─── Engine touchability & protection guarantees ─────────────────────────────


def test_review_outranks_fix_and_blocks_cell_mutation():
    rows = _base_rows(40)
    # Row 10 has BOTH a FIXable masked null in region AND a REVIEW age_out_of_range -> whole row must stay untouched.
    rows[10]["region"] = "N/A"
    rows[10]["age"] = 180
    # Row 11 has only a clean FIXable null -> gets mutated cleanly.
    rows[11]["amount"] = None
    df = pl.DataFrame(rows, strict=False)

    r = triage_rows(df)
    v = _verdicts(r)
    assert v[10] == "REVIEW"
    assert int(r.severity[10]) == 1
    assert r.review_mask[10] and not r.fix_mask[10]
    assert not r.can_touch(10, "region")
    assert not r.touchable_mask("region", "masked_null")[10]
    assert v[11] == "FIX"
    assert r.can_touch(11, "amount")
    assert r.touchable_mask("amount", "impute")[11]

    cleaned, _, _ = clean_data(df, None, None, "t")
    r10 = cleaned.filter(pl.col("order_id") == "O10").row(0, named=True)
    assert r10["region"] == "N/A" and r10["age"] == 180
    r11 = cleaned.filter(pl.col("order_id") == "O11").row(0, named=True)
    assert r11["amount"] is not None


def test_protected_columns_and_sensitive_pii_never_modified():
    rows = []
    for i in range(40):
        rows.append({
            "order_id": f"O{i}",
            "ssn": f"123-45-{6700 + i}",
            "api_key": f"sk_live_{i:04d}",
            "PostalCode": f"5000{i % 10}",
            "email": f"u{i}@example.com",
            "customerNote": f"note {i}",
            "amount": float(50 + i),
        })
    rows[2]["ssn"] = None
    rows[3]["api_key"] = "N/A"
    rows[4]["PostalCode"] = "N/A"
    rows[5]["email"] = "N/A"
    rows[6]["customerNote"] = "N/A"
    rows[7]["amount"] = -999.0  # numeric sentinel on touchable column -> normalized on FIX row
    df = pl.DataFrame(rows, strict=False)

    cfg = RowTriageConfig(protected_columns=frozenset({"customerNote"}))
    r = triage_rows(df, cfg)
    assert r.column_roles["ssn"] == "protected"
    assert r.column_roles["api_key"] == "protected"
    assert r.column_roles["PostalCode"] == "id"
    assert r.column_roles["email"] == "id"
    assert r.column_roles["customerNote"] == "protected"
    for untouchable in ("order_id", "ssn", "api_key", "PostalCode", "email", "customerNote"):
        assert r.is_untouchable_column(untouchable)
        assert not r.touchable_mask(untouchable).any()

    # Only row 7 (`amount=-999.0`) should be authorized for FIX mutation.
    assert _verdicts(r) == {7: "FIX"}
    assert r.touchable_mask("amount", "masked_null")[7]

    cleaned, _, _ = clean_data(df, None, None, "t", triage_config=cfg)
    assert cleaned.filter(pl.col("order_id") == "O2")["ssn"].item() is None
    assert cleaned.filter(pl.col("order_id") == "O3")["api_key"].item() == "N/A"
    assert cleaned.filter(pl.col("order_id") == "O4")["postal_code"].item() == "N/A"
    assert cleaned.filter(pl.col("order_id") == "O5")["email"].item() == "N/A"
    assert cleaned.filter(pl.col("order_id") == "O6")["customer_note"].item() == "N/A"
    assert cleaned.filter(pl.col("order_id") == "O7")["amount"].item() is not None
    assert cleaned.filter(pl.col("order_id") == "O7")["amount"].item() != -999.0


def test_numeric_id_real_total_category_and_trailing_blank_footer():
    rows = []
    for i in range(50):
        rows.append({
            "order_id": 1000 + i,
            "product": "Total Oil 5W30" if i % 5 == 0 else f"Widget {i % 7}",
            "customer": f"Cust {i % 6}",
            "amount": float(100 + i),
            "qty": 1 + (i % 4),
        })
    rows.append({"order_id": None, "product": "End of report - confidential", "customer": None, "amount": None, "qty": None})
    rows.append({"order_id": None, "product": None, "customer": None, "amount": None, "qty": None})
    df = pl.DataFrame(rows, strict=False)

    r = triage_rows(df)
    v = _verdicts(r)
    assert v == {50: "EXCLUDE", 51: "EXCLUDE"}
    assert r.cell_mask("summary_row").sum() == 0
    assert r.touchable_row_mask().sum() == 0


def test_learned_layer_skips_constant_and_binary_targets():
    rng = np.random.default_rng(42)
    n = 500
    x1 = rng.normal(10, 2, n)
    x2 = rng.normal(20, 3, n)
    binary = rng.integers(0, 2, n)
    df = pl.DataFrame({
        "zero_var": np.zeros(n),
        "is_flag": binary,
        "a": x1,
        "b": x2,
        "y1": 2.0 * x1 + x2 + rng.normal(0, 0.2, n),
        "y2": 0.5 * x1 - x2 + rng.normal(0, 0.2, n),
        "y3": x1 + 3.0 * x2 + rng.normal(0, 0.2, n),
        "y4": 4.0 * x1 + rng.normal(0, 0.2, n),
        "y5": 2.0 * x2 + rng.normal(0, 0.2, n),
        "y6": x1 + x2 + rng.normal(0, 0.2, n),
    })
    df = df.with_columns(pl.when(pl.int_range(pl.len()) == 15).then(pl.col("y6") + 80.0).otherwise(pl.col("y6")).alias("y6"))
    r = triage_rows(df)
    assert r.learned["ran"] is True
    assert r.learned["skipped_columns"]["zero_var"] == "constant_or_binary_target"
    assert r.learned["skipped_columns"]["is_flag"] == "constant_or_binary_target"
    assert "y6" in r.learned["judged_columns"]
    assert r.cell_mask("relationship_violation", "y6")[15]



def test_business_records_survive_structural_triage_and_cleaning():
    df = pl.DataFrame({
        "name": ["Total Solutions Inc", "name", "regular", "A long narrative: customer requested a callback"],
        "region": [None, "region", "East", None],
        "amount": [48, 12, 19, None],
    })
    triage = triage_rows(df)
    assert not triage.exclude_mask.any()
    cleaned, report, _ = clean_data(df, None, None, "structural-fixture")
    assert cleaned.height == df.height
    assert report.non_data_rows_dropped == 0


def test_protected_placeholder_identity_remains_a_record():
    df = pl.DataFrame({"region_code": ["NA", "EU"], "amount": [None, 1], "sales": [None, 2]})
    result = triage_rows(df)
    assert not result.exclude_mask[0]
    assert not result.can_touch(0, "region_code")


def test_disabling_footer_scan_keeps_export_notes():
    frame = pl.DataFrame({"a": ["Source: fixture"], "b": [None], "c": [None]})
    assert triage_rows(frame).exclude_mask[0]
    assert not triage_rows(frame, RowTriageConfig(footer_scan_rows=0)).exclude_mask[0]


@pytest.mark.parametrize("ids", [[1, 1], [None, 2], [0.5, 1.5]])
def test_ambiguous_source_ids_rejected(ids):
    with pytest.raises(ValueError, match="identifiers"):
        triage_rows(pl.DataFrame({"__row_id__": ids, "region": ["East", "West"]}))


def test_report_preview_matches_full_audit_across_chunk_boundary(monkeypatch):
    frame = pl.DataFrame({"__row_id__": np.arange(10000) + 25, "age": [21] * 4095 + [150] * 5905})
    result = triage_rows(frame, RowTriageConfig(dedupe_exact=False, learned_enabled=False, text_enabled=False))
    expected = result.audit_frame().head(25).to_dicts()
    assert len(expected) == 25
    monkeypatch.setattr(result, "audit_frame", lambda: pytest.fail("full audit materialized"))
    assert result.to_dict(25)["examples"] == expected
    assert result.to_dict(0)["examples"] == []
    with pytest.raises(ValueError, match="integer"):
        result.touchable_row_mask(row_ids=np.array([25.8]))


def test_learned_quality_gate_counts_systematic_bias():
    from app.services.row_intelligence import _r2
    observations = np.array([1., 2., 3., 4.])
    assert _r2(observations, np.zeros(4)) == 1
    # Every prediction overestimates by two units; the sample mean predicts better.
    assert _r2(observations, np.full(4, -2.)) == pytest.approx(-2.2)


def test_missing_pattern_calibration_matches_reference():
    from app.services.row_intelligence import _robust_sigma, _scaled_residuals
    rng = np.random.default_rng(81)
    features = rng.normal(size=(800, 5))
    features[rng.random(features.shape) < .35] = np.nan
    residuals = rng.normal(size=800)
    fit = rng.random(800) > .15
    cfg = RowTriageConfig(learned_min_group=20)
    expected_scale = np.full(800, 2.)
    masks = np.isnan(features)
    for pattern in np.unique(masks, axis=0):
        members = (masks == pattern).all(axis=1)
        training = members & fit
        if training.sum() >= cfg.learned_min_group:
            expected_scale[members] = _robust_sigma(residuals[training]) or 2.
    np.testing.assert_allclose(_scaled_residuals(residuals, features, 2., cfg, fit),
                               np.abs(residuals) / expected_scale)


def test_summary_evidence_changes_action_for_same_label():
    frame = pl.DataFrame({
        "label": ["A", "B", "Total", "C", "D", "Total"],
        "units": [2, 3, 5, 4, 1, 5], "sales": [10, 14, 24, 10, 20, 99],
    })
    result = triage_rows(frame)
    assert result.exclude_mask.tolist() == [False, False, True, False, False, False]
    assert result.cell_mask("possible_summary")[5] and result.review_mask[5]
    cleaned, _, _ = clean_data(frame)
    assert cleaned.filter(pl.col("label") == "Total")["sales"].to_list() == [99]


def test_comment_footer_is_a_reviewable_record():
    frame = pl.DataFrame({"ticket_id": [1, None], "comment": ["ticket opened", "Note: refund promised"],
                          "amount": [17, None]})
    result = triage_rows(frame)
    assert result.cell_mask("possible_footer")[1] and result.review_mask[1]
    assert clean_data(frame)[0].height == 2


def test_duplicate_policy_is_enforced_on_original_records():
    frame = pl.DataFrame({"label": ["A", " A", "B", "B"], "qty": [2, 2, 5, 5]})
    rules = {"label": {"action": "clean_text"}}
    clean, report, _ = clean_data(frame, rules)
    assert clean["label"].to_list() == ["A", "A", "B"]
    assert report.duplicate_rows_removed == 1
    for options, cfg in [({**rules, "skip_duplicates": True}, None),
                         (rules, RowTriageConfig(dedupe_exact=False))]:
        clean, report, _ = clean_data(frame, options, triage_config=cfg)
        assert clean.height == 4 and report.row_triage["verdicts"]["EXCLUDE"] == 0


def test_upload_inspection_preserves_minorities_and_identifiers(tmp_path):
    from app.services.data_processing import load_dataframe, inspect_dataset
    path = tmp_path / "orders.csv"
    path.write_text("order_id,region_code,amount\n" +
                    "".join(f"{i:05d},NA,{i + 200}\n" for i in range(150)) +
                    "00999,NA,awaiting approval\n01000,NA,99999\n")
    frame = load_dataframe(str(path), preserve_values=True)
    assert frame["order_id"][0] == "00000" and frame["region_code"][0] == "NA"
    assert frame["amount"][-2:].to_list() == ["awaiting approval", "99999"]
    review = inspect_dataset(frame)["row_triage"]
    assert review["by_reason"]["type_violation"] == 1
    cleaned, _, _ = clean_data(frame)
    assert cleaned["amount"][-2:].to_list() == ["awaiting approval", "99999"]


def test_otherwise_fixable_date_and_phone_stay_intact_on_review_row():
    frame = pl.DataFrame({"age": [22, 25, 180, 40], "phone": ["-5551112222"] * 4,
                          "order_date": ["2024-01-01", "02/02/2024", "03/03/2024", "2024-04-04"]})
    r = triage_rows(frame)
    assert r.review_mask[2] and not r.touchable_mask("phone", "format_phone")[2]
    clean, _, _ = clean_data(frame)
    assert clean["phone"][2] == "-5551112222" and clean["phone"][0] == "5551112222"
    assert clean["order_date"].to_list() == [
        "2024-01-01", "2024-02-02", "03/03/2024", "2024-04-04",
    ]


def test_group_specific_missingness_blocks_unjustified_imputation():
    types = ["sale"] * 6 + ["refund"] * 34
    amounts = [None] * 6 + [float(i) for i in range(34)]
    amounts[19] = None  # isolated missing refund in the normally populated group
    df = pl.DataFrame({"record_id": range(40), "transaction_type": types, "refund_amount": amounts})
    triage = triage_rows(df)
    assert triage.cell_mask("contextual_missingness", "refund_amount").sum() == 6
    assert triage.review_mask[:6].all()
    assert triage.touchable_mask("refund_amount", "impute")[19]
    cleaned, _, _ = clean_data(df)
    assert cleaned["refund_amount"][:6].null_count() == 6
    assert cleaned["refund_amount"][19] is not None
