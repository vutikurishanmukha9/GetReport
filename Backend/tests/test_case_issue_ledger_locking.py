import pytest
import polars as pl
from app.services.issue_ledger import Issue, IssueLedger, apply_remediation_with_audit

def test_issue_ledger_locking_enforcement():
    """Verify that a locked IssueLedger strictly rejects new issues and modifications."""
    ledger = IssueLedger()
    issue1 = Issue(
        id="iss_01",
        issue_type="missing_values",
        severity="high",
        column="age",
        affected_rows=15,
        affected_pct=15.0,
        description="15 missing values in age",
        suggested_fix="Impute with median",
        fix_code="df.with_columns(pl.col('age').fill_null(pl.col('age').median()))"
    )
    ledger.add_issue(issue1)
    assert len(ledger.issues) == 1
    assert ledger.approve("iss_01") is True
    assert ledger.issues[0].status == "approved"
    
    # Lock the ledger
    ledger.locked = True
    
    # Adding issue must raise ValueError
    issue2 = Issue(
        id="iss_02",
        issue_type="duplicates",
        severity="medium",
        column=None,
        affected_rows=3,
        affected_pct=3.0,
        description="3 duplicate rows",
        suggested_fix="Drop duplicates",
        fix_code="df.unique()"
    )
    with pytest.raises(ValueError, match="Cannot add issues to a locked ledger"):
        ledger.add_issue(issue2)
        
    # Modifying/approving must raise ValueError
    with pytest.raises(ValueError, match="Cannot modify a locked ledger"):
        ledger.approve("iss_01")


def test_approved_rules_record_superseded_fixes_and_keep_actual_errors():
    source = pl.DataFrame({"column_44": [None, None], "quantity": ["1", "2"]})
    rules = [
        ("drop", "column_44", "df = df.drop('column_44')", "approved"),
        ("repeat_drop", "column_44", "df = df.drop('column_44')", "approved"),
        ("cast", "quantity", "df = df.with_columns(pl.col('quantity').cast(pl.Int64))", "approved"),
        ("category", "quantity", "df = df.with_columns(pl.when(pl.col('quantity').is_in(['2'])).then(pl.lit('Other')).otherwise(pl.col('quantity')).alias('quantity'))", "approved"),
        ("trim", "quantity", "df = df.with_columns(pl.col('quantity').str.strip_chars())", "approved"),
        ("numeric", "quantity", "df = df.with_columns(pl.when(pl.col('quantity').is_in([2])).then(3).otherwise(pl.col('quantity')).alias('quantity'))", "approved"),
        ("edited", "quantity", "df = df.with_columns(pl.col('quantity').str.strip_chars())", "modified"),
    ]
    ledger = IssueLedger(issues=[
        Issue(rule_id, "format_issue", "medium", column, 1, 50, "Test rule", "Test fix", code, status=status)
        for rule_id, column, code, status in rules
    ])

    cleaned, audit = apply_remediation_with_audit(source, ledger)

    assert cleaned.to_dict(as_series=False) == {"quantity": [1, 3]}
    assert [rule["id"] for rule in audit["applied"]] == ["drop", "cast", "numeric"]
    assert [rule["id"] for rule in audit["skipped"]] == ["repeat_drop", "category", "trim"]
    assert [rule["id"] for rule in audit["failed"]] == ["edited"]
