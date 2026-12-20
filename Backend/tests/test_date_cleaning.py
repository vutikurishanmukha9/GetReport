"""Tests for vectorized multi-format date cleaning across date_cleaning, auto_suggestion_engine, and clean_data."""
from datetime import date, datetime

import polars as pl

from app.services.auto_suggestion_engine import apply_suggestion, generate_comprehensive_suggestions
from app.services.data_processing import clean_data
from app.services.date_cleaning import analyze_date_column, parse_date_series
from app.services.row_intelligence import RowTriageConfig


def test_mixed_formats_epochs_excel_and_utc_parse_without_data_loss():
    raw = pl.Series(
        "order_date",
        [
            "2017-01-15",
            "2019/08/05",
            "2016-04-28T12:19:56Z",
            "2025-03-25 01:15:50",
            "01/31/2024",
            "13/06/2022",
            "07/25/18",
            "25-Jan-2022",
            "20-Sep-2020",       # Regression guard: abbreviated month with %b must never panic Polars strptime
            "March 30, 2020",
            "March 1st, 2024",
            "26.03.2020",
            "1706997671",        # Unix epoch seconds -> 2024-02-03 22:01:11 UTC
            "1433583129000",     # Unix epoch ms -> 2015-06-06 09:32:09 UTC
            "43184",             # Excel serial -> 2018-03-25
            "N/A",
            "not a date",
            "2023-00-10",
        ],
    )
    parsed, meta = parse_date_series(raw, col_name="order_date")
    assert parsed.dtype == pl.Datetime("us")
    assert meta["kind"] == "datetime"
    vals = parsed.to_list()
    assert vals[0] == datetime(2017, 1, 15, 0, 0, 0)
    assert vals[1] == datetime(2019, 8, 5, 0, 0, 0)
    assert vals[2] == datetime(2016, 4, 28, 12, 19, 56)
    assert vals[3] == datetime(2025, 3, 25, 1, 15, 50)
    assert vals[4] == datetime(2024, 1, 31, 0, 0, 0)
    assert vals[5] == datetime(2022, 6, 13, 0, 0, 0)
    assert vals[6] == datetime(2018, 7, 25, 0, 0, 0)    # 2-digit year -> 2018, never 0018
    assert vals[7] == datetime(2022, 1, 25, 0, 0, 0)
    assert vals[8] == datetime(2020, 9, 20, 0, 0, 0)
    assert vals[9] == datetime(2020, 3, 30, 0, 0, 0)
    assert vals[10] == datetime(2024, 3, 1, 0, 0, 0)
    assert vals[11] == datetime(2020, 3, 26, 0, 0, 0)
    assert vals[12] == datetime(2024, 2, 3, 22, 1, 11)
    assert vals[13] == datetime(2015, 6, 6, 9, 32, 9)
    assert vals[14] == datetime(2018, 3, 25, 0, 0, 0)
    assert vals[15] is None and vals[16] is None and vals[17] is None


def test_day_first_and_month_first_inference():
    mdy_series = pl.Series("created_at", ["01/31/2024", "02/28/2024", "06/08/2019", "03/15/2024"])
    mdy_parsed, mdy_meta = parse_date_series(mdy_series, col_name="created_at", kind="date")
    assert mdy_meta["day_first"] is False
    assert mdy_parsed.to_list() == [date(2024, 1, 31), date(2024, 2, 28), date(2019, 6, 8), date(2024, 3, 15)]

    dmy_series = pl.Series("created_at", ["13/06/2022", "22/07/2024", "06/08/2019", "25/12/2023"])
    dmy_parsed, dmy_meta = parse_date_series(dmy_series, col_name="created_at", kind="date")
    assert dmy_meta["day_first"] is True
    assert dmy_parsed.to_list() == [date(2022, 6, 13), date(2024, 7, 22), date(2019, 8, 6), date(2023, 12, 25)]


def test_clean_data_without_triage_auto_cleans_dates_and_avoids_phone_hijack():
    # Regression: 70%+ ISO strings in signup_date previously triggered _is_phone_column() and bypassed date cleaning
    df = pl.DataFrame({
        "SIGNUP_DATE": [
            "2017-01-15", "2019/08/05", "2017-08-31", "2016-04-28T12:19:56Z",
            "2023-02-17", "2018-08-07", "2020-03-16", "2021-04-30", "06/08/2019", "N/A",
        ],
        "ORDER_DATE": [
            "2025-01-30", "2023-11-22", "01/31/2024", "2025-06-19", "2023-05-09",
            "TBD", "2023-10-17", "2025-05-07 22:40:34", "13/06/2022", "2025-04-09",
        ],
        "LAST_LOGIN": [
            None, "2023-11-25 10:33:59", "1706997671", "09/07/2025", "2023-05-24 06:56:30",
            "2025-05-16 08:31:38", "2023-10-19 15:16:10", "2025-05-07 17:35:46", "19/06/2022", "2025-05-18 00:03:42",
        ],
    })

    cleaned, report, dag = clean_data(df, row_intelligence=False)
    assert cleaned["signup_date"].dtype == pl.Datetime("us")
    assert cleaned["order_date"].dtype == pl.Datetime("us")
    assert cleaned["last_login"].dtype == pl.Datetime("us")
    # Placeholders and missing values remain null — never filled with "Unknown"
    assert cleaned["signup_date"].null_count() == 1
    assert cleaned["order_date"].null_count() == 1
    assert cleaned["last_login"].null_count() == 1
    assert report.phone_numbers_cleaned == 0
    assert any(tc["column"] == "signup_date" for tc in report.type_conversions)
    assert any(n.operation == "standardize_dates" for n in dag.nodes.values())


def test_clean_data_explicit_parse_date_rule_without_params():
    df = pl.DataFrame({
        "signup_date": ["2021-10-07", "25-Jan-2022", "2016-12-17T05:21:41Z", "43184", "07/25/18", "N/A"],
        "val": [1, 2, 3, 4, 5, 6],
    })
    # Mirrors exact payload sent from UI DataHealthCheck ({action: "parse_date"} without params)
    cleaned, report, dag = clean_data(df, rules={"signup_date": {"action": "parse_date"}})
    assert cleaned["signup_date"].dtype == pl.Datetime("us")
    assert cleaned["signup_date"].null_count() == 1
    assert cleaned["signup_date"][1] == datetime(2022, 1, 25, 0, 0, 0)
    assert cleaned["signup_date"][3] == datetime(2018, 3, 25, 0, 0, 0)
    assert cleaned["signup_date"][4] == datetime(2018, 7, 25, 0, 0, 0)
    assert any(tc["column"] == "signup_date" for tc in report.type_conversions)
    assert any(n.operation == "parse_date" for n in dag.nodes.values())


def test_protected_date_column_and_numeric_id_guards():
    # Protected column must remain 100% untouched even when mixed date formats are present
    df = pl.DataFrame({
        "audit_date": ["2024-01-01", "01/31/2024", "13/06/2022", "N/A", "2024/05/01"],
        "zip_code": ["43184", "50001", "40002", "41003", "42004"],
        "amount": [10.0, 20.0, 30.0, 40.0, 50.0],
    })
    cleaned, _, _ = clean_data(df, triage_config=RowTriageConfig(protected_columns=frozenset({"audit_date"})))
    assert cleaned["audit_date"].dtype in (pl.Utf8, pl.String)
    assert cleaned["audit_date"].to_list() == df["audit_date"].to_list()
    assert analyze_date_column(df["zip_code"], col_name="zip_code")["is_date_column"] is False


def test_clean_pure_calendar_dates_yields_pl_date():
    df = pl.DataFrame({
        "order_date": ["2024/01/15", "01/31/2024", "13/06/2022", "25-Jan-2022", "March 30, 2020"],
    })
    cleaned, _, _ = clean_data(df)
    assert cleaned["order_date"].dtype == pl.Date
    assert cleaned["order_date"].to_list() == [
        date(2024, 1, 15), date(2024, 1, 31), date(2022, 6, 13), date(2022, 1, 25), date(2020, 3, 30),
    ]


def test_auto_suggestion_engine_date_detection_and_no_category_false_positives():
    df = pl.DataFrame({
        "order_date": [
            "2022/01/17", "2022-01-17", "2022/01/12", "2022-01-12", "2022/01/17",
            "2022-01-17", "2022/01/12", "2022-01-12", "25-Jan-2022", "2022-01-01 22:17:31",
        ] * 3,
    })
    sugs = generate_comprehensive_suggestions(df)
    date_sugs = [s for s in sugs if s["column"] == "order_date" and s["action"] == "parse_date"]
    cat_sugs = [s for s in sugs if s["column"] == "order_date" and s["action"] == "standardize_categories"]
    assert len(date_sugs) == 1
    assert not cat_sugs
    assert date_sugs[0]["confidence_score"] >= 90.0
    assert None not in date_sugs[0]["after_sample"]
    applied = apply_suggestion(df, date_sugs[0])
    assert applied["order_date"].dtype == pl.Datetime("us")
    assert applied["order_date"].null_count() == 0
