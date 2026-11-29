"""Safety properties shared by the legacy and v2 engines."""

from __future__ import annotations

import logging
import socket

import numpy as np
import polars as pl
from hypothesis import example, given, settings, strategies as st
from polars.testing import assert_frame_equal
import pytest

from app.services import row_intelligence as ri
from app.services.data_processing import clean_data


@st.composite
def records(draw: st.DrawFn) -> pl.DataFrame:
    values = draw(st.lists(st.tuples(
        st.one_of(st.none(), st.integers(-3, 10)),
        st.sampled_from([None, "North", "NA", "South", "café"]),
        st.sampled_from([None, -999, 1, 2, 3]),
        st.sampled_from([None, "pending", "Paid"]),
    ), max_size=40))
    return pl.DataFrame(
        [(f"O{i:04d}", f"PRIVATE-ROW-{i}", *row) for i, row in enumerate(values)],
        schema={"order_id": pl.String, "password": pl.String, "quantity": pl.Int64,
                "region": pl.String, "amount": pl.Int64, "status": pl.String},
        orient="row",
    )


@settings(max_examples=35, deadline=None)
@given(frame=records(), explicit_ids=st.booleans())
def test_triage_safety_properties(frame: pl.DataFrame, explicit_ids: bool) -> None:
    if explicit_ids:
        frame = frame.with_columns(pl.Series(ri.ROW_ID, range(100, 100 + frame.height), dtype=pl.Int64))
    before = frame.clone()
    cfg = ri.RowTriageConfig()
    result = ri.triage_rows(frame, cfg)
    repeat = ri.triage_rows(frame, cfg)
    assert_frame_equal(frame, before, check_exact=True)  # INV-1
    assert_frame_equal(result.audit_frame(True), repeat.audit_frame(True))  # INV-8
    assert result.summary() == repeat.summary()
    np.testing.assert_array_equal(result.severity, repeat.severity)
    np.testing.assert_array_equal(
        result.row_ids, np.arange(100 if explicit_ids else 0, (100 if explicit_ids else 0) + frame.height)
    )
    for flag in result.flags:
        if flag.verdict is ri.RowVerdict.FIX and flag.code in {"impute", "masked_null", "format_date"}:
            assert flag.column not in result.untouchable_columns  # INV-2
        if flag.verdict is ri.RowVerdict.REVIEW:
            assert not (flag.mask & result.fix_mask).any()  # INV-3
    assert not (result.exclude_mask & result.touchable_row_mask()).any()  # INV-4
    assert not (ri.sparse_row_mask(frame, cfg) & result.fix_mask).any()  # INV-5
    for column in frame.columns:
        assert not (result.exclude_mask & result.touchable_mask(column)).any()


@settings(max_examples=20, deadline=None)
@given(frame=records())
def test_protected_rows_survive_cleaning(frame: pl.DataFrame) -> None:
    # The legacy imputer can widen integer columns, covered by the separate regression below.
    _assert_protect_integrity(frame.with_columns(pl.col("amount", "quantity").cast(pl.Float64)))


def _assert_protect_integrity(frame: pl.DataFrame) -> None:
    cfg = ri.RowTriageConfig()
    result = ri.triage_rows(frame, cfg)
    expected = frame.filter(pl.Series(result.protect_mask))
    cleaned, _, _ = clean_data(frame, triage_config=cfg)
    actual = cleaned.filter(pl.col("order_id").is_in(expected["order_id"].implode()))
    assert_frame_equal(actual, expected, check_exact=True)  # INV-6


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="INV-6: legacy imputation widens an integer column")
def test_protected_rows_retain_integer_dtype_during_neighbor_imputation() -> None:
    frame = pl.DataFrame({
        "order_id": ["O0000", "O0001", "O0002", "O0003"],
        "password": ["synthetic"] * 4,
        "quantity": [None] * 4,
        "region": [None] * 4,
        "amount": [None, 1, 1, 1],
        "status": ["pending", None, None, None],
    })
    _assert_protect_integrity(frame)


@settings(max_examples=15, deadline=None)
@given(frame=records())
def test_optional_layer_rolls_back_appended_flags(frame: pl.DataFrame) -> None:
    mask = np.ones(frame.height, dtype=bool)
    flags = [ri.RowFlag(ri.RowVerdict.REVIEW, "before", None, mask)]
    explanations = {0: [{"note": "original"}]}

    def fail(work_flags: list[ri.RowFlag], work_explanations: dict[int, list[dict[str, str]]]) -> None:
        work_flags.append(ri.RowFlag(ri.RowVerdict.EXCLUDE, "new", None, mask))
        work_explanations[0][0]["note"] = "changed"
        raise ValueError("synthetic layer failure")

    assert ri._run_layer("synthetic", fail, flags, explanations)["reason"] == "error"
    assert [flag.code for flag in flags] == ["before"]
    assert explanations == {0: [{"note": "original"}]}  # INV-7


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="INV-7: legacy rollback copies only the flag list")
def test_optional_layer_rolls_back_mask_mutation() -> None:
    flags = [ri.RowFlag(ri.RowVerdict.REVIEW, "before", None, np.array([True, False]))]

    def fail(work_flags: list[ri.RowFlag], work_explanations: dict[int, list[dict[str, str]]]) -> None:
        work_flags[0].mask[:] = False
        raise ValueError("synthetic layer failure")

    assert ri._run_layer("synthetic", fail, flags, {})["reason"] == "error"
    np.testing.assert_array_equal(flags[0].mask, [True, False])


def test_public_contract() -> None:
    assert ri.ROW_ID == "__row_id__"
    assert {verdict.value for verdict in ri.RowVerdict} == {"PROTECT", "REVIEW", "FIX", "EXCLUDE"}
    cfg = ri.RowTriageConfig()
    assert cfg.dedupe_exact and cfg.learned_enabled and cfg.text_enabled
    assert cfg.learned_min_rows == 300
    frame = pl.DataFrame({"x": ["a", "a", None]})
    result = ri.triage_rows(frame, cfg)
    assert isinstance(result, ri.RowTriageResult)
    assert all(isinstance(flag, ri.RowFlag) for flag in result.flags)
    assert result.severity.tolist() == [0, 3, 3]
    assert not ri.sparse_row_mask(frame, cfg).any()  # INV-9


def test_offline_and_protected_values_private(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def deny_network(*args: object, **kwargs: object) -> None:
        pytest.fail("Row Intelligence attempted a network connection")

    monkeypatch.setattr(socket, "create_connection", deny_network)
    monkeypatch.setattr(socket, "getaddrinfo", deny_network)
    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(socket.socket, "connect_ex", deny_network)
    caplog.set_level(logging.INFO)
    private = "PRIVATE-FIXTURE-do-not-record-9d847d"
    frame = pl.DataFrame({
        "order_id": [f"O{i}" for i in range(320)],
        "password": [private] * 320,
        "amount": [float(i % 43) for i in range(320)],
        "region": [("North", "South")[i % 2] for i in range(320)],
    })
    result = ri.triage_rows(frame)
    assert "password" in result.protected_columns
    assert private not in caplog.text
    assert private not in repr(result.to_dict())  # INV-10, feedback assertions follow FR-8.


@settings(max_examples=15, deadline=None)
@given(missing_at=st.integers(0, 29))
@example(missing_at=0)
def test_increasing_fix_confidence_cannot_authorize_new_repairs(missing_at: int) -> None:
    if "min_confidence_for_fix" not in ri.RowTriageConfig.__dataclass_fields__:
        pytest.skip("INV-11 needs the T4.2 confidence field.")
    frame = pl.DataFrame({
        "order_id": [f"O{i}" for i in range(30)],
        "quantity": [i % 7 + 1 for i in range(30)],
        "amount": [None if i == missing_at else float(i + 20) for i in range(30)],
    })
    default = ri.triage_rows(frame)
    strict = ri.triage_rows(frame, ri.RowTriageConfig(min_confidence_for_fix=1.0))
    assert not (strict.fix_mask & ~default.fix_mask).any()  # INV-11
