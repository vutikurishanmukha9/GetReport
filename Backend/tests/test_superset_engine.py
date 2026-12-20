"""
Unit Tests for Apache Superset Native In-Memory Analytics Engine (superset_engine.py).
Tests type mapping, dataset introspection, ad-hoc filters, temporal bucketing,
and ECharts configuration generation for all enterprise chart types.
"""

from datetime import datetime, date
import math
import pytest
import polars as pl

from app.services.superset_engine import (
    SupersetEngine,
    SupersetExploreQuery,
    ExploreFilter,
    GenericDataType,
    map_polars_to_superset_dtype,
    _sanitize_for_json,
    SUPERSET_COLOR_PALETTES,
)


@pytest.fixture
def sample_df():
    """Generates a representative analytical dataset with temporal, numeric, and categorical columns."""
    return pl.DataFrame({
        "order_id": list(range(1, 101)),
        "order_date": [
            date(2026, 1, 1 + (i % 25)) if i < 50 else date(2026, 2, 1 + (i % 25))
            for i in range(100)
        ],
        "category": (["Electronics", "Apparel", "Home Goods", "Automotive"] * 25),
        "region": (["North", "South", "East", "West", "Central"] * 20),
        "revenue": [round(15.5 * (i + 1) + (i % 7) * 3.2, 2) for i in range(100)],
        "units": [(i % 12) + 1 for i in range(100)],
        "discount": [0.05 if i % 2 == 0 else 0.15 for i in range(100)],
        "notes": [f"Order note {i}" if i % 5 != 0 else None for i in range(100)],
    })


@pytest.fixture
def mock_engine(sample_df, monkeypatch):
    """Instantiates SupersetEngine with mocked dataset resolution."""
    engine = SupersetEngine()
    monkeypatch.setattr(engine, "resolve_dataset_df", lambda task_id: sample_df)
    return engine


# ─── 1. Type Mapping & Sanitization Tests ────────────────────────────────────

def test_type_mapping():
    assert map_polars_to_superset_dtype(pl.Int32) == GenericDataType.NUMERIC
    assert map_polars_to_superset_dtype(pl.Float64) == GenericDataType.NUMERIC
    assert map_polars_to_superset_dtype(pl.Date) == GenericDataType.TEMPORAL
    assert map_polars_to_superset_dtype(pl.Datetime) == GenericDataType.TEMPORAL
    assert map_polars_to_superset_dtype(pl.Boolean) == GenericDataType.BOOLEAN
    assert map_polars_to_superset_dtype(pl.String) == GenericDataType.STRING


def test_sanitize_for_json():
    assert _sanitize_for_json(None) is None
    assert _sanitize_for_json(float("nan")) is None
    assert _sanitize_for_json(float("inf")) is None
    assert _sanitize_for_json(12.3456) == 12.35
    assert _sanitize_for_json(100) == 100
    assert _sanitize_for_json("Electronics") == "Electronics"


# ─── 2. Schema Introspection Tests ───────────────────────────────────────────

def test_introspect_dataset(mock_engine):
    meta = mock_engine.introspect_dataset("test_task_123")
    assert meta["task_id"] == "test_task_123"
    assert meta["total_rows"] == 100
    assert meta["total_columns"] == 8
    assert "revenue" in meta["numeric_columns"]
    assert "units" in meta["numeric_columns"]
    assert "category" in meta["categorical_columns"]
    assert "order_date" in meta["temporal_columns"]
    assert "day" in meta["time_grains"]

    # Check sample values in column metadata
    cat_col = next(c for c in meta["columns"] if c["name"] == "category")
    assert len(cat_col["sample_values"]) <= 10
    assert "Electronics" in cat_col["sample_values"]


# ─── 3. Ad-Hoc Filter Engine Tests ───────────────────────────────────────────

def test_apply_filters_equality(mock_engine, sample_df):
    filters = [ExploreFilter(column="category", operator="eq", value="Electronics")]
    filtered = mock_engine._apply_filters(sample_df, filters)
    assert len(filtered) == 25
    assert (filtered["category"] == "Electronics").all()


def test_apply_filters_comparison(mock_engine, sample_df):
    filters = [ExploreFilter(column="units", operator="gt", value=10)]
    filtered = mock_engine._apply_filters(sample_df, filters)
    assert (filtered["units"] > 10).all()


def test_apply_filters_in_list(mock_engine, sample_df):
    filters = [ExploreFilter(column="region", operator="in", value=["North", "South"])]
    filtered = mock_engine._apply_filters(sample_df, filters)
    assert len(filtered) == 40
    assert set(filtered["region"].unique().to_list()) == {"North", "South"}


def test_apply_filters_nulls(mock_engine, sample_df):
    filters = [ExploreFilter(column="notes", operator="is_null", value=None)]
    filtered = mock_engine._apply_filters(sample_df, filters)
    assert len(filtered) == 20
    assert filtered["notes"].is_null().all()


# ─── 4. Temporal Bucketing Tests ─────────────────────────────────────────────

def test_temporal_bucketing_month(mock_engine, sample_df):
    df_bucketed = mock_engine._apply_temporal_bucketing(sample_df, "order_date", "month")
    unique_dates = df_bucketed["order_date"].unique().to_list()
    assert len(unique_dates) == 2
    assert "2026-01-01" in unique_dates
    assert "2026-02-01" in unique_dates


def test_temporal_bucketing_week(mock_engine, sample_df):
    df_bucketed = mock_engine._apply_temporal_bucketing(sample_df, "order_date", "week")
    unique_dates = df_bucketed["order_date"].unique().to_list()
    assert len(unique_dates) > 2


# ─── 5. Aggregations & ECharts Generation Tests ──────────────────────────────

def test_execute_explore_query_bar(mock_engine):
    query = SupersetExploreQuery(
        task_id="test_task_123",
        chart_type="echarts_bar",
        dimension="category",
        metric="revenue",
        aggregate="SUM",
        row_limit=10,
    )
    result = mock_engine.execute_explore_query(query)

    assert result["total_groups"] == 4
    assert len(result["records"]) == 4
    assert result["kpis"]["total_rows"] == 100
    assert result["kpis"]["sum"] is not None

    option = result["echarts_option"]
    assert option["xAxis"]["type"] == "category"
    assert option["yAxis"]["type"] == "value"  # ECharts value axis, never 'linear'
    assert len(option["series"]) == 1
    assert option["series"][0]["type"] == "bar"


def test_execute_explore_query_horizontal_bar(mock_engine):
    query = SupersetExploreQuery(
        task_id="test_task_123",
        chart_type="echarts_horizontal_bar",
        dimension="category",
        metric="revenue",
        aggregate="SUM",
        row_limit=10,
    )
    result = mock_engine.execute_explore_query(query)

    assert result["total_groups"] == 4
    assert len(result["records"]) == 4
    option = result["echarts_option"]
    # In horizontal bar, yAxis is category and xAxis is value
    assert option["yAxis"]["type"] == "category"
    assert option["xAxis"]["type"] == "value"
    assert option["series"][0]["type"] == "bar"
    assert option["series"][0]["itemStyle"]["borderRadius"] == [0, 6, 6, 0]


def test_execute_explore_query_log_scale_and_combo(mock_engine):
    query = SupersetExploreQuery(
        task_id="test_task_123",
        chart_type="echarts_combo",
        dimension="category",
        metric="revenue",
        aggregate="SUM",
        secondary_metric="units",
        secondary_aggregate="AVG",
        y_axis_scale="log",
    )
    result = mock_engine.execute_explore_query(query)
    option = result["echarts_option"]
    assert isinstance(option["yAxis"], list)
    assert option["yAxis"][0]["type"] == "log"
    assert option["yAxis"][1]["type"] == "value"
    assert len(option["series"]) == 2


def test_execute_explore_query_stacked_bar(mock_engine):
    query = SupersetExploreQuery(
        task_id="test_task_123",
        chart_type="echarts_bar",
        dimension="category",
        secondary_dimension="region",
        metric="revenue",
        aggregate="AVG",
        bar_mode="stacked",
    )
    result = mock_engine.execute_explore_query(query)
    option = result["echarts_option"]
    assert len(option["series"]) > 1  # Multi-series stacked
    assert option["series"][0]["stack"] == "total"
    assert option["legend"]["type"] == "scroll"


def test_execute_explore_query_grouped_bar(mock_engine):
    query = SupersetExploreQuery(
        task_id="test_task_123",
        chart_type="echarts_bar",
        dimension="category",
        secondary_dimension="region",
        metric="revenue",
        aggregate="AVG",
        bar_mode="grouped",
    )
    result = mock_engine.execute_explore_query(query)
    option = result["echarts_option"]
    assert len(option["series"]) > 1  # Multi-series grouped
    assert "stack" not in option["series"][0]
    assert option["legend"]["type"] == "scroll"


def test_execute_explore_query_pie(mock_engine):
    query = SupersetExploreQuery(
        task_id="test_task_123",
        chart_type="echarts_pie",
        dimension="category",
        metric="units",
        aggregate="SUM",
    )
    result = mock_engine.execute_explore_query(query)
    option = result["echarts_option"]
    assert option["series"][0]["type"] == "pie"
    assert len(option["series"][0]["data"]) == 4


def test_execute_explore_query_scatter(mock_engine):
    query = SupersetExploreQuery(
        task_id="test_task_123",
        chart_type="echarts_scatter",
        dimension="units",
        metric="revenue",
        aggregate="AVG",
    )
    result = mock_engine.execute_explore_query(query)
    option = result["echarts_option"]
    assert option["series"][0]["type"] == "scatter"


def test_execute_explore_query_heatmap(mock_engine):
    query = SupersetExploreQuery(
        task_id="test_task_123",
        chart_type="echarts_heatmap",
        dimension="category",
        secondary_dimension="region",
        metric="revenue",
        aggregate="AVG",
    )
    result = mock_engine.execute_explore_query(query)
    option = result["echarts_option"]
    assert option["series"][0]["type"] == "heatmap"
    assert "visualMap" in option


def test_execute_explore_query_boxplot(mock_engine):
    query = SupersetExploreQuery(
        task_id="test_task_123",
        chart_type="echarts_boxplot",
        dimension="category",
        metric="revenue",
    )
    result = mock_engine.execute_explore_query(query)
    option = result["echarts_option"]
    assert option["series"][0]["type"] == "boxplot"
    # Each data item should have [min, q1, med, q3, max]
    assert len(option["series"][0]["data"][0]) == 5


def test_step_line_limits_to_recent_periods_in_chronological_order(mock_engine, monkeypatch):
    rows = pl.DataFrame({"day": [date(2026, 1, day) for day in (3, 1, 2)], "value_input": [2, 90, 7]})
    monkeypatch.setattr(mock_engine, "resolve_dataset_df", lambda _: rows)
    result = mock_engine.execute_explore_query(SupersetExploreQuery(
        task_id="test", chart_type="echarts_step_line", dimension="day",
        metric="value_input", aggregate="SUM", row_limit=2,
    ))
    option = result["echarts_option"]
    assert option["xAxis"]["data"] == ["2026-01-02", "2026-01-03"]
    assert option["series"][0]["data"] == [7, 2]
    assert option["series"][0]["step"] == "end"
    assert option["series"][0]["smooth"] is False


def test_stacked_area_and_heatmap_preserve_missing_cells(mock_engine, monkeypatch):
    rows = pl.DataFrame({"period": ["Jan", "Jan", "Feb"], "region": ["East", "West", "East"], "amount": [3, 5, 8]})
    monkeypatch.setattr(mock_engine, "resolve_dataset_df", lambda _: rows)
    query = SupersetExploreQuery(
        task_id="test", chart_type="echarts_stacked_area", dimension="period",
        secondary_dimension="region", metric="amount", aggregate="SUM",
    )
    series = mock_engine.execute_explore_query(query)["echarts_option"]["series"]
    assert all(item["stack"] == "total" and item["areaStyle"] for item in series)
    west = next(item for item in series if item["name"] == "West")
    assert west["data"] == [None, 5]

    heatmap = mock_engine.execute_explore_query(query.model_copy(update={"chart_type": "echarts_heatmap"}))
    assert len(heatmap["echarts_option"]["series"][0]["data"]) == 3


def test_dot_plot_keeps_category_names_with_metric_values(mock_engine):
    result = mock_engine.execute_explore_query(SupersetExploreQuery(
        task_id="test", chart_type="echarts_dot_plot", dimension="category",
        metric="revenue", aggregate="SUM",
    ))
    option = result["echarts_option"]
    assert option["yAxis"]["type"] == "category"
    assert option["series"][0]["type"] == "scatter"
    assert {point["name"]: point["value"][0] for point in option["series"][0]["data"]} == {
        row["category"]: row["value"] for row in result["records"]
    }


def test_boxplot_uses_interpolated_quartiles_and_finite_values(mock_engine, monkeypatch):
    rows = pl.DataFrame({"group": ["A"] * 6, "metric": [1., 2., 3., 4., float("inf"), None]})
    monkeypatch.setattr(mock_engine, "resolve_dataset_df", lambda _: rows)
    result = mock_engine.execute_explore_query(SupersetExploreQuery(
        task_id="test", chart_type="echarts_boxplot", dimension="group", metric="metric",
    ))
    assert result["echarts_option"]["series"][0]["data"] == [[1., 1.75, 2.5, 3.25, 4.]]
    assert result["records"][0]["count"] == 4


def test_execute_explore_query_datazoom_trigger(mock_engine):
    # Query with >15 categories or temporal bucketing triggers dataZoom
    query = SupersetExploreQuery(
        task_id="test_task_123",
        chart_type="echarts_line",
        dimension="order_date",
        time_grain="day",
        metric="revenue",
        aggregate="SUM",
        row_limit=50,
    )
    result = mock_engine.execute_explore_query(query)
    option = result["echarts_option"]
    assert "dataZoom" in option
    assert option["dataZoom"][0]["type"] == "slider"


def test_execute_explore_query_empty_filtered(mock_engine):
    # Filter that matches nothing
    query = SupersetExploreQuery(
        task_id="test_task_123",
        chart_type="echarts_bar",
        dimension="category",
        filters=[ExploreFilter(column="category", operator="eq", value="NonExistentCategory")],
    )
    result = mock_engine.execute_explore_query(query)
    assert result["records"] == []
    assert result["kpis"]["total_rows"] == 0
    assert "title" in result["echarts_option"]


def test_prewarm_dataset_and_cache(sample_df):
    """Verify prewarm_dataset populates task_df_cache and allows instant zero-copy retrieval."""
    engine = SupersetEngine()
    task_id = "prewarm_task_999"

    # Before prewarm, resolving unknown task raises ValueError
    with pytest.raises(ValueError, match="not found or results missing"):
        engine.resolve_dataset_df(task_id)

    # Prewarm directly in memory
    engine.prewarm_dataset(task_id, f"cleaned_{task_id}.parquet", sample_df)

    # Now resolution is immediate and returns the exact in-memory dataframe
    resolved = engine.resolve_dataset_df(task_id)
    assert resolved.shape == sample_df.shape
    assert resolved.columns == sample_df.columns


def test_introspect_dataset_vectorized_and_default_chart(sample_df):
    """Verify vectorized schema profiling, caching, and default chart bundling."""
    engine = SupersetEngine()
    task_id = "intro_task_888"
    engine.prewarm_dataset(task_id, f"cleaned_{task_id}.parquet", sample_df)

    schema = engine.introspect_dataset(task_id)
    assert schema["task_id"] == task_id
    assert schema["total_rows"] == 100
    assert schema["total_columns"] == len(sample_df.columns)
    assert len(schema["recommendations"]) > 0

    # Verify default bundled chart exists for instant first paint
    assert schema["default_query_result"] is not None
    assert "echarts_option" in schema["default_query_result"]
    assert "kpis" in schema["default_query_result"]

    # Verify column statistics matched vectorized results
    notes_meta = next(c for c in schema["columns"] if c["name"] == "notes")
    # In sample_df, notes is None if i % 5 == 0 -> 20 nulls
    assert notes_meta["null_count"] == 20

    # Verify schema caching
    assert task_id in engine._schema_cache
    cached_schema = engine.introspect_dataset(task_id)
    assert cached_schema is schema


def test_pie_chart_aggregates_high_cardinality_slices():
    """Verify donut charts with > 7 categories cleanly aggregate into Top 6 + Other."""
    engine = SupersetEngine()
    df = pl.DataFrame({
        "profession": [f"Job_{i}" for i in range(25)],
        "count": [100 - i * 3 for i in range(25)]
    })
    engine.prewarm_dataset("task_pie_cardinality", "pie.parquet", df)
    query = SupersetExploreQuery(
        task_id="task_pie_cardinality",
        chart_type="echarts_pie",
        dimension="profession",
        metric="count",
        aggregate="SUM",
    )
    result = engine.execute_explore_query(query)
    option = result["echarts_option"]
    pie_series = option["series"][0]
    assert pie_series["type"] == "pie"
    # Exactly 7 slices: Top 6 + 1 aggregated Other slice
    assert len(pie_series["data"]) == 7
    assert pie_series["data"][-1]["name"] == "Other (19 items)"
    # Anti-slop geometry: subtle 3px border radius, not clumsy 6px sausage wedges
    assert pie_series["itemStyle"]["borderRadius"] == 3


def test_id_column_exclusion_from_quantitative_metrics():
    """Verify ID, credit card, SSN, and surrogate key columns are prioritized out of quantitative metrics."""
    engine = SupersetEngine()
    df = pl.DataFrame({
        "id_no": list(range(1, 51)),
        "user_uuid": [f"uuid-{i}" for i in range(50)],
        "credit_card": [4532000000000000 + i for i in range(50)],
        "ssn": [100000000 + i for i in range(50)],
        "department": ["Eng", "Sales", "HR", "Design", "Ops"] * 10,
        "revenue": [5000.0 + i * 100 for i in range(50)]
    })
    task_id = "task_id_test"
    engine.prewarm_dataset(task_id, "id_test.parquet", df)
    schema = engine.introspect_dataset(task_id)

    assert "id_no" in schema["identifier_columns"]
    assert "user_uuid" in schema["identifier_columns"]
    assert "credit_card" in schema["identifier_columns"]
    assert "ssn" in schema["identifier_columns"]
    assert "revenue" in schema["quantitative_columns"]
    assert "id_no" not in schema["quantitative_columns"]
    assert "credit_card" not in schema["quantitative_columns"]
    assert "ssn" not in schema["quantitative_columns"]

    # Verify recommendations choose 'revenue' as the primary metric, NEVER 'id_no' or 'credit_card'
    top_bar_rec = next(r for r in schema["recommendations"] if r["id"] == "rec_category_bar")
    assert top_bar_rec["metric"] == "revenue"
    assert "id_no" not in top_bar_rec["title"]
    assert "credit_card" not in top_bar_rec["title"]



