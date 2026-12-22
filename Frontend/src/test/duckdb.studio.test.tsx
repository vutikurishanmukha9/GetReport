import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { EditorView } from "@codemirror/view";
import { MemoryRouter } from "react-router-dom";
import { api } from "@/services/api";
import { DuckDBSqlStudio } from "@/components/DuckDBSqlStudio";
import { buildSqlRecipes, isAdditiveMeasureColumn, isSqlIdentifierColumn } from "@/components/sql-studio/utils";
import { Analytics } from "@/pages/Analytics";
import type { DatasetInfo } from "@/types/api";

class StubResizeObserver {
  observe() {}
  unobserve() {}
  disconnect() {}
}

class StubIntersectionObserver {
  observe() {}
  unobserve() {}
  disconnect() {}
}

function makeInfo(): DatasetInfo {
  return {
    rows: 25,
    columns: ["dept", "revenue"],
    dtypes: { dept: "VARCHAR", revenue: "DOUBLE" },
    summary: { revenue: { count: 25, mean: 180 } },
    preview: [
      { dept: "Engineering", revenue: 240 },
      { dept: "Sales", revenue: 120 },
    ],
    missing_values: {
      dept: { count: 0, percentage: 0 },
      revenue: { count: 0, percentage: 0 },
    },
    duplicate_rows: 0,
    numeric_columns: ["revenue"],
    categorical_columns: ["dept"],
    memory_usage_mb: 0.2,
  };
}

function mockBaseSchemaAndSaved() {
  const schemaSpy = vi.spyOn(api, "getSqlSchema").mockResolvedValue({
    task_id: "t-sql",
    success: true,
    engine: "DuckDB-InProcess",
    total_tables: 1,
    tables: [
      {
        table_name: "dataset",
        row_count: 25,
        column_count: 2,
        columns: [
          {
            name: "dept",
            type: "VARCHAR",
            nullable: false,
            sample_values: ["Engineering", "Sales"],
          },
          {
            name: "revenue",
            type: "DOUBLE",
            nullable: true,
            sample_values: ["240.5", "120"],
          },
        ],
      },
    ],
  });

  vi.spyOn(api, "getGoldenQueries").mockResolvedValue([
    {
      id: "gq-existing",
      task_id: "t-sql",
      question: "Existing Revenue Benchmark",
      sql_query: "SELECT dept, SUM(revenue) FROM dataset GROUP BY dept;",
      description: "Baseline",
      created_at: "2026-01-01T00:00:00Z",
    },
  ]);

  vi.spyOn(api, "getSqlColumnProfile").mockResolvedValue({
    task_id: "t-sql",
    success: true,
    column: "dept",
    column_type: "VARCHAR",
    total_records: 25,
    non_null_count: 25,
    null_count: 0,
    approx_distinct: 2,
    min_value: "Engineering",
    max_value: "Sales",
    mean_value: null,
    std_deviation: null,
  });

  return { schemaSpy };
}

function clickButtonText(label: string) {
  const el = screen.getByText(label);
  const btn = el.closest("button");
  if (!btn) {
    throw new Error(`Expected button ancestor for "${label}"`);
  }
  fireEvent.click(btn);
}

describe("DuckDB SQL Studio UI/UX & integrations", () => {
  beforeAll(async () => {
    await import("@/components/sql-studio/SqlResultsChart");
  }, 20000);

  beforeEach(() => {
    window.localStorage.clear();
    // Let ECharts use its text measurement fallback in jsdom.
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
    Object.defineProperty(globalThis, "ResizeObserver", {
      writable: true,
      configurable: true,
      value: StubResizeObserver,
    });
    Object.defineProperty(globalThis, "IntersectionObserver", {
      writable: true,
      configurable: true,
      value: StubIntersectionObserver,
    });
    Object.defineProperty(Element.prototype, "scrollIntoView", {
      writable: true,
      configurable: true,
      value: vi.fn(),
    });
    if (!Range.prototype.getClientRects) {
      Range.prototype.getClientRects = () => ({
        length: 0,
        item: () => null,
        [Symbol.iterator]: function* () {},
      });
    }
    if (!Range.prototype.getBoundingClientRect) {
      Range.prototype.getBoundingClientRect = () => new DOMRect(0, 0, 0, 0);
    }
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it("hydrates schema profile, updates limit Select, formats CodeMirror SQL, executes query, and switches Plan, Chart & JSON views", async () => {
    const { schemaSpy } = mockBaseSchemaAndSaved();
    const querySpy = vi.spyOn(api, "querySql").mockResolvedValueOnce({
      task_id: "t-sql",
      sql: "SELECT dept, SUM(revenue) AS total_rev FROM dataset GROUP BY dept;",
      columns: ["dept", "total_rev"],
      column_types: ["VARCHAR", "DOUBLE"],
      records: [
        { dept: "Engineering", total_rev: 2400 },
        { dept: "Sales", total_rev: 1200 },
      ],
      total_returned: 2,
      capped: false,
      execution_ms: 14,
    });
    vi.spyOn(api, "explainSql").mockResolvedValueOnce({
      task_id: "t-sql",
      sql: "select dept, sum(revenue) as total_rev\nFROM dataset\nGROUP BY dept",
      plan: [{ name: "PROJECTION", children: [{ name: "HASH_GROUP_BY", extra_info: { "Estimated Cardinality": "2" } }] }],
      raw_plan: "[]",
    });

    render(<DuckDBSqlStudio taskId="t-sql" datasetName="sales_q4.csv" info={makeInfo()} />);

    await waitFor(() => {
      expect(schemaSpy).toHaveBeenCalledWith("t-sql");
    });

    expect(screen.getByText("Ready to Query In-Memory Arrow View")).toBeInTheDocument();
    expect(screen.getByText("Top dept")).toBeInTheDocument();
    expect(screen.getByText("Stats: revenue")).toBeInTheDocument();

    fireEvent.click(screen.getByLabelText("Inspect column dept"));
    expect(await screen.findByText("Engineering")).toBeInTheDocument();
    expect(await screen.findByText(/Fill: 100%/)).toBeInTheDocument();

    fireEvent.keyDown(screen.getByLabelText("Max rows:"), { key: "Enter" });
    fireEvent.click(await screen.findByText("250 rows"));

    await waitFor(() => {
      expect(EditorView.findFromDOM(screen.getByLabelText("SQL Query Input"))).not.toBeNull();
    });
    const cmView = EditorView.findFromDOM(screen.getByLabelText("SQL Query Input"));
    expect(cmView).not.toBeNull();
    act(() => {
      cmView?.dispatch({
        changes: {
          from: 0,
          to: cmView.state.doc.length,
          insert: "select dept, sum(revenue) as total_rev from dataset group by dept;",
        },
      });
    });

    clickButtonText("Format");
    await waitFor(() => {
      expect(EditorView.findFromDOM(screen.getByLabelText("SQL Query Input"))?.state.doc.toString()).toBe(
        "select dept, sum(revenue) as total_rev\nFROM dataset\nGROUP BY dept;",
      );
    });

    clickButtonText("Run Query");
    await waitFor(() => {
      expect(querySpy).toHaveBeenCalledWith(
        "t-sql",
        "select dept, sum(revenue) as total_rev\nFROM dataset\nGROUP BY dept;",
        250,
        expect.objectContaining({ signal: expect.any(AbortSignal) }),
      );
      expect(screen.getByText("14ms")).toBeInTheDocument();
      expect(screen.getByText("2,400")).toBeInTheDocument();
    });

    clickButtonText("Explain");
    expect(await screen.findByText("Physical Execution Plan")).toBeInTheDocument();
    expect(screen.getByText("HASH_GROUP_BY")).toBeInTheDocument();

    clickButtonText("Chart");
    expect(await screen.findByRole("img", { name: "SQL Result Chart" }, { timeout: 12000 })).toBeInTheDocument();

    clickButtonText("JSON");
    expect(screen.getByText(/JSON Preview/)).toBeInTheDocument();
    clickButtonText("Table");

    fireEvent.click(screen.getByTitle("Inspect row #1"));
    expect(await screen.findByText("Row 1 Inspector")).toBeInTheDocument();
  }, 25000);

  it("pins Golden KPIs, manages Saved tab & worksheet tabs, and renders error recovery hints", async () => {
    mockBaseSchemaAndSaved();
    vi.spyOn(api, "querySql")
      .mockResolvedValueOnce({
        task_id: "t-sql",
        sql: "SELECT * FROM dataset LIMIT 25;",
        columns: ["dept", "revenue"],
        records: [{ dept: "Engineering", revenue: 2400 }],
        total_returned: 1,
        capped: true,
        execution_ms: 9,
      })
      .mockRejectedValueOnce(new Error("Security Violation: DROP is not permitted."));

    const saveKpiSpy = vi.spyOn(api, "saveGoldenQuery").mockResolvedValueOnce({
      id: "gq-new-1",
      task_id: "t-sql",
      question: "Revenue by Dept",
      sql_query: "SELECT * FROM dataset LIMIT 25;",
      description: "Saved from DuckDB SQL Studio",
      created_at: "2026-01-02T00:00:00Z",
    });

    render(<DuckDBSqlStudio taskId="t-sql" datasetName="sales_q4.csv" info={makeInfo()} />);

    fireEvent.click(screen.getByLabelText("New worksheet tab"));
    expect(screen.getByText("Query 2")).toBeInTheDocument();

    clickButtonText("Run Query");
    expect(await screen.findByText("9ms")).toBeInTheDocument();
    expect(screen.getByText(/Capped at 500/)).toBeInTheDocument();

    clickButtonText("Save KPI");
    const kpiTitle = await screen.findByLabelText("Benchmark Title:");
    fireEvent.change(kpiTitle, { target: { value: "Revenue by Dept" } });
    clickButtonText("Pin Benchmark");

    await waitFor(() => {
      expect(saveKpiSpy).toHaveBeenCalledWith(
        "t-sql",
        "Revenue by Dept",
        "SELECT * FROM dataset LIMIT 25;",
        "Saved from DuckDB SQL Studio",
      );
    });

    clickButtonText("Saved");
    expect(await screen.findByText("Revenue by Dept")).toBeInTheDocument();
    expect(screen.getByText("Existing Revenue Benchmark")).toBeInTheDocument();

    clickButtonText("Run Query");
    await waitFor(() => {
      expect(screen.getByText("Query Evaluation Failed")).toBeInTheDocument();
      expect(screen.getByText("Run DESCRIBE dataset")).toBeInTheDocument();
    });
  }, 15000);

  it("Analytics page switches between Visual BI Studio and DuckDB SQL Studio cleanly via URL params", async () => {
    vi.spyOn(api, "listRecentDatasets").mockResolvedValue({
      datasets: [
        {
          task_id: "t-analytics-1",
          filename: "finance_2026.csv",
          rows: 100,
          columns_count: 3,
          columns: ["region", "spend", "month"],
          numeric_columns: ["spend"],
          categorical_columns: ["region"],
          created_at: "2026-01-01T00:00:00Z",
        },
        {
          task_id: "t-expired",
          filename: "expired_audit.csv",
          created_at: "2025-12-01T00:00:00Z",
        },
      ],
    });
    vi.spyOn(api, "getSqlSchema").mockResolvedValue({
      task_id: "t-analytics-1",
      success: true,
      engine: "DuckDB-InProcess",
      total_tables: 1,
      tables: [
        {
          table_name: "dataset",
          row_count: 100,
          column_count: 2,
          columns: [
            { name: "region", type: "VARCHAR", nullable: false, sample_values: ["EMEA"] },
            { name: "spend", type: "DOUBLE", nullable: false, sample_values: ["500"] },
          ],
        },
      ],
    });
    vi.spyOn(api, "getGoldenQueries").mockResolvedValue([]);

    render(
      <MemoryRouter initialEntries={["/analytics?taskId=t-analytics-1&studio=sql&sql=SELECT%20COUNT(*)%20FROM%20dataset;"]}>
        <Analytics />
      </MemoryRouter>,
    );

    expect(await screen.findByText("DuckDB Analytical SQL Studio")).toBeInTheDocument();
    await waitFor(() => {
      const el = screen.getByLabelText("SQL Query Input");
      expect(EditorView.findFromDOM(el)?.state.doc.toString()).toBe("SELECT COUNT(*) FROM dataset;");
    });
  });

  it("buildSqlRecipes dynamically adapts to schema roles, avoids ID columns, and generates quality/trend/window/template queries", () => {
    expect(isSqlIdentifierColumn("row_id")).toBe(true);
    expect(isSqlIdentifierColumn("customer_uuid")).toBe(true);
    expect(isSqlIdentifierColumn("width")).toBe(false);
    expect(isSqlIdentifierColumn("paid_amount")).toBe(false);

    const recipes = buildSqlRecipes(
      [
        { name: "row_id", type: "VARCHAR", nullable: false, sample_values: ["R1", "R2"] },
        { name: "order_date", type: "VARCHAR", nullable: true, sample_values: ["2026-01-05", "2026-02-10"] },
        { name: "region", type: "VARCHAR", nullable: false, sample_values: ["EMEA", "APAC"] },
        { name: "segment", type: "VARCHAR", nullable: false, sample_values: ["Enterprise", "SMB"] },
        { name: "quantity", type: "INTEGER", nullable: false, sample_values: ["2", "5"] },
        { name: "revenue", type: "DOUBLE", nullable: true, sample_values: ["100.5", "250"] },
      ],
      "dataset",
      {
        rows: 100,
        columns: ["row_id", "order_date", "region", "segment", "quantity", "revenue"],
        dtypes: {},
        summary: {},
        preview: [],
        missing_values: {
          revenue: { count: 12, percentage: 12 },
          order_date: { count: 3, percentage: 3 },
        },
        duplicate_rows: 0,
        numeric_columns: ["quantity", "revenue"],
        categorical_columns: ["row_id", "region", "segment"],
        memory_usage_mb: 0.5,
      },
    );

    const labels = recipes.map((r) => r.label);
    // Avoids suggesting "Top row_id" when real categorical columns exist
    expect(labels).not.toContain("Top row_id");
    expect(labels).toContain("Top region");
    // Prioritizes "revenue" over "quantity"
    expect(labels).toContain("Stats: revenue");
    expect(labels).toContain("revenue by region");
    // Dynamic quality, cross-tab, trend, correlation, window, and template recipes
    expect(labels).toContain("Null Audit (2)");
    expect(labels).toContain("Missing: revenue");
    expect(labels).toContain("Dup IDs: row_id");
    expect(labels).toContain("region × segment");
    expect(labels).toContain("Monthly Trend: order_date");
    expect(labels).toContain("Corr: revenue vs quantity");
    expect(labels).toContain("Top 3 per region");
    expect(labels).toContain("Pareto: region");
    expect(labels).toContain("Running Total (order_date)");
    expect(labels).toContain("Filter region ({{ value }})");
    expect(labels).not.toContain("IQR Fences: revenue");
    expect(labels).not.toContain("Duplicate Rows");
    // String date column uses TRY_CAST safely
    const trend = recipes.find((r) => r.id === "trend_monthly");
    expect(trend?.sql).toContain('TRY_CAST("order_date" AS TIMESTAMP)');
  });

  it("buildSqlRecipes never emits rubbish SUM/Pareto/Running Total on non-additive metrics or clean-dataset noise", () => {
    expect(isAdditiveMeasureColumn("revenue")).toBe(true);
    expect(isAdditiveMeasureColumn("discount_rate")).toBe(false);
    expect(isAdditiveMeasureColumn("age")).toBe(false);
    expect(isAdditiveMeasureColumn("unit_price")).toBe(false);

    const recipes = buildSqlRecipes(
      [
        { name: "customer_id", type: "INTEGER", nullable: false, sample_values: ["1", "2"] },
        { name: "year", type: "INTEGER", nullable: false, sample_values: ["2025", "2026"] },
        { name: "notes", type: "VARCHAR", nullable: true, sample_values: ["Very long customer support comment explaining the entire ticket history"] },
        { name: "order_date", type: "DATE", nullable: false, sample_values: ["2026-01-01"] },
        { name: "tier", type: "VARCHAR", nullable: false, sample_values: ["Gold", "Silver"] },
        { name: "rating", type: "DOUBLE", nullable: false, sample_values: ["4.5", "3.8"] },
        { name: "age", type: "INTEGER", nullable: false, sample_values: ["29", "41"] },
      ],
      "dataset",
      {
        rows: 50,
        columns: ["customer_id", "year", "notes", "order_date", "tier", "rating", "age"],
        dtypes: {},
        summary: {},
        preview: [],
        missing_values: {
          customer_id: { count: 0, percentage: 0 },
          rating: { count: 0, percentage: 0 },
        },
        duplicate_rows: 0,
        numeric_columns: ["customer_id", "year", "rating", "age"],
        categorical_columns: ["notes", "tier"],
        memory_usage_mb: 0.1,
      },
    );

    const labels = recipes.map((r) => r.label);
    // No ID / free-text / calendar-year rubbish
    expect(labels).not.toContain("Top notes");
    expect(labels).not.toContain("Stats: customer_id");
    expect(labels).not.toContain("Stats: year");
    // No noisy null/dupe queries on a clean dataset
    expect(labels).not.toContain("Null Audit");
    expect(labels).not.toContain("Duplicate Rows");
    // Non-additive metric uses AVG, NEVER SUM / Pareto / Running Total
    expect(labels).toContain("Avg rating by tier");
    expect(labels).not.toContain("Pareto: tier");
    expect(labels).not.toContain("Running Total (order_date)");
    const trend = recipes.find((r) => r.id === "trend_monthly");
    expect(trend?.sql).not.toContain("SUM(");
    expect(trend?.sql).toContain("AVG(");
  });

  it("avoids unsupported recipe types, stale metadata, reserved names, and generated rank collisions", () => {
    const info = {
      ...makeInfo(),
      missing_values: { old_amount: { count: 1, percentage: 5 } },
    };
    const recipes = buildSqlRecipes([
      ["revenue", "DOUBLE"], ["amount", "BIGINT[]"], ["clock", "TIME_NS"],
      ["duration", "INTERVAL"], ["group_rank", "INTEGER"], ["region", "VARCHAR"],
    ].map(([name, type]) => ({ name, type, nullable: true, sample_values: [] })), "order", info);

    expect(recipes.find((recipe) => recipe.id === "preview")?.sql).toContain('FROM "order"');
    expect(recipes.find((recipe) => recipe.id === "quantiles")?.sql).toContain('ISFINITE("revenue")');
    expect(recipes.find((recipe) => recipe.id === "top_per_group")?.sql).toContain("WHERE group_rank_1 <= 3");
    expect(recipes.some((recipe) => ["trend_monthly", "running_total", "correlation", "filter_nulls"].includes(recipe.id))).toBe(false);
  });
});
