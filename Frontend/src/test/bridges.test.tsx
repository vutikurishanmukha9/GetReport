import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { api, type StatusResponse } from "@/services/api";
import { IssueLedger } from "@/components/IssueLedger";
import { FileUpload } from "@/components/FileUpload";
import { AuditBatchPanel } from "@/components/AuditBatchPanel";
import { Dashboard } from "@/pages/Dashboard";
import { ChatInterface } from "@/components/ChatInterface";
import { SupersetExploreStudio } from "@/components/SupersetExploreStudio";
import { ReportGeneration } from "@/components/ReportGeneration";
import { useReportPdfFlow } from "@/components/report-tabs/useReportPdfFlow";
import { useTaskStatus } from "@/hooks/useTaskStatus";
import type {
  AnalysisResult,
  DatasetInfo,
  InsightResult,
  IssueLedgerData,
} from "@/types/api";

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

class StubEventSource {
  close() {}
}

function makeSampleInfo(): DatasetInfo {
  return {
    rows: 20,
    columns: ["dept", "revenue"],
    dtypes: { dept: "Utf8", revenue: "Float64" },
    summary: { revenue: { count: 20, mean: 150 } },
    preview: [
      { dept: "Engineering", revenue: 200 },
      { dept: "Sales", revenue: 100 },
    ],
    missing_values: {
      dept: { count: 0, percentage: 0 },
      revenue: { count: 0, percentage: 0 },
    },
    duplicate_rows: 0,
    numeric_columns: ["revenue"],
    categorical_columns: ["dept"],
    memory_usage_mb: 0.1,
  };
}

function makeSampleAnalysis(): AnalysisResult {
  return {
    metadata: {},
    summary: { revenue: { count: 20, mean: 150, std: 50, min: 100, max: 200 } },
    correlation: {},
    strong_correlations: [],
    outliers: {},
    categorical_distribution: {},
    column_quality_flags: {},
    timing_ms: 42,
  };
}

function makeSampleInsights(): InsightResult {
  return {
    insights_text: "Revenue is concentrated in Engineering.",
    model_used: "test-model",
    prompt_tokens: 10,
    completion_tokens: 10,
    total_tokens: 20,
    response_time_ms: 15,
    retries_attempted: 0,
    success: true,
    fallback_reason: "",
  };
}

describe("frontend bridge regressions", () => {
  beforeEach(() => {
    localStorage.clear();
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
    Object.defineProperty(globalThis, "EventSource", {
      writable: true,
      configurable: true,
      value: StubEventSource,
    });
    Object.defineProperty(Element.prototype, "scrollIntoView", {
      writable: true,
      configurable: true,
      value: vi.fn(),
    });
    Object.defineProperty(window.URL, "createObjectURL", {
      writable: true,
      configurable: true,
      value: vi.fn(() => "blob:http://localhost/mock-report"),
    });
    Object.defineProperty(window.URL, "revokeObjectURL", {
      writable: true,
      configurable: true,
      value: vi.fn(),
    });
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it("IssueLedger supports inline custom fix modification and triggers refresh", async () => {
    const ledgerData: IssueLedgerData = {
      issues: [
        {
          id: "iss-1",
          issue_type: "missing_values",
          severity: "high",
          column: "income",
          affected_rows: 5,
          affected_pct: 10,
          description: "Missing customer income values",
          suggested_fix: "Impute median income",
          fix_code: "df['income'] = df['income'].fillna(df['income'].median())",
          status: "pending",
          user_note: "",
        },
      ],
      summary: { pending: 1, approved: 0, rejected: 0, modified: 0, total: 1 },
      locked: false,
      locked_at: null,
      created_at: "2026-01-01T00:00:00Z",
    };

    const modifySpy = vi.spyOn(api, "modifyIssue").mockResolvedValueOnce({
      issues: ledgerData.issues,
      locked: false,
      locked_at: null,
      created_at: "2026-01-01T00:00:00Z",
      message: "Issue modified",
      issue_id: "iss-1",
      fix_code: "df = df.dropna(subset=['income'])",
      summary: { pending: 0, approved: 0, rejected: 0, modified: 1, total: 1 },
    });
    const onRefresh = vi.fn().mockResolvedValue(undefined);

    render(
      <IssueLedger
        taskId="t-iss"
        data={ledgerData}
        onRefresh={onRefresh}
        onProceed={vi.fn()}
      />,
    );

    expect(screen.getByRole("tab", { name: /modified/i })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /view polars code/i }));

    const editBtn = await screen.findByRole("button", { name: /edit fix/i });
    fireEvent.click(editBtn);

    const codeEditor = await screen.findByDisplayValue("df['income'] = df['income'].fillna(df['income'].median())");
    fireEvent.change(codeEditor, { target: { value: "df = df.dropna(subset=['income'])" } });
    fireEvent.click(screen.getByRole("button", { name: /save modification/i }));

    await waitFor(() => {
      expect(modifySpy).toHaveBeenCalledWith("t-iss", "iss-1", "df = df.dropna(subset=['income'])", undefined);
      expect(onRefresh).toHaveBeenCalledTimes(1);
    });
  });

  it("FileUpload resolves education_perf, saas_churn, and hr_attrition sample presets without falling back", () => {
    vi.spyOn(api, "getTaskStatus").mockResolvedValue({
      task_id: "t-sample",
      status: "PENDING",
      progress: 0,
      message: "Queued",
    });
    vi.spyOn(api, "subscribeTaskStatus").mockReturnValue(() => {});

    const { rerender } = render(
      <MemoryRouter>
        <FileUpload onFileUploaded={vi.fn()} initialSampleId="education_perf" />
      </MemoryRouter>,
    );
    expect(screen.getByText("university_academic_cohort.csv")).toBeInTheDocument();

    rerender(
      <MemoryRouter>
        <FileUpload onFileUploaded={vi.fn()} initialSampleId="saas_churn" />
      </MemoryRouter>,
    );
    expect(screen.getByText("saas_retention_telemetry.csv")).toBeInTheDocument();

    rerender(
      <MemoryRouter>
        <FileUpload onFileUploaded={vi.fn()} initialSampleId="hr_attrition" />
      </MemoryRouter>,
    );
    expect(screen.getByText("workforce_compensation_attrition.csv")).toBeInTheDocument();
  });

  it("shows drag feedback and stages dropped files before upload", () => {
    const upload = vi.spyOn(api, "uploadFile").mockRejectedValue(new Error("Unexpected upload"));
    const { container } = render(<MemoryRouter><FileUpload onFileUploaded={vi.fn()} /></MemoryRouter>);
    const dropzone = container.querySelector(".workspace-dropzone")!;
    const files = [new File(["id\n1\n"], "dragged-orders.csv")];

    fireEvent.dragOver(dropzone, { dataTransfer: { files } });
    expect(dropzone).toHaveAttribute("data-dragging", "true");
    expect(screen.getByRole("heading", { name: "Drop datasets here" })).toBeInTheDocument();

    fireEvent.drop(dropzone, { dataTransfer: { files } });
    expect(dropzone).toHaveAttribute("data-dragging", "false");
    expect(screen.getByText("dragged-orders.csv")).toBeInTheDocument();
    expect(upload).not.toHaveBeenCalled();
  });

  it("defaults multiple files to separate audits and opens the resulting batch", async () => {
    const batch = {
      batch_id: "batch_0123456789ab",
      task_ids: ["order-job", "customer-job"],
      tasks: [{ task_id: "order-job", filename: "orders.csv" }, { task_id: "customer-job", filename: "customers.csv" }],
    };
    const submitted = vi.spyOn(api, "uploadAuditBatch").mockResolvedValue(batch);
    const inspect = vi.spyOn(api, "inspectHeaders");
    const onBatch = vi.fn();
    const { container } = render(<MemoryRouter><FileUpload onFileUploaded={vi.fn()} onAuditBatchStarted={onBatch} /></MemoryRouter>);
    const files = [new File(["id\n1\n"], "orders.csv"), new File(["id\n2\n"], "customers.csv")];
    fireEvent.change(container.querySelector('input[type="file"]')!, { target: { files } });

    expect(screen.getByRole("radio", { name: /audit separately/i })).toBeChecked();
    fireEvent.click(screen.getByRole("button", { name: "Start 2 separate audits" }));
    await waitFor(() => expect(onBatch).toHaveBeenCalledWith(batch));
    expect(submitted).toHaveBeenCalledWith(files, expect.any(Function));
    expect(inspect).not.toHaveBeenCalled();
  });

  it("sends a three-file relationship plan for preview and requires a fresh preview after changes", async () => {
    const columns = [
      { filename: "orders.csv", columns: ["Order ID", "Customer ID"], join_columns: ["order_id", "customer_id"] },
      { filename: "customers.csv", columns: ["ID", "Region ID"], join_columns: ["id", "region_id"] },
      { filename: "regions.parquet", columns: ["ID", "Region"], join_columns: ["id", "region"] },
    ];
    vi.spyOn(api, "inspectHeaders").mockResolvedValue({ files: columns });
    const preview = vi.spyOn(api, "previewJoinedAudit").mockImplementation(async (files, plan) => ({
      files: files.map(file => ({ filename: file.name, rows: 2 })),
      steps: plan.map(step => ({ ...step, left_rows: 2, right_rows: 2, left_unmatched: 1, right_unmatched: 1, matched_pairs: 1, extra_matches: 0, output_rows: 1 })),
      output_rows: 1,
      output_columns: 6,
    }));
    const submit = vi.spyOn(api, "startJoinedAudit").mockResolvedValue({ task_id: "join-job", message: "Inspection started." });
    vi.spyOn(api, "getTaskStatus").mockResolvedValue({ task_id: "join-job", status: "PROCESSING", progress: 10, message: "Inspecting" });
    const { container } = render(<MemoryRouter><FileUpload onFileUploaded={vi.fn()} /></MemoryRouter>);
    const files = columns.map(file => new File(["id\n1\n"], file.filename));
    fireEvent.change(container.querySelector('input[type="file"]')!, { target: { files } });
    fireEvent.click(screen.getByRole("radio", { name: /join and audit/i }));

    const first = within(await screen.findByRole("group", { name: "Relationship 1" }));
    const second = within(screen.getByRole("group", { name: "Relationship 2" }));
    fireEvent.change(first.getByLabelText("Included column"), { target: { value: "customer_id" } });
    fireEvent.change(first.getByLabelText("Matching column"), { target: { value: "id" } });
    fireEvent.change(second.getByLabelText("Included dataset"), { target: { value: "1" } });
    fireEvent.change(second.getByLabelText("Included column"), { target: { value: "region_id" } });
    fireEvent.change(second.getByLabelText("Matching column"), { target: { value: "id" } });
    fireEvent.click(screen.getByRole("button", { name: "Preview join" }));
    await screen.findByText("1 joined row · 6 columns");
    expect(submit).not.toHaveBeenCalled();

    fireEvent.change(first.getByLabelText("Rows to keep"), { target: { value: "left" } });
    expect(screen.queryByRole("button", { name: "Start joined audit" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Preview join" }));
    fireEvent.click(await screen.findByRole("button", { name: "Start joined audit" }));
    const plan = [
      { left_file: 0, left_key: "customer_id", right_file: 1, right_key: "id", how: "left" },
      { left_file: 1, left_key: "region_id", right_file: 2, right_key: "id", how: "inner" },
    ];
    expect(preview).toHaveBeenLastCalledWith(files, plan, expect.any(Function));
    expect(submit).toHaveBeenCalledWith(files, plan, expect.any(Function));
  });

  it("shows inspection progress and opens the selected job from a batch", async () => {
    vi.spyOn(api, "getAuditBatch").mockResolvedValue({
      batch_id: "batch_0123456789ab",
      tasks: [
        { task_id: "order-job", filename: "orders.csv", status: "waiting_for_user", progress: 40, message: "Review issues" },
        { task_id: "customer-job", filename: "customers.csv", status: "processing", progress: 20, message: "Inspecting" },
      ],
    });
    const open = vi.fn();
    render(<AuditBatchPanel batchId="batch_0123456789ab" submissionErrors={[]} onOpenTask={open} onClose={vi.fn()} />);
    fireEvent.click(await screen.findByRole("button", { name: "Review inspection" }));
    expect(open).toHaveBeenCalledWith("order-job");
    expect(screen.getByRole("progressbar", { name: "customers.csv progress" })).toHaveValue(20);
  });

  it("FileUpload single sample uploads matching preset filename and locks issues before starting analysis", async () => {
    let waitingHandler: ((data: StatusResponse) => void) | undefined;
    let progressHandler: ((data: StatusResponse) => void) | undefined;
    vi.spyOn(api, "getTaskStatus").mockResolvedValue({
      task_id: "t-gate",
      status: "PENDING",
      progress: 0,
      message: "Queued",
    });
    vi.spyOn(api, "subscribeTaskStatus").mockImplementation((_taskId, callbacks) => {
      waitingHandler = callbacks.onWaitingForUser;
      progressHandler = callbacks.onProgress;
      return () => {};
    });

    let finishUpload: ((value: Awaited<ReturnType<typeof api.uploadFile>>) => void) | undefined;
    const uploadSpy = vi.spyOn(api, "uploadFile").mockImplementationOnce(() => {
      return new Promise(resolve => { finishUpload = resolve; });
    });
    const callOrder: string[] = [];
    const lockSpy = vi.spyOn(api, "lockIssues").mockImplementationOnce(async () => {
      callOrder.push("lockIssues");
      return {
        issues: [],
        summary: { pending: 0, approved: 1, rejected: 0, modified: 0, total: 1 },
        locked: true,
        locked_at: "2026-01-01T00:00:00Z",
        created_at: "2026-01-01T00:00:00Z",
        message: "Locked",
      };
    });
    const startSpy = vi.spyOn(api, "startAnalysis").mockImplementationOnce(async () => {
      callOrder.push("startAnalysis");
      return { task_id: "t-gate", message: "Analysis queued" };
    });

    const ledgerIssues = [
      {
        id: "iss-gpa",
        issue_type: "missing_values",
        severity: "medium" as const,
        column: "term_gpa",
        affected_rows: 1,
        affected_pct: 12.5,
        description: "Missing GPA value",
        suggested_fix: "Fill median",
        fix_code: "df['term_gpa'].fillna(df['term_gpa'].median())",
        status: "approved" as const,
        user_note: "",
      },
    ];
    vi.spyOn(api, "approveAllIssues").mockResolvedValueOnce({
      issues: ledgerIssues,
      summary: { pending: 0, approved: 1, rejected: 0, modified: 0, total: 1 },
      locked: false,
      locked_at: null,
      created_at: "2026-01-01T00:00:00Z",
      message: "All approved",
      count: 1,
    });
    vi.spyOn(api, "getIssues").mockResolvedValueOnce({
      issues: ledgerIssues,
      summary: { pending: 0, approved: 1, rejected: 0, modified: 0, total: 1 },
      locked: false,
      locked_at: null,
      created_at: "2026-01-01T00:00:00Z",
    });

    render(
      <MemoryRouter>
        <FileUpload onFileUploaded={vi.fn()} initialSampleId="education_perf" />
      </MemoryRouter>,
    );
    fireEvent.click(screen.getByRole("button", { name: /start analysis & audit/i }));

    const uploadPreview = screen.getByRole("region", { name: "Pipeline preview" });
    expect(uploadPreview).toHaveTextContent("Read the file");
    expect(uploadPreview).toHaveTextContent("Sample data");
    expect(within(uploadPreview).queryByRole("button")).not.toBeInTheDocument();
    expect(uploadSpy).toHaveBeenCalledTimes(1);
    await act(async () => {
      finishUpload?.({ task_id: "t-gate", message: "File queued" });
    });
    expect(uploadSpy.mock.calls[0]?.[0]?.name).toBe("university_academic_cohort.csv");

    act(() => {
      progressHandler?.({
        task_id: "t-gate",
        status: "PROCESSING",
        progress: 25,
        message: "Inspecting data quality & schema...",
      });
    });
    expect(screen.getByRole("heading", { name: "Inspecting your data" }).closest("header"))
      .toHaveTextContent("Inspecting data quality & schema...");
    expect(screen.getByRole("region", { name: "Pipeline preview" })).toHaveTextContent("Text in a numeric column");

    act(() => {
      waitingHandler?.({
        task_id: "t-gate",
        status: "WAITING_FOR_USER",
        progress: 45,
        message: "Inspection complete",
        result: {
          filename: "university_academic_cohort.csv",
          raw_file_path: "/tmp/university_academic_cohort.csv",
          stage: "INSPECTION",
          preview: [],
          quality_report: {
            total_rows: 8,
            columns: [],
            issues: [
              {
                type: "missing_values",
                column: "term_gpa",
                count: 1,
                severity: "medium",
                suggestion: "Fill median",
              },
            ],
            preview: [],
          },
          issue_ledger: {
            issues: [
              {
                id: "iss-gpa",
                issue_type: "missing_values",
                severity: "medium",
                column: "term_gpa",
                affected_rows: 1,
                affected_pct: 12.5,
                description: "Missing GPA value",
                suggested_fix: "Fill median",
                fix_code: "df['term_gpa'].fillna(df['term_gpa'].median())",
                status: "pending",
                user_note: "",
              },
            ],
            summary: { pending: 1, approved: 0, rejected: 0, modified: 0, total: 1 },
            locked: false,
            locked_at: null,
            created_at: "2026-01-01T00:00:00Z",
          },
        },
      });
    });

    const startAnalysisBtn = await screen.findByRole("button", { name: /^start analysis$/i });
    fireEvent.click(startAnalysisBtn);
    expect(lockSpy).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole("button", { name: /approve all/i }));
    await waitFor(() => {
      expect(screen.queryByText(/Pending Ledger Issue/i)).not.toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: /^start analysis$/i }));

    await waitFor(() => {
      expect(lockSpy).toHaveBeenCalledWith("t-gate");
      expect(startSpy).toHaveBeenCalledTimes(1);
    });
    expect(callOrder).toEqual(["lockIssues", "startAnalysis"]);

    act(() => {
      progressHandler?.({
        task_id: "t-gate",
        status: "PROCESSING",
        progress: 45,
        message: "Applying cleaning rules & transformations...",
      });
    });

    const progressPanel = screen.getByRole("region", { name: "Audit progress" });
    const progressHeading = within(progressPanel).getByRole("heading", { name: "Preparing your data" });
    const progressHeader = progressHeading.closest("header");
    const activity = within(progressPanel).getByRole("status");
    const animation = within(progressPanel).getByRole("region", { name: "Pipeline preview" });
    const privacy = screen.getByRole("heading", { name: "Zero-Persistence Privacy Architecture" });
    expect(progressHeader).toHaveTextContent("Applying cleaning rules & transformations...");
    expect(activity).toHaveTextContent("Currently running");
    expect(activity).toHaveTextContent("Applying cleaning rules & transformations...");
    expect(animation).toHaveTextContent("Normalize revenue");
    expect(animation.parentElement).toBe(progressPanel);
    expect(activity.compareDocumentPosition(animation) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(animation.compareDocumentPosition(privacy) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();

    for (const [progress, message, preview] of [
      [60, "Running deep statistical analysis...", "Compare regions"],
      [75, "Generating charts and AI insights concurrently...", "36.4%"],
      [90, "Compiling PDF Report via Typst engine...", "Layout"],
      [95, "Rendering PDF...", "PDF"],
    ] as const) {
      act(() => {
        progressHandler?.({ task_id: "t-gate", status: "PROCESSING", progress, message });
      });
      expect(progressHeader).toHaveTextContent(message);
      expect(activity).toHaveTextContent(message);
      expect(within(animation).getByText(preview)).toBeInTheDocument();
    }

    expect(within(progressPanel).getByRole("progressbar", { name: "Dataset processing" })).toHaveAttribute("aria-valuenow", "95");
    expect(within(progressPanel).getByText("Report").closest("li")).toHaveAttribute("aria-current", "step");
  });

  it("Dashboard loads recent datasets from backend and renders real empty state instead of fake demo row", async () => {
    const recentSpy = vi.spyOn(api, "listRecentDatasets").mockResolvedValueOnce({
      datasets: [
        {
          task_id: "real-ds-1",
          filename: "enterprise_orders_2026.csv",
          rows: 1500,
          columns_count: 10,
          columns: ["order_id", "amount"],
          numeric_columns: ["amount"],
          categorical_columns: ["order_id"],
          created_at: "2026-10-01T12:00:00Z",
        },
      ],
    });

    render(
      <MemoryRouter>
        <Dashboard />
      </MemoryRouter>,
    );

    await waitFor(() => {
      expect(screen.getByText("enterprise_orders_2026.csv")).toBeInTheDocument();
    });
    expect(screen.queryByText(/demo_audit_01/i)).not.toBeInTheDocument();
    expect(recentSpy).toHaveBeenCalledWith(20);

    cleanup();
    vi.spyOn(api, "listRecentDatasets").mockResolvedValueOnce({ datasets: [] });
    render(
      <MemoryRouter>
        <Dashboard />
      </MemoryRouter>,
    );

    await waitFor(() => {
      expect(screen.getByText("No Audits Found")).toBeInTheDocument();
    });
  });

  it("retries unavailable history and ignores legacy browser-wide records", async () => {
    localStorage.setItem("getreport_audit_history", JSON.stringify([
      { task_id: "old-id", filename: "cached.csv" },
    ]));
    try {
      vi.spyOn(api, "listRecentDatasets")
        .mockRejectedValueOnce(new Error("Unavailable"))
        .mockResolvedValueOnce({ datasets: [] });
      render(<MemoryRouter><Dashboard /></MemoryRouter>);
      expect(await screen.findByRole("alert")).toHaveTextContent("Audit history could not be loaded");
      fireEvent.click(screen.getByRole("button", { name: "Try again" }));
      expect(await screen.findByText("No Audits Found")).toBeInTheDocument();
      expect(screen.queryByText("cached.csv")).toBeNull();
    } finally {
      localStorage.removeItem("getreport_audit_history");
    }
  });

  it("ChatInterface hydrates saved Golden KPIs, deletes via server id, and restores welcome prompt on Clear", async () => {
    vi.spyOn(api, "getGoldenQueries").mockResolvedValueOnce([
      {
        id: "gq-srv-1",
        task_id: "t-chat",
        question: "Top revenue region",
        sql_query: "SELECT region FROM dataset LIMIT 1",
        description: "Saved test",
        created_at: "2026-01-01T00:00:00Z",
      },
    ]);
    const deleteSpy = vi.spyOn(api, "deleteGoldenQuery").mockResolvedValueOnce({
      status: "ok",
      deleted: true,
      query_id: "gq-srv-1",
    });

    render(<ChatInterface taskId="t-chat" />);

    await waitFor(() => {
      expect(screen.getByText("Golden KPIs (1):")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByLabelText("Delete Golden KPI Top revenue region"));
    await waitFor(() => {
      expect(deleteSpy).toHaveBeenCalledWith("t-chat", "gq-srv-1");
    });

    fireEvent.click(screen.getByRole("button", { name: /clear chat/i }));
    const confirmBtn = await screen.findByRole("button", { name: /clear all\?/i });
    fireEvent.click(confirmBtn);
    expect(screen.getByText(/completed the data audit and created the full pdf report/i)).toBeInTheDocument();
  });

  it("refreshes the BI query with the default chart palette", async () => {
    vi.spyOn(api, "getSupersetSchema").mockResolvedValue({
      task_id: "t-bi",
      total_rows: 10,
      total_columns: 2,
      columns: [
        {
          name: "dept",
          type: 1,
          type_name: "VARCHAR",
          is_numeric: false,
          is_temporal: false,
          null_count: 0,
          unique_values: 2,
        },
        {
          name: "revenue",
          type: 2,
          type_name: "DOUBLE",
          is_numeric: true,
          is_temporal: false,
          null_count: 0,
          unique_values: 10,
        },
      ],
      numeric_columns: ["revenue"],
      categorical_columns: ["dept"],
      temporal_columns: [],
      color_palettes: ["emerald"],
    });

    const querySpy = vi.spyOn(api, "querySupersetExplore").mockResolvedValue({
      task_id: "t-bi",
      chart_type: "bar",
      dimension: "dept",
      aggregate: "count",
      metric_label: "count",
      row_limit: 50,
      kpis: {
        metric_label: "count",
        dimension_label: "dept",
        total_rows: 10,
        unique_categories: 2,
        sum: 300,
        mean: 150,
        min: 100,
        max: 200,
      },
      records: [],
      total_groups: 2,
      echarts_option: {},
    });

    render(
      <SupersetExploreStudio
        taskId="t-bi"
        datasetName="sales.csv"
        initialInfo={{
          rows: 10,
          columns: ["dept", "revenue"],
          numeric_columns: ["revenue"],
          categorical_columns: ["dept"],
        }}
      />,
    );

    await waitFor(() => {
      expect(querySpy).toHaveBeenCalledTimes(1);
    });

    fireEvent.click(screen.getByRole("button", { name: /refresh/i }));

    await waitFor(() => {
      expect(querySpy).toHaveBeenCalledTimes(2);
    });

    expect(screen.queryByText(/^(color palette|chart colors)$/i)).not.toBeInTheDocument();
    expect(querySpy.mock.lastCall?.[0]).toMatchObject({ color_palette: "supersetColors" });

    fireEvent.click(screen.getByRole("button", { name: "Step line" }));
    await waitFor(() => expect(querySpy.mock.lastCall?.[0]).toMatchObject({ chart_type: "echarts_step_line" }));
    expect(screen.getByRole("button", { name: "Step line" })).toHaveAttribute("aria-pressed", "true");

    const previousRequests = querySpy.mock.calls.length;
    fireEvent.click(screen.getByRole("button", { name: "Heatmap" }));
    expect(screen.getByText("Choose a secondary breakdown for the heatmap.")).toBeInTheDocument();
    expect(querySpy).toHaveBeenCalledTimes(previousRequests);
  });

  it("useTaskStatus resets progress/state on disconnect and falls back to WebSocket on SSE error", async () => {
    let sseErrorCb: ((err: Event) => void) | undefined;
    let sseProgressCb: ((data: StatusResponse) => void) | undefined;

    vi.spyOn(api, "getTaskStatus").mockResolvedValue({
      task_id: "t-ws",
      status: "PROCESSING",
      progress: 10,
      message: "Running",
    });
    vi.spyOn(api, "subscribeTaskStatus").mockImplementation((_taskId, callbacks) => {
      sseProgressCb = callbacks.onProgress;
      sseErrorCb = callbacks.onError;
      return () => {};
    });
    const wsSpy = vi.spyOn(api, "subscribeWebSocketStatus").mockReturnValue(() => {});

    const initialTaskId: string | undefined = "t-ws";
    const { result, rerender } = renderHook(
      (id: string | undefined) => useTaskStatus(id),
      { initialProps: initialTaskId },
    );

    await waitFor(() => {
      expect(sseProgressCb).toBeDefined();
    });

    act(() => {
      sseProgressCb?.({
        task_id: "t-ws",
        status: "PROCESSING",
        progress: 64,
        message: "Halfway done",
      });
    });
    expect(result.current.progress).toBe(64);

    act(() => {
      sseErrorCb?.(new Event("error"));
    });
    expect(wsSpy).toHaveBeenCalledWith("t-ws", expect.any(Object));

    rerender(undefined);
    expect(result.current.progress).toBe(0);
    expect(result.current.message).toBe("");
    expect(result.current.error).toBeNull();
    expect(result.current.result).toBeNull();
  });

  it("keeps the report open until Snowflake extract deletion is complete", async () => {
    vi.spyOn(window, "confirm").mockReturnValue(true);
    const message = "Waiting for the import to cancel.";
    vi.spyOn(api, "deleteSnowflakeExtract")
      .mockResolvedValueOnce({ task_id: "t-snowflake", status: "CANCELLING", deleted_files: 0, message })
      .mockResolvedValueOnce({ task_id: "t-snowflake", status: "DELETED", deleted_files: 1, message: "Deleted." });
    const onReset = vi.fn();
    const toast = vi.fn();
    const { result } = renderHook(() => useReportPdfFlow({
      step: "preview",
      taskId: "t-snowflake",
      filename: "orders.parquet",
      onComplete: vi.fn(),
      onReset,
      toast,
    }));

    await act(() => result.current.handleDeleteExtract());
    expect(onReset).not.toHaveBeenCalled();
    expect(toast).toHaveBeenLastCalledWith({ title: "Cancelling Snowflake import", description: message });

    await act(() => result.current.handleDeleteExtract());
    expect(onReset).toHaveBeenCalledTimes(1);
    expect(toast).toHaveBeenLastCalledWith(expect.objectContaining({ title: "Extract Purged" }));
  });

  it("ReportGeneration polls report readiness, preserves PDF blob URL, and renders Overview & Export Hub without Graph & Concepts", async () => {
    const statusSpy = vi.spyOn(api, "getReportStatus").mockResolvedValue({ status: "ready" });
    const blobSpy = vi
      .spyOn(api, "downloadReportBlob")
      .mockResolvedValue(new Blob(["%PDF-1.4\n"], { type: "application/pdf" }));
    vi.spyOn(api, "getHiPlotData").mockResolvedValue({
      total_rows: 20,
      sampled_rows: 20,
      dimensions: [],
      datapoints: [],
    });
    vi.spyOn(api, "getSqlSchema").mockResolvedValue({
      task_id: "t-rep",
      success: true,
      engine: "duckdb",
      total_tables: 0,
      tables: [],
    });

    const onComplete = vi.fn();
    const { rerender } = render(
      <ReportGeneration
        step="generating"
        taskId="t-rep"
        filename="quarterly_sales.csv"
        info={makeSampleInfo()}
        analysis={makeSampleAnalysis()}
        charts={{}}
        insights={makeSampleInsights()}
        onComplete={onComplete}
        onReset={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(statusSpy).toHaveBeenCalledWith("t-rep");
      expect(blobSpy).toHaveBeenCalledWith("t-rep");
      expect(onComplete).toHaveBeenCalledTimes(1);
    });

    expect(window.URL.createObjectURL).toHaveBeenCalledTimes(1);
    expect(window.URL.revokeObjectURL).not.toHaveBeenCalled();

    rerender(
      <ReportGeneration
        step="complete"
        taskId="t-rep"
        filename="quarterly_sales.csv"
        info={makeSampleInfo()}
        analysis={makeSampleAnalysis()}
        charts={{}}
        insights={makeSampleInsights()}
        onComplete={onComplete}
        onReset={vi.fn()}
      />,
    );

    expect(screen.getByText("Overview")).toBeInTheDocument();
    expect(screen.getByText("Unavailable")).toBeInTheDocument();
    expect(screen.queryByText("Graph & Concepts")).not.toBeInTheDocument();
    expect(screen.getByText("Export Hub")).toBeInTheDocument();
    const tabsList = screen.getByRole("tablist");
    expect(tabsList.className).toContain("justify-between");
    expect(tabsList.className).toContain("flex-wrap");
    expect(tabsList.className).not.toContain("flex-nowrap");
    expect(within(tabsList).getAllByRole("tab").slice(0, 3)).toEqual([
      within(tabsList).getByRole("tab", { name: "Overview" }),
      within(tabsList).getByRole("tab", { name: "Before & after" }),
      within(tabsList).getByRole("tab", { name: /Visual Analytics/ }),
    ]);

    fireEvent.keyDown(screen.getByRole("tab", { name: "Before & after" }), { key: "Enter" });
    expect(screen.getByText("A before-and-after comparison is unavailable for this audit.")).toBeInTheDocument();
  });

  it("opens the before-and-after report tab by request, searches columns, and loads masked row examples", async () => {
    vi.spyOn(api, "getHiPlotData").mockResolvedValue({
      total_rows: 20,
      sampled_rows: 0,
      dimensions: [],
      datapoints: [],
    });
    const rowsSpy = vi.spyOn(api, "getComparisonRows").mockResolvedValue({
      status: "ready",
      expires_at: Math.floor(Date.now() / 1000) + 3600,
      edited_count: 1,
      removed_count: 1,
      edited: [{ source_row: 7, changed_cells: 1, cells: [{ column: "revenue", before: "Missing", after: "150" }] }],
      removed: [{ source_row: 10, reason: "Exact duplicate removed", cells: [{ column: "revenue", before: "150" }] }],
    });
    render(
      <ReportGeneration
        step="complete"
        taskId="t-compare"
        filename="quarterly_sales.csv"
        info={makeSampleInfo()}
        comparison={{
          summary: {
            rows: { before: 21, after: 20, delta: -1 },
            cols: { before: 2, after: 2, delta: 0 },
            completeness: { before: 95, after: 100, delta: 5 },
            uniqueness: { before: 95, after: 100, delta: 5 },
          },
          columns: {
            revenue: {
              dtype_before: "String",
              dtype_after: "Float64",
              metrics: [{ metric: "missing_count", before: 1, after: 0, delta: -1 }],
            },
          },
        }}
        columnNames={{ "Sales Revenue": "revenue" }}
        analysis={makeSampleAnalysis()}
        charts={{}}
        insights={makeSampleInsights()}
        onComplete={vi.fn()}
        onReset={vi.fn()}
        requestedTab={{ tab: "before-after", nonce: 1 }}
      />,
    );

    expect(screen.getByRole("tab", { name: "Before & after" })).toHaveAttribute("aria-selected", "true");
    const panel = screen.getByRole("tabpanel", { name: "Before & after" });
    expect(within(panel).getByText("21")).toBeInTheDocument();
    const comparison = within(panel).getByRole("table", { name: "Column comparison" });
    expect(within(comparison).getByText("Float64")).toBeInTheDocument();
    expect(within(comparison).getByText(/^1 \(/)).toBeInTheDocument();
    expect(within(comparison).getByText("0 (0%)")).toBeInTheDocument();

    const search = within(panel).getByRole("searchbox", { name: "Search comparison columns" });
    fireEvent.change(search, { target: { value: "sales revenue" } });
    expect(within(comparison).getByText("Before Sales Revenue")).toBeInTheDocument();
    fireEvent.change(search, { target: { value: "unknown column" } });
    expect(within(panel).getByRole("status")).toHaveTextContent("No columns match your search.");

    expect(rowsSpy).not.toHaveBeenCalled();
    fireEvent.click(within(panel).getByRole("button", { name: "View row examples" }));
    const edited = await within(panel).findByRole("tabpanel", { name: "Edited rows (1)" });
    expect(within(edited).getByText(/Row 7/)).toBeInTheDocument();
    fireEvent.keyDown(within(panel).getByRole("tab", { name: "Removed rows (1)" }), { key: "Enter" });
    expect(within(panel).getByRole("tabpanel", { name: "Removed rows (1)" })).toHaveTextContent("Exact duplicate removed");
    expect(rowsSpy).toHaveBeenCalledWith("t-compare", expect.any(AbortSignal));
  });
});
