import React, { Suspense, useMemo } from "react";
import {
  AlignLeft,
  BarChart3,
  Check,
  Copy,
  Database,
  Download,
  FileSpreadsheet,
  Loader2,
  Maximize2,
  Minimize2,
  RefreshCw,
  Sliders,
  Table2,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { ExploreTelemetryDeck } from "./ExploreTelemetryDeck";
import type { SupersetExploreStudioProps } from "./bi-studio/constants";
import { useSupersetExplore } from "./bi-studio/useSupersetExplore";
import { lazyWithRetry } from "@/lib/lazyWithRetry";
import { Link } from "react-router-dom";
import { ExploreControlsSidebar } from "./bi-studio/ExploreControlsSidebar";
import { ExploreDataTable } from "./bi-studio/ExploreDataTable";

const NativeEChartsView = lazyWithRetry(
  () => import("./bi-studio/NativeEChartsView").then(({ NativeEChartsView }) => ({ default: NativeEChartsView })),
  "NativeEChartsView",
);

function ExploreObservationsStrip({ insights }: { insights: any[] }) {
  return (
    <div className="rounded-xl border border-border bg-muted p-3.5 sm:p-4 space-y-2.5">
      <div className="flex items-center justify-between pb-1 border-b border-border">
        <div className="flex items-center gap-2">
          <span className="h-1.5 w-1.5 rounded-full bg-secondary" />
          <h4 className="text-[11px] font-mono uppercase tracking-[0.08em] text-muted-foreground font-medium">
            Key Observations &amp; Patterns
          </h4>
        </div>
        <span className="text-[10px] font-mono text-muted-foreground">
          {insights.length} observations
        </span>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
        {insights.map((ins: any) => (
          <div
            key={ins.id}
            className="group relative flex flex-col justify-between rounded-lg border border-border bg-muted p-3 transition-colors hover:border-border"
          >
            <div className="flex items-center justify-between gap-2 mb-1">
              <span className="text-[10px] font-mono font-medium uppercase tracking-wider text-muted-foreground">
                {ins.badge || "Observation"}
              </span>
              <span className="text-[10px] font-mono text-muted-foreground">
                {ins.type || "pattern"}
              </span>
            </div>
            <div>
              <h5 className="text-xs font-sans font-semibold text-foreground tracking-tight">
                {ins.title}
              </h5>
              <p className="text-[11.5px] leading-relaxed text-muted-foreground mt-1 font-sans">
                {ins.description}
              </p>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

export const SupersetExploreStudio: React.FC<SupersetExploreStudioProps> = (props) => {
  const { datasetName: initialDatasetName, allowDatasetSwitching = true } = props;
  const ex = useSupersetExplore(props);

  const totalMetricSum = useMemo(() => {
    const records = ex.queryResult?.records;
    if (!Array.isArray(records)) return 0;
    return records.reduce(
      (acc: number, r: any) =>
        acc + (r?.value !== null && r?.value !== undefined && r.value.constructor === Number && Number.isFinite(r.value) ? Math.abs(Number(r.value)) : 0),
      0,
    );
  }, [ex.queryResult?.records]);

  const totalRowCount = useMemo(() => {
    const records = ex.queryResult?.records;
    if (!Array.isArray(records)) return 0;
    return records.reduce(
      (acc: number, r: any) =>
        acc + (r?.count !== null && r?.count !== undefined && r.count.constructor === Number && Number.isFinite(r.count) ? Number(r.count) : 0),
      0,
    );
  }, [ex.queryResult?.records]);

  const filteredAndSortedRecords = useMemo(() => {
    const records = ex.queryResult?.records;
    if (!Array.isArray(records)) return [];
    let list = [...records];

    if (ex.tableSearch.trim()) {
      const q = ex.tableSearch.toLowerCase().trim();
      list = list.filter((r) =>
        Object.values(r).some((val) => val !== null && val !== undefined && String(val).toLowerCase().includes(q)),
      );
    }

    list.sort((a, b) => {
      const aVal = a[ex.tableSortCol];
      const bVal = b[ex.tableSortCol];
      if (
        aVal !== null &&
        bVal !== null &&
        aVal !== undefined &&
        bVal !== undefined &&
        aVal.constructor === Number &&
        bVal.constructor === Number &&
        Number.isFinite(aVal) &&
        Number.isFinite(bVal)
      ) {
        return ex.tableSortDir === "asc" ? Number(aVal) - Number(bVal) : Number(bVal) - Number(aVal);
      }
      const strA = String(aVal ?? "");
      const strB = String(bVal ?? "");
      return ex.tableSortDir === "asc" ? strA.localeCompare(strB) : strB.localeCompare(strA);
    });

    return list;
  }, [ex.queryResult?.records, ex.tableSearch, ex.tableSortCol, ex.tableSortDir]);

  const totalPages = Math.max(1, Math.ceil(filteredAndSortedRecords.length / ex.tablePageSize));
  const paginatedRecords = useMemo(() => {
    const start = (ex.tablePage - 1) * ex.tablePageSize;
    return filteredAndSortedRecords.slice(start, start + ex.tablePageSize);
  }, [filteredAndSortedRecords, ex.tablePage, ex.tablePageSize]);

  const displayName = initialDatasetName || ex.activeDatasetMeta?.filename || "Active Dataset";
  const selectedColMeta = ex.schemaColumns.find((c) => c.name === ex.dimension);
  const isTemporalDimension =
    Boolean(selectedColMeta?.is_temporal) || (Array.isArray(ex.temporalCols) && ex.temporalCols.includes(ex.dimension));
  const showChartCanvas = ex.viewMode === "chart" && ex.chartType !== "table";
  const chartOption = ex.queryResult?.echarts_option;
  const chartMessage = ex.chartInputIssue || ex.queryError || (showChartCanvas && !chartOption?.series && chartOption?.title?.text) || "";
  const hasChartData = Boolean(chartOption?.series?.length) && (ex.queryResult?.records?.length ?? 0) > 0;
  const hasResult = Boolean(ex.queryResult && !ex.chartInputIssue && !ex.queryError);
  const activeRowsCount = ex.activeDatasetMeta?.rows;

  return (
    <div
      className={`w-full rounded-lg border border-border bg-card text-foreground overflow-hidden ${
        ex.isFullscreen ? "fixed inset-0 z-50 rounded-none p-4 bg-card overflow-y-auto" : ""
      }`}
    >
      <div className="px-3.5 sm:px-5 py-3 border-b border-border bg-card flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div className="flex items-center gap-2.5 sm:gap-3 min-w-0 w-full sm:w-auto">
          <div className="h-9 w-9 rounded-xl bg-secondary border border-border flex items-center justify-center text-foreground shrink-0">
            <Sliders className="h-4 w-4" />
          </div>
          <div className="min-w-0">
            <div className="flex items-center gap-2 flex-wrap">
              <span className="text-sm font-semibold tracking-tight text-foreground truncate">
                Interactive Visual Analytics
              </span>
            </div>

            <div className="flex items-center gap-2 mt-0.5 text-xs text-muted-foreground">
              {allowDatasetSwitching && ex.availableDatasets.length > 1 ? (
                <div className="flex items-center gap-1.5">
                  <Database className="h-3.5 w-3.5 text-muted-foreground" />
                  <select
                    id="dataset-select"
                    aria-label="Select dataset to explore"
                    value={ex.selectedTaskId}
                    onChange={(e) => ex.selectDataset(e.target.value)}
                    className="max-w-[180px] truncate rounded border border-input bg-card px-2 py-1 text-xs text-foreground sm:max-w-xs"
                  >
                    {ex.availableDatasets.map((d) => (
                      <option key={d.task_id} value={d.task_id}>
                        {d.filename}{d.rows != null && Number.isFinite(d.rows) ? ` (${d.rows.toLocaleString()} rows)` : ""}
                      </option>
                    ))}
                  </select>
                </div>
              ) : (
                <div className="flex min-w-0 flex-wrap items-center gap-2 font-mono">
                  <Database className="h-3.5 w-3.5 shrink-0 text-muted-foreground" />
                  <span className="min-w-0 break-words font-medium text-foreground">{displayName}</span>
                  {activeRowsCount !== undefined && activeRowsCount !== null && (
                    <span>• {Number.isFinite(activeRowsCount) ? activeRowsCount.toLocaleString() : activeRowsCount} rows</span>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-1.5 sm:gap-2 shrink-0 self-end sm:self-auto">
          {ex.filters.length > 0 && (
            <Badge
              variant="outline"
              className="bg-brand/10 text-brand border-brand/40 text-xs px-2 py-0.5 rounded-lg font-mono"
            >
              {ex.filters.length} Filter{ex.filters.length > 1 ? "s" : ""}
            </Badge>
          )}

          <Button
            size="sm"
            variant="outline"
            onClick={() => void ex.executeQuery(undefined, true)}
            disabled={!ex.selectedTaskId || ex.executing || ex.loadingSchema || ex.schemaError || Boolean(ex.chartInputIssue)}
            aria-label="Refresh query"
            className="h-8 rounded-lg border-border bg-card hover:bg-accent text-xs text-foreground gap-1.5 cursor-pointer"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${ex.executing ? "animate-spin" : ""}`} />
            <span className="hidden sm:inline">Refresh</span>
          </Button>

          <Button
            size="sm"
            variant="outline"
            onClick={() => void ex.handleCopyChartImage()}
            disabled={!hasResult || ex.executing || !hasChartData || !showChartCanvas || Boolean(chartMessage)}
            className="h-8 rounded-lg border-border bg-card hover:bg-accent text-xs text-foreground gap-1.5 cursor-pointer"
            title="Copy chart image to clipboard"
          >
            {ex.copiedChart ? <Check className="h-3.5 w-3.5 text-success" /> : <Copy className="h-3.5 w-3.5" />}
            <span className="hidden sm:inline">{ex.copiedChart ? "Copied" : "Copy"}</span>
          </Button>

          <Button
            size="sm"
            variant="outline"
            onClick={ex.handleExportChart}
            disabled={!hasResult || ex.executing || !hasChartData || !showChartCanvas || Boolean(chartMessage)}
            className="h-8 rounded-lg border-border bg-card hover:bg-accent text-xs text-foreground gap-1.5 cursor-pointer"
            title="Export chart as PNG"
          >
            <Download className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">PNG</span>
          </Button>

          <Button
            size="sm"
            variant="outline"
            onClick={ex.handleExportCsv}
            disabled={!hasResult || ex.executing || !ex.queryResult?.records?.length}
            className="h-8 rounded-lg border-border bg-card hover:bg-accent text-xs text-foreground gap-1.5 cursor-pointer"
            title="Export grouped data to CSV"
          >
            <FileSpreadsheet className="h-3.5 w-3.5 text-success" />
            <span className="hidden sm:inline">CSV</span>
          </Button>

          <Button
            size="sm"
            variant="ghost"
            onClick={() => ex.setIsFullscreen(!ex.isFullscreen)}
            className="h-8 w-8 p-0 rounded-lg text-muted-foreground hover:text-foreground cursor-pointer"
            title={ex.isFullscreen ? "Exit Fullscreen" : "Fullscreen"}
          >
            {ex.isFullscreen ? <Minimize2 className="h-4 w-4" /> : <Maximize2 className="h-4 w-4" />}
          </Button>
        </div>
      </div>

      {ex.schemaError ? (
        <div className="space-y-3 p-4 sm:p-6" role="alert">
          <h3 className="font-semibold">This dataset could not be opened</h3>
          <p className="text-sm text-muted-foreground">The audit may have expired. Choose another dataset or run a new audit.</p>
          <div className="flex flex-wrap items-center gap-3">
            <Button variant="outline" onClick={ex.retrySchema}>Try again</Button>
            <Link className="editorial-link" to="/workspace">Open workspace</Link>
          </div>
        </div>
      ) : <>
      <div className="lg:hidden px-3.5 py-2.5 bg-card border-b border-border flex items-center justify-center">
        <div className="grid grid-cols-2 p-1 rounded-xl bg-secondary border border-border w-full max-w-sm">
          <button
            type="button"
            aria-pressed={ex.mobileTab === "chart"}
            onClick={() => ex.setMobileTab("chart")}
            className={`flex items-center justify-center gap-1.5 py-1.5 px-3 rounded-lg text-xs font-medium transition cursor-pointer ${
              ex.mobileTab === "chart"
                ? "bg-primary text-primary-foreground border border-primary font-semibold"
                : "text-muted-foreground hover:text-foreground"
            }`}
          >
            <BarChart3 className="h-3.5 w-3.5 text-success" />
            <span>Chart &amp; Visuals</span>
          </button>
          <button
            type="button"
            aria-pressed={ex.mobileTab === "controls"}
            onClick={() => ex.setMobileTab("controls")}
            className={`flex items-center justify-center gap-1.5 py-1.5 px-3 rounded-lg text-xs font-medium transition cursor-pointer ${
              ex.mobileTab === "controls"
                ? "bg-primary text-primary-foreground border border-primary font-semibold"
                : "text-muted-foreground hover:text-foreground"
            }`}
          >
            <Sliders className="h-3.5 w-3.5 text-warning" />
            <span>Query Controls</span>
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 min-h-[640px]">
        <ExploreControlsSidebar
          mobileVisible={ex.mobileTab === "controls"}
          recommendations={ex.recommendations}
          onApplyRecommendation={ex.applyRecommendation}
          chartType={ex.chartType}
          setChartType={ex.setChartType}
          dimension={ex.dimension}
          onChangeDimension={(next) => {
            ex.setDimension(next);
            ex.setTimeGrain("");
            if (next === ex.secondaryDimension) ex.setSecondaryDimension("");
          }}
          schemaColumns={ex.schemaColumns}
          isTemporalDimension={isTemporalDimension}
          timeGrain={ex.timeGrain}
          setTimeGrain={ex.setTimeGrain}
          secondaryMetric={ex.secondaryMetric}
          setSecondaryMetric={ex.setSecondaryMetric}
          secondaryAggregate={ex.secondaryAggregate}
          setSecondaryAggregate={ex.setSecondaryAggregate}
          numericCols={ex.numericCols}
          aggregate={ex.aggregate}
          setAggregate={ex.setAggregate}
          metric={ex.metric}
          setMetric={ex.setMetric}
          secondaryDimension={ex.secondaryDimension}
          setSecondaryDimension={ex.setSecondaryDimension}
          barMode={ex.barMode}
          setBarMode={ex.setBarMode}
          filters={ex.filters}
          onAddFilter={ex.addFilter}
          onRemoveFilter={ex.removeFilter}
          onUpdateFilter={ex.updateFilter}
          rowLimit={ex.rowLimit}
          setRowLimit={ex.setRowLimit}
          sortOrder={ex.sortOrder}
          setSortOrder={ex.setSortOrder}
          onMobileViewChart={() => ex.setMobileTab("chart")}
        />

        <div
          className={`lg:col-span-8 p-3.5 sm:p-6 flex flex-col justify-between space-y-4 sm:space-y-6 bg-muted ${
            ex.mobileTab === "chart" ? "flex" : "hidden lg:flex"
          }`}
        >
          {hasResult && ex.queryResult?.kpis && (
            <ExploreTelemetryDeck
              queryResult={ex.queryResult}
              aggregate={ex.aggregate}
              metric={ex.metric}
              dimension={ex.dimension}
            />
          )}

          {hasResult && ex.queryResult?.smart_insights && ex.queryResult.smart_insights.length > 0 && (
            <ExploreObservationsStrip insights={ex.queryResult.smart_insights} />
          )}

          <div className="flex-1 min-h-[400px] sm:min-h-[480px] rounded-xl border border-border bg-muted p-3.5 sm:p-5 flex flex-col relative">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-border mb-3">
              <div className="flex items-center gap-1 bg-muted p-0.5 rounded-lg border border-border">
                <button
                  type="button"
                  onClick={() => ex.setViewMode("chart")}
                  className={`px-3 py-1.5 rounded-md text-xs font-medium transition cursor-pointer flex items-center gap-1.5 ${
                    ex.viewMode === "chart"
                      ? "bg-primary text-primary-foreground font-semibold"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  <BarChart3 className="h-3.5 w-3.5" />
                  <span>Visual Chart</span>
                </button>
                <button
                  type="button"
                  onClick={() => ex.setViewMode("data")}
                  className={`px-3 py-1.5 rounded-md text-xs font-medium transition cursor-pointer flex items-center gap-1.5 ${
                    ex.viewMode === "data"
                      ? "bg-primary text-primary-foreground font-semibold"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  <Table2 className="h-3.5 w-3.5" />
                  <span>Aggregated Data</span>
                  <span className="ml-1 text-[10px] px-1.5 py-0.2 rounded-full bg-muted tabular-nums">
                    {ex.queryResult?.records?.length ?? 0}
                  </span>
                </button>
              </div>

              <div className="flex items-center gap-2 flex-wrap text-xs font-sans">
                {ex.viewMode === "chart" && (ex.chartType === "echarts_bar" || ex.chartType === "echarts_horizontal_bar") && (
                  <Button
                    size="sm"
                    variant="outline"
                    onClick={() => ex.setChartType(ex.chartType === "echarts_bar" ? "echarts_horizontal_bar" : "echarts_bar")}
                    className="h-7 px-2 rounded-lg text-[11px] gap-1 border-border bg-card hover:bg-accent cursor-pointer"
                    title="Toggle Vertical Column vs Horizontal Ranking"
                  >
                    {ex.chartType === "echarts_bar" ? <AlignLeft className="h-3 w-3" /> : <BarChart3 className="h-3 w-3" />}
                    <span>{ex.chartType === "echarts_bar" ? "Horizontal Rank" : "Vertical Column"}</span>
                  </Button>
                )}

                <div className="text-xs text-muted-foreground font-mono truncate hidden md:inline">
                  {ex.queryResult?.metric_label} by {ex.dimension}
                  {ex.timeGrain && <span className="text-brand ml-1">({ex.timeGrain})</span>}
                </div>
              </div>
            </div>

            {ex.executing && (
              <div role="status" className="absolute inset-0 bg-muted/90 flex flex-col items-center justify-center z-20 gap-2 rounded-lg">
                <Loader2 className="h-6 w-6 motion-safe:animate-spin text-foreground" />
                <span className="text-xs font-mono text-muted-foreground">Computing visual analytics...</span>
              </div>
            )}

            {showChartCanvas && hasChartData && !chartMessage && (
              <div className="flex-1 min-w-0 w-full">
                <Suspense fallback={<p role="status" className="min-h-[320px] p-4 text-sm text-muted-foreground">Loading chart…</p>}>
                  <NativeEChartsView
                    option={chartOption}
                    onChartClick={ex.handleChartClick}
                    chartRef={ex.nativeChartInstanceRef}
                    height={ex.isFullscreen ? "min(72vh, 48rem)" : "clamp(19rem, 60vw, 29rem)"}
                  />
                </Suspense>
              </div>
            )}

            {(chartMessage || (showChartCanvas && !hasChartData)) && !ex.executing && (
              <div className="flex-1 w-full min-h-[280px] flex flex-col items-center justify-center p-6 text-center border border-dashed border-border rounded-lg bg-muted">
                <div className="h-12 w-12 rounded-lg bg-secondary border border-border flex items-center justify-center text-muted-foreground mb-3">
                  <BarChart3 className="h-6 w-6 text-muted-foreground" />
                </div>
                <h3 className="text-sm font-semibold text-foreground">{chartMessage || "No chart data yet"}</h3>
                <p className="text-xs text-muted-foreground max-w-sm mt-1">
                  {!chartMessage && "Try adjusting the dimension, metric, or filters."}
                </p>
              </div>
            )}

            {(ex.viewMode === "data" || ex.chartType === "table") && hasResult && ex.queryResult?.records && (
              <ExploreDataTable
                dimension={ex.queryResult.dimension}
                secondaryDimension={ex.queryResult.secondary_dimension || ""}
                metricLabel={ex.queryResult.metric_label}
                tableSearch={ex.tableSearch}
                onSearchChange={ex.setTableSearch}
                tableSortCol={ex.tableSortCol}
                tableSortDir={ex.tableSortDir}
                onSortClick={ex.handleSortClick}
                tablePage={ex.tablePage}
                onPageChange={ex.setTablePage}
                tablePageSize={ex.tablePageSize}
                onPageSizeChange={ex.setTablePageSize}
                totalPages={totalPages}
                filteredRecordsCount={filteredAndSortedRecords.length}
                paginatedRecords={paginatedRecords}
                totalMetricSum={totalMetricSum}
                totalRowCount={totalRowCount}
                onFilterValueClick={(val) => ex.handleChartClick({ name: val })}
                onCopyRowJson={(row) => {
                  navigator.clipboard.writeText(JSON.stringify(row, null, 2));
                  ex.toast({ title: "Row Copied", description: "Row JSON copied to clipboard." });
                }}
              />
            )}
          </div>

          <div className="flex items-center justify-between text-xs text-muted-foreground pt-2 border-t border-border font-mono">
            <span>{ex.queryResult?.total_groups !== undefined ? `${ex.queryResult.total_groups.toLocaleString()} groups computed` : "Ready"}</span>
            <span>{ex.queryResult?.records?.length ? `Displaying top ${ex.queryResult.records.length} records` : ""}</span>
          </div>
        </div>
      </div>
      </>}
    </div>
  );
};
