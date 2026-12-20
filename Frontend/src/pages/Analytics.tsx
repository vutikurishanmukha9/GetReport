import React, { Suspense, lazy } from "react";
import { Header } from "@/components/Header";
import { Footer } from "@/components/Footer";
import { SupersetExploreStudio } from "@/components/SupersetExploreStudio";
import { ErrorBoundary } from "@/components/ErrorBoundary";
import { Database, Activity, BarChart3, Terminal, Loader2 } from "lucide-react";
import { Link, useSearchParams } from "react-router-dom";
import { cn } from "@/lib/utils";

const DuckDBSqlStudio = lazy(() => import("@/components/DuckDBSqlStudio"));

export const Analytics: React.FC = () => {
  const [searchParams, setSearchParams] = useSearchParams();
  const initialTaskId = searchParams.get("taskId") || undefined;
  const studioParam = searchParams.get("studio");
  const studioMode: "bi" | "sql" = studioParam === "sql" ? "sql" : "bi";
  const initialSql = searchParams.get("sql") || undefined;

  const switchStudioMode = (nextMode: "bi" | "sql") => {
    const nextParams = new URLSearchParams(searchParams);
    nextParams.set("studio", nextMode);
    if (nextMode !== "sql") {
      nextParams.delete("sql");
    }
    setSearchParams(nextParams, { replace: true });
  };

  return (
    <div className="min-h-screen bg-background flex flex-col text-foreground font-sans">
      <Header />

      <main id="main-content" tabIndex={-1} className="site-container flex-1 space-y-6 py-6 sm:py-8">

        {/* Header Breadcrumb & Title */}
        <div className="workbench-heading space-y-3">
          <div className="flex items-center gap-2 text-xs text-muted-foreground font-mono">
            <Link to="/" className="hover:text-foreground transition">GetReport</Link>
            <span>/</span>
            <span className="text-foreground">
              {studioMode === "sql" ? "DuckDB SQL Studio" : "Business Intelligence Studio"}
            </span>
          </div>

          <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
            <div>
              <h1 className="text-xl xs:text-2xl sm:text-3xl font-display font-bold tracking-tight text-foreground">
                {studioMode === "sql" ? "DuckDB Analytical SQL Studio" : "Business Intelligence Studio"}
              </h1>
              <p className="text-xs sm:text-sm text-muted-foreground mt-1 max-w-2xl leading-relaxed">
                {studioMode === "sql"
                  ? "Query audited Arrow/Parquet datasets directly with schema introspection, Golden KPIs, and safe read-only SQL execution."
                  : "Visual slice-and-dice analytics and dynamic exploratory charting for certified datasets."}
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2.5">
              {/* Studio Workbench Mode Switcher */}
              <div role="group" aria-label="Studio mode" className="flex flex-wrap items-center gap-1 rounded-md border bg-secondary p-1">
                <button
                  type="button"
                  aria-pressed={studioMode === "bi"}
                  onClick={() => switchStudioMode("bi")}
                  className={cn(
                    "min-h-9 px-3 rounded-md text-xs font-semibold flex items-center gap-1.5 transition-colors cursor-pointer",
                    studioMode === "bi"
                      ? "bg-primary text-primary-foreground"
                      : "text-foreground hover:text-foreground",
                  )}
                >
                  <BarChart3 className="h-3.5 w-3.5" />
                  <span>Visual BI Studio</span>
                </button>
                <button
                  type="button"
                  aria-pressed={studioMode === "sql"}
                  onClick={() => switchStudioMode("sql")}
                  className={cn(
                    "min-h-9 px-3 rounded-md text-xs font-semibold flex items-center gap-1.5 transition-colors cursor-pointer",
                    studioMode === "sql"
                      ? "bg-primary text-primary-foreground"
                      : "text-foreground hover:text-foreground",
                  )}
                >
                  <Terminal className="h-3.5 w-3.5" />
                  <span>DuckDB SQL Studio</span>
                </button>
              </div>

              <Link
                to="/workspace"
                className="inline-flex items-center justify-center gap-1.5 px-4 py-2 rounded-xl border border-border bg-secondary text-xs font-semibold text-foreground hover:bg-accent dark:hover:text-foreground transition"
              >
                <Database className="h-3.5 w-3.5 text-success" />
                <span>Upload New Dataset</span>
              </Link>
            </div>
          </div>
        </div>

        {/* Active Studio Workbench */}
        <div className="w-full">
          {studioMode === "sql" ? (
            <ErrorBoundary fallbackTitle="DuckDB SQL Studio Error">
              <Suspense
                fallback={
                  <div className="flex flex-col items-center justify-center p-12 space-y-3 rounded-lg border border-border bg-card">
                    <Loader2 className="h-7 w-7 text-brand dark:text-success animate-spin" />
                    <span className="text-xs font-mono text-muted-foreground uppercase tracking-widest">
                      Initializing DuckDB SQL Studio...
                    </span>
                  </div>
                }
              >
                <DuckDBSqlStudio
                  taskId={initialTaskId}
                  allowDatasetSwitching={true}
                  initialSql={initialSql}
                  onTaskChange={(nextTaskId) => {
                    const nextParams = new URLSearchParams(searchParams);
                    nextParams.set("taskId", nextTaskId);
                    nextParams.set("studio", "sql");
                    setSearchParams(nextParams, { replace: true });
                  }}
                />
              </Suspense>
            </ErrorBoundary>
          ) : (
            <ErrorBoundary fallbackTitle="Business Intelligence Studio Error">
              <SupersetExploreStudio taskId={initialTaskId} allowDatasetSwitching={true} />
            </ErrorBoundary>
          )}
        </div>

        {/* Architecture & Features Grid */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3 sm:gap-4 pt-2">
          <div className="rounded-xl border border-border bg-card p-4 sm:p-5">
            <div className="flex items-center gap-2.5 mb-2 text-foreground font-semibold text-sm">
              <Database className="h-4 w-4 text-success shrink-0" />
              <span>Direct Upload Binding</span>
            </div>
            <p className="text-xs text-muted-foreground leading-relaxed">
              Every audited dataset is immediately ready for exploration. Switch between uploaded files without re-importing.
            </p>
          </div>

          <div className="rounded-xl border border-border bg-card p-4 sm:p-5">
            <div className="flex items-center gap-2.5 mb-2 text-foreground font-semibold text-sm">
              <Activity className="h-4 w-4 text-warning shrink-0" />
              <span>In-Memory Aggregation</span>
            </div>
            <p className="text-xs text-muted-foreground leading-relaxed">
              Executes grouped aggregations, metric calculations, and dimension breakdowns in memory in milliseconds.
            </p>
          </div>

          <div className="rounded-xl border border-border bg-card p-4 sm:p-5 sm:col-span-2 lg:col-span-1">
            <div className="flex items-center gap-2.5 mb-2 text-foreground font-semibold text-sm">
              <BarChart3 className="h-4 w-4 text-success shrink-0" />
              <span>Apache ECharts Visualizer</span>
            </div>
            <p className="text-xs text-muted-foreground leading-relaxed">
              Interactive visual specifications for grouped bars, trendlines, area fills, treemaps, and proportional breakdowns.
            </p>
          </div>
        </div>

      </main>

      <Footer />
    </div>
  );
};

export default Analytics;
