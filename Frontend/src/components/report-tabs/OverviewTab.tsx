import { AlertTriangle, Database } from "lucide-react";
import { Card } from "@/components/ui/card";
import type { ConfidenceScores, DatasetInfo } from "@/types/api";
import { MLReadinessCard } from "../MLReadinessCard";

function parseCriticalIssue(ci: string) {
  const colonIdx = ci.indexOf(":");
  const col = colonIdx !== -1 ? ci.substring(0, colonIdx).trim() : "Dataset";
  const rest = colonIdx !== -1 ? ci.substring(colonIdx + 1).trim() : ci;
  const matchPct = rest.match(/(\d+(?:\.\d+)?)\s*%/);
  const pctStr = matchPct ? `${matchPct[1]}%` : null;
  const pctNum = matchPct ? parseFloat(matchPct[1]) : 0;
  const label = matchPct ? rest.replace(/\s*\(\d+(?:\.\d+)?%\)/, "").trim() : rest;
  return { col, pctStr, pctNum, label };
}

function CriticalIssueNoticeCard({ issue }: { issue: string }) {
  const { col, pctStr, pctNum, label } = parseCriticalIssue(issue);

  return (
    <div className="group relative rounded-lg border border-border bg-muted p-4 hover:border-destructive/40 hover:bg-card transition-all duration-300 flex flex-col justify-between">
      <div>
        <div className="flex items-center justify-between gap-2">
          <span
            className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-card text-foreground font-mono text-xs font-semibold border border-border truncate max-w-[170px]"
            title={col}
          >
            <Database className="h-3 w-3 text-muted-foreground shrink-0" />
            <span className="truncate">{col}</span>
          </span>
          <span className="px-2 py-0.5 rounded-full text-[10px] font-mono font-bold tracking-wider uppercase bg-destructive/10 text-destructive border border-destructive/40 shrink-0">
            Severe
          </span>
        </div>

        <div className="mt-3.5 space-y-1.5">
          <div className="flex items-center justify-between text-xs">
            <span className="font-sans font-medium text-muted-foreground truncate">
              {label || "High missing rate"}
            </span>
            {pctStr && (
              <span className="font-mono font-bold text-destructive tabular-nums ml-2 shrink-0">
                {pctStr}
              </span>
            )}
          </div>

          {pctNum > 0 && (
            <div className="h-1.5 w-full rounded-full bg-secondary overflow-hidden">
              <div
                className="h-full rounded-full transition-all duration-500 bg-destructive/10"
                style={{ width: `${Math.min(pctNum, 100)}%` }}
              />
            </div>
          )}
        </div>
      </div>

      <div className="mt-4 pt-2.5 border-t border-border flex items-center justify-between">
        <span className="text-[11px] font-sans font-medium text-muted-foreground">
          Suggested Action
        </span>
        <span className="font-mono font-semibold text-[10px] px-2 py-0.5 rounded-md bg-muted text-foreground border border-border">
          {pctNum >= 80 ? "Drop Column" : "Impute / Synthesize"}
        </span>
      </div>
    </div>
  );
}

export function OverviewTab({
  info,
  confidence,
}: {
  info: DatasetInfo;
  confidence?: ConfidenceScores;
}) {
  const criticalIssues = confidence?.critical_issues || [];

  return (
    <div className="space-y-8 duration-300">
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
        <Card className="border border-border/80 bg-card rounded-lg p-5">
          <span className="text-[10px] font-sans font-semibold uppercase tracking-[0.15em] text-muted-foreground block">
            Dataset confidence
          </span>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl sm:text-3xl font-sans font-bold text-foreground tracking-tight tabular-nums">
              {confidence ? `${confidence.dataset_confidence.toFixed(1)}%` : "Unavailable"}
            </span>
          </div>
          <p className="text-xs font-sans text-muted-foreground/80 mt-1">Overall data confidence index</p>
        </Card>

        <Card className="border border-border/80 bg-card rounded-lg p-5">
          <span className="text-[10px] font-sans font-semibold uppercase tracking-[0.15em] text-muted-foreground block">
            Dataset Dimensions
          </span>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl sm:text-3xl font-sans font-bold text-foreground tracking-tight tabular-nums">
              {info.rows.toLocaleString()}
            </span>
            <span className="text-xs font-sans font-medium text-muted-foreground">x {info.columns.length} cols</span>
          </div>
          <p className="text-xs font-sans text-muted-foreground/80 mt-1">Rows and columns analyzed</p>
        </Card>

        <Card className="border border-border/80 bg-card rounded-lg p-5">
          <span className="text-[10px] font-sans font-semibold uppercase tracking-[0.15em] text-muted-foreground block">
            Numeric vs Categorical
          </span>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl sm:text-3xl font-sans font-bold text-foreground tracking-tight tabular-nums">
              {info.numeric_columns?.length || 0} / {info.categorical_columns?.length || 0}
            </span>
          </div>
          <p className="text-xs font-sans text-muted-foreground/80 mt-1">Continuous vs discrete variables</p>
        </Card>

        <Card className="border border-border/80 bg-card rounded-lg p-5">
          <span className="text-[10px] font-sans font-semibold uppercase tracking-[0.15em] text-muted-foreground block">
            Memory Utilization
          </span>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl sm:text-3xl font-sans font-bold text-foreground tracking-tight tabular-nums">
              {(info.memory_usage_mb || 0).toFixed(2)}
            </span>
            <span className="text-xs font-sans font-medium text-muted-foreground">MB</span>
          </div>
          <p className="text-xs font-sans text-muted-foreground/80 mt-1">Optimized columnar storage</p>
        </Card>
      </div>

      {criticalIssues.length > 0 && (
        <div className="rounded-lg border border-destructive/40 bg-muted dark:bg-destructive/10 p-1 sm:p-1.5">
          <div className="rounded-[calc(1.5rem-2px)] sm:rounded-[calc(1.5rem-4px)] border border-destructive/40 bg-card p-5 sm:p-6">
            <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4">
              <div className="flex items-start gap-3.5">
                <div className="h-10 w-10 rounded-lg bg-destructive/10 text-destructive border border-destructive/40 flex items-center justify-center shrink-0 mt-0.5">
                  <AlertTriangle className="h-5 w-5" />
                </div>
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-[10px] font-mono font-semibold uppercase tracking-[0.14em] text-destructive">
                      Data Integrity Notice
                    </span>
                    <span className="inline-flex items-center px-2 py-0.5 rounded-full text-[10px] font-mono font-bold bg-destructive/10 text-destructive border border-destructive/40">
                      {criticalIssues.length} {criticalIssues.length === 1 ? "Column Gap" : "Column Gaps"} Flagged
                    </span>
                  </div>
                  <h3 className="text-base sm:text-lg font-sans font-bold text-foreground tracking-tight">
                    Critical Data Hygiene Notices
                  </h3>
                  <p className="text-xs text-muted-foreground font-sans leading-relaxed max-w-2xl">
                    The following columns exhibit severe missingness (&gt;50%) or distribution anomalies that may distort statistical aggregations and degrade downstream predictive models.
                  </p>
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3.5 mt-5">
              {criticalIssues.map((ci) => (
                <CriticalIssueNoticeCard key={ci} issue={ci} />
              ))}
            </div>
          </div>
        </div>
      )}

      <MLReadinessCard mlReadiness={confidence?.ml_readiness} />
    </div>
  );
}
