import { BookOpen, Download, RefreshCw } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { AnimatedDeleteButton, Button } from "@/components/ui/button";
import { AnimatedNumber } from "@/components/motion/animated-number";
import type { AnalysisResult, ConfidenceScores, DatasetInfo, ExportFormat } from "@/types/api";
import { getSealGradeConfig } from "./gradeTheme";

interface ReportHeroBannerProps {
  filename: string;
  info: DatasetInfo;
  analysis: AnalysisResult;
  confidence?: ConfidenceScores;
  isDownloadingPdf: boolean;
  isDeletingExtract: boolean;
  onDownloadPdf: () => void;
  onExportHtml: (format: ExportFormat) => void;
  onDeleteExtract: () => void;
  onReset: () => void;
}

export function ReportHeroBanner({
  filename,
  info,
  analysis,
  confidence,
  isDownloadingPdf,
  isDeletingExtract,
  onDownloadPdf,
  onExportHtml,
  onDeleteExtract,
  onReset,
}: ReportHeroBannerProps) {
  const seal = getSealGradeConfig(confidence?.dataset_grade ?? "");
  const displayName = filename ? filename.replace(/\.[^/.]+$/, "") : "Dataset Analysis";

  return (
    <section
      aria-labelledby="report-dataset-title"
      className="rounded-lg border border-border bg-card px-5 py-5 sm:px-7 sm:py-6"
    >
      <div className="flex flex-col gap-5 lg:flex-row lg:items-center lg:justify-between">
        <div className="min-w-0 flex-1 space-y-2.5 text-left">
          <div className="flex flex-wrap items-center gap-2.5">
            {confidence && (
              <div
                className={`inline-flex max-w-full items-center rounded-md border leading-none ${seal.container}`}
              >
                <span className="inline-flex items-baseline gap-1.5 border-r border-current/20 px-2.5 py-1.5">
                  <span className={`font-mono text-[10px] font-medium uppercase tracking-[0.12em] opacity-80 ${seal.label}`}>
                    Grade
                  </span>
                  <span className={`font-sans text-sm font-bold leading-none tracking-[-0.02em] ${seal.grade}`}>
                    {confidence.dataset_grade}
                  </span>
                </span>
                <span className={`px-2.5 py-1.5 font-mono text-xs font-medium tabular-nums tracking-[-0.01em] ${seal.score}`}>
                  <AnimatedNumber value={confidence.dataset_confidence} format={(n) => n.toFixed(1) + "%"} duration={0.8} />
                </span>
              </div>
            )}

            {analysis?.snowflake_meta && (
              <div className="flex flex-wrap items-center gap-2">
                <Badge
                  variant="outline"
                  className="text-[10px] font-mono font-medium uppercase tracking-[0.06em] bg-secondary text-foreground border-border inline-flex items-center gap-1.5"
                >
                  <span>Snowflake</span>
                  <span className="px-1 py-0.5 text-[8px] font-mono font-semibold uppercase tracking-widest text-foreground bg-secondary border border-border rounded leading-none">
                    Beta
                  </span>
                </Badge>
                {analysis.snowflake_meta.truncated && (
                  <Badge variant="outline" className="text-[10px] font-mono font-medium uppercase tracking-[0.04em] bg-destructive/15 text-destructive border-destructive/40">
                    Truncated at Limit (150MB Ceiling)
                  </Badge>
                )}
                {analysis.snowflake_meta.sampled && (
                  <Badge variant="outline" className="text-[10px] font-mono font-medium uppercase tracking-[0.04em] bg-secondary text-foreground border-border">
                    Sampled (10% Bernoulli)
                  </Badge>
                )}
              </div>
            )}
          </div>

          <h1
            id="report-dataset-title"
            className="text-left font-sans text-[1.3125rem] font-semibold leading-[1.2] tracking-[-0.03em] text-foreground break-words sm:text-[1.875rem]"
          >
            {displayName}
          </h1>
        </div>

        <div className="grid grid-cols-1 gap-2 sm:flex sm:flex-wrap sm:items-center lg:justify-end shrink-0">
          <Button
            onClick={onDownloadPdf}
            loading={isDownloadingPdf}
          >
            {!isDownloadingPdf && <Download aria-hidden="true" />}
            <span>{isDownloadingPdf ? "Downloading…" : "Download PDF"}</span>
          </Button>

          <Button
            variant="outline"
            onClick={() => onExportHtml("html")}
          >
            <BookOpen className="h-4 w-4 text-primary" />
            <span>HTML Briefing</span>
          </Button>

          {analysis?.snowflake_meta && (
            <AnimatedDeleteButton
              size="sm"
              variant="danger"
              label="Purge Extract"
              confirmLabel="Purge Disk Cache?"
              confirmRequired={true}
              disabled={isDeletingExtract}
              loading={isDeletingExtract}
              className="h-10 rounded-md"
              onDelete={onDeleteExtract}
              title="Permanently purge cached extract from disk"
            />
          )}

          <Button
            variant="ghost"
            onClick={onReset}
            title="Audit a different file"
          >
            <RefreshCw aria-hidden="true" />
            <span>New audit</span>
          </Button>
        </div>
      </div>

      <div className="mt-5 flex flex-wrap items-center justify-between gap-x-6 gap-y-2 border-t border-border pt-4 text-left">
        <div className="flex flex-wrap items-center gap-x-5 gap-y-1 text-xs font-normal text-muted-foreground sm:text-[13px]">
          <span>
            <span className="font-mono font-medium text-foreground tabular-nums">
              <AnimatedNumber value={info.rows} format={(n) => Math.round(n).toLocaleString()} duration={0.8} />
            </span>{" "}
            rows
          </span>
          <span>
            <span className="font-mono font-medium text-foreground tabular-nums">
              <AnimatedNumber value={info.columns.length} format={(n) => String(Math.round(n))} duration={0.8} />
            </span>{" "}
            columns
          </span>
          <span>
            <span className="font-mono font-medium text-foreground tabular-nums">
              <AnimatedNumber value={info.memory_usage_mb || 0} format={(n) => n.toFixed(2) + " MB"} duration={0.8} />
            </span>{" "}
            in-memory
          </span>
        </div>

        {confidence && (
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs sm:text-[13px]">
            <span className="inline-flex items-center gap-1.5 font-medium text-success">
              <span className="font-mono font-semibold tabular-nums">
                <AnimatedNumber value={confidence.high_confidence_count} format={(n) => String(Math.round(n))} duration={0.8} />
              </span>{" "}
              High Confidence Columns
            </span>
            <span className="inline-flex items-center gap-1.5 font-medium text-muted-foreground">
              <span className="font-mono font-semibold tabular-nums text-foreground">
                <AnimatedNumber value={confidence.low_confidence_count} format={(n) => String(Math.round(n))} duration={0.8} />
              </span>{" "}
              Need Attention
            </span>
          </div>
        )}
      </div>
    </section>
  );
}
