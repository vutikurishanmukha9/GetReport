import { BookOpen, Download, RefreshCw } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { AnimatedDeleteButton, Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import type { AnalysisResult, ConfidenceScores, DatasetInfo, ExportFormat } from "@/types/api";
import { getSealGradeConfig } from "./gradeTheme";
import "./ReportHeroBanner.css";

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

function ConfidenceSummary({ confidence }: { confidence: ConfidenceScores }) {
  const grade = confidence.dataset_grade?.trim() || "—";
  const seal = getSealGradeConfig(grade);
  const score = Math.min(100, Math.max(0, confidence.dataset_confidence));
  const breakdown = [
    { label: "High-confidence columns", count: confidence.high_confidence_count },
    { label: "Need attention", count: confidence.low_confidence_count },
  ];

  return (
    <div className="report-confidence-summary">
      <dl className="report-score">
        <div className={cn("report-score-grade", seal.grade)}>
          <dt>Grade</dt>
          <dd>{grade}</dd>
        </div>
        <div className="report-score-value">
          <dt>Dataset confidence</dt>
          <dd>{score.toFixed(1)}<span>%</span></dd>
        </div>
      </dl>
      <dl className="report-confidence-counts">
        {breakdown.map(({ label, count }) => (
          <div key={label}>
            <dt>{label}</dt>
            <dd>{Number.isFinite(count) ? count.toLocaleString() : "—"}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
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
  const displayName = filename ? filename.replace(/\.[^/.]+$/, "") : "Dataset Analysis";
  const snowflake = analysis?.snowflake_meta;
  const metrics = [
    { label: "rows", value: info.rows.toLocaleString() },
    { label: "columns", value: info.columns.length.toLocaleString() },
    { label: "in memory", value: `${(info.memory_usage_mb || 0).toFixed(2)} MB` },
  ];

  return (
    <section aria-labelledby="report-dataset-title" className="report-banner">
      <div className="report-identity">
        <h1 id="report-dataset-title">{displayName}</h1>

        {snowflake && (
          <div className="mt-2.5 flex flex-wrap justify-center gap-1.5">
            <Badge variant="outline" className="rounded-md border-border bg-secondary text-xs text-foreground">Snowflake Beta</Badge>
            {snowflake.truncated && (
              <Badge variant="outline" className="rounded-md border-destructive/40 bg-destructive/10 text-xs text-destructive">Truncated at Limit (150MB Ceiling)</Badge>
            )}
            {snowflake.sampled && (
              <Badge variant="outline" className="rounded-md border-border bg-secondary text-xs text-foreground">Sampled (10% Bernoulli)</Badge>
            )}
          </div>
        )}

        <dl className="report-facts">
          {metrics.map(({ label, value }) => (
            <div key={label}>
              <dt>{label}</dt>
              <dd>{value}</dd>
            </div>
          ))}
        </dl>
      </div>

      <div className="report-banner-toolbar">
        {confidence && <ConfidenceSummary confidence={confidence} />}
        <div className="report-banner-actions">
          <Button onClick={onDownloadPdf} loading={isDownloadingPdf}>
            {!isDownloadingPdf && <Download aria-hidden="true" />}
            <span>{isDownloadingPdf ? "Downloading…" : "Download PDF"}</span>
          </Button>

          <Button variant="outline" onClick={() => onExportHtml("html")}>
            <BookOpen className="size-4 text-primary" aria-hidden="true" />
            <span>HTML Briefing</span>
          </Button>

          {snowflake && (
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

          <Button variant="ghost" onClick={onReset} title="Audit a different file">
            <RefreshCw aria-hidden="true" />
            <span>New audit</span>
          </Button>
        </div>
      </div>
    </section>
  );
}
