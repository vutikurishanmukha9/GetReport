import { useEffect, useState } from "react";
import { AlertCircle, BarChart3, Check, FileText, Loader2, Search, SlidersHorizontal, TrendingUp, Upload } from "lucide-react";
import { cn } from "@/lib/utils";
import { PipelineIllustration } from "./PipelineIllustration";
import "./ProcessPipeline.css";

const stages = [
  { id: "upload", label: "Upload", title: "Receiving your dataset", icon: Upload },
  { id: "inspect", label: "Inspect", title: "Inspecting your data", icon: Search },
  { id: "prepare", label: "Prepare", title: "Preparing your data", icon: SlidersHorizontal },
  { id: "analyze", label: "Analyze", title: "Analyzing your data", icon: BarChart3 },
  { id: "insights", label: "Insights", title: "Generating insights", icon: TrendingUp },
  { id: "report", label: "Report", title: "Compiling your report", icon: FileText },
] as const;

function getStageIndex(status: string, message: string, progress: number) {
  if (status === "COMPLETED") return 5;
  if (status === "WAITING_FOR_USER") return 2;

  const detail = message.toLowerCase();
  if (/compiling|rendering pdf|generating pdf/.test(detail)) return 5;
  if (/insight|generating chart/.test(detail)) return 4;
  if (/analyzing|analysis|statistical/.test(detail)) return 3;
  if (/cleaning|transformation/.test(detail)) return 2;
  if (/inspect|quality|detecting|loading file|profiling/.test(detail)) return 1;
  if (/upload|sending|snowflake query|downloading snowflake/.test(detail)) return 0;

  if (progress >= 90) return 5;
  if (progress >= 75) return 4;
  if (progress >= 60) return 3;
  if (progress >= 45) return 2;
  return progress >= 10 ? 1 : 0;
}

interface ProcessPipelineProps {
  taskStatus: string;
  message: string;
  progress: number;
  isActive: boolean;
  minCompletedStage?: number;
}

export function ProcessPipeline({ taskStatus, message, progress, isActive, minCompletedStage = 0 }: ProcessPipelineProps) {
  const status = taskStatus.toUpperCase();
  const complete = status === "COMPLETED";
  const failed = status === "FAILED";
  const waiting = status === "WAITING_FOR_USER";
  const percent = complete ? 100 : Math.round(Math.max(0, Math.min(100, progress || 0)));
  const reportedIndex = getStageIndex(status, message, percent);
  const [highestStageIndex, setHighestStageIndex] = useState(minCompletedStage);
  const stageIndex = Math.min(stages.length - 1, Math.max(reportedIndex, minCompletedStage, highestStageIndex));

  useEffect(() => {
    setHighestStageIndex(isActive ? stageIndex : minCompletedStage);
  }, [stageIndex, isActive, minCompletedStage]);

  if (!isActive) return null;

  const stage = stages[stageIndex];
  const StageIcon = complete ? Check : failed ? AlertCircle : stage.icon;
  const running = !complete && !failed && !waiting;
  const ActivityIcon = running ? Loader2 : StageIcon;
  const title = complete ? "Your audit is ready" : failed ? "Processing stopped" : waiting ? "Ready for review" : stage.title;
  const activityLabel = complete ? "Completed" : failed ? "Failed" : waiting ? "Awaiting review" : "Currently running";
  const detail = message || (complete ? "Your dataset audit has finished." : failed ? "The audit could not finish." : waiting ? "Review the detected issues to continue." : "Waiting for an update from the audit.");

  return (
    <>
      <section className="processing-panel overflow-hidden rounded-xl border border-border bg-card">
        <header className="grid gap-4 p-4 sm:px-6 sm:py-5">
          <div className="flex items-start gap-3">
            <span className={cn("grid size-10 shrink-0 place-items-center rounded-md", failed ? "bg-destructive/10 text-destructive" : "bg-accent text-accent-foreground")}>
              <StageIcon className="size-5" aria-hidden="true" />
            </span>
            <div className="grid min-w-0 gap-1">
              <h3 className="text-xl font-bold leading-tight tracking-tight text-foreground sm:text-2xl">{title}</h3>
              <p className="break-words text-sm leading-relaxed text-muted-foreground">{detail}</p>
            </div>
          </div>
          <div role="progressbar" aria-label="Dataset processing" aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent}>
            <div className="mb-1.5 flex items-baseline justify-between gap-3" aria-hidden="true">
              <span className="text-xs font-medium text-muted-foreground">Overall progress</span>
              <span className="font-mono text-2xl font-semibold leading-none tracking-tight text-brand tabular-nums">
                {percent}<span className="ml-0.5 text-xs">%</span>
              </span>
            </div>
            <div className="h-2 overflow-hidden rounded-sm bg-secondary" aria-hidden="true">
              <div className={cn("h-full origin-left rounded-sm transition-transform duration-500 motion-reduce:transition-none", failed ? "bg-destructive" : "bg-primary")} style={{ transform: `scaleX(${percent / 100})` }} />
            </div>
          </div>
        </header>

        <ol aria-label="Audit stages" className="grid grid-cols-3 gap-1.5 border-t border-border bg-muted/50 p-2 sm:grid-cols-6 sm:gap-2 sm:px-4 sm:py-3">
          {stages.map((step, index) => {
            const done = complete || index < stageIndex;
            const current = !complete && index === stageIndex;
            const error = current && failed;
            const Icon = done ? Check : error ? AlertCircle : step.icon;
            return (
              <li key={step.id} aria-current={current ? "step" : undefined} className={cn(
                "flex min-w-0 flex-col items-center justify-center gap-1 rounded-md border px-1 py-2 text-xs font-medium transition-colors motion-reduce:transition-none sm:flex-row sm:gap-1.5",
                error ? "border-destructive/30 bg-destructive/10 text-destructive" :
                  current ? "border-brand/25 bg-accent text-accent-foreground" :
                    done ? "border-transparent text-success" : "border-transparent text-muted-foreground",
              )}>
                <Icon className="size-3.5 shrink-0" aria-hidden="true" />
                <span>{step.label}<span className="sr-only">{done ? " completed" : error ? " failed" : current ? " current" : " pending"}</span></span>
              </li>
            );
          })}
        </ol>

        <div role="status" aria-atomic="true" className="flex items-start gap-2.5 border-t border-border bg-muted/50 px-4 py-3 text-sm sm:px-6">
          <ActivityIcon className={cn("mt-0.5 size-4 shrink-0", failed ? "text-destructive" : "text-brand", running && "motion-safe:animate-spin")} aria-hidden="true" />
          <div className="flex min-w-0 flex-wrap gap-x-2 gap-y-0.5">
            <span className="font-semibold text-foreground">{activityLabel}</span>
            <span className="min-w-0 break-words text-muted-foreground">{detail}</span>
          </div>
        </div>
      </section>

      <PipelineIllustration stage={stage.id} running={running} renderingPdf={stage.id === "report" && percent >= 95} />
    </>
  );
}
