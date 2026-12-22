import { useState, Suspense, useCallback, useEffect, useLayoutEffect, useRef } from "react";
import { useSearchParams } from "react-router-dom";
import { FileUpload } from "@/components/FileUpload";
import { AuditBatchPanel } from "@/components/AuditBatchPanel";
import { DataPreview } from "@/components/DataPreview";
import { Header } from "@/components/Header";
import { Footer } from "@/components/Footer";
import type { ApiResponse } from "@/types/api";
import { api, ApiResponseError, type AuditBatch } from "@/services/api";
import { ChatInterface } from "@/components/ChatInterface";
import { Loader2 } from "lucide-react";
import { ErrorBoundary } from "@/components/ErrorBoundary";
import { lazyWithRetry } from "@/lib/lazyWithRetry";
import { Button } from "@/components/ui/button";
import { focusContent } from "@/lib/focus-content";
import { isAuditResult } from "@/types/audit-status";
import "@/styles/workspace.css";

// Lazy-load heavy ReportGeneration component with deployment auto-recovery
const ReportGeneration = lazyWithRetry(
  () => import("@/components/ReportGeneration"),
  "ReportGeneration"
);

export type AppStep = "upload" | "preview" | "generating" | "complete";

function WorkspaceUploadSection({
  onFileUploaded,
  sampleParam,
  requestedAudit,
  onAuditBatchStarted,
}: {
  onFileUploaded: (data: ApiResponse, taskId: string) => void;
  sampleParam?: string;
  requestedAudit: { taskId: string; revision: number } | null;
  onAuditBatchStarted: (batch: AuditBatch) => void;
}) {
  return (
    <div className="workspace-intake site-container">
      <header className="workspace-intake-heading">
        <h1>Start a data audit</h1>
        <p>
          Add one dataset, audit several separately, or preview a join before auditing the combined data.
        </p>
      </header>
      <FileUpload
        key={requestedAudit?.revision ?? 0}
        onFileUploaded={onFileUploaded}
        initialSampleId={requestedAudit ? undefined : sampleParam}
        initialAuditTaskId={requestedAudit?.taskId}
        onAuditBatchStarted={onAuditBatchStarted}
      />
    </div>
  );
}

function WorkspaceReportSection({
  step,
  taskId,
  apiData,
  onComplete,
  onReset,
  requestedTab,
  requestedSql,
  onOpenInSqlStudio,
}: {
  step: AppStep;
  taskId: string | null;
  apiData: ApiResponse;
  onComplete: () => void;
  onReset: () => void;
  requestedTab: { tab: string; nonce: number } | null;
  requestedSql: { sql: string; nonce: number } | null;
  onOpenInSqlStudio: (sql: string) => void;
}) {
  return (
    <div className="container mx-auto px-4 sm:px-6 lg:px-8 py-6 md:py-8 lg:py-12 space-y-12">
      <ErrorBoundary fallbackTitle="Data Report & Analytics Error">
        <Suspense
          fallback={
            <div className="flex flex-col items-center justify-center p-12 space-y-4">
              <Loader2 className="h-8 w-8 text-primary animate-spin" />
              <span className="text-xs font-mono text-muted-foreground uppercase tracking-widest">
                Loading report module...
              </span>
            </div>
          }
        >
          <ReportGeneration
            step={step}
            taskId={taskId}
            filename={apiData.filename}
            info={apiData.info}
            comparison={apiData.comparison_report}
            columnNames={apiData.cleaning_report?.columns_renamed}
            analysis={apiData.analysis}
            charts={apiData.charts}
            insights={apiData.insights}
            onComplete={onComplete}
            onReset={onReset}
            requestedTab={requestedTab}
            requestedSql={requestedSql}
          />
        </Suspense>
      </ErrorBoundary>

      {step === "complete" && taskId && (
        <div className="slide-in-from-bottom-8 duration-700 delay-300">
          <ChatInterface taskId={taskId} onOpenInSqlStudio={onOpenInSqlStudio} />
        </div>
      )}
    </div>
  );
}

export const Workspace = () => {
  const [searchParams, setSearchParams] = useSearchParams();
  const sampleParam = searchParams.get("sample") || undefined;
  const urlTaskId = searchParams.get("taskId") || undefined;
  const batchId = searchParams.get("batchId");
  const initialTabParam = searchParams.get("tab") || undefined;
  const [step, setStep] = useState<AppStep>("upload");
  const [apiData, setApiData] = useState<ApiResponse | null>(null);
  const [taskId, setTaskId] = useState<string | null>(urlTaskId || null);
  const [requestedAudit, setRequestedAudit] = useState<{ taskId: string; revision: number } | null>(null);
  const [failedBatchFiles, setFailedBatchFiles] = useState<AuditBatch["tasks"]>([]);
  const [isHydratingTask, setIsHydratingTask] = useState<boolean>(Boolean(urlTaskId));
  const [restoreError, setRestoreError] = useState<{ message: string; canRetry: boolean } | null>(null);
  const [restoreAttempt, setRestoreAttempt] = useState(0);
  const mainContent = useRef<HTMLElement>(null);
  const previousStep = useRef<AppStep>("upload");
  const [requestedTab, setRequestedTab] = useState<{ tab: string; nonce: number } | null>(() =>
    initialTabParam ? { tab: initialTabParam, nonce: 1 } : null,
  );
  const [requestedSql, setRequestedSql] = useState<{ sql: string; nonce: number } | null>(null);

  useLayoutEffect(() => {
    if (previousStep.current === step) return;
    previousStep.current = step;
    window.scrollTo({ top: 0, left: 0, behavior: "instant" });
    focusContent(mainContent.current?.querySelector("h1") ?? mainContent.current, false);
  }, [step]);

  // Restore completed workspace state on page refresh or ?taskId= deep-link
  useEffect(() => {
    if (!urlTaskId) {
      setRestoreError(null);
      setIsHydratingTask(false);
      return;
    }
    if ((apiData && urlTaskId === taskId) || requestedAudit?.taskId === urlTaskId) {
      setIsHydratingTask(false);
      return;
    }

    const controller = new AbortController();
    setIsHydratingTask(true);
    setRestoreError(null);
    api.getTaskStatus(urlTaskId, controller.signal)
      .then((res) => {
        if (controller.signal.aborted || res.task_id !== urlTaskId) return;
        if (res.status === "COMPLETED" && isAuditResult(res.result)) {
          setApiData(res.result);
          setTaskId(urlTaskId);
          setStep(res.report_download_url ? "complete" : "preview");
        } else if (res.status === "FAILED") {
          setRestoreError({ message: res.error || "This audit failed. You can start a new audit.", canRetry: false });
        } else {
          setApiData(null);
          setTaskId(null);
          setStep("upload");
          setRequestedAudit(previous => ({ taskId: urlTaskId, revision: (previous?.revision ?? 0) + 1 }));
        }
      })
      .catch((error: unknown) => {
        if (controller.signal.aborted) return;
        const unavailable = error instanceof ApiResponseError && [401, 403, 404, 410].includes(error.status);
        setRestoreError({
          message: unavailable ? "This audit session is unavailable. You can start a new audit." : "The audit session could not be loaded. Check your connection and retry.",
          canRetry: !unavailable,
        });
      })
      .finally(() => {
        if (!controller.signal.aborted) setIsHydratingTask(false);
      });

    return () => controller.abort();
  }, [urlTaskId, taskId, apiData, requestedAudit?.taskId, restoreAttempt]);

  const handleFileUploaded = useCallback((data: ApiResponse, newTaskId: string) => {
    setApiData(data);
    setTaskId(newTaskId);
    setStep("preview");
    setSearchParams(batchId ? { taskId: newTaskId, batchId } : { taskId: newTaskId }, { replace: true });
  }, [batchId, setSearchParams]);

  const handleGenerateReport = useCallback(() => {
    setStep("generating");
  }, []);

  const handleReportComplete = useCallback(() => {
    setStep("complete");
  }, []);

  const handleReset = useCallback(() => {
    setStep("upload");
    setApiData(null);
    setTaskId(null);
    setRequestedAudit(null);
    setRestoreError(null);
    setSearchParams(batchId ? { batchId } : {}, { replace: true });
  }, [batchId, setSearchParams]);

  const handleBatchStarted = (batch: AuditBatch) => {
    setFailedBatchFiles(batch.tasks.filter(task => !task.task_id && task.error));
    setRequestedAudit(null);
    setSearchParams({ batchId: batch.batch_id }, { replace: true });
  };

  const openBatchAudit = (id: string) => {
    setApiData(null);
    setTaskId(null);
    setIsHydratingTask(false);
    setRestoreError(null);
    setStep("upload");
    setRequestedAudit(previous => ({ taskId: id, revision: (previous?.revision ?? 0) + 1 }));
    setSearchParams(batchId ? { batchId } : {}, { replace: true });
  };

  const hideBatch = () => {
    setFailedBatchFiles([]);
    setSearchParams(current => {
      const next = new URLSearchParams(current);
      next.delete("batchId");
      return next;
    }, { replace: true });
  };

  const switchingAudit = Boolean(urlTaskId && apiData && taskId !== urlTaskId);
  const showAudit = !isHydratingTask && !restoreError && !switchingAudit;

  return (
    <div className="min-h-screen flex flex-col bg-background text-foreground relative">
      <Header onReset={handleReset} showReset={step !== "upload"} />

      <main id="main-content" ref={mainContent} tabIndex={-1} className="flex-1 relative z-10">
        {step === "generating" && showAudit && <h1 className="sr-only">Generating the dataset report</h1>}
        {batchId && <AuditBatchPanel
          key={batchId}
          batchId={batchId}
          activeTaskId={taskId ?? requestedAudit?.taskId}
          submissionErrors={failedBatchFiles}
          onOpenTask={openBatchAudit}
          onClose={hideBatch}
        />}
        {!restoreError && (isHydratingTask || switchingAudit) && (
          <div role="status" className="flex flex-col items-center justify-center p-6 sm:p-16 space-y-4">
            <Loader2 className="h-8 w-8 text-primary motion-safe:animate-spin" aria-hidden="true" />
            <span className="text-xs font-mono text-muted-foreground uppercase tracking-widest">
              Restoring dataset session...
            </span>
          </div>
        )}

        {restoreError && (
          <div className="site-container py-6">
            <h1 className="text-xl font-semibold">Audit session unavailable</h1>
            <p role="alert" className="mt-2 text-sm text-muted-foreground">{restoreError.message}</p>
            <div className="mt-4 flex flex-wrap gap-2">
              {restoreError.canRetry && <Button onClick={() => setRestoreAttempt(attempt => attempt + 1)}>Retry session</Button>}
              <Button variant="outline" onClick={handleReset}>Start a new audit</Button>
            </div>
          </div>
        )}

        {step === "upload" && showAudit && (
          <WorkspaceUploadSection
            onFileUploaded={handleFileUploaded}
            sampleParam={sampleParam}
            requestedAudit={requestedAudit}
            onAuditBatchStarted={handleBatchStarted}
          />
        )}

        {showAudit && step === "preview" && apiData && (
          <div className="container mx-auto px-4 sm:px-6 lg:px-8 py-6 md:py-8 lg:py-12">
            <DataPreview
              info={apiData.info}
              cleaningReport={apiData.cleaning_report}
              analysis={apiData.analysis}
              onGenerateReport={handleGenerateReport}
              onBack={handleReset}
            />
          </div>
        )}

        {showAudit && (step === "generating" || step === "complete") && apiData && (
          <WorkspaceReportSection
            step={step}
            taskId={taskId}
            apiData={apiData}
            onComplete={handleReportComplete}
            onReset={handleReset}
            requestedTab={requestedTab}
            requestedSql={requestedSql}
            onOpenInSqlStudio={(sql) => {
              const nonce = Date.now();
              setRequestedTab({ tab: "sql", nonce });
              setRequestedSql({ sql, nonce });
            }}
          />
        )}
      </main>

      <Footer />
    </div>
  );
};

export default Workspace;
