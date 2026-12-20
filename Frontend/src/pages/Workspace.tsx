import { useState, Suspense, useCallback, useEffect } from "react";
import { useSearchParams } from "react-router-dom";
import { FileUpload } from "@/components/FileUpload";
import { AuditBatchPanel } from "@/components/AuditBatchPanel";
import { DataPreview } from "@/components/DataPreview";
import { Header } from "@/components/Header";
import { Footer } from "@/components/Footer";
import type { ApiResponse } from "@/types/api";
import { api, type AuditBatch } from "@/services/api";
import { ChatInterface } from "@/components/ChatInterface";
import { Loader2 } from "lucide-react";
import { ErrorBoundary } from "@/components/ErrorBoundary";
import { lazyWithRetry } from "@/lib/lazyWithRetry";
import { useToast } from "@/hooks/use-toast";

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
    <div className="site-container space-y-5 py-6 sm:space-y-6 sm:py-8">
      <header className="workbench-heading mx-auto max-w-3xl border-b-0 px-2 pt-2 text-center sm:pt-4">
        <p className="page-eyebrow mb-2">Dataset ingestion</p>
        <h1>Start a data audit</h1>
        <p className="mx-auto mt-3 max-w-[54ch] text-balance text-sm leading-relaxed text-muted-foreground sm:text-base">
          Inspect a dataset, audit several files separately, or preview a join before auditing the combined data.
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
  const { toast } = useToast();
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
  const [requestedTab, setRequestedTab] = useState<{ tab: string; nonce: number } | null>(() =>
    initialTabParam ? { tab: initialTabParam, nonce: 1 } : null,
  );
  const [requestedSql, setRequestedSql] = useState<{ sql: string; nonce: number } | null>(null);

  // Scroll to top on every workspace step transition (upload -> preview -> generating -> complete)
  useEffect(() => {
    window.scrollTo({ top: 0, left: 0, behavior: "instant" });
    document.documentElement.scrollTop = 0;
    document.body.scrollTop = 0;
  }, [step]);

  // Restore completed workspace state on page refresh or ?taskId= deep-link
  useEffect(() => {
    if (!urlTaskId || apiData) {
      setIsHydratingTask(false);
      return;
    }

    let cancelled = false;
    setIsHydratingTask(true);
    api.getTaskStatus(urlTaskId)
      .then((res) => {
        if (cancelled) return;
        const resultPayload = res.result;
        if (
          res.status?.toUpperCase() === "COMPLETED" &&
          resultPayload instanceof Object &&
          "analysis" in resultPayload &&
          "info" in resultPayload
        ) {
          // SAFETY: structural check verifies resultPayload is ApiResponse
          const restored = resultPayload as ApiResponse;
          setApiData(restored);
          setTaskId(urlTaskId);
          setStep(res.report_download_url ? "complete" : "preview");
        } else {
          setIsHydratingTask(false);
        }
      })
      .catch(() => {
        if (cancelled) return;
        toast({
          title: "Session Not Restored",
          description: "The previous workspace session could not be restored from ephemeral storage.",
          variant: "destructive",
        });
        setSearchParams(current => {
          const next = new URLSearchParams(current);
          next.delete("taskId");
          return next;
        }, { replace: true });
        setTaskId(null);
      })
      .finally(() => {
        if (!cancelled) setIsHydratingTask(false);
      });

    return () => {
      cancelled = true;
    };
  }, [urlTaskId, apiData, setSearchParams, toast]);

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

  return (
    <div className="min-h-screen flex flex-col bg-background text-foreground relative">
      <Header onReset={handleReset} showReset={step !== "upload"} />

      <main id="main-content" tabIndex={-1} className="flex-1 relative z-10">
        {(step === "generating" || isHydratingTask) && <h1 className="sr-only">Dataset audit</h1>}
        {batchId && <AuditBatchPanel
          key={batchId}
          batchId={batchId}
          activeTaskId={taskId ?? requestedAudit?.taskId}
          submissionErrors={failedBatchFiles}
          onOpenTask={openBatchAudit}
          onClose={hideBatch}
        />}
        {isHydratingTask && !apiData && (
          <div className="flex flex-col items-center justify-center p-16 space-y-4">
            <Loader2 className="h-8 w-8 text-primary animate-spin" />
            <span className="text-xs font-mono text-muted-foreground uppercase tracking-widest">
              Restoring dataset session...
            </span>
          </div>
        )}

        {step === "upload" && !isHydratingTask && (
          <WorkspaceUploadSection
            onFileUploaded={handleFileUploaded}
            sampleParam={sampleParam}
            requestedAudit={requestedAudit}
            onAuditBatchStarted={handleBatchStarted}
          />
        )}

        {step === "preview" && apiData && (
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

        {(step === "generating" || step === "complete") && apiData && (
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
              window.scrollTo({ top: 0, behavior: "smooth" });
            }}
          />
        )}
      </main>

      <Footer />
    </div>
  );
};

export default Workspace;
