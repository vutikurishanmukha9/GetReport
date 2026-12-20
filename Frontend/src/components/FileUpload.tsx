import { useState, useCallback, useEffect, useRef } from "react";
import {
  Upload, FileSpreadsheet, Shield, Lock, Database, ArrowRight, Loader2
} from "lucide-react";
import { Link } from "react-router-dom";
import { Card, CardContent } from "@/components/ui/card";
import { Button, AnimatedDeleteButton, ShimmerActionButton } from "@/components/ui/button";
import { useToast } from "@/hooks/use-toast";
import { m, AnimatePresence } from "framer-motion";
import type { ApiResponse, InspectionResult, CleaningRulesMap } from "@/types/api";
import { api, type AuditBatch, type JoinRelationship, type StatusResponse, type UploadProgress } from "@/services/api";
import { buildSuggestedRules } from "@/lib/cleaning-rules";
import { DataHealthCheck } from "./DataHealthCheck";
import { IssueLedger } from "./IssueLedger";
import { ProcessPipeline } from "./ProcessPipeline";
import { JoinAuditOptions } from "./JoinAuditOptions";
import { SnowflakeConnectModal } from "./SnowflakeConnectModal";
import { useTaskStatus } from "@/hooks/useTaskStatus";
import { SAMPLE_DATASETS } from "@/lib/sample-datasets";
import type { JobTaskResult } from "@/services/api";

function isInspectionResult(res: JobTaskResult | null | undefined): res is InspectionResult {
  return Boolean(res && "quality_report" in res);
}

function isApiResponse(res: JobTaskResult | null | undefined): res is ApiResponse {
  return Boolean(res && ("analysis" in res || "info" in res));
}

const VALID_EXTENSIONS = [
  ".csv", ".xlsx", ".xls", ".parquet", ".json",
  ".jsonl", ".ndjson", ".tsv", ".feather", ".arrow", ".gz"
] as const;

function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

interface FileUploadProps {
  onFileUploaded: (data: ApiResponse, taskId: string) => void;
  initialSampleId?: string;
  initialAuditTaskId?: string;
  onAuditBatchStarted?: (batch: AuditBatch) => void;
}

export const FileUpload = ({ onFileUploaded, initialSampleId, initialAuditTaskId, onAuditBatchStarted }: FileUploadProps) => {
  const [isDragging, setIsDragging] = useState(false);
  const [isProcessing, setIsProcessing] = useState(Boolean(initialAuditTaskId));
  const [stagedFiles, setStagedFiles] = useState<File[]>([]);

  const [auditMode, setAuditMode] = useState<"separate" | "join">("separate");
  const [transferProgress, setTransferProgress] = useState<{ label: string; percent?: number } | null>(null);
  const [taskId, setTaskId] = useState<string | null>(initialAuditTaskId ?? null);
  const [inspectionData, setInspectionData] = useState<InspectionResult | null>(null);
  const [healthRules, setHealthRules] = useState<CleaningRulesMap>({});
  const [isSnowflakeImport, setIsSnowflakeImport] = useState(false);
  const [isCancellingSnowflake, setIsCancellingSnowflake] = useState(false);
  const [snowflakeImportState, setSnowflakeImportState] = useState<{ status: string; query_id: string | null } | null>(null);
  const snowflakeSessionRef = useRef<string | null>(null);
  const [isSnowflakeModalOpen, setIsSnowflakeModalOpen] = useState(false);
  const snowflakeTriggerRef = useRef<HTMLButtonElement>(null);
  const loadedSampleRef = useRef<string | null>(null);

  // Track active task & expected pipeline phase without effect-based parent callbacks
  const taskIdRef = useRef<string | null>(initialAuditTaskId ?? null);
  const expectedPhaseRef = useRef<'INSPECTION' | 'ANALYSIS' | null>(initialAuditTaskId ? 'INSPECTION' : null);

  const updateActiveTaskId = useCallback((nextId: string | null) => {
    taskIdRef.current = nextId;
    setTaskId(nextId);
  }, []);

  const { toast } = useToast();

  const handleTaskStatusUpdate = useCallback((data: StatusResponse) => {
    const activeTaskId = taskIdRef.current ?? taskId;
    const expectedPhase = expectedPhaseRef.current;
    const rawStatus = data?.status;
    if (!activeTaskId || !expectedPhase || !rawStatus) return;

    const normalizedStatus = rawStatus.toUpperCase();
    const taskResult = data.result;

    // CASE 1: Inspection Ready (WAITING_FOR_USER or COMPLETED with quality_report)
    if (expectedPhase === 'INSPECTION') {
      if ((normalizedStatus === 'WAITING_FOR_USER' || normalizedStatus === 'COMPLETED' || normalizedStatus === 'SUCCESS') && isInspectionResult(taskResult)) {
        setInspectionData(taskResult);
        setHealthRules(buildSuggestedRules(taskResult.quality_report));
        setIsProcessing(false);
        setIsSnowflakeImport(false);
        expectedPhaseRef.current = null; // Stop waiting
        toast({ title: "Data Inspection Complete", description: "Please review the detected issues found." });
        return;
      }

      // If inspection was bypassed or analysis returned directly
      if ((normalizedStatus === 'COMPLETED' || normalizedStatus === 'SUCCESS') && isApiResponse(taskResult)) {
        setIsProcessing(false);
        setIsSnowflakeImport(false);
        setInspectionData(null);
        expectedPhaseRef.current = null;
        onFileUploaded(taskResult, activeTaskId);
        toast({ title: "Analysis Complete!", description: `Successfully analyzed ${taskResult.info?.rows || 0} rows.` });
        return;
      }
    }

    // CASE 2: Analysis Complete
    if (expectedPhase === 'ANALYSIS') {
      if (normalizedStatus === 'COMPLETED' || normalizedStatus === 'SUCCESS' || normalizedStatus === 'DONE') {
        if (isApiResponse(taskResult)) {
          setIsProcessing(false);
          setIsSnowflakeImport(false);
          setInspectionData(null);
          expectedPhaseRef.current = null;
          onFileUploaded(taskResult, activeTaskId);
          toast({ title: "Analysis Complete!", description: `Successfully analyzed ${taskResult.info?.rows || 0} rows.` });
          return;
        }
      }
    }

    // CASE 3: Failure
    if (normalizedStatus === 'FAILED' || normalizedStatus === 'ERROR') {
      setIsProcessing(false);
      setIsSnowflakeImport(false);
      setIsCancellingSnowflake(false);
      expectedPhaseRef.current = null;
      if (snowflakeSessionRef.current && data.error === "Snowflake import cancelled.") {
        snowflakeSessionRef.current = null;
        toast({ title: "Snowflake import cancelled" });
      } else {
        toast({ title: "Processing Failed", description: data.error || "An error occurred.", variant: "destructive" });
      }
    }
  }, [taskId, onFileUploaded, toast]);

  // Real-Time Status Hook
  const { status: taskStatus, progress: taskProgress, message: taskMessage } = useTaskStatus(
    taskId || undefined,
    { onStatusUpdate: handleTaskStatusUpdate }
  );

  useEffect(() => {
    const sessionId = snowflakeSessionRef.current;
    if (!taskId || !sessionId || !isSnowflakeImport) return;
    const controller = new AbortController();
    let inFlight = false;
    const refresh = async () => {
      if (inFlight) return;
      inFlight = true;
      try {
        const state = await api.getSnowflakeImport(taskId, sessionId, controller.signal);
        if (!controller.signal.aborted) setSnowflakeImportState(state);
      } catch {
        // The primary job progress stream also reports processing and terminal states.
      } finally {
        inFlight = false;
      }
    };
    const timer = window.setInterval(refresh, 5000);
    void refresh();
    return () => {
      window.clearInterval(timer);
      controller.abort();
    };
  }, [taskId, isSnowflakeImport]);

  const validateFile = useCallback((file: File): boolean => {
    const hasValidExtension = VALID_EXTENSIONS.some(ext =>
      file.name.toLowerCase().endsWith(ext)
    );

    if (!hasValidExtension) {
      toast({
        title: "Invalid file format",
        description: `Format not supported for '${file.name}'. Supported: CSV, TSV, Excel, Parquet, JSON.`,
        variant: "destructive",
      });
      return false;
    }

    if (file.size > 50 * 1024 * 1024) {
      toast({
        title: "File too large",
        description: `'${file.name}' exceeds the 50MB size limit.`,
        variant: "destructive",
      });
      return false;
    }

    if (file.size === 0) {
      toast({
        title: "Empty file",
        description: `'${file.name}' contains 0 bytes. Please upload a populated dataset.`,
        variant: "destructive",
      });
      return false;
    }

    return true;
  }, [toast]);

  const addFilesToStaging = useCallback((files: File[]) => {
    const valid = files.filter(validateFile);
    if (valid.length === 0 || isProcessing) return;
    if (stagedFiles.length + valid.length > 10) {
      toast({ title: "Too many datasets", description: "Stage up to ten files for separate audits or five files for a join.", variant: "destructive" });
      return;
    }
    setStagedFiles(previous => [...previous, ...valid]);
    toast({ title: "Files staged", description: `${valid.length} file(s) ready for audit.` });
  }, [isProcessing, stagedFiles.length, validateFile, toast]);

  const handleLoadSample = useCallback((sampleKey: string) => {
    const sample = Object.entries(SAMPLE_DATASETS).find(([key]) => key === sampleKey)?.[1] ?? SAMPLE_DATASETS.sales_retail;
    if (!sample) return;
    const blob = new Blob([sample.csv], { type: "text/csv;charset=utf-8;" });
    const file = new File([blob], sample.filename, { type: "text/csv" });
    addFilesToStaging([file]);
  }, [addFilesToStaging]);

  useEffect(() => {
    if (initialSampleId && loadedSampleRef.current !== initialSampleId) {
      loadedSampleRef.current = initialSampleId;
      handleLoadSample(initialSampleId);
    }
  }, [initialSampleId, handleLoadSample]);

  // Helper to sniff headers from text files client-side without full server roundtrip
  const removeFileFromStaging = (index: number) => {
    setStagedFiles(prev => prev.filter((_, i) => i !== index));
  };

  const clearStaging = () => {
    setStagedFiles([]);
    setAuditMode("separate");
    setInspectionData(null);
    setHealthRules({});
    setIsSnowflakeImport(false);
    expectedPhaseRef.current = null;
    updateActiveTaskId(null);
  };

  const startAnalysisPipeline = async (relationships?: JoinRelationship[]) => {
    if (stagedFiles.length === 0 || isProcessing) return;

    setIsProcessing(true);
    setIsSnowflakeImport(false);
    setInspectionData(null);
    expectedPhaseRef.current = null;
    updateActiveTaskId(null);

    const onProgress: UploadProgress = (phase, percent) => {
      setTransferProgress({
        label: phase === "uploading" ? "Uploading datasets…" : relationships ? "Joining datasets…" : "Starting separate inspections…",
        percent,
      });
    };

    try {
      if (stagedFiles.length === 1) {
        setTransferProgress({ label: "Uploading dataset…" });
        const { task_id } = await api.uploadFile(stagedFiles[0]);
        expectedPhaseRef.current = "INSPECTION";
        updateActiveTaskId(task_id);
      } else if (relationships) {
        onProgress("uploading");
        const { task_id } = await api.startJoinedAudit(stagedFiles, relationships, onProgress);
        expectedPhaseRef.current = "INSPECTION";
        updateActiveTaskId(task_id);
      } else {
        onProgress("uploading");
        const batch = await api.uploadAuditBatch(stagedFiles, onProgress);
        setIsProcessing(false);
        clearStaging();
        if (onAuditBatchStarted) {
          onAuditBatchStarted(batch);
        } else if (batch.task_ids[0]) {
          expectedPhaseRef.current = "INSPECTION";
          setIsProcessing(true);
          updateActiveTaskId(batch.task_ids[0]);
        }
      }
    } catch (error) {
      setIsProcessing(false);
      toast({ title: "Upload failed", description: error instanceof Error ? error.message : "Could not start the audit.", variant: "destructive" });
    } finally {
      setTransferProgress(null);
    }
  };

  const handleCleaningRules = async (rules: CleaningRulesMap) => {
    if (!taskId) return;

    const ledger = inspectionData?.issue_ledger;
    if (ledger && ledger.issues && ledger.issues.length > 0 && !ledger.locked) {
      const pendingCount = ledger.issues.filter(i => i.status === "pending").length;
      if (pendingCount > 0) {
        toast({
          title: "Pending Issue Ledger Review",
          description: `Please approve, modify, or reject all ${pendingCount} remaining issue(s) in the Issue Ledger before starting analysis.`,
          variant: "destructive",
        });
        document.getElementById("issue-ledger-gate")?.scrollIntoView({ behavior: "smooth", block: "start" });
        return;
      }

      setIsProcessing(true);
      try {
        const lockedRes = await api.lockIssues(taskId);
        setInspectionData(prev => prev ? { ...prev, issue_ledger: lockedRes } : prev);
      } catch (lockErr) {
        setIsProcessing(false);
        const msg = lockErr instanceof Error ? lockErr.message : "Failed to lock Issue Ledger.";
        toast({ title: "Ledger Lock Failed", description: msg, variant: "destructive" });
        return;
      }
    } else {
      setIsProcessing(true);
    }

    expectedPhaseRef.current = "ANALYSIS";
    try {
      await api.startAnalysis(taskId, rules);
    } catch (error: unknown) {
      expectedPhaseRef.current = null;
      setIsProcessing(false);
      console.error("Failed to start analysis:", error);
      let errorMsg = "Failed to apply rules.";
      if (error instanceof Error) errorMsg = error.message;
      toast({ title: "Error", description: errorMsg, variant: "destructive" });
    }
  };

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);

    const droppedFiles = Array.from(e.dataTransfer.files);
    if (droppedFiles.length > 0) {
      addFilesToStaging(droppedFiles);
    }
  }, [addFilesToStaging]);

  const handleFileSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    const selected = e.target.files ? Array.from(e.target.files) : [];
    if (selected.length > 0) {
      addFilesToStaging(selected);
    }
    e.target.value = ""; // Reset input
  };

  // ─── RENDER: HEALTH CHECK + ISSUE LEDGER UI ─────────────────────────────────
  if (inspectionData && !isProcessing) {
    const issueLedgerData = inspectionData.issue_ledger;

    const refreshIssues = async () => {
      if (!taskId) return;
      try {
        const updatedLedger = await api.getIssues(taskId);
        setInspectionData(prev => prev ? { ...prev, issue_ledger: updatedLedger } : prev);
      } catch (e) {
        console.error("Failed to refresh issues:", e);
      }
    };

    const pendingLedgerCount = issueLedgerData && !issueLedgerData.locked
      ? (issueLedgerData.issues || []).filter(i => i.status === "pending").length
      : 0;

    return (
      <div className="space-y-8 max-w-7xl mx-auto">
        {issueLedgerData && issueLedgerData.issues && issueLedgerData.issues.length > 0 && (
          <div id="issue-ledger-gate">
            <IssueLedger
              taskId={taskId!}
              data={issueLedgerData}
              onRefresh={refreshIssues}
              onProceed={() => void handleCleaningRules(healthRules)}
            />
          </div>
        )}

        <DataHealthCheck
          report={inspectionData.quality_report}
          snowflakeMeta={inspectionData.snowflake_meta}
          rules={healthRules}
          onRulesChange={setHealthRules}
          onContinue={(submittedRules) => void handleCleaningRules(submittedRules)}
          isProcessing={isProcessing}
          pendingLedgerCount={pendingLedgerCount}
          onReviewLedgerClick={() => document.getElementById("issue-ledger-gate")?.scrollIntoView({ behavior: "smooth", block: "start" })}
        />
      </div>
    );
  }

  // ─── RENDER: UPLOAD UI ────────────────────────────────────────────────────
  return (
    <m.div
      className="max-w-3xl mx-auto space-y-6"
      initial={{ opacity: 0, y: 15 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4, delay: 0.1 }}
    >
      {/* Process Pipeline: shown when processing is active */}
      <AnimatePresence>
        {isProcessing && taskId && (
          <div className="space-y-3">
            <ProcessPipeline
              taskStatus={taskStatus}
              message={isCancellingSnowflake ? "Waiting for Snowflake to confirm cancellation." : taskMessage}
              progress={taskProgress}
              isActive={isProcessing}
            />
            {isSnowflakeImport && (
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p role="status" className="text-xs text-muted-foreground">
                  {snowflakeImportState && `Snowflake import · ${snowflakeImportState.status.toLowerCase()}`}
                  {snowflakeImportState?.query_id && ` · Query ${snowflakeImportState.query_id}`}
                </p>
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  disabled={isCancellingSnowflake || snowflakeImportState?.status === "FINALIZING"}
                  onClick={async () => {
                    const sessionId = snowflakeSessionRef.current;
                    if (!sessionId) return;
                    setIsCancellingSnowflake(true);
                    try {
                      await api.cancelSnowflakeQuery(taskId, sessionId);
                    } catch (err) {
                      const msg = err instanceof Error ? err.message : "Could not cancel extraction.";
                      toast({ title: "Cancel Failed", description: msg, variant: "destructive" });
                      setIsCancellingSnowflake(false);
                    }
                  }}
                  className="text-xs border-destructive/40 text-destructive hover:bg-destructive/10 cursor-pointer"
                >
                  {isCancellingSnowflake ? "Cancelling..." : "Cancel Snowflake Extraction"}
                </Button>
              </div>
            )}
          </div>
        )}
      </AnimatePresence>

      {(!isProcessing || !taskId) && (
        <Card className="rounded-xl border border-border bg-card">
          <CardContent className="space-y-5 p-3 sm:space-y-6 sm:p-4">
            {isProcessing ? (
              <div className="grid justify-items-center gap-3 rounded-lg border border-border bg-background px-4 py-8 text-center sm:py-10" aria-busy="true">
                <div className="grid size-11 place-items-center rounded-lg border border-border bg-card text-brand">
                  <Loader2 className="size-5 motion-safe:animate-spin" aria-hidden="true" />
                </div>
                <h2 role="status" className="text-base font-bold sm:text-lg">{transferProgress?.label ?? "Preparing datasets…"}</h2>
                {transferProgress?.percent !== undefined && (
                  <div className="flex w-full max-w-64 items-center gap-3">
                    <progress max={100} value={transferProgress.percent} aria-label="File upload progress" className="h-1.5 min-w-0 flex-1 accent-primary" />
                    <span className="text-xs tabular-nums text-muted-foreground">{transferProgress.percent}%</span>
                  </div>
                )}
              </div>
            ) : (
              <>
                <div
                  className={`grid justify-items-center rounded-lg border border-dashed px-4 py-7 text-center transition-colors sm:px-6 sm:py-10 ${isDragging ? "border-brand bg-accent" : "border-input bg-background"}`}
                  onDragOver={(event) => {
                    event.preventDefault();
                    setIsDragging(true);
                  }}
                  onDragLeave={(event) => {
                    if (!(event.relatedTarget instanceof Node) || !event.currentTarget.contains(event.relatedTarget)) {
                      setIsDragging(false);
                    }
                  }}
                  onDrop={handleDrop}
                >
                  <div className="mb-3.5 grid size-12 place-items-center rounded-lg border border-border bg-card text-brand">
                    <Upload className="size-5" aria-hidden="true" />
                  </div>
                  <h2 className="text-xl font-bold tracking-tight sm:text-2xl">
                    {isDragging ? "Drop datasets here" : "Add datasets"}
                  </h2>
                  <p className="mt-2 max-w-[46ch] text-balance text-sm leading-relaxed text-muted-foreground">
                    Drop your files here or browse to select them. Stage one or more datasets before starting the audit.
                  </p>
                  <div className="mt-5 grid w-full max-w-[24rem] gap-2 sm:w-auto sm:max-w-none sm:grid-cols-2">
                    <label className="file-picker block">
                      <input
                        type="file"
                        multiple
                        accept=".csv,.xlsx,.xls,.parquet,.json,.jsonl,.ndjson,.tsv,.feather,.arrow,.gz"
                        onChange={handleFileSelect}
                        className="sr-only"
                      />
                      <Button asChild className="h-11 w-full">
                        <span>
                          <Upload aria-hidden="true" />
                          Browse files
                        </span>
                      </Button>
                    </label>
                    <Button
                      type="button"
                      variant="outline"
                      ref={snowflakeTriggerRef}
                      onClick={() => setIsSnowflakeModalOpen(true)}
                      className="h-11 w-full"
                    >
                      <Database aria-hidden="true" />
                      Connect Snowflake
                    </Button>
                  </div>
                  <p className="mt-4 text-xs leading-relaxed text-muted-foreground">CSV, Excel, Parquet, TSV, JSON, and more</p>
                </div>

                {stagedFiles.length === 0 && (
                  <div className="px-1 pb-1 text-center">
                    <h3 className="mb-3 text-sm font-semibold">Try a sample dataset</h3>
                    <div className="grid gap-2 sm:grid-cols-3">
                      {[
                        { id: "sales_retail", label: "E-Commerce Sales (CSV)" },
                        { id: "clinical_vitals", label: "Clinical Vitals (CSV)" },
                        { id: "finance_budget", label: "Department Budget (CSV)" },
                      ].map(({ id, label }) => (
                        <Button
                          key={id}
                          type="button"
                          variant="secondary"
                          size="sm"
                          onClick={() => handleLoadSample(id)}
                          className="h-auto min-h-10 whitespace-normal px-2 py-2 leading-snug"
                        >
                          <FileSpreadsheet className="text-brand" aria-hidden="true" />
                          <span>{label}</span>
                        </Button>
                      ))}
                    </div>
                  </div>
                )}
              </>
            )}



          {/* Staged Files Queue Manager */}
          {stagedFiles.length > 0 && (
            <m.div
              className="space-y-4 pt-2"
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
            >
              <div className="flex items-center justify-between border-b border-border/60 pb-2">
                <div className="flex items-center gap-2">
                  <h4 className="text-xs sm:text-sm font-display font-bold text-foreground">
                    Staged Datasets
                  </h4>
                  <span className="px-2 py-0.5 rounded-md bg-primary/10 text-primary font-mono text-xs font-bold">
                    {stagedFiles.length}
                  </span>
                </div>
                {!isProcessing && (
                  <AnimatedDeleteButton
                    size="xs"
                    variant="ghost"
                    label="Clear All"
                    confirmLabel="Clear All?"
                    confirmRequired={stagedFiles.length > 1}
                    onDelete={clearStaging}
                    title="Remove all staged files"
                  />
                )}
              </div>

              {/* File Cards List */}
              <div className="space-y-2.5 max-h-[220px] overflow-y-auto pr-1">
                {stagedFiles.map((file, idx) => {
                  const extIndex = file.name.lastIndexOf(".");
                  const ext = extIndex !== -1 ? file.name.slice(extIndex).toLowerCase() : "";
                  return (
                    <m.div
                      key={`${file.name}-${file.size}-${file.lastModified}-${idx}`}
                      className="flex items-center justify-between p-3 rounded-xl bg-muted border border-border hover:border-border t-card-lift"
                      initial={{ opacity: 0, x: -10 }}
                      animate={{ opacity: 1, x: 0 }}
                      exit={{ opacity: 0, x: 10 }}
                    >
                      <div className="flex items-center gap-3 min-w-0">
                        <div className="p-2 rounded-lg bg-brand/10 text-brand shrink-0">
                          <FileSpreadsheet className="h-4 w-4" />
                        </div>
                        <div className="min-w-0">
                          <div className="flex items-center gap-2">
                            <span className="font-display font-semibold text-xs sm:text-sm text-foreground truncate max-w-[140px] sm:max-w-[320px]">
                              {file.name}
                            </span>
                            <span className="px-1.5 py-0.2 rounded bg-secondary text-[10px] font-mono text-foreground uppercase">
                              {ext}
                            </span>
                          </div>
                          <span className="text-[11px] text-muted-foreground font-mono">
                            {formatFileSize(file.size)}
                          </span>
                        </div>
                      </div>

                      {!isProcessing && (
                        <AnimatedDeleteButton
                          size="icon"
                          variant="ghost"
                          onDelete={() => removeFileFromStaging(idx)}
                          className="h-7 w-7 rounded-lg"
                          title="Delete this file from staging"
                        />
                      )}
                    </m.div>
                  );
                })}
              </div>

              {stagedFiles.length > 1 && (
                <div className="space-y-4 rounded-lg border border-border bg-muted p-4">
                  <fieldset disabled={isProcessing} className="space-y-2">
                    <legend className="mb-2 text-sm font-semibold">How should these datasets be audited?</legend>
                    <label className="flex items-start gap-2 text-sm">
                      <input type="radio" name="audit-mode" className="mt-1 accent-primary" checked={auditMode === "separate"} onChange={() => setAuditMode("separate")} />
                      <span><strong>Audit separately</strong><br /><span className="text-muted-foreground">Inspect each file and review its report individually.</span></span>
                    </label>
                    <label className="flex items-start gap-2 text-sm">
                      <input type="radio" name="audit-mode" className="mt-1 accent-primary" checked={auditMode === "join"} onChange={() => setAuditMode("join")} />
                      <span><strong>Join and audit</strong><br /><span className="text-muted-foreground">Link related files and inspect the combined rows.</span></span>
                    </label>
                  </fieldset>
                  {auditMode === "join" ? (
                    <JoinAuditOptions
                      key={JSON.stringify(stagedFiles.map(file => [file.name, file.size, file.lastModified]))}
                      files={stagedFiles}
                      busy={isProcessing}
                      onConfirm={relationships => void startAnalysisPipeline(relationships)}
                    />
                  ) : (
                    <Button type="button" disabled={isProcessing} onClick={() => void startAnalysisPipeline()}>
                      Start {stagedFiles.length} separate audits
                    </Button>
                  )}
                </div>
              )}

              {stagedFiles.length === 1 && !isProcessing && (
                <ShimmerActionButton
                  onClick={() => void startAnalysisPipeline()}
                  className="w-full min-h-[50px] rounded-lg"
                  icon={<FileSpreadsheet className="h-4 w-4 shrink-0" />}
                  trailingIcon={<ArrowRight className="h-4 w-4 shrink-0" />}
                >
                  Start Analysis &amp; Audit (1 Dataset)
                </ShimmerActionButton>
              )}
            </m.div>
          )}
          </CardContent>
        </Card>
      )}

      {/* Privacy & Data Handling Disclosure */}
      <m.div
        className="p-6 rounded-lg border border-border bg-card space-y-4"
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ delay: 0.3 }}
      >
        <div className="flex items-center justify-between gap-3 border-b border-border pb-3.5">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-secondary border border-border text-success shrink-0">
              <Shield className="h-4 w-4" />
            </div>
            <div>
              <h3 className="text-sm font-display font-bold text-foreground leading-none">
                Zero-Persistence Privacy Architecture
              </h3>
              <p className="text-[11px] font-mono text-muted-foreground mt-1">
                Polars ephemeral RAM execution • 100% locally isolated
              </p>
            </div>
          </div>
        </div>

        <ul className="space-y-2 text-[11px] sm:text-xs text-muted-foreground leading-relaxed font-sans">
          <li className="flex items-start gap-2">
            <Lock className="h-3.5 w-3.5 text-primary/70 mt-0.5 shrink-0" />
            <span><strong className="text-foreground">Session-scoped processing:</strong> Your file is processed for this audit session and is not used for training.</span>
          </li>
          <li className="flex items-start gap-2">
            <Lock className="h-3.5 w-3.5 text-primary/70 mt-0.5 shrink-0" />
            <span><strong className="text-foreground">Controlled retention:</strong> Download the outputs you need before the session expires.</span>
          </li>
          <li className="flex items-start gap-2">
            <Lock className="h-3.5 w-3.5 text-primary/70 mt-0.5 shrink-0" />
            <span><strong className="text-foreground">No Third-Party Sharing:</strong> Raw row-level data is never sent to any external AI provider. Only aggregated statistical summaries are used for insight generation.</span>
          </li>
          <li className="flex items-start gap-2">
            <Lock className="h-3.5 w-3.5 text-primary/70 mt-0.5 shrink-0" />
            <span><strong className="text-foreground">End-to-End Encryption:</strong> All uploads are transmitted over HTTPS / TLS 1.3. Server-side memory is isolated per request.</span>
          </li>
        </ul>

        <div className="pt-2 border-t border-border flex items-center justify-between text-[11px] text-muted-foreground">
          <span>Enterprise privacy standards built-in</span>
          <Link to="/privacy-policy" className="text-brand hover:underline dark:hover:text-foreground font-semibold">
            Read Security Architecture &rarr;
          </Link>
        </div>
      </m.div>

      {/* Snowflake Data Warehouse Integration Modal */}
      <SnowflakeConnectModal
        isOpen={isSnowflakeModalOpen}
        onClose={() => setIsSnowflakeModalOpen(false)}
        onCloseAutoFocus={(event) => {
          if (!snowflakeTriggerRef.current) return;
          event.preventDefault();
          snowflakeTriggerRef.current.focus();
        }}
        onImportStarted={(importedTaskId, sessionId) => {
          snowflakeSessionRef.current = sessionId;
          setIsCancellingSnowflake(false);
          setSnowflakeImportState(null);
          updateActiveTaskId(importedTaskId);
          setIsSnowflakeImport(true);
          setIsProcessing(true);
          expectedPhaseRef.current = 'INSPECTION';
          toast({
            title: "Snowflake Ingestion Active",
            description: "Streaming Snowflake records into the inspection audit engine...",
          });
        }}
      />
    </m.div>
  );
};
