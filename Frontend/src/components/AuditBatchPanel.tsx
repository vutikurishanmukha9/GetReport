import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { api, type AuditBatchStatus } from "@/services/api";

const statusLabels: Record<string, string> = {
  PENDING: "Queued",
  PROCESSING: "Processing",
  WAITING_FOR_USER: "Ready for review",
  COMPLETED: "Audit complete",
  FAILED: "Failed",
};

interface AuditBatchPanelProps {
  batchId: string;
  activeTaskId?: string | null;
  submissionErrors: { filename: string; error?: string }[];
  onOpenTask: (taskId: string) => void;
  onClose: () => void;
}

export function AuditBatchPanel({ batchId, activeTaskId, submissionErrors, onOpenTask, onClose }: AuditBatchPanelProps) {
  const [batch, setBatch] = useState<AuditBatchStatus | null>(null);
  const [failure, setFailure] = useState("");

  useEffect(() => {
    const controller = new AbortController();
    let timer: number | undefined;

    const refresh = async () => {
      try {
        const result = await api.getAuditBatch(batchId, controller.signal);
        if (controller.signal.aborted) return;
        setBatch(result);
        setFailure("");
        const allFinished = result.tasks.every(task => ["COMPLETED", "FAILED"].includes(task.status.toUpperCase()));
        if (allFinished) return;
      } catch (error) {
        if (controller.signal.aborted) return;
        setFailure(error instanceof Error ? error.message : "Could not refresh audit status.");
      }
      timer = window.setTimeout(refresh, 3500);
    };

    void refresh();
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [batchId]);

  return (
    <section className="site-container pt-6" aria-label="Separate audits">
      <div className="rounded-lg border border-border bg-card p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h2 className="font-semibold">Separate audits{batch ? ` · ${batch.tasks.length}` : ""}</h2>
          <Button type="button" variant="ghost" size="sm" onClick={onClose}>Hide batch</Button>
        </div>
        {!batch && !failure && <p role="status" className="text-sm text-muted-foreground">Loading audit status…</p>}
        {failure && <p role="status" className="text-sm text-destructive">{failure}</p>}
        <ul className="divide-y divide-border">
          {batch?.tasks.map(task => {
            const status = task.status.toUpperCase();
            const canOpen = status === "WAITING_FOR_USER" || status === "COMPLETED";
            return (
              <li key={task.task_id} className="flex flex-wrap items-center justify-between gap-3 py-2.5">
                <div className="min-w-0 flex-1">
                  <p className="break-all text-sm font-medium">{task.filename}</p>
                  <p className="text-xs text-muted-foreground">{statusLabels[status] || task.status}{task.error ? ` · ${task.error}` : ""}</p>
                </div>
                {status === "PENDING" || status === "PROCESSING" ? (
                  <progress className="h-1.5 w-24 accent-primary" max={100} value={task.progress} aria-label={`${task.filename} progress`} />
                ) : canOpen && (
                  <Button type="button" variant="outline" size="sm" disabled={task.task_id === activeTaskId} onClick={() => onOpenTask(task.task_id)}>
                    {task.task_id === activeTaskId ? "Open now" : status === "COMPLETED" ? "Open audit" : "Review inspection"}
                  </Button>
                )}
              </li>
            );
          })}
          {submissionErrors.map((error, index) => <li key={`${error.filename}-${index}`} className="py-2.5 text-sm text-destructive">{error.filename} · {error.error}</li>)}
        </ul>
      </div>
    </section>
  );
}
