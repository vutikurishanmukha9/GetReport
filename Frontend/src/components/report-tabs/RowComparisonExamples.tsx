import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { api } from "@/services/api";
import type { RowComparisonExample, RowComparisonResponse } from "@/types/api";

interface RequestState {
  taskId: string;
  result?: RowComparisonResponse;
  failed?: boolean;
}

function Examples({ rows, count, kind }: {
  rows: RowComparisonExample[];
  count: number;
  kind: "edited" | "removed";
}) {
  if (!count) return <p className="text-sm text-muted-foreground">No rows were {kind} during cleaning.</p>;

  return (
    <div className="space-y-3">
      <p className="text-xs text-muted-foreground">Showing {rows.length.toLocaleString()} of {count.toLocaleString()} {kind} rows. Row numbers refer to the audit input.</p>
      {rows.map((row) => (
        <details key={row.source_row} className="rounded-lg border border-border bg-background">
          <summary className="cursor-pointer break-words px-4 py-3 text-sm font-medium">
            Row {row.source_row.toLocaleString()}
            <span className="ml-2 text-xs font-normal text-muted-foreground">
              {row.reason ?? `${row.changed_cells ?? row.cells.length} changed cells`}
            </span>
          </summary>
          <div className="space-y-2 border-t border-border px-4 py-3">
            {row.cells.map((cell, index) => (
              <div key={`${cell.column}:${index}`} className="grid gap-1 rounded-md bg-muted/40 p-2.5 text-sm sm:grid-cols-3 sm:items-start">
                <span className="min-w-0 break-words font-medium">{cell.column}</span>
                <div className="min-w-0 break-words"><span className="text-xs text-muted-foreground">Before </span>{cell.before}</div>
                <div className="min-w-0 break-words"><span className="text-xs text-muted-foreground">After </span>{cell.after ?? "Row removed"}</div>
                {cell.rule && <p className="text-xs text-muted-foreground sm:col-span-3">{cell.rule}</p>}
              </div>
            ))}
            {(row.changed_cells ?? 0) > row.cells.length && (
              <p className="text-xs text-muted-foreground">Showing {row.cells.length} of {row.changed_cells} changed cells.</p>
            )}
          </div>
        </details>
      ))}
    </div>
  );
}

export function RowComparisonExamples({ taskId }: { taskId: string }) {
  const [attempt, setAttempt] = useState(0);
  const [request, setRequest] = useState<RequestState | null>(null);
  const result = request?.taskId === taskId ? request.result : undefined;
  const failed = request?.taskId === taskId && request.failed;

  useEffect(() => {
    if (attempt === 0) return;
    const controller = new AbortController();
    let expiryTimer: number | undefined;
    api.getComparisonRows(taskId, controller.signal).then((response) => {
      if (controller.signal.aborted) return;
      if (response.status === "ready") {
        const remaining = response.expires_at * 1000 - Date.now();
        if (remaining <= 0) {
          setRequest({ taskId, result: { status: "expired" } });
          return;
        }
        expiryTimer = window.setTimeout(() => setRequest({ taskId, result: { status: "expired" } }), remaining);
      }
      setRequest({ taskId, result: response });
    }).catch(() => {
      if (!controller.signal.aborted) setRequest({ taskId, failed: true });
    });
    return () => {
      controller.abort();
      window.clearTimeout(expiryTimer);
    };
  }, [attempt, taskId]);

  const load = () => {
    setRequest(null);
    setAttempt((previous) => previous + 1);
  };

  return (
    <Card className="space-y-3 p-4 sm:p-5">
      <div>
        <h3 className="font-semibold">Row examples</h3>
        <p className="mt-1 text-sm text-muted-foreground">Review a sample of edited and removed rows. Text and sensitive values are masked. Examples expire one hour after report generation.</p>
      </div>
      {attempt === 0 || failed ? (
        <div>
          {failed && <p role="alert" className="mb-2 text-sm text-muted-foreground">Couldn’t load the row examples.</p>}
          <Button type="button" variant="outline" size="sm" onClick={load}>
            {failed ? "Retry row examples" : "View row examples"}
          </Button>
        </div>
      ) : !result ? (
        <p role="status" className="text-sm text-muted-foreground">Loading row examples…</p>
      ) : result.status === "ready" ? (
        <Tabs defaultValue={result.edited_count || !result.removed_count ? "edited" : "removed"}>
          <TabsList aria-label="Row example types" className="h-auto flex-wrap justify-start">
            <TabsTrigger value="edited">Edited rows ({result.edited_count.toLocaleString()})</TabsTrigger>
            <TabsTrigger value="removed">Removed rows ({result.removed_count.toLocaleString()})</TabsTrigger>
          </TabsList>
          <TabsContent value="edited">
            <Examples rows={result.edited} count={result.edited_count} kind="edited" />
          </TabsContent>
          <TabsContent value="removed">
            <Examples rows={result.removed} count={result.removed_count} kind="removed" />
          </TabsContent>
        </Tabs>
      ) : (
        <p role="status" className="text-sm text-muted-foreground">
          {result.status === "expired" ? "Row examples have expired. The cleaning summary is still available." : "Verified row examples are unavailable for this audit."}
        </p>
      )}
    </Card>
  );
}
