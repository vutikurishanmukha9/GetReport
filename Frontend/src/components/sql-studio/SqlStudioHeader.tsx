import React from "react";
import {
  Maximize2,
  Minimize2,
  PanelLeftClose,
  PanelLeftOpen,
  Terminal,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import type { RecentDatasetItem } from "@/types/api";

interface SqlStudioHeaderProps {
  selectedTaskId: string;
  activeTableName: string;
  resolvedDatasetName: string;
  resolvedRowCount: number;
  columnCount: number;
  allowDatasetSwitching: boolean;
  availableDatasets: RecentDatasetItem[];
  loadingDatasets: boolean;
  onSelectDataset: (taskId: string) => void;
  showInspector: boolean;
  onToggleInspector: () => void;
  isFullscreen: boolean;
  onToggleFullscreen: () => void;
}

export const SqlStudioHeader: React.FC<SqlStudioHeaderProps> = ({
  selectedTaskId,
  activeTableName,
  resolvedDatasetName,
  resolvedRowCount,
  columnCount,
  allowDatasetSwitching,
  availableDatasets,
  loadingDatasets,
  onSelectDataset,
  showInspector,
  onToggleInspector,
  isFullscreen,
  onToggleFullscreen,
}) => {
  return (
    <div className="px-4 sm:px-6 py-4 border-b border-border bg-secondary flex flex-col xl:flex-row xl:items-center justify-between gap-3">
      <div className="flex min-w-0 items-start gap-3 sm:items-center">
        <div className="h-10 w-10 rounded-xl bg-brand/10 border border-brand/25 dark:bg-success/10 dark:border-success/40 flex items-center justify-center shrink-0">
          <Terminal className="h-5 w-5 text-brand dark:text-success" />
        </div>
        <div className="min-w-0 space-y-0.5 break-words">
          <div className="flex items-center gap-2 flex-wrap">
            <h3 className="text-base sm:text-lg font-display font-bold tracking-tight text-foreground">
              DuckDB SQL Studio
            </h3>
            <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold bg-success/15 text-success border border-success/40 dark:bg-success/10">
              <span className="h-1.5 w-1.5 rounded-full bg-success/10" />
              In-Process Arrow
            </span>
            <span className="px-2 py-0.5 rounded-md text-[10px] font-mono font-medium bg-secondary text-foreground border border-border">
              view: <strong>{activeTableName || "dataset"}</strong>
            </span>
          </div>
          <p className="text-[11px] font-sans text-muted-foreground tabular-nums">
            {selectedTaskId
              ? `${resolvedDatasetName} · ${resolvedRowCount.toLocaleString()} rows × ${columnCount} columns · Read-only sandbox`
              : "Select an audited dataset to run read-only analytical SQL queries"}
          </p>
        </div>
      </div>

      <div className="flex items-center gap-2 flex-wrap">
        {allowDatasetSwitching && (
          <div className="flex w-full min-w-0 items-center gap-1.5 sm:w-auto">
            <Select
              value={selectedTaskId || undefined}
              disabled={loadingDatasets || availableDatasets.length === 0}
              onValueChange={onSelectDataset}
            >
              <SelectTrigger
                id="duckdb-dataset-select"
                aria-label="Active dataset"
                className="min-h-11 w-full min-w-0 rounded-[7px] border-border bg-card px-2.5 font-mono text-xs text-foreground sm:min-h-8 sm:max-w-[240px]"
              >
                <SelectValue
                  placeholder={
                    loadingDatasets
                      ? "Loading datasets…"
                      : availableDatasets.length === 0
                        ? "No datasets uploaded"
                        : "Select dataset"
                  }
                />
              </SelectTrigger>
              <SelectContent align="end">
                {availableDatasets.map((ds) => (
                  <SelectItem key={ds.task_id} value={ds.task_id} className="text-xs font-mono">
                    {ds.filename}{ds.rows != null && Number.isFinite(ds.rows) ? ` (${ds.rows.toLocaleString()} rows)` : ""}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
        )}

        <Button
          type="button"
          size="sm"
          variant="outline"
          onClick={onToggleInspector}
          className="h-8 rounded-[7px] border-border bg-muted hover:bg-card text-foreground text-xs gap-1.5 cursor-pointer"
          title={showInspector ? "Hide Inspector panel" : "Show Inspector panel"}
        >
          {showInspector ? <PanelLeftClose className="h-3.5 w-3.5" /> : <PanelLeftOpen className="h-3.5 w-3.5" />}
          <span>{showInspector ? "Hide Inspector" : "Show Inspector"}</span>
        </Button>

        <Button
          type="button"
          size="sm"
          variant="outline"
          onClick={onToggleFullscreen}
          className="h-8 rounded-[7px] border-border bg-muted hover:bg-card text-foreground text-xs gap-1.5 cursor-pointer"
          aria-label={isFullscreen ? "Exit fullscreen focus mode" : "Enter fullscreen focus mode"}
          title={isFullscreen ? "Exit Focus Mode (Esc)" : "Expand SQL Studio"}
        >
          {isFullscreen ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
          <span className="hidden sm:inline">{isFullscreen ? "Exit Focus" : "Expand"}</span>
        </Button>
      </div>
    </div>
  );
};
