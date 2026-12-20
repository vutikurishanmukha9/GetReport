import { useEffect, useState } from "react";
import { Check, Code2, Copy, Cpu, FileCode2, Play, Plus, Search, Square, Trash2, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";
import { ROW_LIMIT_OPTIONS, type QueryRowLimit, type SqlWorksheetTab } from "./types";

interface SqlEditorToolbarProps {
  worksheets: SqlWorksheetTab[];
  activeWorksheetId: string;
  onSelectWorksheet: (id: string) => void;
  onAddWorksheet: () => void;
  onCloseWorksheet: (id: string) => void;
  lineCount: number;
  charCount: number;
  sqlLimit: QueryRowLimit;
  onSqlLimitChange: (limit: QueryRowLimit) => void;
  sqlRunning: boolean;
  canRun: boolean;
  hasSelection: boolean;
  onFormat: () => void;
  onExplain: () => void;
  onCopy: () => void;
  onClear: () => void;
  onRun: () => void;
  onCancel: () => void;
  onOpenCommandPalette: () => void;
}

const DOCK_BUTTON_CLASS =
  "h-full px-2.5 rounded-[5px] text-xs font-medium gap-1.5 text-foreground hover:text-foreground hover:bg-accent transition-colors [&_svg]:size-3.5";

const TOOLTIP_CONTENT_CLASS =
  "rounded-[6px] border border-border bg-card px-2.5 py-1 text-[11px] font-sans text-foreground";

export function SqlEditorToolbar({
  worksheets,
  activeWorksheetId,
  onSelectWorksheet,
  onAddWorksheet,
  onCloseWorksheet,
  lineCount,
  charCount,
  sqlLimit,
  onSqlLimitChange,
  sqlRunning,
  canRun,
  hasSelection,
  onFormat,
  onExplain,
  onCopy,
  onClear,
  onRun,
  onCancel,
  onOpenCommandPalette,
}: SqlEditorToolbarProps) {
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!copied) return undefined;
    const timer = window.setTimeout(() => setCopied(false), 1800);
    return () => window.clearTimeout(timer);
  }, [copied]);

  const handleCopyClick = () => {
    onCopy();
    setCopied(true);
  };

  const handleLimitChange = (value: string) => {
    const matched = ROW_LIMIT_OPTIONS.find((opt) => String(opt) === value);
    if (matched !== undefined) {
      onSqlLimitChange(matched);
    }
  };

  return (
    <TooltipProvider delayDuration={250}>
      <div className="bg-secondary border-b border-border">
        <div className="px-3.5 pt-2 pb-0 flex items-center justify-between gap-2 border-b border-border overflow-x-auto scrollbar-none">
          <div className="flex items-center gap-1 min-w-0">
            {worksheets.map((tab) => {
              const isActive = tab.id === activeWorksheetId;
              return (
                <div
                  key={tab.id}
                  className={cn(
                    "group inline-flex items-center gap-1.5 h-7 px-2.5 rounded-t-[6px] border border-b-0 text-[11px] font-mono transition-colors shrink-0",
                    isActive
                      ? "bg-card border-border font-semibold text-foreground"
                      : "bg-transparent border-transparent text-muted-foreground hover:text-foreground hover:bg-accent",
                  )}
                >
                  <button
                    type="button"
                    onClick={() => onSelectWorksheet(tab.id)}
                    className="inline-flex items-center gap-1.5 cursor-pointer bg-transparent border-0 p-0 text-inherit font-inherit"
                  >
                    <FileCode2
                      className={cn(
                        "h-3 w-3 shrink-0",
                        isActive ? "text-brand dark:text-success" : "text-muted-foreground",
                      )}
                    />
                    <span>{tab.title}</span>
                  </button>
                  {worksheets.length > 1 && (
                    <button
                      type="button"
                      aria-label={`Close ${tab.title}`}
                      onClick={() => onCloseWorksheet(tab.id)}
                      className="opacity-60 hover:opacity-100 text-muted-foreground hover:text-destructive cursor-pointer p-0.5 rounded"
                    >
                      <X className="h-2.5 w-2.5" />
                    </button>
                  )}
                </div>
              );
            })}

            <button
              type="button"
              onClick={onAddWorksheet}
              title="New SQL worksheet tab"
              aria-label="New worksheet tab"
              className="inline-flex items-center justify-center h-6 w-6 rounded-[5px] text-muted-foreground hover:text-foreground hover:bg-accent cursor-pointer shrink-0 mb-0.5"
            >
              <Plus className="h-3.5 w-3.5" />
            </button>
          </div>

          <div className="flex items-center gap-2 shrink-0 pb-1">
            <span className="text-[11px] font-mono text-muted-foreground hidden sm:inline tabular-nums">
              {lineCount} {lineCount === 1 ? "line" : "lines"} · {charCount} chars
            </span>
            <button
              type="button"
              onClick={onOpenCommandPalette}
              title="Open SQL Command Palette (Ctrl+K)"
              className="inline-flex items-center gap-1 h-6 px-2 rounded-[5px] border border-border bg-muted hover:bg-card text-[10px] font-mono text-muted-foreground cursor-pointer"
            >
              <Search className="h-2.5 w-2.5" />
              <span className="hidden md:inline">Commands</span>
              <kbd className="text-[9px] opacity-75">Ctrl+K</kbd>
            </button>
          </div>
        </div>

        <div className="px-3.5 py-2 flex flex-wrap items-center justify-between gap-2">
          <div className="inline-flex items-center gap-1.5">
            <label
              htmlFor="duckdb-row-limit"
              className="text-[11px] font-mono font-medium text-muted-foreground select-none cursor-pointer"
            >
              Max rows:
            </label>
            <Select value={String(sqlLimit)} onValueChange={handleLimitChange}>
              <SelectTrigger
                id="duckdb-row-limit"
                aria-label="Max rows:"
                className="h-8 w-auto min-w-[4.75rem] rounded-[7px] border border-border bg-card px-2.5 gap-1.5 text-xs font-mono font-semibold text-foreground hover:bg-accent hover:border-border focus:ring-1 focus:ring-brand/30 focus:ring-offset-0 dark:focus:ring-ring tabular-nums transition-colors cursor-pointer [&>svg]:h-3.5 [&>svg]:w-3.5 [&>svg]:text-muted-foreground"
              >
                <SelectValue>{sqlLimit}</SelectValue>
              </SelectTrigger>
              <SelectContent
                align="start"
                className="min-w-[8.75rem] rounded-lg border border-border bg-card p-1"
              >
                {ROW_LIMIT_OPTIONS.map((opt) => (
                  <SelectItem
                    key={opt}
                    value={String(opt)}
                    className="rounded-[5px] py-1.5 text-xs font-mono tabular-nums cursor-pointer"
                  >
                    {opt} rows
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>

          <div className="flex items-center gap-2 flex-wrap">
            <div
              role="group"
              aria-label="SQL editor actions"
              className="inline-flex items-center h-8 p-[3px] gap-0.5 rounded-[7px] border border-border bg-card"
            >
              <Tooltip>
                <TooltipTrigger asChild>
                  <Button type="button" size="xs" variant="ghost" onClick={onFormat} className={DOCK_BUTTON_CLASS}>
                    <Code2 className="text-muted-foreground" />
                    <span>Format</span>
                  </Button>
                </TooltipTrigger>
                <TooltipContent side="bottom" className={TOOLTIP_CONTENT_CLASS}>
                  Format SQL keywords
                </TooltipContent>
              </Tooltip>

              <Separator orientation="vertical" className="h-3.5 w-[1px] bg-secondary" />

              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    type="button"
                    size="xs"
                    variant="ghost"
                    disabled={sqlRunning || !canRun}
                    onClick={onExplain}
                    className={DOCK_BUTTON_CLASS}
                  >
                    <Cpu className="text-muted-foreground" />
                    <span>Explain</span>
                  </Button>
                </TooltipTrigger>
                <TooltipContent side="bottom" className={TOOLTIP_CONTENT_CLASS}>
                  Inspect DuckDB physical query plan
                </TooltipContent>
              </Tooltip>

              <Separator orientation="vertical" className="h-3.5 w-[1px] bg-secondary" />

              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    type="button"
                    size="xs"
                    variant="ghost"
                    onClick={handleCopyClick}
                    className={DOCK_BUTTON_CLASS}
                  >
                    {copied ? (
                      <Check className="text-success" />
                    ) : (
                      <Copy className="text-muted-foreground" />
                    )}
                    <span className={copied ? "text-success" : undefined}>
                      {copied ? "Copied" : "Copy"}
                    </span>
                  </Button>
                </TooltipTrigger>
                <TooltipContent side="bottom" className={TOOLTIP_CONTENT_CLASS}>
                  Copy query to clipboard
                </TooltipContent>
              </Tooltip>

              <Separator orientation="vertical" className="h-3.5 w-[1px] bg-secondary" />

              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    type="button"
                    size="xs"
                    variant="ghost"
                    onClick={onClear}
                    className="group h-full px-2.5 rounded-[5px] text-xs font-medium gap-1.5 text-muted-foreground hover:text-destructive hover:bg-destructive/10 dark:hover:bg-destructive/10 transition-colors [&_svg]:size-3.5"
                  >
                    <Trash2 className="text-muted-foreground group-hover:text-destructive transition-colors" />
                    <span>Clear</span>
                  </Button>
                </TooltipTrigger>
                <TooltipContent side="bottom" className={TOOLTIP_CONTENT_CLASS}>
                  Clear editor and results
                </TooltipContent>
              </Tooltip>
            </div>

            {sqlRunning ? (
              <Button
                type="button"
                size="xs"
                onClick={onCancel}
                className="h-8 px-3.5 rounded-[7px] text-xs font-semibold gap-1.5 bg-destructive hover:bg-destructive text-foreground border border-destructive/40 [&_svg]:size-3"
              >
                <Square className="fill-current" />
                <span>Cancel</span>
              </Button>
            ) : (
              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    type="button"
                    size="xs"
                    disabled={!canRun}
                    onClick={onRun}
                    className="btn-maroon h-8 px-3.5 rounded-[7px] text-xs font-semibold gap-1.5 bg-primary hover:bg-primary/90 text-primary-foreground border border-primary [&_svg]:size-3.5"
                  >
                    <Play className="fill-current" />
                    <span>{hasSelection ? "Run Selection" : "Run Query"}</span>
                  </Button>
                </TooltipTrigger>
                <TooltipContent side="bottom" className={TOOLTIP_CONTENT_CLASS}>
                  Execute SQL {hasSelection ? "selection" : "query"}{" "}
                  <kbd className="ml-1 rounded bg-muted px-1 py-0.5 font-mono text-[10px]">
                    Ctrl+Enter
                  </kbd>
                </TooltipContent>
              </Tooltip>
            )}
          </div>
        </div>
      </div>
    </TooltipProvider>
  );
}
