const DEFAULT_GRADE_COLOR =
  "bg-secondary text-foreground border-border";

const EMERALD_GRADE_COLOR =
  "bg-success/15 text-success border-success/40 dark:bg-success/40";

const GRADE_COLOR_MAP = new Map<string, string>([
  ["A", EMERALD_GRADE_COLOR],
  ["B", EMERALD_GRADE_COLOR],
  ["C", "bg-warning/15 text-warning border-warning/40 dark:bg-warning/40"],
  ["D", "bg-warning/15 text-warning border-warning/40 dark:bg-warning/40"],
  ["F", "bg-destructive/15 text-destructive border-destructive/40 dark:bg-destructive/40"],
]);

export function getGradeColorClass(grade: string): string {
  return GRADE_COLOR_MAP.get((grade || "").toUpperCase()) ?? DEFAULT_GRADE_COLOR;
}

interface SealGradeConfig {
  container: string;
  label: string;
  grade: string;
  score: string;
}

const SEAL_EMERALD_CONFIG: SealGradeConfig = {
  container:
    "bg-success/10 border-success/40 text-success dark:bg-success/40",
  label: "text-success",
  grade: "text-success",
  score: "text-success",
};

const SEAL_GRADE_MAP = new Map<string, SealGradeConfig>([
  ["A", SEAL_EMERALD_CONFIG],
  ["B", SEAL_EMERALD_CONFIG],
  [
    "C",
    {
      container:
        "bg-warning/10 border-warning/40 text-warning dark:bg-warning/40",
      label: "text-warning",
      grade: "text-warning",
      score: "text-warning",
    },
  ],
  [
    "D",
    {
      container:
        "bg-warning/10 border-warning/40 text-warning dark:bg-warning/40",
      label: "text-warning",
      grade: "text-warning",
      score: "text-warning",
    },
  ],
  [
    "F",
    {
      container:
        "bg-destructive/10 border-destructive/40 text-destructive dark:bg-destructive/40",
      label: "text-destructive",
      grade: "text-destructive",
      score: "text-destructive",
    },
  ],
]);

const DEFAULT_SEAL_CONFIG: SealGradeConfig = {
  container:
    "bg-secondary border-border text-foreground",
  label: "text-foreground",
  grade: "text-foreground",
  score: "text-foreground",
};

export function getSealGradeConfig(grade: string): SealGradeConfig {
  return SEAL_GRADE_MAP.get((grade || "B").toUpperCase()) ?? DEFAULT_SEAL_CONFIG;
}

const VALID_MAIN_TABS = new Set([
  "overview",
  "before-after",
  "charts",
  "ledger",
  "stats",
  "sql",
  "bi_analytics",
  "export",
]);

export const MAIN_TAB_TRIGGER_CLASS =
  "group flex-auto justify-center min-h-[38px] rounded-xl text-xs px-3 py-2 font-sans font-semibold data-[state=active]:bg-primary data-[state=active]:text-primary-foreground data-[state=active]:border-primary text-foreground hover:text-foreground hover:bg-accent transition-all inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer border border-transparent";

export const TAB_COUNT_BADGE_CLASS =
  "tab-count-badge inline-flex items-center justify-center h-[18px] min-w-[18px] px-1.5 rounded-full text-[10px] leading-none font-sans font-bold tabular-nums bg-secondary text-foreground border border-border group-data-[state=active]:bg-accent group-data-[state=active]:text-brand group-data-[state=active]:border-transparent";

export function normalizeMainTab(tab?: string | null): string {
  if (tab && VALID_MAIN_TABS.has(tab)) return tab;
  return "overview";
}
