import type { ApiResponse, InspectionResult } from "@/types/api";

const taskStatuses = ["PENDING", "PROCESSING", "WAITING_FOR_USER", "COMPLETED", "FAILED"] as const;
export type TaskStatus = (typeof taskStatuses)[number];
export type JobTaskResult = ApiResponse | InspectionResult | { message?: string; stage?: string };

export interface StatusResponse {
  task_id: string;
  status: TaskStatus;
  progress: number;
  message: string;
  result?: JobTaskResult | null;
  error?: string | null;
  report_download_url?: string | null;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function isInspectionResult(value: unknown): value is InspectionResult {
  return isRecord(value) && isRecord(value.quality_report);
}

export function isAuditResult(value: unknown): value is ApiResponse {
  return isRecord(value) && isRecord(value.analysis) && isRecord(value.info);
}

function readResult(value: unknown): StatusResponse["result"] {
  if (isInspectionResult(value) || isAuditResult(value) || value === null) return value;
  if (isRecord(value)) {
    return {
      message: typeof value.message === "string" ? value.message : undefined,
      stage: typeof value.stage === "string" ? value.stage : undefined,
    };
  }
  return undefined;
}

export function parseAuditStatus(value: unknown, taskId: string, allowImplicitTaskId = false): StatusResponse | null {
  if (!isRecord(value)) return null;
  if (value.task_id !== taskId && !(allowImplicitTaskId && value.task_id === undefined)) return null;
  if (typeof value.status !== "string" || typeof value.message !== "string") return null;
  const receivedStatus = value.status.toUpperCase();
  const status = taskStatuses.find(candidate => candidate === receivedStatus);
  if (!status || typeof value.progress !== "number" || !Number.isFinite(value.progress)) return null;

  return {
    task_id: taskId,
    status,
    progress: Math.max(0, Math.min(100, value.progress)),
    message: value.message,
    result: readResult(value.result),
    error: typeof value.error === "string" ? value.error : null,
    report_download_url: typeof value.report_download_url === "string" ? value.report_download_url : null,
  };
}
