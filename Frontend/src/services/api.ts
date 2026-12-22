import type {
    IssueLedgerData,
    IssueMutationResponse,
    ExportFormat,
    RecentDatasetItem,
    RowComparisonResponse,
    GoldenQueryItem,
    CleaningRulesMap,
    DataRow,
    PrimitiveValue,
    SnowflakeConnectParams,
    SnowflakeConnectResponse,
    SnowflakeDatabase,
    SnowflakeSchema,
    SnowflakeObject,
    SnowflakeProfile,
    SnowflakeSelection,
    SnowflakePreviewResponse,
    SnowflakeImportResponse,
} from "@/types/api";
import { parseAuditStatus, type StatusResponse } from "@/types/audit-status";
export type { StatusResponse } from "@/types/audit-status";

function normalizeApiBaseUrl(rawUrl?: string): string {
    const isProd = import.meta.env.PROD || ("window" in globalThis && window.location.hostname !== "localhost" && window.location.hostname !== "127.0.0.1");
    const fallback = isProd ? "https://getreport.onrender.com/api" : "http://localhost:8000/api";
    let url = (rawUrl || fallback).trim().replace(/\/+$/, "");
    if (!url.endsWith("/api")) {
        url = `${url}/api`;
    }
    return url;
}

const API_BASE_URL = normalizeApiBaseUrl(import.meta.env.VITE_API_URL);
const REQUEST_TIMEOUT_MS = 45_000;

// ─── Response Types ─────────────────────────────────────────────────────────

export interface AuditBatch {
    batch_id: string;
    task_ids: string[];
    tasks: { task_id?: string; filename: string; error?: string }[];
}

export interface AuditBatchStatus {
    batch_id: string;
    tasks: (Omit<StatusResponse, "status" | "result" | "report_download_url"> & { filename: string; status: string })[];
}

export interface JoinRelationship {
    left_file: number;
    left_key: string;
    right_file: number;
    right_key: string;
    how: "inner" | "left" | "full";
}

export interface JoinPreview {
    files: { filename: string; rows: number }[];
    steps: (JoinRelationship & {
        left_rows: number;
        right_rows: number;
        left_unmatched: number;
        right_unmatched: number;
        matched_pairs: number;
        extra_matches: number;
        output_rows: number;
    })[];
    output_rows: number;
    output_columns: number;
}

export interface DatasetHeaders {
    filename: string;
    columns: string[];
    join_columns: string[];
}

export type UploadProgress = (phase: "uploading" | "processing", percent?: number) => void;

export interface ReportStatusResponse {
    status: "ready" | "generating" | "not_started" | "failed";
    download_url?: string;
}

export interface SqlExplainNodeDto {
    name: string;
    children?: SqlExplainNodeDto[];
    extra_info?: Record<string, PrimitiveValue | string[]>;
}

export interface SqlColumnProfileDto {
    task_id: string;
    success: boolean;
    column: string;
    column_type: string;
    total_records: number;
    non_null_count: number;
    null_count: number;
    approx_distinct: number;
    min_value: PrimitiveValue;
    max_value: PrimitiveValue;
    mean_value: number | null;
    std_deviation: number | null;
}

export interface ChatStreamMetadata {
    sources: string[];
    suggested_followups?: string[];
    source?: string;
    sql?: string;
    chart_base64?: string;
}

// ─── Client ─────────────────────────────────────────────────────────────────

export class ApiResponseError extends Error {
    constructor(message: string, readonly status: number) {
        super(message);
    }
}

function getAuthHeaders(extraHeaders: HeadersInit = {}): Headers {
    const headers = new Headers(extraHeaders);
    const apiKey = import.meta.env.VITE_API_KEY;
    if (apiKey && !headers.has("X-API-Key")) {
        headers.set("X-API-Key", apiKey);
    }
    return headers;
}

async function fetchClient<T>(endpoint: string, options: RequestInit = {}): Promise<T> {
    const cleanEndpoint = endpoint.startsWith("/") ? endpoint : `/${endpoint}`;
    const url = `${API_BASE_URL}${cleanEndpoint}`;
    const headers = getAuthHeaders(options.headers);
    if (!headers.has("Content-Type") && options.body && !(options.body instanceof FormData)) {
        headers.set("Content-Type", "application/json");
    }

    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
    const callerSignal = options.signal;
    const onCallerAbort = () => controller.abort();
    if (callerSignal) {
        if (callerSignal.aborted) {
            controller.abort();
        } else {
            callerSignal.addEventListener("abort", onCallerAbort, { once: true });
        }
    }

    try {
        const response = await fetch(url, { ...options, headers, signal: controller.signal });
        if (!response.ok) {
            let errorMessage = `HTTP Error ${response.status}`;
            try {
                if (response.headers.get("content-type")?.includes("application/json")) {
                    const data = await response.json();
                    const message = data?.detail || data?.error || data?.message;
                    if (typeof message === "string") errorMessage = message;
                } else {
                    const message = await response.text();
                    errorMessage = message && message.length < 200 ? message : response.statusText || errorMessage;
                }
            } catch {
                if (controller.signal.aborted) controller.signal.throwIfAborted();
                errorMessage = response.statusText || errorMessage;
            }
            throw new ApiResponseError(errorMessage, response.status);
        }
        return await response.json();
    } catch (error) {
        if (error instanceof ApiResponseError || error instanceof SyntaxError) throw error;
        if (error instanceof DOMException && error.name === "AbortError") {
            if (callerSignal?.aborted) {
                throw error;
            }
            throw new Error("The request timed out. Please check the service and try again.");
        }
        throw new Error("Unable to reach the analysis service. Please check your connection and try again.");
    } finally {
        window.clearTimeout(timeout);
        if (callerSignal) {
            callerSignal.removeEventListener("abort", onCallerAbort);
        }
    }

}

function datasetForm(files: File[], relationships?: JoinRelationship[]): FormData {
    const form = new FormData();
    files.forEach(file => form.append("files", file));
    if (relationships) form.append("relationships", JSON.stringify(relationships));
    return form;
}

function uploadDatasets<T>(path: string, form: FormData, onProgress: UploadProgress): Promise<T> {
    return new Promise((resolve, reject) => {
        const request = new XMLHttpRequest();
        request.upload.addEventListener("progress", event => {
            onProgress("uploading", event.lengthComputable ? Math.round(100 * event.loaded / event.total) : undefined);
        });
        request.upload.addEventListener("load", () => onProgress("processing"));
        request.addEventListener("load", () => {
            if (request.status >= 200 && request.status < 300 && request.response) {
                resolve(request.response as T);
            } else {
                const detail: unknown = request.response?.detail;
                reject(new Error(typeof detail === "string" ? detail : `Request failed (${request.status}).`));
            }
        });
        request.addEventListener("error", () => reject(new Error("Unable to reach the analysis service.")));
        request.addEventListener("timeout", () => reject(new Error("The dataset request timed out.")));
        request.open("POST", `${API_BASE_URL}${path}`);
        request.responseType = "json";
        request.timeout = 180_000;
        getAuthHeaders().forEach((value, name) => request.setRequestHeader(name, value));
        request.send(form);
    });
}

export const api = {
    /**
     * Upload a file for processing (cleaning, analysis, charts, insights).
     */
    uploadFile: async (file: File): Promise<{ task_id: string; message: string }> => {
        const formData = new FormData();
        formData.append("file", file);

        const response = await fetch(`${API_BASE_URL}/upload`, {
            method: "POST",
            headers: getAuthHeaders(),
            body: formData,
        });

        if (!response.ok) {
            let errorMessage = `Upload failed: ${response.statusText}`;
            const contentType = response.headers.get("content-type");
            if (contentType && contentType.indexOf("application/json") !== -1) {
                try {
                    const data = await response.json();
                    errorMessage = data.detail || errorMessage;
                } catch { }
            } else {
                try {
                    const text = await response.text();
                    if (text && text.length < 200) {
                        errorMessage = text;
                    }
                } catch { }
            }
            throw new Error(errorMessage);
        }
        return response.json();
    },

    getTaskStatus: async (taskId: string, signal?: AbortSignal): Promise<StatusResponse> => {
        const response = await fetchClient<unknown>(`/status/${encodeURIComponent(taskId)}`, { signal });
        const status = parseAuditStatus(response, taskId);
        if (!status) throw new Error("The audit service returned an invalid status update.");
        return status;
    },

    /**
     * Chat with the processed report (RAG).
     */
    chatWithJob: async (
        taskId: string,
        question: string,
        chatHistory?: { role: string; content: string }[]
    ): Promise<{ answer: string; sources: string[]; suggested_followups?: string[] }> => {
        return fetchClient<{ answer: string; sources: string[]; suggested_followups?: string[] }>(`/jobs/${taskId}/chat`, {
            method: "POST",
            body: JSON.stringify({ question, chat_history: chatHistory }),
        });
    },

    /**
     * Stream RAG chat tokens in real-time.
     */
    streamChatWithJob: async (
        taskId: string,
        question: string,
        onToken: (token: string) => void,
        onMetadata: (metadata: ChatStreamMetadata) => void,
        onDone: () => void,
        onError: (err: Error) => void,
        chatHistory?: { role: string; content: string }[]
    ): Promise<void> => {
        try {
            const response = await fetch(`${API_BASE_URL}/jobs/${taskId}/chat/stream`, {
                method: "POST",
                headers: getAuthHeaders({ "Content-Type": "application/json" }),
                body: JSON.stringify({ question, chat_history: chatHistory })
            });

            if (!response.ok || !response.body) {
                throw new Error(`Chat stream failed (${response.status})`);
            }

            const reader = response.body.getReader();
            const decoder = new TextDecoder("utf-8");
            let buffer = "";

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;
                buffer += decoder.decode(value, { stream: true });
                const lines = buffer.split("\n");
                buffer = lines.pop() || "";

                for (const line of lines) {
                    const rawLine = line.trim();
                    if (!rawLine || rawLine.startsWith(":")) continue;
                    const trimmed = rawLine.startsWith("data:") ? rawLine.slice(5).trim() : rawLine;
                    if (!trimmed || trimmed === "[DONE]") continue;
                    try {
                        const parsed = JSON.parse(trimmed);
                        if (parsed.type === "metadata") {
                            onMetadata({
                                sources: parsed.sources || [],
                                suggested_followups: parsed.suggested_followups,
                                source: parsed.source,
                                sql: parsed.sql,
                                chart_base64: parsed.chart_base64,
                            });
                        } else if (parsed.type === "token") {
                            onToken(parsed.token || "");
                        } else if (parsed.type === "done") {
                            onDone();
                            return;
                        } else if (parsed.type === "error") {
                            onError(new Error(parsed.error || "Streaming error"));
                            return;
                        }
                    } catch {
                        console.warn("Failed to parse chat stream chunk:", trimmed);
                    }
                }
            }
            onDone();
        } catch (err) {
            onError(err instanceof Error ? err : new Error(String(err)));
        }
    },

    /**
     * Generate PDF on the server using stored analysis results.
     */
    generatePersistentReport: async (taskId: string): Promise<{ message: string; path: string | null }> => {
        return fetchClient<{ message: string; path: string | null }>(`/jobs/${taskId}/report`, {
            method: "POST",
        });
    },

    /**
     * Check if the PDF report is ready for download.
     */
    getComparisonRows: (taskId: string, signal: AbortSignal) =>
        fetchClient<RowComparisonResponse>(`/jobs/${encodeURIComponent(taskId)}/comparison/rows`, { signal, cache: "no-store" }),

    getReportStatus: async (taskId: string): Promise<ReportStatusResponse> => {
        return fetchClient<ReportStatusResponse>(`/jobs/${taskId}/report/status`);
    },

    /**
     * Download the already generated PDF.
     */
    downloadReportBlob: async (taskId: string): Promise<Blob> => {
        const response = await fetch(`${API_BASE_URL}/jobs/${taskId}/report`, {
            headers: getAuthHeaders(),
        });
        const contentType = (response.headers.get("content-type") || "").toLowerCase();
        if (response.status === 202 || contentType.includes("application/json")) {
            let pendingMsg = "Report is still generating. Try again shortly.";
            try {
                const payload = await response.json();
                pendingMsg = payload.message || payload.detail || pendingMsg;
            } catch {
                // ignore JSON parse failure
            }
            throw new Error(pendingMsg);
        }
        if (!response.ok) throw new Error("Failed to download report");
        return response.blob();
    },

    uploadAuditBatch: (files: File[], onProgress: UploadProgress): Promise<AuditBatch> =>
        uploadDatasets("/upload/batch", datasetForm(files), onProgress),

    getAuditBatch: (batchId: string, signal?: AbortSignal): Promise<AuditBatchStatus> =>
        fetchClient(`/upload/batch/${encodeURIComponent(batchId)}`, { signal }),

    previewJoinedAudit: (files: File[], relationships: JoinRelationship[], onProgress: UploadProgress): Promise<JoinPreview> =>
        uploadDatasets("/upload/join/preview", datasetForm(files, relationships), onProgress),

    startJoinedAudit: (files: File[], relationships: JoinRelationship[], onProgress: UploadProgress): Promise<{ task_id: string; message: string }> =>
        uploadDatasets("/upload/join", datasetForm(files, relationships), onProgress),

    inspectHeaders: (files: File[], signal?: AbortSignal): Promise<{ files: DatasetHeaders[] }> =>
        fetchClient("/upload/inspect-headers", { method: "POST", body: datasetForm(files), signal }),



    /**
     * Download multi-format export (CSV, Parquet, Excel, HTML).
     */
    downloadExportBlob: async (taskId: string, format: ExportFormat): Promise<Blob> => {
        const response = await fetch(`${API_BASE_URL}/jobs/${taskId}/export/${format}`, {
            headers: getAuthHeaders(),
        });
        if (!response.ok) {
            let msg = `Failed to export ${format.toUpperCase()} file`;
            try {
                const data = await response.json();
                msg = data.detail || data.message || msg;
            } catch {
                // ignore parse errors
            }
            throw new Error(msg);
        }
        return response.blob();
    },

    /**
     * Stage 2: Resume analysis with cleaning rules.
     */
    startAnalysis: async (taskId: string, rules: CleaningRulesMap): Promise<{ message: string }> => {
        return fetchClient<{ message: string }>(`/jobs/${taskId}/analyze`, {
            method: "POST",
            body: JSON.stringify({ rules }),
        });
    },

    /**
     * Get issues ledger for a job.
     */
    getIssues: async (taskId: string): Promise<IssueLedgerData> => {
        return fetchClient<IssueLedgerData>(`/jobs/${taskId}/issues`);
    },

    /**
     * Approve a single issue.
     */
    approveIssue: async (taskId: string, issueId: string): Promise<IssueMutationResponse> => {
        return fetchClient<IssueMutationResponse>(`/jobs/${taskId}/issues/${issueId}/approve`, {
            method: "POST",
            body: JSON.stringify({}),
        });
    },

    /**
     * Reject a single issue.
     */
    rejectIssue: async (taskId: string, issueId: string): Promise<IssueMutationResponse> => {
        return fetchClient<IssueMutationResponse>(`/jobs/${taskId}/issues/${issueId}/reject`, {
            method: "POST",
            body: JSON.stringify({}),
        });
    },

    /**
     * Modify the suggested remediation fix_code for an issue.
     */
    modifyIssue: async (
        taskId: string,
        issueId: string,
        fixCode: string,
        note?: string
    ): Promise<IssueMutationResponse> => {
        return fetchClient<IssueMutationResponse>(`/jobs/${taskId}/issues/${issueId}/modify`, {
            method: "POST",
            body: JSON.stringify({ fix_code: fixCode, note }),
        });
    },

    /**
     * Approve all pending issues.
     */
    approveAllIssues: async (taskId: string): Promise<IssueMutationResponse> => {
        return fetchClient<IssueMutationResponse>(`/jobs/${taskId}/issues/approve-all`, {
            method: "POST",
        });
    },

    /**
     * Reject all pending issues.
     */
    rejectAllIssues: async (taskId: string): Promise<IssueMutationResponse> => {
        return fetchClient<IssueMutationResponse>(`/jobs/${taskId}/issues/reject-all`, {
            method: "POST",
        });
    },

    /**
     * Lock the issue ledger.
     */
    lockIssues: async (taskId: string): Promise<IssueMutationResponse> => {
        return fetchClient<IssueMutationResponse>(`/jobs/${taskId}/issues/lock`, {
            method: "POST",
        });
    },

    /**
     * Execute an analytical SQL query against the cleaned dataset using in-process DuckDB.
     */
    querySql: async (
        taskId: string,
        sql: string,
        limit: number = 500,
        options?: { params?: DataRow; signal?: AbortSignal }
    ): Promise<{
        task_id: string;
        sql: string;
        columns: string[];
        column_types?: string[];
        records: DataRow[];
        total_returned: number;
        capped: boolean;
        execution_ms?: number;
    }> => {
        const payload = options?.params ? { sql, limit, params: options.params } : { sql, limit };
        return fetchClient(`/jobs/${taskId}/query-sql`, {
            method: "POST",
            body: JSON.stringify(payload),
            signal: options?.signal,
        });
    },

    /**
     * Execute EXPLAIN (FORMAT JSON) to inspect the DuckDB physical execution plan.
     */
    explainSql: async (
        taskId: string,
        sql: string,
        options?: { params?: DataRow; signal?: AbortSignal }
    ): Promise<{
        task_id: string;
        sql: string;
        plan: SqlExplainNodeDto[];
        raw_plan: string;
    }> => {
        const payload = options?.params ? { sql, params: options.params } : { sql };
        return fetchClient(`/jobs/${taskId}/sql-explain`, {
            method: "POST",
            body: JSON.stringify(payload),
            signal: options?.signal,
        });
    },

    /**
     * Stream full DuckDB SQL query export (CSV or JSON) beyond preview limits.
     */
    downloadSqlExportBlob: async (
        taskId: string,
        sql: string,
        format: "csv" | "json",
        params?: DataRow
    ): Promise<Blob> => {
        const response = await fetch(`${API_BASE_URL}/jobs/${taskId}/query-sql/export`, {
            method: "POST",
            headers: getAuthHeaders({ "Content-Type": "application/json" }),
            body: JSON.stringify(params ? { sql, format, params } : { sql, format }),
        });
        if (!response.ok) {
            let errMsg = `Export failed (${response.status})`;
            try {
                const body = await response.json();
                errMsg = body.detail || errMsg;
            } catch {
                // fallback to status
            }
            throw new Error(errMsg);
        }
        return response.blob();
    },

    /**
     * Compute on-demand DuckDB statistical profile for a single schema column.
     */
    getSqlColumnProfile: async (taskId: string, column: string): Promise<SqlColumnProfileDto> => {
        const query = encodeURIComponent(column);
        return fetchClient(`/jobs/${taskId}/sql-column-profile?column=${query}`);
    },

    /**
     * Introspect DuckDB analytical schema metadata (tables, columns, types, sample values).
     */
    getSqlSchema: async (
        taskId: string
    ): Promise<{
        task_id: string;
        success: boolean;
        engine: string;
        total_tables: number;
        tables: Array<{
            table_name: string;
            row_count: number;
            column_count: number;
            columns: Array<{
                name: string;
                type: string;
                nullable: boolean;
                sample_values: string[];
            }>;
        }>;
    }> => {
        return fetchClient(`/jobs/${taskId}/sql-schema`);
    },

    /**
     * Download the Great Expectations Suite JSON contract for downstream pipelines.
     */
    downloadGxSuite: async (taskId: string, filename: string): Promise<void> => {
        const url = `${API_BASE_URL}/jobs/${taskId}/export-gx`;
        const response = await fetch(url, {
            headers: getAuthHeaders(),
        });
        if (!response.ok) {
            throw new Error(`Failed to export Great Expectations suite: ${response.statusText}`);
        }
        const blob = await response.blob();
        const downloadUrl = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = downloadUrl;
        a.download = `${filename.replace(/\.[^/.]+$/, "")}_expectation_suite.json`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(downloadUrl);
    },

    /**
     * Save a verified analytical SQL query as a Golden KPI query.
     */
    saveGoldenQuery: async (
        taskId: string,
        question: string,
        sqlQuery: string,
        description?: string
    ): Promise<{
        id: string;
        task_id: string;
        question: string;
        sql_query: string;
        description: string;
        created_at: string;
    }> => {
        return fetchClient(`/jobs/${taskId}/golden-queries`, {
            method: "POST",
            body: JSON.stringify({ question, sql_query: sqlQuery, description }),
        });
    },

    /**
     * Get all verified Golden KPI queries for a dataset.
     */
    getGoldenQueries: async (taskId: string): Promise<GoldenQueryItem[]> => {
        return fetchClient(`/jobs/${taskId}/golden-queries`);
    },

    /**
     * Update a verified Golden KPI query's title, SQL, or description.
     */
    updateGoldenQuery: async (
        taskId: string,
        queryId: string,
        updates: { question?: string; sql_query?: string; description?: string }
    ): Promise<GoldenQueryItem> => {
        return fetchClient(`/jobs/${taskId}/golden-queries/${queryId}`, {
            method: "PATCH",
            body: JSON.stringify(updates),
        });
    },

    /**
     * Delete a verified Golden KPI query.
     */
    deleteGoldenQuery: async (
        taskId: string,
        queryId: string
    ): Promise<{ status: string; deleted: boolean; query_id: string }> => {
        return fetchClient(`/jobs/${taskId}/golden-queries/${queryId}`, {
            method: "DELETE",
        });
    },

    /**
     * Execute Python/Polars analysis code in the secure AST-sandboxed runtime.
     */
    executeSandboxedPython: async (
        taskId: string,
        code: string,
        timeoutSeconds: number = 10
    ): Promise<{
        success: boolean;
        output: string;
        chart_base64?: string | null;
        execution_time_ms: number;
        error?: string | null;
    }> => {
        return fetchClient(`/jobs/${taskId}/sandbox-exec`, {
            method: "POST",
            body: JSON.stringify({ code, timeout_seconds: timeoutSeconds }),
        });
    },

    /**
     * Request an ephemeral, single-use stream ticket for EventSource / WebSocket (VULN-02).
     * Prevents long-lived API keys from being exposed in GET URLs.
     */
    getStreamTicket: async (): Promise<string | null> => {
        try {
            const res = await fetchClient<{ ticket: string }>("/auth/stream-ticket", {
                method: "POST",
            });
            return res?.ticket || null;
        } catch {
            return null;
        }
    },

    /**
     * Get the SSE Stream URL for real-time status updates via EventSource.
     */
    getStatusStreamUrl: (taskId: string, ticket?: string): string => {
        if (ticket) {
            return `${API_BASE_URL}/status/${taskId}/stream?ticket=${encodeURIComponent(ticket)}`;
        }
        const apiKey = import.meta.env.VITE_API_KEY;
        const query = apiKey ? `?api_key=${encodeURIComponent(apiKey)}` : "";
        return `${API_BASE_URL}/status/${taskId}/stream${query}`;
    },

    /**
     * Subscribe to real-time task status updates using browser-native EventSource (SSE).
     * Automatically handles 'progress', 'waiting', 'complete', and 'error' events.
     * Uses short-lived single-use tickets to prevent API key exposure in URLs.
     * Returns an unsubscribe function to close the stream.
     */
    subscribeTaskStatus: (
        taskId: string,
        callbacks: {
            onProgress?: (data: StatusResponse) => void;
            onWaitingForUser?: (data: StatusResponse) => void;
            onComplete?: (data: StatusResponse) => void;
            onError?: (error: unknown) => void;
        }
    ): (() => void) => {
        let eventSource: EventSource | null = null;
        let isClosed = false;

        const setupSSE = (url: string) => {
            if (isClosed) return;
            eventSource = new EventSource(url);

            const readStatus = (event: MessageEvent): StatusResponse | null => {
                try {
                    return parseAuditStatus(JSON.parse(event.data), taskId, true);
                } catch {
                    return null;
                }
            };
            const handleData = (event: MessageEvent, callback?: (data: StatusResponse) => void) => {
                if (isClosed) return;
                const status = readStatus(event);
                if (status) callback?.(status);
            };

            // SAFETY: EventSource event handler callback parameter for custom events delivers a MessageEvent
            eventSource.addEventListener("progress", (e) => handleData(e as MessageEvent, callbacks.onProgress));
            // SAFETY: EventSource event handler callback parameter for custom events delivers a MessageEvent
            eventSource.addEventListener("waiting", (e) => handleData(e as MessageEvent, callbacks.onWaitingForUser));
            eventSource.addEventListener("complete", (e) => {
                // SAFETY: EventSource event handler callback parameter for custom events delivers a MessageEvent
                handleData(e as MessageEvent, callbacks.onComplete);
                if (eventSource) eventSource.close();
            });
            eventSource.addEventListener("error", (e) => {
                // SAFETY: EventSource error event may encapsulate an underlying server-sent MessageEvent
                const msgEvent = e as MessageEvent;
                if (isClosed) return;
                const status = msgEvent.data ? readStatus(msgEvent) : null;
                if (status?.status === "FAILED") {
                    callbacks.onComplete?.(status);
                } else {
                    callbacks.onError?.(e);
                }
            });

            eventSource.onmessage = (e) => handleData(e, callbacks.onProgress);
        };

        // Prefer stream ticket if API key is present, fallback gracefully to standard URL
        if (import.meta.env.VITE_API_KEY) {
            api.getStreamTicket().then((ticket) => {
                if (!isClosed) {
                    setupSSE(api.getStatusStreamUrl(taskId, ticket || undefined));
                }
            }).catch(() => {
                if (!isClosed) {
                    setupSSE(api.getStatusStreamUrl(taskId));
                }
            });
        } else {
            setupSSE(api.getStatusStreamUrl(taskId));
        }

        return () => {
            isClosed = true;
            if (eventSource) {
                eventSource.close();
                eventSource = null;
            }
        };
    },

    /**
     * Get the WebSocket URL for real-time status updates.
     */
    getWebSocketUrl: (taskId: string): string => {
        const isSecure = API_BASE_URL.startsWith("https:") || ("window" in globalThis && window.location.protocol === "https:");
        const protocol = isSecure ? "wss:" : "ws:";
        const hostAndPath = API_BASE_URL.replace(/^https?:\/\//, "").replace(/\/+$/, "");
        return `${protocol}//${hostAndPath}/ws/status/${encodeURIComponent(taskId)}`;
    },

    /**
     * Subscribe to real-time task status updates using WebSocket.
     * Encapsulates WebSocket connection lifecycle and authentication.
     * Returns an unsubscribe function to close the socket and detach handlers.
     */
    subscribeWebSocketStatus: (
        taskId: string,
        callbacks: {
            onOpen?: () => void;
            onMessage?: (data: StatusResponse) => void;
            onError?: (error: Event) => void;
            onClose?: () => void;
        }
    ): (() => void) => {
        let ws: WebSocket | null = null;
        let isClosed = false;

        try {
            const url = api.getWebSocketUrl(taskId);
            ws = new WebSocket(url);

            ws.onopen = () => {
                if (isClosed) {
                    try { ws?.close(); } catch { /* ignore */ }
                    return;
                }
                const apiKey = import.meta.env.VITE_API_KEY;
                if (apiKey) {
                    try {
                        ws?.send(JSON.stringify({ type: "auth", api_key: apiKey }));
                    } catch { /* ignore */ }
                }
                callbacks.onOpen?.();
            };

            ws.onmessage = (event) => {
                if (isClosed) return;
                try {
                    const data = JSON.parse(event.data);
                    if (data.type === "ping") {
                        if (ws?.readyState === WebSocket.OPEN) {
                            ws.send(JSON.stringify({ type: "pong", timestamp: Date.now() }));
                        }
                        return;
                    }
                    const status = parseAuditStatus(data, taskId);
                    if (status) callbacks.onMessage?.(status);
                } catch (e) {
                    console.error("Failed to parse WebSocket message:", e);
                }
            };

            ws.onerror = (e) => {
                if (isClosed) return;
                callbacks.onError?.(e);
            };

            ws.onclose = () => {
                if (isClosed) return;
                callbacks.onClose?.();
            };
        } catch (e) {
            console.warn("WebSocket init error:", e);
        }

        return () => {
            isClosed = true;
            if (ws) {
                ws.onopen = null;
                ws.onmessage = null;
                ws.onerror = null;
                ws.onclose = null;
                try {
                    if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
                        ws.close();
                    }
                } catch { /* ignore */ }
                ws = null;
            }
        };
    },

    // ─── Snowflake Data Warehouse Ingestion ─────────────────────────────────

    connectSnowflake: (params: SnowflakeConnectParams): Promise<SnowflakeConnectResponse> => {
        return fetchClient<SnowflakeConnectResponse>("/snowflake/connect", {
            method: "POST",
            body: JSON.stringify(params),
        });
    },

    listSnowflakeDatabases: (sessionId: string): Promise<{ databases: SnowflakeDatabase[] }> => {
        return fetchClient<{ databases: SnowflakeDatabase[] }>("/snowflake/databases", {
            headers: { "X-Snowflake-Session-Id": sessionId },
        });
    },

    listSnowflakeSchemas: (sessionId: string, databaseName: string): Promise<{ schemas: SnowflakeSchema[] }> => {
        return fetchClient<{ schemas: SnowflakeSchema[] }>(`/snowflake/schemas?database_name=${encodeURIComponent(databaseName)}`, {
            headers: { "X-Snowflake-Session-Id": sessionId },
        });
    },

    listSnowflakeObjects: (sessionId: string, databaseName: string, schemaName: string): Promise<{ objects: SnowflakeObject[] }> => {
        return fetchClient<{ objects: SnowflakeObject[] }>(`/snowflake/objects?database_name=${encodeURIComponent(databaseName)}&schema_name=${encodeURIComponent(schemaName)}`, {
            headers: { "X-Snowflake-Session-Id": sessionId },
        });
    },

    describeSnowflakeTable: (sessionId: string, selection: SnowflakeSelection) => {
        return fetchClient<{ columns: string[] }>("/snowflake/columns", {
            method: "POST",
            body: JSON.stringify({ session_id: sessionId, selection }),
        });
    },

    listSnowflakeProfiles: () => fetchClient<{ profiles: SnowflakeProfile[] }>("/snowflake/profiles"),

    saveSnowflakeProfile: (profile: SnowflakeProfile) =>
        fetchClient<SnowflakeProfile>("/snowflake/profiles", {
            method: "PUT",
            body: JSON.stringify(profile),
        }),

    deleteSnowflakeProfile: (name: string) =>
        fetchClient<{ name: string }>(`/snowflake/profiles?name=${encodeURIComponent(name)}`, { method: "DELETE" }),

    previewSnowflakeQuery: (sessionId: string, input: string | SnowflakeSelection, limit = 50): Promise<SnowflakePreviewResponse> => {
        return fetchClient<SnowflakePreviewResponse>("/snowflake/preview", {
            method: "POST",
            body: JSON.stringify({
                session_id: sessionId, limit,
                ...(typeof input === "string" ? { query: input } : { selection: input }),
            }),
        });
    },

    importSnowflakeQuery: (sessionId: string, input: string | SnowflakeSelection, datasetName?: string, byteLimit?: number): Promise<SnowflakeImportResponse> => {
        return fetchClient<SnowflakeImportResponse>("/snowflake/import", {
            method: "POST",
            body: JSON.stringify({
                session_id: sessionId,
                ...(typeof input === "string" ? { query: input } : { selection: input }),
                dataset_name: datasetName,
                byte_limit: byteLimit,
            }),
        });
    },

    getSnowflakeImport: (taskId: string, sessionId: string, signal?: AbortSignal) =>
        fetchClient<{ task_id: string; status: string; query_id: string | null }>(`/snowflake/imports/${encodeURIComponent(taskId)}`, {
            headers: { "X-Snowflake-Session-Id": sessionId },
            signal,
        }),

    cancelSnowflakeQuery: (taskId: string, sessionId: string): Promise<{ task_id: string; status: string; message: string }> => {
        return fetchClient<{ task_id: string; status: string; message: string }>(`/snowflake/cancel/${encodeURIComponent(taskId)}`, {
            method: "POST",
            headers: { "X-Snowflake-Session-Id": sessionId },
        });
    },

    disconnectSnowflake: (sessionId: string): Promise<{ session_id: string; message: string }> => {
        return fetchClient<{ session_id: string; message: string }>("/snowflake/disconnect", {
            method: "POST",
            headers: { "X-Snowflake-Session-Id": sessionId },
        });
    },

    deleteSnowflakeExtract: (taskId: string): Promise<{ task_id: string; status: string; deleted_files: number; message: string }> => {
        return fetchClient<{ task_id: string; status: string; deleted_files: number; message: string }>(`/snowflake/delete-extract/${encodeURIComponent(taskId)}`, {
            method: "POST",
        });
    },

    /**
     * Lists recent audited datasets for interactive Superset Explore analytics.
     */
    listRecentDatasets: (limit = 10): Promise<{
        datasets: RecentDatasetItem[];
    }> => {
        return fetchClient(`/analytics/datasets?limit=${limit}`);
    },

    /**
     * Fetches sampled multi-dimensional HiPlot parallel-coordinates data for an audited task.
     */
    getHiPlotData: (
        taskId: string,
        maxRows: number = 2000,
        columns?: string[]
    ): Promise<{
        total_rows: number;
        sampled_rows: number;
        is_sampled?: boolean;
        dimensions: Array<{
            name: string;
            display_name: string;
            type: string;
            is_numeric: boolean;
            min?: number;
            max?: number;
            mean?: number;
            p5?: number;
            p95?: number;
            categories?: string[];
        }>;
        datapoints: DataRow[];
    }> => {
        const params = new URLSearchParams({ max_rows: String(maxRows) });
        if (columns && columns.length > 0) {
            params.set("columns", columns.join(","));
        }
        return fetchClient(`/analytics/explore/${encodeURIComponent(taskId)}/hiplot?${params.toString()}`);
    },

    /**
     * Checks the live health and status of the Apache Superset companion service.
     */
    getAnalyticsStatus: (): Promise<{
        enabled: boolean;
        status: string;
        superset_url: string;
        message: string;
        status_code?: number;
        instructions?: string;
    }> => {
        return fetchClient("/analytics/status");
    },

    /**
     * Synchronizes an audited dataset directly into Superset PostgreSQL database.
     */
    syncDatasetToSuperset: (taskId: string): Promise<{
        status: string;
        task_id: string;
        table_name?: string;
        rows_synced?: number;
        columns?: string[];
        db_synced: boolean;
        api_registered: boolean;
        dataset_id?: number;
        dashboard_id?: string;
        message: string;
    }> => {
        return fetchClient(`/analytics/sync/${encodeURIComponent(taskId)}`, {
            method: "POST",
        });
    },

    /**
     * Retrieves a scoped Guest Token for embedding a Superset dashboard in the browser.
     */
    getSupersetGuestToken: (dashboardId?: string, taskId?: string): Promise<{
        status: string;
        dashboard_id: string;
        task_id?: string;
        superset_url: string;
        guest_token?: string;
        message: string;
        instructions?: string;
    }> => {
        return fetchClient("/analytics/guest-token", {
            method: "POST",
            body: JSON.stringify({ dashboard_id: dashboardId, task_id: taskId }),
        });
    },

    /**
     * Lists certified and configured Superset dashboards available for embedding.
     */
    listAvailableDashboards: (): Promise<{
        dashboards: Array<{
            id: string;
            title: string;
            description: string;
            certified: boolean;
        }>;
    }> => {
        return fetchClient("/analytics/dashboards");
    },

    /**
     * Introspects dataset columns and data types for Apache Superset Explore studio.
     */
    getSupersetSchema: (taskId: string): Promise<{
        task_id: string;
        total_rows: number;
        total_columns: number;
        columns: Array<{
            name: string;
            type: number;
            type_name: string;
            is_numeric: boolean;
            is_temporal: boolean;
            is_identifier?: boolean;
            null_count: number;
            unique_values: number;
            sample_values?: string[];
        }>;
        numeric_columns: string[];
        quantitative_columns?: string[];
        identifier_columns?: string[];
        categorical_columns: string[];
        temporal_columns: string[];
        time_grains?: string[];
        color_palettes: string[];
        recommendations?: Array<{
            id: string;
            title: string;
            description: string;
            chart_type: string;
            dimension: string;
            secondary_dimension?: string;
            metric?: string;
            aggregate?: string;
            secondary_metric?: string;
            secondary_aggregate?: string;
            time_grain?: string;
            row_limit?: number;
            badge?: string;
        }>;
        default_query_result?: any;
    }> => {
        return fetchClient(`/analytics/explore/${encodeURIComponent(taskId)}/schema`);
    },

    /**
     * Executes Superset Explore analytical aggregation query and retrieves ECharts options payload.
     */
    querySupersetExplore: (query: {
        task_id: string;
        chart_type: string;
        dimension: string;
        secondary_dimension?: string;
        bar_mode?: string;
        metric?: string;
        aggregate: string;
        secondary_metric?: string;
        secondary_aggregate?: string;
        y_axis_scale?: string;
        time_grain?: string;
        filters?: Array<{
            column: string;
            operator: string;
            value?: PrimitiveValue | null;
        }>;
        row_limit: number;
        sort_order: string;
        color_palette: string;
    }, signal?: AbortSignal): Promise<{
        task_id: string;
        chart_type: string;
        dimension: string;
        secondary_dimension?: string;
        bar_mode?: string;
        metric?: string;
        aggregate: string;
        secondary_metric?: string;
        secondary_aggregate?: string;
        y_axis_scale?: string;
        time_grain?: string;
        filters?: Array<{
            column: string;
            operator: string;
            value?: PrimitiveValue | null;
        }>;
        metric_label: string;
        row_limit: number;
        kpis: {
            metric_label: string;
            dimension_label: string;
            total_rows: number;
            sum: number | null;
            mean: number | null;
            max: number | null;
            min: number | null;
            unique_categories: number;
        };
        smart_insights?: Array<{
            id: string;
            type: string;
            title: string;
            badge?: string;
            severity: "info" | "positive" | "warning";
            description: string;
        }>;
        secondary_metric_label?: string;
        records: Array<Record<string, PrimitiveValue | null>>;
        total_groups: number;
        echarts_option: import("echarts").EChartsCoreOption;
    }> => {
        return fetchClient("/analytics/explore/query", {
            method: "POST",
            body: JSON.stringify(query),
            signal,
        });
    },
};
