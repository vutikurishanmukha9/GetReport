import { Suspense } from "react";
import { act, cleanup, fireEvent, render, renderHook, screen } from "@testing-library/react";
import { MemoryRouter, Link, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ScrollToTop } from "@/components/ScrollToTop";
import { useTaskStatus } from "@/hooks/useTaskStatus";
import { lazyWithRetry, tryReloadStalePage } from "@/lib/lazyWithRetry";
import { api, ApiResponseError } from "@/services/api";
import { parseAuditStatus, type StatusResponse } from "@/types/audit-status";

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(done => { resolve = done; });
  return { promise, resolve };
}

function packet(taskId: string, status: StatusResponse["status"] = "PROCESSING"): StatusResponse {
  return { task_id: taskId, status, progress: 15, message: taskId };
}

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("audit tracking recovery", () => {
  beforeEach(() => { vi.stubGlobal("EventSource", vi.fn()); });

  it("cancels old requests and ignores old stream callbacks after switching audits", async () => {
    const old = deferred<StatusResponse>();
    const getStatus = vi.spyOn(api, "getTaskStatus")
      .mockReturnValueOnce(old.promise)
      .mockResolvedValueOnce(packet("audit-b"));
    const close = vi.fn();
    const stream = vi.spyOn(api, "subscribeTaskStatus").mockReturnValue(close);
    const onStatusUpdate = vi.fn();
    const { result, rerender } = renderHook(({ id }) => useTaskStatus(id, { onStatusUpdate }), {
      initialProps: { id: "audit-a" },
    });
    const oldSignal = getStatus.mock.calls[0][1];
    await act(async () => { rerender({ id: "audit-b" }); });
    expect(oldSignal.aborted).toBe(true);
    expect(close).toHaveBeenCalledTimes(1);

    await act(async () => {
      old.resolve(packet("audit-a", "COMPLETED"));
      stream.mock.calls[0][1].onComplete?.(packet("audit-a", "COMPLETED"));
    });
    expect(onStatusUpdate).toHaveBeenCalledTimes(1);
    expect(result.current).toMatchObject({ message: "audit-b", status: "PROCESSING", progress: 15 });
  });

  it("starts single-flight fallback polling when the status stream sends no first frame", async () => {
    vi.useFakeTimers();
    const delayed = deferred<StatusResponse>();
    const close = vi.fn();
    const getStatus = vi.spyOn(api, "getTaskStatus")
      .mockResolvedValueOnce(packet("audit"))
      .mockReturnValueOnce(delayed.promise)
      .mockResolvedValueOnce({ ...packet("audit", "COMPLETED"), progress: 100 });
    vi.spyOn(api, "subscribeTaskStatus").mockReturnValue(close);
    const socket = vi.spyOn(api, "subscribeWebSocketStatus").mockReturnValue(vi.fn());
    const { result } = renderHook(() => useTaskStatus("audit"));

    await act(async () => { await vi.advanceTimersByTimeAsync(20_000); });
    expect(close).toHaveBeenCalledOnce();
    expect(socket).toHaveBeenCalledOnce();
    expect(getStatus).toHaveBeenCalledTimes(2);
    expect(result.current.connection).toBe("reconnecting");

    await act(async () => { delayed.resolve({ ...packet("audit"), progress: 55 }); });
    expect(result.current).toMatchObject({ progress: 55, connection: "polling" });
    await act(async () => { await vi.advanceTimersByTimeAsync(30_000); });
    expect(result.current).toMatchObject({ progress: 100, status: "COMPLETED" });
    expect(getStatus).toHaveBeenCalledTimes(3);
  });

  it("keeps a newer stream update when an older HTTP response settles", async () => {
    const initial = deferred<StatusResponse>();
    vi.spyOn(api, "getTaskStatus").mockReturnValue(initial.promise);
    const stream = vi.spyOn(api, "subscribeTaskStatus").mockReturnValue(vi.fn());
    const { result } = renderHook(() => useTaskStatus("audit"));
    act(() => {
      stream.mock.calls[0][1].onProgress?.({ ...packet("audit"), progress: 60, message: "Analyzing" });
    });
    await act(async () => { initial.resolve({ ...packet("audit", "PENDING"), message: "Queued" }); });
    expect(result.current).toMatchObject({ status: "PROCESSING", progress: 60, message: "Analyzing" });
  });

  it("reports an expired audit instead of retrying forever", async () => {
    vi.useFakeTimers();
    const getStatus = vi.spyOn(api, "getTaskStatus").mockRejectedValue(new ApiResponseError("Task not found", 404));
    vi.spyOn(api, "subscribeTaskStatus").mockReturnValue(vi.fn());
    const { result } = renderHook(() => useTaskStatus("expired"));
    await act(async () => { await vi.advanceTimersByTimeAsync(60_000); });
    expect(result.current.status).toBe("FAILED");
    expect(result.current.error).toMatch(/audit session is unavailable/i);
    expect(getStatus).toHaveBeenCalledOnce();
  });

  it("normalizes backend statuses and rejects malformed or mismatched packets", () => {
    expect(parseAuditStatus({ ...packet("audit"), status: "waiting_for_user" }, "audit"))
      .toMatchObject({ status: "WAITING_FOR_USER" });
    expect(parseAuditStatus({ ...packet("audit"), progress: "15" }, "audit")).toBeNull();
    expect(parseAuditStatus(packet("old"), "audit", true)).toBeNull();
    expect(parseAuditStatus({ ...packet("audit"), task_id: undefined }, "audit", true))
      .toMatchObject({ task_id: "audit" });
  });
});

it("loads a route with blocked storage and avoids an unguarded automatic reload", async () => {
  vi.stubGlobal("sessionStorage", { getItem: () => { throw new DOMException("Blocked", "SecurityError"); } });
  const Page = lazyWithRetry(async () => ({ default: () => <h1>Dataset page</h1> }));
  render(<Suspense fallback="Loading"><Page /></Suspense>);
  expect(await screen.findByRole("heading", { name: "Dataset page" })).toBeInTheDocument();
  expect(tryReloadStalePage()).toBe(false);
});

it("moves keyboard focus to the new main content after route navigation", async () => {
  vi.spyOn(window, "scrollTo").mockImplementation(() => {});
  render(
    <MemoryRouter>
      <ScrollToTop />
      <Routes>
        <Route path="/" element={<main id="main-content"><Link to="/workspace">Open workspace</Link></main>} />
        <Route path="/workspace" element={<main id="main-content"><h1>Start an audit</h1></main>} />
      </Routes>
    </MemoryRouter>,
  );
  fireEvent.click(screen.getByRole("link", { name: "Open workspace" }));
  expect(await screen.findByRole("main")).toHaveFocus();
});
