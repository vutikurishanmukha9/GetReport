import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiResponseError } from "@/services/api";
import type { JobTaskResult, StatusResponse, TaskStatus } from "@/types/audit-status";

type Connection = "connecting" | "live" | "polling" | "reconnecting" | "disconnected";

interface TaskProgress {
  status: TaskStatus | "CONNECTING" | "DISCONNECTED";
  progress: number;
  message: string;
  result: JobTaskResult | null;
  error: string | null;
  connection: Connection;
}

const idleProgress: TaskProgress = {
  status: "DISCONNECTED",
  progress: 0,
  message: "",
  result: null,
  error: null,
  connection: "disconnected",
};

const firstFrameTimeout = 8_000;
const streamIdleTimeout = 25_000;
const pollInterval = 2_500;

function trackTask(
  taskId: string,
  onProgress: (progress: TaskProgress) => void,
  onStatus: (status: StatusResponse) => void,
) {
  let state: TaskProgress = { ...idleProgress, status: "CONNECTING", connection: "connecting" };
  let active = true;
  let polling = false;
  let pollFailures = 0;
  let socketRetries = 0;
  let streamVersion = 0;
  let streamChannel = 0;
  let pollRequest: AbortController | undefined;
  let pollTimer: number | undefined;
  let streamTimer: number | undefined;
  let reconnectTimer: number | undefined;
  let closeStream: (() => void) | undefined;

  function update(next: Partial<TaskProgress>) {
    state = { ...state, ...next };
    onProgress(state);
  }

  function stop() {
    if (!active) return;
    active = false;
    window.clearTimeout(pollTimer);
    window.clearTimeout(streamTimer);
    window.clearTimeout(reconnectTimer);
    pollRequest?.abort();
    closeStream?.();
  }

  function acceptStatus(data: StatusResponse) {
    if (!active || data.task_id !== taskId) return;

    const finished = data.status === "COMPLETED" || data.status === "FAILED";
    const resetProgress = state.status === "CONNECTING" ||
      (state.status === "WAITING_FOR_USER" && data.status === "PROCESSING");
    update({
      status: data.status,
      progress: resetProgress ? data.progress : Math.max(state.progress, data.progress),
      message: data.message,
      result: data.result === undefined ? state.result : data.result,
      error: data.error ?? null,
      connection: finished ? "disconnected" : state.connection,
    });
    if (finished) stop();
    onStatus(data);
  }

  async function poll() {
    if (!active || pollRequest) return;
    const controller = new AbortController();
    pollRequest = controller;
    const versionAtRequest = streamVersion;
    let delay = state.status === "WAITING_FOR_USER" ? 5_000 : pollInterval;
    try {
      const data = await api.getTaskStatus(taskId, controller.signal);
      if (!active || versionAtRequest !== streamVersion || data.task_id !== taskId) return;

      pollFailures = 0;
      if (polling && state.connection !== "live") update({ connection: "polling" });
      acceptStatus(data);
    } catch (error) {
      if (!active || versionAtRequest !== streamVersion) return;

      if (error instanceof ApiResponseError && [401, 403, 404, 410].includes(error.status)) {
        acceptStatus({
          task_id: taskId,
          status: "FAILED",
          progress: state.progress,
          message: "Audit session unavailable.",
          error: "This audit session is unavailable. Start a new audit to continue.",
        });
        return;
      }

      pollFailures += 1;
      delay = error instanceof ApiResponseError && error.status === 429
        ? 8_000
        : Math.min(10_000, pollInterval + pollFailures * 1_500);
      if (polling && state.connection !== "live") update({ connection: "reconnecting" });
    } finally {
      pollRequest = undefined;
      if (active && polling) {
        pollTimer = window.setTimeout(() => void poll(), delay);
      }
    }
  }

  function onStreamStatus(data: StatusResponse, channel: number) {
    if (!active || channel !== streamChannel || data.task_id !== taskId) return;

    streamVersion += 1;
    socketRetries = 0;
    pollFailures = 0;
    update({ connection: "live" });
    window.clearTimeout(streamTimer);
    streamTimer = window.setTimeout(() => {
      if (!active) return;
      if (polling) update({ connection: pollFailures ? "reconnecting" : "polling" });
      else startFallback();
    }, streamIdleTimeout);
    acceptStatus(data);
  }

  function openSocket() {
    if (!active || !("WebSocket" in globalThis)) return;
    const channel = ++streamChannel;
    closeStream = api.subscribeWebSocketStatus(taskId, {
      onMessage: data => onStreamStatus(data, channel),
      onClose: () => {
        if (!active || channel !== streamChannel) return;
        window.clearTimeout(streamTimer);
        if (state.connection === "live") update({ connection: "polling" });
        const delay = Math.min(30_000, 1_000 * 1.5 ** socketRetries);
        socketRetries += 1;
        reconnectTimer = window.setTimeout(openSocket, delay);
      },
    });
  }

  function startFallback() {
    if (!active || polling) return;
    polling = true;
    streamChannel += 1;
    window.clearTimeout(streamTimer);
    closeStream?.();
    update({ connection: "reconnecting" });
    void poll();
    openSocket();
  }

  onProgress(state);
  void poll();
  if ("EventSource" in globalThis) {
    const channel = ++streamChannel;
    const receive = (data: StatusResponse) => onStreamStatus(data, channel);
    try {
      streamTimer = window.setTimeout(startFallback, firstFrameTimeout);
      closeStream = api.subscribeTaskStatus(taskId, {
        onProgress: receive,
        onWaitingForUser: receive,
        onComplete: receive,
        onError: startFallback,
      });
    } catch {
      startFallback();
    }
  } else {
    startFallback();
  }

  return stop;
}

export function useTaskStatus(activeTaskId?: string, options?: { onStatusUpdate?: (data: StatusResponse) => void }) {
  const [state, setState] = useState(idleProgress);
  const onStatusUpdate = options?.onStatusUpdate;
  const onStatusRef = useRef(onStatusUpdate);
  const stopTracking = useRef<(() => void) | undefined>();

  useEffect(() => {
    onStatusRef.current = onStatusUpdate;
  }, [onStatusUpdate]);

  const stop = useCallback(() => {
    stopTracking.current?.();
    stopTracking.current = undefined;
  }, []);

  const connect = useCallback((taskId: string) => {
    stop();
    stopTracking.current = trackTask(taskId, setState, data => onStatusRef.current?.(data));
  }, [stop]);

  const disconnect = useCallback(() => {
    stop();
    setState(idleProgress);
  }, [stop]);

  useEffect(() => {
    if (activeTaskId) connect(activeTaskId);
    else disconnect();
    return stop;
  }, [activeTaskId, connect, disconnect, stop]);

  return { ...state, isConnected: state.connection === "live", connect, disconnect };
}
