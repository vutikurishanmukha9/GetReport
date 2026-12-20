"""
Status Routes — Task status polling and WebSocket real-time updates.
"""
from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect, Request, Depends, Query
from pydantic import BaseModel
from typing import Dict, Any, Optional
import logging
import asyncio
import json
import os
import time
import weakref

from app.core.limiter import limiter, STATUS_LIMIT
from app.core.config import settings
from app.core.auth import verify_api_key, verify_ws_api_key, validate_task_id, check_task_ownership, get_authenticated_owner_id
from app.services.task_manager import title_task_manager, TaskStatus

logger = logging.getLogger(__name__)
router = APIRouter()

# WebSocket connection tracking (VULN-06: DoS prevention)
_active_ws_connections = 0
MAX_WS_CONNECTIONS = 100
_async_redis_clients: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, Any]" = weakref.WeakKeyDictionary()
_async_redis_last_fail: float = 0.0
_ASYNC_REDIS_RETRY_COOLDOWN: float = 30.0


async def _get_shared_async_redis():
    """Return a shared async Redis client scoped cleanly per running event loop."""
    global _async_redis_last_fail
    redis_url = (getattr(settings, "REDIS_URL", "") or "").strip()
    if not redis_url:
        return None
    if (os.environ.get("RENDER") or os.environ.get("PORT")) and ("localhost" in redis_url or "127.0.0.1" in redis_url):
        return None
    loop = asyncio.get_running_loop()
    client = _async_redis_clients.get(loop)
    if client is not None:
        return client
    now = time.monotonic()
    if _async_redis_last_fail > 0 and (now - _async_redis_last_fail) < _ASYNC_REDIS_RETRY_COOLDOWN:
        return None
    try:
        import redis.asyncio as aioredis
        client = aioredis.from_url(
            redis_url,
            decode_responses=True,
            socket_connect_timeout=1.5,
            socket_timeout=2.0,
            max_connections=20,
        )
        await client.ping()
        _async_redis_clients[loop] = client
        return client
    except Exception as e:
        _async_redis_last_fail = now
        logger.warning(f"Redis PubSub unavailable ({e}). Falling back to async DB polling.")
        return None

class StatusResponse(BaseModel):
    task_id: str
    status: str
    progress: int
    message: str
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    report_download_url: Optional[str] = None

@router.get("/status/{task_id}", response_model=StatusResponse)
@limiter.limit(STATUS_LIMIT)
async def get_task_status(
    request: Request, task_id: str,
    _auth: None = Depends(verify_api_key),
):
    """
    Check the progress of a processing task.
    """
    validate_task_id(task_id)
    job = await title_task_manager.get_job_async(task_id)
    if not job:
        raise HTTPException(status_code=404, detail="Task not found")

    caller_owner_id = get_authenticated_owner_id(request)
    check_task_ownership(job.owner_id, caller_owner_id)

    result_data = None
    if job.status in (TaskStatus.COMPLETED, TaskStatus.WAITING_FOR_USER) and job.result:
        result_data = job.result

    has_report = bool(job.report_path or (isinstance(job.result, dict) and job.result.get("report_file_ref")))
    return StatusResponse(
        task_id=task_id,
        status=job.status,
        progress=job.progress or 0,
        message=job.message or "",
        result=result_data,
        error=job.error,
        report_download_url=f"/api/jobs/{task_id}/report" if has_report else None
    )


# ─── SSE Real-Time Progress Stream ──────────────────────────────────────────

@router.get("/status/{task_id}/stream")
async def stream_task_status(
    request: Request, task_id: str,
    _auth: None = Depends(verify_api_key),
):
    """
    Server-Sent Events (SSE) endpoint: streams task progress updates in real-time
    until the task completes or fails. Uses the browser-native EventSource API.

    Events emitted:
      - event: progress   → {"progress": 42, "message": "Computing correlations...", "status": "processing"}
      - event: complete   → {"progress": 100, "message": "Done", "result": {...}}
      - event: error      → {"message": "Pipeline failed: ..."}
    """
    from fastapi.responses import StreamingResponse

    validate_task_id(task_id)

    # Verify task exists without loading large result blobs on connect
    job_meta = await title_task_manager.get_job_status_async(task_id)
    if not job_meta:
        raise HTTPException(status_code=404, detail="Task not found")

    caller_owner_id = get_authenticated_owner_id(request)
    check_task_ownership(job_meta["owner_id"], caller_owner_id)

    async def _event_generator():
        """Yield SSE-formatted events until task reaches a terminal state."""
        last_progress = -1
        last_message = ""
        last_status = ""
        last_heartbeat = time.monotonic()

        try:
            while True:
                current_state = await title_task_manager.get_job_status_async(task_id)
                if not current_state:
                    yield f"event: error\ndata: {json.dumps({'message': 'Task not found'})}\n\n"
                    return

                cur_status = current_state["status"]
                cur_progress = current_state["progress"] or 0
                cur_message = current_state["message"] or ""

                # Only emit when state actually changes (or first iteration)
                state_changed = (
                    cur_status != last_status
                    or cur_progress != last_progress
                    or cur_message != last_message
                )

                if state_changed:
                    last_status = cur_status
                    last_progress = cur_progress
                    last_message = cur_message
                    last_heartbeat = time.monotonic()

                    if cur_status == TaskStatus.FAILED:
                        payload = {
                            "progress": cur_progress,
                            "message": cur_message,
                            "status": cur_status.value if hasattr(cur_status, "value") else str(cur_status),
                            "error": current_state["error"],
                        }
                        yield f"event: error\ndata: {json.dumps(payload)}\n\n"
                        return

                    if cur_status == TaskStatus.COMPLETED:
                        full_job = await title_task_manager.get_job_async(task_id)
                        full_result = full_job.result if full_job else None
                        has_report = bool(
                            (full_job and full_job.report_path)
                            or current_state["report_path"]
                            or (isinstance(full_result, dict) and full_result.get("report_file_ref"))
                        )
                        payload = {
                            "progress": 100,
                            "message": cur_message,
                            "status": cur_status.value if hasattr(cur_status, "value") else str(cur_status),
                            "result": full_result,
                            "report_download_url": (
                                f"/api/jobs/{task_id}/report"
                                if has_report
                                else None
                            ),
                        }
                        yield f"event: complete\ndata: {json.dumps(payload)}\n\n"
                        return

                    if cur_status == TaskStatus.WAITING_FOR_USER:
                        full_job = await title_task_manager.get_job_async(task_id)
                        payload = {
                            "progress": cur_progress,
                            "message": cur_message,
                            "status": cur_status.value if hasattr(cur_status, "value") else str(cur_status),
                            "result": full_job.result if full_job else None,
                        }
                        yield f"event: waiting\ndata: {json.dumps(payload)}\n\n"
                        # Don't return — keep stream open for when user resumes
                    else:
                        payload = {
                            "progress": cur_progress,
                            "message": cur_message,
                            "status": cur_status.value if hasattr(cur_status, "value") else str(cur_status),
                        }
                        yield f"event: progress\ndata: {json.dumps(payload)}\n\n"
                elif (time.monotonic() - last_heartbeat) >= 15.0:
                    last_heartbeat = time.monotonic()
                    yield ": keepalive\n\n"

                await asyncio.sleep(1.0)
        except (asyncio.CancelledError, GeneratorExit):
            logger.info("SSE client disconnected for task %s", task_id)
            return

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Prevents Nginx/reverse proxy buffering
        },
    )


@router.websocket("/ws/status/{task_id}")
async def websocket_status(websocket: WebSocket, task_id: str):
    """
    Enterprise-grade WebSocket status stream with Redis PubSub / DB polling,
    immediate initial hydration, and 15s ping/pong heartbeats to prevent proxy timeouts.
    """
    # Enforce global connection limit before reading auth payloads
    global _active_ws_connections
    if _active_ws_connections >= MAX_WS_CONNECTIONS:
        await websocket.close(code=4002, reason="Too many connections")
        return

    # §6: Protocol-level authentication — accept key via first message, not URL query
    await websocket.accept()
    
    caller_user_id = get_authenticated_owner_id(websocket)
    is_auth_enforced = bool(
        settings.API_KEY
        or settings.REQUIRE_AUTH
        or getattr(settings, "ENVIRONMENT", "").lower() == "production"
    )
    if is_auth_enforced:
        try:
            # Wait up to 5s for the auth message
            auth_msg = await asyncio.wait_for(websocket.receive_text(), timeout=5.0)
            auth_data = json.loads(auth_msg)
            if auth_data.get("type") != "auth" or not verify_ws_api_key(auth_data.get("api_key"), auth_data.get("ticket")):
                await websocket.send_json({"type": "error", "message": "Unauthorized"})
                await websocket.close(code=4001, reason="Unauthorized")
                return
        except (asyncio.TimeoutError, json.JSONDecodeError, Exception):
            await websocket.send_json({"type": "error", "message": "Auth timeout or invalid format"})
            await websocket.close(code=4001, reason="Unauthorized")
            return

    # Validate task_id format
    try:
        validate_task_id(task_id)
    except HTTPException:
        await websocket.send_json({"type": "error", "message": "Invalid task ID"})
        await websocket.close(code=4000, reason="Invalid task ID")
        return

    # Verify task exists and verify tenant ownership
    job = await title_task_manager.get_job_async(task_id)
    if job:
        try:
            check_task_ownership(job.owner_id, caller_user_id)
        except HTTPException:
            await websocket.send_json({"type": "error", "message": "Access denied: Unauthorized tenant access."})
            await websocket.close(code=4003, reason="Forbidden")
            return

    _active_ws_connections += 1
    logger.info(f"WebSocket connected for task {task_id} (active: {_active_ws_connections})")
    
    # Background task to drain incoming client frames (pings, pongs, close)
    async def _drain_client_frames():
        try:
            while True:
                msg = await websocket.receive_text()
                try:
                    payload = json.loads(msg)
                    if payload.get("type") == "ping":
                        await websocket.send_json({"type": "pong", "timestamp": time.time()})
                except Exception:
                    pass
        except Exception:
            pass  # Socket closed or disconnected

    drain_task = asyncio.create_task(_drain_client_frames())

    try:
        # 1. Immediate Initial Hydration (0ms latency for client)
        if job:
            initial_payload = {
                "type": "initial_state",
                "task_id": task_id,
                "status": job.status,
                "progress": job.progress or 0,
                "message": job.message or "",
                "result": job.result if job.status in [TaskStatus.COMPLETED, TaskStatus.WAITING_FOR_USER] else None,
                "error": job.error,
            }
            await websocket.send_json(initial_payload)
            if job.status in [TaskStatus.COMPLETED, TaskStatus.FAILED]:
                return

        # 2. Try shared Redis PubSub pool first
        use_redis = False
        async_redis = await _get_shared_async_redis()
        pubsub = None
        if async_redis is not None:
            try:
                pubsub = async_redis.pubsub()
                use_redis = True
            except Exception as e:
                logger.warning(f"Redis PubSub init error ({e}). Falling back to async DB polling.")
                pubsub = None

        last_heartbeat = time.time()
        heartbeat_interval = 15.0  # seconds

        if use_redis and pubsub and async_redis:
            channel = f"task:{task_id}"
            await pubsub.subscribe(channel)

            # Reconcile state right after subscribe so updates during connect-to-subscribe aren't missed
            post_sub_state = await title_task_manager.get_job_status_async(task_id)
            if post_sub_state and post_sub_state["status"] in [TaskStatus.COMPLETED, TaskStatus.FAILED]:
                if post_sub_state["status"] == TaskStatus.COMPLETED:
                    full_job = await title_task_manager.get_job_async(task_id)
                    await websocket.send_json({
                        "type": "status_update",
                        "task_id": task_id,
                        "status": post_sub_state["status"],
                        "progress": 100,
                        "message": post_sub_state["message"],
                        "result": full_job.result if full_job else None,
                    })
                else:
                    await websocket.send_json({
                        "type": "status_update",
                        "task_id": task_id,
                        "status": post_sub_state["status"],
                        "progress": post_sub_state["progress"],
                        "message": post_sub_state["message"],
                        "error": post_sub_state["error"],
                    })
                try:
                    await pubsub.unsubscribe(channel)
                    await pubsub.close()
                except Exception:
                    pass
                return

            try:
                while True:
                    message = await pubsub.get_message(ignore_subscribe_messages=True, timeout=0.5)
                    if message and message.get('type') == 'message':
                        try:
                            data = json.loads(message['data'])
                            data['type'] = 'status_update'
                            await websocket.send_json(data)
                            last_heartbeat = time.time()
                            
                            if data.get('status') in [TaskStatus.COMPLETED, TaskStatus.FAILED]:
                                break
                        except Exception as json_e:
                            logger.error(f"Error parsing pubsub message: {json_e}")

                    # Heartbeat to keep Render/Cloudflare connection alive
                    now = time.time()
                    if now - last_heartbeat >= heartbeat_interval:
                        await websocket.send_json({"type": "ping", "timestamp": now})
                        last_heartbeat = now
                    
                    await asyncio.sleep(0.1)

            except (WebSocketDisconnect, RuntimeError, asyncio.CancelledError):
                logger.info(f"WebSocket disconnected for task {task_id}")
            except Exception as loop_e:
                logger.error(f"Redis subscribe loop error: {loop_e}")
            finally:
                try:
                    await pubsub.unsubscribe(channel)
                    await pubsub.close()
                except Exception:
                    pass
        else:
            # Fallback: Lightweight Async DB Polling with 15s Heartbeat (fetch full blob only when needed)
            logger.info(f"WebSocket using async DB polling fallback for task {task_id}")
            last_status = None
            last_progress = -1
            last_msg = ""

            try:
                while True:
                    job_state = await title_task_manager.get_job_status_async(task_id)
                    now = time.time()

                    if job_state:
                        cur_status = job_state["status"]
                        cur_progress = job_state["progress"] or 0
                        cur_msg = job_state["message"] or ""

                        # Send update if state changed OR if 15s heartbeat elapsed
                        state_changed = (cur_status != last_status) or (cur_progress != last_progress) or (cur_msg != last_msg)
                        heartbeat_due = (now - last_heartbeat) >= heartbeat_interval

                        if state_changed or heartbeat_due:
                            payload = {
                                "type": "status_update" if state_changed else "ping",
                                "task_id": task_id,
                                "status": cur_status,
                                "progress": cur_progress,
                                "message": cur_msg,
                                "timestamp": now,
                            }
                            if state_changed and cur_status in [TaskStatus.COMPLETED, TaskStatus.WAITING_FOR_USER]:
                                full_job = await title_task_manager.get_job_async(task_id)
                                if full_job and full_job.result:
                                    payload["result"] = full_job.result
                            if job_state["error"]:
                                payload["error"] = job_state["error"]

                            await websocket.send_json(payload)
                            last_status = cur_status
                            last_progress = cur_progress
                            last_msg = cur_msg
                            last_heartbeat = now

                        if cur_status in [TaskStatus.COMPLETED, TaskStatus.FAILED]:
                            break

                    await asyncio.sleep(1.0)

            except (WebSocketDisconnect, RuntimeError, asyncio.CancelledError):
                logger.info(f"WebSocket disconnected for task {task_id}")

    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        try:
            await websocket.close()
        except Exception:
            pass
    finally:
        drain_task.cancel()
        _active_ws_connections -= 1
        logger.info(f"WebSocket closed for task {task_id} (active: {_active_ws_connections})")


# ─── Render Healthcheck Probe ────────────────────────────────────────────────

@router.get("/healthz")
async def health_check():
    """
    Render Uptime Probe & Health Endpoint.
    Monitors process memory, database pool connection, and system status.
    """
    ram_mb = 0.0
    try:
        import psutil
        process = psutil.Process(os.getpid())
        ram_mb = round(process.memory_info().rss / (1024 * 1024), 2)
    except (ImportError, ModuleNotFoundError, Exception):
        ram_mb = 0.0
        
    from app.db import get_async_db_connection
    
    db_healthy = True
    try:
        async with get_async_db_connection() as db:
            await db.execute("SELECT 1")
    except Exception as db_err:
        logger.error(f"Healthcheck DB probe error: {db_err}")
        db_healthy = False

    return {
        "status": "healthy" if db_healthy else "degraded",
        "uptime": "ok",
        "db_connected": db_healthy,
        "process_ram_mb": ram_mb,
        "active_ws_connections": _active_ws_connections
    }


