"""
Unified Lean Task Dispatcher for GetReport.
Implements dual-mode background task execution:
  1. ARQ Mode (Production with Redis): Dispatches async tasks to an ARQ worker pool (~25MB RAM).
  2. In-Memory Mode (Local Dev without Redis): Dispatches coroutines directly into asyncio event loop
     with zero external software, zero socket timeouts, and zero overhead.
"""
import asyncio
import inspect
import logging
import os
import threading
import time
import weakref
from typing import Any, Callable, Dict, Optional, Set
from urllib.parse import urlsplit, urlunsplit

from app.core.config import settings

logger = logging.getLogger(__name__)

# Registry of task functions: name -> callable
_TASK_REGISTRY: Dict[str, Callable] = {}
_arq_pool: Optional[Any] = None
_redis_available: Optional[bool] = None
_redis_last_checked: float = 0.0
_REDIS_RETRY_INTERVAL_SECONDS: float = 60.0
_REDIS_HEALTHY_TTL_SECONDS: float = 30.0
_BACKGROUND_TASKS: Set[asyncio.Task] = set()
_pool_locks: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]" = weakref.WeakKeyDictionary()
_in_memory_semaphores: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = weakref.WeakKeyDictionary()
MAX_CONCURRENT_IN_MEMORY_TASKS: int = max(
    1,
    int(os.environ.get("MAX_CONCURRENT_IN_MEMORY_TASKS", getattr(settings, "MAX_CONCURRENT_IN_MEMORY_TASKS", 2))),
)
IN_MEMORY_TASK_TIMEOUT_SECONDS: float = float(
    os.environ.get("IN_MEMORY_TASK_TIMEOUT_SECONDS", getattr(settings, "IN_MEMORY_TASK_TIMEOUT_SECONDS", 1800.0))
)


def _mask_redis_url(redis_url: str) -> str:
    """Redact credentials from a Redis DSN before logging."""
    try:
        parsed = urlsplit(redis_url)
        if parsed.password or parsed.username:
            host_port = parsed.hostname or ""
            if parsed.port:
                host_port = f"{host_port}:{parsed.port}"
            masked_netloc = f"***@{host_port}" if host_port else "***"
            return urlunsplit((parsed.scheme, masked_netloc, parsed.path, parsed.query, parsed.fragment))
    except Exception:
        pass
    return redis_url


def _get_pool_lock() -> asyncio.Lock:
    """Return an asyncio.Lock bound to the active running event loop."""
    loop = asyncio.get_running_loop()
    lock = _pool_locks.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _pool_locks[loop] = lock
    return lock


def _get_in_memory_semaphore() -> asyncio.Semaphore:
    """Return a concurrency-limiting semaphore bound to the active running event loop."""
    loop = asyncio.get_running_loop()
    sem = _in_memory_semaphores.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(MAX_CONCURRENT_IN_MEMORY_TASKS)
        _in_memory_semaphores[loop] = sem
    return sem


def register_task(name: str):
    """Decorator to register a task callable by string name."""
    def decorator(func: Callable):
        _TASK_REGISTRY[name] = func
        return func
    return decorator


def check_redis_available(force_refresh: bool = False) -> bool:
    """
    Check if Redis is reachable with a fast timeout.
    Result is cached with a 60-second retry interval if unavailable,
    allowing self-healing if Redis experiences a transient startup delay.
    """
    global _redis_available, _redis_last_checked
    now = time.monotonic()
    if not force_refresh and _redis_available is True:
        if _redis_last_checked == 0.0 or (now - _redis_last_checked < _REDIS_HEALTHY_TTL_SECONDS):
            return True
    if not force_refresh and _redis_available is False and (now - _redis_last_checked < _REDIS_RETRY_INTERVAL_SECONDS):
        return False

    redis_url = (settings.REDIS_URL or "").strip()
    if not redis_url:
        _redis_available = False
        _redis_last_checked = now
        logger.info("Task Dispatcher: No REDIS_URL configured. Using in-memory native asyncio task runner.")
        return False

    # In cloud environments (Render, Railway, etc.), avoid attempting connection to localhost
    if (os.environ.get("RENDER") or os.environ.get("PORT")) and ("localhost" in redis_url or "127.0.0.1" in redis_url):
        _redis_available = False
        _redis_last_checked = now
        logger.info("Task Dispatcher: Localhost Redis specified in cloud environment. Falling back to in-memory runner.")
        return False

    try:
        import redis
        client = redis.from_url(redis_url, socket_connect_timeout=2.0, socket_timeout=2.0)
        client.ping()
        _redis_available = True
        _redis_last_checked = now
        logger.info("Task Dispatcher: Redis connection verified at %s (ARQ Mode active).", _mask_redis_url(redis_url))
    except Exception as e:
        _redis_available = False
        _redis_last_checked = now
        logger.info("Task Dispatcher: Redis not reachable (%s). Falling back to in-memory native asyncio task runner (retry in %ss).", e, int(_REDIS_RETRY_INTERVAL_SECONDS))

    return _redis_available


async def _get_arq_pool():
    """Lazily initialize ARQ connection pool when Redis is available."""
    global _arq_pool, _redis_available, _redis_last_checked
    if _arq_pool is not None:
        return _arq_pool

    lock = _get_pool_lock()
    async with lock:
        if _arq_pool is not None:
            return _arq_pool

        try:
            from arq import create_pool
            from arq.connections import RedisSettings
            r_settings = RedisSettings.from_dsn(settings.REDIS_URL)
            r_settings.conn_timeout = 3
            r_settings.conn_retries = 2
            r_settings.conn_retry_delay = 1
            _arq_pool = await create_pool(r_settings)
            logger.info("Task Dispatcher: ARQ worker connection pool created.")
            return _arq_pool
        except Exception as e:
            _redis_available = False
            _redis_last_checked = time.monotonic()
            logger.warning("Task Dispatcher: Failed to create ARQ pool (%s). Using in-memory runner.", e)
            return None


async def close_arq_pool() -> None:
    """Close the shared ARQ Redis pool cleanly on application shutdown."""
    global _arq_pool
    pool = _arq_pool
    _arq_pool = None
    if pool is not None:
        try:
            close_fn = getattr(pool, "aclose", None) or getattr(pool, "close", None)
            if close_fn is not None:
                res = close_fn()
                if inspect.isawaitable(res):
                    await asyncio.wait_for(res, timeout=3.0)
        except Exception as e:
            logger.debug("Task Dispatcher: Error closing ARQ pool: %s", e)


def _ensure_registry_loaded():
    """Ensure all default tasks are loaded into _TASK_REGISTRY."""
    if not _TASK_REGISTRY:
        try:
            import app.tasks_arq  # noqa: F401
        except ImportError as e:
            logger.debug("Could not import app.tasks_arq: %s", e)


def _call_handler(handler: Callable, *args: Any, **kwargs: Any):
    """Inspect handler signature to pass ctx if expected by ARQ task definitions."""
    import inspect
    sig = inspect.signature(handler)
    params = list(sig.parameters.keys())
    if params and params[0] in ("ctx", "context"):
        ctx = {"job_id": "in-memory", "redis": None}
        return handler(ctx, *args, **kwargs)
    return handler(*args, **kwargs)


async def dispatch_task(task_name: str, *args: Any, **kwargs: Any) -> str:
    """
    Dispatch a background task asynchronously.
    Routes to ARQ Redis worker if Redis is reachable; otherwise executes
    concurrently in the local event loop via asyncio.create_task.
    """
    global _redis_available, _redis_last_checked, _arq_pool
    redis_online = await asyncio.to_thread(check_redis_available)

    if redis_online:
        pool = await _get_arq_pool()
        if pool:
            try:
                job = await pool.enqueue_job(task_name, *args, **kwargs)
                job_id = job.job_id if job else "queued"
                logger.info("Dispatched task '%s' to ARQ worker (job_id=%s)", task_name, job_id)
                return job_id
            except Exception as arq_err:
                _redis_available = False
                _redis_last_checked = time.monotonic()
                redis_online = False
                stale_pool = _arq_pool
                _arq_pool = None
                if stale_pool is not None:
                    try:
                        close_fn = getattr(stale_pool, "aclose", None) or getattr(stale_pool, "close", None)
                        if close_fn is not None:
                            res = close_fn()
                            if inspect.isawaitable(res):
                                await asyncio.wait_for(res, timeout=1.0)
                    except Exception:
                        pass
                logger.warning("ARQ enqueue failed (%s). Falling back if permitted.", arq_err)
        else:
            redis_online = False

    # Production Guard: If durable queue is required (explicitly or in production/Render), do not silently drop to in-memory dispatch
    is_durable_required = bool(
        getattr(settings, "REQUIRE_DURABLE_JOBS", False)
        or (getattr(settings, "ENVIRONMENT", "").lower() == "production")
        or (os.environ.get("RENDER") and settings.REDIS_URL)
    )
    if is_durable_required and not redis_online:
        logger.critical("PRODUCTION QUEUE ERROR: Redis is unreachable but durable job dispatch is required.")
        from fastapi import HTTPException
        raise HTTPException(
            status_code=503,
            detail="Background queue service unavailable. Durable job execution is required in production.",
        )

    # In-memory execution fallback (Local Dev & zero-Redis environments)
    _ensure_registry_loaded()
    handler = _TASK_REGISTRY.get(task_name)
    if not handler:
        raise ValueError(f"Task '{task_name}' is not registered in the task dispatcher.")

    semaphore = _get_in_memory_semaphore()

    def _extract_task_id() -> Optional[str]:
        try:
            sig = inspect.signature(handler)
            params = list(sig.parameters.keys())
            call_args = ({"job_id": "in-memory", "redis": None}, *args) if params and params[0] in ("ctx", "context") else args
            bound = sig.bind_partial(*call_args, **kwargs)
            tid = bound.arguments.get("task_id")
            return tid if isinstance(tid, str) and tid else None
        except Exception:
            tid = kwargs.get("task_id")
            return tid if isinstance(tid, str) and tid else None

    async def _runner():
        try:
            async with semaphore:
                sig = inspect.signature(handler)
                params = list(sig.parameters.keys())
                ctx = {"job_id": "in-memory", "redis": None} if params and params[0] in ("ctx", "context") else None

                async def _exec():
                    if asyncio.iscoroutinefunction(handler):
                        if ctx is not None:
                            await handler(ctx, *args, **kwargs)
                        else:
                            await handler(*args, **kwargs)
                    else:
                        if ctx is not None:
                            await asyncio.to_thread(handler, ctx, *args, **kwargs)
                        else:
                            await asyncio.to_thread(handler, *args, **kwargs)

                if IN_MEMORY_TASK_TIMEOUT_SECONDS > 0:
                    await asyncio.wait_for(_exec(), timeout=IN_MEMORY_TASK_TIMEOUT_SECONDS)
                else:
                    await _exec()
        except asyncio.TimeoutError:
            logger.error("In-memory task '%s' timed out after %ss.", task_name, IN_MEMORY_TASK_TIMEOUT_SECONDS)
            tid = _extract_task_id()
            if tid:
                try:
                    from app.services.task_manager import fail_job_async
                    await fail_job_async(tid, f"Task '{task_name}' exceeded execution time limit.")
                except Exception as fail_err:
                    logger.debug("Could not mark timed-out task '%s' failed: %s", tid, fail_err)
        except Exception as err:
            logger.error("In-memory task '%s' failed: %s", task_name, err, exc_info=True)
            tid = _extract_task_id()
            if tid:
                try:
                    from app.services.task_manager import fail_job_async, get_job_status_async
                    job_state = await get_job_status_async(tid)
                    if job_state and job_state.get("status") in ("pending", "processing"):
                        await fail_job_async(tid, str(err))
                except Exception as fail_err:
                    logger.debug("Could not mark failed task '%s': %s", tid, fail_err)

    try:
        loop = asyncio.get_running_loop()
        task = loop.create_task(_runner())
        _BACKGROUND_TASKS.add(task)
        task.add_done_callback(_BACKGROUND_TASKS.discard)
        logger.info("Dispatched task '%s' to native in-memory asyncio task runner.", task_name)
        return "in-memory"
    except RuntimeError:
        # If called from a sync context where no loop is running
        return dispatch_task_sync(task_name, *args, **kwargs)


def dispatch_task_sync(task_name: str, *args: Any, **kwargs: Any) -> str:
    """
    Synchronous entry point for dispatching tasks from sync route handlers or legacy code.
    Safely schedules into the running event loop or a dedicated background thread.
    """
    try:
        loop = asyncio.get_running_loop()
        if loop.is_running():
            loop.create_task(dispatch_task(task_name, *args, **kwargs))
            return "in-memory"
    except RuntimeError:
        pass

    # Production Guard: If durable queue is required, do not silently drop to daemon thread
    is_durable_required = bool(
        getattr(settings, "REQUIRE_DURABLE_JOBS", False)
        or (getattr(settings, "ENVIRONMENT", "").lower() == "production")
        or (os.environ.get("RENDER") and settings.REDIS_URL)
    )
    if is_durable_required and not check_redis_available():
        logger.critical("PRODUCTION QUEUE ERROR: Redis is unreachable but durable job dispatch is required.")
        raise RuntimeError("Background queue service unavailable. Durable job execution is required in production.")

    # No running event loop in current thread: dispatch via worker thread
    _ensure_registry_loaded()
    handler = _TASK_REGISTRY.get(task_name)
    if not handler:
        raise ValueError(f"Task '{task_name}' is not registered in the task dispatcher.")

    def _thread_worker():
        try:
            import inspect
            sig = inspect.signature(handler)
            params = list(sig.parameters.keys())
            ctx = {"job_id": "in-memory", "redis": None} if params and params[0] in ("ctx", "context") else None

            if asyncio.iscoroutinefunction(handler):
                if ctx is not None:
                    asyncio.run(handler(ctx, *args, **kwargs))
                else:
                    asyncio.run(handler(*args, **kwargs))
            else:
                if ctx is not None:
                    handler(ctx, *args, **kwargs)
                else:
                    handler(*args, **kwargs)
        except Exception as err:
            logger.error("Background thread task '%s' failed: %s", task_name, err, exc_info=True)

    thread = threading.Thread(target=_thread_worker, daemon=True)
    thread.start()
    logger.info("Dispatched task '%s' via daemon thread.", task_name)
    return "threaded"

