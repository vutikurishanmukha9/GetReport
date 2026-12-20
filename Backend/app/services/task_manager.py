import asyncio
import uuid
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
from fastapi import HTTPException
from enum import Enum
from urllib.parse import urlsplit, urlunsplit
from app.db import get_db_connection, get_async_db_connection, init_db
from app.core.config import settings
from app.services.storage import get_storage_provider
try:
    import redis
except ImportError:
    redis = None

logger = logging.getLogger(__name__)
storage = get_storage_provider()

# Redis Client for PubSub (Status Updates) with masked logs and cooldown retry
redis_client = None
_redis_last_attempt: float = 0.0
_REDIS_RETRY_COOLDOWN: float = 30.0


def _mask_redis_url(redis_url: str) -> str:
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


def _get_redis_client():
    global redis_client, _redis_last_attempt
    if redis_client is not None:
        return redis_client
    if not redis:
        return None
    redis_url = (getattr(settings, "REDIS_URL", "") or "").strip()
    if not redis_url:
        return None
    if (os.environ.get("RENDER") or os.environ.get("PORT")) and ("localhost" in redis_url or "127.0.0.1" in redis_url):
        return None
    now = time.monotonic()
    if _redis_last_attempt > 0 and (now - _redis_last_attempt) < _REDIS_RETRY_COOLDOWN:
        return None
    _redis_last_attempt = now
    try:
        client = redis.from_url(redis_url, decode_responses=True, socket_connect_timeout=1.5, socket_timeout=2.0)
        client.ping()
        redis_client = client
        logger.info("Connected to Redis for Pub/Sub at %s", _mask_redis_url(redis_url))
    except Exception as e:
        logger.warning("Redis not available (%s). WebSockets will fallback to polling.", e)
        redis_client = None
    return redis_client


if redis:
    _get_redis_client()
else:
    logger.warning("Redis module not found. Install 'redis' for real-time updates.")

from datetime import date, datetime

class CustomJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (datetime, date)):
            return obj.isoformat()
        return super().default(obj)

def publish_update(task_id: str, data: Dict[str, Any]):
    """Publish update to Redis channel"""
    global redis_client
    client = redis_client if redis_client is not None else _get_redis_client()
    if client:
        try:
            channel = f"task:{task_id}"
            client.publish(channel, json.dumps(data, cls=CustomJSONEncoder))
        except Exception as e:
            logger.error(f"Redis publish failed: {e}")
            redis_client = None

class TaskStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    WAITING_FOR_USER = "waiting_for_user"
    COMPLETED = "completed"
    FAILED = "failed"

@dataclass
class Job:
    id: str
    status: TaskStatus
    message: str
    progress: int = 0
    filename: Optional[str] = None
    batch_id: Optional[str] = None
    file_hash: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    report_path: Optional[str] = None
    report_status: str = "not_started"
    result_path: Optional[str] = None
    version: int = 0  # For Optimistic Locking
    owner_id: Optional[str] = None

import io

# ─── Storage-Based Result Management ─────────────────────────────────────────

def _save_result_to_storage(task_id: str, result: Dict[str, Any]) -> str:
    """Save result JSON to storage (Local or S3). Returns reference."""
    json_bytes = json.dumps(result, indent=2, default=str).encode("utf-8")
    file_obj = io.BytesIO(json_bytes)
    filename = f"{task_id}_result.json"
    file_ref = storage.save_upload(file_obj, filename)
    logger.info(f"Result saved to storage: {file_ref}")
    return file_ref

def _load_result_from_storage(file_ref: str) -> Optional[Dict[str, Any]]:
    """Load result JSON from storage reference."""
    if not file_ref: return None
    try:
        local_path = storage.get_absolute_path(file_ref)
        if os.path.exists(local_path):
            with open(local_path, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception as e:
        logger.error(f"Failed to read result from storage {file_ref}: {e}")
    return None

class JobWriteConflict(HTTPException):
    def __init__(self):
        super().__init__(409, "The audit changed. Reload it before applying this update.")


class JobCommitUncertain(RuntimeError):
    """The database could not confirm which result is current."""


def _discard_result(ref):
    if ref:
        try:
            if not storage.delete(ref):
                logger.warning("Result cleanup incomplete for %s", ref)
        except Exception:
            logger.warning("Result cleanup failed for %s", ref, exc_info=True)


def _write_job(task_id, fields, result=None, *, expected_version=None, source_job=None):
    """Swap immutable result blobs in one database transaction; fields are internal constants."""
    staged = _save_result_to_storage(task_id, result) if result is not None else None
    fields = dict(fields)
    if staged:
        fields["result_path"] = staged
    committing = False
    old_ref = None
    try:
        with get_db_connection() as conn:
            if not settings.DATABASE_URL:
                conn.execute("BEGIN IMMEDIATE")
            query = "SELECT result_path, version FROM jobs WHERE task_id = ?"
            if settings.DATABASE_URL:
                query += " FOR UPDATE"
            row = conn.execute(query, (task_id,)).fetchone()
            if row is None:
                raise HTTPException(404, "Job not found")
            old_ref = row["result_path"]
            if expected_version is not None and row["version"] != expected_version:
                raise JobWriteConflict()
            # Long-running workers update progress themselves. Compare their input
            # result reference so progress-only changes do not invalidate their work.
            if source_job is not None and old_ref != source_job.result_path:
                raise JobWriteConflict()
            assignments = ", ".join(f"{name} = ?" for name in fields)
            cursor = conn.execute(
                f"UPDATE jobs SET {assignments}, updated_at = CURRENT_TIMESTAMP, version = version + 1 "
                "WHERE task_id = ? AND version = ?",
                (*fields.values(), task_id, row["version"]),
            )
            if cursor.rowcount != 1:
                raise JobWriteConflict()
            committing = True
            conn.commit()
    except Exception as err:
        if not committing:
            _discard_result(staged)
            raise
        # A dropped commit acknowledgement may follow a successful commit.
        # Only a fresh read of the unique staged reference proves success.
        try:
            with get_db_connection() as conn:
                row = conn.execute("SELECT result_path FROM jobs WHERE task_id = ?", (task_id,)).fetchone()
        except Exception:
            row = None
        if not staged or row is None or row["result_path"] != staged:
            logger.error("Unconfirmed job commit for %s; retaining result artifacts", task_id)
            raise JobCommitUncertain(f"Unconfirmed job commit for {task_id}") from err
    if staged and old_ref != staged:
        _discard_result(old_ref)


class TaskManager:
    """
    Manages job states using Database persistence.
    Supports both Sync (Celery) and Async (FastAPI) contexts.
    """

    # ─── ASYNC METHODS (For FastAPI) ─────────────────────────────────────────

    async def create_job_async(
        self,
        filename: str,
        batch_id: Optional[str] = None,
        file_hash: Optional[str] = None,
        owner_id: Optional[str] = None
    ) -> str:
        task_id = str(uuid.uuid4())
        initial_status = TaskStatus.PENDING.value
        initial_message = "Job created"
        
        # Schema: task_id, status, filename, message, progress, batch_id, file_hash, version, owner_id
        if owner_id:
            query = "INSERT INTO jobs (task_id, status, filename, message, progress, batch_id, file_hash, version, owner_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
            args = (task_id, initial_status, filename, initial_message, 0, batch_id, file_hash, 1, owner_id)
        else:
            query = "INSERT INTO jobs (task_id, status, filename, message, progress, batch_id, file_hash, version) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
            args = (task_id, initial_status, filename, initial_message, 0, batch_id, file_hash, 1)

        try:
            async with get_async_db_connection() as conn:
                await conn.execute(query, args)
                await conn.commit()
        except Exception as e:
            msg = str(e).lower()
            # Check for "relation 'jobs' does not exist" (Postgres) or "no such table: jobs" (SQLite)
            if "relation" in msg and "does not exist" in msg or "no such table" in msg:
                logger.warning(f"Jobs table missing ({msg}). Attempting self-healing init_db()...")
                try:
                    # Run sync init_db in threadpool to avoid blocking
                    from app.db import init_db
                    from fastapi.concurrency import run_in_threadpool
                    await run_in_threadpool(init_db)
                    
                    # Retry Insert
                    async with get_async_db_connection() as conn:
                        await conn.execute(query, args)
                        await conn.commit()
                    logger.info("Self-healing successful. Job created.")
                except Exception as retry_err:
                    logger.error(f"Self-healing failed: {retry_err}")
                    raise e
            else:
                raise e
            
        logger.info(f"Job {task_id} created in DB (Async).")
        return task_id

    async def get_job_status_async(self, task_id: str) -> Optional[Dict[str, Any]]:
        """Lightweight metadata fetch without loading large result JSON blobs from storage."""
        async with get_async_db_connection() as conn:
            cursor = await conn.execute(
                "SELECT task_id, status, message, progress, error, report_path, report_status, result_path, version, owner_id "
                "FROM jobs WHERE task_id = ?",
                (task_id,),
            )
            row = await cursor.fetchone()

        if not row:
            return None

        keys = set(row.keys()) if hasattr(row, "keys") else set()
        return {
            "task_id": row["task_id"],
            "status": TaskStatus(row["status"]),
            "message": row["message"] or "",
            "progress": row["progress"] or 0,
            "error": row["error"],
            "report_path": row["report_path"],
            "report_status": row["report_status"] if "report_status" in keys and row["report_status"] else "not_started",
            "result_path": row["result_path"],
            "version": row["version"] if "version" in keys else 0,
            "owner_id": row["owner_id"] if "owner_id" in keys else None,
        }

    async def get_job_async(self, task_id: str) -> Optional[Job]:
        async with get_async_db_connection() as conn:
            # We assume wrapper returns dict-like or row-like object
            cursor = await conn.execute("SELECT * FROM jobs WHERE task_id = ?", (task_id,))
            row = await cursor.fetchone()
            
        if not row:
            return None

        # Load result from storage off the event loop
        result_data = None
        result_ref = row["result_path"]
        if result_ref:
            result_data = await asyncio.to_thread(_load_result_from_storage, result_ref)
        
        keys = set(row.keys()) if hasattr(row, "keys") else set()
        owner_id = row["owner_id"] if "owner_id" in keys else None

        return Job(
            id=row["task_id"],
            status=TaskStatus(row["status"]),
            message=row["message"],
            progress=row["progress"],
            filename=row["filename"],
            batch_id=row["batch_id"] if "batch_id" in keys else None,
            file_hash=row["file_hash"] if "file_hash" in keys else None,
            result=result_data,
            error=row["error"],
            report_path=row["report_path"],
            report_status=row["report_status"] if "report_status" in keys and row["report_status"] else "not_started",
            result_path=result_ref,
            version=row["version"],
            owner_id=owner_id
        )

    async def update_status_async(
        self,
        task_id: str,
        status: TaskStatus,
        result: Optional[Dict[str, Any]] = None,
        expected_version: Optional[int] = None,
    ):
        await asyncio.to_thread(self.update_status, task_id, status, result, expected_version)

    async def update_result_async(self, task_id: str, result: Dict[str, Any], expected_version: Optional[int] = None):
        await asyncio.to_thread(_write_job, task_id, {}, result, expected_version=expected_version)
        await asyncio.to_thread(publish_update, task_id, {
            "task_id": task_id, "type": "ledger_update", "result": result
        })

    async def fail_job_async(self, task_id: str, error_msg: str):
        async with get_async_db_connection() as conn:
            await conn.execute(
                """
                UPDATE jobs
                SET status = ?,
                    message = 'Failed',
                    error = ?,
                    updated_at = CURRENT_TIMESTAMP,
                    version = version + 1
                WHERE task_id = ?
                """,
                (TaskStatus.FAILED, error_msg, task_id),
            )
            await conn.commit()
        logger.error("Job %s marked as FAILED in DB (Async): %s", task_id, error_msg)
        await asyncio.to_thread(publish_update, task_id, {
            "task_id": task_id,
            "status": TaskStatus.FAILED,
            "error": error_msg,
        })

    async def mark_orphaned_jobs_failed_async(
        self,
        reason: str = "Server restarted before background task completed.",
        min_age_seconds: int = 15,
    ) -> int:
        """Mark leftover in-progress jobs as failed after process restart when no worker will resume them."""
        age = max(0, int(min_age_seconds))
        age_clause = (
            "AND updated_at < CURRENT_TIMESTAMP - make_interval(secs => ?)"
            if settings.DATABASE_URL
            else "AND updated_at < datetime('now', ?)"
        )
        age_param: Any = age if settings.DATABASE_URL else f"-{age} seconds"

        async with get_async_db_connection() as conn:
            if age > 0:
                cur = await conn.execute(
                    f"SELECT task_id FROM jobs WHERE status IN (?, ?) {age_clause}",
                    (TaskStatus.PENDING.value, TaskStatus.PROCESSING.value, age_param),
                )
            else:
                cur = await conn.execute(
                    "SELECT task_id FROM jobs WHERE status IN (?, ?)",
                    (TaskStatus.PENDING.value, TaskStatus.PROCESSING.value),
                )
            orphans = await cur.fetchall()
            if not orphans:
                return 0
            if age > 0:
                await conn.execute(
                    f"""
                    UPDATE jobs
                    SET status = ?,
                        message = 'Interrupted',
                        error = ?,
                        updated_at = CURRENT_TIMESTAMP,
                        version = version + 1
                    WHERE status IN (?, ?) {age_clause}
                    """,
                    (TaskStatus.FAILED.value, reason, TaskStatus.PENDING.value, TaskStatus.PROCESSING.value, age_param),
                )
            else:
                await conn.execute(
                    """
                    UPDATE jobs
                    SET status = ?,
                        message = 'Interrupted',
                        error = ?,
                        updated_at = CURRENT_TIMESTAMP,
                        version = version + 1
                    WHERE status IN (?, ?)
                    """,
                    (TaskStatus.FAILED.value, reason, TaskStatus.PENDING.value, TaskStatus.PROCESSING.value),
                )
            await conn.commit()
        logger.warning("Marked %d orphaned pending/processing job(s) as FAILED on startup.", len(orphans))
        return len(orphans)

    # ─── SYNC METHODS (Legacy/Celery) ────────────────────────────────────────

    def create_job(
        self,
        filename: str,
        batch_id: Optional[str] = None,
        file_hash: Optional[str] = None,
        owner_id: Optional[str] = None
    ) -> str:
        """Sync version for testing or legacy calls"""
        task_id = str(uuid.uuid4())
        initial_status = TaskStatus.PENDING.value
        initial_message = "Job created"
        
        if owner_id:
            args = (task_id, initial_status, filename, initial_message, 0, batch_id, file_hash, 1, owner_id)
            query = "INSERT INTO jobs (task_id, status, filename, message, progress, batch_id, file_hash, version, owner_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
        else:
            args = (task_id, initial_status, filename, initial_message, 0, batch_id, file_hash, 1)
            query = "INSERT INTO jobs (task_id, status, filename, message, progress, batch_id, file_hash, version) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"

        with get_db_connection() as conn:
            conn.execute(query, args)
            conn.commit()
            
        logger.info(f"Job {task_id} created in DB (Sync).")
        return task_id

    def get_job(self, task_id: str) -> Optional[Job]:
        with get_db_connection() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE task_id = ?", (task_id,)).fetchone()
            
        if not row: return None
            
        result_data = None
        # Access via dict (psycopg2) or Row (sqlite)
        result_ref = row["result_path"] if "result_path" in row.keys() else None
        
        if result_ref:
            result_data = _load_result_from_storage(result_ref)
        elif "result_json" in row.keys() and row["result_json"]:
             try: result_data = json.loads(row["result_json"])
             except: pass
                
        owner_id = row["owner_id"] if "owner_id" in row.keys() else None

        return Job(
            id=row["task_id"],
            status=TaskStatus(row["status"]),
            message=row["message"],
            progress=row["progress"],
            filename=row["filename"],
            batch_id=row["batch_id"] if "batch_id" in row.keys() else None,
            file_hash=row["file_hash"] if "file_hash" in row.keys() else None,
            result=result_data,
            error=row["error"],
            report_path=row["report_path"],
            report_status=row["report_status"] if "report_status" in row.keys() and row["report_status"] else "not_started",
            result_path=result_ref,
            version=row.get("version", 0) if hasattr(row, "get") else row["version"],
            owner_id=owner_id
        )

    def update_progress(self, task_id: str, progress: int, message: Optional[str] = None):
        with get_db_connection() as conn:
            if message:
                conn.execute(
                    "UPDATE jobs SET progress = ?, message = ?, updated_at = CURRENT_TIMESTAMP, version = version + 1 WHERE task_id = ?",
                    (progress, message, task_id)
                )
            else:
                conn.execute(
                    "UPDATE jobs SET progress = ?, updated_at = CURRENT_TIMESTAMP, version = version + 1 WHERE task_id = ?",
                    (progress, task_id)
                )
            conn.commit()
            
        publish_update(task_id, {
            "task_id": task_id,
            "status": "processing",
            "progress": progress,
            "message": message or "Processing..."
        })

    def update_status(self, task_id: str, status: TaskStatus, result: Optional[Dict[str, Any]] = None,
                      expected_version: Optional[int] = None):
        _write_job(task_id, {"status": status}, result, expected_version=expected_version)
        publish_update(task_id, {
            "task_id": task_id,
            "status": status,
            "progress": 100 if status == TaskStatus.COMPLETED else None,
            "result": result
        })

    def fail_job(self, task_id: str, error_msg: str):
        with get_db_connection() as conn:
            conn.execute(
                """
                UPDATE jobs 
                SET status = ?, 
                    message = 'Failed', 
                    error = ?,
                    updated_at = CURRENT_TIMESTAMP,
                    version = version + 1
                WHERE task_id = ?
                """,
                (TaskStatus.FAILED, error_msg, task_id)
            )
            conn.commit()
            logger.error(f"Job {task_id} marked as FAILED in DB: {error_msg}")
            
        publish_update(task_id, {
            "task_id": task_id,
            "status": TaskStatus.FAILED,
            "error": error_msg
        })

    def find_previous_completed_job(
        self, task_id: str, filename: str, owner_id: Optional[str] = None
    ) -> Optional[Job]:
        """Find the latest completed run for the same dataset name scoped strictly to the same tenant."""
        with get_db_connection() as conn:
            if owner_id is not None:
                row = conn.execute(
                    "SELECT task_id FROM jobs WHERE filename = ? AND status = ? AND task_id != ? AND owner_id = ? ORDER BY created_at DESC LIMIT 1",
                    (filename, TaskStatus.COMPLETED.value, task_id, owner_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT task_id FROM jobs WHERE filename = ? AND status = ? AND task_id != ? AND owner_id IS NULL ORDER BY created_at DESC LIMIT 1",
                    (filename, TaskStatus.COMPLETED.value, task_id),
                ).fetchone()
        if not row:
            return None
        previous_id = row["task_id"] if hasattr(row, "keys") else row[0]
        return self.get_job(previous_id)

    async def set_report_status_async(self, task_id: str, report_status: str) -> None:
        async with get_async_db_connection() as conn:
            await conn.execute(
                "UPDATE jobs SET report_status = ?, updated_at = CURRENT_TIMESTAMP, version = version + 1 WHERE task_id = ?",
                (report_status, task_id),
            )
            await conn.commit()

    def set_report_status(self, task_id: str, report_status: str) -> None:
        """Update the persistent PDF state from synchronous worker tasks."""
        with get_db_connection() as conn:
            conn.execute(
                "UPDATE jobs SET report_status = ?, updated_at = CURRENT_TIMESTAMP, version = version + 1 WHERE task_id = ?",
                (report_status, task_id),
            )
            conn.commit()
    
    def complete_job(self, task_id: str, result: Dict[str, Any], report_path: Optional[str] = None,
                     *, source_job: Optional[Job] = None):
        _write_job(task_id, {
            "status": TaskStatus.COMPLETED, "progress": 100, "message": "Completed",
            "report_path": report_path, "report_status": "ready",
        }, result, source_job=source_job)
        publish_update(task_id, {
            "task_id": task_id,
            "status": TaskStatus.COMPLETED,
            "progress": 100,
            "message": "Completed",
            "result": result
        })

title_task_manager = TaskManager()
