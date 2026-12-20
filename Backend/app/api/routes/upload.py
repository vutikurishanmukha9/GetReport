"""
Upload Route — Single-Pass Zero-Copy Ingestion Endpoint.
"""
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, BackgroundTasks, Request, Depends
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, TypeAdapter, ValidationError
from contextlib import contextmanager
import io
import logging
import os
import re
import hashlib
import shutil
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory

from app.core.limiter import limiter, UPLOAD_LIMIT, STATUS_LIMIT
from app.core.config import settings
from app.core.auth import verify_api_key, get_authenticated_owner_id
from app.core.file_validation import verify_header_bytes
from app.services.task_manager import title_task_manager
from app.services.storage import get_storage_provider
from app.core.task_dispatcher import dispatch_task
from app.services.dataset_join import JoinRelationship, MAX_JOIN_ROWS, join_related_datasets

storage = get_storage_provider()
logger = logging.getLogger(__name__)
router = APIRouter()

# Global state for lazy cleanup (DoS prevention)
_last_cleanup_time = 0

ALLOWED_EXTENSIONS_TUPLE = (
    '.csv', '.xls', '.xlsx', '.parquet', '.json', '.jsonl', 
    '.ndjson', '.tsv', '.feather', '.arrow', '.gz'
)

class TaskResponse(BaseModel):
    task_id: str
    message: str

class BatchTaskResponse(BaseModel):
    batch_id: str
    task_ids: list[str]
    tasks: list[dict]
    message: str


async def _ensure_file_size(file: UploadFile) -> int:
    """Validate per-file size limit and return total bytes."""
    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    size = getattr(file, "size", None)
    if size is None:
        try:
            file.file.seek(0, 2)
            size = file.file.tell()
            file.file.seek(0)
        except Exception:
            size = 0
            while chunk := await file.read(64 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(413, f"File too large. Max size: {settings.MAX_UPLOAD_SIZE_MB}MB")
            await file.seek(0)
    if size > max_bytes:
        raise HTTPException(413, f"File too large. Max size: {settings.MAX_UPLOAD_SIZE_MB}MB")
    return size


async def _validate_upload_sizes(files: list[UploadFile]) -> None:
    """Apply aggregate file size limits before batch operations."""
    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    total_size = 0
    for file in files:
        total_size += await _ensure_file_size(file)
        if total_size > max_bytes:
            raise HTTPException(413, f"Combined upload too large. Max total size: {settings.MAX_UPLOAD_SIZE_MB}MB")


def _safe_upload_name(filename: str | None) -> str:
    if not filename or not filename.strip():
        raise HTTPException(400, "Missing filename.")
    if not filename.lower().endswith(ALLOWED_EXTENSIONS_TUPLE):
        raise HTTPException(400, f"Invalid file type for '{filename}'.")
    return re.sub(r'[^a-zA-Z0-9_.-]', '_', os.path.basename(filename))


@router.post("/upload", response_model=TaskResponse)
@limiter.limit(UPLOAD_LIMIT)
async def upload_file(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    _auth: None = Depends(verify_api_key),
):
    """
    Initiates processing using Single-Pass Streaming Ingestion (Zero-Copy & RAM Safe).
    Returns Task ID immediately.
    """
    try:
        # Pre-validate filename presence and extension (VULN-05)
        if not file.filename or not file.filename.strip():
            raise HTTPException(400, "Missing filename.")
        if not file.filename.lower().endswith(ALLOWED_EXTENSIONS_TUPLE):
            raise HTTPException(400, "Invalid file type. Supported formats: CSV, TSV, Excel, Parquet, JSON, JSONL, Feather, GZ.")

        # Sanitize Filename
        base_name = os.path.basename(file.filename)
        safe_filename = re.sub(r'[^a-zA-Z0-9_.-]', '_', base_name)
        if not safe_filename:
            safe_filename = "unnamed_file.csv"

        # Stream upload in single pass (calculates hash, validates magic bytes, bounds size, saves to storage)
        max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
        file_ref, file_hash, total_bytes = await storage.save_upload_streaming(
            file,
            safe_filename,
            max_bytes
        )

        # Create Task (with tenant owner tracking)
        caller_owner_id = get_authenticated_owner_id(request)
        task_id = await title_task_manager.create_job_async(safe_filename, file_hash=file_hash, owner_id=caller_owner_id)

        # Start Inspection Task (Phase 1) - VIA UNIFIED TASK DISPATCHER (ARQ / In-Memory)
        await dispatch_task("app.tasks.inspect_file", task_id, file_ref, safe_filename)

        # Schedule cleanup of temporary uploads at most once per hour.
        import time

        global _last_cleanup_time
        now = time.time()
        if now - _last_cleanup_time > 3600:
            background_tasks.add_task(storage.purge_stale_files, 86400)
            _last_cleanup_time = now

        return TaskResponse(
            task_id=task_id,
            message="File uploaded. Processing started."
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upload failed: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Upload failed due to an internal server error.")


@router.post("/upload/batch", response_model=BatchTaskResponse)
@limiter.limit(UPLOAD_LIMIT)
async def upload_files_batch(
    request: Request,
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    _auth: None = Depends(verify_api_key),
):
    """
    Ingests multiple datasets at once using Single-Pass Streaming.
    Returns list of Task IDs immediately.
    """
    if not files or len(files) == 0:
        raise HTTPException(400, "No files provided.")

    if len(files) > 10:
        raise HTTPException(400, "Batch upload limit is 10 files per request.")

    await _validate_upload_sizes(files)
    filenames = [_safe_upload_name(file.filename) for file in files]

    task_ids = []
    task_details = []
    batch_id = f"batch_{uuid.uuid4().hex[:12]}"
    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    caller_owner_id = get_authenticated_owner_id(request)
    staged = []
    unclaimed_refs = set()

    try:
        # Stage the whole batch before creating jobs. Storage validates signatures
        # and byte limits as it streams each input.
        for file, filename in zip(files, filenames):
            file_ref, file_hash, _ = await storage.save_upload_streaming(file, filename, max_bytes)
            staged.append((filename, file_ref, file_hash))
            unclaimed_refs.add(file_ref)

        started = 0
        for filename, file_ref, file_hash in staged:
            details = {"batch_id": batch_id, "filename": filename, "file_hash": file_hash[:12]}
            task_id = None
            try:
                task_id = await title_task_manager.create_job_async(
                    filename, batch_id=batch_id, file_hash=file_hash, owner_id=caller_owner_id,
                )
                details["task_id"] = task_id
                task_ids.append(task_id)
                # Once dispatch is attempted the worker may own the file, even
                # if the queue response fails. The storage expiry handles leftovers.
                unclaimed_refs.discard(file_ref)
                await dispatch_task("app.tasks.inspect_file", task_id, file_ref, filename)
                started += 1
            except Exception:
                logger.exception("Could not start batch upload job for %s", filename)
                details["error"] = "Could not start file inspection."
                if task_id:
                    try:
                        await title_task_manager.fail_job_async(task_id, details["error"])
                    except Exception:
                        logger.exception("Could not mark batch job %s as failed", task_id)
            task_details.append(details)
    finally:
        for file_ref in unclaimed_refs:
            try:
                await run_in_threadpool(storage.delete, file_ref)
            except Exception:
                logger.exception("Could not clean up a staged batch upload")

    if not task_ids:
        raise HTTPException(503, "Could not create jobs for the batch.")

    return BatchTaskResponse(
        batch_id=batch_id,
        task_ids=task_ids,
        tasks=task_details,
        message=f"Started inspection for {started} of {len(files)} files in batch '{batch_id}'.",
    )


@router.get("/upload/batch/{batch_id}")
@limiter.limit(STATUS_LIMIT)
async def batch_upload_status(request: Request, batch_id: str, _auth: None = Depends(verify_api_key)):
    from app.db import get_async_db_connection

    if not re.fullmatch(r"batch_[a-f0-9]{12}", batch_id):
        raise HTTPException(404, "Audit batch not found.")
    owner = get_authenticated_owner_id(request)
    async with get_async_db_connection() as conn:
        query = "SELECT task_id, filename, status, progress, message, error FROM jobs WHERE batch_id = ?"
        if owner is not None:
            cursor = await conn.execute(query + " AND owner_id = ? ORDER BY created_at, filename", (batch_id, owner))
        else:
            cursor = await conn.execute(query + " AND owner_id IS NULL ORDER BY created_at, filename", (batch_id,))
        rows = await cursor.fetchall()
    if not rows:
        raise HTTPException(404, "Audit batch not found.")
    return {"batch_id": batch_id, "tasks": [dict(row) for row in rows]}


@contextmanager
def _stage_dataset(file: UploadFile, filename: str):
    file.file.seek(0)
    header = file.file.read(16)
    if header:
        verify_header_bytes(header, filename)
    file.file.seek(0)

    with TemporaryDirectory(prefix="getreport-headers-") as directory:
        suffix = ".tsv.gz" if filename.lower().endswith(".tsv.gz") else Path(filename).suffix
        path = Path(directory) / f"dataset{suffix}"
        with path.open("wb") as staged:
            shutil.copyfileobj(file.file, staged, length=64 * 1024)
        yield path


def _inspect_file_headers(file: UploadFile, filename: str) -> list[str]:
    from app.services.data_processing import read_dataset_headers

    with _stage_dataset(file, filename) as path:
        return read_dataset_headers(str(path)) if path.stat().st_size else []


@router.post("/upload/inspect-headers")
@limiter.limit(UPLOAD_LIMIT)
async def inspect_uploaded_headers(
    request: Request,
    files: list[UploadFile] = File(...),
    _auth: None = Depends(verify_api_key),
):
    """
    Lightweight pre-flight endpoint to extract column headers from staged files.
    Allows frontend to present smart column dropdowns and auto-detect join keys.
    """
    from app.services.data_processing import _build_unique_snake_columns

    if not files:
        raise HTTPException(400, "No files provided.")
    if len(files) > 5:
        raise HTTPException(400, "Maximum 5 files allowed.")

    await _validate_upload_sizes(files)
    filenames = [_safe_upload_name(file.filename) for file in files]
    results = []
    for file, filename in zip(files, filenames):
        try:
            columns = await run_in_threadpool(_inspect_file_headers, file, filename)
        except HTTPException:
            raise
        except Exception:
            logger.debug("Could not inspect headers for %s", filename, exc_info=True)
            columns = []
        results.append({
            "filename": file.filename,
            "columns": columns,
            "join_columns": list(_build_unique_snake_columns(columns).values()),
        })

    return {"files": results}


async def _load_join_inputs(files: list[UploadFile]):
    from app.services.data_processing import ParseError, load_dataframe

    if not 2 <= len(files) <= 5:
        raise HTTPException(400, "Select between 2 and 5 datasets for joined analysis.")
    await _validate_upload_sizes(files)
    filenames = [_safe_upload_name(file.filename) for file in files]
    if len(set(filenames)) != len(filenames):
        raise HTTPException(400, "Join files must have distinct filenames. Rename the duplicate files and try again.")

    def read(file: UploadFile, filename: str):
        with _stage_dataset(file, filename) as path:
            return load_dataframe(str(path), preserve_values=True)

    sources = []
    for file, filename in zip(files, filenames):
        try:
            frame = await run_in_threadpool(read, file, filename)
        except ParseError as exc:
            raise HTTPException(400, f"Could not read '{file.filename}': {exc}") from exc
        sources.append((filename, frame))
    return sources


def _parse_relationships(relationships: str) -> list[JoinRelationship]:
    try:
        return TypeAdapter(list[JoinRelationship]).validate_json(relationships)
    except ValidationError as exc:
        raise HTTPException(400, "Provide a valid relationship for each dataset.") from exc


async def _join_explicit(files: list[UploadFile], relationships: str):
    plan = _parse_relationships(relationships)
    sources = await _load_join_inputs(files)
    try:
        joined, preview = await run_in_threadpool(join_related_datasets, sources, plan)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    for entry, file in zip(preview["files"], files):
        entry["filename"] = file.filename
    return joined, preview


@router.post("/upload/join/preview")
@limiter.limit(UPLOAD_LIMIT)
async def preview_join(
    request: Request,
    files: list[UploadFile] = File(...),
    relationships: str = Form(...),
    _auth: None = Depends(verify_api_key),
):
    _, preview = await _join_explicit(files, relationships)
    return preview


@router.post("/upload/join", response_model=TaskResponse)
@limiter.limit(UPLOAD_LIMIT)
async def upload_and_join_files(
    request: Request,
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    join_key: str | None = Form(None),
    left_on: str | None = Form(None),
    right_on: str | None = Form(None),
    key_mapping: str | None = Form(None),
    join_type: str = Form("inner"),
    relationships: str | None = Form(None),
    _auth: None = Depends(verify_api_key),
):
    """Validate the join and start inspection on its type-preserving output."""
    from app.services.data_processing import _to_snake_case, join_datasets

    fk_checks = []
    fk_note = ""
    if relationships is not None:
        joined_df, _ = await _join_explicit(files, relationships)
        label = "mapped"
    else:
        # Retain the common-key and two-sided API for existing clients. An
        # explicit common key takes precedence over any previously inferred map.
        if join_type not in {"inner", "left", "full", "outer", "semi", "anti"}:
            raise HTTPException(400, "Invalid join type.")
        dfs_map = dict(await _load_join_inputs(files))
        names = list(dfs_map)
        selected = {}
        if join_key is not None:
            selected = dict.fromkeys(names, join_key)
        elif left_on is not None or right_on is not None:
            if not left_on or not right_on:
                raise HTTPException(400, "Select both columns for the relationship.")
            selected = {names[0]: left_on, names[1]: right_on}
        if join_key is None and key_mapping:
            try:
                raw_mapping = TypeAdapter(dict[str, str]).validate_json(key_mapping)
                mapped = {_safe_upload_name(name): key for name, key in raw_mapping.items()}
            except ValidationError as exc:
                raise HTTPException(400, "Invalid join key mapping.") from exc
            selected = {**mapped, **selected}
        for name, key in selected.items():
            if name not in dfs_map:
                raise HTTPException(400, f"Join dataset '{name}' is missing.")
            if key not in dfs_map[name].columns:
                key = _to_snake_case(key)
                if key not in dfs_map[name].columns:
                    raise HTTPException(400, f"Join column '{selected[name]}' is missing from '{name}'.")
                selected[name] = key
        try:
            joined_df = await run_in_threadpool(
                join_datasets, dfs_map, how=join_type, key_mapping=selected, preserve_values=True,
            )
        except KeyError as exc:
            raise HTTPException(400, str(exc).strip("'")) from exc
        label = join_type
        # Preserve the referential-integrity notice used by legacy clients.
        if names[0] in selected and names[1] in selected:
            from app.services.foreign_key_integrity import detect_foreign_key_violations

            parent, child = names[:2]
            try:
                fk_result = await run_in_threadpool(
                    detect_foreign_key_violations,
                    dfs_map[parent], dfs_map[child],
                    selected[parent], selected[child], parent, child,
                )
                fk_checks.append(fk_result)
                orphans = fk_result.get("orphan_count") or fk_result.get("orphan_fk_rows") or 0
                if orphans:
                    fk_note = f" Referential integrity notice: {orphans:,} unmatched foreign-key row(s)."
            except Exception:
                logger.debug("Could not evaluate join referential integrity", exc_info=True)

    if joined_df.is_empty():
        raise HTTPException(400, "The join produced no rows. Check the selected columns or change the join type.")
    if joined_df.height > MAX_JOIN_ROWS:
        raise HTTPException(400, f"The joined dataset exceeds the {MAX_JOIN_ROWS:,}-row limit.")

    buffer = io.BytesIO()
    await run_in_threadpool(joined_df.write_parquet, buffer)
    file_hash = hashlib.sha256(buffer.getbuffer()).hexdigest()
    filename = f"joined_{label}_{uuid.uuid4().hex[:8]}.parquet"
    owner = get_authenticated_owner_id(request)
    file_ref = await run_in_threadpool(storage.save_upload, buffer, filename)
    try:
        task_id = await title_task_manager.create_job_async(filename, file_hash=file_hash, owner_id=owner)
    except Exception:
        await run_in_threadpool(storage.delete, file_ref)
        raise
    if fk_checks:
        try:
            await title_task_manager.update_result_async(task_id, {"fk_integrity": fk_checks})
        except Exception:
            logger.debug("Could not save join referential integrity", exc_info=True)
    try:
        await dispatch_task("app.tasks.inspect_file", task_id, file_ref, filename)
    except Exception:
        await title_task_manager.fail_job_async(task_id, "Could not start joined dataset inspection.")
        raise
    return TaskResponse(
        task_id=task_id,
        message=f"Joined {len(files)} datasets. Inspection started.{fk_note}",
    )
