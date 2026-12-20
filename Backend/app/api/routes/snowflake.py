"""
Snowflake Data Warehouse API Routes.
Provides interactive schema browsing, query preview, and background Parquet ingestion.
"""
import logging
import os
import uuid
from datetime import date
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from app.core.auth import verify_api_key, check_task_ownership, validate_task_id, get_authenticated_owner_id
from app.core.config import settings
from app.core.limiter import limiter
from app.core.task_dispatcher import dispatch_task
from app.services.snowflake.driver import SnowflakeConnectorUnavailable, get_snowflake_driver
from app.services.snowflake.error_mapper import sanitize_snowflake_error
from app.services.snowflake.query_guard import (
    normalize_account_identifier,
    quote_ident,
    validate_sql_query,
)
from app.services.snowflake import state
from app.services.snowflake.vault import (
    get_snowflake_vault,
    prepare_private_key_der,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/snowflake", tags=["snowflake"])


# ─── Pydantic Request & Response Models ──────────────────────────────────────

class SnowflakeConnectRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    account: str = Field(..., description="Snowflake account identifier (e.g. org-account or xy12345.us-east-1)")
    user: str = Field(..., description="Snowflake username")
    warehouse: Optional[str] = Field(None, description="Active warehouse name")
    database: Optional[str] = Field(None, description="Default database")
    schema_name: Optional[str] = Field(None, alias="schema", description="Default schema")
    role: Optional[str] = Field(None, description="Snowflake role")
    auth_type: str = Field("key_pair", description="'key_pair' or 'password'")
    private_key_pem: Optional[str] = Field(None, description="RSA private key in PEM format")
    private_key_passphrase: Optional[str] = Field(None, description="Optional passphrase for encrypted private key")
    password: Optional[str] = Field(None, description="Password for password auth")
    use_mock: Optional[bool] = Field(False, description="Use sandbox mock driver for testing without live cluster")


class SnowflakeConnectResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    session_id: str
    account: str
    user: str
    warehouse: Optional[str]
    database: Optional[str]
    schema_name: Optional[str] = Field(None, alias="schema")
    role: Optional[str] = None
    max_extract_bytes: int
    message: str


class SnowflakeSelection(BaseModel):
    database: str = Field(min_length=1, max_length=255)
    schema_name: str = Field(alias="schema", min_length=1, max_length=255)
    table: str = Field(min_length=1, max_length=255)
    columns: list[str] = Field(default_factory=list, max_length=256)
    date_column: str | None = Field(None, max_length=255)
    start_date: date | None = None
    end_date: date | None = None
    sampled: bool = False

    def qualified_table(self) -> str:
        return ".".join(quote_ident(part) for part in (self.database, self.schema_name, self.table))

    def build_query(self) -> str:
        if any(not column.strip() or len(column) > 255 for column in self.columns):
            raise HTTPException(status_code=400, detail="Select valid column names.")
        if (self.start_date or self.end_date) and not self.date_column:
            raise HTTPException(status_code=400, detail="Select the column to filter by date.")
        if self.start_date and self.end_date and self.start_date >= self.end_date:
            raise HTTPException(status_code=400, detail="The end date must be after the start date.")
        projection = ", ".join(quote_ident(column) for column in self.columns) or "*"
        query = f"SELECT {projection} FROM {self.qualified_table()}"
        if self.sampled:
            query += " SAMPLE BERNOULLI (10)"
        filters = []
        if self.date_column and self.start_date:
            filters.append(f"{quote_ident(self.date_column)} >= DATE '{self.start_date.isoformat()}'")
        if self.date_column and self.end_date:
            filters.append(f"{quote_ident(self.date_column)} < DATE '{self.end_date.isoformat()}'")
        if filters:
            query += " WHERE " + " AND ".join(filters)
        return query


class SnowflakeQueryRequest(BaseModel):
    session_id: str
    query: str | None = Field(None, max_length=50000)
    selection: SnowflakeSelection | None = None

    def validated_query(self) -> str:
        query = self.selection.build_query() if self.selection else (self.query or "")
        is_valid, clean_sql, err_msg = validate_sql_query(query)
        if not is_valid:
            raise HTTPException(status_code=400, detail=err_msg)
        return clean_sql


class SnowflakePreviewRequest(SnowflakeQueryRequest):
    limit: int = Field(50, ge=1, le=200)


class SnowflakeImportRequest(SnowflakeQueryRequest):
    dataset_name: Optional[str] = Field("snowflake_dataset", max_length=100)
    byte_limit: Optional[int] = Field(None, ge=1)


class SnowflakeColumnsRequest(BaseModel):
    session_id: str
    selection: SnowflakeSelection


class SnowflakeProfileRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=80)
    account: str = Field(min_length=1, max_length=180)
    warehouse: str | None = Field(None, max_length=255)
    database: str | None = Field(None, max_length=255)
    schema_name: str | None = Field(None, alias="schema", max_length=255)
    role: str | None = Field(None, max_length=255)


def _profile_owner(request: Request) -> str:
    owner = get_authenticated_owner_id(request)
    if not owner or owner == "api-key:shared" or settings.TRUST_IDENTITY_HEADERS is not True or not settings.API_KEY:
        raise HTTPException(status_code=403, detail="Saved profiles require a verified user identity.")
    return owner


@router.get("/profiles")
async def list_connection_profiles(request: Request, _auth: None = Depends(verify_api_key)):
    return {"profiles": await run_in_threadpool(state.list_profiles, _profile_owner(request))}


@router.put("/profiles")
async def save_connection_profile(
    request: Request, payload: SnowflakeProfileRequest, _auth: None = Depends(verify_api_key)
):
    owner = _profile_owner(request)
    account = normalize_account_identifier(payload.account)
    if not account:
        raise HTTPException(status_code=400, detail="Enter a valid Snowflake account identifier.")
    profile = payload.model_dump(by_alias=True, exclude={"name"})
    profile["account"] = account
    await run_in_threadpool(state.save_profile, owner, payload.name, profile)
    return {"name": payload.name, **profile}


@router.delete("/profiles")
async def delete_connection_profile(
    request: Request, name: str = Query(min_length=1, max_length=80), _auth: None = Depends(verify_api_key)
):
    await run_in_threadpool(state.delete_profile, _profile_owner(request), name)
    return {"name": name}


# ─── Helper: Session Credential Resolver ─────────────────────────────────────

def _resolve_session_config(session_id: str, user_id: str = "local-development") -> Dict[str, Any]:
    vault = get_snowflake_vault()
    creds = vault.retrieve_session(user_id, session_id, refresh_ttl=True)
    if not creds:
        raise HTTPException(
            status_code=401,
            detail="ERR_SNOWFLAKE_SESSION_EXPIRED: Your Snowflake connection session has expired or is invalid. Please reconnect.",
        )
    return creds


def _extract_effective_session_id(header_session_id: Optional[str], fallback_session_id: Optional[str]) -> str:
    effective_id = (header_session_id or fallback_session_id or "").strip()
    if not effective_id:
        raise HTTPException(
            status_code=400,
            detail="Active Snowflake session token is required in X-Snowflake-Session-Id header or session_id query parameter."
        )
    return effective_id


# ─── API Endpoints ───────────────────────────────────────────────────────────

@router.post("/connect", response_model=SnowflakeConnectResponse)
@limiter.limit("20/minute")
async def connect_snowflake(
    request: Request,
    payload: SnowflakeConnectRequest = Body(...),
    _auth: None = Depends(verify_api_key),
):
    """
    Validates credentials, verifies connectivity to Snowflake, and stores encrypted credentials
    in the session vault with a 15-minute sliding expiration window.
    """
    # 1. SSRF check on account identifier
    account_identifier = normalize_account_identifier(payload.account)
    if account_identifier is None:
        raise HTTPException(
            status_code=400,
            detail="Enter a Snowflake account identifier such as org-account or a Snowflake connection hostname.",
        )

    # 2. Prepare authentication parameters
    session_creds: Dict[str, Any] = {
        "account": account_identifier,
        "user": payload.user.strip(),
        "warehouse": payload.warehouse.strip() if payload.warehouse else None,
        "database": payload.database.strip() if payload.database else None,
        "schema": payload.schema_name.strip() if payload.schema_name else None,
        "role": payload.role.strip() if payload.role else None,
        "use_mock": payload.use_mock,
    }

    if payload.auth_type == "key_pair":
        if not payload.private_key_pem:
            raise HTTPException(status_code=400, detail="private_key_pem is required for key_pair authentication.")
        try:
            der_bytes = prepare_private_key_der(
                payload.private_key_pem.encode("utf-8"),
                payload.private_key_passphrase,
            )
            session_creds["private_key_der"] = der_bytes
        except Exception as key_err:
            raise HTTPException(
                status_code=400,
                detail=f"Failed to parse RSA private key: {key_err}. Ensure valid PKCS8 or PKCS1 PEM format.",
            )
    elif payload.auth_type == "password":
        if not payload.password:
            raise HTTPException(status_code=400, detail="Password is required for password authentication.")
        session_creds["password"] = payload.password
    else:
        raise HTTPException(status_code=400, detail="auth_type must be either 'key_pair' or 'password'.")

    # 3. Test connection using driver off the event loop
    driver = get_snowflake_driver(use_mock=bool(payload.use_mock))
    try:
        context = await run_in_threadpool(driver.connection_context, session_creds)
    except SnowflakeConnectorUnavailable as conn_err:
        logger.error("Snowflake connector could not be loaded.")
        raise HTTPException(status_code=503, detail=str(conn_err)) from conn_err
    except Exception as conn_err:
        friendly_err = sanitize_snowflake_error(conn_err)
        logger.error("Snowflake connection test failed (%s).", type(conn_err).__name__)
        raise HTTPException(
            status_code=400,
            detail=f"Snowflake Connection Failed: {friendly_err}",
        )

    # 4. Store in encrypted vault (15-min sliding TTL)
    caller_owner_id = get_authenticated_owner_id(request) or "local-development"
    user_id = caller_owner_id
    vault = get_snowflake_vault()
    session_creds.update(context)
    session_id = await run_in_threadpool(vault.store_session, user_id, session_creds)

    return SnowflakeConnectResponse(
        session_id=session_id,
        account=account_identifier,
        user=payload.user,
        warehouse=context["warehouse"],
        database=context["database"],
        schema_name=context["schema"],
        role=context["role"],
        max_extract_bytes=settings.SNOWFLAKE_MAX_EXTRACT_MB * 1024 * 1024,
        message="Snowflake connection verified and secure session established.",
    )


@router.get("/databases")
async def list_databases(
    request: Request,
    session_id: Optional[str] = Query(None, description="Active session token (fallback)"),
    x_snowflake_session_id: Optional[str] = Header(None, alias="X-Snowflake-Session-Id", description="Active session token header"),
    _auth: None = Depends(verify_api_key),
):
    """Discovers available databases using SHOW DATABASES (zero warehouse compute cost)."""
    caller_owner_id = get_authenticated_owner_id(request) or "local-development"
    effective_session_id = _extract_effective_session_id(x_snowflake_session_id, session_id)
    creds = await run_in_threadpool(_resolve_session_config, effective_session_id, caller_owner_id)
    driver = get_snowflake_driver(use_mock=bool(creds.get("use_mock")))
    try:
        databases = await run_in_threadpool(driver.discover_databases, creds)
        return {"databases": databases}
    except Exception as e:
        logger.error("Failed to list databases: %s", e)
        friendly_err = sanitize_snowflake_error(e)
        raise HTTPException(status_code=500, detail=friendly_err)


@router.get("/schemas")
async def list_schemas(
    request: Request,
    database_name: str = Query(..., description="Database name to browse"),
    session_id: Optional[str] = Query(None, description="Active session token (fallback)"),
    x_snowflake_session_id: Optional[str] = Header(None, alias="X-Snowflake-Session-Id", description="Active session token header"),
    _auth: None = Depends(verify_api_key),
):
    """Discovers schemas inside a database using SHOW SCHEMAS IN DATABASE."""
    caller_owner_id = get_authenticated_owner_id(request) or "local-development"
    effective_session_id = _extract_effective_session_id(x_snowflake_session_id, session_id)
    creds = await run_in_threadpool(_resolve_session_config, effective_session_id, caller_owner_id)
    driver = get_snowflake_driver(use_mock=bool(creds.get("use_mock")))
    try:
        schemas = await run_in_threadpool(driver.discover_schemas, creds, database_name)
        return {"database": database_name, "schemas": schemas}
    except Exception as e:
        logger.error("Failed to list schemas in %s: %s", database_name, e)
        friendly_err = sanitize_snowflake_error(e)
        raise HTTPException(status_code=500, detail=friendly_err)


@router.get("/objects")
async def list_objects(
    request: Request,
    database_name: str = Query(..., description="Database name"),
    schema_name: str = Query(..., description="Schema name"),
    session_id: Optional[str] = Query(None, description="Active session token (fallback)"),
    x_snowflake_session_id: Optional[str] = Header(None, alias="X-Snowflake-Session-Id", description="Active session token header"),
    limit: int = Query(500, ge=1, le=1000),
    from_last: Optional[str] = Query(None, description="Paging cursor"),
    _auth: None = Depends(verify_api_key),
):
    """Discovers tables and views with row counts and byte estimations."""
    caller_owner_id = get_authenticated_owner_id(request) or "local-development"
    effective_session_id = _extract_effective_session_id(x_snowflake_session_id, session_id)
    creds = await run_in_threadpool(_resolve_session_config, effective_session_id, caller_owner_id)
    driver = get_snowflake_driver(use_mock=bool(creds.get("use_mock")))
    try:
        objects = await run_in_threadpool(driver.discover_objects, creds, database_name, schema_name, limit=limit, from_last=from_last)
        has_more = len(objects) == limit
        return {
            "database": database_name,
            "schema": schema_name,
            "objects": [
                {**obj, "database": database_name, "schema": schema_name, "row_count": obj.get("rows")}
                for obj in objects
            ],
            "has_more": has_more,
        }
    except Exception as e:
        logger.error("Failed to list objects in %s.%s: %s", database_name, schema_name, e)
        friendly_err = sanitize_snowflake_error(e)
        raise HTTPException(status_code=500, detail=friendly_err)


@router.post("/preview")
@limiter.limit("30/minute")
async def preview_query(
    request: Request,
    payload: SnowflakePreviewRequest = Body(...),
    _auth: None = Depends(verify_api_key),
):
    """Executes a safe limited preview query wrapped in a subquery."""
    clean_sql = payload.validated_query()

    caller_owner_id = get_authenticated_owner_id(request) or "local-development"
    creds = await run_in_threadpool(_resolve_session_config, payload.session_id, caller_owner_id)
    if not creds.get("warehouse"):
        raise HTTPException(status_code=400, detail="Reconnect with an accessible Snowflake warehouse.")
    driver = get_snowflake_driver(use_mock=bool(creds.get("use_mock")))
    try:
        rows, cols = await run_in_threadpool(driver.preview_query, creds, clean_sql, limit=min(payload.limit, 50))
        return {
            "columns": cols, "rows": rows, "total_rows_returned": len(rows),
            "query": clean_sql, "read_access": True,
        }
    except Exception as e:
        logger.error("Preview execution failed: %s", e)
        friendly_err = sanitize_snowflake_error(e)
        raise HTTPException(status_code=500, detail=friendly_err)


@router.post("/columns")
@limiter.limit("30/minute")
async def describe_snowflake_table(request: Request, payload: SnowflakeColumnsRequest, _auth: None = Depends(verify_api_key)):
    owner = get_authenticated_owner_id(request) or "local-development"
    creds = await run_in_threadpool(_resolve_session_config, payload.session_id, owner)
    driver = get_snowflake_driver(use_mock=bool(creds.get("use_mock")))
    try:
        columns = await run_in_threadpool(
            driver.describe_query, creds, f"SELECT * FROM {payload.selection.qualified_table()}"
        )
    except Exception as err:
        raise HTTPException(status_code=400, detail=sanitize_snowflake_error(err)) from err
    return {"columns": columns}


@router.post("/import")
@limiter.limit("10/minute")
async def start_snowflake_import(
    request: Request,
    payload: SnowflakeImportRequest = Body(...),
    _auth: None = Depends(verify_api_key),
):
    """
    Submits an analytical query to be streamed in the background into a local Parquet extract.
    Returns task_id for tracking progress.
    """
    clean_sql = payload.validated_query()

    caller_owner_id = get_authenticated_owner_id(request)
    user_id = caller_owner_id or "local-development"

    # Validate that the session is still active
    creds = await run_in_threadpool(_resolve_session_config, payload.session_id, user_id)
    if not creds.get("warehouse"):
        raise HTTPException(status_code=400, detail="Reconnect with an accessible Snowflake warehouse.")
    import re as _sf_re
    from pathlib import Path as _SFPath
    safe_ds_name = _sf_re.sub(
        r"[^a-zA-Z0-9_.-]", "_", os.path.basename(str(payload.dataset_name or "snowflake"))
    ).strip("._") or "snowflake"
    filename = f"{safe_ds_name}_{uuid.uuid4().hex[:8]}.parquet"
    import tempfile
    from app.services.storage import get_storage_provider
    storage = get_storage_provider()
    stage_root = str(getattr(storage, "base_dir", "") or tempfile.gettempdir())
    output_dir = os.path.join(stage_root, "snowflake")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, filename)
    if not _SFPath(output_path).resolve().is_relative_to(_SFPath(output_dir).resolve()):
        raise HTTPException(status_code=400, detail="Invalid dataset name.")

    # Register initial job state in TaskManager
    from app.services.task_manager import title_task_manager, TaskStatus
    task_id = await title_task_manager.create_job_async(
        filename=filename,
        owner_id=caller_owner_id,
    )
    max_bytes = settings.SNOWFLAKE_MAX_EXTRACT_MB * 1024 * 1024
    try:
        await run_in_threadpool(state.create_import, task_id, payload.session_id)
        await dispatch_task(
            "app.tasks.import_snowflake",
            user_id, payload.session_id, task_id, clean_sql, output_path,
            min(payload.byte_limit or max_bytes, max_bytes),
        )
    except Exception:
        await run_in_threadpool(state.set_import_phase, task_id, "failed")
        await title_task_manager.fail_job_async(task_id, "Could not queue the Snowflake import.")
        raise

    return {
        "task_id": task_id,
        "filename": filename,
        "status": "QUEUED",
        "message": "Snowflake data extraction queued.",
    }


async def _authorized_import(request: Request, task_id: str) -> dict:
    from app.services.task_manager import title_task_manager

    validate_task_id(task_id)
    job = await title_task_manager.get_job_status_async(task_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Snowflake import not found.")
    check_task_ownership(job["owner_id"], get_authenticated_owner_id(request))
    imported = await run_in_threadpool(state.get_import, task_id)
    if imported is None:
        raise HTTPException(status_code=404, detail="Snowflake import not found.")
    session_id = request.headers.get("X-Snowflake-Session-Id")
    if not state.matches_session(imported, session_id):
        raise HTTPException(status_code=403, detail="Use the Snowflake session that started this import.")
    return imported


@router.get("/imports/{task_id}")
async def get_snowflake_import(request: Request, task_id: str, _auth: None = Depends(verify_api_key)):
    imported = await _authorized_import(request, task_id)
    phase = imported["phase"]
    if imported["cancel_requested"] and phase in {"queued", "running", "downloading"}:
        phase = "cancelling"
    return {"task_id": task_id, "status": phase.upper(), "query_id": imported["query_id"]}


@router.post("/cancel/{task_id}")
async def cancel_snowflake_query(request: Request, task_id: str, _auth: None = Depends(verify_api_key)):
    imported = await _authorized_import(request, task_id)
    if imported["phase"] == "cancelled":
        return {"task_id": task_id, "status": "CANCELLED", "message": "Snowflake import cancelled."}
    if not await run_in_threadpool(state.request_cancel, task_id):
        raise HTTPException(status_code=409, detail="This Snowflake import can no longer be cancelled.")
    return {"task_id": task_id, "status": "CANCELLING", "message": "Waiting for the worker to confirm cancellation."}


@router.post("/delete-extract/{task_id}")
@router.delete("/extract/{task_id}")
async def delete_snowflake_extract(
    request: Request,
    task_id: str,
    _auth: None = Depends(verify_api_key),
):
    """
    Enforces per-user file_ref access validation and permanently purges local Snowflake
    Parquet extracts and task job metadata (GDPR/DPA compliance).
    """
    validate_task_id(task_id)
    from app.services.task_manager import title_task_manager
    job_status = await title_task_manager.get_job_status_async(task_id)
    if not job_status:
        raise HTTPException(status_code=404, detail="Task not found")

    caller_owner_id = get_authenticated_owner_id(request)
    check_task_ownership(job_status["owner_id"], caller_owner_id)

    # The worker owns the staging file until it confirms cancellation. The
    # durable flag also prevents a racing worker from entering finalization.
    if await run_in_threadpool(state.request_cancel, task_id):
        return JSONResponse(status_code=202, content={
            "task_id": task_id,
            "status": "CANCELLING",
            "deleted_files": 0,
            "message": "Waiting for the import to cancel. Retry deletion once cancellation is confirmed.",
        })
    imported = await run_in_threadpool(state.get_import, task_id)
    if imported and imported["phase"] == "finalizing":
        raise HTTPException(409, "The import is finalizing. Retry deletion once it finishes.")
    if imported is None:
        # Imports queued before durable state was introduced use the vault.
        await run_in_threadpool(get_snowflake_vault().mark_cancelled, task_id)

    job = await title_task_manager.get_job_async(task_id)
    if not job:
        raise HTTPException(status_code=404, detail="Task not found")

    # 2. Delete local extract file
    from app.services.storage import get_storage_provider
    storage = get_storage_provider()
    deleted_files = 0

    # From job.result if available
    file_ref = (job.result or {}).get("_file_ref") if isinstance(job.result, dict) else None
    if file_ref:
        try:
            if await run_in_threadpool(storage.delete, file_ref):
                deleted_files += 1
        except Exception as e:
            logger.warning("Error deleting file_ref %s: %s", file_ref, e)

    # From storage base_dir / snowflake / filename
    base_dir = str(getattr(storage, "base_dir", "temp_uploads"))
    candidates = [
        os.path.join(base_dir, "snowflake", job.filename or ""),
        os.path.join(base_dir, job.filename or ""),
    ]
    for c in candidates:
        if os.path.isfile(c):
            try:
                os.remove(c)
                deleted_files += 1
            except Exception as e:
                logger.warning("Error removing %s: %s", c, e)

    # 3. Mark job as purged
    await title_task_manager.fail_job_async(task_id, "Extract permanently deleted by user.")

    return {
        "task_id": task_id,
        "status": "DELETED",
        "deleted_files": deleted_files,
        "message": "Extract files and task state permanently purged.",
    }


@router.post("/disconnect")
@router.post("/disconnect/{session_id}")
async def disconnect_snowflake(
    request: Request,
    session_id: Optional[str] = None,
    x_snowflake_session_id: Optional[str] = Header(None, alias="X-Snowflake-Session-Id"),
    _auth: None = Depends(verify_api_key),
):
    """Explicitly purges Snowflake credentials and closes pooled connections."""
    target_session_id = _extract_effective_session_id(x_snowflake_session_id, session_id)
    vault = get_snowflake_vault()
    owner = get_authenticated_owner_id(request) or "local-development"
    await run_in_threadpool(_resolve_session_config, target_session_id, owner)
    await run_in_threadpool(vault.invalidate_session, target_session_id)
    return {"session_id": target_session_id, "message": "Snowflake session invalidated and credentials purged."}
