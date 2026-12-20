"""
Issues Route — Issue Ledger CRUD and lifecycle management.
"""
from fastapi import APIRouter, HTTPException, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Dict, Any
from datetime import datetime
import logging

from app.core.limiter import limiter, STATUS_LIMIT
from app.core.auth import verify_api_key, validate_task_id, check_task_ownership, get_authenticated_owner_id
from app.services.task_manager import title_task_manager, TaskStatus

logger = logging.getLogger(__name__)
router = APIRouter()

class IssueActionRequest(BaseModel):
    note: str = Field(default="", max_length=500)

class IssueModifyRequest(BaseModel):
    fix_code: str = Field(..., min_length=1, max_length=2000)
    note: str = Field(default="", max_length=500)


def _recalc_summary(issues: list) -> dict:
    """Recalculate issue summary counts."""
    summary = {"pending": 0, "approved": 0, "rejected": 0, "modified": 0, "total": len(issues)}
    for issue in issues:
        status = issue.get("status", "pending")
        if status in summary:
            summary[status] += 1
    return summary


async def _get_job_and_ledger(task_id: str, caller_owner_id: str | None = None):
    """Helper: get job, verify tenant ownership, and validate it's in approval phase with a ledger."""
    job = await title_task_manager.get_job_async(task_id)
    if not job or not job.result:
        raise HTTPException(404, "Job not found")
    
    check_task_ownership(job.owner_id, caller_owner_id)
    
    if job.status != TaskStatus.WAITING_FOR_USER:
        raise HTTPException(400, "Job is not in approval phase")
    
    ledger_data = job.result.get("issue_ledger")
    if not ledger_data:
        raise HTTPException(400, "No issue ledger found")
    
    return job, ledger_data


@router.get("/jobs/{task_id}/issues")
@limiter.limit(STATUS_LIMIT)
async def get_issues(request: Request, task_id: str, _auth: None = Depends(verify_api_key)):
    """Get the issue ledger for a task."""
    validate_task_id(task_id)
    job = await title_task_manager.get_job_async(task_id)
    if not job:
        raise HTTPException(404, "Job not found")
    
    caller_owner_id = get_authenticated_owner_id(request)
    check_task_ownership(job.owner_id, caller_owner_id)

    if not job.result:
        raise HTTPException(400, "No inspection data available")
    
    issue_ledger = job.result.get("issue_ledger")
    if not issue_ledger:
        return {"issues": [], "summary": {"total": 0}, "locked": False}
    
    return issue_ledger


@router.post("/jobs/{task_id}/issues/{issue_id}/approve")
@limiter.limit(STATUS_LIMIT)
async def approve_issue(request: Request, task_id: str, issue_id: str, body: IssueActionRequest = None, _auth: None = Depends(verify_api_key)):
    """Approve a single issue for execution."""
    validate_task_id(task_id)
    caller_owner_id = get_authenticated_owner_id(request)
    job, ledger_data = await _get_job_and_ledger(task_id, caller_owner_id)
    
    if ledger_data.get("locked"):
        raise HTTPException(400, "Cannot modify issues in a locked ledger")

    for issue in ledger_data.get("issues", []):
        if issue["id"] == issue_id:
            issue["status"] = "approved"
            if body and body.note:
                issue["user_note"] = body.note
            ledger_data["summary"] = _recalc_summary(ledger_data["issues"])
            await title_task_manager.update_result_async(task_id, job.result, expected_version=job.version)
            return {**ledger_data, "message": "Issue approved", "issue_id": issue_id}
    
    raise HTTPException(404, "Issue not found")


@router.post("/jobs/{task_id}/issues/{issue_id}/reject")
@limiter.limit(STATUS_LIMIT)
async def reject_issue(request: Request, task_id: str, issue_id: str, body: IssueActionRequest = None, _auth: None = Depends(verify_api_key)):
    """Reject an issue - fix will not be applied."""
    validate_task_id(task_id)
    caller_owner_id = get_authenticated_owner_id(request)
    job, ledger_data = await _get_job_and_ledger(task_id, caller_owner_id)

    if ledger_data.get("locked"):
        raise HTTPException(400, "Cannot modify issues in a locked ledger")
    
    for issue in ledger_data.get("issues", []):
        if issue["id"] == issue_id:
            issue["status"] = "rejected"
            if body and body.note:
                issue["user_note"] = body.note
            ledger_data["summary"] = _recalc_summary(ledger_data["issues"])
            await title_task_manager.update_result_async(task_id, job.result, expected_version=job.version)
            return {**ledger_data, "message": "Issue rejected", "issue_id": issue_id}
    
    raise HTTPException(404, "Issue not found")


@router.post("/jobs/{task_id}/issues/{issue_id}/modify")
@limiter.limit(STATUS_LIMIT)
async def modify_issue(
    request: Request,
    task_id: str,
    issue_id: str,
    body: IssueModifyRequest,
    _auth: None = Depends(verify_api_key),
):
    """Modify the suggested fix code for an issue."""
    validate_task_id(task_id)
    caller_owner_id = get_authenticated_owner_id(request)
    job, ledger_data = await _get_job_and_ledger(task_id, caller_owner_id)

    if ledger_data.get("locked"):
        raise HTTPException(400, "Cannot modify issues in a locked ledger")

    from app.services.issue_ledger import validate_remediation_code
    try:
        validate_remediation_code(body.fix_code)
    except Exception as sec_err:
        raise HTTPException(400, f"Unsafe or invalid fix_code: {sec_err}")

    for issue in ledger_data.get("issues", []):
        if issue["id"] == issue_id:
            issue["fix_code"] = body.fix_code
            issue["status"] = "modified"
            if body.note:
                issue["user_note"] = body.note
            ledger_data["summary"] = _recalc_summary(ledger_data["issues"])
            await title_task_manager.update_result_async(task_id, job.result, expected_version=job.version)
            return {**ledger_data, "message": "Issue modified", "issue_id": issue_id, "fix_code": body.fix_code}

    raise HTTPException(404, "Issue not found")


@router.post("/jobs/{task_id}/issues/approve-all")
@limiter.limit(STATUS_LIMIT)
async def approve_all_issues(request: Request, task_id: str, _auth: None = Depends(verify_api_key)):
    """Approve all pending issues."""
    validate_task_id(task_id)
    caller_owner_id = get_authenticated_owner_id(request)
    job, ledger_data = await _get_job_and_ledger(task_id, caller_owner_id)

    if ledger_data.get("locked"):
        raise HTTPException(400, "Cannot modify issues in a locked ledger")
    
    count = 0
    for issue in ledger_data.get("issues", []):
        if issue["status"] == "pending":
            issue["status"] = "approved"
            count += 1
    
    ledger_data["summary"] = _recalc_summary(ledger_data["issues"])
    await title_task_manager.update_result_async(task_id, job.result, expected_version=job.version)
    return {**ledger_data, "message": f"Approved {count} issues", "count": count}


@router.post("/jobs/{task_id}/issues/reject-all")
@limiter.limit(STATUS_LIMIT)
async def reject_all_issues(request: Request, task_id: str, _auth: None = Depends(verify_api_key)):
    """Reject all pending issues."""
    validate_task_id(task_id)
    caller_owner_id = get_authenticated_owner_id(request)
    job, ledger_data = await _get_job_and_ledger(task_id, caller_owner_id)

    if ledger_data.get("locked"):
        raise HTTPException(400, "Cannot modify issues in a locked ledger")
    
    count = 0
    for issue in ledger_data.get("issues", []):
        if issue["status"] == "pending":
            issue["status"] = "rejected"
            count += 1
    
    ledger_data["summary"] = _recalc_summary(ledger_data["issues"])
    await title_task_manager.update_result_async(task_id, job.result, expected_version=job.version)
    return {**ledger_data, "message": f"Rejected {count} issues", "count": count}


@router.post("/jobs/{task_id}/issues/lock")
@limiter.limit(STATUS_LIMIT)
async def lock_issues(request: Request, task_id: str, _auth: None = Depends(verify_api_key)):
    """Lock the issue ledger - no more changes allowed."""
    validate_task_id(task_id)
    caller_owner_id = get_authenticated_owner_id(request)
    job, ledger_data = await _get_job_and_ledger(task_id, caller_owner_id)
    
    pending = sum(1 for i in ledger_data.get("issues", []) if i["status"] == "pending")
    if pending > 0:
        raise HTTPException(400, f"Cannot lock: {pending} issues still pending. Approve or reject all first.")
    
    ledger_data["locked"] = True
    ledger_data["locked_at"] = datetime.now().isoformat()
    
    await title_task_manager.update_result_async(task_id, job.result, expected_version=job.version)
    return {**ledger_data, "message": "Issue ledger locked"}
