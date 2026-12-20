"""
Chat Route — RAG-powered conversation with analyzed data.
"""
from fastapi import APIRouter, HTTPException, Request, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator
import logging

from app.core.limiter import limiter, CHAT_LIMIT
from app.core.config import settings
from app.core.auth import verify_api_key, validate_task_id, check_task_ownership, get_authenticated_owner_id
from app.services.task_manager import title_task_manager, TaskStatus
from app.services.rag_service import rag_service, SecurityGuard

logger = logging.getLogger(__name__)
router = APIRouter()

from typing import Optional, List, Dict, Any

class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    chat_history: Optional[List[Dict[str, str]]] = None

    @field_validator("chat_history")
    @classmethod
    def _validate_chat_history(cls, v: Optional[List[Dict[str, str]]]) -> Optional[List[Dict[str, str]]]:
        if not v:
            return v
        sanitized: List[Dict[str, str]] = []
        for turn in v[-12:]:
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("role", "user")).strip().lower()
            if role not in ("user", "assistant"):
                role = "user"
            raw_content = SecurityGuard.sanitize_input(str(turn.get("content", "")))
            if raw_content:
                sanitized.append({"role": role, "content": raw_content[:1500]})
        return sanitized

@router.post("/jobs/{task_id}/chat")
@limiter.limit(CHAT_LIMIT)
async def chat_with_job(
    request: Request, task_id: str, body: ChatRequest,
    _auth: None = Depends(verify_api_key),
):
    """
    Chat with the analyzed data (RAG).
    """
    validate_task_id(task_id)
    job = await title_task_manager.get_job_async(task_id)
    if not job:
        raise HTTPException(404, "Job not found.")
    caller_owner_id = get_authenticated_owner_id(request)
    check_task_ownership(job.owner_id, caller_owner_id)
    if job.status != TaskStatus.COMPLETED:
         raise HTTPException(400, "Job is not completed yet.")
    
    sanitized_question = SecurityGuard.sanitize_input(body.question)
    if not sanitized_question:
        raise HTTPException(400, "Question cannot be empty.")
    if len(sanitized_question) > settings.MAX_CHAT_QUESTION_LENGTH:
        sanitized_question = sanitized_question[:settings.MAX_CHAT_QUESTION_LENGTH]
        
    response = await rag_service.chat_with_report(
        task_id,
        sanitized_question,
        job_result=job.result,
        chat_history=body.chat_history
    )
    return response

@router.post("/jobs/{task_id}/chat/stream")
@limiter.limit(CHAT_LIMIT)
async def chat_stream_with_job(
    request: Request, task_id: str, body: ChatRequest,
    _auth: None = Depends(verify_api_key),
):
    """
    Stream RAG chat answer tokens in real-time using Server-Sent Events (SSE).
    """
    validate_task_id(task_id)
    job = await title_task_manager.get_job_async(task_id)
    if not job:
        raise HTTPException(404, "Job not found.")
    caller_owner_id = get_authenticated_owner_id(request)
    check_task_ownership(job.owner_id, caller_owner_id)
    if job.status != TaskStatus.COMPLETED:
         raise HTTPException(400, "Job is not completed yet.")
    
    sanitized_question = SecurityGuard.sanitize_input(body.question)
    if not sanitized_question:
        raise HTTPException(400, "Question cannot be empty.")
    if len(sanitized_question) > settings.MAX_CHAT_QUESTION_LENGTH:
        sanitized_question = sanitized_question[:settings.MAX_CHAT_QUESTION_LENGTH]

    accept_header = (request.headers.get("accept") or "").lower()
    wants_sse = "text/event-stream" in accept_header

    raw_stream = rag_service.chat_stream_with_report(
        task_id,
        sanitized_question,
        job_result=job.result,
        chat_history=body.chat_history,
    )

    if wants_sse:
        async def _sse_frames():
            async for chunk in raw_stream:
                payload = chunk.strip()
                if payload:
                    yield f"data: {payload}\n\n"

        return StreamingResponse(
            _sse_frames(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    return StreamingResponse(
        raw_stream,
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


