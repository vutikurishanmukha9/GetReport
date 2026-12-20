"""
auth.py
~~~~~~~
API Key authentication and input validation utilities.
Security: VULN-01 (Authentication), VULN-02 (IDOR mitigation via UUID validation).
"""
import re
import logging
import secrets
import time
import threading
from fastapi import HTTPException, Security, Query, WebSocket, Request
from fastapi.security import APIKeyHeader
from app.core.config import settings

logger = logging.getLogger(__name__)

# ─── API Key Authentication & Ephemeral Stream Tickets ─────────────────────────

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

UUID_PATTERN = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE
)

# Shared Redis stream-ticket prefix + process-local fallback when Redis is unconfigured/unavailable
_STREAM_TICKET_PREFIX = "getreport:stream_ticket:"
_stream_tickets: dict[str, float] = {}
_ticket_lock = threading.Lock()
_ticket_redis_client = None
_ticket_redis_checked = False
_ticket_redis_last_checked = 0.0
_TICKET_REDIS_RETRY_COOLDOWN = 30.0
_MAX_LOCAL_STREAM_TICKETS = 10000


def _get_ticket_redis():
    """Return a short-timeout Redis client for shared multi-worker stream tickets with retry cooldown."""
    global _ticket_redis_client, _ticket_redis_checked, _ticket_redis_last_checked
    if _ticket_redis_client is not None:
        return _ticket_redis_client
    now = time.monotonic()
    if _ticket_redis_checked and (now - _ticket_redis_last_checked < _TICKET_REDIS_RETRY_COOLDOWN):
        return None
    _ticket_redis_checked = True
    _ticket_redis_last_checked = now
    if not settings.REDIS_URL:
        return None
    try:
        import redis
        client = redis.from_url(
            settings.REDIS_URL,
            decode_responses=True,
            socket_connect_timeout=0.5,
            socket_timeout=0.5,
        )
        client.ping()
        _ticket_redis_client = client
    except Exception as err:
        logger.debug("Redis unavailable for stream tickets, falling back to local store: %s", err)
        _ticket_redis_client = None
    return _ticket_redis_client


def create_stream_ticket(ttl_seconds: int = 60) -> str:
    """
    Generate a cryptographically secure, single-use ticket for streaming/SSE connections.
    Valid for ttl_seconds (default 60s). Avoids leaking sensitive API keys in GET URLs.
    """
    now = time.time()
    ticket = secrets.token_urlsafe(32)
    if ttl_seconds <= 0:
        return ticket

    r_client = _get_ticket_redis()
    if r_client is not None:
        try:
            r_client.setex(f"{_STREAM_TICKET_PREFIX}{ticket}", int(ttl_seconds), "1")
            return ticket
        except Exception as err:
            logger.debug("Redis setex failed for stream ticket, falling back locally: %s", err)

    with _ticket_lock:
        # Clean expired tickets and enforce bounded capacity
        expired = [k for k, exp in _stream_tickets.items() if exp < now]
        for k in expired:
            _stream_tickets.pop(k, None)
        while len(_stream_tickets) >= _MAX_LOCAL_STREAM_TICKETS:
            oldest = next(iter(_stream_tickets))
            _stream_tickets.pop(oldest, None)
        _stream_tickets[ticket] = now + ttl_seconds
    return ticket


def consume_stream_ticket(ticket: str | None) -> bool:
    """
    Validate and atomically consume a single-use stream ticket.
    Returns True if valid and not expired, False otherwise.
    """
    if not ticket:
        return False

    r_client = _get_ticket_redis()
    if r_client is not None:
        key = f"{_STREAM_TICKET_PREFIX}{ticket}"
        try:
            if hasattr(r_client, "getdel"):
                val = r_client.getdel(key)
            else:
                pipe = r_client.pipeline()
                pipe.get(key)
                pipe.delete(key)
                val, _ = pipe.execute()
            if val is not None:
                return True
        except Exception as err:
            logger.debug("Redis consume failed for stream ticket, checking local store: %s", err)

    now = time.time()
    with _ticket_lock:
        exp = _stream_tickets.pop(ticket, None)
        if exp is not None and exp >= now:
            return True
    return False


if settings.DATABASE_URL and not settings.API_KEY and settings.REQUIRE_AUTH:
    logger.warning("REQUIRE_AUTH is enabled but API_KEY is unset! Endpoints will reject requests.")
elif settings.DATABASE_URL and not settings.API_KEY:
    logger.info("Database is configured (DATABASE_URL) and API_KEY is unset. Public access is enabled.")


async def verify_api_key(
    api_key_header: str = Security(_api_key_header),
    api_key_query: str | None = Query(None, alias="api_key"),
    ticket: str | None = Query(None, alias="ticket"),
) -> None:
    """
    FastAPI dependency that enforces API key or stream ticket authentication.
    
    - If settings.API_KEY is empty/unset AND REQUIRE_AUTH is False → auth is DISABLED.
    - If settings.REQUIRE_AUTH is True but API_KEY is empty → REJECT (fail closed).
    - Validates stream ticket first if provided (single-use, short-lived).
    - If settings.API_KEY is set, accepts valid X-API-Key header or stream ticket.
    - Deprecated: ?api_key= query parameter is accepted with a security warning log.
    """
    is_auth_enforced = settings.REQUIRE_AUTH or (getattr(settings, "ENVIRONMENT", "").lower() == "production")
    if not settings.API_KEY:
        if is_auth_enforced:
            # Fail closed when explicit REQUIRE_AUTH is configured or in production
            logger.critical("SECURITY: Authentication is enforced but API_KEY is empty. Rejecting all requests.")
            raise HTTPException(
                status_code=503,
                detail="Service misconfigured: authentication is required but not configured.",
            )
        # Auth disabled in development
        return

    # 1. Stream ticket validation (preferred for SSE / browser GET requests)
    if ticket and consume_stream_ticket(ticket):
        return

    # 2. Standard X-API-Key Header
    if api_key_header and secrets.compare_digest(api_key_header, settings.API_KEY):
        return

    # 3. Query parameter fallback (deprecated for CWE-598; logs warning)
    if api_key_query and secrets.compare_digest(api_key_query, settings.API_KEY):
        logger.warning(
            "DEPRECATION (VULN-02): API key passed via query parameter. "
            "Use short-lived stream tickets (?ticket=...) or X-API-Key header to avoid leaking keys in logs."
        )
        return

    logger.warning("Unauthorized API request (invalid or missing API key / stream ticket)")
    raise HTTPException(
        status_code=401,
        detail="Invalid or missing API key",
        headers={"WWW-Authenticate": "ApiKey"},
    )


def verify_ws_api_key(api_key: str | None, ticket: str | None = None) -> bool:
    """
    Verify API key or stream ticket for WebSocket connections.
    
    Returns True if authorized, False otherwise.
    Fail-closed only if REQUIRE_AUTH is True but API_KEY is empty.
    """
    is_auth_enforced = settings.REQUIRE_AUTH or (getattr(settings, "ENVIRONMENT", "").lower() == "production")
    if not settings.API_KEY:
        if is_auth_enforced:
            logger.critical("SECURITY: Authentication is enforced but API_KEY is empty. Rejecting WebSocket.")
            return False
        return True  # Auth disabled in development
    if ticket and consume_stream_ticket(ticket):
        return True
    return bool(api_key and secrets.compare_digest(api_key, settings.API_KEY))


# ─── Input Validation & Tenant Boundary Isolation ─────────────────────────────

def validate_task_id(task_id: str) -> str:
    """
    Validate that task_id is a proper UUID format.
    Prevents enumeration and injection via malformed IDs.
    """
    if not UUID_PATTERN.match(task_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid task ID format"
        )
    return task_id


def check_task_ownership(task_owner_id: str | None, caller_owner_id: str | None) -> None:
    """
    Enforces strict tenant boundary isolation (VULN-04 / CWE-285 / CWE-639).
    If a task has an assigned owner_id, the caller must supply a matching owner_id.
    Missing or mismatched identity raises an HTTP 403 Forbidden.
    Un-owned tasks (task_owner_id is None) allow callers in single-tenant / backward-compatibility mode.
    """
    if task_owner_id:
        if not caller_owner_id or task_owner_id != caller_owner_id:
            logger.warning(
                f"Tenant boundary violation: Caller '{caller_owner_id or '<anonymous>'}' attempted to access "
                f"task owned by '{task_owner_id}'."
            )
            raise HTTPException(
                status_code=403,
                detail="Access denied: You do not have permission to access this resource."
            )


def get_authenticated_owner_id(request: Request | WebSocket | None = None) -> str | None:
    """Return the caller principal for tenant boundary isolation.

    If an explicit non-empty x-user-id or x-consumer-id header is provided (when identity headers are trusted),
    it is returned. Rejecting blank whitespace prevents accidental NULL-owner tasks.
    Otherwise, if API_KEY authentication is configured, returns 'api-key:shared'.
    """
    if (
        request is not None
        and hasattr(request, "headers")
        and settings.trust_identity_headers
    ):
        caller = request.headers.get("x-user-id") or request.headers.get("x-consumer-id")
        if caller is not None:
            stripped = caller.strip()
            if stripped:
                return stripped
    if not settings.API_KEY:
        return None
    return "api-key:shared"

