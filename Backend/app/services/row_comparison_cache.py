"""Short-lived storage for masked comparison examples across API and workers."""

import asyncio
import json
import time
from collections import OrderedDict
from typing import Any
from uuid import uuid4

PREVIEW_TTL_SECONDS = 3600
_LOCAL_CAPACITY = 128
_local: OrderedDict[str, tuple[str, asyncio.TimerHandle]] = OrderedDict()


def _forget(key: str) -> None:
    entry = _local.pop(key, None)
    if entry is not None:
        entry[1].cancel()


async def cache_row_preview(
    task_id: str, preview: dict[str, Any], redis: Any = None
) -> dict[str, Any]:
    preview_id = uuid4().hex
    key = f"getreport:row-comparison:{task_id}:{preview_id}"
    data = json.dumps(
        preview, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    expires_at = int(time.time()) + PREVIEW_TTL_SECONDS
    if redis is not None:
        await asyncio.wait_for(redis.set(key, data, ex=PREVIEW_TTL_SECONDS), timeout=3)
    else:
        if len(_local) >= _LOCAL_CAPACITY:
            _forget(next(iter(_local)))
        timer = asyncio.get_running_loop().call_later(PREVIEW_TTL_SECONDS, _forget, key)
        _local[key] = (data, timer)
    return {
        "id": preview_id,
        "expires_at": expires_at,
        "store": "redis" if redis is not None else "local",
    }


async def load_row_preview(
    task_id: str, reference: dict[str, Any]
) -> dict[str, Any] | None:
    if reference["expires_at"] <= time.time():
        return None
    key = f"getreport:row-comparison:{task_id}:{reference['id']}"
    if reference["store"] == "redis":
        from app.core.task_dispatcher import _get_arq_pool

        pool = await _get_arq_pool()
        if pool is None:
            raise RuntimeError("The row comparison cache could not be reached.")
        data = await asyncio.wait_for(pool.get(key), timeout=3)
    else:
        entry = _local.get(key)
        data = entry[0] if entry is not None else None
    return json.loads(data) if data is not None else None
