"""
Middleware for rate limiting and abuse detection.
Two things this does:
  1. Sliding window rate limit — 5 requests/minute per user
  2. Safety trigger tracking — 3 triggers in 10 minutes → flag the user + 403
"""

import asyncio
from datetime import datetime, timedelta
from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from db import get_conn


# how long to write db events in the background without blocking the response
# asyncio.create_task is fine here since FastAPI runs in an event loop
async def _write_event_async(user_id: str, event_type: str):
    """Fire-and-forget DB write. Doesn't block the response."""
    # run in a thread because sqlite is not async
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, _write_event_sync, user_id, event_type)


def _write_event_sync(user_id: str, event_type: str):
    try:
        conn = get_conn()
        conn.execute(
            "INSERT INTO rate_limit_events (user_id, event_type) VALUES (?, ?)",
            (user_id, event_type)
        )
        conn.commit()
        conn.close()
    except Exception as e:
        # logging failure shouldn't crash anything
        print(f"[middleware] failed to write event: {e}")


def _count_recent_events(conn, user_id: str, event_type: str, window_minutes: int) -> int:
    """Count events for user_id within the last window_minutes."""
    cutoff = (datetime.utcnow() - timedelta(minutes=window_minutes)).isoformat()
    row = conn.execute("""
        SELECT COUNT(*) as cnt FROM rate_limit_events
        WHERE user_id = ?
          AND event_type = ?
          AND timestamp >= ?
    """, (user_id, event_type, cutoff)).fetchone()
    return row["cnt"] if row else 0


class AbuseDetectionMiddleware(BaseHTTPMiddleware):
    """
    Runs on every request. Checks rate limits and safety trigger counts.
    If something's wrong, returns 429 or 403 before the request reaches the route.
    """

    # only bother checking routes that actually send messages
    PROTECTED_PATHS = {"/chat", "/message", "/api/chat", "/api/message"}

    async def dispatch(self, request: Request, call_next):
        # skip non-chat endpoints — no point rate-limiting /health or /docs
        if request.url.path not in self.PROTECTED_PATHS:
            return await call_next(request)

        # user_id comes from header — in prod this would be a verified JWT claim
        user_id = request.headers.get("X-User-Id")
        if not user_id:
            return JSONResponse(
                status_code=401,
                content={"detail": "Missing X-User-Id header"}
            )

        # do db checks in a thread so we don't block the event loop
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, self._check_limits, user_id)

        if result == "flagged":
            return JSONResponse(
                status_code=403,
                content={"detail": "Account flagged due to repeated policy violations."}
            )

        if result == "rate_limited":
            return JSONResponse(
                status_code=429,
                headers={"Retry-After": "60"},
                content={"detail": "Too many requests. Max 5 per minute."}
            )

        # all good — log the request and move on
        asyncio.create_task(_write_event_async(user_id, "request"))

        response = await call_next(request)
        return response

    def _check_limits(self, user_id: str) -> str | None:
        """
        Returns 'flagged', 'rate_limited', or None (meaning ok to proceed).
        Runs synchronously in a thread pool executor.
        """
        conn = get_conn()
        try:
            # first check if the user is already flagged — fastest path
            row = conn.execute(
                "SELECT is_flagged FROM users WHERE user_id = ?",
                (user_id,)
            ).fetchone()

            if row and row["is_flagged"]:
                return "flagged"

            # check rate limit: 5 requests in the last 60 seconds
            recent_requests = _count_recent_events(conn, user_id, "request", window_minutes=1)
            if recent_requests >= 5:
                return "rate_limited"

            # check safety triggers: 3 in last 10 minutes → flag the user
            recent_triggers = _count_recent_events(conn, user_id, "safety_trigger", window_minutes=10)
            if recent_triggers >= 3:
                # flag them — this is permanent until manually cleared
                conn.execute(
                    "UPDATE users SET is_flagged = 1 WHERE user_id = ?",
                    (user_id,)
                )
                conn.commit()
                print(f"[middleware] user {user_id} flagged for repeated safety triggers")
                return "flagged"

            return None  # everything fine

        finally:
            conn.close()


async def record_safety_trigger(user_id: str):
    """
    Call this from your route handler whenever the LLM or a filter
    decides a message violated safety policies. It'll be counted
    against the 3-in-10-minutes threshold.
    """
    asyncio.create_task(_write_event_async(user_id, "safety_trigger"))
