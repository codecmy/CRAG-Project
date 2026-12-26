"""Redis-backed atomic sliding-window rate limiter with strict fail-closed behavior."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from uuid import uuid4

import redis.asyncio as redis
from fastapi import HTTPException, Request, status

from app.config import settings

logger = logging.getLogger(__name__)

SLIDING_WINDOW_LUA = """
local key = KEYS[1]
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local cost = tonumber(ARGV[4])
local prefix = ARGV[5]
redis.call('ZREMRANGEBYSCORE', key, 0, now - window)
local count = redis.call('ZCARD', key)
if count + cost > limit then
  local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
  local retry = 1
  if oldest[2] then
    retry = math.max(1, math.ceil((tonumber(oldest[2]) + window - now) / 1000))
  end
  return {0, count, retry, limit}
end
for i = 1, cost do
  redis.call('ZADD', key, now, prefix .. ':' .. i)
end
redis.call('PEXPIRE', key, window)
return {1, count + cost, 0, limit}
"""


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    count: int
    retry_after: int
    limit: int


class RateLimitExceeded(Exception):
    def __init__(self, scope: str, result: RateLimitResult) -> None:
        self.scope = scope
        self.result = result
        super().__init__(f"Rate limit exceeded for {scope}")

    def headers(self) -> dict[str, str]:
        return {
            "Retry-After": str(max(1, self.result.retry_after)),
            "X-RateLimit-Limit": str(self.result.limit),
            "X-RateLimit-Remaining": "0",
            "X-RateLimit-Scope": self.scope,
        }


class RedisLimiter:
    def __init__(self) -> None:
        self._client: redis.Redis | None = None
        self._script = None

    @property
    def client(self) -> redis.Redis:
        if self._client is None:
            self._client = redis.from_url(
                settings.redis_url,
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
                max_connections=64,
            )
        return self._client

    async def ping(self) -> bool:
        try:
            return bool(await self.client.ping())
        except Exception:
            return False

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def consume(
        self, key: str, limit: int, window_seconds: int, cost: int = 1
    ) -> RateLimitResult:
        if not settings.rate_limit_enabled:
            return RateLimitResult(True, 0, 0, limit)
        cost = max(1, int(cost))
        now_ms = int(time.time() * 1000)
        window_ms = int(window_seconds * 1000)
        try:
            script = self._script
            if script is None:
                script = self.client.register_script(SLIDING_WINDOW_LUA)
                self._script = script
            allowed, count, retry_after, eff_limit = await script(
                keys=[key],
                args=[now_ms, window_ms, limit, cost, f"{now_ms}:{uuid4().hex}"],
            )
            return RateLimitResult(bool(allowed), int(count), int(retry_after), int(eff_limit))
        except Exception as exc:
            logger.error("Redis rate limiter unavailable: %s", exc)
            if settings.require_redis:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Rate limiter unavailable; request rejected to enforce strict limits",
                ) from exc
            return RateLimitResult(True, 0, 0, limit)

    async def enforce(
        self, scope: str, subject: str, limit: int, window_seconds: int, cost: int = 1
    ) -> RateLimitResult:
        key = f"crag:rl:{scope}:{subject}:{window_seconds}s"
        result = await self.consume(key, limit, window_seconds, cost=cost)
        if not result.allowed:
            logger.warning(
                "rate_limit_exceeded scope=%s count=%d limit=%d retry_after=%ds",
                scope,
                result.count,
                result.limit,
                result.retry_after,
            )
            raise RateLimitExceeded(scope, result)
        return result

    async def enforce_request(self, user_id: str, client_ip: str, kind: str = "query") -> None:
        if kind == "ingest":
            windows = [
                ("user_ingest_min", user_id, settings.rate_ingest_per_minute, 60),
                ("user_ingest_day", user_id, settings.rate_ingest_per_day, 86_400),
            ]
        else:
            windows = [
                ("user_query_min", user_id, settings.rate_query_per_minute, 60),
                ("user_query_hour", user_id, settings.rate_query_per_hour, 3_600),
                ("user_query_day", user_id, settings.rate_query_per_day, 86_400),
            ]
        windows.append(("ip", client_ip, settings.rate_ip_per_minute, 60))
        for scope, subject, limit, seconds in windows:
            await self.enforce(scope, subject, limit, seconds)

    async def consume_groq_call(self, tokens: int = 1, kind: str = "doc_eval") -> None:
        """Global Groq RPM + per-model RPM + token budget shared across all replicas.

        Groq free-tier keys cap RPM per model, so main and fast models get separate
        sliding windows in addition to the aggregate cap.
        """
        await self.enforce("global_groq_min", "all", settings.rate_global_groq_per_minute, 60)
        if kind in {"doc_eval", "answer"}:
            await self.enforce(
                "global_groq_main_min", "all", settings.rate_global_groq_main_per_minute, 60
            )
        else:
            await self.enforce(
                "global_groq_fast_min", "all", settings.rate_global_groq_fast_per_minute, 60
            )
        if tokens > 0:
            await self.enforce(
                "global_groq_tokens_min",
                "all",
                settings.rate_global_tokens_per_minute,
                60,
                cost=tokens,
            )

    async def consume_groq_tokens(self, tokens: int) -> None:
        if tokens > 0:
            await self.enforce(
                "global_groq_tokens_min",
                "all",
                settings.rate_global_tokens_per_minute,
                60,
                cost=tokens,
            )


limiter = RedisLimiter()


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def rate_limit_http_exception(exc: RateLimitExceeded) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail={
            "error": "rate_limit_exceeded",
            "scope": exc.scope,
            "retry_after": exc.result.retry_after,
        },
        headers=exc.headers(),
    )
