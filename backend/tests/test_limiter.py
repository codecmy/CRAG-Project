import pytest
from fastapi import HTTPException

from app.rate_limit.limiter import RateLimitExceeded, RateLimitResult, RedisLimiter, rate_limit_http_exception


@pytest.mark.asyncio
async def test_enforce_raises_with_retry_after(monkeypatch):
    limiter = RedisLimiter()
    denied = RateLimitResult(False, 10, 42, 10)

    async def fake_consume(key, limit, window, cost=1):
        return denied

    monkeypatch.setattr(limiter, "consume", fake_consume)
    with pytest.raises(RateLimitExceeded) as exc:
        await limiter.enforce("user_query_min", "u1", 10, 60)
    headers = rate_limit_http_exception(exc.value).headers
    assert headers["Retry-After"] == "42"
    assert headers["X-RateLimit-Scope"] == "user_query_min"


@pytest.mark.asyncio
async def test_fail_closed_when_redis_unavailable(monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "require_redis", True)
    monkeypatch.setattr(settings, "rate_limit_enabled", True)

    class BrokenClient:
        def register_script(self, _script):
            raise ConnectionError("redis down")

    limiter = RedisLimiter()
    limiter._client = BrokenClient()
    with pytest.raises(HTTPException) as exc:
        await limiter.consume("k", 10, 60)
    assert exc.value.status_code == 503


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind,expected_scope",
    [
        ("doc_eval", "global_groq_main_min"),
        ("answer", "global_groq_main_min"),
        ("filter", "global_groq_fast_min"),
        ("rewrite", "global_groq_fast_min"),
    ],
)
async def test_groq_calls_use_per_model_windows(monkeypatch, kind, expected_scope):
    limiter = RedisLimiter()
    seen: list[str] = []

    async def fake_enforce(scope, subject, limit, window_seconds, cost=1):
        seen.append(scope)
        return RateLimitResult(True, 1, 0, limit)

    monkeypatch.setattr(limiter, "enforce", fake_enforce)
    await limiter.consume_groq_call(tokens=500, kind=kind)
    assert seen == ["global_groq_min", expected_scope, "global_groq_tokens_min"]
