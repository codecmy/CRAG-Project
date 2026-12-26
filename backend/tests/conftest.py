"""Test configuration: keep unit tests isolated from external services."""

from __future__ import annotations

import os

os.environ.setdefault("REQUIRE_AUTH", "false")
os.environ.setdefault("REQUIRE_REDIS", "false")
os.environ.setdefault("RATE_LIMIT_ENABLED", "false")
os.environ.setdefault("GROQ_API_KEY", "gsk_test_key")
os.environ.setdefault("TAVILY_API_KEY", "tvly_test_key")
