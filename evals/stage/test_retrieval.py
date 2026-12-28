from __future__ import annotations

import pytest

from app.rag.vectorstore import owner_filter


pytestmark = pytest.mark.smoke


def test_owner_filter_scopes_to_user():
    f = owner_filter("user-123")
    compiled = f.compile()
    params = compiled.params
    assert "user-123" in params.values()


def test_owner_filter_rejects_empty():
    with pytest.raises(ValueError):
        owner_filter("")
