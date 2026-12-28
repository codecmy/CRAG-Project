from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.harness.metrics import load_jsonl


pytestmark = pytest.mark.smoke


def test_datasets_are_valid_jsonl():
    root = Path(__file__).resolve().parents[1] / "datasets"
    files = list(root.glob("*.jsonl"))
    assert files, "expected dataset files"
    for f in files:
        rows = load_jsonl(str(f))
        assert len(rows) >= 1
        for row in rows:
            assert "id" in row
            assert "tags" in row
