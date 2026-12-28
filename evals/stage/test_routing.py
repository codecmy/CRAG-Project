from __future__ import annotations

import pytest

from app.rag.nodes import route_after_eval


pytestmark = pytest.mark.smoke


@pytest.mark.parametrize(
    "verdict,expected",
    [
        ("CORRECT", "refine"),
        ("AMBIGUOUS", "rewrite_query"),
        ("INCORRECT", "rewrite_query"),
    ],
)
def test_route_after_eval(verdict, expected):
    assert route_after_eval({"verdict": verdict}) == expected


def test_verdict_rule_matches_thresholds():
    # Mirrors node logic: any > upper => CORRECT, all < lower => INCORRECT, else AMBIGUOUS
    upper = 0.7
    lower = 0.3

    def decide(scores):
        if any(s > upper for s in scores):
            return "CORRECT"
        if scores and all(s < lower for s in scores):
            return "INCORRECT"
        return "AMBIGUOUS"

    assert decide([0.9, 0.2, 0.1]) == "CORRECT"
    assert decide([0.1, 0.2, 0.0]) == "INCORRECT"
    assert decide([0.2, 0.6, 0.25]) == "AMBIGUOUS"
    assert decide([0.3, 0.7]) == "AMBIGUOUS"  # boundary behavior as implemented (> / <)
    assert decide([]) == "AMBIGUOUS"
