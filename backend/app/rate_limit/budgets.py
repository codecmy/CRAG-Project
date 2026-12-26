"""Per-query execution budgets enforced inside LangGraph nodes."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from app.config import settings


class BudgetExceeded(Exception):
    """Raised when a single CRAG run exceeds its node/call/time budget."""

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


@dataclass
class RunBudget:
    started_at: float = field(default_factory=time.monotonic)
    groq_calls: int = 0
    doc_eval_calls: int = 0
    filter_calls: int = 0
    web_calls: int = 0
    tokens_estimate: int = 0
    notes: list[str] = field(default_factory=list)

    def elapsed_ms(self) -> int:
        return int((time.monotonic() - self.started_at) * 1000)

    def check_time(self) -> None:
        if self.elapsed_ms() > settings.max_run_seconds * 1000:
            raise BudgetExceeded(f"Run exceeded {settings.max_run_seconds}s execution budget")

    def check_groq_call(self, tokens: int = 600) -> None:
        self.check_time()
        if self.groq_calls >= settings.max_groq_calls_per_run:
            raise BudgetExceeded("Groq call budget exhausted for this query")
        if self.tokens_estimate + tokens > settings.max_tokens_per_run:
            raise BudgetExceeded("Token budget exhausted for this query")
        self.groq_calls += 1
        self.tokens_estimate += tokens

    def check_doc_eval(self) -> None:
        self.check_time()
        if self.doc_eval_calls >= settings.max_docs_per_query:
            raise BudgetExceeded("Document evaluation budget exhausted")
        self.check_groq_call(tokens=500)
        self.doc_eval_calls += 1

    def check_filter(self) -> None:
        self.check_time()
        if self.filter_calls >= settings.max_filter_calls:
            raise BudgetExceeded("Sentence filter budget exhausted")
        self.check_groq_call(tokens=200)
        self.filter_calls += 1

    def check_web(self) -> None:
        self.check_time()
        if self.web_calls >= settings.max_web_calls_per_run:
            raise BudgetExceeded("Web search budget exhausted")
        self.web_calls += 1

    def to_dict(self) -> dict:
        data = asdict(self)
        data["latency_ms"] = self.elapsed_ms()
        return data
