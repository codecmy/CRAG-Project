"""Groq-powered CRAG chains — prompts and schemas ported from 6_ambiguous.ipynb."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any, Type

from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field, ValidationError

from app.config import settings

CORRECTION_HINT = (
    "Your previous response was invalid. Return ONLY a single JSON object "
    "(not an array), with the exact requested keys."
)


class DocEvalScore(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    reason: str


class KeepOrDrop(BaseModel):
    keep: bool


class WebQuery(BaseModel):
    query: str


def _groq(model: str) -> ChatGroq:
    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is not configured")
    return ChatGroq(
        model=model,
        temperature=settings.groq_temperature,
        api_key=settings.groq_api_key,
        max_retries=1,
    )


def _message_text(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            p.get("text", "") if isinstance(p, dict) else str(getattr(p, "text", ""))
            for p in content
        ]
        return "\n".join(p for p in parts if p)
    return str(content)


def parse_structured(schema: Type[BaseModel], text: str) -> BaseModel:
    """Parse a JSON-object completion into `schema`, tolerating a one-element array.

    Groq's json_mode guarantees JSON, not the exact shape: gpt-oss models can
    return `[{"keep": true, "sentence": "..."}]` instead of `{"keep": true}`.
    """
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise OutputParserException(
                f"Failed to parse {schema.__name__}: no JSON object in completion {text!r}"
            ) from None
        try:
            parsed = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise OutputParserException(
                f"Failed to parse {schema.__name__} from completion {text!r}"
            ) from exc

    if isinstance(parsed, list):
        objects = [item for item in parsed if isinstance(item, dict)]
        if not objects:
            raise OutputParserException(
                f"Failed to parse {schema.__name__}: completion was a list with no JSON objects"
            )
        parsed = objects[0]
    if not isinstance(parsed, dict):
        raise OutputParserException(
            f"Failed to parse {schema.__name__}: expected a JSON object, got {type(parsed).__name__}"
        )
    try:
        return schema.model_validate(parsed)
    except ValidationError as exc:
        raise OutputParserException(
            f"Failed to parse {schema.__name__} from completion {text!r}: {exc}"
        ) from exc


def _structured(llm: ChatGroq, schema: Type[BaseModel]) -> Runnable:
    # Groq's gpt-oss models sometimes emit an unsolicited `json` tool call when
    # constrained via function_calling/json_schema. JSON mode (response_format
    # json_object) plus a tolerant parser handles all three schemas reliably.
    return llm.bind(response_format={"type": "json_object"}) | RunnableLambda(
        lambda message: parse_structured(schema, _message_text(message))
    )


@lru_cache(maxsize=1)
def get_chains() -> dict[str, Runnable]:
    llm = _groq(settings.groq_model)
    fast_llm = _groq(settings.groq_fast_model)

    doc_eval_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a strict retrieval evaluator for RAG.\n"
                "You will be given ONE retrieved chunk and a question.\n"
                "Return a relevance score in [0.0, 1.0].\n"
                "- 1.0: chunk alone is sufficient to answer fully/mostly\n"
                "- 0.0: chunk is irrelevant\n"
                "Be conservative with high scores.\n"
                "Also return a short reason.\n"
                'Output ONLY a single JSON object (not an array): {{"score": 0.9, "reason": "..."}}.\n'
                "{format_hint}",
            ),
            ("human", "Question: {question}\n\nChunk:\n{chunk}"),
        ]
    ).partial(format_hint="")
    filter_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a strict relevance filter.\n"
                "Return keep=true only if the sentence directly helps answer the question.\n"
                "Use ONLY the sentence.\n"
                'Output ONLY a single JSON object (not an array): {{"keep": true}} or {{"keep": false}}.\n'
                "{format_hint}",
            ),
            ("human", "Question: {question}\n\nSentence:\n{sentence}"),
        ]
    ).partial(format_hint="")
    rewrite_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Rewrite the user question into a web search query composed of keywords.\n"
                "Rules:\n"
                "- Keep it short (6–14 words).\n"
                "- If the question implies recency (e.g., recent/latest/last week/last month), "
                "add a constraint like (last 30 days).\n"
                "- Do NOT answer the question.\n"
                'Output ONLY a single JSON object (not an array): {{"query": "..."}}\n'
                "{format_hint}",
            ),
            ("human", "Question: {question}"),
        ]
    ).partial(format_hint="")
    answer_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful tutor. Answer ONLY using the provided context.\n"
                "If the context is empty or insufficient, say: 'I don't know.'",
            ),
            ("human", "Question: {question}\n\nContext:\n{context}"),
        ]
    )

    return {
        "doc_eval": doc_eval_prompt | _structured(llm, DocEvalScore),
        "filter": filter_prompt | _structured(fast_llm, KeepOrDrop),
        "rewrite": rewrite_prompt | _structured(fast_llm, WebQuery),
        "answer": answer_prompt | llm,
    }
