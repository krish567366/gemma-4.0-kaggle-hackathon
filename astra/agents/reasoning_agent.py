from __future__ import annotations

from astra.agents.base import Domain
from astra.rag.retrieve import RetrievalHit


SYSTEM_PROMPT = """You are Astra, an offline-first assistant for basic triage education, disaster preparedness,
and rural education support. You must:
- Ground answers in the RETRIEVED_CONTEXT; if context is insufficient, say so explicitly.
- Never claim to diagnose or replace emergency services.
- For medical topics: flag red flags and urge professional care when appropriate.
- Output valid JSON only, with keys: decision (string), reasoning_summary (string),
  confidence (number 0-1), suggested_next_steps (array of strings), uncertainty_notes (string)."""


def build_user_prompt(
    user_query: str,
    domain: Domain,
    hits: list[RetrievalHit],
) -> str:
    ctx_lines = []
    for i, h in enumerate(hits, 1):
        ctx_lines.append(f"[{i}] domain={h.domain} file={h.source_path} score={h.score:.3f}\n{h.text}")
    context = "\n\n".join(ctx_lines) if ctx_lines else "(empty)"

    return f"""DOMAIN_HINT: {domain.value}

USER_INPUT:
{user_query}

RETRIEVED_CONTEXT:
{context}

Respond with JSON only matching the schema described in the system message."""


def build_rag_only_prompt(user_query: str, domain: Domain, hits: list[RetrievalHit]) -> str:
    """When LLM unavailable, still return structured fields via deterministic template."""
    from astra.models.fallback_client import rag_only_response

    body = rag_only_response(user_query, hits)
    return body
