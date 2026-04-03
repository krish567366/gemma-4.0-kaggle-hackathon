from __future__ import annotations

from astra.agents.base import Domain
from astra.rag.retrieve import Retriever, RetrievalHit


def retrieve_context(
    retriever: Retriever,
    query: str,
    domain_hint: Domain,
) -> list[RetrievalHit]:
    domain_filter = None if domain_hint == Domain.GENERAL else domain_hint.value
    return retriever.retrieve(query, domain_filter=domain_filter)


def format_context_block(hits: list[RetrievalHit]) -> str:
    if not hits:
        return "(No retrieved passages.)"
    blocks = []
    for i, h in enumerate(hits, 1):
        blocks.append(
            f"--- Source {i}: {h.domain}/{h.source_path} (sim={h.score:.3f}) ---\n{h.text}"
        )
    return "\n\n".join(blocks)
