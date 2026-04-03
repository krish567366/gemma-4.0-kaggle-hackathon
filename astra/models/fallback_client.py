"""
Deterministic fallback when no LLM endpoint is available: RAG-only structured answer.
"""

from __future__ import annotations

from astra.rag.retrieve import RetrievalHit


def rag_only_response(query: str, hits: list[RetrievalHit]) -> str:
    if not hits:
        return (
            "No local knowledge match was found. Connect Ollama with a Gemma model, "
            "or expand offline documents under data/, then rebuild the index."
        )
    lines = [
        "Offline knowledge summary (no generative model):",
        "",
    ]
    for i, h in enumerate(hits, 1):
        lines.append(f"[{i}] ({h.domain}) {h.source_path} (score={h.score:.3f})")
        lines.append(h.text)
        lines.append("")
    lines.append(
        "User query: "
        + query
        + "\n\nUse the passages above as the authoritative offline context. "
        "Seek professional help when red flags apply."
    )
    return "\n".join(lines).strip()
