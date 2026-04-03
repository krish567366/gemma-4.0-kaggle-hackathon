from __future__ import annotations

from astra.agents.base import Domain, NormalizedInput, infer_domain_hint


def normalize_input(
    text: str | None,
    image_caption: str | None = None,
    transcript: str | None = None,
) -> NormalizedInput:
    parts: list[str] = []
    if text and text.strip():
        parts.append(text.strip())
    if transcript and transcript.strip():
        parts.append(f"[Voice transcript] {transcript.strip()}")
    if image_caption and image_caption.strip():
        parts.append(f"[Image description] {image_caption.strip()}")
    merged = "\n\n".join(parts) if parts else ""
    if not merged:
        merged = ""
    hint = infer_domain_hint(merged)
    return NormalizedInput(
        text=merged,
        image_caption=image_caption.strip() if image_caption else None,
        transcript=transcript.strip() if transcript else None,
        domain_hint=hint,
    )
