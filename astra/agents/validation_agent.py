from __future__ import annotations

import json
import re
from dataclasses import dataclass

from astra.config import settings
from astra.rag.retrieve import RetrievalHit


@dataclass
class StructuredOutput:
    decision: str
    reasoning_summary: str
    confidence: float
    suggested_next_steps: list[str]
    uncertainty_notes: str


def _clamp_confidence(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def parse_llm_json(raw: str) -> StructuredOutput | None:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    try:
        steps = data.get("suggested_next_steps") or []
        if isinstance(steps, str):
            steps = [steps]
        return StructuredOutput(
            decision=str(data.get("decision", "")).strip(),
            reasoning_summary=str(data.get("reasoning_summary", "")).strip(),
            confidence=_clamp_confidence(float(data.get("confidence", 0.5))),
            suggested_next_steps=[str(s).strip() for s in steps if str(s).strip()],
            uncertainty_notes=str(data.get("uncertainty_notes", "")).strip(),
        )
    except (TypeError, ValueError):
        return None


def heuristic_confidence(hits: list[RetrievalHit], parsed_ok: bool) -> float:
    if not hits:
        return 0.25
    top = hits[0].score
    base = 0.35 + 0.45 * max(0.0, min(1.0, top))
    if not parsed_ok:
        base *= 0.85
    return _clamp_confidence(base)


def apply_validation(so: StructuredOutput, hits: list[RetrievalHit]) -> StructuredOutput:
    if so.confidence < settings.confidence_uncertain_threshold and not so.uncertainty_notes:
        so = StructuredOutput(
            decision=so.decision,
            reasoning_summary=so.reasoning_summary,
            confidence=so.confidence,
            suggested_next_steps=so.suggested_next_steps,
            uncertainty_notes=(
                so.uncertainty_notes
                or "Confidence is below the internal threshold; verify against retrieved sources and seek expert help if risk is possible."
            ),
        )
    if so.confidence >= settings.confidence_high_threshold and not any(
        "professional" in s.lower() or "emergency" in s.lower() for s in so.suggested_next_steps
    ):
        # Do not force-append for pure education queries
        pass
    return so
