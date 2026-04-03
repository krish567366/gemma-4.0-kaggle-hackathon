from __future__ import annotations

from astra.agents.validation_agent import StructuredOutput


def ensure_actionable_steps(so: StructuredOutput) -> StructuredOutput:
    steps = list(so.suggested_next_steps)
    if not steps:
        steps = [
            "Cross-check the reasoning_summary against the retrieved source titles.",
            "If the situation may involve serious harm, contact local emergency services using offline-prepared contact lists.",
        ]
    return StructuredOutput(
        decision=so.decision,
        reasoning_summary=so.reasoning_summary,
        confidence=so.confidence,
        suggested_next_steps=steps,
        uncertainty_notes=so.uncertainty_notes,
    )
