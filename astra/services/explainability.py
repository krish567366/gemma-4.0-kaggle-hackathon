from __future__ import annotations

from astra.agents.orchestrator import AnalysisResult


def to_explain_payload(result: AnalysisResult) -> dict:
    return {
        "decision": result.decision,
        "reasoning_summary": result.reasoning_summary,
        "confidence": result.confidence,
        "suggested_next_steps": result.suggested_next_steps,
        "uncertainty_notes": result.uncertainty_notes,
        "domain": result.domain,
        "evidence": result.retrieved_context,
        "model_used": result.model_used,
        "normalized_input": result.normalized_input,
    }
