from __future__ import annotations

import json
from dataclasses import dataclass, field

import requests

from astra.agents.action_agent import ensure_actionable_steps
from astra.agents.base import Domain, NormalizedInput
from astra.agents.context_agent import retrieve_context
from astra.agents.input_agent import normalize_input
from astra.agents.reasoning_agent import SYSTEM_PROMPT, build_user_prompt
from astra.agents.validation_agent import (
    StructuredOutput,
    apply_validation,
    heuristic_confidence,
    parse_llm_json,
)
from astra.config import settings
from astra.models.fallback_client import rag_only_response
from astra.models.ollama_client import OllamaClient
from astra.rag.retrieve import Retriever, RetrievalHit


@dataclass
class AnalysisResult:
    decision: str
    reasoning_summary: str
    confidence: float
    suggested_next_steps: list[str]
    uncertainty_notes: str
    domain: str
    retrieved_context: list[dict]
    model_used: str
    normalized_input: str


@dataclass
class AnalysisPipeline:
    retriever: Retriever = field(default_factory=Retriever)
    ollama: OllamaClient = field(default_factory=OllamaClient)

    def analyze(
        self,
        text: str | None = None,
        image_caption: str | None = None,
        transcript: str | None = None,
        force_domain: Domain | None = None,
    ) -> AnalysisResult:
        n: NormalizedInput = normalize_input(text, image_caption, transcript)
        domain = force_domain or n.domain_hint
        hits = retrieve_context(self.retriever, n.text or (text or ""), domain)

        retrieved_context = [
            {
                "text": h.text,
                "source_path": h.source_path,
                "domain": h.domain,
                "score": h.score,
            }
            for h in hits
        ]

        user_prompt = build_user_prompt(n.text, domain, hits)
        raw_response = ""
        model_used = "none"

        try:
            gen = self.ollama.generate(user_prompt, system=SYSTEM_PROMPT, temperature=0.15)
            raw_response = gen.text
            model_used = gen.model_used
        except (requests.RequestException, json.JSONDecodeError, KeyError, OSError):
            raw_response = rag_only_response(n.text or "", hits)
            model_used = "rag-fallback"

        parsed = parse_llm_json(raw_response)
        if parsed is None:
            parsed = StructuredOutput(
                decision="Structured parse failed; see reasoning_summary.",
                reasoning_summary=raw_response[:8000],
                confidence=heuristic_confidence(hits, False),
                suggested_next_steps=[
                    "Re-run with a shorter question",
                    "Verify Ollama returns JSON when prompted",
                ],
                uncertainty_notes="Model output was not valid JSON; showing raw excerpt.",
            )
        else:
            if parsed.confidence <= 0.01:
                parsed = StructuredOutput(
                    decision=parsed.decision,
                    reasoning_summary=parsed.reasoning_summary,
                    confidence=heuristic_confidence(hits, True),
                    suggested_next_steps=parsed.suggested_next_steps,
                    uncertainty_notes=parsed.uncertainty_notes,
                )

        parsed = apply_validation(parsed, hits)
        parsed = ensure_actionable_steps(parsed)

        return AnalysisResult(
            decision=parsed.decision,
            reasoning_summary=parsed.reasoning_summary,
            confidence=parsed.confidence,
            suggested_next_steps=parsed.suggested_next_steps,
            uncertainty_notes=parsed.uncertainty_notes,
            domain=domain.value,
            retrieved_context=retrieved_context,
            model_used=model_used,
            normalized_input=n.text,
        )
