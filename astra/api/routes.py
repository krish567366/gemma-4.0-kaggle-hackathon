from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from astra.agents.base import Domain
from astra.agents.orchestrator import AnalysisPipeline
from astra.models.ollama_client import OllamaClient
from astra.services.explainability import to_explain_payload
from astra.services import multimodal

router = APIRouter()
_pipeline: AnalysisPipeline | None = None


def get_pipeline() -> AnalysisPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = AnalysisPipeline()
    return _pipeline


class AnalyzeJSONBody(BaseModel):
    text: str | None = Field(default=None, description="Primary text query")
    domain: Literal["medical", "disaster", "education", "general"] | None = Field(
        default=None, description="Optional domain override"
    )


class ExplainBody(BaseModel):
    """Repeat analysis or pass prior payload; for clients that only need explain formatting."""

    text: str | None = None
    domain: Literal["medical", "disaster", "education", "general"] | None = None


@router.get("/health")
def health() -> dict:
    ollama = OllamaClient()
    tags = ollama.health()
    return {
        "status": "ok",
        "service": "astra",
        "ollama": tags,
    }


@router.post("/analyze")
async def analyze(
    text: str | None = Form(None),
    domain: str | None = Form(None),
    image: UploadFile | None = File(None),
    audio: UploadFile | None = File(None),
) -> dict:
    image_caption: str | None = None
    transcript: str | None = None

    if image is not None and image.filename:
        raw = await image.read()
        if raw:
            try:
                image_caption = multimodal.caption_image_blip(raw)
            except Exception:
                image_caption = multimodal.describe_image_basic(raw)

    if audio is not None and audio.filename:
        raw_a = await audio.read()
        if raw_a:
            try:
                transcript = multimodal.transcribe_audio_faster_whisper(raw_a, audio.filename)
            except Exception as e:
                raise HTTPException(
                    status_code=400,
                    detail=f"Speech-to-text failed (install faster-whisper and ffmpeg): {e}",
                ) from e

    force_domain: Domain | None = None
    if domain:
        try:
            force_domain = Domain(domain)
        except ValueError as e:
            raise HTTPException(status_code=400, detail="Invalid domain") from e

    if not text and not image_caption and not transcript:
        raise HTTPException(status_code=400, detail="Provide text, image, and/or audio")

    pipe = get_pipeline()
    result = pipe.analyze(text=text, image_caption=image_caption, transcript=transcript, force_domain=force_domain)
    return to_explain_payload(result)


@router.post("/analyze/json")
def analyze_json(body: AnalyzeJSONBody) -> dict:
    if not body.text:
        raise HTTPException(status_code=400, detail="text is required for /analyze/json")
    force_domain = Domain(body.domain) if body.domain else None
    pipe = get_pipeline()
    result = pipe.analyze(text=body.text, force_domain=force_domain)
    return to_explain_payload(result)


@router.post("/explain")
def explain(body: ExplainBody) -> dict:
    if not body.text:
        raise HTTPException(status_code=400, detail="text is required")
    force_domain = Domain(body.domain) if body.domain else None
    result = get_pipeline().analyze(text=body.text, force_domain=force_domain)
    return {
        "explainability": to_explain_payload(result),
    }


@router.get("/agents/status")
def agents_status() -> dict:
    return {
        "pipeline": [
            "InputAgent (normalize multimodal)",
            "ContextAgent (FAISS RAG)",
            "ReasoningAgent (Gemma via Ollama / JSON)",
            "ValidationAgent (confidence + uncertainty)",
            "ActionAgent (actionable steps)",
        ],
    }
