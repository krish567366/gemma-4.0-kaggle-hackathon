from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from astra.agents.orchestrator import AnalysisPipeline
from astra.models.ollama_client import GenerateResult, OllamaClient
from astra.rag.embed import load_markdown_files, main as embed_main
from astra.rag.retrieve import Retriever


def test_load_chunks(tmp_path: Path):
    d = tmp_path / "medical"
    d.mkdir(parents=True)
    (d / "x.md").write_text("# T\n\nHello world. " * 20, encoding="utf-8")
    chunks = load_markdown_files(tmp_path)
    assert chunks


def test_pipeline_mocked_ollama(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data = tmp_path / "data" / "medical"
    data.mkdir(parents=True)
    (data / "note.md").write_text(
        "# First aid\n\nIf bleeding, apply direct pressure.\n",
        encoding="utf-8",
    )
    index_dir = tmp_path / "rag_index"

    monkeypatch.setattr(
        "astra.rag.embed.settings",
        SimpleNamespace(
            data_dir=tmp_path / "data",
            rag_index_dir=index_dir,
            embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
        ),
    )
    embed_main()

    retriever = Retriever(index_dir=index_dir, top_k=3)

    fake_json = json.dumps(
        {
            "decision": "Apply direct pressure",
            "reasoning_summary": "Retrieved context mentions bleeding.",
            "confidence": 0.72,
            "suggested_next_steps": ["Cover with dressing", "Seek care if severe"],
            "uncertainty_notes": "",
        }
    )

    with patch.object(OllamaClient, "generate", return_value=GenerateResult(fake_json, "gemma:7b", True)):
        pipe = AnalysisPipeline(retriever=retriever)
        out = pipe.analyze(text="My arm is bleeding heavily")

    assert out.decision
    assert out.confidence > 0
    assert out.suggested_next_steps
    assert out.retrieved_context


@pytest.mark.integration
def test_health_endpoint():
    from fastapi.testclient import TestClient
    from astra.main import app

    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json().get("status") == "ok"
