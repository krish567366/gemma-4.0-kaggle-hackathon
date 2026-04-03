"""
Build offline FAISS index from `data/` markdown files.

Usage:
  python -m astra.rag.embed

Requires one-time model download for the embedding model; runs fully offline afterward.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import faiss  # type: ignore
import numpy as np
from sentence_transformers import SentenceTransformer

from astra.config import settings
from astra.rag.schema import ChunkRecord


def _domain_from_path(rel: str) -> str:
    parts = Path(rel).parts
    if parts:
        return parts[0]
    return "general"


def _chunk_text(text: str, max_chars: int = 900, overlap: int = 120) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return [text] if text else []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - overlap if end - overlap > start else end
    return chunks


def load_markdown_files(data_dir: Path) -> list[ChunkRecord]:
    records: list[ChunkRecord] = []
    for path in sorted(data_dir.rglob("*.md")):
        rel = str(path.relative_to(data_dir))
        domain = _domain_from_path(rel)
        raw = path.read_text(encoding="utf-8")
        for i, chunk in enumerate(_chunk_text(raw)):
            records.append(
                ChunkRecord(text=chunk, source_path=rel, domain=domain, chunk_id=i)
            )
    return records


def main() -> None:
    data_dir = settings.data_dir
    out_dir = settings.rag_index_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_markdown_files(data_dir)
    if not records:
        raise SystemExit(f"No markdown chunks found under {data_dir}")

    model = SentenceTransformer(settings.embedding_model_name)
    texts = [r.text for r in records]
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    embeddings = embeddings.astype(np.float32)
    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, str(out_dir / "index.faiss"))
    meta = [
        {
            "text": r.text,
            "source_path": r.source_path,
            "domain": r.domain,
            "chunk_id": r.chunk_id,
        }
        for r in records
    ]
    (out_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "embedding_model.txt").write_text(settings.embedding_model_name, encoding="utf-8")

    print(f"Indexed {len(records)} chunks -> {out_dir}")


if __name__ == "__main__":
    main()
