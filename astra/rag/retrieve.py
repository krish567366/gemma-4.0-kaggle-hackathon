from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import faiss  # type: ignore
import numpy as np
from sentence_transformers import SentenceTransformer

from astra.config import settings


@dataclass
class RetrievalHit:
    text: str
    source_path: str
    domain: str
    score: float
    chunk_id: int = 0


class Retriever:
    def __init__(
        self,
        index_dir: Path | None = None,
        embedding_model_name: str | None = None,
        top_k: int | None = None,
    ) -> None:
        self.index_dir = index_dir or settings.rag_index_dir
        self.embedding_model_name = embedding_model_name or settings.embedding_model_name
        self.top_k = top_k or settings.retrieve_top_k
        self._model: SentenceTransformer | None = None
        self._index: faiss.Index | None = None
        self._metadata: list[dict] | None = None

    def _ensure_loaded(self) -> None:
        if self._index is not None and self._metadata is not None:
            return
        index_path = self.index_dir / "index.faiss"
        meta_path = self.index_dir / "metadata.json"
        if not index_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(
                f"RAG index missing. Run: python -m astra.rag.embed "
                f"(expected {index_path} and {meta_path})"
            )
        self._index = faiss.read_index(str(index_path))
        self._metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        stored = (self.index_dir / "embedding_model.txt").read_text(encoding="utf-8").strip()
        if stored and stored != self.embedding_model_name:
            self.embedding_model_name = stored
        self._model = SentenceTransformer(self.embedding_model_name)

    def retrieve(self, query: str, domain_filter: str | None = None) -> list[RetrievalHit]:
        self._ensure_loaded()
        assert self._model is not None and self._index is not None and self._metadata is not None

        q = self._model.encode([query], convert_to_numpy=True).astype(np.float32)
        faiss.normalize_L2(q)
        fetch_k = min(max(self.top_k * 8, self.top_k), self._index.ntotal)
        scores, indices = self._index.search(q, fetch_k)

        candidates: list[RetrievalHit] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            row = self._metadata[idx]
            candidates.append(
                RetrievalHit(
                    text=row["text"],
                    source_path=row["source_path"],
                    domain=row["domain"],
                    score=float(score),
                    chunk_id=int(row.get("chunk_id", 0)),
                )
            )

        if domain_filter:
            primary = [c for c in candidates if c.domain == domain_filter]
            secondary = [c for c in candidates if c.domain != domain_filter]
            ordered = primary + secondary
        else:
            ordered = candidates

        seen: set[tuple[str, int]] = set()
        hits: list[RetrievalHit] = []
        for c in ordered:
            key = (c.source_path, c.chunk_id)
            if key in seen:
                continue
            seen.add(key)
            hits.append(c)
            if len(hits) >= self.top_k:
                break
        return hits
