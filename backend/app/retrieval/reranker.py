"""Cross-encoder reranker and confidence-based abstention gate."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Protocol

from app.config import settings
from app.models import RetrievedChunk

ABSTENTION_MESSAGE = "I cannot verify this from the indexed filings."


class Reranker(Protocol):
    """Protocol for cross-encoder rerankers."""

    def score(self, query: str, documents: Sequence[str]) -> list[float]: ...


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


class FastEmbedReranker:
    """Lazy-loaded FastEmbed cross-encoder wrapper for BAAI/bge-reranker-v2-m3."""

    def __init__(self, model_name: str | None = None) -> None:
        self._model_name = model_name or settings.reranker_model
        self._model: Any | None = None

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                import onnxruntime as ort

                if hasattr(ort, "preload_dlls"):
                    ort.preload_dlls()
            except Exception:
                pass

            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._model = TextCrossEncoder(model_name=self._model_name)
        return self._model

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        model = self._get_model()
        raw_scores = list(model.rerank(query, list(documents)))
        # Normalize logits to [0, 1] when raw scores fall outside [0, 1]
        return [_sigmoid(float(s)) if (s < 0.0 or s > 1.0) else float(s) for s in raw_scores]


def rerank_and_gate(
    query: str,
    candidates: Sequence[RetrievedChunk],
    reranker: Reranker,
    threshold: float | None = None,
    top_k: int = 5,
) -> tuple[list[RetrievedChunk], bool, float]:
    """Rerank candidates and abstain if top score falls below threshold."""
    if not candidates:
        return [], True, 0.0

    cutoff = settings.abstention_threshold if threshold is None else threshold
    scores = reranker.score(query, [c.chunk.text for c in candidates])
    reranked = [
        RetrievedChunk(chunk=cand.chunk, score=float(score), source="reranked")
        for cand, score in zip(candidates, scores, strict=True)
    ]
    reranked.sort(key=lambda item: item.score, reverse=True)
    top_hits = reranked[:top_k]
    top_score = top_hits[0].score if top_hits else 0.0
    abstained = top_score < cutoff
    return top_hits, abstained, top_score
