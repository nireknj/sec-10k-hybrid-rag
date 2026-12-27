"""Dense embedding and Qdrant vector store wrapper."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any, Protocol

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Condition,
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.config import settings
from app.models import ChunkMetadata, DocumentChunk, RetrievedChunk


class TextEmbedder(Protocol):
    """Protocol for dense text embedders."""

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


class FastEmbedder:
    """Lazy-loaded FastEmbed wrapper for BAAI/bge-small-en-v1.5."""

    def __init__(self, model_name: str | None = None, dim: int = 384) -> None:
        self._model_name = model_name or settings.embedding_model
        self._dim = dim
        self._model: object | None = None

    @property
    def dimension(self) -> int:
        return self._dim

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                import onnxruntime as ort

                if hasattr(ort, "preload_dlls"):
                    ort.preload_dlls()
            except Exception:
                pass

            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self._model_name)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        return [[float(x) for x in vec.tolist()] for vec in model.embed(list(texts))]

    def embed_query(self, query: str) -> list[float]:
        model = self._get_model()
        vectors = list(model.query_embed(query))
        return [float(x) for x in vectors[0].tolist()]


def _build_qdrant_filter(ticker: str | None, fiscal_year: int | None) -> Filter | None:
    conditions: list[Condition] = []
    if ticker is not None:
        conditions.append(FieldCondition(key="ticker", match=MatchValue(value=ticker.upper())))
    if fiscal_year is not None:
        conditions.append(FieldCondition(key="fiscal_year", match=MatchValue(value=fiscal_year)))
    if not conditions:
        return None
    return Filter(must=conditions)


_SHARED_CLIENT: QdrantClient | None = None


def get_qdrant_client() -> QdrantClient:
    """Return a shared QdrantClient instance (avoids local file lock conflicts)."""
    global _SHARED_CLIENT
    if _SHARED_CLIENT is None:
        if settings.qdrant_url:
            _SHARED_CLIENT = QdrantClient(url=settings.qdrant_url)
        else:
            _SHARED_CLIENT = QdrantClient(path=settings.qdrant_path)
    return _SHARED_CLIENT


class QdrantDenseStore:
    """Dense vector index backed by Qdrant (local embedded, in-memory, or server)."""

    def __init__(
        self,
        collection_name: str,
        embedder: TextEmbedder | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self.collection_name = collection_name
        self.embedder: TextEmbedder = embedder or FastEmbedder()
        self.client = client if client is not None else get_qdrant_client()

    def ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.embedder.dimension,
                    distance=Distance.COSINE,
                ),
            )

    def index_chunks(self, chunks: Sequence[DocumentChunk], batch_size: int = 64) -> int:
        if not chunks:
            return 0
        self.ensure_collection()
        total = 0
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            vectors = self.embedder.embed_documents([c.text for c in batch])
            points = [
                PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.metadata.chunk_id)),
                    vector=vec,
                    payload={"text": chunk.text, **chunk.metadata.model_dump()},
                )
                for chunk, vec in zip(batch, vectors, strict=True)
            ]
            self.client.upsert(collection_name=self.collection_name, points=points)
            total += len(points)
        return total

    def search(
        self,
        query: str,
        top_k: int = 5,
        ticker: str | None = None,
        fiscal_year: int | None = None,
    ) -> list[RetrievedChunk]:
        if not self.client.collection_exists(self.collection_name):
            return []
        query_vec = self.embedder.embed_query(query)
        q_filter = _build_qdrant_filter(ticker=ticker, fiscal_year=fiscal_year)
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            query_filter=q_filter,
            limit=top_k,
            with_payload=True,
        )
        results: list[RetrievedChunk] = []
        for point in response.points:
            payload = point.payload or {}
            metadata = ChunkMetadata(
                chunk_id=str(payload.get("chunk_id", point.id)),
                company=str(payload.get("company", "")),
                ticker=str(payload.get("ticker", "")),
                fiscal_year=int(payload.get("fiscal_year", 0)),
                section=str(payload.get("section", "General")),
                page_number=int(payload.get("page_number", 1)),
                is_table=bool(payload.get("is_table", False)),
            )
            results.append(
                RetrievedChunk(
                    chunk=DocumentChunk(text=str(payload.get("text", "")), metadata=metadata),
                    score=float(point.score),
                    source="dense",
                )
            )
        return results
