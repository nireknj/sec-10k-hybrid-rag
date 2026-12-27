"""Unit tests for QdrantDenseStore indexing and metadata filtering."""

from collections.abc import Sequence

from qdrant_client import QdrantClient

from app.models import ChunkMetadata, DocumentChunk
from app.retrieval.dense import QdrantDenseStore


class FakeEmbedder:
    """Deterministic bag-of-keywords embedder for unit tests."""

    @property
    def dimension(self) -> int:
        return 4

    def _encode(self, text: str) -> list[float]:
        lower = text.lower()
        return [
            1.0 if "revenue" in lower else 0.1,
            1.0 if "nvidia" in lower else 0.1,
            1.0 if "apple" in lower else 0.1,
            1.0 if "risk" in lower else 0.1,
        ]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)


def test_qdrant_dense_store_index_and_filter() -> None:
    client = QdrantClient(":memory:")
    store = QdrantDenseStore(
        collection_name="test_collection",
        embedder=FakeEmbedder(),
        client=client,
    )
    chunks = [
        DocumentChunk(
            text="NVIDIA revenue reached $130.5B in FY2025.",
            metadata=ChunkMetadata(
                chunk_id="nvda_1",
                company="NVIDIA Corporation",
                ticker="NVDA",
                fiscal_year=2025,
                section="Item 7",
                page_number=42,
                is_table=False,
            ),
        ),
        DocumentChunk(
            text="Apple revenue from Services grew in FY2024.",
            metadata=ChunkMetadata(
                chunk_id="aapl_1",
                company="Apple Inc.",
                ticker="AAPL",
                fiscal_year=2024,
                section="Item 7",
                page_number=28,
                is_table=False,
            ),
        ),
    ]
    assert store.index_chunks(chunks) == 2

    all_hits = store.search("revenue", top_k=2)
    assert len(all_hits) == 2

    filtered = store.search("revenue", top_k=2, ticker="AAPL", fiscal_year=2024)
    assert len(filtered) == 1
    assert filtered[0].chunk.metadata.chunk_id == "aapl_1"
