"""Unit tests for BM25 sparse search, RRF fusion, and metadata filter extraction."""

from collections.abc import Sequence
from typing import Any

from app.generation.llm import GenerationResult
from app.models import ChunkMetadata, DocumentChunk, RetrievedChunk
from app.pipeline import RagPipeline
from app.retrieval.hybrid import extract_query_filters, reciprocal_rank_fusion
from app.retrieval.sparse import BM25Index


def _make_chunk(cid: str, text: str, ticker: str = "NVDA", year: int = 2025) -> DocumentChunk:
    return DocumentChunk(
        text=text,
        metadata=ChunkMetadata(
            chunk_id=cid,
            company="NVIDIA Corporation",
            ticker=ticker,
            fiscal_year=year,
            section="Item 7",
            page_number=10,
            is_table=False,
        ),
    )


def test_extract_query_filters() -> None:
    assert extract_query_filters("What was NVIDIA revenue in FY2025?") == ("NVDA", 2025)
    assert extract_query_filters("Compare Apple and Microsoft revenue in 2024") == (None, 2024)
    assert extract_query_filters("Compare NVIDIA 2024 vs 2025 R&D spend") == ("NVDA", None)


def test_bm25_search_and_filter() -> None:
    chunks = [
        _make_chunk("c1", "NVIDIA Data Center revenue was $115.2 billion in FY2025.", "NVDA", 2025),
        _make_chunk("c2", "Apple Services revenue reached $96.2 billion in FY2024.", "AAPL", 2024),
        _make_chunk("c3", "Microsoft Cloud grew strongly in FY2025.", "MSFT", 2025),
        _make_chunk("c4", "Apple iPhone sales remained resilient in FY2024.", "AAPL", 2024),
    ]
    index = BM25Index(chunks)
    hits = index.search("Data Center revenue", top_k=5, ticker="NVDA", fiscal_year=2025)
    assert len(hits) == 1
    assert hits[0].chunk.metadata.chunk_id == "c1"


def test_reciprocal_rank_fusion_merges_and_boosts_overlap() -> None:
    c1 = _make_chunk("c1", "Chunk 1")
    c2 = _make_chunk("c2", "Chunk 2")
    c3 = _make_chunk("c3", "Chunk 3")

    dense = [
        RetrievedChunk(chunk=c2, score=0.9, source="dense"),
        RetrievedChunk(chunk=c1, score=0.8, source="dense"),
    ]
    sparse = [
        RetrievedChunk(chunk=c1, score=12.0, source="sparse"),
        RetrievedChunk(chunk=c3, score=8.0, source="sparse"),
    ]
    fused = reciprocal_rank_fusion(dense, sparse, k=60, top_k=3)
    # c1 appears in both lists (rank 2 + rank 1) so it must rank #1
    assert [h.chunk.metadata.chunk_id for h in fused] == ["c1", "c2", "c3"]
    assert all(h.source == "hybrid" for h in fused)


class _StubStore:
    def __init__(self, chunks: Sequence[DocumentChunk]) -> None:
        self._chunks = list(chunks)

    def search(
        self,
        query: str,
        top_k: int = 5,
        ticker: str | None = None,
        fiscal_year: int | None = None,
    ) -> list[RetrievedChunk]:
        out = [
            RetrievedChunk(chunk=c, score=0.9, source="dense")
            for c in self._chunks
            if (ticker is None or c.metadata.ticker == ticker)
            and (fiscal_year is None or c.metadata.fiscal_year == fiscal_year)
        ]
        return out[:top_k]


class _StubReranker:
    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        return [0.95 for _ in documents]


class _StubLLM:
    def generate(self, prompt: str, system_prompt: str = "") -> GenerationResult:
        return GenerationResult(text="OK [1]", input_tokens=1, output_tokens=1)

    def stream_generate(self, prompt: str, system_prompt: str = "") -> Any:
        return iter(["OK [1]"])


def test_pipeline_relaxes_auto_year_filter_on_empty_hits() -> None:
    chunks = [
        _make_chunk("nvda_2025", "Total revenue FY2024 was $60,922 million.", "NVDA", 2025),
    ]
    store = _StubStore(chunks)
    pipeline = RagPipeline(
        store_v1=store,  # type: ignore[arg-type]
        store_v2=store,  # type: ignore[arg-type]
        bm25_v2=BM25Index(chunks),
        reranker=_StubReranker(),
        llm=_StubLLM(),
    )
    # Auto-extracted FY2024 has no 2024 filing, so it falls back to FY2025 comparative tables.
    trace = pipeline.retrieve("What was NVIDIA's total revenue in FY2024?", version="v4")
    assert not trace.abstained
    assert len(trace.hits) == 1
    assert trace.hits[0].chunk.metadata.chunk_id == "nvda_2025"

    # Explicit user filter must stay strict and abstain when no 2024 filing is indexed.
    strict_trace = pipeline.retrieve(
        "What was NVIDIA's total revenue in FY2024?",
        version="v4",
        fiscal_year=2024,
    )
    assert strict_trace.abstained
    assert strict_trace.hits == []
