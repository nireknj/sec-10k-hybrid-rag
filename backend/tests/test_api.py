"""FastAPI TestClient tests for health, sync query, and SSE streaming."""

from collections.abc import Iterator, Sequence

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.generation.llm import GenerationResult
from app.generation.prompts import SYSTEM_PROMPT
from app.main import app, get_pipeline
from app.models import ChunkMetadata, DocumentChunk
from app.pipeline import RagPipeline
from app.retrieval.dense import QdrantDenseStore
from app.retrieval.sparse import BM25Index


class _MockEmbedder:
    @property
    def dimension(self) -> int:
        return 2

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0, 0.5] for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        return [1.0, 0.5]


class _MockReranker:
    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if "spacex" in query.lower():
            return [0.05 for _ in documents]
        return [0.92 for _ in documents]


class _MockLLM:
    def generate(self, prompt: str, system_prompt: str = SYSTEM_PROMPT) -> GenerationResult:
        return GenerationResult(
            text="NVIDIA revenue was $215,938M in FY2026 [1].",
            input_tokens=100,
            output_tokens=15,
        )

    def stream_generate(
        self, prompt: str, system_prompt: str = SYSTEM_PROMPT
    ) -> Iterator[str]:
        yield "NVIDIA revenue was "
        yield "$215,938M in FY2026 [1]."


def _build_test_pipeline() -> RagPipeline:
    chunk = DocumentChunk(
        text="| Revenue | $215,938 |",
        metadata=ChunkMetadata(
            chunk_id="nvda_rev_1",
            company="NVIDIA Corporation",
            ticker="NVDA",
            fiscal_year=2026,
            section="Item 7",
            page_number=76,
            is_table=True,
        ),
    )
    q_client = QdrantClient(":memory:")
    emb = _MockEmbedder()
    s1 = QdrantDenseStore("t_v1", embedder=emb, client=q_client)
    s2 = QdrantDenseStore("t_v2", embedder=emb, client=q_client)
    s1.index_chunks([chunk])
    s2.index_chunks([chunk])
    bm25 = BM25Index([chunk])
    return RagPipeline(
        store_v1=s1,
        store_v2=s2,
        bm25_v2=bm25,
        reranker=_MockReranker(),
        llm=_MockLLM(),
        abstention_threshold=0.25,
    )


def test_health_endpoint() -> None:
    client = TestClient(app)
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_query_sync_and_stream_sse() -> None:
    pipeline = _build_test_pipeline()
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    try:
        client = TestClient(app)
        res = client.post("/api/query", json={"query": "NVIDIA FY2026 revenue"})
        assert res.status_code == 200
        data = res.json()
        assert data["abstained"] is False
        assert data["citations"][0]["page_number"] == 76

        # Unanswerable abstention check
        res_abs = client.post("/api/query", json={"query": "SpaceX valuation?"})
        assert res_abs.status_code == 200
        assert res_abs.json()["abstained"] is True

        # SSE stream check
        stream_res = client.post(
            "/api/query/stream",
            json={"query": "NVIDIA FY2026 revenue"},
        )
        assert stream_res.status_code == 200
        body = stream_res.text
        assert "event: metadata" in body
        assert "event: token" in body
        assert "event: citations" in body
        assert "event: done" in body
    finally:
        app.dependency_overrides.clear()
