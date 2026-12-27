"""FastAPI backend with Server-Sent Events (SSE) for SEC 10-K Hybrid RAG."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app.config import settings
from app.generation.verifier import verify_citations
from app.ingestion.index_all import build_indexes
from app.models import QueryRequest, QueryResponse
from app.pipeline import RagPipeline
from app.retrieval.dense import QdrantDenseStore, get_qdrant_client
from app.retrieval.reranker import ABSTENTION_MESSAGE
from app.retrieval.sparse import BM25Index

app = FastAPI(
    title="SEC 10-K Hybrid RAG API",
    version="0.1.0",
    description="Hybrid BM25 + Qdrant RRF + Cross-Encoder Reranking with verifiable citations.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_pipeline() -> RagPipeline:
    """Build and cache the singleton RagPipeline."""
    _, chunks_v2 = build_indexes()
    q_client = get_qdrant_client()
    store_v1 = QdrantDenseStore(collection_name=settings.collection_v1, client=q_client)
    store_v2 = QdrantDenseStore(collection_name=settings.collection_v2, client=q_client)
    bm25_v2 = BM25Index(chunks_v2)
    return RagPipeline(store_v1=store_v1, store_v2=store_v2, bm25_v2=bm25_v2)


PipelineDep = Annotated[RagPipeline, Depends(get_pipeline)]


def _sse_event(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Liveness and configuration summary."""
    return {
        "status": "ok",
        "model": settings.gemini_model,
        "reranker": settings.reranker_model,
        "abstention_threshold": settings.abstention_threshold,
    }


@app.get("/api/filings")
def list_filings() -> dict[str, Any]:
    """Return indexed SEC 10-K filings from manifest.json."""
    manifest_path = Path(settings.filings_dir) / "manifest.json"
    if not manifest_path.exists():
        return {"filings": []}
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    filings = [
        {
            "company": f["company"],
            "ticker": f["ticker"],
            "fiscal_year": f["fiscal_year"],
            "filing_date": f["filing_date"],
        }
        for f in raw
    ]
    return {"filings": filings}


@app.post("/api/query", response_model=QueryResponse)
def query_sync(req: QueryRequest, pipeline: PipelineDep) -> QueryResponse:
    """Synchronous RAG endpoint."""
    resp, _, _, _ = pipeline.run(
        req.query,
        version=req.pipeline_version,
        ticker=req.ticker,
        fiscal_year=req.fiscal_year,
    )
    return resp


@app.post("/api/query/stream")
def query_stream(req: QueryRequest, pipeline: PipelineDep) -> StreamingResponse:
    """SSE streaming endpoint emitting metadata, token, citations, and done events."""

    def event_generator() -> Iterator[str]:
        t0 = time.perf_counter()
        trace = pipeline.retrieve(
            req.query,
            version=req.pipeline_version,
            ticker=req.ticker,
            fiscal_year=req.fiscal_year,
        )
        yield _sse_event(
            "metadata",
            {
                "abstained": trace.abstained,
                "top_rerank_score": trace.top_rerank_score,
                "retrieval_ms": round(trace.retrieval_ms, 1),
                "pipeline_version": req.pipeline_version,
            },
        )

        token_iter, _ = pipeline.stream_tokens(req.query, trace)
        chunks_out: list[str] = []
        for tok in token_iter:
            chunks_out.append(tok)
            yield _sse_event("token", {"text": tok})

        full_answer = "".join(chunks_out)
        if trace.abstained or not trace.hits:
            yield _sse_event(
                "citations",
                {
                    "citations": [],
                    "cleaned_answer": ABSTENTION_MESSAGE,
                    "abstained": True,
                    "invalid_ids": [],
                },
            )
        else:
            cleaned, citations, invalid_ids = verify_citations(full_answer, trace.hits)
            llm_abstained = ABSTENTION_MESSAGE.lower() in cleaned.lower()
            yield _sse_event(
                "citations",
                {
                    "citations": [] if llm_abstained else [c.model_dump() for c in citations],
                    "cleaned_answer": cleaned,
                    "abstained": llm_abstained,
                    "invalid_ids": invalid_ids,
                },
            )

        total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        yield _sse_event("done", {"latency_ms": total_ms})

    return StreamingResponse(event_generator(), media_type="text/event-stream")
