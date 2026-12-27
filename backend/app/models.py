"""Shared Pydantic data models across ingestion, retrieval, generation, and API."""

from typing import Literal

from pydantic import BaseModel, Field

PipelineVersion = Literal["v1", "v2", "v3", "v4"]


class ChunkMetadata(BaseModel):
    """Metadata attached to every indexed chunk."""

    chunk_id: str
    company: str
    ticker: str
    fiscal_year: int
    section: str = "General"
    page_number: int
    is_table: bool = False


class DocumentChunk(BaseModel):
    """Parsed text or Markdown table chunk with provenance metadata."""

    text: str
    metadata: ChunkMetadata


class RetrievedChunk(BaseModel):
    """A retrieved chunk with its similarity or reranker score."""

    chunk: DocumentChunk
    score: float
    source: Literal["dense", "sparse", "hybrid", "reranked"]


class Citation(BaseModel):
    """Verified inline citation mapped back to a retrieved chunk."""

    index: int = Field(..., ge=1)
    chunk_id: str
    company: str
    ticker: str
    fiscal_year: int
    section: str
    page_number: int
    snippet: str
    is_table: bool = False


class QueryRequest(BaseModel):
    """Incoming query payload for the RAG endpoint."""

    query: str = Field(..., min_length=1, max_length=1000)
    ticker: str | None = None
    fiscal_year: int | None = None
    pipeline_version: PipelineVersion = "v4"


class QueryResponse(BaseModel):
    """Non-streaming response payload (used in eval and tests)."""

    answer: str
    abstained: bool
    citations: list[Citation]
    latency_ms: float
    top_rerank_score: float | None = None
