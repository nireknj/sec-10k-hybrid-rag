"""Unit tests for cross-encoder abstention gate and citation verification."""

from collections.abc import Sequence

from app.generation.verifier import verify_citations
from app.models import ChunkMetadata, DocumentChunk, RetrievedChunk
from app.retrieval.reranker import rerank_and_gate


class FakeReranker:
    """Deterministic reranker returning preset scores."""

    def __init__(self, scores: list[float]) -> None:
        self._scores = scores

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        return self._scores[: len(documents)]


def _hit(cid: str, text: str, page: int) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=DocumentChunk(
            text=text,
            metadata=ChunkMetadata(
                chunk_id=cid,
                company="Apple Inc.",
                ticker="AAPL",
                fiscal_year=2024,
                section="Item 8",
                page_number=page,
                is_table=False,
            ),
        ),
        score=0.5,
        source="hybrid",
    )


def test_rerank_and_gate_abstains_below_threshold() -> None:
    cands = [_hit("a1", "Irrelevant text", 5), _hit("a2", "More noise", 6)]
    top, abstained, top_score = rerank_and_gate(
        "What is SpaceX valuation?",
        cands,
        reranker=FakeReranker([0.08, 0.03]),
        threshold=0.25,
        top_k=5,
    )
    assert abstained is True
    assert top_score == 0.08
    assert len(top) == 2


def test_rerank_and_gate_passes_above_threshold() -> None:
    cands = [_hit("a1", "Low match", 5), _hit("a2", "Apple FY24 revenue $391B", 31)]
    top, abstained, top_score = rerank_and_gate(
        "Apple FY24 revenue?",
        cands,
        reranker=FakeReranker([0.12, 0.91]),
        threshold=0.25,
        top_k=5,
    )
    assert abstained is False
    assert top_score == 0.91
    assert top[0].chunk.metadata.chunk_id == "a2"


def test_verify_citations_maps_valid_and_strips_invalid() -> None:
    hits = [
        _hit("c1", "Revenue was $391.0B.", 31),
        _hit("c2", "R&D expense was $31.4B.", 32),
    ]
    cleaned, citations, invalid = verify_citations(
        "Apple revenue was $391.0B [1] and R&D was $31.4B [2]. Fake claim [9].",
        hits,
    )
    assert "[1]" in cleaned
    assert "[2]" in cleaned
    assert "[9]" not in cleaned
    assert invalid == [9]
    assert [c.index for c in citations] == [1, 2]
    assert citations[0].page_number == 31
    assert citations[1].chunk_id == "c2"
