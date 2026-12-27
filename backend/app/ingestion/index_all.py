"""Parse downloaded SEC 10-K PDFs (v1 & v2), cache chunks, and index into Qdrant."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from app.config import settings
from app.ingestion.naive_chunker import chunk_pdf_naive
from app.ingestion.table_parser import parse_pdf_table_aware
from app.models import DocumentChunk
from app.retrieval.dense import QdrantDenseStore, get_qdrant_client

logger = logging.getLogger(__name__)


def load_or_parse_chunks(
    manifest_path: Path,
    cache_v1_path: Path,
    cache_v2_path: Path,
) -> tuple[list[DocumentChunk], list[DocumentChunk]]:
    """Load cached v1/v2 chunks if present, otherwise parse all PDFs in manifest."""
    if cache_v1_path.exists() and cache_v2_path.exists():
        v1_raw = json.loads(cache_v1_path.read_text(encoding="utf-8"))
        v2_raw = json.loads(cache_v2_path.read_text(encoding="utf-8"))
        return (
            [DocumentChunk.model_validate(item) for item in v1_raw],
            [DocumentChunk.model_validate(item) for item in v2_raw],
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    chunks_v1: list[DocumentChunk] = []
    chunks_v2: list[DocumentChunk] = []

    for entry in manifest:
        raw_pdf_path = Path(entry["pdf_path"])
        pdf_path = (
            raw_pdf_path
            if raw_pdf_path.exists()
            else manifest_path.parent / raw_pdf_path.name
        )
        company = str(entry["company"])
        ticker = str(entry["ticker"])
        fiscal_year = int(entry["fiscal_year"])
        logger.info("Parsing %s (%s FY%d)...", pdf_path.name, ticker, fiscal_year)

        c1 = chunk_pdf_naive(pdf_path, company=company, ticker=ticker, fiscal_year=fiscal_year)
        c2 = parse_pdf_table_aware(
            pdf_path, company=company, ticker=ticker, fiscal_year=fiscal_year
        )
        table_count = sum(1 for c in c2 if c.metadata.is_table)
        logger.info(
            "  -> v1: %d chunks | v2: %d chunks (%d tables)",
            len(c1),
            len(c2),
            table_count,
        )
        chunks_v1.extend(c1)
        chunks_v2.extend(c2)

    cache_v1_path.write_text(
        json.dumps([c.model_dump() for c in chunks_v1]),
        encoding="utf-8",
    )
    cache_v2_path.write_text(
        json.dumps([c.model_dump() for c in chunks_v2]),
        encoding="utf-8",
    )
    return chunks_v1, chunks_v2


def build_indexes() -> tuple[list[DocumentChunk], list[DocumentChunk]]:
    """Ensure chunks are cached and indexed in Qdrant."""
    filings_dir = Path(settings.filings_dir)
    data_dir = filings_dir.parent
    manifest_path = filings_dir / "manifest.json"
    cache_v1 = data_dir / "chunks_v1.json"
    cache_v2 = data_dir / "chunks_v2.json"

    chunks_v1, chunks_v2 = load_or_parse_chunks(manifest_path, cache_v1, cache_v2)

    client = get_qdrant_client()
    store_v1 = QdrantDenseStore(collection_name=settings.collection_v1, client=client)
    if not store_v1.client.collection_exists(settings.collection_v1):
        logger.info("Indexing %d v1 chunks into Qdrant...", len(chunks_v1))
        store_v1.index_chunks(chunks_v1)

    store_v2 = QdrantDenseStore(collection_name=settings.collection_v2, client=client)
    if not store_v2.client.collection_exists(settings.collection_v2):
        logger.info("Indexing %d v2 chunks into Qdrant...", len(chunks_v2))
        store_v2.index_chunks(chunks_v2)

    return chunks_v1, chunks_v2


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    v1, v2 = build_indexes()
    print(f"Ready: v1={len(v1)} chunks, v2={len(v2)} chunks")
