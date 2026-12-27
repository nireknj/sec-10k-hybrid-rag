"""v2 Table-Aware Parser: preserves tables as Markdown and never splits mid-row."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from pathlib import Path

import pymupdf

from app.models import ChunkMetadata, DocumentChunk

_ITEM_HEADER_RE = re.compile(
    r"^\s*(ITEM\s+\d+[A-Z]?\.?\s*[-—:]?\s*[A-Za-z0-9 ,&'()/]+)",
    re.IGNORECASE | re.MULTILINE,
)


def _stable_chunk_id(ticker: str, fiscal_year: int, idx: int, text: str) -> str:
    digest = hashlib.sha1(f"{ticker}:{fiscal_year}:v2:{idx}:{text[:64]}".encode()).hexdigest()[:12]
    return f"{ticker}_{fiscal_year}_v2_{idx}_{digest}"


def _clean_cell(cell: str | None) -> str:
    if cell is None:
        return ""
    return " ".join(str(cell).split()).replace("|", "\\|")


def table_rows_to_markdown(rows: Sequence[Sequence[str | None]]) -> str:
    """Convert extracted table rows into a valid GitHub-flavored Markdown table."""
    cleaned = [[_clean_cell(c) for c in row] for row in rows if any(_clean_cell(c) for c in row)]
    if not cleaned:
        return ""

    col_count = max(len(r) for r in cleaned)
    normalized = [r + [""] * (col_count - len(r)) for r in cleaned]
    non_empty_cols = [c for c in range(col_count) if any(row[c] for row in normalized)]
    if not non_empty_cols:
        return ""
    compact = [[row[c] for c in non_empty_cols] for row in normalized]
    header = compact[0]
    separator = ["---"] * len(non_empty_cols)
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for row in compact[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def split_markdown_table_by_rows(markdown_table: str, max_chars: int = 3200) -> list[str]:
    """Split an oversized Markdown table only on row boundaries, repeating the header."""
    lines = [line for line in markdown_table.splitlines() if line.strip()]
    if len(lines) <= 2 or len(markdown_table) <= max_chars:
        return [markdown_table] if lines else []

    header_block = lines[:2]
    data_rows = lines[2:]
    header_len = sum(len(h) + 1 for h in header_block)

    parts: list[str] = []
    current_rows: list[str] = []
    current_len = header_len

    for row in data_rows:
        row_len = len(row) + 1
        if current_rows and current_len + row_len > max_chars:
            parts.append("\n".join(header_block + current_rows))
            current_rows = [row]
            current_len = header_len + row_len
        else:
            current_rows.append(row)
            current_len += row_len

    if current_rows:
        parts.append("\n".join(header_block + current_rows))
    return parts


def _bbox_overlaps(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return ax0 < bx1 and ax1 > bx0 and ay0 < by1 and ay1 > by0


def _detect_section(text: str, current_section: str) -> str:
    match = _ITEM_HEADER_RE.search(text)
    if match:
        candidate = " ".join(match.group(1).split())
        if len(candidate) <= 100:
            return candidate
    return current_section


def _chunk_prose(text: str, max_words: int = 380, overlap_words: int = 50) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    if not paragraphs:
        return []

    chunks: list[str] = []
    current_words: list[str] = []
    for para in paragraphs:
        p_words = para.split()
        if current_words and len(current_words) + len(p_words) > max_words:
            chunks.append(" ".join(current_words))
            current_words = current_words[-overlap_words:] if overlap_words > 0 else []
        current_words.extend(p_words)
    if current_words:
        chunks.append(" ".join(current_words))
    return chunks


def parse_pdf_table_aware(
    pdf_path: Path,
    company: str,
    ticker: str,
    fiscal_year: int,
    max_table_chars: int = 3200,
) -> list[DocumentChunk]:
    """Parse a 10-K PDF, keeping Markdown tables intact and tracking section/page metadata."""
    doc = pymupdf.open(str(pdf_path))
    chunks: list[DocumentChunk] = []
    current_section = "General"
    chunk_idx = 0

    try:
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            page_num = page_idx + 1

            table_bboxes: list[tuple[float, float, float, float]] = []
            table_finder = page.find_tables()
            extracted_tables = list(table_finder.tables) if table_finder else []

            for tbl in extracted_tables:
                bbox = tuple(float(v) for v in tbl.bbox)
                if len(bbox) == 4:
                    table_bboxes.append((bbox[0], bbox[1], bbox[2], bbox[3]))

            # Extract prose blocks outside table bounding boxes
            blocks = page.get_text("blocks")
            prose_parts: list[str] = []
            for block in blocks:
                bx0, by0, bx1, by1, btext, *_ = block
                if not isinstance(btext, str) or not btext.strip():
                    continue
                if any(_bbox_overlaps((bx0, by0, bx1, by1), tb) for tb in table_bboxes):
                    continue
                prose_parts.append(btext.strip())

            page_prose = "\n\n".join(prose_parts)
            current_section = _detect_section(page_prose, current_section)

            for prose_chunk in _chunk_prose(page_prose):
                chunks.append(
                    DocumentChunk(
                        text=prose_chunk,
                        metadata=ChunkMetadata(
                            chunk_id=_stable_chunk_id(ticker, fiscal_year, chunk_idx, prose_chunk),
                            company=company,
                            ticker=ticker,
                            fiscal_year=fiscal_year,
                            section=current_section,
                            page_number=page_num,
                            is_table=False,
                        ),
                    )
                )
                chunk_idx += 1

            for tbl in extracted_tables:
                md_table = table_rows_to_markdown(tbl.extract())
                if not md_table:
                    continue
                for table_part in split_markdown_table_by_rows(md_table, max_chars=max_table_chars):
                    contextualized = (
                        f"[Table | {company} ({ticker}) FY{fiscal_year} | "
                        f"{current_section} | Page {page_num}]\n{table_part}"
                    )
                    chunks.append(
                        DocumentChunk(
                            text=contextualized,
                            metadata=ChunkMetadata(
                                chunk_id=_stable_chunk_id(
                                    ticker, fiscal_year, chunk_idx, contextualized
                                ),
                                company=company,
                                ticker=ticker,
                                fiscal_year=fiscal_year,
                                section=current_section,
                                page_number=page_num,
                                is_table=True,
                            ),
                        )
                    )
                    chunk_idx += 1
    finally:
        doc.close()

    return chunks
