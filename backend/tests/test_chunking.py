"""Unit tests for v1 naive chunker and v2 table-aware parser."""

from pathlib import Path

import pymupdf

from app.ingestion.naive_chunker import chunk_pdf_naive
from app.ingestion.table_parser import (
    parse_pdf_table_aware,
    split_markdown_table_by_rows,
    table_rows_to_markdown,
)


def _create_sample_10k_pdf(pdf_path: Path) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text(
        (50, 60),
        "ITEM 7. Management's Discussion and Analysis\n\n"
        "NVIDIA Corporation achieved record revenue growth in fiscal 2025.",
        fontsize=11,
    )
    # Draw a 3x3 bordered table so PyMuPDF find_tables() detects it reliably
    x0, y0, col_w, row_h = 50, 140, 140, 25
    rows = [
        ["Metric ($M)", "FY2025", "FY2024"],
        ["Revenue", "130,497", "60,922"],
        ["Gross Profit", "97,858", "44,301"],
    ]
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            rect = pymupdf.Rect(
                x0 + c_idx * col_w,
                y0 + r_idx * row_h,
                x0 + (c_idx + 1) * col_w,
                y0 + (r_idx + 1) * row_h,
            )
            page.draw_rect(rect)
            page.insert_text((rect.x0 + 6, rect.y0 + 17), val, fontsize=10)
    doc.save(str(pdf_path))
    doc.close()


def test_table_rows_to_markdown() -> None:
    md = table_rows_to_markdown([["Metric", "FY25"], ["Revenue", "130,497"]])
    assert "| Metric | FY25 |" in md
    assert "| --- | --- |" in md
    assert "| Revenue | 130,497 |" in md


def test_split_markdown_table_never_splits_mid_row() -> None:
    rows = [["Item", "Value"]] + [[f"Row {i}", f"${i * 100}"] for i in range(1, 25)]
    md = table_rows_to_markdown(rows)
    parts = split_markdown_table_by_rows(md, max_chars=220)
    assert len(parts) > 1
    for part in parts:
        lines = part.splitlines()
        assert lines[0] == "| Item | Value |"
        assert lines[1] == "| --- | --- |"
        for line in lines[2:]:
            assert line.startswith("| ") and line.endswith(" |")


def test_v1_and_v2_pdf_parsing(tmp_path: Path) -> None:
    pdf_path = tmp_path / "NVDA_sample.pdf"
    _create_sample_10k_pdf(pdf_path)

    v1_chunks = chunk_pdf_naive(
        pdf_path, company="NVIDIA Corporation", ticker="NVDA", fiscal_year=2025
    )
    assert len(v1_chunks) >= 1
    assert all(not c.metadata.is_table for c in v1_chunks)

    v2_chunks = parse_pdf_table_aware(
        pdf_path, company="NVIDIA Corporation", ticker="NVDA", fiscal_year=2025
    )
    table_chunks = [c for c in v2_chunks if c.metadata.is_table]
    assert len(table_chunks) == 1
    assert "130,497" in table_chunks[0].text
    assert "| Revenue | 130,497 | 60,922 |" in table_chunks[0].text
    assert table_chunks[0].metadata.ticker == "NVDA"
    assert table_chunks[0].metadata.fiscal_year == 2025
    assert table_chunks[0].metadata.page_number == 1
    assert "ITEM 7" in table_chunks[0].metadata.section
