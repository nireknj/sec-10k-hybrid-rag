"""SEC EDGAR 10-K filing downloader for target public companies."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx
import pymupdf

from app.config import settings

logger = logging.getLogger(__name__)

# Official SEC EDGAR requires a descriptive User-Agent header.
SEC_HEADERS = {
    "User-Agent": "SEC10KRagPortfolio/1.0 (contact@example.com)",
    "Accept-Encoding": "gzip, deflate",
}


@dataclass(frozen=True)
class CompanySpec:
    """Target company specification with 10-digit zero-padded SEC CIK."""

    company: str
    ticker: str
    cik: str


DEFAULT_COMPANIES: tuple[CompanySpec, ...] = (
    CompanySpec(company="NVIDIA Corporation", ticker="NVDA", cik="0001045810"),
    CompanySpec(company="Apple Inc.", ticker="AAPL", cik="0000320193"),
    CompanySpec(company="Microsoft Corporation", ticker="MSFT", cik="0000789019"),
)


@dataclass
class FilingRecord:
    """Metadata for a downloaded SEC 10-K filing."""

    company: str
    ticker: str
    fiscal_year: int
    filing_date: str
    accession_number: str
    pdf_path: str


def _fetch_recent_10k_metadata(
    client: httpx.Client,
    spec: CompanySpec,
    limit: int = 2,
) -> list[tuple[int, str, str, str]]:
    """Return up to `limit` (fiscal_year, filing_date, accession_number, primary_doc) tuples."""
    url = f"https://data.sec.gov/submissions/CIK{spec.cik}.json"
    resp = client.get(url, headers=SEC_HEADERS, timeout=30.0)
    resp.raise_for_status()
    data = resp.json()

    recent = data["filings"]["recent"]
    forms: list[str] = recent["form"]
    filing_dates: list[str] = recent["filingDate"]
    report_dates: list[str] = recent["reportDate"]
    accession_numbers: list[str] = recent["accessionNumber"]
    primary_docs: list[str] = recent["primaryDocument"]

    results: list[tuple[int, str, str, str]] = []
    for form, f_date, r_date, acc, doc in zip(
        forms, filing_dates, report_dates, accession_numbers, primary_docs, strict=False
    ):
        if form != "10-K":
            continue
        fy_str = (r_date or f_date)[:4]
        fiscal_year = int(fy_str)
        results.append((fiscal_year, f_date, acc, doc))
        if len(results) >= limit:
            break
    return results


def _html_bytes_to_pdf(html_bytes: bytes, output_pdf: Path) -> None:
    """Convert SEC EDGAR HTML filing bytes to a paginated PDF using PyMuPDF."""
    html_doc = pymupdf.open(stream=html_bytes, filetype="html")
    pdf_bytes = html_doc.convert_to_pdf()
    html_doc.close()
    pdf_doc = pymupdf.open("pdf", pdf_bytes)
    pdf_doc.save(str(output_pdf))
    pdf_doc.close()


def download_filings(
    companies: tuple[CompanySpec, ...] = DEFAULT_COMPANIES,
    years_per_company: int = 2,
    output_dir: Path | None = None,
) -> list[FilingRecord]:
    """Download the latest `years_per_company` 10-K filings as PDFs and write manifest.json."""
    target_dir = output_dir or Path(settings.filings_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = target_dir / "manifest.json"

    records: list[FilingRecord] = []
    with httpx.Client(follow_redirects=True) as client:
        for spec in companies:
            filings = _fetch_recent_10k_metadata(client, spec, limit=years_per_company)
            for fiscal_year, filing_date, acc_num, primary_doc in filings:
                pdf_name = f"{spec.ticker}_10K_{fiscal_year}.pdf"
                pdf_path = target_dir / pdf_name
                if not pdf_path.exists():
                    cik_int = str(int(spec.cik))
                    acc_no_dash = acc_num.replace("-", "")
                    doc_url = (
                        f"https://www.sec.gov/Archives/edgar/data/"
                        f"{cik_int}/{acc_no_dash}/{primary_doc}"
                    )
                    logger.info("Downloading %s (%s)...", pdf_name, doc_url)
                    time.sleep(0.2)  # Respect SEC EDGAR 10 req/s rate limit
                    doc_resp = client.get(doc_url, headers=SEC_HEADERS, timeout=60.0)
                    doc_resp.raise_for_status()
                    if primary_doc.lower().endswith(".pdf"):
                        pdf_path.write_bytes(doc_resp.content)
                    else:
                        _html_bytes_to_pdf(doc_resp.content, pdf_path)
                records.append(
                    FilingRecord(
                        company=spec.company,
                        ticker=spec.ticker,
                        fiscal_year=fiscal_year,
                        filing_date=filing_date,
                        accession_number=acc_num,
                        pdf_path=str(pdf_path),
                    )
                )

    manifest_path.write_text(
        json.dumps([asdict(r) for r in records], indent=2),
        encoding="utf-8",
    )
    return records


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    downloaded = download_filings()
    print(f"Indexed {len(downloaded)} filings into {settings.filings_dir}")
