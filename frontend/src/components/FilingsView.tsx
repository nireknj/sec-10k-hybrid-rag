interface FilingRecord {
  company: string;
  ticker: string;
  fiscal_year: number;
  filing_date: string;
  accession_number: string;
  filename: string;
}

const INDEXED_FILINGS: FilingRecord[] = [
  {
    company: "NVIDIA Corporation",
    ticker: "NVDA",
    fiscal_year: 2026,
    filing_date: "2026-02-25",
    accession_number: "0001045810-26-000021",
    filename: "NVDA_10K_2026.pdf",
  },
  {
    company: "NVIDIA Corporation",
    ticker: "NVDA",
    fiscal_year: 2025,
    filing_date: "2025-02-26",
    accession_number: "0001045810-25-000023",
    filename: "NVDA_10K_2025.pdf",
  },
  {
    company: "Apple Inc.",
    ticker: "AAPL",
    fiscal_year: 2026,
    filing_date: "2026-11-03",
    accession_number: "0000320193-26-000026",
    filename: "AAPL_10K_2026.pdf",
  },
  {
    company: "Apple Inc.",
    ticker: "AAPL",
    fiscal_year: 2025,
    filing_date: "2025-10-31",
    accession_number: "0000320193-25-000079",
    filename: "AAPL_10K_2025.pdf",
  },
  {
    company: "Microsoft Corporation",
    ticker: "MSFT",
    fiscal_year: 2026,
    filing_date: "2026-07-29",
    accession_number: "0001193125-26-323660",
    filename: "MSFT_10K_2026.pdf",
  },
  {
    company: "Microsoft Corporation",
    ticker: "MSFT",
    fiscal_year: 2025,
    filing_date: "2025-07-30",
    accession_number: "0000950170-25-100235",
    filename: "MSFT_10K_2025.pdf",
  },
];

export function FilingsView() {
  return (
    <main className="leaf-scroll-area" aria-label="Indexed SEC 10-K Filings">
      <div className="acetate-leaf leaf-full">
        <div className="leaf-punch-rail" aria-hidden="true">
          <span className="punch-hole" />
          <span className="punch-hole" />
        </div>

        <div className="leaf-content">
          <div className="section-intro">
            <div>
              <h2>Indexed Corpus — Form 10-K</h2>
              <p>
                Six annual filings parsed with PyMuPDF table-aware Markdown extraction (never split
                mid-row) and indexed across both Qdrant dense vectors (
                <code className="inline-code">BAAI/bge-small-en-v1.5</code>) and BM25 sparse
                tokens.
              </p>
            </div>
            <div className="corpus-stats tabular">
              <span>6 PDFs</span>
              <span>3 issuers</span>
              <span>FY2025–FY2026</span>
            </div>
          </div>

          <div className="table-scroll">
            <table className="fin-table benchmark-table">
              <thead>
                <tr>
                  <th>Issuer</th>
                  <th>Ticker</th>
                  <th className="num">Fiscal Year</th>
                  <th>Filing Date</th>
                  <th>SEC Accession No.</th>
                  <th>Source File</th>
                </tr>
              </thead>
              <tbody>
                {INDEXED_FILINGS.map((f) => (
                  <tr key={f.accession_number}>
                    <td className="issuer-cell">{f.company}</td>
                    <td>
                      <span className="ticker-stamp">{f.ticker}</span>
                    </td>
                    <td className="num tabular">FY{f.fiscal_year}</td>
                    <td className="tabular mono-cell">{f.filing_date}</td>
                    <td className="mono-cell">{f.accession_number}</td>
                    <td className="mono-cell muted-cell">{f.filename}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <p className="table-footnote">
            Source manifest: <code className="inline-code">data/filings/manifest.json</code>.
            FY2025 and FY2026 filings also carry FY2024 comparative income-statement columns;
            auto-extracted year filters fall back automatically when an earlier year has no
            standalone filing.
          </p>
        </div>
      </div>
    </main>
  );
}
