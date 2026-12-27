import { useRef, useState } from "react";
import { AnswerPane } from "./components/AnswerPane";
import { SourcePane } from "./components/SourcePane";
import { streamQuery } from "./lib/sse";
import type { Citation, PipelineVersion, StreamMetadata } from "./types";

const TICKERS = ["ALL", "NVDA", "AAPL", "MSFT"] as const;

export function App() {
  const [query, setQuery] = useState("");
  const [selectedTicker, setSelectedTicker] = useState<string>("ALL");
  const [fiscalYear, setFiscalYear] = useState<string>("ALL");
  const [pipelineVersion, setPipelineVersion] = useState<PipelineVersion>("v4");

  const [answer, setAnswer] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [abstained, setAbstained] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [citations, setCitations] = useState<Citation[]>([]);
  const [selectedCitation, setSelectedCitation] = useState<number | null>(null);
  const [metadata, setMetadata] = useState<StreamMetadata | null>(null);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  const runSearch = async (qText: string) => {
    const trimmed = qText.trim();
    if (!trimmed) return;

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setAnswer("");
    setError(null);
    setAbstained(false);
    setCitations([]);
    setSelectedCitation(null);
    setMetadata(null);
    setLatencyMs(null);
    setIsStreaming(true);

    try {
      await streamQuery(
        {
          query: trimmed,
          ticker: selectedTicker === "ALL" ? null : selectedTicker,
          fiscal_year: fiscalYear === "ALL" ? null : Number(fiscalYear),
          pipeline_version: pipelineVersion,
        },
        {
          onMetadata: (meta) => {
            setMetadata(meta);
            if (meta.abstained) setAbstained(true);
          },
          onToken: (tok) => setAnswer((prev) => prev + tok),
          onCitations: (payload) => {
            setAnswer(payload.cleaned_answer);
            setCitations(payload.citations);
            setAbstained(payload.abstained);
            if (payload.citations[0]) {
              setSelectedCitation(payload.citations[0].index);
            }
          },
          onDone: (payload) => {
            setLatencyMs(payload.latency_ms);
            setIsStreaming(false);
          },
          onError: (msg) => {
            setError(msg);
            setIsStreaming(false);
          },
        },
        controller.signal,
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        setError((err as Error).message || "Network error while streaming response.");
      }
      setIsStreaming(false);
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    void runSearch(query);
  };

  const handleStop = () => {
    abortRef.current?.abort();
    setIsStreaming(false);
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-row">
          <div className="brand">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <rect x="3" y="3" width="18" height="18" rx="3" stroke="#1D4ED8" strokeWidth="1.75" />
              <path d="M7 15V11M12 15V8M17 15V13" stroke="#1D4ED8" strokeWidth="1.75" strokeLinecap="round" />
            </svg>
            <h1>SEC 10-K Research Terminal</h1>
          </div>

          <div className="filing-pills" role="group" aria-label="Company filter">
            {TICKERS.map((t) => (
              <button
                key={t}
                type="button"
                className="pill"
                aria-pressed={selectedTicker === t}
                onClick={() => setSelectedTicker(t)}
              >
                {t === "ALL" ? "All Filings" : t}
              </button>
            ))}
          </div>
        </div>

        <form className="query-form" onSubmit={handleSubmit}>
          <div className="query-input-wrap">
            <input
              type="text"
              className="query-input"
              placeholder="Ask about revenue tables, R&D spend, or cross-company comparisons..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              aria-label="Financial query"
            />
          </div>

          <select
            className="select-control"
            value={fiscalYear}
            onChange={(e) => setFiscalYear(e.target.value)}
            aria-label="Fiscal year filter"
          >
            <option value="ALL">All Years</option>
            <option value="2026">FY2026</option>
            <option value="2025">FY2025</option>
          </select>

          <select
            className="select-control"
            value={pipelineVersion}
            onChange={(e) => setPipelineVersion(e.target.value as PipelineVersion)}
            aria-label="Pipeline version"
          >
            <option value="v4">v4 Hybrid + Rerank + Gate</option>
            <option value="v3">v3 Hybrid (RRF)</option>
            <option value="v2">v2 Table-Aware + Dense</option>
            <option value="v1">v1 Naive + Dense</option>
          </select>

          {isStreaming ? (
            <button type="button" className="btn-secondary" onClick={handleStop}>
              Stop
            </button>
          ) : (
            <button type="submit" className="btn-primary" disabled={!query.trim()}>
              Analyze
            </button>
          )}
        </form>
      </header>

      <main className="split-workspace">
        <AnswerPane
          answer={answer}
          isStreaming={isStreaming}
          abstained={abstained}
          error={error}
          citations={citations}
          selectedCitation={selectedCitation}
          metadata={metadata}
          latencyMs={latencyMs}
          onSelectCitation={setSelectedCitation}
          onSelectSample={(sample) => {
            setQuery(sample);
            void runSearch(sample);
          }}
        />
        <SourcePane
          citations={citations}
          selectedCitation={selectedCitation}
          onSelectCitation={setSelectedCitation}
        />
      </main>
    </div>
  );
}
export default App;
