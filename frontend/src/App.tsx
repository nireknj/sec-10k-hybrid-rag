import { useEffect, useRef, useState } from "react";
import { AnswerPane } from "./components/AnswerPane";
import { BenchmarkView } from "./components/BenchmarkView";
import { FilingsView } from "./components/FilingsView";
import { SourcePane } from "./components/SourcePane";
import { DEMO_CASES, type DemoCase } from "./data/demoCases";
import { streamQuery } from "./lib/sse";
import type { Citation, PipelineVersion, StreamMetadata } from "./types";

const TICKERS = ["ALL", "NVDA", "AAPL", "MSFT"] as const;
type AppView = "workspace" | "benchmark" | "filings";
type RunMode = "demo" | "live";

const TABS: Array<{ id: AppView; label: string; meta: string }> = [
  { id: "workspace", label: "Workspace", meta: "Query & Cite" },
  { id: "benchmark", label: "Benchmark", meta: "v1–v4 Ablation" },
  { id: "filings", label: "Filings", meta: "6 × 10-K PDF" },
];

export function App() {
  const [view, setView] = useState<AppView>("workspace");
  const [mode, setMode] = useState<RunMode>("demo");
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
  const demoTimerRef = useRef<number | null>(null);

  const stopActiveRun = () => {
    abortRef.current?.abort();
    if (demoTimerRef.current !== null) {
      window.clearTimeout(demoTimerRef.current);
      demoTimerRef.current = null;
    }
    setIsStreaming(false);
  };

  useEffect(() => () => stopActiveRun(), []);

  const resetOutput = () => {
    setAnswer("");
    setError(null);
    setAbstained(false);
    setCitations([]);
    setSelectedCitation(null);
    setMetadata(null);
    setLatencyMs(null);
  };

  const replayDemoCase = (demo: DemoCase) => {
    stopActiveRun();
    resetOutput();
    setQuery(demo.question);
    if (demo.ticker) setSelectedTicker(demo.ticker);
    if (demo.fiscal_year) setFiscalYear(String(demo.fiscal_year));
    setPipelineVersion("v4");
    setIsStreaming(true);

    demoTimerRef.current = window.setTimeout(() => {
      setMetadata({
        abstained: demo.abstained,
        top_rerank_score: demo.top_rerank_score,
        retrieval_ms: demo.retrieval_ms,
        pipeline_version: "v4",
      });
      if (demo.abstained) {
        setAbstained(true);
      }

      const words = demo.answer.split(/(\s+)/);
      let cursor = 0;

      const tick = () => {
        cursor = Math.min(words.length, cursor + 3);
        setAnswer(words.slice(0, cursor).join(""));
        if (cursor < words.length) {
          demoTimerRef.current = window.setTimeout(tick, 45);
        } else {
          setCitations(demo.citations);
          if (demo.citations[0]) {
            setSelectedCitation(demo.citations[0].index);
          }
          setLatencyMs(demo.latency_ms);
          setIsStreaming(false);
          demoTimerRef.current = null;
        }
      };

      demoTimerRef.current = window.setTimeout(tick, 180);
    }, 300);
  };

  const runLiveSearch = async (qText: string) => {
    const trimmed = qText.trim();
    if (!trimmed) return;

    stopActiveRun();
    const controller = new AbortController();
    abortRef.current = controller;

    resetOutput();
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
        setError(
          (err as Error).message ||
            "Could not reach the backend API. Switch to Interactive Demo to replay recorded evaluation traces.",
        );
      }
      setIsStreaming(false);
    }
  };

  const runSearch = (qText: string) => {
    const trimmed = qText.trim();
    if (!trimmed) return;
    if (mode === "demo") {
      const matched = DEMO_CASES.find(
        (c) => c.question.toLowerCase() === trimmed.toLowerCase(),
      );
      if (matched) {
        replayDemoCase(matched);
      } else {
        stopActiveRun();
        resetOutput();
        setError(
          "Interactive Demo replays the 4 recorded evaluation queries below. Switch to Live API to ask custom questions against the FastAPI backend.",
        );
      }
      return;
    }
    void runLiveSearch(trimmed);
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    runSearch(query);
  };

  return (
    <div className="manual-shell" data-section={view}>
      <div className="board-stage">
        <header className="board-topbar">
          <div className="topbar-row">
            <div className="brand">
              <svg width="22" height="22" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <rect x="3" y="3" width="14" height="18" rx="1.5" stroke="currentColor" strokeWidth="1.75" />
                <path d="M17 6h4v4h-4M17 12h4v4h-4" stroke="currentColor" strokeWidth="1.75" />
                <path d="M7 9h6M7 13h6M7 17h4" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
              </svg>
              <h1>SEC 10-K Research Terminal</h1>
            </div>

            <div className="topbar-controls">
              <div className="mode-switch" role="group" aria-label="Data mode">
                <button
                  type="button"
                  className="mode-btn"
                  aria-pressed={mode === "demo"}
                  onClick={() => {
                    setMode("demo");
                    setError(null);
                  }}
                >
                  Interactive Demo
                </button>
                <button
                  type="button"
                  className="mode-btn"
                  aria-pressed={mode === "live"}
                  onClick={() => {
                    setMode("live");
                    setError(null);
                  }}
                >
                  Live API
                </button>
              </div>

              {view === "workspace" && (
                <div className="filing-pills" role="group" aria-label="Company filter">
                  {TICKERS.map((t) => (
                    <button
                      key={t}
                      type="button"
                      className="board-pill"
                      aria-pressed={selectedTicker === t}
                      onClick={() => setSelectedTicker(t)}
                    >
                      {t === "ALL" ? "All" : t}
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>

          {view === "workspace" && (
            <form className="query-form" onSubmit={handleSubmit}>
              <div className="query-input-wrap">
                <input
                  type="text"
                  className="query-input"
                  placeholder={
                    mode === "demo"
                      ? "Pick a recorded query below to replay SSE streaming and verified citations..."
                      : "Ask about revenue tables, R&D spend, or cross-company comparisons..."
                  }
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
                <button type="button" className="btn-board-secondary" onClick={stopActiveRun}>
                  Stop
                </button>
              ) : (
                <button type="submit" className="btn-board-primary" disabled={!query.trim()}>
                  {mode === "demo" ? "Replay" : "Analyze"}
                </button>
              )}
            </form>
          )}
        </header>

        {view === "workspace" && (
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
              isDemoMode={mode === "demo"}
              onSelectCitation={setSelectedCitation}
              onSelectSample={(sample) => {
                setQuery(sample);
                runSearch(sample);
              }}
            />
            <SourcePane
              citations={citations}
              selectedCitation={selectedCitation}
              onSelectCitation={setSelectedCitation}
            />
          </main>
        )}

        {view === "benchmark" && <BenchmarkView />}
        {view === "filings" && <FilingsView />}
      </div>

      <nav className="fore-edge-rail" aria-label="Manual sections">
        {TABS.map((tab) => {
          const active = view === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              className={`tab-divider tab-${tab.id}`}
              aria-current={active ? "page" : undefined}
              data-active={active}
              onClick={() => setView(tab.id)}
            >
              <span className="tab-label">{tab.label}</span>
              <span className="tab-meta">{tab.meta}</span>
            </button>
          );
        })}
      </nav>
    </div>
  );
}
export default App;
