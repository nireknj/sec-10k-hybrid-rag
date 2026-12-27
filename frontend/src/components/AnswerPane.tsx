import type { Citation, StreamMetadata } from "../types";

interface AnswerPaneProps {
  answer: string;
  isStreaming: boolean;
  abstained: boolean;
  error: string | null;
  citations: Citation[];
  selectedCitation: number | null;
  metadata: StreamMetadata | null;
  latencyMs: number | null;
  onSelectCitation: (index: number) => void;
  onSelectSample: (question: string) => void;
}

const SAMPLE_QUESTIONS: Array<{ label: string; tag: string }> = [
  { label: "What was NVIDIA's total revenue and net income in FY2026?", tag: "Table" },
  { label: "Compare Apple's Services net sales from FY2024 to FY2026.", tag: "Multi-Hop" },
  { label: "What are Microsoft's 2030 environmental sustainability goals?", tag: "Lookup" },
  { label: "What was SpaceX's private valuation in FY2026?", tag: "Refusal Test" },
];

export function AnswerPane({
  answer,
  isStreaming,
  abstained,
  error,
  citations,
  selectedCitation,
  metadata,
  latencyMs,
  onSelectCitation,
  onSelectSample,
}: AnswerPaneProps) {
  const validIndices = new Set(citations.map((c) => c.index));

  const renderAnswerWithBadges = (text: string) => {
    const parts = text.split(/(\[\d+\])/g);
    return parts.map((part, idx) => {
      const match = /^\[(\d+)\]$/.exec(part);
      if (!match) {
        return <span key={idx}>{part}</span>;
      }
      const citNum = Number(match[1]);
      if (!validIndices.has(citNum) && citations.length > 0) {
        return null;
      }
      return (
        <button
          key={idx}
          type="button"
          className="citation-badge"
          aria-pressed={selectedCitation === citNum}
          aria-label={`Inspect citation ${citNum}`}
          onClick={() => onSelectCitation(citNum)}
        >
          [{citNum}]
        </button>
      );
    });
  };

  return (
    <section className="pane pane-answer" aria-label="Grounded Answer">
      <div className="pane-header">
        <h2 className="pane-title">Grounded Answer</h2>
        <div className="telemetry-row tabular">
          {metadata && <span>Pipeline: {metadata.pipeline_version}</span>}
          {metadata?.top_rerank_score !== null && metadata?.top_rerank_score !== undefined && (
            <span>Rerank: {metadata.top_rerank_score.toFixed(2)}</span>
          )}
          {latencyMs !== null && <span>{latencyMs.toFixed(0)} ms</span>}
        </div>
      </div>

      <div className="pane-body">
        {error && (
          <div className="error-banner" role="alert">
            {error}
          </div>
        )}

        {abstained && (
          <div className="notice-banner" role="status">
            Confidence fell below the abstention threshold. Generation was skipped to prevent
            hallucination.
          </div>
        )}

        {!answer && isStreaming && (
          <div className="skeleton-stack" aria-label="Retrieving filings">
            <div className="skeleton-line" style={{ width: "92%" }} />
            <div className="skeleton-line" style={{ width: "78%" }} />
            <div className="skeleton-line" style={{ width: "64%" }} />
          </div>
        )}

        {!answer && !isStreaming && !error && (
          <div className="empty-state">
            <h2>Query indexed SEC 10-K filings</h2>
            <p>
              Ask about revenue tables, R&amp;D spend, risk factors, or cross-company comparisons.
              Every numerical claim is verified against retrieved passages and linked to its source
              page.
            </p>
            <div className="sample-list">
              {SAMPLE_QUESTIONS.map((sample) => (
                <button
                  key={sample.label}
                  type="button"
                  className="sample-btn"
                  onClick={() => onSelectSample(sample.label)}
                >
                  <span>{sample.label}</span>
                  <span className="sample-tag">{sample.tag}</span>
                </button>
              ))}
            </div>
          </div>
        )}

        {answer && <div className="answer-prose">{renderAnswerWithBadges(answer)}</div>}
      </div>
    </section>
  );
}
