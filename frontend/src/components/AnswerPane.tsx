import type { ReactNode } from "react";
import { DEMO_CASES, DEMO_THRESHOLD } from "../data/demoCases";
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
  isDemoMode: boolean;
  onSelectCitation: (index: number) => void;
  onSelectSample: (question: string) => void;
}

export function AnswerPane({
  answer,
  isStreaming,
  abstained,
  error,
  citations,
  selectedCitation,
  metadata,
  latencyMs,
  isDemoMode,
  onSelectCitation,
  onSelectSample,
}: AnswerPaneProps) {
  const validIndices = new Set(citations.map((c) => c.index));

  const renderInline = (text: string, keyPrefix: string): ReactNode[] => {
    const tokens = text.split(/(\*\*[^*]+\*\*|\[\d+\])/g);
    return tokens.map((part, idx) => {
      const citMatch = /^\[(\d+)\]$/.exec(part);
      if (citMatch) {
        const citNum = Number(citMatch[1]);
        if (!validIndices.has(citNum) && citations.length > 0) {
          return null;
        }
        return (
          <button
            key={`${keyPrefix}-c-${idx}`}
            type="button"
            className="citation-badge"
            aria-pressed={selectedCitation === citNum}
            aria-label={`Inspect citation ${citNum}`}
            onClick={() => onSelectCitation(citNum)}
          >
            [{citNum}]
          </button>
        );
      }
      if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
        return <strong key={`${keyPrefix}-b-${idx}`}>{part.slice(2, -2)}</strong>;
      }
      return <span key={`${keyPrefix}-t-${idx}`}>{part}</span>;
    });
  };

  const renderMarkdownAnswer = (text: string) => {
    const lines = text.split("\n");
    const blocks: ReactNode[] = [];
    let bulletBuffer: string[] = [];

    const flushBullets = (idx: number) => {
      if (bulletBuffer.length === 0) return;
      blocks.push(
        <ul key={`ul-${idx}`} className="answer-list">
          {bulletBuffer.map((item, bIdx) => (
            <li key={`li-${idx}-${bIdx}`}>{renderInline(item, `li-${idx}-${bIdx}`)}</li>
          ))}
        </ul>,
      );
      bulletBuffer = [];
    };

    lines.forEach((rawLine, idx) => {
      const line = rawLine.trim();
      if (!line) {
        flushBullets(idx);
        return;
      }
      if (line.startsWith("* ") || line.startsWith("- ")) {
        bulletBuffer.push(line.slice(2));
        return;
      }
      flushBullets(idx);
      blocks.push(
        <p key={`p-${idx}`} className="answer-paragraph">
          {renderInline(line, `p-${idx}`)}
        </p>,
      );
    });
    flushBullets(lines.length);
    return blocks;
  };

  const gateScore = metadata?.top_rerank_score;
  const gatePassed = gateScore !== null && gateScore !== undefined && gateScore >= DEMO_THRESHOLD;

  return (
    <section className="pane pane-answer" aria-label="Grounded Answer">
      <div className="pane-header">
        <h2 className="pane-title">Grounded Answer</h2>
        <div className="telemetry-row tabular">
          {metadata && <span>{metadata.pipeline_version}</span>}
          {gateScore !== null && gateScore !== undefined && (
            <span className={gatePassed ? "gate-chip gate-pass" : "gate-chip gate-refuse"}>
              score {gateScore.toFixed(3)} {gatePassed ? "≥" : "<"} {DEMO_THRESHOLD}
            </span>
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
            <strong>Refusal gate triggered.</strong> Confidence fell below the calibrated{" "}
            {DEMO_THRESHOLD} cross-encoder threshold, so generation was skipped to prevent
            hallucination.
          </div>
        )}

        {!answer && isStreaming && (
          <div className="skeleton-stack" aria-label="Retrieving filings">
            <div className="skeleton-line" style={{ width: "88%" }} />
            <div className="skeleton-line" style={{ width: "74%" }} />
            <div className="skeleton-line" style={{ width: "56%" }} />
          </div>
        )}

        {!answer && !isStreaming && !error && (
          <div className="empty-state">
            <h2>Query indexed SEC 10-K filings</h2>
            <p>
              {isDemoMode
                ? "Select any recorded evaluation query below to replay the real v4 SSE stream, reranker gate, and verified source tables — no backend required."
                : "Ask about revenue tables, R&D spend, or cross-company comparisons. Every numerical claim is verified against retrieved passages and linked to its source page."}
            </p>
            <div className="sample-list">
              {DEMO_CASES.map((sample) => (
                <button
                  key={sample.id}
                  type="button"
                  className="sample-btn"
                  onClick={() => onSelectSample(sample.question)}
                >
                  <span className="sample-question">{sample.question}</span>
                  <span
                    className={
                      sample.abstained ? "sample-tag sample-tag-refuse" : "sample-tag"
                    }
                  >
                    {sample.tag}
                  </span>
                </button>
              ))}
            </div>
          </div>
        )}

        {answer && (
          <>
            <div className="answer-prose">
              {renderMarkdownAnswer(answer)}
              {isStreaming && <span className="stream-cursor" aria-hidden="true" />}
            </div>
            {isDemoMode && !isStreaming && (
              <div className="demo-followup" aria-label="Try another recorded query">
                <span className="demo-followup-label">Try another:</span>
                {DEMO_CASES.map((sample) => (
                  <button
                    key={sample.id}
                    type="button"
                    className="pill"
                    onClick={() => onSelectSample(sample.question)}
                  >
                    {sample.tag}
                  </button>
                ))}
              </div>
            )}
          </>
        )}
      </div>
    </section>
  );
}
