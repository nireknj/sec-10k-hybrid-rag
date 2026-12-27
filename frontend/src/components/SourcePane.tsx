import { useEffect, useRef } from "react";
import type { Citation } from "../types";
import { MarkdownTable } from "./MarkdownTable";

interface SourcePaneProps {
  citations: Citation[];
  selectedCitation: number | null;
  onSelectCitation: (index: number) => void;
}

export function SourcePane({ citations, selectedCitation, onSelectCitation }: SourcePaneProps) {
  const cardRefs = useRef<Record<number, HTMLElement | null>>({});

  useEffect(() => {
    if (selectedCitation !== null) {
      cardRefs.current[selectedCitation]?.scrollIntoView({
        behavior: "smooth",
        block: "nearest",
      });
    }
  }, [selectedCitation]);

  return (
    <section className="pane pane-source" aria-label="Source Inspector">
      <div className="pane-header">
        <h2 className="pane-title">Source Passages</h2>
        <span className="telemetry-row tabular">
          {citations.length > 0 ? `${citations.length} verified` : "No citations"}
        </span>
      </div>

      <div className="pane-body">
        {citations.length === 0 ? (
          <div className="empty-state">
            <h2>Citation Inspector</h2>
            <p>
              Select any inline citation badge like <strong>[1]</strong> in the answer pane to
              inspect the exact SEC 10-K passage, extracted Markdown table, and page metadata.
            </p>
          </div>
        ) : (
          <div className="source-list">
            {citations.map((cit) => {
              const selected = selectedCitation === cit.index;
              return (
                <article
                  key={cit.chunk_id}
                  ref={(el) => {
                    cardRefs.current[cit.index] = el;
                  }}
                  className="source-card"
                  data-selected={selected}
                  tabIndex={0}
                  onClick={() => onSelectCitation(cit.index)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      onSelectCitation(cit.index);
                    }
                  }}
                >
                  <div className="source-meta">
                    <div className="source-id-group">
                      <span className="source-index">{cit.index}</span>
                      <span>
                        {cit.company} ({cit.ticker}) · FY{cit.fiscal_year}
                      </span>
                    </div>
                    <span className="source-page tabular">Page {cit.page_number}</span>
                  </div>
                  <div className="source-section">{cit.section}</div>
                  {cit.is_table ? (
                    <MarkdownTable rawText={cit.snippet} />
                  ) : (
                    <div className="source-snippet">{cit.snippet}</div>
                  )}
                  <div className="source-footer">
                    <span className="chunk-id">{cit.chunk_id}</span>
                    {cit.is_table && <span className="type-badge">Table</span>}
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
}
