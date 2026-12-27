import { BENCHMARK_ROWS, DEMO_THRESHOLD } from "../data/demoCases";

interface MetricChartProps {
  title: string;
  note: string;
  unit: string;
  maxVal: number;
  lowerIsBetter?: boolean;
  values: Array<{ version: string; value: number; display: string }>;
}

const VERSION_LABELS: Record<string, string> = {
  v1: "v1 Naive (512-tok + Dense)",
  v2: "v2 Table-Aware + Dense",
  v3: "v3 Table-Aware + Hybrid (RRF)",
  v4: "v4 Hybrid + Rerank + Gate",
};

function MetricChart({ title, note, maxVal, lowerIsBetter = false, values }: MetricChartProps) {
  return (
    <div className="metric-panel">
      <div className="metric-panel-head">
        <h3>{title}</h3>
        <span className="metric-note">{note}</span>
      </div>
      <div className="bar-list">
        {values.map((row) => {
          const pct = Math.max(4, Math.min(100, (row.value / maxVal) * 100));
          const isBest = row.version === "v4";
          const barClass = isBest
            ? lowerIsBetter
              ? "bar-fill bar-fill-best-good"
              : "bar-fill bar-fill-best"
            : "bar-fill";
          return (
            <div key={row.version} className="bar-row">
              <div className="bar-meta">
                <span className={isBest ? "bar-label bar-label-best" : "bar-label"}>
                  {row.version}
                </span>
                <span className="bar-value tabular">{row.display}</span>
              </div>
              <div className="bar-track" aria-hidden="true">
                <div className={barClass} style={{ width: `${pct}%` }} />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export function BenchmarkView() {
  return (
    <main className="benchmark-shell" aria-label="4-Stage Ablation Benchmark">
      <div className="benchmark-intro">
        <div>
          <h2>4-Stage Ablation Benchmark</h2>
          <p>
            Evaluated over 120 SEC 10-K queries (NVDA, AAPL, MSFT FY2025–FY2026) using{" "}
            <code className="inline-code">BAAI/bge-small-en-v1.5</code>,{" "}
            <code className="inline-code">BAAI/bge-reranker-v2-m3</code> (gate = {DEMO_THRESHOLD}),
            and <code className="inline-code">gemini-3.5-flash-lite</code>.
          </p>
        </div>
        <div className="delta-pills tabular">
          <span className="delta-pill delta-positive">+20.0 pp Recall@5</span>
          <span className="delta-pill delta-positive">+0.318 MRR@5</span>
          <span className="delta-pill delta-positive">6× lower hallucination</span>
        </div>
      </div>

      <div className="metric-grid">
        <MetricChart
          title="Recall@5"
          note="n=120 · higher is better"
          unit="%"
          maxVal={100}
          values={BENCHMARK_ROWS.map((r) => ({
            version: r.version,
            value: r.recall_at_5,
            display: `${r.recall_at_5.toFixed(1)}%`,
          }))}
        />
        <MetricChart
          title="MRR@5"
          note="n=120 · higher is better"
          unit=""
          maxVal={1}
          values={BENCHMARK_ROWS.map((r) => ({
            version: r.version,
            value: r.mrr_at_5,
            display: r.mrr_at_5.toFixed(3),
          }))}
        />
        <MetricChart
          title="Abstention Accuracy"
          note="n=120 · higher is better"
          unit="%"
          maxVal={100}
          values={BENCHMARK_ROWS.map((r) => ({
            version: r.version,
            value: r.abstention_acc,
            display: `${r.abstention_acc.toFixed(1)}%`,
          }))}
        />
        <MetricChart
          title="Hallucination Rate"
          note="n=30 sample · lower is better"
          unit="%"
          maxVal={25}
          lowerIsBetter
          values={BENCHMARK_ROWS.map((r) => ({
            version: r.version,
            value: r.hallucination_rate,
            display: `${r.hallucination_rate.toFixed(1)}%`,
          }))}
        />
        <MetricChart
          title="Citation Precision"
          note="n=30 sample · higher is better"
          unit="%"
          maxVal={100}
          values={BENCHMARK_ROWS.map((r) => ({
            version: r.version,
            value: r.citation_precision,
            display: `${r.citation_precision.toFixed(1)}%`,
          }))}
        />
        <MetricChart
          title="Estimated Cost / 1k Queries"
          note="n=30 sample · lower is better"
          unit="$"
          maxVal={0.8}
          lowerIsBetter
          values={BENCHMARK_ROWS.map((r) => ({
            version: r.version,
            value: r.cost_per_1k_usd,
            display: `$${r.cost_per_1k_usd.toFixed(3)}`,
          }))}
        />
      </div>

      <section className="table-panel" aria-label="Full Benchmark Table">
        <div className="table-panel-head">
          <h3>Measured Summary Table</h3>
          <span className="metric-note">
            Source: eval/results/summary_table.md &amp; sample_30_table.md
          </span>
        </div>
        <div className="table-scroll">
          <table className="fin-table benchmark-table">
            <thead>
              <tr>
                <th>Pipeline Version</th>
                <th className="num">Recall@5</th>
                <th className="num">MRR@5</th>
                <th className="num">Hallucination</th>
                <th className="num">Abstention Acc.</th>
                <th className="num">Citation Prec.</th>
                <th className="num">Cost / 1k</th>
              </tr>
            </thead>
            <tbody>
              {BENCHMARK_ROWS.map((r) => (
                <tr key={r.version} className={r.version === "v4" ? "row-highlight" : ""}>
                  <td>{VERSION_LABELS[r.version] ?? r.version}</td>
                  <td className="num tabular">{r.recall_at_5.toFixed(1)}%</td>
                  <td className="num tabular">{r.mrr_at_5.toFixed(3)}</td>
                  <td className="num tabular">{r.hallucination_rate.toFixed(1)}%</td>
                  <td className="num tabular">{r.abstention_acc.toFixed(1)}%</td>
                  <td className="num tabular">{r.citation_precision.toFixed(1)}%</td>
                  <td className="num tabular">${r.cost_per_1k_usd.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="table-footnote">
          Retrieval and abstention metrics cover all 120 dataset queries. Hallucination rate,
          citation precision, and token cost were measured on a stratified n=30 sample reusing
          cached retrieval traces under the Gemini free-tier 15 RPM limit.
        </p>
      </section>
    </main>
  );
}
