interface MarkdownTableProps {
  rawText: string;
}

function parseTableBlock(lines: string[]): { headers: string[]; rows: string[][] } | null {
  const tableLines = lines.filter((l) => l.trim().startsWith("|") && l.trim().endsWith("|"));
  if (tableLines.length < 2) return null;

  const splitRow = (line: string): string[] =>
    line
      .trim()
      .slice(1, -1)
      .split("|")
      .map((cell) => cell.trim());

  const headers = splitRow(tableLines[0] ?? "");
  const rows = tableLines.slice(2).map(splitRow);
  return { headers, rows };
}

export function MarkdownTable({ rawText }: MarkdownTableProps) {
  const lines = rawText.split("\n");
  const contextLine = lines[0]?.startsWith("[Table |") ? lines[0] : null;
  const parsed = parseTableBlock(lines);

  if (!parsed) {
    return <div className="source-snippet">{rawText}</div>;
  }

  return (
    <div>
      {contextLine && <div className="source-section">{contextLine}</div>}
      <div className="table-scroll">
        <table className="fin-table">
          <thead>
            <tr>
              {parsed.headers.map((h, i) => (
                <th key={i}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {parsed.rows.map((row, rIdx) => (
              <tr key={rIdx}>
                {row.map((cell, cIdx) => (
                  <td key={cIdx}>{cell}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
