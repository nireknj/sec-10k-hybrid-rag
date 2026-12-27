import type { Citation, PipelineVersion, StreamMetadata } from "../types";

export interface StreamCallbacks {
  onMetadata: (meta: StreamMetadata) => void;
  onToken: (token: string) => void;
  onCitations: (payload: {
    citations: Citation[];
    cleaned_answer: string;
    abstained: boolean;
    invalid_ids: number[];
  }) => void;
  onDone: (payload: { latency_ms: number }) => void;
  onError: (message: string) => void;
}

export async function streamQuery(
  params: {
    query: string;
    ticker: string | null;
    fiscal_year: number | null;
    pipeline_version: PipelineVersion;
  },
  callbacks: StreamCallbacks,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch("/api/query/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
    signal,
  });

  if (!response.ok || !response.body) {
    callbacks.onError(`Request failed (${response.status} ${response.statusText})`);
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const frames = buffer.split("\n\n");
    buffer = frames.pop() ?? "";

    for (const frame of frames) {
      if (!frame.trim()) continue;
      let eventName = "message";
      let dataLine = "";
      for (const line of frame.split("\n")) {
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLine = line.slice(5).trim();
        }
      }
      if (!dataLine) continue;
      const parsed: unknown = JSON.parse(dataLine);
      if (eventName === "metadata") {
        callbacks.onMetadata(parsed as StreamMetadata);
      } else if (eventName === "token") {
        const tok = parsed as { text: string };
        callbacks.onToken(tok.text);
      } else if (eventName === "citations") {
        callbacks.onCitations(
          parsed as {
            citations: Citation[];
            cleaned_answer: string;
            abstained: boolean;
            invalid_ids: number[];
          },
        );
      } else if (eventName === "done") {
        callbacks.onDone(parsed as { latency_ms: number });
      }
    }
  }
}
