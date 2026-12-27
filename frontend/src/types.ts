export type PipelineVersion = "v1" | "v2" | "v3" | "v4";

export interface Citation {
  index: number;
  chunk_id: string;
  company: string;
  ticker: string;
  fiscal_year: number;
  section: string;
  page_number: number;
  snippet: string;
  is_table: boolean;
}

export interface StreamMetadata {
  abstained: boolean;
  top_rerank_score: number | null;
  retrieval_ms: number;
  pipeline_version: PipelineVersion;
}

export interface FilingSummary {
  company: string;
  ticker: string;
  fiscal_year: number;
  filing_date: string;
}
