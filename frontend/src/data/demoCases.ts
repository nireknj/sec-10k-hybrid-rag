import type { Citation } from "../types";

export interface DemoCase {
  id: string;
  tag: string;
  ticker: string | null;
  fiscal_year: number | null;
  question: string;
  answer: string;
  abstained: boolean;
  top_rerank_score: number;
  latency_ms: number;
  retrieval_ms: number;
  citations: Citation[];
}

export interface BenchmarkRow {
  version: string;
  recall_at_5: number;
  mrr_at_5: number;
  abstention_acc: number;
  hallucination_rate: number;
  citation_precision: number;
  cost_per_1k_usd: number;
  retrieval_p95_ms: number;
  e2e_p95_ms: number;
}

export const DEMO_THRESHOLD = 0.45;

export const BENCHMARK_ROWS: BenchmarkRow[] = [
  {
    "version": "v1",
    "recall_at_5": 72.0,
    "mrr_at_5": 0.538,
    "abstention_acc": 83.3,
    "hallucination_rate": 20.0,
    "citation_precision": 23.3,
    "cost_per_1k_usd": 0.709,
    "retrieval_p95_ms": 14.3,
    "e2e_p95_ms": 2996.6
  },
  {
    "version": "v2",
    "recall_at_5": 73.0,
    "mrr_at_5": 0.593,
    "abstention_acc": 83.3,
    "hallucination_rate": 3.3,
    "citation_precision": 80.0,
    "cost_per_1k_usd": 0.239,
    "retrieval_p95_ms": 59.4,
    "e2e_p95_ms": 2870.4
  },
  {
    "version": "v3",
    "recall_at_5": 82.0,
    "mrr_at_5": 0.684,
    "abstention_acc": 83.3,
    "hallucination_rate": 3.3,
    "citation_precision": 62.1,
    "cost_per_1k_usd": 0.284,
    "retrieval_p95_ms": 123.4,
    "e2e_p95_ms": 2437.3
  },
  {
    "version": "v4",
    "recall_at_5": 92.0,
    "mrr_at_5": 0.856,
    "abstention_acc": 96.7,
    "hallucination_rate": 3.3,
    "citation_precision": 85.0,
    "cost_per_1k_usd": 0.237,
    "retrieval_p95_ms": 70108.6,
    "e2e_p95_ms": 31662.4
  }
];

export const DEMO_CASES: DemoCase[] = [
  {
    "id": "q041",
    "tag": "Table Numerical",
    "ticker": "NVDA",
    "fiscal_year": 2026,
    "question": "What was NVIDIA's total revenue in FY2026?",
    "answer": "NVIDIA's total revenue for FY2026 was $215,938 million [1].",
    "abstained": false,
    "top_rerank_score": 0.997,
    "latency_ms": 6100.0,
    "retrieval_ms": 4097.1,
    "citations": [
      {
        "index": 1,
        "chunk_id": "NVDA_2026_v2_299_187576f66aa9",
        "company": "NVIDIA Corporation",
        "ticker": "NVDA",
        "fiscal_year": 2026,
        "section": "Item 15. Exhibits and Financial Statement Schedules",
        "page_number": 167,
        "snippet": "[Table | NVIDIA Corporation (NVDA) FY2026 | Item 15. Exhibits and Financial Statement Schedules | Page 167]\n| Data Center | $ | 193,737 | $ | 115,186 | $ | 47,525 |\n| --- | --- | --- | --- | --- | --- | --- |\n| Comp | ute 162,361 |  | 102,196 |  | 38,950 |  |\n| Netw | orking 31,376 |  | 12,990 |  | 8,575 |  |\n| Gaming | 16,042 |  | 11,350 |  | 10,447 |  |\n| Professi Visualiz | onal ation 3,191 |  | 1,878 |  | 1,553 |  |\n| Automo | tive 2,349 |  | 1,694 |  | 1,091 |  |\n| OEM and Other | 619 |  | 389 |  | 306 |  |\n| Total revenue | $ | 215,938 | $ | 130,497 | $ | 60,922 |",
        "is_table": true
      }
    ]
  },
  {
    "id": "q081",
    "tag": "Multi-Hop",
    "ticker": "AAPL",
    "fiscal_year": 2026,
    "question": "How did Apple's Services net sales grow from FY2024 to FY2026?",
    "answer": "Based on Apple's financial statements, Services net sales grew as follows:\n* In FY2024, Services net sales were $96,169 million [5].\n* In FY2025, Services net sales increased to $109,158 million [5].\n* In FY2026, Services net sales further increased to $123,301 million [5]. \n\nThe growth in Services net sales during 2026 compared to 2025 was primarily driven by higher net sales from advertising and cloud services [1].",
    "abstained": false,
    "top_rerank_score": 0.99,
    "latency_ms": 6006.0,
    "retrieval_ms": 3861.5,
    "citations": [
      {
        "index": 1,
        "chunk_id": "AAPL_2026_v2_100_18ebcc4e4ac4",
        "company": "Apple Inc.",
        "ticker": "AAPL",
        "fiscal_year": 2026,
        "section": "Item 7. Management",
        "page_number": 62,
        "snippet": "Products and Services Performance The following table shows net sales by category for 2026, 2025 and 2024 (dollars in millions): 2026 Change 2025 Change 2024 iPhone$ 254,098 21 % $ 209,586 4 % $ 201,183 (1)Services net sales include amortization of the deferred value of services bundled in the sales price of certain products. iPhone iPhone net sales increased during 2026 compared to 2025 due to higher net sales of Pro models. Mac Mac net sales increased during 2026 compared to 2025 due to higher net sales of laptops. iPad iPad net sales during 2026 compared to 2025 were relatively \ufb02at. Wearables, Home and Accessories Wearables, Home and Accessories net sales during 2026 compared to 2025 were relatively \ufb02at. Services Services net sales increased during 2026 compared to 2025 primarily due to higher net sales from advertising and cloud services.",
        "is_table": false
      },
      {
        "index": 5,
        "chunk_id": "AAPL_2026_v2_119_573e2e9f012f",
        "company": "Apple Inc.",
        "ticker": "AAPL",
        "fiscal_year": 2026,
        "section": "Item 8. Financial Statements and Supplementary Data",
        "page_number": 73,
        "snippet": "[Table | Apple Inc. (AAPL) FY2026 | Item 8. Financial Statements and Supplementary Data | Page 73]\n| Products | $ | 355,533 | $ | 307,003 | $ | 294,866 |\n| --- | --- | --- | --- | --- | --- | --- |\n| Services | 123,301 |  | 109,158 |  | 96,169 |  |\n| Total net sales | 478,834 |  | 416,161 |  | 391,035 |  |\n| Cost of sales: |  |  |  |  |  |  |\n| Products | 215,874 |  | 194,116 |  | 185,233 |  |\n| Services | 29,358 |  | 26,844 |  | 25,119 |  |\n| Total cost of sales | 245,232 |  | 220,960 |  | 210,352 |  |\n| G m | ross argin 233,602 |  | 195,201 |  | 180,683 |  |\n| Operating expense | s: |  |  |  |  |  |\n| Resea and dev | rch elopmen4t5,765 |  | 34,550 |  | 31,370 |  |\n| Selling gen and adm | , eral inistrati2v9e,774 |  | 27,601 |  | 26,097 |  |\n| T | otal operating expens7e5s,539 |  | 62,151 |  | 57,467 |  |\n| Operating income | 158,063 |  | 133,050 |  | 123,216 |  |",
        "is_table": true
      }
    ]
  },
  {
    "id": "q001",
    "tag": "Direct Lookup",
    "ticker": "NVDA",
    "fiscal_year": 2026,
    "question": "Who is NVIDIA's President and Chief Executive Officer in the FY2026 10-K?",
    "answer": "NVIDIA's President and Chief Executive Officer is Jen-Hsun Huang [1], [3].",
    "abstained": false,
    "top_rerank_score": 0.998,
    "latency_ms": 8617.0,
    "retrieval_ms": 7619.3,
    "citations": [
      {
        "index": 1,
        "chunk_id": "NVDA_2026_v2_38_1d320bbee6e3",
        "company": "NVIDIA Corporation",
        "ticker": "NVDA",
        "fiscal_year": 2026,
        "section": "Item 1. Business",
        "page_number": 22,
        "snippet": "[Table | NVIDIA Corporation (NVDA) FY2026 | Item 1. Business | Page 22]\n| Jen-Hsun Huang | 63 | President and Chief Executive Officer |\n| --- | --- | --- |\n| Colette M. Kress | 58 | Executive Vice President and Chief Financial Officer |\n| Ajay K. Puri | 71 | Executive Vice President, Worldwide Field Operations |\n| Debora Shoquist | 71 | Executive Vice President, Operations |\n| Timothy S. Teter | 59 | Executive Vice President and General Counsel |",
        "is_table": true
      },
      {
        "index": 3,
        "chunk_id": "NVDA_2026_v2_322_545919740ac1",
        "company": "NVIDIA Corporation",
        "ticker": "NVDA",
        "fiscal_year": 2026,
        "section": "Item 16. Form 10",
        "page_number": 184,
        "snippet": "Signatures Pursuant to the requirements of Section 13 or 15(d) of the Securities Exchange Act of 1934, the Registrant has duly caused this report to be signed on its behalf by the undersigned, thereunto duly authorized, on February 25, 2026. NVIDIA Corporation By: /s/ Jen-Hsun Huang Jen-Hsun Huang President and Chief Executive O\ufb03cer Power of Attorney KNOW ALL PERSONS BY THESE PRESENTS, that each person whose signature appears below constitutes and appoints Jen-Hsun Huang and Colette M. Kress, and each or any one of them, his true and lawful attorney-in-fact and agent, with full power of substitution and resubstitution, for him and in his name, place and stead, in any and all capacities, to sign any and all amendments to this report, and to \ufb01le the same, with all exhibits thereto, and other documents in connection therewith, with the Securities and Exchange Commission, granting unto sa...",
        "is_table": false
      }
    ]
  },
  {
    "id": "q104",
    "tag": "Refusal Gate",
    "ticker": null,
    "fiscal_year": null,
    "question": "What was Alphabet's Google Cloud revenue in FY2025?",
    "answer": "I cannot verify this from the indexed filings.",
    "abstained": true,
    "top_rerank_score": 0.388,
    "latency_ms": 4448.0,
    "retrieval_ms": 4448.3,
    "citations": []
  }
];
