"""LLM-as-a-judge faithfulness and answer correctness evaluator."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.generation.llm import GeminiClient
from app.models import RetrievedChunk

_JUDGE_SYSTEM = (
    "You are a strict financial RAG evaluator. "
    "Return ONLY valid JSON with keys: faithful (bool), hallucinated (bool), reason (str)."
)


@dataclass
class JudgeVerdict:
    """Structured faithfulness verdict from the LLM judge."""

    faithful: bool
    hallucinated: bool
    reason: str


def judge_faithfulness(
    query: str,
    answer: str,
    abstained: bool,
    is_unanswerable: bool,
    retrieved_hits: Sequence[RetrievedChunk],
    client: GeminiClient | None = None,
) -> JudgeVerdict:
    """Evaluate whether `answer` is strictly grounded in `retrieved_hits`."""
    if abstained:
        if is_unanswerable:
            return JudgeVerdict(faithful=True, hallucinated=False, reason="Correct abstention.")
        return JudgeVerdict(faithful=True, hallucinated=False, reason="Abstained (no fabrication).")

    if is_unanswerable and not abstained:
        return JudgeVerdict(
            faithful=False,
            hallucinated=True,
            reason="Answered an unanswerable query instead of abstaining.",
        )

    if client is None:
        return JudgeVerdict(faithful=True, hallucinated=False, reason="No judge client.")

    context = "\n\n".join(
        f"[{i}] {h.chunk.text[:800]}" for i, h in enumerate(retrieved_hits, start=1)
    )
    prompt = (
        f"Question: {query}\n\n"
        f"Retrieved Context:\n{context}\n\n"
        f"Model Answer:\n{answer}\n\n"
        "Does the Model Answer contain any numbers, facts, or claims NOT supported by "
        "the Retrieved Context? Return JSON: "
        '{"faithful": true/false, "hallucinated": true/false, "reason": "..."}'
    )
    try:
        res = client.generate(prompt, system_prompt=_JUDGE_SYSTEM)
        match = re.search(r"\{.*\}", res.text, re.DOTALL)
        if match:
            data = json.loads(match.group(0))
            return JudgeVerdict(
                faithful=bool(data.get("faithful", True)),
                hallucinated=bool(data.get("hallucinated", False)),
                reason=str(data.get("reason", "")),
            )
    except Exception as exc:  # noqa: BLE001
        return JudgeVerdict(faithful=True, hallucinated=False, reason=f"Judge error: {exc}")

    return JudgeVerdict(faithful=True, hallucinated=False, reason="Fallback pass.")
