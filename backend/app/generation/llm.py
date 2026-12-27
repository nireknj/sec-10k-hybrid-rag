"""Google Gemini LLM client supporting synchronous and streaming generation."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

from google import genai
from google.genai import types
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import settings
from app.generation.prompts import SYSTEM_PROMPT


@dataclass
class GenerationResult:
    """Generated text plus token usage for cost estimation."""

    text: str
    input_tokens: int
    output_tokens: int


class LLMClient(Protocol):
    """Protocol for LLM generation clients."""

    def generate(self, prompt: str, system_prompt: str = SYSTEM_PROMPT) -> GenerationResult: ...

    def stream_generate(
        self, prompt: str, system_prompt: str = SYSTEM_PROMPT
    ) -> Iterator[str]: ...


class GeminiClient:
    """Google Gemini client using the official google-genai SDK."""

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        self._api_key = api_key if api_key is not None else settings.gemini_api_key
        self._model = model or settings.gemini_model
        self._client: genai.Client | None = None

    def _get_client(self) -> genai.Client:
        if self._client is None:
            if not self._api_key:
                raise RuntimeError("GEMINI_API_KEY is not configured.")
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1.5, min=1.5, max=15),
        reraise=True,
    )
    def generate(self, prompt: str, system_prompt: str = SYSTEM_PROMPT) -> GenerationResult:
        client = self._get_client()
        response = client.models.generate_content(
            model=self._model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.0,
            ),
        )
        text = response.text or ""
        usage = response.usage_metadata
        in_tok = int(usage.prompt_token_count or 0) if usage else 0
        out_tok = int(usage.candidates_token_count or 0) if usage else 0
        return GenerationResult(text=text, input_tokens=in_tok, output_tokens=out_tok)

    def stream_generate(
        self, prompt: str, system_prompt: str = SYSTEM_PROMPT
    ) -> Iterator[str]:
        client = self._get_client()
        stream = client.models.generate_content_stream(
            model=self._model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.0,
            ),
        )
        for chunk in stream:
            if chunk.text:
                yield chunk.text
