"""Layer 3: Provider-independent LLM interface and router."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Sequence

import numpy as np
from pydantic import BaseModel, Field


class LLMRequest(BaseModel):
    system_prompt: str
    user_prompt: str
    model: str
    temperature: float = 0.1
    max_tokens: int = 2048
    response_json_schema: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_executor: Callable[[str, dict[str, Any]], Any] | None = Field(default=None, exclude=True)
    max_tool_rounds: int = 4
    thinking_level: str | None = None


class LLMResponse(BaseModel):
    text: str
    parsed_json: dict[str, Any] | None = None
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    thought_tokens: int = 0
    latency_ms: int = 0
    tool_calls_made: list[dict[str, Any]] = Field(default_factory=list)


class EmbeddingResponse(BaseModel):
    """Normalized dense embedding batch response."""

    vectors: list[list[float]]
    provider: str
    model: str
    dimensions: int
    total_tokens: int = 0
    latency_ms: int = 0

    def to_numpy(self) -> list[np.ndarray]:
        return [np.asarray(v, dtype=np.float32) for v in self.vectors]


class ProviderError(RuntimeError):
    """Raised when an LLM or embedding provider request fails after retries."""


class LLMProvider(ABC):
    name: str = "base"

    @abstractmethod
    def complete(self, request: LLMRequest, api_key: str | None) -> LLMResponse:
        """Execute a completion request against an external or local LLM endpoint."""


class EmbeddingProvider(ABC):
    name: str = "base_embedding"

    @abstractmethod
    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        model: str,
        api_key: str | None = None,
        task_type: str = "RETRIEVAL_DOCUMENT",
        output_dimensionality: int = 256,
    ) -> EmbeddingResponse:
        """Generate L2-normalized dense embeddings for a sequence of texts."""
