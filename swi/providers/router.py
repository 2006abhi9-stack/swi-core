"""Centralized ProviderRouter enforcing task selection, context limits, embeddings, and usage logging."""

from __future__ import annotations

from typing import Any, Callable, Sequence

from swi.config import ModelProviderConfig, PrivacyBoundaryConfig, ProviderName, RuntimeKeyStore, TaskType
from swi.knowledge.store import KnowledgeStore
from swi.providers.adapters import (
    AnthropicProvider,
    GeminiEmbeddingProvider,
    GeminiProvider,
    LocalHashEmbeddingProvider,
    OllamaEmbeddingProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
)
from swi.providers.base import (
    EmbeddingProvider,
    EmbeddingResponse,
    LLMProvider,
    LLMRequest,
    LLMResponse,
    ProviderError,
)


class ProviderRouter:
    """Dispatches reasoning and embedding tasks without vendor lock-in or silent fallbacks."""

    def __init__(
        self,
        config: ModelProviderConfig,
        privacy: PrivacyBoundaryConfig,
        key_store: RuntimeKeyStore,
        store: KnowledgeStore | None = None,
    ) -> None:
        self.config = config
        self.privacy = privacy
        self.key_store = key_store
        self.store = store
        self._custom_providers: dict[str, LLMProvider] = {}
        self._custom_embedding_providers: dict[str, EmbeddingProvider] = {}

    def register_provider(self, name: str, provider: LLMProvider) -> None:
        self._custom_providers[name] = provider

    def register_embedding_provider(self, name: str, provider: EmbeddingProvider) -> None:
        self._custom_embedding_providers[name] = provider

    def _resolve_adapter(self, provider: ProviderName) -> LLMProvider | None:
        if provider == "none":
            return None
        if provider in self._custom_providers:
            return self._custom_providers[provider]
        if provider == "gemini":
            return GeminiProvider(
                base_url=self.config.gemini_base_url,
                timeout=self.config.request_timeout_seconds,
                max_retries=self.config.max_retries,
                thinking_level=self.config.gemini_thinking_level,
            )
        if provider == "openai":
            return OpenAICompatibleProvider(
                "openai", self.config.openai_base_url, self.config.request_timeout_seconds, self.config.max_retries
            )
        if provider == "openai_compatible":
            return OpenAICompatibleProvider(
                "openai_compatible",
                self.config.openai_compatible_base_url,
                self.config.request_timeout_seconds,
                self.config.max_retries,
            )
        if provider == "anthropic":
            return AnthropicProvider(
                self.config.anthropic_base_url, self.config.request_timeout_seconds, self.config.max_retries
            )
        if provider == "ollama":
            return OllamaProvider(
                self.config.ollama_base_url, self.config.request_timeout_seconds, self.config.max_retries
            )
        return None

    def _resolve_embedding_adapter(self, provider: ProviderName) -> EmbeddingProvider:
        if provider in self._custom_embedding_providers:
            return self._custom_embedding_providers[provider]
        if provider == "gemini":
            return GeminiEmbeddingProvider(
                base_url=self.config.gemini_base_url,
                timeout=self.config.request_timeout_seconds,
            )
        if provider == "ollama":
            return OllamaEmbeddingProvider(
                base_url=self.config.ollama_base_url,
                timeout=self.config.request_timeout_seconds,
                max_retries=self.config.max_retries,
            )
        return LocalHashEmbeddingProvider(dims=256)

    def is_available(self, task: TaskType) -> tuple[bool, str]:
        spec = self.config.resolve_task(task)
        if spec.provider == "none":
            if task == "embeddings":
                return True, "local:local-hash-256"
            return False, "No LLM provider configured (running in deterministic mode)."
        if not self.privacy.allow_external_llm_transmission and spec.provider not in ("ollama", "openai_compatible"):
            return False, "External model transmission disabled by local privacy boundary."
        if task == "embeddings" and spec.provider in self._custom_embedding_providers:
            return True, f"custom:{spec.provider}:{spec.model}"
        if task != "embeddings" and spec.provider in self._custom_providers:
            return True, f"custom:{spec.provider}:{spec.model}"
        if spec.provider in ("openai", "anthropic", "gemini") and not self.key_store.get_key(spec.provider):
            return (
                False,
                f"API key missing for provider '{spec.provider}'. Set {self.key_store.ENV_MAP.get(spec.provider, 'API_KEY')} or update Providers & Privacy.",
            )
        return True, f"{spec.provider}:{spec.model}"

    def complete(
        self,
        *,
        workspace_id: str,
        task: TaskType,
        system_prompt: str,
        user_prompt: str,
        response_json_schema: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_executor: Callable[[str, dict[str, Any]], Any] | None = None,
        max_tool_rounds: int = 4,
    ) -> LLMResponse | None:
        available, _reason = self.is_available(task)
        if not available:
            return None

        spec = self.config.resolve_task(task)
        adapter = self._resolve_adapter(spec.provider)
        if adapter is None:
            return None

        # Enforce privacy context-minimization cap
        max_chars = max(1000, self.privacy.max_llm_context_chars)
        bounded_user = user_prompt[:max_chars]
        if len(user_prompt) > max_chars:
            bounded_user += "\n\n[Context truncated by SWI privacy minimization limit]"

        req = LLMRequest(
            system_prompt=system_prompt,
            user_prompt=bounded_user,
            model=spec.model,
            temperature=spec.temperature,
            max_tokens=spec.max_tokens,
            response_json_schema=response_json_schema,
            tools=tools,
            tool_executor=tool_executor,
            max_tool_rounds=max_tool_rounds,
            thinking_level=self.config.gemini_thinking_level if spec.provider == "gemini" else None,
        )
        api_key = self.key_store.get_key(spec.provider)

        try:
            resp = adapter.complete(req, api_key)
            if self.store:
                self.store.log_llm_usage(
                    workspace_id=workspace_id,
                    task_type=task,
                    provider=resp.provider,
                    model=resp.model,
                    prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens + resp.thought_tokens,
                    latency_ms=resp.latency_ms,
                    success=True,
                )
            return resp
        except Exception as exc:
            if self.store:
                self.store.log_llm_usage(
                    workspace_id=workspace_id,
                    task_type=task,
                    provider=spec.provider,
                    model=spec.model,
                    prompt_tokens=0,
                    completion_tokens=0,
                    latency_ms=0,
                    success=False,
                    error_message=str(exc),
                )
            # Never silently fall back to another provider; surface exact provider failure.
            raise ProviderError(f"{spec.provider}/{spec.model} failed: {exc}") from exc

    def embed_texts(
        self,
        *,
        workspace_id: str,
        texts: Sequence[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        output_dimensionality: int = 256,
    ) -> EmbeddingResponse:
        spec = self.config.resolve_task("embeddings")
        avail, reason = self.is_available("embeddings")
        if not avail:
            raise ProviderError(f"Embedding provider '{spec.provider}' unavailable: {reason}")
        adapter = self._resolve_embedding_adapter(spec.provider)
        api_key = self.key_store.get_key(spec.provider) if spec.provider != "none" else None
        resp = adapter.embed_texts(
            texts,
            model=spec.model or "local-hash-256",
            api_key=api_key,
            task_type=task_type,
            output_dimensionality=output_dimensionality,
        )
        if self.store and resp.provider != "none":
            self.store.log_llm_usage(
                workspace_id=workspace_id,
                task_type="embeddings",
                provider=resp.provider,
                model=resp.model,
                prompt_tokens=resp.total_tokens,
                completion_tokens=0,
                latency_ms=resp.latency_ms,
                success=True,
            )
        return resp
