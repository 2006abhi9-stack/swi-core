"""Concrete adapters for official Google GenAI SDK, Ollama, OpenAI-compatible, Anthropic, and Embeddings."""

from __future__ import annotations

import json
import time
from typing import Any, Callable, Sequence

import httpx
import numpy as np
from google import genai
from google.genai import _interactions as genai_interactions
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from swi.knowledge.vectors import LocalTextEmbedder
from swi.providers.base import (
    EmbeddingProvider,
    EmbeddingResponse,
    LLMProvider,
    LLMRequest,
    LLMResponse,
    ProviderError,
)


class _TransientHTTPError(ProviderError):
    pass


def _extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3:
            cleaned = "\n".join(lines[1:-1]).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(cleaned[start : end + 1])
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
        return None


def validate_structured_json(parsed: dict[str, Any] | None, schema: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(parsed, dict):
        raise ProviderError("Model returned non-JSON or non-object response when structured JSON was required.")
    if schema:
        required = schema.get("required") or []
        missing = [k for k in required if k not in parsed]
        if missing:
            raise ProviderError(f"Structured JSON output missing required fields: {', '.join(missing)}")
    return parsed


def _post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float, max_retries: int) -> dict[str, Any]:
    @retry(
        retry=retry_if_exception_type(_TransientHTTPError),
        stop=stop_after_attempt(max(1, max_retries + 1)),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=4.0),
        reraise=True,
    )
    def _send() -> dict[str, Any]:
        is_local = "127.0.0.1" in url or "localhost" in url or "[::1]" in url
        try:
            with httpx.Client(timeout=timeout, trust_env=not is_local) as client:
                resp = client.post(url, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            raise _TransientHTTPError(f"Network error contacting {url}: {exc}") from exc

        if resp.status_code in (429, 500, 502, 503, 504):
            raise _TransientHTTPError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        if resp.status_code >= 400:
            raise ProviderError(f"HTTP {resp.status_code}: {resp.text[:400]}")
        return resp.json()

    return _send()


def _l2_normalize(vec: Sequence[float]) -> list[float]:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr.tolist()


class GeminiProvider(LLMProvider):
    """Google Gemini provider powered by the official google-genai SDK (Interactions API)."""

    name = "gemini"

    def __init__(
        self,
        base_url: str = "https://generativelanguage.googleapis.com",
        timeout: float = 60.0,
        max_retries: int = 2,
        thinking_level: str = "low",
        client_factory: Callable[[str, genai_types.HttpOptions], Any] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.thinking_level = thinking_level
        self._client_factory = client_factory

    def _build_client(self, api_key: str) -> Any:
        http_kwargs: dict[str, Any] = {
            "timeout": max(1000, int(self.timeout * 1000)),
            "api_version": "v1beta",
        }
        clean_base = self.base_url.removesuffix("/v1beta").rstrip("/")
        if clean_base and clean_base != "https://generativelanguage.googleapis.com":
            http_kwargs["base_url"] = clean_base
        http_opts = genai_types.HttpOptions(**http_kwargs)
        if self._client_factory is not None:
            return self._client_factory(api_key, http_opts)
        return genai.Client(api_key=api_key, http_options=http_opts)

    @staticmethod
    def _extract_interaction_text(interaction: Any) -> str:
        out_txt = getattr(interaction, "output_text", None)
        if isinstance(out_txt, str) and out_txt.strip():
            return out_txt.strip()
        parts: list[str] = []
        for step in getattr(interaction, "steps", None) or []:
            if getattr(step, "type", None) == "model_output":
                for item in getattr(step, "content", None) or []:
                    txt = getattr(item, "text", None)
                    if isinstance(txt, str) and txt:
                        parts.append(txt)
        return "\n".join(parts).strip()

    @staticmethod
    def _classify_and_raise(exc: Exception) -> None:
        if isinstance(exc, (genai_interactions.APITimeoutError, genai_interactions.APIConnectionError, httpx.TimeoutException)):
            raise _TransientHTTPError(f"Gemini transient network/timeout error: {exc}") from exc
        if isinstance(exc, genai_interactions.RateLimitError):
            raise _TransientHTTPError(f"Gemini rate limit / quota exceeded (429): {exc}") from exc
        if isinstance(exc, genai_interactions.InternalServerError):
            raise _TransientHTTPError(f"Gemini server error (5xx): {exc}") from exc
        if isinstance(exc, genai_interactions.APIStatusError):
            code = getattr(exc, "status_code", 0)
            if code in (429, 500, 502, 503, 504):
                raise _TransientHTTPError(f"Gemini transient HTTP {code}: {exc}") from exc
            if code in (401, 403):
                raise ProviderError(f"Gemini authentication/permission error (HTTP {code}): check GEMINI_API_KEY.") from exc
            raise ProviderError(f"Gemini API error (HTTP {code}): {exc}") from exc
        if isinstance(exc, genai_errors.APIError):
            code = getattr(exc, "code", None) or getattr(exc, "status", None)
            if code in (429, 500, 502, 503, 504):
                raise _TransientHTTPError(f"Gemini transient API error ({code}): {exc}") from exc
            raise ProviderError(f"Gemini API error ({code}): {exc}") from exc
        if isinstance(exc, (genai_interactions.AuthenticationError, genai_interactions.PermissionDeniedError)):
            raise ProviderError(f"Gemini authentication/permission error: {exc}") from exc
        if isinstance(exc, genai_interactions.APIError):
            raise ProviderError(f"Gemini Interactions error: {exc}") from exc
        raise ProviderError(f"Gemini SDK error: {exc}") from exc

    def complete(self, request: LLMRequest, api_key: str | None) -> LLMResponse:
        if not api_key:
            raise ProviderError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not configured.")

        client = self._build_client(api_key)

        @retry(
            retry=retry_if_exception_type(_TransientHTTPError),
            stop=stop_after_attempt(max(1, self.max_retries + 1)),
            wait=wait_exponential(multiplier=0.5, min=0.5, max=4.0),
            reraise=True,
        )
        def _create_interaction(kwargs: dict[str, Any]) -> Any:
            try:
                return client.interactions.create(**kwargs)
            except Exception as exc:
                self._classify_and_raise(exc)

        gen_cfg: dict[str, Any] = {
            "max_output_tokens": max(request.max_tokens, 2048),
        }
        tlevel = request.thinking_level or self.thinking_level
        if tlevel and request.model.startswith(("gemini-3", "gemini-4")):
            gen_cfg["thinking_level"] = tlevel

        base_kwargs: dict[str, Any] = {
            "model": request.model,
            "system_instruction": request.system_prompt,
            "generation_config": gen_cfg,
            "timeout": self.timeout,
        }
        if request.response_json_schema is not None:
            base_kwargs["response_format"] = request.response_json_schema
            base_kwargs["response_mime_type"] = "application/json"

        tool_decls: list[dict[str, Any]] | None = None
        if request.tools:
            tool_decls = [
                {
                    "type": "function",
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["parameters"],
                }
                for t in request.tools
            ]
            base_kwargs["tools"] = tool_decls
            base_kwargs["store"] = True
        else:
            base_kwargs["store"] = False

        t0 = time.perf_counter()
        interaction = _create_interaction({**base_kwargs, "input": request.user_prompt})

        prompt_tokens = 0
        completion_tokens = 0
        thought_tokens = 0
        tool_calls_made: list[dict[str, Any]] = []

        def _acc_usage(inter: Any) -> None:
            nonlocal prompt_tokens, completion_tokens, thought_tokens
            usage = getattr(inter, "usage", None)
            if usage is not None:
                prompt_tokens += int(getattr(usage, "total_input_tokens", 0) or getattr(usage, "initial_input_tokens", 0) or 0)
                completion_tokens += int(getattr(usage, "total_output_tokens", 0) or 0)
                thought_tokens += int(getattr(usage, "total_thought_tokens", 0) or 0)

        _acc_usage(interaction)

        # Tool-calling loop (Interactions API function_call -> function_result steps)
        rounds = 0
        while rounds < max(1, request.max_tool_rounds):
            steps = getattr(interaction, "steps", None) or []
            fn_calls = [s for s in steps if getattr(s, "type", None) == "function_call"]
            if not fn_calls or request.tool_executor is None:
                break

            rounds += 1
            tool_results: list[dict[str, Any]] = []
            for fc in fn_calls:
                fn_name = str(getattr(fc, "name", ""))
                fn_args = dict(getattr(fc, "arguments", None) or {})
                call_id = str(getattr(fc, "id", ""))
                is_err = False
                try:
                    raw_res = request.tool_executor(fn_name, fn_args)
                    res_str = raw_res if isinstance(raw_res, str) else json.dumps(raw_res, ensure_ascii=False)
                except Exception as exc:
                    is_err = True
                    res_str = json.dumps({"error": str(exc)}, ensure_ascii=False)
                tool_calls_made.append({"name": fn_name, "arguments": fn_args, "is_error": is_err})
                tool_results.append(
                    {
                        "type": "function_result",
                        "call_id": call_id,
                        "name": fn_name,
                        "result": res_str,
                        "is_error": is_err,
                    }
                )

            next_kwargs = {
                **base_kwargs,
                "previous_interaction_id": interaction.id,
                "input": tool_results,
            }
            interaction = _create_interaction(next_kwargs)
            _acc_usage(interaction)

        latency = int((time.perf_counter() - t0) * 1000)
        if getattr(interaction, "status", None) == "failed":
            errs = getattr(interaction, "errors", None) or "unknown interaction failure"
            raise ProviderError(f"Gemini interaction failed: {errs}")

        text = self._extract_interaction_text(interaction)
        parsed_json: dict[str, Any] | None = None
        if request.response_json_schema is not None:
            parsed_json = validate_structured_json(_extract_json_object(text), request.response_json_schema)

        return LLMResponse(
            text=text,
            parsed_json=parsed_json,
            provider=self.name,
            model=request.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            thought_tokens=thought_tokens,
            latency_ms=latency,
            tool_calls_made=tool_calls_made,
        )


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Dedicated Google Gemini embedding provider using client.models.embed_content."""

    name = "gemini"

    def __init__(
        self,
        base_url: str = "https://generativelanguage.googleapis.com",
        timeout: float = 45.0,
        client_factory: Callable[[str, genai_types.HttpOptions], Any] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client_factory = client_factory

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        model: str = "gemini-embedding-001",
        api_key: str | None = None,
        task_type: str = "RETRIEVAL_DOCUMENT",
        output_dimensionality: int = 256,
    ) -> EmbeddingResponse:
        if not api_key:
            raise ProviderError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not configured for Gemini embeddings.")
        if not texts:
            return EmbeddingResponse(vectors=[], provider=self.name, model=model, dimensions=output_dimensionality)

        http_kwargs: dict[str, Any] = {"timeout": max(1000, int(self.timeout * 1000))}
        clean_base = self.base_url.removesuffix("/v1beta").rstrip("/")
        if clean_base and clean_base != "https://generativelanguage.googleapis.com":
            http_kwargs["base_url"] = clean_base
        http_opts = genai_types.HttpOptions(**http_kwargs)
        client = self._client_factory(api_key, http_opts) if self._client_factory else genai.Client(api_key=api_key, http_options=http_opts)

        t0 = time.perf_counter()
        try:
            resp = client.models.embed_content(
                model=model,
                contents=list(texts),
                config=genai_types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=output_dimensionality,
                ),
            )
        except Exception as exc:
            raise ProviderError(f"Gemini embedding call failed ({model}): {exc}") from exc

        latency = int((time.perf_counter() - t0) * 1000)
        vecs = [_l2_normalize(emb.values) for emb in (getattr(resp, "embeddings", None) or [])]
        dims = len(vecs[0]) if vecs else output_dimensionality
        usage = getattr(resp, "usage_metadata", None)
        toks = int(getattr(usage, "total_token_count", 0) or 0) if usage else 0
        return EmbeddingResponse(
            vectors=vecs,
            provider=self.name,
            model=model,
            dimensions=dims,
            total_tokens=toks,
            latency_ms=latency,
        )


class LocalHashEmbeddingProvider(EmbeddingProvider):
    """Offline deterministic feature-hashed embedding provider (zero external cost)."""

    name = "none"

    def __init__(self, dims: int = 256) -> None:
        self._embedder = LocalTextEmbedder(dims=dims)

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        model: str = "local-hash-256",
        api_key: str | None = None,
        task_type: str = "RETRIEVAL_DOCUMENT",
        output_dimensionality: int = 256,
    ) -> EmbeddingResponse:
        t0 = time.perf_counter()
        vecs = [self._embedder.embed(t).tolist() for t in texts]
        latency = int((time.perf_counter() - t0) * 1000)
        return EmbeddingResponse(
            vectors=vecs,
            provider=self.name,
            model=model or "local-hash-256",
            dimensions=self._embedder.dims,
            total_tokens=0,
            latency_ms=latency,
        )


class OllamaEmbeddingProvider(EmbeddingProvider):
    """Optional local Ollama embedding provider (/api/embed)."""

    name = "ollama"

    def __init__(self, base_url: str = "http://127.0.0.1:11434", timeout: float = 45.0, max_retries: int = 1) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        model: str = "nomic-embed-text",
        api_key: str | None = None,
        task_type: str = "RETRIEVAL_DOCUMENT",
        output_dimensionality: int = 256,
    ) -> EmbeddingResponse:
        if not texts:
            return EmbeddingResponse(vectors=[], provider=self.name, model=model, dimensions=output_dimensionality)
        t0 = time.perf_counter()
        data = _post_json(
            f"{self.base_url}/api/embed",
            {"Content-Type": "application/json"},
            {"model": model, "input": list(texts)},
            self.timeout,
            self.max_retries,
        )
        latency = int((time.perf_counter() - t0) * 1000)
        raw_vecs = data.get("embeddings") or []
        vecs = [_l2_normalize(v) for v in raw_vecs]
        dims = len(vecs[0]) if vecs else output_dimensionality
        return EmbeddingResponse(
            vectors=vecs,
            provider=self.name,
            model=model,
            dimensions=dims,
            total_tokens=int(data.get("prompt_eval_count", 0) or 0),
            latency_ms=latency,
        )


class OpenAICompatibleProvider(LLMProvider):
    def __init__(self, name: str, base_url: str, timeout: float = 45.0, max_retries: int = 2) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries

    def complete(self, request: LLMRequest, api_key: str | None) -> LLMResponse:
        if self.name == "openai" and not api_key:
            raise ProviderError("OPENAI_API_KEY is not configured.")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload: dict[str, Any] = {
            "model": request.model,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
        }
        if request.response_json_schema is not None:
            payload["response_format"] = {"type": "json_object"}

        t0 = time.perf_counter()
        data = _post_json(f"{self.base_url}/chat/completions", headers, payload, self.timeout, self.max_retries)
        latency = int((time.perf_counter() - t0) * 1000)
        text = data.get("choices", [{}])[0].get("message", {}).get("content", "") or ""
        usage = data.get("usage", {})
        parsed = (
            validate_structured_json(_extract_json_object(text), request.response_json_schema)
            if request.response_json_schema is not None
            else None
        )
        return LLMResponse(
            text=text,
            parsed_json=parsed,
            provider=self.name,
            model=request.model,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            latency_ms=latency,
        )


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, base_url: str, timeout: float = 45.0, max_retries: int = 2) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries

    def complete(self, request: LLMRequest, api_key: str | None) -> LLMResponse:
        if not api_key:
            raise ProviderError("ANTHROPIC_API_KEY is not configured.")
        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
        user_msg = request.user_prompt
        if request.response_json_schema is not None:
            user_msg += "\n\nRespond strictly with valid JSON matching the requested schema."
        payload = {
            "model": request.model,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "system": request.system_prompt,
            "messages": [{"role": "user", "content": user_msg}],
        }
        t0 = time.perf_counter()
        data = _post_json(f"{self.base_url}/messages", headers, payload, self.timeout, self.max_retries)
        latency = int((time.perf_counter() - t0) * 1000)
        parts = [blk.get("text", "") for blk in data.get("content", []) if blk.get("type") == "text"]
        text = "\n".join(parts).strip()
        usage = data.get("usage", {})
        parsed = (
            validate_structured_json(_extract_json_object(text), request.response_json_schema)
            if request.response_json_schema is not None
            else None
        )
        return LLMResponse(
            text=text,
            parsed_json=parsed,
            provider=self.name,
            model=request.model,
            prompt_tokens=int(usage.get("input_tokens", 0)),
            completion_tokens=int(usage.get("output_tokens", 0)),
            latency_ms=latency,
        )


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(self, base_url: str, timeout: float = 60.0, max_retries: int = 1) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries

    def complete(self, request: LLMRequest, api_key: str | None) -> LLMResponse:
        headers = {"Content-Type": "application/json"}
        payload: dict[str, Any] = {
            "model": request.model,
            "stream": False,
            "options": {"temperature": request.temperature, "num_predict": request.max_tokens},
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
        }
        if request.response_json_schema is not None:
            payload["format"] = "json"
        t0 = time.perf_counter()
        data = _post_json(f"{self.base_url}/api/chat", headers, payload, self.timeout, self.max_retries)
        latency = int((time.perf_counter() - t0) * 1000)
        text = data.get("message", {}).get("content", "") or ""
        parsed = (
            validate_structured_json(_extract_json_object(text), request.response_json_schema)
            if request.response_json_schema is not None
            else None
        )
        return LLMResponse(
            text=text,
            parsed_json=parsed,
            provider=self.name,
            model=request.model,
            prompt_tokens=int(data.get("prompt_eval_count", 0)),
            completion_tokens=int(data.get("eval_count", 0)),
            latency_ms=latency,
        )
