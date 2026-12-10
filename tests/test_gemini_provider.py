"""Comprehensive tests for Google Gemini SDK integration, structured outputs, tool calling, embeddings, error handling, and Ollama optionality."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from google.genai import _interactions as genai_interactions

from swi.analysis.pipeline import WorkspacePipeline
from swi.api.app import create_app
from swi.config import RuntimeKeyStore, SWISettings, TaskModelSpec
from swi.knowledge.store import KnowledgeStore
from swi.providers.adapters import (
    GeminiEmbeddingProvider,
    GeminiProvider,
    LocalHashEmbeddingProvider,
    validate_structured_json,
)
from swi.providers.base import LLMProvider, LLMRequest, LLMResponse, ProviderError
from swi.providers.router import ProviderRouter
from swi.strategist.engine import StrategistEngine


def _make_interaction(
    *,
    inter_id: str = "inter_1",
    steps: list[Any] | None = None,
    output_text: str = "",
    input_tokens: int = 80,
    output_tokens: int = 30,
    thought_tokens: int = 12,
    status: str = "completed",
) -> SimpleNamespace:
    return SimpleNamespace(
        id=inter_id,
        status=status,
        steps=steps or [],
        output_text=output_text,
        usage=SimpleNamespace(
            total_input_tokens=input_tokens,
            initial_input_tokens=input_tokens,
            total_output_tokens=output_tokens,
            total_thought_tokens=thought_tokens,
        ),
    )


class _FakeGeminiClient:
    def __init__(self, handler: Any, embed_handler: Any = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.embed_calls: list[dict[str, Any]] = []
        self._handler = handler
        self._embed_handler = embed_handler
        self.interactions = SimpleNamespace(create=self._create)
        self.models = SimpleNamespace(embed_content=self._embed_content)

    def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._handler(self, kwargs)

    def _embed_content(self, **kwargs: Any) -> Any:
        self.embed_calls.append(kwargs)
        if self._embed_handler is None:
            vecs = [[1.0] + [0.0] * 255 for _ in kwargs.get("contents", [])]
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=v) for v in vecs],
                usage_metadata=SimpleNamespace(total_token_count=len(vecs) * 8),
            )
        return self._embed_handler(self, kwargs)


class _SpyOllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(self) -> None:
        self.calls: list[LLMRequest] = []

    def complete(self, request: LLMRequest, api_key: str | None) -> LLMResponse:
        self.calls.append(request)
        return LLMResponse(
            text="Local Ollama synthesis response.",
            provider="ollama",
            model=request.model,
            prompt_tokens=40,
            completion_tokens=15,
            latency_ms=5,
        )


def test_gemini_defaults_model_selection_and_ollama_selectability() -> None:
    settings = SWISettings()
    assert settings.providers.default_provider == "gemini"
    assert settings.providers.gemini_thinking_level == "low"

    qa_spec = settings.providers.resolve_task("qa_synthesis")
    enrich_spec = settings.providers.resolve_task("semantic_enrichment")
    emb_spec = settings.providers.resolve_task("embeddings")

    assert qa_spec.provider == "gemini"
    assert qa_spec.model == "gemini-3.8-flash"
    assert enrich_spec.provider == "gemini"
    assert enrich_spec.model == "gemini-3.8-flash"
    # Embeddings remain separate from the reasoning model
    assert emb_spec.provider == "none"
    assert emb_spec.model == ""

    # Switching to Ollama dynamically resolves Ollama model without per-task provider overrides
    settings.providers.default_provider = "ollama"
    ollama_qa = settings.providers.resolve_task("qa_synthesis")
    assert ollama_qa.provider == "ollama"
    assert ollama_qa.model == "qwen3:4b"

    # Explicit custom Gemini model selection overrides default
    settings.providers.default_provider = "gemini"
    settings.providers.tasks["qa_synthesis"] = TaskModelSpec(provider="gemini", model="gemini-4-argon")
    custom_qa = settings.providers.resolve_task("qa_synthesis")
    assert custom_qa.provider == "gemini"
    assert custom_qa.model == "gemini-4-argon"


def test_gemini_provider_structured_json_thinking_and_validation() -> None:
    captured_clients: list[_FakeGeminiClient] = []

    def _ok_handler(client: _FakeGeminiClient, kwargs: dict[str, Any]) -> Any:
        payload = json.dumps(
            {
                "responsibility": "Validates JWT session tokens.",
                "assumptions": "Assumes HS256 signing key is set.",
                "inconsistencies": "None",
            }
        )
        return _make_interaction(
            steps=[SimpleNamespace(type="model_output", content=[SimpleNamespace(text=payload)])],
            input_tokens=110,
            output_tokens=42,
            thought_tokens=18,
        )

    def _factory(api_key: str, http_opts: Any) -> _FakeGeminiClient:
        cli = _FakeGeminiClient(_ok_handler)
        captured_clients.append(cli)
        return cli

    provider = GeminiProvider(thinking_level="low", client_factory=_factory)
    schema = {
        "type": "object",
        "properties": {
            "responsibility": {"type": "string"},
            "assumptions": {"type": "string"},
            "inconsistencies": {"type": "string"},
        },
        "required": ["responsibility", "assumptions", "inconsistencies"],
    }
    resp = provider.complete(
        LLMRequest(
            system_prompt="Analyze symbol.",
            user_prompt="def verify_jwt(): ...",
            model="gemini-3.8-flash",
            max_tokens=1024,
            response_json_schema=schema,
            thinking_level="medium",
        ),
        api_key="AIzaFakeKey123456",
    )

    assert resp.provider == "gemini"
    assert resp.model == "gemini-3.8-flash"
    assert resp.parsed_json is not None
    assert resp.parsed_json["responsibility"] == "Validates JWT session tokens."
    assert resp.prompt_tokens == 110
    assert resp.completion_tokens == 42
    assert resp.thought_tokens == 18

    sent_kwargs = captured_clients[0].calls[0]
    assert sent_kwargs["response_format"] == schema
    assert sent_kwargs["response_mime_type"] == "application/json"
    assert sent_kwargs["generation_config"]["thinking_level"] == "medium"
    # Gemini 3.x / 4.x must not pass temperature/top_p/top_k
    assert "temperature" not in sent_kwargs["generation_config"]
    assert "top_p" not in sent_kwargs["generation_config"]
    assert "top_k" not in sent_kwargs["generation_config"]

    # Validation rejects missing required keys or malformed JSON
    with pytest.raises(ProviderError):
        validate_structured_json({"responsibility": "Incomplete"}, schema)

    bad_provider = GeminiProvider(
        client_factory=lambda k, o: _FakeGeminiClient(
            lambda c, kw: _make_interaction(output_text="not valid json")
        )
    )
    with pytest.raises(ProviderError, match="non-JSON"):
        bad_provider.complete(
            LLMRequest(system_prompt="s", user_prompt="u", model="gemini-3.8-flash", response_json_schema=schema),
            api_key="AIzaFakeKey123456",
        )


def test_gemini_provider_function_calling_loop_and_usage_accumulation() -> None:
    turn_clients: list[_FakeGeminiClient] = []

    def _tool_handler(client: _FakeGeminiClient, kwargs: dict[str, Any]) -> Any:
        if len(client.calls) == 1:
            return _make_interaction(
                inter_id="inter_turn_1",
                steps=[
                    SimpleNamespace(
                        type="function_call",
                        id="fc_1",
                        name="read_workspace_file_lines",
                        arguments={"rel_path": "auth.py", "start_line": 1, "end_line": 10},
                    )
                ],
                input_tokens=100,
                output_tokens=20,
                thought_tokens=8,
            )
        return _make_interaction(
            inter_id="inter_turn_2",
            steps=[
                SimpleNamespace(
                    type="model_output",
                    content=[SimpleNamespace(text="Verified from `auth.py:L1-L3`: `login()` validates credentials.")],
                )
            ],
            input_tokens=140,
            output_tokens=35,
            thought_tokens=10,
        )

    def _factory(api_key: str, http_opts: Any) -> _FakeGeminiClient:
        cli = _FakeGeminiClient(_tool_handler)
        turn_clients.append(cli)
        return cli

    executed: list[tuple[str, dict[str, Any]]] = []

    def _exec(name: str, args: dict[str, Any]) -> dict[str, Any]:
        executed.append((name, args))
        return {"file": args["rel_path"], "content": "def login(): return True"}

    provider = GeminiProvider(client_factory=_factory)
    tools = [
        {
            "name": "read_workspace_file_lines",
            "description": "Read a line slice from an indexed non-secret workspace file.",
            "parameters": {
                "type": "object",
                "properties": {"rel_path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}},
                "required": ["rel_path"],
            },
        }
    ]
    resp = provider.complete(
        LLMRequest(
            system_prompt="Use SWI tools.",
            user_prompt="How does login work?",
            model="gemini-3.8-flash",
            tools=tools,
            tool_executor=_exec,
            max_tool_rounds=4,
        ),
        api_key="AIzaFakeKey123456",
    )

    assert len(turn_clients[0].calls) == 2
    second_call = turn_clients[0].calls[1]
    assert second_call["previous_interaction_id"] == "inter_turn_1"
    assert second_call["input"][0]["type"] == "function_result"
    assert second_call["input"][0]["call_id"] == "fc_1"
    assert second_call["input"][0]["is_error"] is False
    assert "def login()" in second_call["input"][0]["result"]

    assert executed == [("read_workspace_file_lines", {"rel_path": "auth.py", "start_line": 1, "end_line": 10})]
    assert len(resp.tool_calls_made) == 1
    assert resp.tool_calls_made[0]["name"] == "read_workspace_file_lines"
    assert resp.prompt_tokens == 240
    assert resp.completion_tokens == 55
    assert resp.thought_tokens == 18


def test_gemini_transient_retry_vs_auth_fail_fast_and_no_silent_fallback_to_ollama(tmp_path: Path) -> None:
    req_stub = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/interactions")
    resp_429 = httpx.Response(429, request=req_stub)
    resp_401 = httpx.Response(401, request=req_stub)

    attempts = {"count": 0}

    def _flaky_handler(client: _FakeGeminiClient, kwargs: dict[str, Any]) -> Any:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise genai_interactions.RateLimitError("rate limit exceeded", response=resp_429, body={"error": "429"})
        return _make_interaction(output_text="Recovered after transient 429")

    retrying_prov = GeminiProvider(max_retries=2, client_factory=lambda k, o: _FakeGeminiClient(_flaky_handler))
    ok = retrying_prov.complete(LLMRequest(system_prompt="s", user_prompt="u", model="gemini-3.8-flash"), api_key="AIzaKey")
    assert attempts["count"] == 2
    assert "Recovered" in ok.text

    auth_attempts = {"count": 0}

    def _auth_fail_handler(client: _FakeGeminiClient, kwargs: dict[str, Any]) -> Any:
        auth_attempts["count"] += 1
        raise genai_interactions.AuthenticationError("invalid api key", response=resp_401, body={"error": "401"})

    auth_fail_prov = GeminiProvider(max_retries=2, client_factory=lambda k, o: _FakeGeminiClient(_auth_fail_handler))

    proj = tmp_path / "repo"
    proj.mkdir()
    (proj / "app.py").write_text("def handle_request() -> str:\n    return 'ok'\n", encoding="utf-8")

    settings = SWISettings(db_path=tmp_path / "fail_no_fallback.db")
    settings.providers.default_provider = "gemini"
    key_store = RuntimeKeyStore()
    key_store.set_key("gemini", "AIzaInvalidKeyForTest")
    store = KnowledgeStore(settings.resolved_db_path())
    router = ProviderRouter(settings.providers, settings.privacy, key_store, store)
    spy_ollama = _SpyOllamaProvider()
    router.register_provider("gemini", auth_fail_prov)
    router.register_provider("ollama", spy_ollama)

    pipeline = WorkspacePipeline(settings, store, router)
    strategist = StrategistEngine(settings, store, router)
    ws = store.register_workspace(proj)
    pipeline.analyze_workspace(ws["workspace_id"], run_semantic_enrichment=False)

    # Router raises ProviderError directly and NEVER silently falls back to Ollama
    with pytest.raises(ProviderError, match="gemini/gemini-3.8-flash failed"):
        router.complete(
            workspace_id=ws["workspace_id"],
            task="qa_synthesis",
            system_prompt="s",
            user_prompt="u",
        )
    assert auth_attempts["count"] == 1
    assert len(spy_ollama.calls) == 0

    # Strategist surfaces explicit provider_error while still returning grounded deterministic facts
    ans = strategist.ask(ws["workspace_id"], "What does handle_request do?")
    assert len(spy_ollama.calls) == 0
    assert ans.provider_used == "deterministic"
    assert "gemini" in ans.provider_error.lower()
    assert "Provider Failure" in ans.answer_markdown or "provider" in ans.answer_markdown.lower()
    usage_summary = store.get_usage_summary(ws["workspace_id"])
    assert usage_summary["calls"] >= 2
    with store._connect() as conn:
        failed_rows = conn.execute(
            "SELECT success, error_message FROM llm_usage_logs WHERE workspace_id = ? AND success = 0",
            (ws["workspace_id"],),
        ).fetchall()
    assert len(failed_rows) >= 2
    assert any("gemini" in (r["error_message"] or "").lower() or "api key" in (r["error_message"] or "").lower() for r in failed_rows)

    # Explicitly switching to Ollama uses Ollama intentionally
    settings.providers.default_provider = "ollama"
    ans_ollama = strategist.ask(ws["workspace_id"], "What does handle_request do?")
    assert ans_ollama.provider_used == "ollama"
    assert len(spy_ollama.calls) == 1


def test_gemini_pipeline_enrichment_strategist_tool_calling_and_privacy_isolation(tmp_path: Path) -> None:
    proj = tmp_path / "workspace"
    proj.mkdir()
    (proj / ".env").write_text("STRIPE_SECRET=sk_live_secret_value\n", encoding="utf-8")
    (proj / "auth.py").write_text(
        "def authenticate_user(username: str) -> bool:\n    return bool(username)\n",
        encoding="utf-8",
    )
    (proj / "routes.py").write_text(
        "from fastapi import APIRouter\nfrom auth import authenticate_user\n\n"
        "router = APIRouter()\n@router.post('/login')\ndef login(user: str):\n    return {'ok': authenticate_user(user)}\n",
        encoding="utf-8",
    )

    recorded_tool_results: list[str] = []

    def _e2e_handler(client: _FakeGeminiClient, kwargs: dict[str, Any]) -> Any:
        if "response_format" in kwargs:
            body = json.dumps(
                {
                    "responsibility": "Handles authentication and /login HTTP routing.",
                    "assumptions": "Assumes non-empty username indicates verified user.",
                    "inconsistencies": "None detected.",
                }
            )
            return _make_interaction(
                inter_id="enrich_1",
                steps=[SimpleNamespace(type="model_output", content=[SimpleNamespace(text=body)])],
                input_tokens=90,
                output_tokens=36,
                thought_tokens=14,
            )

        # Q&A interaction with SWI tools: test allowed file read AND denied .env secret read
        if len(client.calls) == 1:
            return _make_interaction(
                inter_id="qa_1",
                steps=[
                    SimpleNamespace(
                        type="function_call",
                        id="call_allowed",
                        name="read_workspace_file_lines",
                        arguments={"file_path": "auth.py", "line_start": 1, "line_end": 5},
                    ),
                    SimpleNamespace(
                        type="function_call",
                        id="call_secret",
                        name="read_workspace_file_lines",
                        arguments={"file_path": ".env", "line_start": 1, "line_end": 5},
                    ),
                ],
                input_tokens=150,
                output_tokens=25,
                thought_tokens=10,
            )
        recorded_tool_results.extend(item["result"] for item in kwargs["input"])
        return _make_interaction(
            inter_id="qa_2",
            steps=[
                SimpleNamespace(
                    type="model_output",
                    content=[SimpleNamespace(text="Verified from `routes.py` and `auth.py:L1-L2`: `/login` calls `authenticate_user`.")],
                )
            ],
            input_tokens=210,
            output_tokens=44,
            thought_tokens=16,
        )

    settings = SWISettings(db_path=tmp_path / "e2e_gemini.db")
    settings.providers.default_provider = "gemini"
    key_store = RuntimeKeyStore()
    key_store.set_key("gemini", "AIzaValidFakeKey9999")
    store = KnowledgeStore(settings.resolved_db_path())
    router = ProviderRouter(settings.providers, settings.privacy, key_store, store)
    router.register_provider("gemini", GeminiProvider(client_factory=lambda k, o: _FakeGeminiClient(_e2e_handler)))

    pipeline = WorkspacePipeline(settings, store, router)
    strategist = StrategistEngine(settings, store, router)
    ws = store.register_workspace(proj, name="GeminiRepo")
    ws_id = ws["workspace_id"]

    res = pipeline.analyze_workspace(ws_id, run_semantic_enrichment=True)
    assert res["changed"] is True
    claims = store.get_claims(res["snapshot_id"])
    assert any("Handles authentication and /login HTTP routing." in c["statement"] for c in claims)

    # Q&A invokes Gemini with SWI tools and blocks .env secret leakage
    ans = strategist.ask(ws_id, "How does login authentication work?")
    assert ans.provider_used == "gemini"
    assert ans.model_used == "gemini-3.8-flash"
    assert ans.provider_error == ""
    assert any(tc["name"] == "read_workspace_file_lines" for tc in ans.tool_calls_made)
    joined_results = "\n".join(recorded_tool_results)
    assert "authenticate_user" in joined_results
    assert "sk_live_secret_value" not in joined_results

    usage = store.get_usage_summary(ws_id)
    assert usage["total_tokens"] > 0
    assert usage["calls"] >= 2

    # Privacy flag explicitly disables external Gemini transmission
    settings.privacy.allow_external_llm_transmission = False
    avail, reason = router.is_available("qa_synthesis")
    assert avail is False
    assert "privacy" in reason.lower()


def test_dedicated_embedding_provider_and_api_search(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr("swi.config.RuntimeKeyStore._dotenv_lookup", lambda self, var_name: None)

    proj = tmp_path / "emb_repo"
    proj.mkdir()
    (proj / "billing.py").write_text(
        "def calculate_invoice_tax(subtotal: float) -> float:\n    return subtotal * 0.18\n",
        encoding="utf-8",
    )

    embed_requests: list[dict[str, Any]] = []
    fail_embed = {"active": False}

    def _embed_handler(client: _FakeGeminiClient, kwargs: dict[str, Any]) -> Any:
        embed_requests.append(kwargs)
        if fail_embed["active"]:
            raise RuntimeError("Simulated 503 embedding outage")
        vecs = []
        for idx, _txt in enumerate(kwargs["contents"]):
            v = [0.0] * 256
            v[idx % 256] = 2.0
            v[1] = 1.0
            vecs.append(v)
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=v) for v in vecs],
            usage_metadata=SimpleNamespace(total_token_count=len(vecs) * 6),
        )

    settings = SWISettings(db_path=tmp_path / "emb.db")
    settings.providers.default_provider = "none"
    settings.providers.tasks["embeddings"] = TaskModelSpec(provider="gemini", model="gemini-embedding-001")

    app = create_app(settings)
    svc = app.state.swi
    svc.key_store.set_key("gemini", "AIzaFakeEmbedKey1234")
    svc.router.register_embedding_provider(
        "gemini",
        GeminiEmbeddingProvider(client_factory=lambda k, o: _FakeGeminiClient(lambda c, kw: None, _embed_handler)),
    )

    client = TestClient(app)
    reg = client.post(
        "/api/workspaces",
        json={"path": str(proj), "name": "EmbRepo", "analyze_now": True, "background_enrichment": False},
    )
    assert reg.status_code == 200
    ws_id = reg.json()["workspace"]["workspace_id"]

    # Document embeddings generated during workspace analysis
    assert any(r["config"].task_type == "RETRIEVAL_DOCUMENT" for r in embed_requests)

    # Search generates query embedding cleanly
    search_ok = client.get(f"/api/workspaces/{ws_id}/search", params={"q": "calculate_invoice_tax"})
    assert search_ok.status_code == 200
    assert "embedding_error" not in search_ok.json()
    assert any(r["config"].task_type == "RETRIEVAL_QUERY" for r in embed_requests)

    # Simulated embedding provider failure surfaces embedding_error explicitly without crashing lexical search
    fail_embed["active"] = True
    search_err = client.get(f"/api/workspaces/{ws_id}/search", params={"q": "calculate_invoice_tax"})
    assert search_err.status_code == 200
    body = search_err.json()
    assert "embedding_error" in body
    assert "Simulated 503" in body["embedding_error"]
    assert len(body["symbols"]) == 1

    # LocalHashEmbeddingProvider always remains usable offline
    local_emb = LocalHashEmbeddingProvider().embed_texts(["calculate invoice tax"])
    assert local_emb.provider == "none"
    assert local_emb.dimensions == 256


def test_api_provider_settings_thinking_level_and_error_surface(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr("swi.config.RuntimeKeyStore._dotenv_lookup", lambda self, var_name: None)

    proj = tmp_path / "api_gemini_repo"
    proj.mkdir()
    (proj / "worker.py").write_text("def run_job() -> bool:\n    return True\n", encoding="utf-8")

    settings = SWISettings(db_path=tmp_path / "api_gem.db")
    app = create_app(settings)
    svc = app.state.swi

    req_stub = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/interactions")
    resp_403 = httpx.Response(403, request=req_stub)
    svc.router.register_provider(
        "gemini",
        GeminiProvider(
            client_factory=lambda k, o: _FakeGeminiClient(
                lambda c, kw: (_ for _ in ()).throw(
                    genai_interactions.PermissionDeniedError("forbidden", response=resp_403, body={"error": "403"})
                )
            )
        ),
    )

    client = TestClient(app)
    html = client.get("/").text
    assert 'value="gemini"' in html
    assert "gemini-thinking-select" in html
    assert "embedding-provider-select" in html

    # Invalid thinking level fails cleanly with 400
    bad_upd = client.post("/api/settings/providers", json={"gemini_thinking_level": "ultra"})
    assert bad_upd.status_code == 400

    # Valid thinking level + embeddings + masked Gemini key
    good_upd = client.post(
        "/api/settings/providers",
        json={
            "default_provider": "gemini",
            "gemini_thinking_level": "high",
            "tasks": {
                "qa_synthesis": {"provider": "", "model": "gemini-3.8-flash", "temperature": 0.1, "max_tokens": 1600},
                "embeddings": {"provider": "gemini", "model": "", "temperature": 0.0, "max_tokens": 1600},
            },
            "api_keys": {"gemini": "AIzaSecretApiKey987654"},
        },
    )
    assert good_upd.status_code == 200
    cfg = good_upd.json()
    assert cfg["gemini_thinking_level"] == "high"
    assert cfg["resolved_tasks"]["embeddings"]["model"] == "gemini-embedding-001"
    assert "SecretApiKey" not in cfg["keys"]["gemini"]["masked"]
    assert cfg["keys"]["gemini"]["masked"].endswith("7654")

    # Reset embeddings to local for quick scan, then ask via API with failing Gemini -> explicit provider_error
    client.post(
        "/api/settings/providers",
        json={"tasks": {"embeddings": {"provider": "none", "model": "", "temperature": 0.0, "max_tokens": 1600}}},
    )
    reg = client.post(
        "/api/workspaces",
        json={"path": str(proj), "name": "ApiGemini", "analyze_now": True, "background_enrichment": False},
    )
    ws_id = reg.json()["workspace"]["workspace_id"]
    ask_resp = client.post(f"/api/workspaces/{ws_id}/ask", json={"question": "What does run_job do?"})
    assert ask_resp.status_code == 200
    body = ask_resp.json()
    assert body["provider_used"] == "deterministic"
    assert "gemini" in body["provider_error"].lower()
    assert "AIzaSecretApiKey" not in json.dumps(body)
