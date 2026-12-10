"""Comprehensive tests for SWI Optional Gemini Explanation Mode (Sections 1-4, 6-8)."""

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
from swi.config import EXPLAIN_MODEL_CHOICES, RuntimeKeyStore, SWISettings, TaskModelSpec
from swi.knowledge.store import KnowledgeStore
from swi.providers.adapters import GeminiProvider
from swi.providers.base import LLMProvider, LLMRequest, LLMResponse
from swi.providers.router import ProviderRouter
from swi.strategist.engine import StrategistEngine
from swi.strategist.explainer import StrategistExplainer


def _make_interaction(
    *,
    payload: dict[str, Any] | None = None,
    raw_text: str | None = None,
    input_tokens: int = 120,
    output_tokens: int = 55,
    thought_tokens: int = 10,
) -> SimpleNamespace:
    text = raw_text if raw_text is not None else json.dumps(payload or {}, ensure_ascii=False)
    return SimpleNamespace(
        id="inter_exp_1",
        status="completed",
        output_text=text,
        steps=[SimpleNamespace(type="model_output", content=[SimpleNamespace(text=text)])],
        usage=SimpleNamespace(
            total_input_tokens=input_tokens,
            initial_input_tokens=input_tokens,
            total_output_tokens=output_tokens,
            total_thought_tokens=thought_tokens,
        ),
    )


class _FakeGeminiClient:
    def __init__(self, handler: Any) -> None:
        self.calls: list[dict[str, Any]] = []
        self._handler = handler
        self.interactions = SimpleNamespace(create=self._create)

    def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._handler(self, kwargs)


class _SpyOllama(LLMProvider):
    name = "ollama"

    def __init__(self) -> None:
        self.calls: list[LLMRequest] = []

    def complete(self, request: LLMRequest, api_key: str | None) -> LLMResponse:
        self.calls.append(request)
        return LLMResponse(text="Ollama fallback should never fire", provider="ollama", model=request.model)


def _seed_workspace(proj: Path) -> None:
    proj.mkdir(parents=True, exist_ok=True)
    (proj / ".env").write_text("TOP_SECRET_TOKEN=sk_do_not_leak_999\n", encoding="utf-8")
    (proj / "server.py").write_text(
        'from fastapi import FastAPI\n'
        'import repo\n'
        'app = FastAPI()\n'
        '@app.get("/api/orders")\n'
        'def get_orders():\n'
        '    return {"orders": repo.fetch_orders()}\n',
        encoding="utf-8",
    )
    (proj / "repo.py").write_text(
        'import sqlite3\n'
        'def fetch_orders():\n'
        '    conn = sqlite3.connect("orders.db")\n'
        '    return conn.execute("SELECT id, total FROM orders").fetchall()\n',
        encoding="utf-8",
    )
    (proj / "ui.js").write_text(
        'export async function loadOrders() {\n'
        '  const res = await fetch("/api/orders");\n'
        '  return res.json();\n'
        '}\n',
        encoding="utf-8",
    )
    (proj / "unrelated_notes.py").write_text(
        'UNRELATED_MARKER = "UNRELATED_MODULE_SHOULD_NOT_BE_SENT_BY_DEFAULT"\n'
        'def helper_unused():\n'
        '    return UNRELATED_MARKER\n',
        encoding="utf-8",
    )


def test_explain_model_config_separation_and_inspect_mode_isolation(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr("swi.config.RuntimeKeyStore._dotenv_lookup", lambda self, var_name: None)

    settings = SWISettings(db_path=tmp_path / "cfg_sep.db")
    exp_spec = settings.providers.resolve_task("explain_report")
    qa_spec = settings.providers.resolve_task("qa_synthesis")
    enr_spec = settings.providers.resolve_task("semantic_enrichment")

    # Separate model defaults: Explain defaults to gemini-3.5-flash-lite without altering qa/enrichment
    assert exp_spec.provider == "gemini"
    assert exp_spec.model == "gemini-3.5-flash-lite"
    assert qa_spec.model == "gemini-3.8-flash"
    assert enr_spec.model == "gemini-3.8-flash"
    assert "gemini-3.5-flash-lite" in EXPLAIN_MODEL_CHOICES
    assert "gemini-3.8-flash" in EXPLAIN_MODEL_CHOICES
    assert "gemini-3.7-flash" not in EXPLAIN_MODEL_CHOICES

    # Switching primary/inspect default_provider to "none" leaves Explain Mode config independent
    settings.providers.default_provider = "none"
    assert settings.providers.resolve_task("qa_synthesis").provider == "none"
    assert settings.providers.resolve_task("explain_report").provider == "gemini"
    assert settings.providers.resolve_task("explain_report").model == "gemini-3.5-flash-lite"

    # Explicit Inspect Mode does NOT call Gemini even when a Gemini key and provider are active
    proj = tmp_path / "repo_inspect"
    _seed_workspace(proj)

    key_store = RuntimeKeyStore()
    key_store.set_key("gemini", "AIzaFakeInspectCheck12345")
    captured: list[dict[str, Any]] = []
    settings2 = SWISettings(db_path=tmp_path / "inspect_only.db")
    settings2.providers.default_provider = "gemini"
    store = KnowledgeStore(settings2.resolved_db_path())
    router = ProviderRouter(settings2.providers, settings2.privacy, key_store, store)
    router.register_provider(
        "gemini",
        GeminiProvider(client_factory=lambda k, o: _FakeGeminiClient(lambda c, kw: captured.append(kw) or _make_interaction())),
    )

    ws = store.register_workspace(proj, name="inspect-repo")
    ws_id = ws["workspace_id"]
    WorkspacePipeline(settings2, store, router).analyze_workspace(ws_id, run_semantic_enrichment=False)

    ans = StrategistEngine(settings2, store, router).ask(
        ws_id,
        "How does the frontend communicate with the backend?",
        mode="inspect",
    )
    assert ans.mode == "inspect"
    assert ans.provider_used == "deterministic"
    assert ans.qa_id is not None
    assert len(captured) == 0  # Zero automatic Gemini requests!
    assert any("loadOrders" in vf["statement"] or "get_orders" in vf["statement"] for vf in ans.verified_facts)


def test_explain_styles_actions_followup_citations_privacy_and_immutability(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr("swi.config.RuntimeKeyStore._dotenv_lookup", lambda self, var_name: None)

    proj = tmp_path / "explain_repo"
    _seed_workspace(proj)

    calls: list[dict[str, Any]] = []

    def _handler(client: _FakeGeminiClient, kwargs: dict[str, Any]) -> Any:
        calls.append(kwargs)
        prompt_text = str(kwargs.get("input") or "")
        sys_text = str(kwargs.get("system_instruction") or "")
        if "hallucinate_trigger" in prompt_text:
            return _make_interaction(
                payload={
                    "explanation_markdown": "Calls `server.py:L5` and invented `ghost/missing_handler.py:L9`.",
                    "analogy_or_example": "",
                    "verified_points": ["Checked `server.py:L5`."],
                    "inferred_points": [],
                    "unknown_points": ["Could not verify undocumented behavior."],
                    "citations": [
                        {"file_path": "server.py", "line_start": 5, "line_end": 6, "note": "Handler"},
                        {"file_path": "ghost/missing_handler.py", "line_start": 9, "line_end": 12, "note": "Fake"},
                    ],
                }
            )
        if "Technical" in sys_text or "software developer" in sys_text:
            md = "Technical breakdown: `ui.js:L2` dispatches HTTP GET `/api/orders` to `get_orders` in `server.py:L5-L6`, which delegates to `repo.fetch_orders` in `repo.py:L4`."
        else:
            md = "In simple terms, clicking in the UI (`ui.js:L2`) sends a request to the server (`server.py:L5`), which looks up orders in SQLite (`repo.py:L4`)."
        return _make_interaction(
            payload={
                "explanation_markdown": md,
                "analogy_or_example": "Analogy: UI is a restaurant waiter carrying your order to the kitchen (server & SQLite).",
                "verified_points": ["Verified request in `ui.js:L2` -> `/api/orders` in `server.py:L4`."],
                "inferred_points": ["SQLite file `orders.db` stores persisted rows."],
                "unknown_points": ["Runtime deployment server configuration is not present."],
                "citations": [
                    {"file_path": "ui.js", "line_start": 2, "line_end": 3, "note": "Fetch trigger"},
                    {"file_path": "server.py", "line_start": 4, "line_end": 6, "note": "FastAPI endpoint"},
                ],
            },
            input_tokens=210,
            output_tokens=75,
            thought_tokens=5,
        )

    settings = SWISettings(db_path=tmp_path / "exp_full.db")
    key_store = RuntimeKeyStore()
    key_store.set_key("gemini", "AIzaFakeExplainKey9876")
    store = KnowledgeStore(settings.resolved_db_path())
    router = ProviderRouter(settings.providers, settings.privacy, key_store, store)
    router.register_provider("gemini", GeminiProvider(client_factory=lambda k, o: _FakeGeminiClient(_handler)))

    pipeline = WorkspacePipeline(settings, store, router)
    strategist = StrategistEngine(settings, store, router)
    explainer = StrategistExplainer(settings, store, router)

    ws = store.register_workspace(proj, name="explain-repo")
    ws_id = ws["workspace_id"]
    snap_res = pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)
    snap_id = snap_res["snapshot_id"]

    # Run Inspect Mode first
    ans = strategist.ask(ws_id, "How does the frontend communicate with the backend?", mode="inspect")
    assert ans.qa_id is not None
    qa_id = ans.qa_id

    # Freeze snapshots of deterministic truth before Explain Mode runs
    before_qa = store.get_qa_entry(qa_id)["answer"]
    before_claims = store.get_claims(snap_id)
    before_edges = store.get_edges(snap_id)
    before_snaps = store.list_snapshots(ws_id)

    # 1) Simple explanation
    exp_simple = explainer.explain(ws_id, qa_id, action="explain_result", style="simple")
    assert exp_simple.status == "completed"
    assert exp_simple.provider_used == "gemini"
    assert exp_simple.model_used == "gemini-3.5-flash-lite"
    assert exp_simple.style == "simple"
    assert "restaurant waiter" in exp_simple.analogy_or_example
    assert exp_simple.token_usage["total_tokens"] == 290
    assert exp_simple.verified_points and exp_simple.inferred_points and exp_simple.unknown_points
    assert any(c.origin == "original_report" for c in exp_simple.citations)
    assert any(c.origin == "gemini_referenced" and c.verified_in_snapshot for c in exp_simple.citations)

    # Privacy check: .env secret and unrelated file contents MUST NOT be transmitted in default scoped prompt
    sent_payload = str(calls[0]["input"])
    assert "sk_do_not_leak_999" not in sent_payload
    assert "UNRELATED_MODULE_SHOULD_NOT_BE_SENT_BY_DEFAULT" not in sent_payload

    # 2) Technical explanation
    exp_tech = explainer.explain(ws_id, qa_id, action="explain_result", style="technical")
    assert exp_tech.status == "completed"
    assert exp_tech.style == "technical"
    assert "Technical breakdown" in exp_tech.explanation_markdown
    assert "software developer" in str(calls[1]["system_instruction"])

    # 3) Targeted actions (section, term, why_verified, function, analogy, step_by_step_flow)
    for act, kwargs in [
        ("explain_section", {"section_title": "1. Verified Frontend Requests"}),
        ("explain_term", {"target_term": "FastAPI"}),
        ("why_verified", {}),
        ("explain_function", {"target_term": "get_orders"}),
        ("simple_analogy", {}),
        ("step_by_step_flow", {}),
    ]:
        rec = explainer.explain(ws_id, qa_id, action=act, style="simple", **kwargs)  # type: ignore[arg-type]
        assert rec.status == "completed"
        assert rec.action == act

    # 4) Follow-up clarification reuses same qa_id & prior explanation thread without re-scanning
    exp_follow = explainer.explain(
        ws_id,
        qa_id,
        action="follow_up",
        style="simple",
        follow_up_question="Why does server.py talk to repo.py?",
        parent_explanation_id=exp_simple.explanation_id,
    )
    assert exp_follow.status == "completed"
    assert exp_follow.parent_explanation_id == exp_simple.explanation_id
    assert "Prior Explanation Context" in str(calls[-1]["input"])

    # 5) Ungrounded / hallucinated citation check catches invented file paths cleanly
    exp_hall = explainer.explain(
        ws_id,
        qa_id,
        action="follow_up",
        style="technical",
        follow_up_question="hallucinate_trigger check",
    )
    assert any("ghost/missing_handler.py" in w for w in exp_hall.unsupported_claims_detected)
    assert any(c.file_path == "ghost/missing_handler.py" and c.verified_in_snapshot is False for c in exp_hall.citations)

    # 6) Original deterministic report, claims, edges, and snapshots remain 100% unmodified
    assert store.get_qa_entry(qa_id)["answer"] == before_qa
    assert store.get_claims(snap_id) == before_claims
    assert store.get_edges(snap_id) == before_edges
    assert store.list_snapshots(ws_id) == before_snaps

    # Telemetry logged under explain_report without leaking API key or raw workspace dump
    exps_saved = store.list_qa_explanations(ws_id, qa_id)
    assert len(exps_saved) == 10
    assert "AIzaFakeExplainKey" not in json.dumps(exps_saved)


def test_explain_mode_missing_evidence_malformed_json_errors_and_no_silent_fallback(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr("swi.config.RuntimeKeyStore._dotenv_lookup", lambda self, var_name: None)

    proj = tmp_path / "err_repo"
    _seed_workspace(proj)

    # Register workspace & ask an unsupported question with missing/zero matching symbols
    settings = SWISettings(db_path=tmp_path / "err.db")
    key_store = RuntimeKeyStore()
    store = KnowledgeStore(settings.resolved_db_path())
    router = ProviderRouter(settings.providers, settings.privacy, key_store, store)
    spy_ollama = _SpyOllama()
    router.register_provider("ollama", spy_ollama)

    WorkspacePipeline(settings, store, router).analyze_workspace(
        store.register_workspace(proj)["workspace_id"],
        run_semantic_enrichment=False,
    )
    ws_id = store.list_workspaces()[0]["workspace_id"]
    strategist = StrategistEngine(settings, store, router)
    explainer = StrategistExplainer(settings, store, router)

    missing_ans = strategist.ask(ws_id, "Where is Kafka consumer rebalance handled?", mode="inspect")
    assert missing_ans.qa_id is not None

    # Create an investigation record with zero verified facts & missing evidence
    snap = store.get_latest_published_snapshot(ws_id)
    empty_qa_id = store.save_qa_entry(
        ws_id,
        snap["snapshot_id"] if snap else None,
        "Where is Kafka consumer rebalance handled?",
        {
            "question": "Where is Kafka consumer rebalance handled?",
            "intent": "targeted_investigation",
            "answer_markdown": "No matching Kafka consumer rebalance symbols found.",
            "verified_facts": [],
            "inferred_conclusions": [],
            "unknowns": ["No Kafka symbols, imports, or evidence exist in this workspace."],
            "evidence": [],
            "provider_used": "deterministic",
            "mode": "inspect",
        },
    )

    # First check unavailable when NO Gemini key & NO custom mock registered -> clear error, zero Ollama fallback
    unavail_rec = explainer.explain(ws_id, empty_qa_id, action="explain_result", style="simple")
    assert unavail_rec.status == "error"
    assert "api key missing" in unavail_rec.error_message.lower()
    assert len(spy_ollama.calls) == 0

    # Check valid Gemini response on missing-evidence QA keeps gap under unknown_points & sends zero files
    key_store.set_key("gemini", "AIzaFakeErrorKey123")
    seen_missing_prompts: list[str] = []
    router.register_provider(
        "gemini",
        GeminiProvider(
            client_factory=lambda k, o: _FakeGeminiClient(
                lambda c, kw: (
                    seen_missing_prompts.append(str(kw.get("input") or ""))
                    or _make_interaction(
                        payload={
                            "explanation_markdown": "The deterministic investigation found no evidence of Kafka consumer rebalancing in this project.",
                            "analogy_or_example": "",
                            "verified_points": [],
                            "inferred_points": [],
                            "unknown_points": ["Kafka consumer rebalance logic is absent from available evidence."],
                            "citations": [],
                        }
                    )
                )
            )
        ),
    )
    missing_ok = explainer.explain(ws_id, empty_qa_id, action="explain_function", target_term="kafka_rebalance")
    assert missing_ok.status == "completed"
    assert missing_ok.unknown_points
    assert "(No source excerpts available for this query)" in seen_missing_prompts[0]

    # Reset key with registered adapter -> adapter guard also surfaces clean not-configured error
    key_store.set_key("gemini", "")
    unavail_rec2 = explainer.explain(ws_id, empty_qa_id, action="explain_result", style="simple")
    assert unavail_rec2.status == "error"
    assert "not configured" in unavail_rec2.error_message.lower()
    assert len(spy_ollama.calls) == 0

    # Set key & test malformed non-JSON response
    key_store.set_key("gemini", "AIzaFakeErrorKey123")
    router.register_provider(
        "gemini",
        GeminiProvider(client_factory=lambda k, o: _FakeGeminiClient(lambda c, kw: _make_interaction(raw_text="not-json-at-all"))),
    )
    bad_json_rec = explainer.explain(ws_id, empty_qa_id, action="explain_result", style="simple")
    assert bad_json_rec.status == "error"
    assert "non-json" in bad_json_rec.error_message.lower()

    # Empty explanation_markdown inside valid JSON -> rejected as error
    router.register_provider(
        "gemini",
        GeminiProvider(
            client_factory=lambda k, o: _FakeGeminiClient(
                lambda c, kw: _make_interaction(
                    payload={
                        "explanation_markdown": "   ",
                        "verified_points": [],
                        "inferred_points": [],
                        "unknown_points": ["Missing evidence"],
                        "citations": [],
                    }
                )
            )
        ),
    )
    empty_md_rec = explainer.explain(ws_id, empty_qa_id, action="explain_result", style="simple")
    assert empty_md_rec.status == "error"
    assert "empty" in empty_md_rec.error_message.lower()

    # Timeout / 401 Auth / 429 Rate limit failures -> explicit error, zero silent fallback
    req_stub = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/interactions")
    for err_exc, expected_frag in [
        (genai_interactions.APITimeoutError(request=req_stub), "timeout"),
        (genai_interactions.AuthenticationError("unauthorized", response=httpx.Response(401, request=req_stub), body={}), "401"),
        (genai_interactions.RateLimitError("quota limit", response=httpx.Response(429, request=req_stub), body={}), "429"),
    ]:
        def _raise_err(e: Exception):
            def _h(c: Any, kw: Any) -> Any:
                raise e
            return _h

        router.register_provider(
            "gemini",
            GeminiProvider(max_retries=0, client_factory=lambda k, o, fn=_raise_err(err_exc): _FakeGeminiClient(fn)),
        )
        err_rec = explainer.explain(ws_id, empty_qa_id, action="explain_result", style="technical")
        assert err_rec.status == "error"
        assert expected_frag in err_rec.error_message.lower()
        assert len(spy_ollama.calls) == 0


def test_explain_mode_api_endpoints_settings_and_ui_serving(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr("swi.config.RuntimeKeyStore._dotenv_lookup", lambda self, var_name: None)

    proj = tmp_path / "api_explain_ws"
    _seed_workspace(proj)

    settings = SWISettings(db_path=tmp_path / "api_exp.db")
    app = create_app(settings)
    svc = app.state.swi
    svc.key_store.set_key("gemini", "AIzaFakeApiExplainKey555")
    svc.router.register_provider(
        "gemini",
        GeminiProvider(
            client_factory=lambda k, o: _FakeGeminiClient(
                lambda c, kw: _make_interaction(
                    payload={
                        "explanation_markdown": "UI (`ui.js:L2`) fetches `/api/orders` handled by `server.py:L4`.",
                        "analogy_or_example": "Like submitting a ticket at a counter.",
                        "verified_points": ["Verified `ui.js:L2` -> `server.py:L4`."],
                        "inferred_points": ["Inferred SQLite store."],
                        "unknown_points": ["No deployment config present."],
                        "citations": [{"file_path": "ui.js", "line_start": 2, "line_end": 3, "note": "fetch"}],
                    }
                )
            )
        ),
    )

    client = TestClient(app)

    # Check UI serves Inspect & Explain Mode controls + separate settings fields cleanly
    html = client.get("/").text
    assert "Inspect Mode · Zero Auto-LLM" in html
    assert "explain-provider-select" in html
    assert "explain-model-input" in html
    assert "gemini-3.5-flash-lite" in html

    strat_js = client.get("/static/features/strategist.js").text
    assert "Explain with Gemini" in strat_js
    assert "Simple" in strat_js and "Technical" in strat_js

    # Settings show explain_report default separate from qa_synthesis
    prov_cfg = client.get("/api/settings/providers").json()
    assert prov_cfg["resolved_tasks"]["explain_report"]["provider"] == "gemini"
    assert prov_cfg["resolved_tasks"]["explain_report"]["model"] == "gemini-3.5-flash-lite"
    assert prov_cfg["resolved_tasks"]["qa_synthesis"]["model"] == "gemini-3.8-flash"
    assert prov_cfg["explain_model_choices"] == ["gemini-3.5-flash-lite", "gemini-3.8-flash"]

    # Update explain_report model separately via settings endpoint
    upd = client.post(
        "/api/settings/providers",
        json={"tasks": {"explain_report": {"provider": "gemini", "model": "gemini-3.8-flash", "temperature": 0.1, "max_tokens": 2048}}},
    )
    assert upd.status_code == 200
    assert upd.json()["resolved_tasks"]["explain_report"]["model"] == "gemini-3.8-flash"

    # Switch back to initial fast default
    client.post(
        "/api/settings/providers",
        json={"tasks": {"explain_report": {"provider": "gemini", "model": "gemini-3.5-flash-lite", "temperature": 0.1, "max_tokens": 2048}}},
    )

    reg = client.post("/api/workspaces", json={"path": str(proj), "analyze_now": True, "background_enrichment": False})
    ws_id = reg.json()["workspace"]["workspace_id"]

    # Inspect Mode ask endpoint makes ZERO Gemini calls and returns qa_id
    ask_res = client.post(f"/api/workspaces/{ws_id}/ask", json={"question": "How does frontend communicate with backend?", "mode": "inspect"})
    assert ask_res.status_code == 200
    ask_body = ask_res.json()
    assert ask_body["provider_used"] == "deterministic"
    qa_id = ask_body["qa_id"]
    assert isinstance(qa_id, int)

    # Explicit user-triggered Explain endpoint runs Gemini on that qa_id
    exp_res = client.post(
        f"/api/workspaces/{ws_id}/qa/{qa_id}/explain",
        json={"action": "explain_result", "style": "simple"},
    )
    assert exp_res.status_code == 200
    exp_body = exp_res.json()
    assert exp_body["status"] == "completed"
    assert exp_body["model_used"] == "gemini-3.5-flash-lite"
    assert exp_body["qa_id"] == qa_id

    # Invalid action validation returns 400 cleanly
    bad_req = client.post(
        f"/api/workspaces/{ws_id}/qa/{qa_id}/explain",
        json={"action": "follow_up", "style": "simple", "follow_up_question": ""},
    )
    assert bad_req.status_code == 400

    # History endpoint returns original deterministic answer + saved explanations list
    hist = client.get(f"/api/workspaces/{ws_id}/qa-history").json()
    assert len(hist) == 1
    assert hist[0]["answer"]["provider_used"] == "deterministic"
    assert len(hist[0]["explanations"]) == 1
    assert client.get(f"/api/workspaces/{ws_id}/qa/{qa_id}/explanations").json()["explanations"]


def test_explain_style_switching_prompts_non_bleed_and_ui_rendering(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr("swi.config.RuntimeKeyStore._dotenv_lookup", lambda self, var_name: None)

    proj = tmp_path / "style_switch_ws"
    _seed_workspace(proj)

    seen_calls: list[dict[str, Any]] = []

    def _style_handler(client: _FakeGeminiClient, kwargs: dict[str, Any]) -> Any:
        seen_calls.append(kwargs)
        sys_txt = str(kwargs.get("system_instruction") or "")
        if "SWI Semantic Analyzer" in sys_txt:
            return _make_interaction(
                payload={
                    "responsibility": "Handles orders endpoint.",
                    "assumptions": "None",
                    "inconsistencies": "None",
                }
            )
        if "BEGINNER-FRIENDLY SIMPLE MODE" in sys_txt:
            assert "DEVELOPER TECHNICAL MODE" not in sys_txt
            assert "DO NOT mention raw file paths" in sys_txt
            return _make_interaction(
                payload={
                    "explanation_markdown": "When you press search on the screen, the app sends your note to a background helper that checks the stored list and brings matching items right back.",
                    "analogy_or_example": "Analogy: Like handing a shopping list to a store clerk who checks the stockroom and returns with matching items.",
                    "verified_points": ["Checked `ui.js:L2` -> `server.py:L4`."],
                    "inferred_points": [],
                    "unknown_points": [],
                    "citations": [{"file_path": "ui.js", "line_start": 2, "line_end": 3, "note": "request"}],
                }
            )
        assert "DEVELOPER TECHNICAL MODE" in sys_txt
        return _make_interaction(
            payload={
                "explanation_markdown": "TECHNICAL_ONLY_PHRASE `ui.js:L2` sends `fetch('/api/orders')` to FastAPI `get_orders` in `server.py:L4-L6` -> `repo.fetch_orders`.",
                "analogy_or_example": "Trace: ui.js -> server.py -> repo.py",
                "verified_points": ["Verified `ui.js:L2` -> `server.py:L4`."],
                "inferred_points": [],
                "unknown_points": [],
                "citations": [{"file_path": "server.py", "line_start": 4, "line_end": 6, "note": "route"}],
            }
        )

    settings = SWISettings(db_path=tmp_path / "style_switch.db")
    app = create_app(settings)
    svc = app.state.swi
    svc.key_store.set_key("gemini", "AIzaFakeStyleSwitchKey99")
    svc.router.register_provider("gemini", GeminiProvider(client_factory=lambda k, o: _FakeGeminiClient(_style_handler)))

    client = TestClient(app)
    ws_id = client.post("/api/workspaces", json={"path": str(proj), "analyze_now": True, "background_enrichment": False}).json()["workspace"]["workspace_id"]
    qa_id = client.post(f"/api/workspaces/{ws_id}/ask", json={"question": "How does frontend talk to backend?", "mode": "inspect"}).json()["qa_id"]

    # Step 1: Run Technical first
    tech_res = client.post(
        f"/api/workspaces/{ws_id}/qa/{qa_id}/explain",
        json={"action": "explain_result", "style": "technical"},
    )
    assert tech_res.status_code == 200
    assert tech_res.json()["style"] == "technical"
    assert "TECHNICAL_ONLY_PHRASE" in tech_res.json()["explanation_markdown"]

    # Step 2: Switch to Simple and call API directly -> must NOT reuse Technical or leak Prior Technical prose
    simple_res = client.post(
        f"/api/workspaces/{ws_id}/qa/{qa_id}/explain",
        json={"action": "explain_result", "style": "simple"},
    )
    assert simple_res.status_code == 200
    simple_body = simple_res.json()
    assert simple_body["style"] == "simple"
    assert "TECHNICAL_ONLY_PHRASE" not in simple_body["explanation_markdown"]
    assert "store clerk" in simple_body["analogy_or_example"]
    explain_calls = [c for c in seen_calls if "Explain Mode" in str(c.get("system_instruction") or "")]
    assert len(explain_calls) == 2
    assert "Prior Explanation Context" not in str(explain_calls[1]["input"])
    assert "style=simple" in str(explain_calls[1]["input"])
    assert "style=technical" in str(explain_calls[0]["input"])

    # Verify UI displays newest-first, distinguishes style mismatch hint, and binds badge to exp.style
    strat_js = client.get("/static/features/strategist.js").text
    assert "[...entry.explanations].reverse()" in strat_js
    assert "swi-style-pending-hint" in strat_js
    assert "exp.style === 'technical' ? 'Technical' : 'Simple'" in strat_js

