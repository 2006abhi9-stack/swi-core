"""Regression tests for frontend-to-backend communication extraction, linking, and Strategist reporting."""

from __future__ import annotations

from pathlib import Path

import pytest

from swi.analysis.pipeline import WorkspacePipeline
from swi.config import RuntimeKeyStore, SWISettings
from swi.knowledge.store import KnowledgeStore
from swi.providers.router import ProviderRouter
from swi.strategist.engine import StrategistEngine, classify_question_intent


def _make_deterministic_stack(db_path: Path) -> tuple[KnowledgeStore, WorkspacePipeline, StrategistEngine]:
    settings = SWISettings(db_path=db_path)
    settings.providers.default_provider = "none"  # type: ignore[assignment]
    store = KnowledgeStore(settings.resolved_db_path())
    router = ProviderRouter(settings.providers, settings.privacy, RuntimeKeyStore(), store)
    pipeline = WorkspacePipeline(settings, store, router)
    strategist = StrategistEngine(settings, store, router)
    return store, pipeline, strategist


def test_frontend_backend_intent_classification_breadth() -> None:
    assert classify_question_intent("How does the frontend communicate with the backend?") == "frontend_backend"
    assert classify_question_intent("How do HTML buttons send fetch requests to Flask endpoints?") == "frontend_backend"
    assert classify_question_intent("Trace Axios calls from React components to the FastAPI server") == "frontend_backend"
    assert classify_question_intent("How does client page form submit to backend API?") == "frontend_backend"
    # Existing non-FE/BE intents must remain accurate
    assert classify_question_intent("Which API routes interact with database tables?") == "api_to_db"
    assert classify_question_intent("Which tests verify verify_credentials?") == "tests"
    assert classify_question_intent("Does documentation match the code?") == "doc_consistency"


@pytest.mark.skipif(not Path("X:/CHRONON").exists(), reason="Real X:/CHRONON workspace not present")
def test_chronon_real_workspace_frontend_backend_discovery(tmp_path: Path) -> None:
    store, pipeline, strategist = _make_deterministic_stack(tmp_path / "chronon_swi.db")
    ws = store.register_workspace(Path("X:/CHRONON"), name="CHRONON")
    ws_id = ws["workspace_id"]

    res = pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)
    assert res["changed"] is True
    sid = res["snapshot_id"]
    snap = store.get_latest_published_snapshot(ws_id)
    assert snap is not None and snap["snapshot_id"] == sid

    edges = store.get_edges(sid)
    fe_route_edges = [e for e in edges if e["edge_type"] == "frontend_calls_api_route"]
    assert any(
        e["status"] == "verified" and "/api/healthcare/fast" in str(e["metadata"].get("url", ""))
        for e in fe_route_edges
    )
    assert any(
        e["status"] == "verified" and "/api/healthcare/deep" in str(e["metadata"].get("url", ""))
        for e in fe_route_edges
    )

    resp_edges = [e for e in edges if e["edge_type"] == "consumes_api_response"]
    assert resp_edges, "Expected consumes_api_response links between Flask JSON keys and chronon.html"

    ans = strategist.ask(ws_id, "How does the frontend communicate with the backend?")
    assert ans.intent == "frontend_backend"
    assert ans.provider_used == "deterministic"
    assert "No explicit frontend HTTP calls (fetch/axios) matched backend routes" not in ans.answer_markdown

    # Verified facts must trace requests, routes, handlers, reachable services/DB, and response consumption
    all_verified_text = "\n".join(f["statement"] for f in ans.verified_facts)
    assert "/api/healthcare/fast" in all_verified_text
    assert "/api/healthcare/deep" in all_verified_text
    assert "healthcare_fast" in all_verified_text
    assert "healthcare_deep" in all_verified_text
    assert "process_symptoms" in all_verified_text
    assert "problems" in all_verified_text

    # All 9 structured audit headings must appear in deterministic markdown
    for idx in range(1, 10):
        assert f"#### {idx}." in ans.answer_markdown

    # Unsupported binaries in X:\CHRONON must be transparently listed in section 9 / unknowns
    assert "Main.exe" in ans.answer_markdown
    assert "TaskStructures.class" in ans.answer_markdown

    # Second natural phrasing check
    ans2 = strategist.ask(ws_id, "How does chronon.html send requests to the Flask server and update the UI?")
    assert ans2.intent == "frontend_backend"
    assert "/api/healthcare/fast" in ans2.answer_markdown
    assert "executeCommand" in ans2.answer_markdown


def test_indirect_wrappers_constants_blueprints_and_unmatched_scenarios(tmp_path: Path) -> None:
    proj = tmp_path / "app_repo"
    (proj / "frontend").mkdir(parents=True)
    (proj / "backend").mkdir(parents=True)

    (proj / "frontend" / "config.js").write_text(
        'export const API_ROOT = "http://localhost:7000/v2";\n',
        encoding="utf-8",
    )
    (proj / "frontend" / "client.js").write_text(
        'import { API_ROOT } from "./config";\n'
        "const apiClient = axios.create({ baseURL: API_ROOT });\n"
        "export function requestJson(endpoint, opts) {\n"
        "  return apiClient(endpoint, opts);\n"
        "}\n"
        "export function sendCommand(endpoint, payload) {\n"
        '  return requestJson(endpoint, { method: "POST", body: JSON.stringify(payload) });\n'
        "}\n",
        encoding="utf-8",
    )
    (proj / "frontend" / "widgets.html").write_text(
        "<!doctype html>\n"
        "<html><body>\n"
        '<form id="profileForm" action="/api/users/42" method="POST">\n'
        '  <input name="display_name" />\n'
        "</form>\n"
        '<form id="sessionForm" action="/api/profile" method="POST">\n'
        '  <input name="bio" />\n'
        "</form>\n"
        '<button onclick="dispatchOrder()">Order</button>\n'
        "<script>\n"
        "function dispatchOrder() {\n"
        '  sendCommand("/orders", { sku: "A1", qty: 2 })\n'
        "    .then(res => res.json())\n"
        "    .then(data => { if (data.order_id) renderOrder(data.status); });\n"
        '  fetch("/api/legacy-missing", { method: "DELETE" });\n'
        "  const xhr = new XMLHttpRequest();\n"
        '  xhr.open("PUT", "/api/widgets/item");\n'
        "  xhr.send();\n"
        '  const ws = new WebSocket("ws://localhost:7000/ws/stream");\n'
        "}\n"
        "</script>\n"
        "</body></html>\n",
        encoding="utf-8",
    )

    (proj / "backend" / "db_repo.py").write_text(
        "import sqlite3\n\n"
        "def insert_order(sku):\n"
        '    conn = sqlite3.connect("shop.db")\n'
        '    conn.execute("INSERT INTO orders (sku) VALUES (?)", (sku,))\n'
        "    conn.commit()\n",
        encoding="utf-8",
    )
    (proj / "backend" / "routes_orders.py").write_text(
        "from flask import Blueprint, jsonify, request\n"
        "import db_repo\n\n"
        'orders_bp = Blueprint("orders", __name__)\n\n'
        '@orders_bp.route("/orders", methods=["POST"])\n'
        "def create_order():\n"
        "    data = request.json\n"
        '    sku = data.get("sku")\n'
        "    db_repo.insert_order(sku)\n"
        '    return jsonify({"order_id": 1, "status": "created"})\n',
        encoding="utf-8",
    )
    (proj / "backend" / "isolated_math.py").write_text(
        "def unrelated_prime_utility(n):\n"
        "    return n * 31\n",
        encoding="utf-8",
    )
    (proj / "backend" / "server.py").write_text(
        "from flask import Flask, jsonify\n"
        "from routes_orders import orders_bp\n\n"
        "app = Flask(__name__)\n"
        'app.register_blueprint(orders_bp, url_prefix="/v2")\n\n'
        '@app.route("/api/users/<int:user_id>", methods=["POST"])\n'
        "def update_profile(user_id):\n"
        '    return jsonify({"updated": True})\n\n'
        '@app.route("/api/profile", methods=["POST"])\n'
        "def update_static_profile():\n"
        '    return jsonify({"ok": True})\n\n'
        '@app.route("/api/widgets/item", methods=["GET"])\n'
        "def get_widget_item():\n"
        '    return jsonify({"item": "ok"})\n\n'
        '@app.route("/ws/stream")\n'
        "def stream_socket():\n"
        '    return "ok"\n\n'
        '@app.route("/api/admin/metrics", methods=["GET"])\n'
        "def admin_metrics():\n"
        '    return jsonify({"metrics": []})\n',
        encoding="utf-8",
    )

    store, pipeline, strategist = _make_deterministic_stack(tmp_path / "syn_swi.db")
    ws = store.register_workspace(proj, name="SynFullStack")
    ws_id = ws["workspace_id"]
    res = pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)
    sid = res["snapshot_id"]

    edges = store.get_edges(sid)
    route_links = [e for e in edges if e["edge_type"] == "frontend_calls_api_route"]

    # 1. HTML <form> -> static verified route & Flask <int:user_id> parameterized route
    assert any(
        e["status"] == "verified" and str(e["metadata"].get("effective_path", "")) == "/api/profile"
        for e in route_links
    )
    assert any(
        e["status"] == "inferred"
        and e["metadata"].get("match_kind") == "parameterized_path"
        and "/api/users/" in str(e["metadata"].get("effective_path", ""))
        for e in route_links
    )
    # 2. Multi-hop wrapper `dispatchOrder -> sendCommand -> requestJson` + cross-file constant + Blueprint `/v2/orders` (inferred via_helper)
    assert any(
        e["status"] == "inferred"
        and e["metadata"].get("via_helper")
        and e["metadata"].get("effective_path") == "/v2/orders"
        for e in route_links
    )
    # 3. XHR PUT vs GET /api/widgets/item -> inferred with method_match=False
    assert any(
        e["status"] == "inferred"
        and e["metadata"].get("effective_path") == "/api/widgets/item"
        and e["metadata"].get("method_match") is False
        for e in route_links
    )
    # 4. WebSocket -> /ws/stream
    assert any(e["metadata"].get("effective_path") == "/ws/stream" for e in route_links)

    ans = strategist.ask(ws_id, "How does the frontend communicate with the backend?")
    assert ans.intent == "frontend_backend"

    # Unreachable backend function must NOT be returned as a verified or inferred frontend/backend fact
    assert "unrelated_prime_utility" not in ans.answer_markdown
    assert not any("unrelated_prime_utility" in f["statement"] for f in ans.verified_facts)

    # Blueprint path, downstream DB table `orders`, unmatched `/api/legacy-missing`, and uncalled `/api/admin/metrics` must appear
    assert "/v2/orders" in ans.answer_markdown
    assert "orders" in ans.answer_markdown
    assert "/api/legacy-missing" in ans.answer_markdown
    assert "/api/admin/metrics" in ans.answer_markdown
    assert "HTTP method mismatch" in ans.answer_markdown
