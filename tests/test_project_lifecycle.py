"""Regression tests for project_lifecycle extraction, intent classification, and 13-section reporting."""

from __future__ import annotations

from pathlib import Path

import pytest

from swi.analysis.pipeline import WorkspacePipeline
from swi.config import RuntimeKeyStore, SWISettings
from swi.knowledge.store import KnowledgeStore
from swi.providers.router import ProviderRouter
from swi.strategist.engine import StrategistEngine, classify_question_intent
from swi.strategist.lifecycle import LIFECYCLE_SECTIONS


def _make_deterministic_stack(db_path: Path) -> tuple[KnowledgeStore, WorkspacePipeline, StrategistEngine]:
    settings = SWISettings(db_path=db_path)
    settings.providers.default_provider = "none"  # type: ignore[assignment]
    store = KnowledgeStore(settings.resolved_db_path())
    router = ProviderRouter(settings.providers, settings.privacy, RuntimeKeyStore(), store)
    pipeline = WorkspacePipeline(settings, store, router)
    strategist = StrategistEngine(settings, store, router)
    return store, pipeline, strategist


def _assert_all_13_sections_in_order(answer_markdown: str) -> None:
    positions: list[int] = []
    for title, _, _, _ in LIFECYCLE_SECTIONS:
        heading = f"#### {title}"
        assert heading in answer_markdown, f"Missing lifecycle section heading: {heading}"
        positions.append(answer_markdown.index(heading))
    assert positions == sorted(positions), f"Lifecycle sections out of order: {positions}"


def test_project_lifecycle_intent_classification() -> None:
    multi_line_prompt = (
        "Explain how this entire project works, starting from when a user opens the application "
        "until they receive the final result.\n\n"
        "Reconstruct the complete execution lifecycle:\n"
        "1. Application startup and initialization\n"
        "2. Frontend loading and UI triggers\n"
        "3. Frontend processing.\n"
        "4. Backend request handling.\n"
        "5. Database and Ollama external calls.\n"
        "6. Response updates back in the frontend."
    )
    assert classify_question_intent(multi_line_prompt) == "project_lifecycle"
    assert (
        classify_question_intent("Explain how this entire project works, starting from when a user opens the application until they receive the final result.")
        == "project_lifecycle"
    )
    assert (
        classify_question_intent("Trace the complete execution lifecycle from startup and initialization through user interaction to final output.")
        == "project_lifecycle"
    )
    assert classify_question_intent("How does the application start up and run from start to finish?") == "project_lifecycle"
    assert classify_question_intent("What happens from beginning to end when a user runs this app?") == "project_lifecycle"
    assert classify_question_intent("Explain application startup, initialization, runtime flow, and how all modules cooperate.") == "project_lifecycle"

    # Existing intents must not be hijacked
    assert classify_question_intent("How does the frontend communicate with the backend?") == "frontend_backend"
    assert classify_question_intent("Trace Axios calls from React components to the FastAPI server") == "frontend_backend"
    assert classify_question_intent("Explain the overall architecture of this project.") == "architecture"
    assert classify_question_intent("Which API routes interact with database tables?") == "api_to_db"
    assert classify_question_intent("Does documentation match the code?") == "doc_consistency"
    assert classify_question_intent("Which tests verify verify_credentials?") == "tests"


@pytest.mark.skipif(not Path("X:/CHRONON").exists(), reason="Real X:/CHRONON workspace not present")
def test_chronon_real_workspace_project_lifecycle(tmp_path: Path) -> None:
    store, pipeline, strategist = _make_deterministic_stack(tmp_path / "chronon_lifecycle.db")
    ws = store.register_workspace(Path("X:/CHRONON"), name="CHRONON")
    ws_id = ws["workspace_id"]

    res = pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)
    sid = res["snapshot_id"]

    symbols = store.get_symbols(sid)
    edges = store.get_edges(sid)

    # Verify startup & external service extraction additions
    entry_syms = [s for s in symbols if s["kind"] == "entry_point"]
    assert any(s["file_path"] == "backend/main.py" and s["name"] == "__main__" for s in entry_syms)
    assert any(s["file_path"] == "backend/main.py" and s["name"] == "module_init" for s in entry_syms)
    assert any(s["file_path"] == "chronon.html" and (s.get("metadata") or {}).get("entry_kind") == "html_entry" for s in entry_syms)
    assert any(s["file_path"] == "chronon.html" and s["name"] == "js_startup" for s in entry_syms)

    ext_edges = [e for e in edges if e["edge_type"] == "calls_external_api"]
    assert any("11434/api/chat" in str(e["target_id"]) for e in ext_edges)

    ans = strategist.ask(
        ws_id,
        (
            "Explain how this entire project works, starting from when a user opens the application "
            "until they receive the final result.\n\n"
            "3. Frontend processing.\n"
            "4. Backend request handling."
        ),
    )
    assert ans.intent == "project_lifecycle"
    assert ans.provider_used == "deterministic"
    _assert_all_13_sections_in_order(ans.answer_markdown)

    md = ans.answer_markdown
    assert "initialize_database" in md and "backend/database.py" in md
    assert "127.0.0.1:5000" in md or "5000" in md
    assert "populateVoices" in md
    assert "unlockSystem" in md
    assert "executeCommand" in md
    assert "/api/healthcare/fast" in md
    assert "/api/healthcare/deep" in md
    assert "extract_symptoms_deep" in md
    assert "http://localhost:11434/api/chat" in md
    assert "processHealthcareData" in md
    assert "doctors" in md and "problems" in md
    assert "Main.exe" in md and "TaskStructures.class" in md
    assert "Main.c" in md and "TaskStructures.java" in md

    # Focused frontend-backend communication prompt still routes to frontend_backend
    ans_fe = strategist.ask(ws_id, "How does the frontend communicate with the backend?")
    assert ans_fe.intent == "frontend_backend"
    assert "#### 1. Verified Frontend Requests" in ans_fe.answer_markdown


def test_project_lifecycle_backend_cli_without_frontend(tmp_path: Path) -> None:
    proj = tmp_path / "cli_worker"
    proj.mkdir()
    (proj / "pyproject.toml").write_text(
        '[project]\nname = "cli-worker"\nversion = "0.1.0"\ndependencies = ["requests"]\n\n[project.scripts]\nrun-worker = "worker:main"\n',
        encoding="utf-8",
    )
    (proj / "db.py").write_text(
        'import sqlite3\nDB_PATH = "jobs.db"\n\n'
        'def init_db():\n'
        '    conn = sqlite3.connect(DB_PATH)\n'
        '    conn.execute("CREATE TABLE IF NOT EXISTS jobs (id INTEGER PRIMARY KEY, status TEXT)")\n',
        encoding="utf-8",
    )
    (proj / "worker.py").write_text(
        'import db\n\n'
        'def process_batch():\n'
        '    return {"processed": 1}\n\n'
        'def main():\n'
        '    db.init_db()\n'
        '    return process_batch()\n\n'
        'if __name__ == "__main__":\n'
        '    main()\n',
        encoding="utf-8",
    )

    store, pipeline, strategist = _make_deterministic_stack(tmp_path / "cli_swi.db")
    ws = store.register_workspace(proj, name="cli-worker")
    pipeline.analyze_workspace(ws["workspace_id"], run_semantic_enrichment=False)

    ans = strategist.ask(ws["workspace_id"], "Explain how this entire project works from start to finish.")
    assert ans.intent == "project_lifecycle"
    _assert_all_13_sections_in_order(ans.answer_markdown)
    assert "No frontend HTML/JS/UI initialization was detected" in ans.answer_markdown
    assert "worker.py" in ans.answer_markdown
    assert "jobs" in ans.answer_markdown


def test_project_lifecycle_fastapi_lifespan_external_script_no_db(tmp_path: Path) -> None:
    proj = tmp_path / "stateless_web"
    proj.mkdir()
    (proj / "index.html").write_text(
        '<!doctype html><html><head><title>Score App</title></head><body>\n'
        '<button id="go" onclick="runScore()">Go</button>\n'
        '<script src="app.js"></script>\n'
        '</body></html>\n',
        encoding="utf-8",
    )
    (proj / "app.js").write_text(
        'document.addEventListener("DOMContentLoaded", setupUi);\n'
        'function setupUi() { return true; }\n'
        'async function runScore() {\n'
        '  const res = await fetch("/score", { method: "POST", body: JSON.stringify({ query: "hi" }) });\n'
        '  const data = await res.json();\n'
        '  addLog(data.score);\n'
        '}\n',
        encoding="utf-8",
    )
    (proj / "server.py").write_text(
        'from contextlib import asynccontextmanager\n'
        'import httpx\n'
        'from fastapi import FastAPI\n\n'
        'MODEL_URL = "https://api.example.com/score"\n\n'
        '@asynccontextmanager\n'
        'async def lifespan(app):\n'
        '    yield\n\n'
        'app = FastAPI(lifespan=lifespan)\n\n'
        '@app.post("/score")\n'
        'def score_handler(payload: dict):\n'
        '    r = httpx.post(MODEL_URL, json=payload)\n'
        '    return {"score": r.json().get("value", 0)}\n',
        encoding="utf-8",
    )

    store, pipeline, strategist = _make_deterministic_stack(tmp_path / "web_swi.db")
    ws = store.register_workspace(proj, name="stateless-web")
    pipeline.analyze_workspace(ws["workspace_id"], run_semantic_enrichment=False)

    ans = strategist.ask(ws["workspace_id"], "Trace the complete execution lifecycle from startup and initialization through user interaction to final output.")
    assert ans.intent == "project_lifecycle"
    _assert_all_13_sections_in_order(ans.answer_markdown)
    assert "DOMContentLoaded" in ans.answer_markdown
    assert "setupUi" in ans.answer_markdown
    assert "lifespan" in ans.answer_markdown
    assert "https://api.example.com/score" in ans.answer_markdown
    assert "No database schemas, SQL operations, or external HTTP service calls" not in ans.answer_markdown
