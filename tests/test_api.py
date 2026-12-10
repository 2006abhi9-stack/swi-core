"""FastAPI HTTP integration tests for SWI REST endpoints and web UI serving."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from swi.api.app import create_app
from swi.config import SWISettings


def test_api_end_to_end_and_security_boundaries(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr("swi.config.RuntimeKeyStore._dotenv_lookup", lambda self, var_name: None)

    proj = tmp_path / "demo_repo"
    proj.mkdir()
    (proj / ".env").write_text("SECRET=should_never_serve\n", encoding="utf-8")
    (proj / "service.py").write_text(
        "def compute_total(price: float, qty: int) -> float:\n    return price * qty\n",
        encoding="utf-8",
    )

    settings = SWISettings(db_path=tmp_path / "api_test.db")
    client = TestClient(create_app(settings))

    # Index HTML & modular static assets serve cleanly with no-store cache headers & versioned links
    ui_resp = client.get("/")
    assert ui_resp.status_code == 200
    assert "no-store" in ui_resp.headers.get("cache-control", "").lower()
    assert "/static/styles.css?v=" in ui_resp.text
    assert "/static/app.js?v=" in ui_resp.text
    assert "Strategic Workspace Intelligence" in ui_resp.text
    for marker in ("space-backdrop", "cera-stage-mount", "cera-control-drawer", "header-more-menu", "main-tablist"):
        assert marker in ui_resp.text
    for asset in (
        "/static/styles.css",
        "/static/shared/tokens.css",
        "/static/shared/components.css",
        "/static/shared/dom.js",
        "/static/shared/markdown.js",
        "/static/shared/space-canvas.js",
        "/static/shared/cera-stage.js",
        "/static/shared/cera-control-drawer.js",
        "/static/services/swi-api.js",
        "/static/features/explorer.js",
        "/static/features/strategist.js",
        "/static/features/architecture.js",
        "/static/features/search.js",
        "/static/features/snapshots.js",
        "/static/features/diagnostics.js",
        "/static/features/dialogs.js",
        "/static/app.js",
    ):
        asset_resp = client.get(asset)
        assert asset_resp.status_code == 200
        assert "no-store" in asset_resp.headers.get("cache-control", "").lower()
        if asset == "/static/styles.css":
            assert "html, body" not in asset_resp.text.split("@layer base")[1].split("}")[0]
            assert "min-block-size: 100%;" in asset_resp.text
            assert "overflow-x: clip;" in asset_resp.text
            assert "@import url('/static/shared/components.css?v=" in asset_resp.text

    # Health check & default provider check (Gemini primary reasoning, separate local embeddings)
    assert client.get("/api/health").json()["status"] == "ok"
    prov_cfg = client.get("/api/settings/providers").json()
    assert prov_cfg["default_provider"] == "gemini"
    assert prov_cfg["resolved_tasks"]["qa_synthesis"]["model"] == "gemini-3.8-flash"
    assert prov_cfg["tasks"]["embeddings"]["provider"] == "none"

    # Register & analyze workspace
    reg = client.post(
        "/api/workspaces",
        json={"path": str(proj), "name": "DemoRepo", "analyze_now": True, "background_enrichment": False},
    )
    assert reg.status_code == 200
    ws_id = reg.json()["workspace"]["workspace_id"]

    # Overview, architecture, files, search
    assert client.get(f"/api/workspaces/{ws_id}/overview").status_code == 200
    assert client.get(f"/api/workspaces/{ws_id}/architecture").status_code == 200
    files_resp = client.get(f"/api/workspaces/{ws_id}/files")
    assert files_resp.status_code == 200
    assert any(f["rel_path"] == "service.py" for f in files_resp.json()["files"])

    # Secret file & path traversal must be blocked (403)
    assert client.get(f"/api/workspaces/{ws_id}/files/content", params={"path": ".env"}).status_code == 403
    assert client.get(f"/api/workspaces/{ws_id}/files/content", params={"path": "../api_test.db"}).status_code == 403

    # Permitted file slice succeeds
    content_resp = client.get(f"/api/workspaces/{ws_id}/files/content", params={"path": "service.py"})
    assert content_resp.status_code == 200
    assert "compute_total" in content_resp.json()["content"]

    # Hybrid search & Strategist Q&A
    search_resp = client.get(f"/api/workspaces/{ws_id}/search", params={"q": "compute_total"})
    assert search_resp.status_code == 200
    assert len(search_resp.json()["symbols"]) == 1

    ask_resp = client.post(f"/api/workspaces/{ws_id}/ask", json={"question": "What does compute_total do?"})
    assert ask_resp.status_code == 200
    body = ask_resp.json()
    assert any("compute_total" in f["statement"] for f in body["verified_facts"])

    # Runtime key setting masks keys in responses
    upd = client.post(
        "/api/settings/providers",
        json={"default_provider": "none", "api_keys": {"openai": "sk-testsecretvalue9876"}},
    )
    assert upd.status_code == 200
    masked = upd.json()["keys"]["openai"]["masked"]
    assert "testsecretvalue" not in masked
    assert masked.endswith("9876")

    # Modify file and re-analyze via API
    (proj / "service.py").write_text(
        "def compute_total(price: float, qty: int, discount: float = 0.0) -> float:\n    return (price * qty) - discount\n",
        encoding="utf-8",
    )
    reanalyze = client.post(f"/api/workspaces/{ws_id}/analyze", json={"force_full": False, "background_enrichment": False})
    assert reanalyze.status_code == 200
    assert reanalyze.json()["version_number"] == 2
    assert "service.py" in reanalyze.json()["diff_report"]["files_modified"]
