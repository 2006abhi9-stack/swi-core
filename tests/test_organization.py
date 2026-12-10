"""Comprehensive tests for Workspace Organization Intelligence: detection, grouping, safety, approval, execution, verification, interruption recovery, rollback, and API."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from swi.analysis.pipeline import WorkspacePipeline
from swi.api.app import create_app
from swi.config import RuntimeKeyStore, SWISettings
from swi.knowledge.store import KnowledgeStore
from swi.organization.analyzer import WorkspaceOrganizationAnalyzer
from swi.organization.planner import WorkspaceOrganizationService
from swi.providers.router import ProviderRouter
from swi.strategist.engine import StrategistEngine


def _w(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _wb(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot_disk_state(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_file():
            out[rel] = _sha(p)
        elif p.is_dir():
            out[f"dir::{rel}"] = "dir"
    return out


def _make_stack(db_path: Path):
    settings = SWISettings(db_path=db_path)
    settings.providers.default_provider = "none"  # type: ignore[assignment]
    store = KnowledgeStore(settings.resolved_db_path())
    router = ProviderRouter(settings.providers, settings.privacy, RuntimeKeyStore(), store)
    pipeline = WorkspacePipeline(settings, store, router)
    analyzer = WorkspaceOrganizationAnalyzer(settings, store, router)
    service = WorkspaceOrganizationService(settings, store, router)
    strategist = StrategistEngine(settings, store, router)
    return settings, store, router, pipeline, analyzer, service, strategist


def _create_messy_workspace(root: Path) -> None:
    # Secret & ignored should stay protected
    _w(root / ".env", "SECRET=do_not_touch\n")
    _w(root / "package.json", '{"name": "messy-app", "main": "misc/client.js", "scripts": {"start": "python server.py"}}\n')
    _w(root / "Dockerfile", "FROM python:3.11-slim\nCOPY server.py /app/server.py\nCMD [\"python\", \"server.py\"]\n")

    # Root cluttered with backend, frontend, docs, tests, images
    _w(
        root / "server.py",
        'from flask import Flask, jsonify\n'
        'import db_store\n'
        'app = Flask(__name__)\n'
        '@app.get("/api/items")\n'
        'def list_items():\n'
        '    return jsonify({"items": db_store.fetch_items()})\n',
    )
    _w(
        root / "db_store.py",
        'import sqlite3\n'
        'def fetch_items():\n'
        '    conn = sqlite3.connect("app.db")\n'
        '    return conn.execute("SELECT id, name FROM items").fetchall()\n',
    )
    _w(
        root / "index.html",
        '<!doctype html><html><head><title>Messy App</title>'
        '<link rel="stylesheet" href="theme.css"></head>\n'
        '<body><img src="logo.png" alt="Logo"><script src="misc/client.js"></script></body></html>\n',
    )
    _w(root / "theme.css", 'body { background-image: url("logo.png"); color: #fff; }\n')
    _w(root / "misc" / "client.js", 'export async function loadItems() { return await fetch("/api/items"); }\n')

    # Assets with real SHA-256 duplicate (png) + same content vs similar filename non-duplicate
    png_bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
    _wb(root / "logo.png", png_bytes)
    _wb(root / "backup_assets" / "logo_copy.png", png_bytes)
    _w(root / "notes_v1.py", "def helper_a():\n    return 1\n")
    _w(root / "notes_v2.py", "def completely_different_fn(x, y):\n    return x * y + 42\n")

    # Potentially duplicated source implementation (different hashes, high line overlap)
    dup_body = (
        "def compute_metric(values):\n"
        "    total = 0\n"
        "    count = 0\n"
        "    for v in values:\n"
        "        total += v * 2\n"
        "        count += 1\n"
        "    if count == 0:\n"
        "        return 0\n"
        "    return total / count\n"
    )
    _w(root / "calc_alpha.py", "# copy 1\n" + dup_body)
    _w(root / "old" / "calc_beta.py", "# copy 2\n" + dup_body + "\nEXTRA = 1\n")

    # Circular dependency pair in unrelated places
    _w(root / "cycle_a.py", "import cycle_b\ndef fa():\n    return cycle_b.fb()\n")
    _w(root / "sub" / "cycle_b.py", "import cycle_a\ndef fb():\n    return 1\n")

    # Dynamic import & runtime path
    _w(
        root / "plugin_loader.py",
        'import importlib\n'
        'def load_plugin(name: str):\n'
        '    return importlib.import_module(name)\n'
        'def read_tpl(p):\n'
        '    return open(p).read()\n',
    )

    # Misplaced documentation & tests (linked + unlinked)
    _w(root / "API_GUIDE.md", "# API Guide\nRoutes defined in [server.py](server.py): `list_items`.\n")
    _w(root / "test_server.py", "import server\ndef test_list_items_exists():\n    assert callable(server.list_items)\n")
    _w(root / "test_orphan.py", "def test_standalone():\n    assert 2 + 2 == 4\n")

    # Deep nested folder, empty dir, 0-byte file, uncertain blob
    _w(root / "deep" / "a" / "b" / "c" / "deep_mod.py", "def deep_fn():\n    return True\n")
    (root / "empty_folder").mkdir(parents=True, exist_ok=True)
    _wb(root / "empty.txt", b"")
    _wb(root / "misc" / "blob_data.bin", b"\x01\x02\x03\x04\xff\xfe")


def test_organization_detection_read_only_and_comprehensive_findings(tmp_path: Path) -> None:
    proj = tmp_path / "messy_ws"
    _create_messy_workspace(proj)
    before_disk = _snapshot_disk_state(proj)

    _, store, _, pipeline, analyzer, _, strategist = _make_stack(tmp_path / "org.db")
    ws = store.register_workspace(proj, name="messy-ws")
    ws_id = ws["workspace_id"]
    pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)

    assessment = analyzer.analyze(ws_id, use_llm=False)

    # Strict read-only guarantee: disk contents, paths, and empty dirs must match identically
    assert _snapshot_disk_state(proj) == before_disk
    assert assessment.read_only_verified is True
    assert assessment.executed is False

    # Explainable score criteria
    assert 0 <= assessment.score_breakdown.score < 100
    assert len(assessment.score_breakdown.criteria) == 5

    # Structural, logical, dependency & duplicate findings coverage
    fids = {f.finding_id.split("_")[0] for f in assessment.findings}
    categories = {f.category for f in assessment.findings}
    assert {"structural", "logical", "dependency", "duplicate"}.issubset(categories)

    # Identical SHA-256 duplicates detected, NOT similar filenames notes_v1/v2
    dup_sets = [set(c.files) for c in assessment.duplicate_clusters]
    assert {"logo.png", "backup_assets/logo_copy.png"} in dup_sets
    assert not any("notes_v1.py" in ds and "notes_v2.py" in ds for ds in dup_sets)

    # Potential code duplication detected separately from SHA-256
    assert any(
        {d["file_a"], d["file_b"]} == {"calc_alpha.py", "old/calc_beta.py"}
        for d in assessment.potential_code_duplications
    )

    # Circular dependency & dynamic imports & config/build refs
    assert any(set(cyc) == {"cycle_a.py", "sub/cycle_b.py"} for cyc in assessment.dependency_impacts.circular_dependencies)
    assert any(di["file"] == "plugin_loader.py" for di in assessment.dependency_impacts.dynamic_imports)
    assert any(cr["source_file"] == "Dockerfile" for cr in assessment.dependency_impacts.config_build_refs)

    # Empty dir & empty file detected
    assert "empty_folder" in assessment.empty_dirs
    assert "empty.txt" in assessment.empty_files

    # Uncertain binary blob not forced into backend/frontend groups; dynamic file flagged high risk / review
    assert "misc/blob_data.bin" in assessment.uncertain_files
    prop_by_src = {p.source_path: p for p in assessment.proposals}
    assert prop_by_src["misc/blob_data.bin"].action == "review"
    assert prop_by_src["plugin_loader.py"].action == "review"
    assert prop_by_src[".env"].risk == "blocked"
    assert prop_by_src["Dockerfile"].risk == "blocked"

    # Strategist integration reuses organization intelligence without Gemini
    q_ans = strategist.ask(ws_id, "How is this workspace organized and are there duplicate files or messy folders?")
    assert q_ans.intent == "organization"
    assert q_ans.provider_used == "deterministic"
    assert "duplicate" in q_ans.answer_markdown.lower() or "mixed-role" in q_ans.answer_markdown.lower()


def test_intentional_unconventional_feature_structure_not_penalized(tmp_path: Path) -> None:
    proj = tmp_path / "feature_sliced"
    _w(proj / "README.md", "# Feature App\n")
    _w(
        proj / "billing" / "routes.py",
        'from billing import service\ndef handle_charge():\n    return service.charge()\n',
    )
    _w(proj / "billing" / "service.py", 'from billing import models\ndef charge():\n    return models.Record\n')
    _w(proj / "billing" / "models.py", 'class Record:\n    pass\n')
    _w(proj / "billing" / "test_billing.py", 'from billing import service\ndef test_charge():\n    assert service.charge()\n')

    _w(proj / "auth" / "tokens.py", 'def issue():\n    return "tok"\n')
    _w(proj / "auth" / "test_auth.py", 'from auth import tokens\ndef test_issue():\n    assert tokens.issue() == "tok"\n')

    _, store, _, pipeline, analyzer, _, _ = _make_stack(tmp_path / "feat.db")
    ws = store.register_workspace(proj, name="feature-app")
    pipeline.analyze_workspace(ws["workspace_id"], run_semantic_enrichment=False)

    res = analyzer.analyze(ws["workspace_id"])
    assert res.layout_style == "clean_feature_grouped"
    assert res.score_breakdown.score >= 95
    assert any(f.severity == "informational" and "cohesive" in f.title.lower() for f in res.findings)
    assert all(p.action == "keep" for p in res.proposals if p.source_path.startswith(("billing/", "auth/")))


def test_approval_collision_hash_drift_execution_verification_and_rollback(tmp_path: Path) -> None:
    proj = tmp_path / "reorg_e2e"
    _w(proj / "README.md", "# E2E Demo\nSee [API](API.md).\n")
    _w(proj / "API.md", "# API Spec\nHandled by [server.py](server.py).\n")
    _w(
        proj / "server.py",
        'from fastapi import FastAPI\n'
        'import helpers\n'
        'app = FastAPI()\n'
        '@app.get("/api/ping")\n'
        'def ping():\n'
        '    return {"pong": helpers.get_val()}\n',
    )
    _w(proj / "helpers.py", 'def get_val():\n    return "ok"\n')
    _w(proj / "index.html", '<html><body><img src="banner.png"><script src="client.js"></script></body></html>\n')
    _w(proj / "client.js", 'export async function runPing() { return await fetch("/api/ping"); }\n')
    _wb(proj / "banner.png", b"\x89PNG\r\n\x1a\n123456")
    _w(
        proj / "test_app.py",
        'import server\ndef test_ping_exists():\n    assert callable(server.ping)\n',
    )

    _, store, _, pipeline, analyzer, service, _ = _make_stack(tmp_path / "e2e.db")
    ws = store.register_workspace(proj, name="e2e-demo")
    ws_id = ws["workspace_id"]
    pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)

    assess = analyzer.analyze(ws_id)
    prop_map = {p.source_path: p for p in assess.proposals}

    # Test name collision detection via custom duplicate destination
    service.update_proposal_decisions(
        ws_id,
        assess.assessment_id,
        [
            {"move_id": prop_map["banner.png"].move_id, "decision": "modified", "custom_destination": "shared/item.bin"},
            {"move_id": prop_map["API.md"].move_id, "decision": "modified", "custom_destination": "shared/item.bin"},
        ],
    )
    bad_plan = service.create_execution_plan(ws_id, assess.assessment_id)
    assert bad_plan.preflight_passed is False
    assert bad_plan.collisions

    # Re-analyze cleanly, accept clean relocations + test custom move of client.js -> frontend/app.js
    assess2 = analyzer.analyze(ws_id)
    prop2 = {p.source_path: p for p in assess2.proposals}
    updates = [
        {"move_id": prop2["helpers.py"].move_id, "decision": "accepted"},
        {"move_id": prop2["server.py"].move_id, "decision": "accepted"},
        {"move_id": prop2["banner.png"].move_id, "decision": "accepted"},
        {"move_id": prop2["client.js"].move_id, "decision": "modified", "custom_destination": "frontend/app.js"},
        {"move_id": prop2["API.md"].move_id, "decision": "accepted"},
        {"move_id": prop2["test_app.py"].move_id, "decision": "accepted"},
    ]
    updated_assess = service.update_proposal_decisions(ws_id, assess2.assessment_id, updates)
    plan = service.create_execution_plan(ws_id, updated_assess.assessment_id, include_ref_updates=True)
    assert plan.preflight_passed is True
    assert not plan.collisions

    # Approval enforcement: executing without approved=True must fail cleanly
    with pytest.raises(PermissionError):
        service.execute_plan(ws_id, plan.plan_id, approved=False)

    # Record hashes before execution
    banner_sha_before = _sha(proj / "banner.png")
    server_sha_before = _sha(proj / "server.py")

    # Execute approved plan WITH pytest verification!
    report = service.execute_plan(ws_id, plan.plan_id, approved=True, run_tests=True)
    assert report.status == "completed"
    assert report.verification is not None
    assert report.verification.passed is True
    assert report.verification.files_exist_ok is True
    assert report.verification.sha256_preserved_ok is True
    assert report.verification.api_routes_ok is True
    assert report.verification.assets_configs_ok is True
    assert report.verification.tests_run_status == "passed"
    assert report.rollback_available is True

    # Verify files actually relocated, hashes preserved, and HTML/Python/MD refs updated!
    assert (proj / "frontend" / "app.js").is_file()
    assert not (proj / "client.js").exists()
    assert (proj / "frontend" / "assets" / "banner.png").is_file() or (proj / "assets" / "banner.png").is_file()
    banner_dest = next(m["to"] for m in report.files_moved if m["from"] == "banner.png")
    assert _sha(proj / banner_dest) == banner_sha_before
    html_text = (proj / "index.html").read_text(encoding="utf-8")
    assert banner_dest in html_text
    assert "frontend/app.js" in html_text

    server_dest = next(m["to"] for m in report.files_moved if m["from"] == "server.py")
    assert "helpers" in (proj / server_dest).read_text(encoding="utf-8")
    assert "from backend import helpers" in (proj / server_dest).read_text(encoding="utf-8") or _sha(proj / server_dest) == server_sha_before

    # Now test full Rollback back to original structure!
    rb_report = service.rollback_journal(ws_id, report.journal_id)
    assert rb_report.status == "rolled_back"
    assert (proj / "server.py").is_file()
    assert (proj / "client.js").is_file()
    assert (proj / "banner.png").is_file()
    assert _sha(proj / "banner.png") == banner_sha_before
    assert _sha(proj / "server.py") == server_sha_before
    assert 'src="banner.png"' in (proj / "index.html").read_text(encoding="utf-8")


def test_hash_drift_and_interrupted_operation_recovery(tmp_path: Path) -> None:
    proj = tmp_path / "interrupt_ws"
    _w(proj / "a_mod.py", "def a():\n    return 1\n")
    _w(proj / "b_mod.py", "def b():\n    return 2\n")
    _w(proj / "test_ab.py", "import a_mod, b_mod\ndef test_ok():\n    assert a_mod.a() + b_mod.b() == 3\n")
    _w(proj / "doc_extra.md", "# Notes\n")
    _w(proj / "index.html", "<html><body>Hi</body></html>\n")
    _wb(proj / "icon.png", b"\x89PNG\r\n\x1a\n99")

    _, store, _, pipeline, analyzer, service, _ = _make_stack(tmp_path / "int.db")
    ws = store.register_workspace(proj, name="int-ws")
    ws_id = ws["workspace_id"]
    pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)

    assess = analyzer.analyze(ws_id)
    prop = {p.source_path: p for p in assess.proposals}
    updated = service.update_proposal_decisions(
        ws_id,
        assess.assessment_id,
        [
            {"move_id": prop["a_mod.py"].move_id, "decision": "accepted"},
            {"move_id": prop["b_mod.py"].move_id, "decision": "accepted"},
        ],
    )

    # Modify a_mod.py on disk AFTER analysis -> preflight must reject drift!
    _w(proj / "a_mod.py", "def a():\n    return 999\n")
    drift_plan = service.create_execution_plan(ws_id, updated.assessment_id)
    assert drift_plan.preflight_passed is False
    assert any("a_mod.py" in msg for msg in drift_plan.changed_since_analysis)

    # Re-scan after modification so hashes align, then simulate mid-execution crash!
    pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)
    assess2 = analyzer.analyze(ws_id)
    prop2 = {p.source_path: p for p in assess2.proposals}
    updated2 = service.update_proposal_decisions(
        ws_id,
        assess2.assessment_id,
        [
            {"move_id": prop2["a_mod.py"].move_id, "decision": "accepted"},
            {"move_id": prop2["b_mod.py"].move_id, "decision": "accepted"},
        ],
    )
    clean_plan = service.create_execution_plan(ws_id, updated2.assessment_id)
    assert clean_plan.preflight_passed is True

    sha_a = _sha(proj / "a_mod.py")
    sha_b = _sha(proj / "b_mod.py")
    int_report = service.execute_plan(ws_id, clean_plan.plan_id, approved=True, _simulate_interrupt_after_op=1)
    assert int_report.status == "interrupted"
    assert int_report.rollback_available is True
    assert len(int_report.files_moved) == 1

    # Recover / rollback the interrupted journal cleanly
    rec_report = service.rollback_journal(ws_id, int_report.journal_id)
    assert rec_report.status == "rolled_back"
    assert (proj / "a_mod.py").is_file() and _sha(proj / "a_mod.py") == sha_a
    assert (proj / "b_mod.py").is_file() and _sha(proj / "b_mod.py") == sha_b


def test_organization_api_endpoints_and_ui_serving(tmp_path: Path) -> None:
    proj = tmp_path / "api_org_ws"
    _w(proj / "api.py", "from fastapi import FastAPI\napp = FastAPI()\n@app.get('/ok')\ndef ok():\n    return {'ok': True}\n")
    _w(proj / "index.html", "<html><body><script src='view.js'></script></body></html>\n")
    _w(proj / "view.js", "fetch('/ok');\n")
    _w(proj / "notes.md", "# Notes\n")
    _w(proj / "test_api.py", "import api\ndef test_ok():\n    assert api.ok() == {'ok': True}\n")
    _wb(proj / "logo.png", b"\x89PNG\r\n\x1a\n1")

    settings = SWISettings(db_path=tmp_path / "api_org.db")
    settings.providers.default_provider = "none"  # type: ignore[assignment]
    app = create_app(settings)
    client = TestClient(app)

    # Check UI serves new Organization tab & script cleanly
    ui_html = client.get("/").text
    assert "tab-organization" in ui_html
    assert "Workspace Organization" in ui_html
    assert client.get("/static/features/organization.js").status_code == 200

    reg = client.post("/api/workspaces", json={"path": str(proj), "analyze_now": True, "background_enrichment": False})
    assert reg.status_code == 200
    ws_id = reg.json()["workspace"]["workspace_id"]

    # Analyze read-only
    ar = client.post(f"/api/workspaces/{ws_id}/organization/analyze", json={"use_llm": False})
    assert ar.status_code == 200
    assess = ar.json()
    aid = assess["assessment_id"]
    moves = [p for p in assess["proposals"] if p["action"] == "move"]
    assert moves

    # Accept recommended moves
    up = client.patch(
        f"/api/workspaces/{ws_id}/organization/proposals/{aid}",
        json={"updates": [{"move_id": m["move_id"], "decision": "accepted"} for m in moves]},
    )
    assert up.status_code == 200

    # Create preflight plan
    pl = client.post(
        f"/api/workspaces/{ws_id}/organization/plans",
        json={"assessment_id": aid, "include_ref_updates": True},
    )
    assert pl.status_code == 200
    plan_id = pl.json()["plan_id"]
    assert pl.json()["preflight_passed"] is True

    # Must refuse execute without approval!
    denied = client.post(
        f"/api/workspaces/{ws_id}/organization/execute",
        json={"plan_id": plan_id, "approved": False},
    )
    assert denied.status_code == 403

    # Approve & execute
    exe = client.post(
        f"/api/workspaces/{ws_id}/organization/execute",
        json={"plan_id": plan_id, "approved": True, "run_tests": False},
    )
    assert exe.status_code == 200
    assert exe.json()["status"] == "completed"
    jid = exe.json()["journal_id"]

    # Rollback via API
    rb = client.post(
        f"/api/workspaces/{ws_id}/organization/rollback",
        json={"journal_id": jid},
    )
    assert rb.status_code == 200
    assert rb.json()["status"] == "rolled_back"


def test_custom_destination_outgoing_relative_and_multiline_imports(tmp_path: Path) -> None:
    """Priority 1 + 5.1: Switching a 'keep' file with outgoing relative imports to 'modified' regenerates and applies updates."""
    proj = tmp_path / "custom_out_ws"
    _w(proj / "pkg" / "user_profile.py", "def get_rate():\n    return 21\n")
    _w(proj / "pkg" / "tax_helpers.py", "def calc_tax(v):\n    return v * 2\n")
    _w(proj / "pkg" / "constants.py", "BASE_BONUS = 5\n")
    _w(
        proj / "pkg" / "order_item.py",
        "from .user_profile import get_rate\n"
        "from .tax_helpers import (\n"
        "    calc_tax,\n"
        ")\n"
        "from . import constants\n\n"
        "def compute_total():\n"
        "    return calc_tax(get_rate()) + constants.BASE_BONUS\n",
    )
    _w(proj / "app.py", "from pkg import order_item\ndef run():\n    return order_item.compute_total()\n")
    _w(
        proj / "pkg" / "test_order.py",
        "from pkg import order_item\n"
        "def test_total():\n"
        "    assert order_item.compute_total() == 47\n",
    )

    _, store, _, pipeline, analyzer, service, _ = _make_stack(tmp_path / "custom_out.db")
    ws = store.register_workspace(proj, name="custom-out")
    ws_id = ws["workspace_id"]
    pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)

    assess = analyzer.analyze(ws_id)
    prop_map = {p.source_path: p for p in assess.proposals}
    assert prop_map["pkg/order_item.py"].action == "keep"

    updated = service.update_proposal_decisions(
        ws_id,
        assess.assessment_id,
        [
            {
                "move_id": prop_map["pkg/order_item.py"].move_id,
                "decision": "modified",
                "custom_destination": "deep/nested/order_item.py",
            }
        ],
    )
    upd_prop = {p.source_path: p for p in updated.proposals}["pkg/order_item.py"]
    outgoing = [u for u in upd_prop.references_to_update if u.source_file == "pkg/order_item.py" and u.auto_applicable]
    incoming = [u for u in upd_prop.references_to_update if u.source_file != "pkg/order_item.py" and u.auto_applicable]
    assert len(outgoing) == 3
    assert any("from pkg.user_profile import get_rate" in u.new_ref for u in outgoing)
    assert any("from pkg.tax_helpers import (" in u.new_ref and "calc_tax," in u.new_ref for u in outgoing)
    assert any("from pkg import constants" in u.new_ref for u in outgoing)
    assert any(u.source_file == "app.py" and "from deep.nested import order_item" in u.new_ref for u in incoming)
    assert any(u.source_file == "pkg/test_order.py" for u in incoming)

    plan = service.create_execution_plan(ws_id, updated.assessment_id, include_ref_updates=True)
    assert plan.preflight_passed is True
    report = service.execute_plan(ws_id, plan.plan_id, approved=True, run_tests=True)
    assert report.status == "completed"
    assert report.verification is not None
    assert report.verification.passed is True
    assert report.verification.imports_verified_ok is True
    assert report.verification.tests_run_status == "passed"

    moved_text = (proj / "deep" / "nested" / "order_item.py").read_text(encoding="utf-8")
    assert "from pkg.user_profile import get_rate" in moved_text
    assert "from pkg.tax_helpers import (" in moved_text
    assert "from pkg import constants" in moved_text
    assert "from deep.nested import order_item" in (proj / "app.py").read_text(encoding="utf-8")


def test_custom_destination_incoming_imports_and_asset_links(tmp_path: Path) -> None:
    """Priority 1 + 5.2: Moving a module/JS/asset to a custom folder updates all stationary callers accurately."""
    proj = tmp_path / "custom_in_ws"
    _w(proj / "pkg" / "helpers.py", "def greet():\n    return 'hi'\n")
    _w(proj / "api.py", "from pkg import helpers\ndef msg():\n    return helpers.greet()\n")
    _w(proj / "routes" / "view.py", "from pkg.helpers import greet\ndef render():\n    return greet()\n")
    _w(proj / "shared" / "util.js", "export function fmt(x) { return String(x); }\n")
    _w(proj / "web" / "page.js", "import { fmt } from '../shared/util';\nexport const out = () => fmt(1);\n")
    _wb(proj / "shared" / "logo.png", b"\x89PNG\r\n\x1a\n1234")
    _w(proj / "web" / "index.html", "<html><body><img src='../shared/logo.png'><script src='./page.js'></script></body></html>\n")

    _, store, _, pipeline, analyzer, service, _ = _make_stack(tmp_path / "custom_in.db")
    ws = store.register_workspace(proj, name="custom-in")
    ws_id = ws["workspace_id"]
    pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)

    assess = analyzer.analyze(ws_id)
    pm = {p.source_path: p for p in assess.proposals}
    updated = service.update_proposal_decisions(
        ws_id,
        assess.assessment_id,
        [
            {"move_id": pm["pkg/helpers.py"].move_id, "decision": "modified", "custom_destination": "custom/core/helpers.py"},
            {"move_id": pm["shared/util.js"].move_id, "decision": "modified", "custom_destination": "web/lib/util.js"},
            {"move_id": pm["shared/logo.png"].move_id, "decision": "modified", "custom_destination": "web/assets/logo.png"},
        ],
    )
    h_refs = {u.source_file: u for u in {p.source_path: p for p in updated.proposals}["pkg/helpers.py"].references_to_update}
    assert "api.py" in h_refs and h_refs["api.py"].new_ref == "from custom.core import helpers"
    assert "routes/view.py" in h_refs and h_refs["routes/view.py"].new_ref == "from custom.core.helpers import greet"

    plan = service.create_execution_plan(ws_id, updated.assessment_id, include_ref_updates=True)
    assert plan.preflight_passed is True
    report = service.execute_plan(ws_id, plan.plan_id, approved=True, run_tests=False)
    assert report.status == "completed"
    assert report.verification is not None and report.verification.passed is True
    assert "from custom.core import helpers" in (proj / "api.py").read_text(encoding="utf-8")
    assert "from custom.core.helpers import greet" in (proj / "routes" / "view.py").read_text(encoding="utf-8")
    assert "'./lib/util'" in (proj / "web" / "page.js").read_text(encoding="utf-8")
    assert "'assets/logo.png'" in (proj / "web" / "index.html").read_text(encoding="utf-8")


def test_multiple_interdependent_files_moved_and_split_package_imports(tmp_path: Path) -> None:
    """Priority 1 + 5.3: Moving multiple interdependent Python & JS files together rewrites cross-imports cleanly."""
    proj = tmp_path / "interdep_ws"
    _w(proj / "pkg" / "gamma.py", "def g():\n    return 10\n")
    _w(proj / "pkg" / "delta.py", "def d():\n    return 5\n")
    _w(
        proj / "sub" / "beta.py",
        "from pkg import gamma, delta\n"
        "def b_val():\n"
        "    return gamma.g() + delta.d()\n",
    )
    _w(
        proj / "sub" / "alpha.py",
        "from .beta import b_val\n"
        "def a_val():\n"
        "    return b_val() + 1\n",
    )
    _w(proj / "c.js", "export function cFn() { return 7; }\n")
    _w(proj / "b.js", "import { cFn } from './c';\nexport function bFn() { return cFn(); }\n")
    _w(proj / "a.js", "import { bFn } from './b';\nexport function aFn() { return bFn(); }\n")
    _w(
        proj / "tests" / "test_interdep.py",
        "from sub.alpha import a_val\n"
        "def test_chain():\n"
        "    assert a_val() == 16\n",
    )

    _, store, _, pipeline, analyzer, service, _ = _make_stack(tmp_path / "interdep.db")
    ws = store.register_workspace(proj, name="interdep")
    ws_id = ws["workspace_id"]
    pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)

    assess = analyzer.analyze(ws_id)
    pm = {p.source_path: p for p in assess.proposals}
    updated = service.update_proposal_decisions(
        ws_id,
        assess.assessment_id,
        [
            {"move_id": pm["sub/alpha.py"].move_id, "decision": "modified", "custom_destination": "features/x/alpha.py"},
            {"move_id": pm["sub/beta.py"].move_id, "decision": "modified", "custom_destination": "features/x/beta.py"},
            {"move_id": pm["pkg/gamma.py"].move_id, "decision": "modified", "custom_destination": "core/gamma.py"},
            {"move_id": pm["a.js"].move_id, "decision": "modified", "custom_destination": "ui/pages/a.js"},
            {"move_id": pm["b.js"].move_id, "decision": "modified", "custom_destination": "ui/components/b.js"},
            {"move_id": pm["c.js"].move_id, "decision": "modified", "custom_destination": "ui/shared/c.js"},
        ],
    )
    plan = service.create_execution_plan(ws_id, updated.assessment_id, include_ref_updates=True)
    assert plan.preflight_passed is True

    report = service.execute_plan(ws_id, plan.plan_id, approved=True, run_tests=True)
    assert report.status == "completed"
    assert report.verification is not None
    assert report.verification.passed is True
    assert report.verification.imports_verified_ok is True
    assert report.verification.tests_run_status == "passed"

    beta_txt = (proj / "features" / "x" / "beta.py").read_text(encoding="utf-8")
    assert "from core import gamma" in beta_txt
    assert "from pkg import delta" in beta_txt
    assert "from features.x.beta import b_val" in (proj / "features" / "x" / "alpha.py").read_text(encoding="utf-8")
    assert "'../components/b'" in (proj / "ui" / "pages" / "a.js").read_text(encoding="utf-8")
    assert "'../shared/c'" in (proj / "ui" / "components" / "b.js").read_text(encoding="utf-8")
    assert sorted(report.verification.architecture_diff_summary["files_deleted"]) == sorted(
        ["a.js", "b.js", "c.js", "pkg/gamma.py", "sub/alpha.py", "sub/beta.py"]
    )


def test_post_move_verification_detects_broken_imports_without_pytest(tmp_path: Path) -> None:
    """Priority 2 + 5.4: Broken relative imports, moved root imports, and broken asset refs fail verification even with run_tests=False."""
    proj = tmp_path / "broken_verif_ws"
    _w(proj / "pkg" / "profile.py", "def val():\n    return 1\n")
    _w(proj / "pkg" / "consumer.py", "from .profile import val\ndef out():\n    return val()\n")
    _w(proj / "server.py", "def ping():\n    return 'pong'\n")
    _w(proj / "entry.py", "import server\ndef main():\n    return server.ping()\n")
    _wb(proj / "banner.png", b"\x89PNG\r\n\x1a\n77")
    _w(proj / "page.html", '<html><body><img src="banner.png"></body></html>\n')
    _w(proj / "ui" / "util.js", "export function v() { return 1; }\n")
    _w(proj / "ui" / "view.js", "import { v } from './util';\nexport const out = () => v();\n")

    _, store, _, pipeline, analyzer, service, _ = _make_stack(tmp_path / "broken_verif.db")
    ws = store.register_workspace(proj, name="broken-verif")
    ws_id = ws["workspace_id"]
    pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)

    # Case 1: Move pkg/consumer.py -> deep/consumer.py with include_ref_updates=False breaks relative `from .profile import val`
    assess = analyzer.analyze(ws_id)
    pm = {p.source_path: p for p in assess.proposals}
    u1 = service.update_proposal_decisions(
        ws_id,
        assess.assessment_id,
        [{"move_id": pm["pkg/consumer.py"].move_id, "decision": "modified", "custom_destination": "deep/consumer.py"}],
    )
    p1 = service.create_execution_plan(ws_id, u1.assessment_id, include_ref_updates=False)
    r1 = service.execute_plan(ws_id, p1.plan_id, approved=True, run_tests=False)
    assert r1.status == "failed_validation"
    assert r1.verification is not None
    assert r1.verification.passed is False
    assert r1.verification.imports_verified_ok is False
    assert any("relative" in iss.lower() or "consumer.py" in iss for iss in r1.verification.issues)
    assert service.rollback_journal(ws_id, r1.journal_id).status == "rolled_back"

    # Case 2: Move server.py -> backend/server.py, banner.png -> assets/banner.png, ui/view.js -> pages/view.js with include_ref_updates=False
    assess2 = analyzer.analyze(ws_id)
    pm2 = {p.source_path: p for p in assess2.proposals}
    u2 = service.update_proposal_decisions(
        ws_id,
        assess2.assessment_id,
        [
            {"move_id": pm2["server.py"].move_id, "decision": "modified", "custom_destination": "backend/server.py"},
            {"move_id": pm2["banner.png"].move_id, "decision": "modified", "custom_destination": "assets/banner.png"},
            {"move_id": pm2["ui/view.js"].move_id, "decision": "modified", "custom_destination": "pages/view.js"},
        ],
    )
    p2 = service.create_execution_plan(ws_id, u2.assessment_id, include_ref_updates=False)
    r2 = service.execute_plan(ws_id, p2.plan_id, approved=True, run_tests=False)
    assert r2.status == "failed_validation"
    assert r2.verification is not None
    assert r2.verification.passed is False
    assert r2.verification.imports_verified_ok is False
    assert r2.verification.assets_configs_ok is False
    assert any("pages/view.js" in iss for iss in r2.verification.issues)


def test_pep420_namespace_package_imports_not_flagged_as_orphans(tmp_path: Path) -> None:
    """Priority 3 + 5.5: PEP 420 namespace packages without __init__.py resolve imports cleanly and avoid false unused candidates."""
    proj = tmp_path / "pep420_ws"
    # Intentionally omit __init__.py across ns/ and ns/billing/
    _w(proj / "ns" / "billing" / "invoices.py", "def compute_total(x):\n    return x * 10\n")
    _w(proj / "ns" / "billing" / "tax.py", "def compute_tax(x):\n    return x * 2\n")
    _w(proj / "ns" / "billing" / "unused_old.py", "def legacy_unused():\n    return 0\n")
    _w(
        proj / "ns" / "jobs" / "worker.py",
        "from ..billing import tax\n"
        "def run_job(x):\n"
        "    return tax.compute_tax(x)\n",
    )
    _w(
        proj / "api.py",
        "from fastapi import FastAPI\n"
        "from ns.billing import invoices, tax\n"
        "from ns.jobs import worker\n"
        "app = FastAPI()\n"
        "@app.get('/bill')\n"
        "def bill():\n"
        "    return {'total': invoices.compute_total(2) + tax.compute_tax(2) + worker.run_job(1)}\n",
    )

    _, store, _, pipeline, analyzer, _, _ = _make_stack(tmp_path / "pep420.db")
    ws = store.register_workspace(proj, name="pep420")
    ws_id = ws["workspace_id"]
    res = pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)

    edges = store.get_edges(res["snapshot_id"])
    imp_pairs = {
        (e["source_id"].split("::", 1)[1], e["target_id"].split("::", 1)[1])
        for e in edges
        if e["edge_type"] == "imports_file"
    }
    assert ("api.py", "ns/billing/invoices.py") in imp_pairs
    assert ("api.py", "ns/billing/tax.py") in imp_pairs
    assert ("api.py", "ns/jobs/worker.py") in imp_pairs
    assert ("ns/jobs/worker.py", "ns/billing/tax.py") in imp_pairs

    assess = analyzer.analyze(ws_id)
    assert "ns/billing/invoices.py" not in assess.unused_candidates
    assert "ns/billing/tax.py" not in assess.unused_candidates
    assert "ns/jobs/worker.py" not in assess.unused_candidates
    assert "ns/billing/unused_old.py" in assess.unused_candidates


def test_interrupted_execution_backup_completeness_and_backup_preservation(tmp_path: Path) -> None:
    """Priority 4 + 5.6: Move backups allow recovery even when destination is lost/damaged and backups remain preserved."""
    proj = tmp_path / "backup_recover_ws"
    _w(proj / "mod_a.py", "def a():\n    return 'A'\n")
    _w(proj / "mod_b.py", "def b():\n    return 'B'\n")
    _w(proj / "caller.py", "import mod_a, mod_b\ndef go():\n    return mod_a.a() + mod_b.b()\n")
    before_disk = _snapshot_disk_state(proj)

    _, store, _, pipeline, analyzer, service, _ = _make_stack(tmp_path / "backup_rec.db")
    ws = store.register_workspace(proj, name="backup-rec")
    ws_id = ws["workspace_id"]
    pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)

    assess = analyzer.analyze(ws_id)
    pm = {p.source_path: p for p in assess.proposals}
    u = service.update_proposal_decisions(
        ws_id,
        assess.assessment_id,
        [
            {"move_id": pm["mod_a.py"].move_id, "decision": "modified", "custom_destination": "backend/mod_a.py"},
            {"move_id": pm["mod_b.py"].move_id, "decision": "modified", "custom_destination": "backend/mod_b.py"},
        ],
    )
    plan = service.create_execution_plan(ws_id, u.assessment_id, include_ref_updates=True)
    int_rep = service.execute_plan(ws_id, plan.plan_id, approved=True, _simulate_interrupt_after_op=1)
    assert int_rep.status == "interrupted"

    j_rec = store.get_organization_journal(int_rep.journal_id)["journal"]
    move_ops = [op for op in j_rec["operations"] if op["kind"] == "move_file"]
    assert all(op["backup_rel"] for op in move_ops)
    backup_dir = Path(j_rec["backup_dir"])
    for op in move_ops:
        assert (backup_dir / op["backup_rel"]).is_file()

    # Simulate external damage/loss of the completed destination file before recovery!
    moved_dest = proj / "backend" / "mod_a.py"
    assert moved_dest.is_file()
    moved_dest.unlink()

    rb = service.rollback_journal(ws_id, int_rep.journal_id)
    assert rb.status == "rolled_back"
    assert _snapshot_disk_state(proj) == before_disk

    # Verify backups were NOT deleted during or after rollback
    for op in move_ops:
        assert (backup_dir / op["backup_rel"]).is_file()


def test_complete_rollback_restores_all_files_and_references(tmp_path: Path) -> None:
    """Priority 4 + 5.7: Complete rollback restores moved files, updated Python/JS/HTML/MD references, empty dirs, and assessment state."""
    proj = tmp_path / "full_rollback_ws"
    _w(proj / "README.md", "# Demo\nSee [Guide](guide.md).\n")
    _w(proj / "guide.md", "# Guide\nModule: [core.py](pkg/core.py).\n")
    _w(proj / "pkg" / "core.py", "def val():\n    return 42\n")
    _w(proj / "pkg" / "service.py", "from .core import val\ndef run():\n    return val()\n")
    _w(proj / "main.py", "from pkg import core, service\ndef exec_fn():\n    return core.val() + service.run()\n")
    _w(proj / "ui.js", "import { ping } from './sub/net';\nexport function call() { return ping(); }\n")
    _w(proj / "sub" / "net.js", "export function ping() { return 1; }\n")
    _w(proj / "index.html", '<html><body><script src="ui.js"></script></body></html>\n')
    before_disk = _snapshot_disk_state(proj)

    _, store, _, pipeline, analyzer, service, _ = _make_stack(tmp_path / "full_rb.db")
    ws = store.register_workspace(proj, name="full-rb")
    ws_id = ws["workspace_id"]
    pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)

    assess = analyzer.analyze(ws_id)
    pm = {p.source_path: p for p in assess.proposals}
    u = service.update_proposal_decisions(
        ws_id,
        assess.assessment_id,
        [
            {"move_id": pm["pkg/service.py"].move_id, "decision": "modified", "custom_destination": "app/service.py"},
            {"move_id": pm["sub/net.js"].move_id, "decision": "modified", "custom_destination": "frontend/net.js"},
            {"move_id": pm["guide.md"].move_id, "decision": "modified", "custom_destination": "docs/guide.md"},
        ],
    )
    plan = service.create_execution_plan(ws_id, u.assessment_id, include_ref_updates=True)
    assert plan.preflight_passed is True
    exec_rep = service.execute_plan(ws_id, plan.plan_id, approved=True, run_tests=False)
    assert exec_rep.status == "completed"
    assert exec_rep.verification is not None and exec_rep.verification.passed is True
    assert store.get_organization_assessment(assess.assessment_id)["executed"] is True

    # Rollback everything
    rb_rep = service.rollback_journal(ws_id, exec_rep.journal_id)
    assert rb_rep.status == "rolled_back"
    assert _snapshot_disk_state(proj) == before_disk
    assert store.get_organization_assessment(assess.assessment_id)["executed"] is False
