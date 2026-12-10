"""Universal version-aware workspace analysis, invalidation, and recovery regression suite."""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from swi.analysis import versioning
from swi.analysis.pipeline import WorkspacePipeline
from swi.api.app import create_app
from swi.config import RuntimeKeyStore, SWISettings
from swi.extractors.documents import HtmlExtractor
from swi.extractors.python_extractor import PythonExtractor
from swi.extractors.treesitter_code import TreeSitterCodeExtractor
from swi.knowledge.store import KnowledgeStore
from swi.models import EvidenceRef, ExtractedEdge, ExtractionResult, ScannedFile
from swi.organization.analyzer import WorkspaceOrganizationAnalyzer
from swi.providers.router import ProviderRouter
from swi.strategist.engine import StrategistEngine


def _w(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _make_multilang_project(root: Path) -> None:
    _w(
        root / "backend" / "app.py",
        "from backend import service\ndef endpoint():\n    return service.work()\n",
    )
    _w(root / "backend" / "service.py", "def work():\n    return 42\n")
    _w(
        root / "jvm" / "OrdersCtrl.java",
        "public class OrdersCtrl {\n    public static void main(String[] args) {}\n    public String list() { return \"ok\"; }\n}\n",
    )
    _w(root / "native" / "core.c", "int core_fn(int x) { return x + 1; }\nint main(void) { return core_fn(1); }\n")
    _w(root / "native" / "helper.cpp", "int cpp_helper(int v) { return v * 2; }\n")
    _w(
        root / "web" / "widget.tsx",
        'export function Widget() { fetch("/api/items"); return <div>Widget</div>; }\n',
    )
    _w(
        root / "web" / "index.html",
        '<!doctype html><html><head><title>App</title></head><body><script>async function load() { await fetch("/api/items"); }</script></body></html>\n',
    )
    _w(root / "db" / "schema.sql", "CREATE TABLE items (id INTEGER PRIMARY KEY, title TEXT);\n")
    _w(root / "README.md", "# Multi-Language App\nSee `backend/app.py`.\n")


def _make_env(db_path: Path):
    settings = SWISettings(db_path=db_path)
    settings.providers.default_provider = "none"  # type: ignore[assignment]
    store = KnowledgeStore(settings.resolved_db_path())
    router = ProviderRouter(settings.providers, settings.privacy, RuntimeKeyStore(), store)
    pipeline = WorkspacePipeline(settings, store, router)
    analyzer = WorkspaceOrganizationAnalyzer(settings, store, router)
    strategist = StrategistEngine(settings, store, router)
    return settings, store, router, pipeline, analyzer, strategist


def _spy_extracts(pipeline: WorkspacePipeline, monkeypatch) -> list[str]:
    called: list[str] = []
    orig_extract = pipeline.registry.extract

    def _wrapped(sf: ScannedFile) -> ExtractionResult:
        called.append(sf.rel_path)
        return orig_extract(sf)

    monkeypatch.setattr(pipeline.registry, "extract", _wrapped)
    return called


# ---------------------------------------------------------------------------
# Items 1-4 & Scope Isolation: Selective Extractor Version Invalidation
# ---------------------------------------------------------------------------


def test_python_extractor_version_bump_reextracts_only_python(tmp_path: Path, monkeypatch) -> None:
    proj = tmp_path / "polyglot"
    _make_multilang_project(proj)
    _, store, _, pipeline, _, _ = _make_env(tmp_path / "py_bump.db")

    ws = store.register_workspace(proj, name="polyglot")
    ws_id = ws["workspace_id"]
    called = _spy_extracts(pipeline, monkeypatch)

    r1 = pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)
    assert r1["changed"] is True
    assert r1["version_number"] == 1
    assert len(called) == 9
    called.clear()

    # Matching versions + unchanged files -> clean incremental reuse (no new snapshot)
    r_same = pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)
    assert r_same["changed"] is False
    assert r_same["snapshot_id"] == r1["snapshot_id"]
    assert called == []

    # Bump ONLY PythonExtractor version -> only Python files re-extracted; Java/C/C++/TSX/HTML/SQL/MD reused
    monkeypatch.setattr(PythonExtractor, "extractor_version", "9.1.0")
    r2 = pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)
    assert r2["changed"] is True
    assert r2["version_number"] == 2
    assert set(called) == {"backend/app.py", "backend/service.py"}
    assert r2["summary"]["reanalyzed_file_count"] == 2
    assert r2["summary"]["reused_file_count"] == 7


def test_java_and_c_cpp_extractor_version_bumps_are_scoped(tmp_path: Path, monkeypatch) -> None:
    proj = tmp_path / "polyglot_native"
    _make_multilang_project(proj)
    _, store, _, pipeline, _, _ = _make_env(tmp_path / "native_bump.db")

    ws = store.register_workspace(proj)
    ws_id = ws["workspace_id"]
    called = _spy_extracts(pipeline, monkeypatch)

    pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)
    called.clear()

    # Item 2: Bump Java extractor only -> only OrdersCtrl.java re-extracted
    monkeypatch.setitem(TreeSitterCodeExtractor.language_versions, "java", "2.5.0")
    r_java = pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)
    assert r_java["changed"] is True
    assert set(called) == {"jvm/OrdersCtrl.java"}
    assert r_java["summary"]["reanalyzed_file_count"] == 1
    assert r_java["summary"]["reused_file_count"] == 8
    called.clear()

    # Item 3: Bump C and C++ extractor versions -> only C/C++ files re-extracted
    monkeypatch.setitem(TreeSitterCodeExtractor.language_versions, "c", "2.6.0")
    monkeypatch.setitem(TreeSitterCodeExtractor.language_versions, "cpp", "2.6.0")
    r_cc = pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)
    assert r_cc["changed"] is True
    assert set(called) == {"native/core.c", "native/helper.cpp"}
    assert r_cc["summary"]["reanalyzed_file_count"] == 2
    assert r_cc["summary"]["reused_file_count"] == 7


def test_js_ts_and_html_transitive_version_invalidation(tmp_path: Path, monkeypatch) -> None:
    proj = tmp_path / "web_deps"
    _make_multilang_project(proj)
    _, store, _, pipeline, _, _ = _make_env(tmp_path / "web_bump.db")

    ws = store.register_workspace(proj)
    ws_id = ws["workspace_id"]
    called = _spy_extracts(pipeline, monkeypatch)

    pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)
    called.clear()

    # Item 4a: JS/TS bump invalidates TSX AND HTML (HtmlExtractor parses inline scripts via TreeSitterCodeExtractor)
    monkeypatch.setitem(TreeSitterCodeExtractor.language_versions, "typescript", "2.4.0")
    monkeypatch.setitem(TreeSitterCodeExtractor.language_versions, "tsx", "2.4.0")
    r_ts = pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)
    assert r_ts["changed"] is True
    assert set(called) == {"web/widget.tsx", "web/index.html"}
    assert r_ts["summary"]["reused_file_count"] == 7
    called.clear()

    # Item 4b: HTML-only bump invalidates ONLY index.html (does NOT re-extract TSX or Python/Java/C)
    monkeypatch.setattr(HtmlExtractor, "extractor_version", "2.9.0")
    r_html = pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)
    assert r_html["changed"] is True
    assert set(called) == {"web/index.html"}
    assert r_html["summary"]["reused_file_count"] == 8


# ---------------------------------------------------------------------------
# Items 5-6: Linker & Analysis Schema / Scanner Invalidation
# ---------------------------------------------------------------------------


def test_linker_version_bump_rebuilds_edges_without_reextracting_files(tmp_path: Path, monkeypatch) -> None:
    proj = tmp_path / "linker_proj"
    _make_multilang_project(proj)
    _, store, _, pipeline, _, _ = _make_env(tmp_path / "linker_bump.db")

    ws = store.register_workspace(proj)
    ws_id = ws["workspace_id"]
    called = _spy_extracts(pipeline, monkeypatch)

    r1 = pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)
    called.clear()

    orig_link = pipeline.linker.link
    linker_calls = 0

    def _custom_link(exts: list[ExtractionResult]) -> list[ExtractedEdge]:
        nonlocal linker_calls
        linker_calls += 1
        out = orig_link(exts)
        out.append(
            ExtractedEdge(
                source_id="file::backend/app.py",
                target_id="file::db/schema.sql",
                edge_type="synthetic_linker_v2",
                status="inferred",
                confidence=0.9,
                evidence=EvidenceRef(file_path="backend/app.py", line_start=1, line_end=1, snippet="linker_v2"),
            )
        )
        return out

    monkeypatch.setattr(pipeline.linker, "link", _custom_link)
    monkeypatch.setattr(versioning, "LINKER_VERSION", "2.1.0")

    r2 = pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)
    assert r2["changed"] is True
    assert r2["version_number"] == 2
    assert linker_calls == 1
    assert called == []  # All cached extractions reused cleanly
    assert r2["summary"]["reanalyzed_file_count"] == 0
    assert r2["summary"]["reused_file_count"] == 9

    v2_edges = store.get_edges(r2["snapshot_id"])
    assert any(e["edge_type"] == "synthetic_linker_v2" for e in v2_edges)
    # Historical V1 did not get mutated
    v1_edges = store.get_edges(r1["snapshot_id"])
    assert not any(e["edge_type"] == "synthetic_linker_v2" for e in v1_edges)


def test_schema_and_scanner_version_changes_force_conservative_full_reextract(tmp_path: Path, monkeypatch) -> None:
    proj = tmp_path / "schema_proj"
    _make_multilang_project(proj)
    _, store, _, pipeline, _, _ = _make_env(tmp_path / "schema_bump.db")

    ws = store.register_workspace(proj)
    ws_id = ws["workspace_id"]
    called = _spy_extracts(pipeline, monkeypatch)

    pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)
    called.clear()

    # Analysis schema version change must trigger conservative full re-analysis across all files
    monkeypatch.setattr(versioning, "ANALYSIS_SCHEMA_VERSION", "3.0.0")
    r2 = pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)
    assert r2["changed"] is True
    assert r2["version_number"] == 2
    assert r2["summary"]["reanalyzed_file_count"] == 9
    assert r2["summary"]["reused_file_count"] == 0
    assert r2["version_invalidation"]["reextract_all"] is True
    called.clear()

    # Scanner version change must also conservatively re-index all files
    monkeypatch.setattr(versioning, "SCANNER_VERSION", "2.5.0")
    r3 = pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)
    assert r3["changed"] is True
    assert r3["version_number"] == 3
    assert r3["summary"]["reanalyzed_file_count"] == 9
    assert r3["version_invalidation"]["reextract_all"] is True


# ---------------------------------------------------------------------------
# Items 7, 9, 10, 11, 12: Legacy Upgrade, Subfolders, Multi-WS & Failure Safety
# ---------------------------------------------------------------------------


def test_legacy_unversioned_db_auto_upgrades_universally(tmp_path: Path) -> None:
    """Simulates a pre-versioning SQLite database (like an existing user DB before SWI upgrade) and verifies universal upgrade."""
    proj = tmp_path / "arbitrary_sub" / "nested_app"
    _w(
        proj / "server.py",
        "from flask import Flask\nimport store\napp = Flask(__name__)\n@app.get('/api/ping')\ndef ping(): return store.read()\n",
    )
    _w(
        proj / "store.py",
        'import sqlite3\ndef read(): return sqlite3.connect("d.db").execute("SELECT 1").fetchall()\n',
    )
    _w(proj / "Tool.c", "int main() { return 0; }\n")
    _w(proj / "Helper.java", "public class Helper { public static void main(String[] args) {} }\n")
    (proj / "Tool.exe").write_bytes(b"MZ\x90\x00")

    db_path = tmp_path / "legacy.db"
    _, store, _, pipeline, analyzer, _ = _make_env(db_path)
    ws = store.register_workspace(proj, name="nested-ws")
    ws_id = ws["workspace_id"]
    r1 = pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)
    sid1 = r1["snapshot_id"]

    # Corrupt/downgrade Snapshot 1 in SQLite to simulate a pre-versioning snapshot (missing analysis_versions + stale symbols/file_kind)
    with sqlite3.connect(str(db_path)) as conn:
        snap_row = conn.execute("SELECT summary_json FROM snapshots WHERE snapshot_id = ?", (sid1,)).fetchone()
        summary_old = json.loads(snap_row[0])
        summary_old.pop("analysis_versions", None)
        summary_old.pop("version_invalidation", None)
        conn.execute(
            "UPDATE snapshots SET analysis_versions_json = '{}', summary_json = ? WHERE snapshot_id = ?",
            (json.dumps(summary_old), sid1),
        )
        conn.execute(
            "UPDATE files SET extractor_version = '', file_kind = 'unknown' WHERE snapshot_id = ? AND rel_path = 'Tool.exe'",
            (sid1,),
        )
        conn.execute("UPDATE files SET extractor_version = '' WHERE snapshot_id = ?", (sid1,))
        conn.execute(
            "UPDATE symbols SET kind = 'function' WHERE snapshot_id = ? AND file_path = 'Tool.c' AND name = 'main'",
            (sid1,),
        )
        conn.execute(
            "UPDATE symbols SET kind = 'method' WHERE snapshot_id = ? AND file_path = 'Helper.java' AND name = 'main'",
            (sid1,),
        )

    assert pipeline.check_workspace_staleness(ws_id)["is_legacy"] is True

    # Calling OrganizationAnalyzer.analyze() safely upgrades legacy Snapshot 1 -> Validated Snapshot 2 automatically
    assess = analyzer.analyze(ws_id, use_llm=False)
    assert assess.snapshot_id > sid1
    assert pipeline.check_workspace_staleness(ws_id)["is_stale"] is False

    by_role = {g.role: set(g.files) for g in assess.logical_groups}
    assert "Tool.c" in by_role.get("standalone_c", set())
    assert "Helper.java" in by_role.get("standalone_java", set())
    assert "Tool.exe" in by_role.get("compiled_artifact", set())
    assert assess.unused_candidates == []

    # Historical V1 remains preserved in snapshot history alongside upgraded V2
    snaps = store.list_snapshots(ws_id)
    assert [s["version_number"] for s in snaps] == [2, 1]
    assert versioning.check_snapshot_staleness(snaps[1])["is_legacy"] is True
    assert versioning.check_snapshot_staleness(snaps[0])["is_stale"] is False


def test_failed_reanalysis_preserves_published_snapshot_and_multi_workspace_isolation(tmp_path: Path, monkeypatch) -> None:
    ws_a_dir = tmp_path / "workspace_alpha"
    ws_b_dir = tmp_path / "workspace_beta"
    _w(ws_a_dir / "main.py", "def alpha():\n    return 1\n")
    _w(ws_b_dir / "app.py", "def beta():\n    return 2\n")

    settings, store, _, pipeline, _, strategist = _make_env(tmp_path / "multi_fail.db")
    ws_a = store.register_workspace(ws_a_dir, name="Alpha")["workspace_id"]
    ws_b = store.register_workspace(ws_b_dir, name="Beta")["workspace_id"]

    res_a1 = pipeline.analyze_workspace(ws_a, run_semantic_enrichment=False)
    res_b1 = pipeline.analyze_workspace(ws_b, run_semantic_enrichment=False)

    # Path-agnostic version fingerprint must match across arbitrary workspace names/paths
    assert res_a1["analysis_versions"]["fingerprint"] == res_b1["analysis_versions"]["fingerprint"]

    # Force failure during candidate extraction on ws_a after PythonExtractor bump
    monkeypatch.setattr(PythonExtractor, "extractor_version", "4.0.0")
    orig_py_extract = PythonExtractor.extract

    def _boom_on_alpha(self, sf: ScannedFile) -> ExtractionResult:
        if "workspace_alpha" in sf.abs_path:
            raise RuntimeError("Simulated parser crash mid-upgrade")
        return orig_py_extract(self, sf)

    monkeypatch.setattr(PythonExtractor, "extract", _boom_on_alpha)

    try:
        pipeline.analyze_workspace(ws_a, run_semantic_enrichment=False)
        raise AssertionError("Expected analyze_workspace to raise on parser failure")
    except RuntimeError:
        pass

    # Active published snapshot for ws_a must STILL be V1 and remain queryable
    active_a = store.get_latest_published_snapshot(ws_a)
    assert active_a is not None
    assert active_a["snapshot_id"] == res_a1["snapshot_id"]
    assert active_a["version_number"] == 1
    snaps_a = store.list_snapshots(ws_a)
    assert [s["lifecycle_state"] for s in snaps_a] == ["failed", "published"]

    # Strategist continues operating cleanly on preserved V1 (recording upgrade warning without replacing V1)
    ans_a = strategist.ask(ws_a, "What functions exist in main.py?")
    assert "alpha" in ans_a.answer_markdown or any("alpha" in str(f) for f in ans_a.verified_facts)
    assert any("outdated" in u.lower() or "preserved" in u.lower() for u in ans_a.unknowns)

    # ws_b upgrades completely independently without cross-workspace contamination
    res_b2 = pipeline.analyze_workspace(ws_b, run_semantic_enrichment=False)
    assert res_b2["changed"] is True
    assert res_b2["version_number"] == 2
    assert store.get_latest_published_snapshot(ws_a)["snapshot_id"] == res_a1["snapshot_id"]


def test_api_and_cli_universal_upgrade_arbitrary_non_chronon_workspace(tmp_path: Path, monkeypatch) -> None:
    """Validates an independent JS/Python/Markdown workspace via HTTP API (/upgrade-stale, /snapshots) & UI snapshots renderer."""
    proj = tmp_path / "analytics_portal"
    _w(proj / "package.json", '{"name": "analytics-portal", "dependencies": {"express": "^4.18.0"}}')
    _w(proj / "src" / "server.js", 'const express = require("express");\nconst app = express();\napp.get("/api/metrics", (req, res) => res.json({}));\n')
    _w(proj / "docs" / "METRICS.md", "# Metrics\nCalls `/api/metrics` in `src/server.js`.\n")

    settings = SWISettings(db_path=tmp_path / "api_upgrade.db")
    settings.providers.default_provider = "none"  # type: ignore[assignment]
    client = TestClient(create_app(settings))

    reg = client.post("/api/workspaces", json={"path": str(proj), "analyze_now": True, "background_enrichment": False})
    assert reg.status_code == 200
    ws_id = reg.json()["workspace"]["workspace_id"]

    snaps_resp = client.get(f"/api/workspaces/{ws_id}/snapshots")
    assert snaps_resp.status_code == 200
    body1 = snaps_resp.json()
    assert body1["snapshot_staleness"]["is_stale"] is False
    assert body1["snapshots"][0]["analysis_versions"]["fingerprint"] == body1["current_versions"]["fingerprint"]

    # Bump LINKER_VERSION -> /snapshots and /overview immediately report staleness
    monkeypatch.setattr(versioning, "LINKER_VERSION", "2.9.0")
    ov_stale = client.get(f"/api/workspaces/{ws_id}/overview").json()
    assert ov_stale["snapshot_staleness"]["is_stale"] is True
    assert "linker" in ov_stale["snapshot_staleness"]["stale_components"]

    # Universal upgrade endpoint safely rebuilds stale workspace and preserves V1 history
    up_resp = client.post("/api/workspaces/upgrade-stale", json={"workspace_id": None})
    assert up_resp.status_code == 200
    up_body = up_resp.json()
    assert len(up_body["upgraded"]) == 1
    assert up_body["upgraded"][0]["version_number"] == 2

    snaps_after = client.get(f"/api/workspaces/{ws_id}/snapshots").json()
    assert snaps_after["snapshot_staleness"]["is_stale"] is False
    assert [s["version_number"] for s in snaps_after["snapshots"]] == [2, 1]
    assert snaps_after["snapshots"][0]["staleness"]["is_stale"] is False
    assert snaps_after["snapshots"][1]["staleness"]["is_stale"] is True

    # Verify snapshots.js UI renders both version metadata and Current/Outdated badges cleanly
    node_bin = shutil.which("node")
    assert node_bin
    repo_root = Path(__file__).resolve().parents[1]
    payload_file = tmp_path / "snaps_payload.json"
    payload_file.write_text(json.dumps(snaps_after), encoding="utf-8")
    mjs = tmp_path / "verify_snaps_ui.mjs"
    mjs.write_text(
        """
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';

class MockNode {
  constructor(nodeType, tagName = '') {
    this.nodeType = nodeType; this.tagName = tagName; this.children = [];
    this.className = ''; this.attributes = {}; this._textContent = '';
    this.listeners = {}; this.style = { setProperty() {} };
  }
  append(...items) {
    for (const item of items) {
      if (item === null || item === undefined) continue;
      if (typeof item === 'object' && typeof item.nodeType === 'number') this.children.push(item);
      else this.children.push(new MockTextNode(String(item)));
    }
  }
  appendChild(c) { this.append(c); return c; }
  replaceChildren(...items) { this.children = []; this.append(...items); }
  addEventListener(t, fn) { this.listeners[t] = fn; }
  get textContent() { return this.children.length ? this.children.map((c) => c.textContent).join('') : this._textContent; }
  set textContent(v) { this.children = []; this._textContent = v == null ? '' : String(v); }
}
class MockTextNode extends MockNode {
  constructor(text) { super(3, '#text'); this._textContent = String(text); }
  get textContent() { return this._textContent; }
}
globalThis.Node = MockNode;
globalThis.document = {
  createElement(tag) { return new MockNode(1, String(tag).toUpperCase()); },
  createTextNode(txt) { return new MockTextNode(String(txt)); },
};

const { renderSnapshotsAndDiffs } = await import(pathToFileURL(process.env.SNAPS_JS).href);
const data = JSON.parse(fs.readFileSync(process.env.PAYLOAD_JSON, 'utf-8'));
const container = new MockNode(1, 'DIV');
renderSnapshotsAndDiffs(container, data, () => {});
const txt = container.textContent;
assert.ok(!txt.includes('[object'));
assert.ok(txt.includes('Current'));
assert.ok(txt.includes('Outdated'));
assert.ok(txt.includes(data.current_versions.fingerprint));
console.log('SNAPS_UI_OK');
""".lstrip(),
        encoding="utf-8",
    )
    import os
    env = dict(os.environ)
    env["SNAPS_JS"] = str(repo_root / "swi" / "web" / "features" / "snapshots.js")
    env["PAYLOAD_JSON"] = str(payload_file)
    proc = subprocess.run([node_bin, str(mjs)], capture_output=True, text=True, env=env, timeout=30)
    assert proc.returncode == 0, f"Snapshots UI failed: {proc.stderr}"
    assert "SNAPS_UI_OK" in proc.stdout
    sys.stdout.flush()


def test_framework_structural_versions_assessment_staleness_and_cli_upgrade(tmp_path: Path, monkeypatch) -> None:
    """Framework & structural version bumps rebuild snapshot/assessment staleness without unnecessary AST re-extraction, and CLI upgrade recovers cleanly."""
    proj = tmp_path / "flask_nested"
    _w(proj / "requirements.txt", "flask==3.0.0\nsqlite-utils\n")
    _w(
        proj / "api.py",
        "from flask import Flask\napp = Flask(__name__)\n@app.get('/health')\ndef health(): return {'ok': True}\n",
    )

    db_path = tmp_path / "cli_upgrade.db"
    settings, store, _, pipeline, analyzer, _ = _make_env(db_path)
    ws = store.register_workspace(proj, name="FlaskSvc")
    ws_id = ws["workspace_id"]

    r1 = pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)
    assess1 = analyzer.analyze(ws_id, use_llm=False)
    assert assess1.analyzer_version == versioning.ORGANIZATION_ANALYZER_VERSION
    assert assess1.snapshot_analysis_versions["fingerprint"] == r1["analysis_versions"]["fingerprint"]

    # Bumping ONLY FRAMEWORK_DETECTOR_VERSION reuses AST extractions while rebuilding snapshot V2
    called = _spy_extracts(pipeline, monkeypatch)
    monkeypatch.setattr(versioning, "FRAMEWORK_DETECTOR_VERSION", "2.5.0")
    r2 = pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)
    assert r2["changed"] is True
    assert r2["version_number"] == 2
    assert called == []  # 0 AST re-extractions needed
    assert r2["summary"]["reused_file_count"] == 2

    # Check API surfaces assessment_stale when ORGANIZATION_ANALYZER_VERSION bumps before re-assessing
    monkeypatch.setattr(versioning, "ORGANIZATION_ANALYZER_VERSION", "2.9.0")
    client = TestClient(create_app(settings))
    org_get = client.get(f"/api/workspaces/{ws_id}/organization").json()
    assert org_get["snapshot_staleness"]["is_stale"] is True
    assert org_get["assessment_stale"] is True

    # CLI `swi upgrade --check` & `swi upgrade` handle arbitrary persisted DBs universally
    from swi import cli as swi_cli

    monkeypatch.setattr(SWISettings, "resolved_db_path", lambda self: db_path)
    monkeypatch.setattr(sys, "argv", ["swi", "upgrade", "--check"])
    swi_cli.main()
    # Still V2 until actual upgrade runs
    assert store.get_latest_published_snapshot(ws_id)["version_number"] == 2

    monkeypatch.setattr(sys, "argv", ["swi", "upgrade"])
    swi_cli.main()
    assert store.get_latest_published_snapshot(ws_id)["version_number"] == 3
    assert pipeline.check_workspace_staleness(ws_id)["is_stale"] is False

