"""Comprehensive synthetic regression suite for SWI Phase 2 Organization Intelligence Depth."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from swi.analysis.pipeline import WorkspacePipeline
from swi.api.app import create_app
from swi.config import PrivacyBoundaryConfig, RuntimeKeyStore, SWISettings
from swi.connector.scanner import WorkspaceScanner
from swi.extractors.treesitter_code import TreeSitterCodeExtractor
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


def _snapshot_disk_state(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_file():
            out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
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


def _index_and_analyze(tmp_path: Path, proj: Path, name: str = "phase2-ws"):
    _, store, _, pipeline, analyzer, service, strategist = _make_stack(tmp_path / f"{name}.db")
    ws = store.register_workspace(proj, name=name)
    ws_id = ws["workspace_id"]
    pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)
    assessment = analyzer.analyze(ws_id, use_llm=False)
    return ws_id, store, analyzer, service, strategist, assessment


# ---------------------------------------------------------------------------
# Scenario 1: Cross-layer logical feature grouping across directories
# ---------------------------------------------------------------------------


def test_phase2_feature_grouping_across_layers_and_read_only(tmp_path: Path) -> None:
    proj = tmp_path / "cross_layer_feature"
    _w(proj / "pyproject.toml", '[project]\nname = "shop"\ndependencies = ["fastapi"]\n')
    _w(
        proj / "backend" / "orders.py",
        "from fastapi import FastAPI\n"
        "from backend import order_service\n"
        "app = FastAPI()\n"
        '@app.post("/api/orders")\n'
        "def submit_order(payload: dict):\n"
        "    return order_service.create_order(payload)\n",
    )
    _w(
        proj / "backend" / "order_service.py",
        "import sqlite3\n"
        "def create_order(payload: dict):\n"
        '    conn = sqlite3.connect("shop.db")\n'
        '    conn.execute("INSERT INTO orders (id) VALUES (1)")\n'
        '    return {"ok": True}\n',
    )
    _w(
        proj / "frontend" / "OrderPanel.tsx",
        'export async function OrderPanel() {\n'
        '  await fetch("/api/orders", { method: "POST" });\n'
        "  return <div>Orders</div>;\n"
        "}\n",
    )
    _w(
        proj / "database" / "order_schema.sql",
        "CREATE TABLE orders (\n  id INTEGER PRIMARY KEY,\n  total REAL\n);\n",
    )
    _w(
        proj / "tests" / "test_orders.py",
        "from backend import order_service\n"
        "def test_create_order():\n"
        '    assert callable(order_service.create_order)\n',
    )
    _w(
        proj / "docs" / "orders.md",
        "# Orders Architecture\nPrimary workflow lives in [order_service.py](../backend/order_service.py).\n",
    )

    before_disk = _snapshot_disk_state(proj)
    _, _, _, _, _, res = _index_and_analyze(tmp_path, proj, "s1")
    after_disk = _snapshot_disk_state(proj)

    # Strictly read-only guarantee
    assert before_disk == after_disk
    assert res.read_only_verified is True
    assert res.executed is False

    # Existing technical role grouping preserved
    assert any(g.role == "frontend" for g in res.logical_groups)
    assert any(g.role == "backend_api" for g in res.logical_groups)

    # Cross-layer Orders feature group reconstructed cleanly
    order_feats = [fg for fg in res.feature_groups if "order" in fg.name.lower()]
    assert order_feats, f"Expected Orders feature group, got {[fg.name for fg in res.feature_groups]}"
    orders_fg = order_feats[0]
    expected_files = {
        "backend/orders.py",
        "backend/order_service.py",
        "frontend/OrderPanel.tsx",
        "database/order_schema.sql",
        "tests/test_orders.py",
        "docs/orders.md",
    }
    assert expected_files.issubset(set(orders_fg.files))
    assert len(orders_fg.layers) >= 4
    assert orders_fg.evidence


# ---------------------------------------------------------------------------
# Scenario 2: Multiple distinct features inside the same technical directory
# ---------------------------------------------------------------------------


def test_phase2_multiple_features_same_technical_layer_separated(tmp_path: Path) -> None:
    proj = tmp_path / "shared_backend_dir"
    _w(proj / "backend" / "orders_api.py", "from backend import orders_repo\ndef list_orders():\n    return orders_repo.load_orders()\n")
    _w(proj / "backend" / "orders_repo.py", "def load_orders():\n    return []\n")
    _w(proj / "tests" / "test_orders.py", "from backend import orders_api\ndef test_orders():\n    assert orders_api.list_orders() == []\n")

    _w(proj / "backend" / "users_api.py", "from backend import users_repo\ndef list_users():\n    return users_repo.load_users()\n")
    _w(proj / "backend" / "users_repo.py", "def load_users():\n    return []\n")
    _w(proj / "tests" / "test_users.py", "from backend import users_api\ndef test_users():\n    assert users_api.list_users() == []\n")

    _, _, _, _, _, res = _index_and_analyze(tmp_path, proj, "s2")
    names = {fg.name.lower(): set(fg.files) for fg in res.feature_groups}
    orders_key = next((k for k in names if "order" in k), None)
    users_key = next((k for k in names if "user" in k), None)
    assert orders_key and users_key and orders_key != users_key
    assert {"backend/orders_api.py", "backend/orders_repo.py"}.issubset(names[orders_key])
    assert {"backend/users_api.py", "backend/users_repo.py"}.issubset(names[users_key])
    assert "backend/users_api.py" not in names[orders_key]
    assert "backend/orders_api.py" not in names[users_key]


# ---------------------------------------------------------------------------
# Scenario 3: Multi-framework detection + strict no-filename-only guessing guard
# ---------------------------------------------------------------------------


def test_phase2_multi_framework_detection_strict_no_filename_guessing(tmp_path: Path) -> None:
    proj_multi = tmp_path / "multi_fw"
    _w(proj_multi / "pyproject.toml", '[project]\nname = "multi"\ndependencies = ["fastapi", "pytest"]\n')
    _w(
        proj_multi / "package.json",
        '{\n  "name": "multi-fe",\n  "dependencies": {"react": "^18.0.0", "express": "^4.18.0"},\n'
        '  "devDependencies": {"vite": "^5.0.0", "vitest": "^1.0.0"}\n}\n',
    )
    _w(proj_multi / "Dockerfile", "FROM python:3.11\nCOPY backend/api.py /app/api.py\n")
    _w(proj_multi / "backend" / "api.py", 'from fastapi import FastAPI\napp = FastAPI()\n@app.get("/health")\ndef ok():\n    return {"ok": True}\n')
    _w(proj_multi / "frontend" / "App.tsx", 'import React from "react";\nexport function App() { return <main>Hi</main>; }\n')
    _w(proj_multi / "gateway" / "server.js", 'import express from "express";\nconst app = express();\napp.get("/gw", (req, res) => res.json({}));\n')
    _w(proj_multi / "tests" / "test_api.py", "import pytest\ndef test_ok():\n    assert True\n")

    _, _, _, _, _, res_multi = _index_and_analyze(tmp_path, proj_multi, "s3a")
    fw_names = {fw.name for fw in res_multi.framework_insights}
    assert {"FastAPI", "React", "Vite", "Express", "Pytest", "Jest / Vitest", "Docker"}.issubset(fw_names)

    # Anti-filename-guessing & vitest-not-vite strict guard
    proj_guard = tmp_path / "strict_guard"
    _w(proj_guard / "package.json", '{"name": "unit", "devDependencies": {"vitest": "^1.2.0"}}\n')
    _w(proj_guard / "vite_helper.py", "def compute(x):\n    return x + 1\n")
    _w(proj_guard / "django_notes.py", "def render_note():\n    return 'note'\n")
    _w(proj_guard / "flask_demo.py", "def hello():\n    return 'hi'\n")
    _w(proj_guard / "tests" / "app.test.js", 'import { expect } from "vitest";\nexpect(1).toBe(1);\n')

    _, _, _, _, _, res_guard = _index_and_analyze(tmp_path, proj_guard, "s3b")
    guard_fw = {fw.name for fw in res_guard.framework_insights}
    assert "Jest / Vitest" in guard_fw
    assert "Vite" not in guard_fw
    assert "Django" not in guard_fw
    assert "Flask" not in guard_fw
    assert "Next.js" not in guard_fw


# ---------------------------------------------------------------------------
# Scenario 4: Valid framework conventions NOT flagged as misplaced or violations
# ---------------------------------------------------------------------------


def test_phase2_framework_conventions_not_flagged_as_misplaced(tmp_path: Path) -> None:
    # 4A: Flask templates/ & static/
    proj_flask = tmp_path / "flask_conv"
    _w(proj_flask / "requirements.txt", "flask==3.0.0\n")
    _w(
        proj_flask / "app.py",
        'from flask import Flask, render_template\n'
        "app = Flask(__name__)\n"
        '@app.get("/")\n'
        "def home():\n"
        '    return render_template("home.html")\n',
    )
    _w(proj_flask / "templates" / "home.html", '<html><body><script src="/static/ui.js"></script></body></html>\n')
    _w(proj_flask / "static" / "ui.js", 'console.log("loaded");\n')
    _, _, _, _, _, res_flask = _index_and_analyze(tmp_path, proj_flask, "s4_flask")
    flask_fids = {f.finding_id for f in res_flask.findings}
    assert not any(fid.startswith("misplaced_") for fid in flask_fids)
    flask_props = {p.source_path: p.action for p in res_flask.proposals}
    assert flask_props["templates/home.html"] == "keep"
    assert flask_props["static/ui.js"] == "keep"

    # 4B: Django modular app + migrations
    proj_django = tmp_path / "django_conv"
    _w(proj_django / "pyproject.toml", '[project]\nname = "dj"\ndependencies = ["django"]\n')
    _w(proj_django / "manage.py", 'import os\ndef main():\n    return os.getcwd()\n')
    _w(proj_django / "orders" / "__init__.py", "")
    _w(proj_django / "orders" / "models.py", "from django.db import models\nclass Order(models.Model):\n    pass\n")
    _w(proj_django / "orders" / "views.py", "from django.http import JsonResponse\nfrom orders import models\ndef order_list(request):\n    return JsonResponse({'ok': bool(models.Order)})\n")
    _w(proj_django / "orders" / "urls.py", "from django.urls import path\nfrom orders import views\nurlpatterns = [path('orders/', views.order_list)]\n")
    _w(proj_django / "orders" / "admin.py", "from django.contrib import admin\nfrom orders.models import Order\n")
    _w(proj_django / "orders" / "migrations" / "__init__.py", "")
    _w(proj_django / "orders" / "migrations" / "0001_initial.py", "from django.db import migrations\nclass Migration(migrations.Migration):\n    pass\n")

    _, _, _, _, _, res_dj = _index_and_analyze(tmp_path, proj_django, "s4_django")
    assert any(fw.name == "Django" for fw in res_dj.framework_insights)
    assert not any(f.finding_id.startswith(("struct_mixed", "misplaced_")) for f in res_dj.findings)
    assert "orders/urls.py" not in res_dj.unused_candidates
    assert "orders/migrations/0001_initial.py" not in res_dj.unused_candidates
    dj_props = {p.source_path: p.action for p in res_dj.proposals}
    assert dj_props["orders/models.py"] == "keep"
    assert dj_props["orders/urls.py"] == "keep"
    assert dj_props["orders/migrations/0001_initial.py"] == "keep"

    # 4C: Next.js App Router + Route Handler
    proj_next = tmp_path / "nextjs_conv"
    _w(proj_next / "package.json", '{"name": "nx", "dependencies": {"next": "^14.2.0", "react": "^18.0.0"}}\n')
    _w(proj_next / "next.config.mjs", "export default {};\n")
    _w(proj_next / "app" / "dashboard" / "page.tsx", "export default function DashboardPage() { return <section>Dash</section>; }\n")
    _w(proj_next / "app" / "api" / "ping" / "route.ts", "export async function GET() { return Response.json({ ok: true }); }\n")

    _, _, _, _, _, res_nx = _index_and_analyze(tmp_path, proj_next, "s4_next")
    assert any(fw.name == "Next.js" for fw in res_nx.framework_insights)
    assert "app/dashboard/page.tsx" not in res_nx.unused_candidates
    assert "app/api/ping/route.ts" not in res_nx.unused_candidates
    nx_dead_names = {u.name for u in res_nx.unused_symbols}
    assert "DashboardPage" not in nx_dead_names or "GET" not in nx_dead_names
    assert "GET" not in nx_dead_names


# ---------------------------------------------------------------------------
# Scenario 5: Mixed-responsibility detection (file-level + catch-all folder)
# ---------------------------------------------------------------------------


def test_phase2_mixed_responsibility_file_and_catchall_folder(tmp_path: Path) -> None:
    proj = tmp_path / "mixed_ws"
    _w(proj / "pyproject.toml", '[project]\nname = "mixed"\ndependencies = ["flask"]\n')
    # File mixing HTTP route + direct SQL persistence + UI rendering
    _w(
        proj / "legacy" / "mega_module.py",
        "import sqlite3\n"
        "from flask import Flask, render_template\n"
        "app = Flask(__name__)\n\n"
        "class OrderModel:\n"
        "    pass\n\n"
        '@app.get("/orders")\n'
        "def orders_endpoint():\n"
        '    conn = sqlite3.connect("x.db")\n'
        '    rows = conn.execute("SELECT id FROM orders").fetchall()\n'
        '    return render_template("orders.html", rows=rows)\n\n'
        "def send_invoice_email():\n"
        '    return "sent"\n\n'
        "def resize_avatar_png():\n"
        '    return b"png"\n',
    )
    # Catch-all folder mixing unrelated feature files cleanly
    _w(proj / "misc_dump" / "orders_util.py", "def calc_order():\n    return 10\n")
    _w(proj / "misc_dump" / "invoices_mailer.py", "def mail_invoice():\n    return 'ok'\n")
    _w(proj / "misc_dump" / "analytics_chart.py", "def plot_metrics():\n    return [1, 2]\n")

    _, _, _, _, _, res = _index_and_analyze(tmp_path, proj, "s5")
    mixed_file_findings = [f for f in res.findings if f.finding_id.startswith("mixed_module_")]
    assert mixed_file_findings, f"Expected mixed_module_ finding, got {[f.finding_id for f in res.findings]}"
    mf = mixed_file_findings[0]
    assert "legacy/mega_module.py" in mf.affected_files
    assert mf.symbol_names
    assert mf.evidence and all(ev.line_start >= 1 for ev in mf.evidence)

    mixed_dir_findings = [f for f in res.findings if f.finding_id.startswith("mixed_feature_dir_")]
    assert any("misc_dump" in f.affected_dirs for f in mixed_dir_findings)


# ---------------------------------------------------------------------------
# Scenario 6: Large cohesive single-domain module NOT falsely flagged
# ---------------------------------------------------------------------------


def test_phase2_cohesive_large_module_not_falsely_flagged(tmp_path: Path) -> None:
    proj = tmp_path / "cohesive_mod"
    _w(
        proj / "billing" / "invoice_calculator.py",
        "def _validate_invoice_line(line):\n    return line['qty'] > 0\n\n"
        "def compute_invoice_subtotal(lines):\n"
        "    return sum(l['price'] * l['qty'] for l in lines if _validate_invoice_line(l))\n\n"
        "def compute_invoice_tax(subtotal, rate):\n"
        "    return round(subtotal * rate, 2)\n\n"
        "def compute_invoice_discount(subtotal, coupon):\n"
        "    return subtotal * 0.1 if coupon else 0.0\n\n"
        "def apply_invoice_credit(total, credit):\n"
        "    return max(0.0, total - credit)\n\n"
        "def finalize_invoice_total(lines, rate=0.1, coupon=False, credit=0.0):\n"
        "    sub = compute_invoice_subtotal(lines)\n"
        "    tax = compute_invoice_tax(sub, rate)\n"
        "    disc = compute_invoice_discount(sub, coupon)\n"
        "    return apply_invoice_credit(sub + tax - disc, credit)\n",
    )
    _w(
        proj / "billing" / "runner.py",
        "from billing.invoice_calculator import finalize_invoice_total\n"
        "def run_billing():\n"
        "    return finalize_invoice_total([{'price': 10, 'qty': 2}])\n",
    )
    _, _, _, _, _, res = _index_and_analyze(tmp_path, proj, "s6")
    assert not any(
        f.finding_id.startswith("mixed_file_") and "billing/invoice_calculator.py" in f.affected_files
        for f in res.findings
    )


# ---------------------------------------------------------------------------
# Scenario 7: Unused Python & JS/TS symbols detected with accurate lines
# ---------------------------------------------------------------------------


def test_phase2_unused_symbols_python_and_js_detected_with_real_lines(tmp_path: Path) -> None:
    proj = tmp_path / "unused_syms"
    py_text = (
        "def used_helper():\n"
        "    return 42\n\n"
        "def dead_python_helper(x):\n"
        "    return x * 2\n\n"
        "class UnusedLegacyProcessor:\n"
        "    pass\n"
    )
    js_text = (
        "export function publicWidget() {\n"
        "  return 1;\n"
        "}\n\n"
        "function deadLocalJsHelper() {\n"
        "  return 99;\n"
        "}\n"
    )
    _w(proj / "core" / "ops.py", py_text)
    _w(proj / "core" / "caller.py", "from core.ops import used_helper\ndef run():\n    return used_helper()\n")
    _w(proj / "frontend" / "widget.js", js_text)

    before_disk = _snapshot_disk_state(proj)
    _, _, _, _, _, res = _index_and_analyze(tmp_path, proj, "s7")
    after_disk = _snapshot_disk_state(proj)
    assert before_disk == after_disk  # Never auto-delete code

    by_name = {(u.file_path, u.name): u for u in res.unused_symbols}
    assert ("core/ops.py", "dead_python_helper") in by_name
    assert ("core/ops.py", "UnusedLegacyProcessor") in by_name
    assert ("frontend/widget.js", "deadLocalJsHelper") in by_name
    assert ("core/ops.py", "used_helper") not in by_name

    py_dead = by_name[("core/ops.py", "dead_python_helper")]
    assert py_dead.status == "verified_unused"
    assert py_dead.line_start == 4
    assert py_dead.evidence.line_start == 4

    js_dead = by_name[("frontend/widget.js", "deadLocalJsHelper")]
    assert js_dead.status == "verified_unused"
    assert js_dead.qualified_name == "deadLocalJsHelper"
    assert js_dead.line_start == 5


# ---------------------------------------------------------------------------
# Scenario 8: Public exports, decorators, entrypoints, tests excluded
# ---------------------------------------------------------------------------


def test_phase2_public_exports_decorators_entrypoints_and_tests_excluded(tmp_path: Path) -> None:
    proj = tmp_path / "excluded_syms"
    _w(
        proj / "pyproject.toml",
        '[project]\nname = "cliapp"\ndependencies = ["fastapi", "pytest"]\n\n'
        '[project.scripts]\ncliapp = "pkg.cli:start_server"\n',
    )
    _w(proj / "pkg" / "cli.py", "def start_server():\n    return 'running'\n")
    _w(
        proj / "pkg" / "api.py",
        'from fastapi import APIRouter\n'
        '__all__ = ["exported_contract_fn"]\n'
        'router = APIRouter()\n\n'
        "def exported_contract_fn():\n"
        "    return 1\n\n"
        '@router.get("/ping")\n'
        "def ping_route():\n"
        '    return {"ok": True}\n',
    )
    _w(
        proj / "tests" / "conftest.py",
        "import pytest\n"
        "@pytest.fixture\n"
        "def db_session():\n"
        "    return object()\n",
    )
    _w(
        proj / "frontend" / "Public.tsx",
        "export function PublicBanner() { return <div>Hi</div>; }\n"
        "function internalDefaultComp() { return <span>D</span>; }\n"
        "function reExportedUtil() { return 2; }\n"
        "export { reExportedUtil };\n"
        "export default internalDefaultComp;\n",
    )

    _, _, _, _, _, res = _index_and_analyze(tmp_path, proj, "s8")
    flagged = {u.name for u in res.unused_symbols}
    for protected in ("start_server", "exported_contract_fn", "ping_route", "db_session", "PublicBanner", "internalDefaultComp", "reExportedUtil"):
        assert protected not in flagged, f"{protected} should have been excluded from unused symbols!"


# ---------------------------------------------------------------------------
# Scenario 9: Dynamic references / reflection kept strictly as `unknown`
# ---------------------------------------------------------------------------


def test_phase2_dynamic_dispatch_reflection_kept_as_unknown(tmp_path: Path) -> None:
    proj = tmp_path / "dynamic_syms"
    _w(
        proj / "plugins" / "loader.py",
        "def plugin_alpha():\n"
        "    return 'alpha'\n\n"
        "def run_plugin(name):\n"
        '    fn = globals().get(f"plugin_{name}")\n'
        "    return fn() if fn else None\n",
    )
    _w(
        proj / "frontend" / "actions.js",
        "function dynamicCommandHandler() { return true; }\n"
        "export function dispatch(cmd) {\n"
        "  return window[cmd]();\n"
        "}\n",
    )

    _, _, _, _, _, res = _index_and_analyze(tmp_path, proj, "s9")
    by_name = {u.name: u for u in res.unused_symbols}
    assert "plugin_alpha" in by_name
    assert by_name["plugin_alpha"].status == "unknown"
    assert "dynamicCommandHandler" in by_name
    assert by_name["dynamicCommandHandler"].status == "unknown"
    assert all(u.status != "verified_unused" for u in res.unused_symbols if u.name in ("plugin_alpha", "dynamicCommandHandler"))
    assert any(f.finding_id == "unused_symbols_dynamic_001" and f.epistemic_status == "unresolved_dynamic" for f in res.findings)


# ---------------------------------------------------------------------------
# Scenario 10: Cross-layer dependency violations & infrastructure leaks
# ---------------------------------------------------------------------------


def test_phase2_architecture_layer_violations_detected(tmp_path: Path) -> None:
    proj = tmp_path / "layer_viols"
    _w(
        proj / "backend" / "db_models.py",
        "from sqlalchemy import Column, Integer\n"
        "from sqlalchemy.orm import declarative_base\n"
        "Base = declarative_base()\n"
        "class OrderRow(Base):\n"
        '    __tablename__ = "orders"\n'
        "    id = Column(Integer, primary_key=True)\n",
    )
    _w(
        proj / "frontend" / "AdminPage.tsx",
        'import { OrderRow } from "../backend/db_models";\n'
        "export function AdminPage() { return <div>{String(OrderRow)}</div>; }\n",
    )
    _w(
        proj / "backend" / "order_service.ts",
        'import { AdminPage } from "../frontend/AdminPage";\n'
        "export function processOrder() {\n"
        "  return AdminPage;\n"
        "}\n",
    )
    _w(
        proj / "backend" / "worker.py",
        "from tests import test_helper\n"
        "def work():\n"
        "    return test_helper.make_stub()\n",
    )
    _w(proj / "tests" / "test_helper.py", "def make_stub():\n    return {}\n")

    _, _, _, _, _, res = _index_and_analyze(tmp_path, proj, "s10")
    v_types = {(v.violation_type, v.source_file, v.target_file): v for v in res.architecture_analysis.violations}

    # presentation -> persistence
    assert ("layer_violation", "frontend/AdminPage.tsx", "backend/db_models.py") in v_types
    # service_domain -> presentation
    assert ("layer_violation", "backend/order_service.ts", "frontend/AdminPage.tsx") in v_types
    # runtime -> tests leak
    assert ("infrastructure_leak", "backend/worker.py", "tests/test_helper.py") in v_types

    v_pres = v_types[("layer_violation", "frontend/AdminPage.tsx", "backend/db_models.py")]
    assert v_pres.source_evidence is not None and v_pres.source_evidence.line_start >= 1
    assert v_pres.target_evidence is not None
    assert v_pres.severity == "high"
    assert 0.5 <= v_pres.confidence <= 1.0


# ---------------------------------------------------------------------------
# Scenario 11: Logical component cycles & circular file dependencies
# ---------------------------------------------------------------------------


def test_phase2_component_cycle_and_file_cycle_detection(tmp_path: Path) -> None:
    proj = tmp_path / "comp_cycle"
    # Feature cycle Orders <-> Billing WITHOUT direct two-file cycle between same two files
    _w(
        proj / "orders" / "service.py",
        "# Orders service header\n\n"
        "from billing import tax\n"
        "def total_with_tax(amt):\n"
        "    return amt + tax.compute_tax(amt)\n",
    )
    _w(proj / "orders" / "models.py", "class OrderEntity:\n    pass\n")
    _w(
        proj / "billing" / "tax.py",
        "def compute_tax(amt):\n"
        "    return amt * 0.1\n",
    )
    _w(
        proj / "billing" / "invoice.py",
        "from orders import models\n"
        "def make_invoice():\n"
        "    return models.OrderEntity()\n",
    )
    # Direct file import cycle with import on line 3 (tests real import line citation!)
    _w(proj / "shared" / "cycle_a.py", "# line 1\n# line 2\nfrom shared import cycle_b\ndef fa():\n    return cycle_b.fb()\n")
    _w(proj / "shared" / "cycle_b.py", "# line 1\nfrom shared import cycle_a\ndef fb():\n    return cycle_a.fa()\n")

    _, _, _, _, _, res = _index_and_analyze(tmp_path, proj, "s11")
    comp_viols = [v for v in res.architecture_analysis.violations if v.violation_type == "component_cycle"]
    assert comp_viols, f"Expected component_cycle violation, got {res.architecture_analysis.violations}"
    assert res.architecture_analysis.component_cycles

    dep_cycle_findings = [f for f in res.findings if f.finding_id.startswith("dep_cycles")]
    assert dep_cycle_findings
    assert any(ev.line_start in (2, 3) for ev in dep_cycle_findings[0].evidence)


# ---------------------------------------------------------------------------
# Scenario 12: Ambiguous bridge membership, uncertain files & anti-keyword guard
# ---------------------------------------------------------------------------


def test_phase2_ambiguous_multi_feature_non_forced_and_anti_keyword_guard(tmp_path: Path) -> None:
    proj = tmp_path / "ambiguous_guard"
    _w(proj / "orders" / "order_routes.py", "from core import shared_mapper\ndef create_order():\n    return shared_mapper.to_dict({})\n")
    _w(proj / "orders" / "order_repo.py", "from orders import order_routes\n")
    _w(proj / "billing" / "billing_routes.py", "from core import shared_mapper\ndef create_bill():\n    return shared_mapper.to_dict({})\n")
    _w(proj / "billing" / "billing_repo.py", "from billing import billing_routes\n")
    _w(proj / "core" / "shared_mapper.py", "def to_dict(obj):\n    return dict(obj)\n")

    # Completely unlinked comment-only Python stub stays uncertain, never forced
    _w(proj / "mystery_blob.py", "# standalone scratch note\n")

    # Two unlinked files with generic shared filenames/stems (should NOT force a fake feature)
    _w(proj / "alpha" / "manager.py", "def handle_alpha():\n    return 'a'\n")
    _w(proj / "beta" / "manager.py", "def handle_beta():\n    return 'b'\n")

    _, _, _, _, _, res = _index_and_analyze(tmp_path, proj, "s12")
    assert "mystery_blob.py" in res.uncertain_files
    for fg in res.feature_groups:
        assert "mystery_blob.py" not in fg.files
        assert not ({"alpha/manager.py", "beta/manager.py"}.issubset(set(fg.files)))

    # Shared bridge imported equally by two features gets flagged in ambiguous_files on >=1 feature
    all_ambig = {fp for fg in res.feature_groups for fp in fg.ambiguous_files}
    assert "core/shared_mapper.py" in all_ambig


# ---------------------------------------------------------------------------
# Scenario 13: Real line citations, epistemic tags, Strategist + UI API serving
# ---------------------------------------------------------------------------


def test_phase2_evidence_epistemic_transparency_and_strategist_api(tmp_path: Path) -> None:
    proj = tmp_path / "evidence_ui"
    _w(proj / "pyproject.toml", '[project]\nname = "ev"\ndependencies = ["fastapi"]\n')
    _w(
        proj / "backend" / "orders.py",
        "from fastapi import FastAPI\n"
        "from backend import order_repo\n"
        "app = FastAPI()\n"
        '@app.get("/api/orders")\n'
        "def get_orders():\n"
        "    return order_repo.fetch()\n\n"
        "def unused_ev_fn():\n"
        "    return 1\n",
    )
    _w(proj / "backend" / "order_repo.py", "def fetch():\n    return []\n")
    _w(proj / "frontend" / "OrdersView.tsx", 'import { fetch } from "../backend/order_repo";\nexport function OrdersView() { return <div>{String(fetch)}</div>; }\n')

    settings, store, router, pipeline, analyzer, _, strategist = _make_stack(tmp_path / "s13.db")
    ws = store.register_workspace(proj, name="s13")
    ws_id = ws["workspace_id"]
    pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)

    res = analyzer.analyze(ws_id, use_llm=False)
    for fn in res.findings:
        assert fn.detection_method
        assert fn.epistemic_status in ("verified", "inferred", "heuristic", "unresolved_dynamic")
        for ev in fn.evidence:
            target = proj / ev.file_path
            if target.is_file():
                line_count = max(1, len(target.read_text(encoding="utf-8", errors="replace").splitlines()))
                assert 1 <= ev.line_start <= line_count, f"Fabricated line {ev.line_start} > {line_count} in {ev.file_path}"

    # Strategist deterministic organization mode
    report = strategist.ask(ws_id, "Inspect workspace organization, architecture, and unused code.")
    assert report.intent == "organization"
    assert report.verified_facts or report.inferred_conclusions

    # Live HTTP API + Web UI serving (POST .../organization/analyze + GET .../organization)
    app = create_app(settings)
    client = TestClient(app)
    r_post = client.post(f"/api/workspaces/{ws_id}/organization/analyze", json={"use_llm": False})
    assert r_post.status_code == 200
    r_assess = client.get(f"/api/workspaces/{ws_id}/organization")
    assert r_assess.status_code == 200
    payload = r_assess.json()["assessment"]
    for key in ("feature_groups", "framework_insights", "unused_symbols", "architecture_analysis", "evidence_summary"):
        assert key in payload
        assert key in r_post.json()

    r_ui = client.get("/static/features/organization.js")
    assert r_ui.status_code == 200
    assert "Architectural Boundaries" in r_ui.text
    assert "Unused Symbol Candidates" in r_ui.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/shared/dom.js").status_code == 200


# ---------------------------------------------------------------------------
# Scenario 14: Safe Phase 1 + Phase 2 end-to-end execution + rollback
# ---------------------------------------------------------------------------


def test_phase2_regression_and_phase1_plan_execution_with_safety(tmp_path: Path) -> None:
    proj = tmp_path / "safe_e2e"
    _w(proj / "README.md", "# Demo\n")
    _w(proj / "pyproject.toml", '[project]\nname = "demo"\ndependencies = ["fastapi"]\n')
    _w(
        proj / "server.py",
        "from fastapi import FastAPI\n"
        "import math_utils\n"
        "app = FastAPI()\n"
        '@app.get("/ping")\n'
        "def ping():\n"
        "    return {'v': math_utils.add_one(1)}\n\n"
        "def unused_temp_fn():\n"
        "    return 0\n",
    )
    _w(proj / "math_utils.py", "def add_one(x):\n    return x + 1\n")
    _w(proj / "notes.md", "# Stray doc\n")
    _w(proj / "index.html", "<html><body>Hi</body></html>\n")
    _w(proj / "client.js", 'fetch("/ping");\n')
    _w(proj / "test_ping.py", "import server\ndef test_p():\n    assert callable(server.ping)\n")

    ws_id, _, _, service, _, res = _index_and_analyze(tmp_path, proj, "s14")
    assert res.unused_symbols and any(u.name == "unused_temp_fn" for u in res.unused_symbols)
    assert res.evidence_summary["verified_unused_symbols"] >= 1

    # Approve misplaced file moves ONLY; Phase 2 must NEVER alter or delete symbol code inside files
    props = {p.source_path: p for p in res.proposals}
    updates = [
        {"move_id": p.move_id, "decision": "accepted"}
        for p in props.values()
        if p.action == "move"
    ]
    updated = service.update_proposal_decisions(ws_id, res.assessment_id, updates)
    plan = service.create_execution_plan(ws_id, updated.assessment_id, include_ref_updates=True)
    assert plan.preflight_passed is True

    rep = service.execute_plan(ws_id, plan.plan_id, approved=True, run_tests=True)
    assert rep.status == "completed"
    server_dest = next((m["to"] for m in rep.files_moved if m["from"] == "server.py"), "server.py")
    # Unused symbol stays untouched inside moved file (never auto-deleted!)
    assert "def unused_temp_fn():" in (proj / server_dest).read_text(encoding="utf-8")

    # Full rollback cleanly restores original tree
    rb = service.rollback_journal(ws_id, rep.journal_id)
    assert rb.status == "rolled_back"
    assert (proj / "server.py").is_file()
    assert (proj / "notes.md").is_file()


# ---------------------------------------------------------------------------
# Stage 6 Remediation Regression Tests (Items 1-12)
# ---------------------------------------------------------------------------


def test_remediation_flat_chronon_healthcare_feature_standalone_artifacts_and_proposals(tmp_path: Path) -> None:
    proj = tmp_path / "flat_chronon"
    _w(
        proj / "chronon.html",
        "<!doctype html>\n<html>\n<body>\n"
        '<input id="q" /><button id="askBtn">Ask</button><div id="out"></div>\n'
        "<script>\n"
        "function renderChrononResult(data) { return data; }\n"
        "function showChrononState(msg) { return msg; }\n"
        'async function askFast() { await fetch("/api/healthcare/fast", { method: "POST" }); }\n'
        'async function askDeep() { await fetch("/api/healthcare/deep", { method: "POST" }); }\n'
        "</script>\n</body>\n</html>\n",
    )
    _w(
        proj / "main.py",
        "from flask import Flask, jsonify\n"
        "import llm\n"
        "import prime_engine\n"
        "import database\n"
        "app = Flask(__name__)\n\n"
        '@app.route("/api/healthcare/fast", methods=["POST"])\n'
        "def healthcare_fast():\n"
        '    s = llm.extract_symptoms_fast("fever")\n'
        "    return jsonify(database.lookup_problem(s))\n\n"
        '@app.route("/api/healthcare/deep", methods=["POST"])\n'
        "def healthcare_deep():\n"
        '    s = llm.extract_symptoms_deep("fever")\n'
        "    return jsonify(prime_engine.decompose(s))\n\n"
        'if __name__ == "__main__":\n'
        "    database.init_db()\n"
        "    app.run()\n",
    )
    _w(
        proj / "llm.py",
        "def extract_symptoms_fast(text: str) -> str:\n    return text.strip().lower()\n\n"
        "def extract_symptoms_deep(text: str) -> str:\n    return text.strip().upper()\n",
    )
    _w(
        proj / "prime_engine.py",
        "def decompose(symptom: str) -> list[int]:\n    return [len(symptom) + 1]\n\n"
        "def score_prime(val: int) -> int:\n    return val * 2\n",
    )
    _w(
        proj / "database.py",
        "import sqlite3\n"
        "import prime_engine\n\n"
        "def init_db():\n"
        '    conn = sqlite3.connect("chronon.db")\n'
        '    conn.execute("CREATE TABLE IF NOT EXISTS healthcare_cases (id INTEGER PRIMARY KEY, name TEXT)")\n'
        "    return conn\n\n"
        "def lookup_problem(symptom: str) -> dict:\n"
        '    conn = sqlite3.connect("chronon.db")\n'
        '    cur = conn.execute("SELECT id, name FROM healthcare_cases")\n'
        '    return {"rows": cur.fetchall(), "score": prime_engine.score_prime(len(symptom))}\n',
    )
    _w(
        proj / "Main.c",
        "#include <stdio.h>\n"
        "int main(void) {\n"
        '    printf("Banker Algorithm\\n");\n'
        "    return 0;\n"
        "}\n",
    )
    _wb(proj / "Main.exe", b"MZ\x90\x00\x03\x00\x00\x00")
    _w(
        proj / "TaskStructures.java",
        "import java.util.*;\n"
        "public class TaskStructures {\n"
        "    public static void main(String[] args) {\n"
        "        List<String> items = new ArrayList<>();\n"
        "    }\n"
        "}\n",
    )
    _wb(proj / "TaskStructures.class", b"\xca\xfe\xba\xbe\x00\x00\x00\x41")
    _w(proj / ".gitignore", "*.pyc\n__pycache__/\n")

    before_disk = _snapshot_disk_state(proj)
    _, _, _, _, _, res = _index_and_analyze(tmp_path, proj, "flat_chronon")
    after_disk = _snapshot_disk_state(proj)

    # Read-only guarantee
    assert before_disk == after_disk
    assert res.read_only_verified is True
    assert res.executed is False

    # Item 1: 5-file Healthcare logical feature, excluding C/Java/binaries
    hc_feats = [fg for fg in res.feature_groups if "healthcare" in fg.name.lower()]
    assert hc_feats, f"Expected Healthcare feature, got {[fg.name for fg in res.feature_groups]}"
    hc = hc_feats[0]
    assert set(hc.files) == {"chronon.html", "main.py", "llm.py", "prime_engine.py", "database.py"}
    assert hc.confidence >= 0.85
    assert hc.epistemic_status == "verified"

    # Item 2 & 7: Technical role separation (persistence, backend API, standalone C, standalone Java)
    by_role = {g.role: set(g.files) for g in res.logical_groups}
    assert "database.py" in by_role.get("database", set())
    assert "main.py" in by_role.get("backend_api", set())
    assert "Main.c" in by_role.get("standalone_c", set())
    assert "TaskStructures.java" in by_role.get("standalone_java", set())
    assert "Main.c" not in by_role.get("domain_logic", set())
    assert "TaskStructures.java" not in by_role.get("domain_logic", set())

    # Item 5: Compiled artifacts & standalone entry programs excluded from unused_candidates
    for excluded in ("Main.exe", "TaskStructures.class", "Main.c", "TaskStructures.java"):
        assert excluded not in res.unused_candidates

    # Item 6: Inferred source-to-artifact association finding (epistemic_status='inferred')
    art_findings = [f for f in res.findings if f.finding_id.startswith("inferred_artifacts")]
    assert art_findings, f"Expected inferred_artifacts finding in {[f.finding_id for f in res.findings]}"
    assert art_findings[0].epistemic_status == "inferred"
    assert {"Main.c", "Main.exe", "TaskStructures.java", "TaskStructures.class"}.issubset(
        set(art_findings[0].affected_files)
    )

    # Item 9: Multi-project flat-root detection
    multi_findings = [f for f in res.findings if f.finding_id.startswith("struct_multiproject")]
    assert multi_findings, f"Expected struct_multiproject finding in {[f.finding_id for f in res.findings]}"

    # Item 8: Safe movement proposals never route standalone C/Java/artifacts to backend/ or split pairs
    props = {p.source_path: p for p in res.proposals}
    for standalone_path in ("Main.c", "Main.exe", "TaskStructures.java", "TaskStructures.class"):
        prop = props[standalone_path]
        dest = prop.effective_destination()
        assert not dest.startswith("backend/"), f"Unexpected backend move for {standalone_path}: {dest}"
        assert prop.action in ("review", "keep")
    assert Path(props["Main.c"].effective_destination()).parent == Path(props["Main.exe"].effective_destination()).parent
    assert (
        Path(props["TaskStructures.java"].effective_destination()).parent
        == Path(props["TaskStructures.class"].effective_destination()).parent
    )


def test_remediation_shared_hub_preserves_distinct_orders_and_users_features(tmp_path: Path) -> None:
    proj = tmp_path / "shared_app_hub"
    _w(proj / "pyproject.toml", '[project]\nname = "multi-feat"\ndependencies = ["flask"]\n')
    _w(
        proj / "app.py",
        "from flask import Flask\n"
        "import orders_routes\n"
        "import users_routes\n"
        "app = Flask(__name__)\n"
        '@app.get("/health")\n'
        "def health():\n"
        '    return {"ok": True, "o": orders_routes.ping(), "u": users_routes.ping()}\n',
    )
    _w(
        proj / "orders_routes.py",
        "import orders_service\n"
        "def ping():\n    return orders_service.list_orders()\n",
    )
    _w(
        proj / "orders_service.py",
        "import orders_repo\n"
        "def list_orders():\n    return orders_repo.fetch_orders()\n",
    )
    _w(proj / "orders_repo.py", "def fetch_orders():\n    return []\n")
    _w(proj / "test_orders.py", "import orders_service\ndef test_o():\n    assert orders_service.list_orders() == []\n")

    _w(
        proj / "users_routes.py",
        "import users_service\n"
        "def ping():\n    return users_service.list_users()\n",
    )
    _w(
        proj / "users_service.py",
        "import users_repo\n"
        "def list_users():\n    return users_repo.fetch_users()\n",
    )
    _w(proj / "users_repo.py", "def fetch_users():\n    return []\n")
    _w(proj / "test_users.py", "import users_service\ndef test_u():\n    assert users_service.list_users() == []\n")

    _, _, _, _, _, res = _index_and_analyze(tmp_path, proj, "shared_hub_test")
    by_name = {fg.name.lower(): set(fg.files) for fg in res.feature_groups}
    order_k = next((k for k in by_name if "order" in k), None)
    user_k = next((k for k in by_name if "user" in k), None)
    assert order_k and user_k and order_k != user_k, f"Expected separate Orders and Users features, got {list(by_name.keys())}"
    assert {"orders_routes.py", "orders_service.py", "orders_repo.py"}.issubset(by_name[order_k])
    assert {"users_routes.py", "users_service.py", "users_repo.py"}.issubset(by_name[user_k])
    assert not (by_name[order_k] & {"users_routes.py", "users_service.py", "users_repo.py"})
    assert not (by_name[user_k] & {"orders_routes.py", "orders_service.py", "orders_repo.py"})


def test_remediation_c_java_entrypoints_and_connected_multilang_backend(tmp_path: Path) -> None:
    proj = tmp_path / "entry_multilang"
    _w(
        proj / "c_variants.c",
        "int helper_c(int x) { return x + 1; }\n"
        "int main(void) { return helper_c(1); }\n"
        "int wmain(int argc, wchar_t *argv[]) { return argc; }\n"
        "int __stdcall WinMain(void *h, void *p, char *cmd, int show) { return show; }\n",
    )
    _w(
        proj / "JavaVariants.java",
        "public class JavaVariants {\n"
        "    public static void main(String[] args) {}\n"
        "    public void main(String[] args, int overload) {}\n"
        "}\n"
        "class AltOne { public static void main(String args[]) {} }\n"
        "class AltTwo { public static void main(String... args) {} }\n"
        "class AltThree { public static void main(java.lang.String[] argv) {} }\n",
    )
    _w(
        proj / "UserController.java",
        "public class UserController {\n"
        '    @GetMapping("/api/users")\n'
        "    public String listUsers() { return \"ok\"; }\n"
        "}\n",
    )

    scanned, _ = WorkspaceScanner(PrivacyBoundaryConfig()).scan(proj)
    extractor = TreeSitterCodeExtractor()
    by_rel = {sf.rel_path: sf for sf in scanned}

    c_res = extractor.extract(by_rel["c_variants.c"])
    c_entries = {s.name: s.kind for s in c_res.symbols}
    assert c_entries.get("main") == "entry_point"
    assert c_entries.get("wmain") == "entry_point"
    assert c_entries.get("WinMain") == "entry_point"
    assert c_entries.get("helper_c") == "function"

    j_res = extractor.extract(by_rel["JavaVariants.java"])
    j_entry_syms = [s for s in j_res.symbols if s.name == "main"]
    assert sum(1 for s in j_entry_syms if s.kind == "entry_point") == 4
    assert sum(1 for s in j_entry_syms if s.kind == "method") == 1

    # Connected multi-language Spring backend stays classified as backend_api, not standalone_java
    _, _, _, _, _, res = _index_and_analyze(tmp_path, proj, "multilang_conn")
    by_role = {g.role: set(g.files) for g in res.logical_groups}
    assert "UserController.java" in by_role.get("backend_api", set())
    assert "UserController.java" not in by_role.get("standalone_java", set())


def test_remediation_compiled_artifacts_all_extensions_paired_moves_and_phase1_safety(tmp_path: Path) -> None:
    proj = tmp_path / "artifacts_and_safety"
    _w(proj / "app.py", "import helper\ndef run():\n    return helper.calc()\n")
    _w(proj / "helper.py", "def calc():\n    return 7\n")
    _w(proj / "Tool.c", "int main(void) { return 0; }\n")

    artifact_exts = [".exe", ".class", ".o", ".obj", ".pyc", ".dll", ".so", ".dylib"]
    for i, ext in enumerate(artifact_exts):
        stem = "Tool" if ext == ".o" else f"bin_{i}"
        _wb(proj / f"{stem}{ext}", b"\x7fELF\x00\x01\x02\x03")

    scanned, _ = WorkspaceScanner(PrivacyBoundaryConfig()).scan(proj)
    scanned_by_rel = {sf.rel_path: sf for sf in scanned}
    for i, ext in enumerate(artifact_exts):
        stem = "Tool" if ext == ".o" else f"bin_{i}"
        sf = scanned_by_rel[f"{stem}{ext}"]
        assert sf.file_kind == "compiled_artifact", f"Wrong file_kind for {sf.rel_path}: {sf.file_kind}"
        assert sf.status == "unsupported"

    ws_id, _, _, service, _, res = _index_and_analyze(tmp_path, proj, "artifacts_safety")
    for sf in scanned:
        if sf.file_kind == "compiled_artifact":
            assert sf.rel_path not in res.unused_candidates

    props = {p.source_path: p for p in res.proposals}
    assert Path(props["Tool.c"].effective_destination()).parent == Path(props["Tool.o"].effective_destination()).parent

    # Phase 1 strict approval gate preserved: unapproved execution must fail cleanly
    accepted = [{"move_id": p.move_id, "decision": "accepted"} for p in res.proposals if p.action == "move"]
    updated = service.update_proposal_decisions(ws_id, res.assessment_id, accepted) if accepted else res
    plan = service.create_execution_plan(ws_id, updated.assessment_id, include_ref_updates=True)
    if plan.items and plan.preflight_passed:
        try:
            service.execute_plan(ws_id, plan.plan_id, approved=False)
            raise AssertionError("Unapproved plan execution should be rejected")
        except PermissionError:
            pass
        rep = service.execute_plan(ws_id, plan.plan_id, approved=True, run_tests=False)
        assert rep.status == "completed"
        assert rep.verification is not None and rep.verification.passed is True
        rb = service.rollback_journal(ws_id, rep.journal_id)
        assert rb.status == "rolled_back"
        assert (proj / "helper.py").is_file()
        assert (proj / "Tool.c").is_file() and (proj / "Tool.o").is_file()


def test_remediation_dom_el_and_all_seven_organization_ui_call_sites(tmp_path: Path) -> None:
    node_bin = shutil.which("node")
    assert node_bin, "Node.js binary is required to verify DOM rendering"

    # Build real backend organization assessment, plan, and journal payloads so every UI field matches production schema
    proj = tmp_path / "ui_payload_proj"
    _w(
        proj / "chronon.html",
        '<!doctype html><html><body><script>async function f(){ await fetch("/api/healthcare/fast"); }</script></body></html>\n',
    )
    _w(
        proj / "main.py",
        "from flask import Flask\nimport database\nimport engine\napp = Flask(__name__)\n"
        '@app.route("/api/healthcare/fast")\ndef fast(): return database.q(engine.calc())\n',
    )
    _w(proj / "engine.py", "def calc(): return 1\ndef unused_dead_fn(): return 2\n")
    _w(
        proj / "database.py",
        'import sqlite3\ndef q(x): return sqlite3.connect("x.db").execute("SELECT 1").fetchall()\n',
    )
    _w(proj / "Main.c", "int main(void) { return 0; }\n")
    _wb(proj / "Main.exe", b"MZ\x90\x00")
    _w(proj / "README.md", "# Project\n")

    ws_id, _, _, service, _, assess = _index_and_analyze(tmp_path, proj, "ui_dom_ws")
    accepted = [{"move_id": p.move_id, "decision": "accepted"} for p in assess.proposals if p.action == "move"]
    updated = service.update_proposal_decisions(ws_id, assess.assessment_id, accepted) if accepted else assess
    plan = service.create_execution_plan(ws_id, updated.assessment_id, include_ref_updates=True)
    rep = service.execute_plan(ws_id, plan.plan_id, approved=True, run_tests=False) if (plan.items and plan.preflight_passed) else None
    journals = []
    if rep is not None:
        jnl = service.store.get_organization_journal(rep.journal_id)
        journals.append({"journal": jnl or {"journal_id": rep.journal_id, "status": rep.status, "operations": []}, "report": rep.model_dump()})

    payload_path = tmp_path / "org_ui_payload.json"
    payload_path.write_text(
        json.dumps(
            {
                "assessment": updated.model_dump(),
                "plan": plan.model_dump(),
                "journals": journals,
                "interrupted_journals": [],
            }
        ),
        encoding="utf-8",
    )

    repo_root = Path(__file__).resolve().parents[1]
    script = tmp_path / "verify_org_dom.mjs"
    script.write_text(
        """
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';

class MockNode {
  constructor(nodeType, tagName = '') {
    this.nodeType = nodeType;
    this.tagName = tagName;
    this.children = [];
    this.className = '';
    this.attributes = {};
    this._textContent = '';
    this.listeners = {};
    this.style = { setProperty() {} };
    this.dataset = {};
  }
  append(...items) {
    for (const item of items) {
      if (item === null || item === undefined) continue;
      if (typeof item === 'object' && typeof item.nodeType === 'number') {
        this.children.push(item);
      } else {
        this.children.push(new MockTextNode(String(item)));
      }
    }
  }
  appendChild(child) { this.append(child); return child; }
  replaceChildren(...items) { this.children = []; this.append(...items); }
  addEventListener(type, fn) { this.listeners[type] = fn; }
  setAttribute(k, v) { this.attributes[k] = String(v); }
  get textContent() {
    if (this.children.length) return this.children.map((c) => c.textContent).join('');
    return this._textContent;
  }
  set textContent(v) {
    this.children = [];
    this._textContent = v == null ? '' : String(v);
  }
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

const { el, statusBadge } = await import(pathToFileURL(process.env.DOM_JS).href);
const { renderOrganizationPanel } = await import(pathToFileURL(process.env.ORG_JS).href);

// Direct el() variadic Node/text/number/null checks
const b1 = el('span', 'badge badge-verified', 'ONE');
const b2 = el('span', 'badge badge-inferred', 'TWO');
const box = el('div', 'wrap', b1, b2, ' ok ', 7, null, undefined);
assert.equal(box.children.length, 4);
assert.equal(box.children[0].tagName, 'SPAN');
assert.equal(box.children[1].tagName, 'SPAN');
assert.equal(box.textContent, 'ONETWO ok 7');

const data = JSON.parse(fs.readFileSync(process.env.PAYLOAD_JSON, 'utf-8'));

const noopProxy = (onSelectView = () => {}) => new Proxy({}, {
  get: (_target, prop) => (prop === 'onSelectView' ? onSelectView : () => {}),
});

// Collect every clickable tab view ID emitted by the sub-nav in overview
const discoveredViews = [];
const firstContainer = new MockNode(1, 'DIV');
renderOrganizationPanel(firstContainer, {
  workspaceId: 'ui_dom_ws',
  data,
  activeView: 'overview',
  findingFilter: 'all',
  includeRefUpdates: true,
  runTestsAfter: false,
  draftDecisions: {},
}, noopProxy((v) => discoveredViews.push(v)));

function walk(node, out = []) {
  out.push(node);
  for (const ch of node.children || []) walk(ch, out);
  return out;
}
for (const n of walk(firstContainer)) {
  if (n.tagName === 'BUTTON' && typeof n.listeners.click === 'function') {
    n.listeners.click();
  }
}
const allViews = Array.from(new Set(['overview', ...discoveredViews]));
assert.equal(allViews.length, 10, `Expected 10 org views, got ${JSON.stringify(allViews)}`);

const handlers = noopProxy();

let checkedBadgesInDiv = 0;
let checkedTdBadges = 0;
for (const activeView of allViews) {
  const container = new MockNode(1, 'DIV');
  renderOrganizationPanel(container, {
    workspaceId: 'ui_dom_ws',
    data,
    activeView,
    findingFilter: 'all',
    includeRefUpdates: true,
    runTestsAfter: false,
    draftDecisions: {},
  }, handlers);
  const txt = container.textContent;
  assert.ok(!txt.includes('[object'), `Found [object in view ${activeView}: ${txt.slice(0, 400)}`);
  assert.ok(!txt.includes('Target hint: undefined'), `Found undefined target hint in view ${activeView}`);
  assert.ok(txt.length > 20, `Empty view ${activeView}`);
  for (const n of walk(container)) {
    if (n.tagName === 'DIV' && (n.className || '').includes('swi-hero-badges') && n.children.filter((c) => c.tagName === 'SPAN').length >= 2) {
      checkedBadgesInDiv += 1;
    }
    if (n.tagName === 'TD' && n.children.some((c) => c.tagName === 'SPAN' && (c.className || '').includes('badge'))) {
      checkedTdBadges += 1;
    }
  }
}
assert.ok(checkedBadgesInDiv >= 1, 'Expected real multi-badge div containers across groups/moves views');
assert.ok(checkedTdBadges >= 3, `Expected badge spans inside table cells across views, saw ${checkedTdBadges}`);
console.log('UI_REMEDIATION_VERIFIED_OK');
""".lstrip(),
        encoding="utf-8",
    )

    env = dict(**__import__("os").environ)
    env["DOM_JS"] = str(repo_root / "swi" / "web" / "shared" / "dom.js")
    env["ORG_JS"] = str(repo_root / "swi" / "web" / "features" / "organization.js")
    env["PAYLOAD_JSON"] = str(payload_path)
    proc = subprocess.run(
        [node_bin, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=30,
    )
    assert proc.returncode == 0, f"Node UI check failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "UI_REMEDIATION_VERIFIED_OK" in proc.stdout
    sys.stdout.flush()
