"""Tests for ProviderRouter privacy boundaries, error handling, additional languages, and file deletion diffs."""

from __future__ import annotations

from pathlib import Path

from swi.analysis.pipeline import WorkspacePipeline
from swi.config import RuntimeKeyStore, SWISettings
from swi.connector.scanner import WorkspaceScanner
from swi.extractors.frameworks import detect_frameworks_and_tech
from swi.extractors.registry import create_default_registry
from swi.knowledge.store import KnowledgeStore
from swi.providers.base import LLMProvider, LLMRequest, LLMResponse, ProviderError
from swi.providers.router import ProviderRouter
from swi.strategist.engine import StrategistEngine


class CapturingProvider(LLMProvider):
    name = "openai"

    def __init__(self, should_fail: bool = False) -> None:
        self.should_fail = should_fail
        self.seen_requests: list[LLMRequest] = []

    def complete(self, request: LLMRequest, api_key: str | None) -> LLMResponse:
        self.seen_requests.append(request)
        if self.should_fail:
            raise ProviderError("Simulated upstream outage")
        return LLMResponse(
            text="Synthesized grounded answer.",
            provider=self.name,
            model=request.model,
            prompt_tokens=50,
            completion_tokens=20,
            latency_ms=10,
        )


def test_provider_privacy_cap_blocking_and_graceful_fallback(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "app.py").write_text(
        "def process_order(order_id: int) -> dict:\n    return {'id': order_id}\n" + ("# padding comment\n" * 180),
        encoding="utf-8",
    )

    settings = SWISettings(db_path=tmp_path / "swi.db")
    settings.privacy.max_llm_context_chars = 1200
    settings.providers.default_provider = "openai"
    key_store = RuntimeKeyStore()
    key_store.set_key("openai", "sk-test-123456")

    store = KnowledgeStore(settings.resolved_db_path())
    router = ProviderRouter(settings.providers, settings.privacy, key_store, store)
    cap_prov = CapturingProvider(should_fail=False)
    router.register_provider("openai", cap_prov)

    pipeline = WorkspacePipeline(settings, store, router)
    strategist = StrategistEngine(settings, store, router)
    ws = store.register_workspace(proj)
    pipeline.analyze_workspace(ws["workspace_id"], run_semantic_enrichment=False)

    # Context minimization cap enforced
    ans = strategist.ask(ws["workspace_id"], "What does process_order do?")
    assert ans.provider_used == "openai"
    assert len(cap_prov.seen_requests) == 1
    assert len(cap_prov.seen_requests[0].user_prompt) <= 1300

    # Disabling external transmission blocks OpenAI cleanly
    settings.privacy.allow_external_llm_transmission = False
    avail, reason = router.is_available("qa_synthesis")
    assert avail is False
    assert "privacy" in reason.lower()

    # Re-enable and simulate provider failure -> Strategist falls back gracefully instead of crashing
    settings.privacy.allow_external_llm_transmission = True
    failing_prov = CapturingProvider(should_fail=True)
    router.register_provider("openai", failing_prov)
    ans_fb = strategist.ask(ws["workspace_id"], "What does process_order do?")
    assert ans_fb.provider_used == "deterministic"
    assert any("failed" in u.lower() for u in ans_fb.unknowns)
    assert any("process_order" in f["statement"] for f in ans_fb.verified_facts)


def test_flask_express_c_toml_yaml_and_deletion_diff(tmp_path: Path) -> None:
    proj = tmp_path / "polyglot"
    proj.mkdir()
    (proj / "pyproject.toml").write_text(
        '[project]\nname = "polyglot"\ndependencies = ["flask>=3.0", "psycopg2-binary>=2.9"]\n',
        encoding="utf-8",
    )
    (proj / "package.json").write_text(
        '{"name": "node-svc", "dependencies": {"express": "^4.19.0", "mysql2": "^3.9.0"}}',
        encoding="utf-8",
    )
    (proj / "docker-compose.yml").write_text(
        "services:\n  api:\n    build: .\n  db:\n    image: postgres:16\n",
        encoding="utf-8",
    )
    (proj / "flask_app.py").write_text(
        "from flask import Flask\napp = Flask(__name__)\n@app.route('/health', methods=['GET'])\ndef health():\n    return 'ok'\n",
        encoding="utf-8",
    )
    (proj / "broken.py").write_text("def broken_fn(:\n    pass\n", encoding="utf-8")
    (proj / "server.js").write_text(
        "const express = require('express');\nconst app = express();\napp.get('/items', (req, res) => res.json([]));\n",
        encoding="utf-8",
    )
    (proj / "native.c").write_text(
        '#include "native.h"\nint compute_checksum(int x) { return x + 1; }\n',
        encoding="utf-8",
    )

    scanner = WorkspaceScanner(SWISettings().privacy)
    scanned, _ = scanner.scan(proj)
    reg = create_default_registry()
    exts = [reg.extract(sf) for sf in scanned if sf.status == "supported"]
    ext_map = {e.file_path: e for e in exts}

    assert ext_map["broken.py"].extraction_method == "fallback_regex"
    assert len(ext_map["broken.py"].warnings) == 1
    assert any(s.kind == "api_route" and "/health" in s.name for s in ext_map["flask_app.py"].symbols)
    assert any(s.kind == "api_route" and "/items" in s.name for s in ext_map["server.js"].symbols)
    assert any(s.kind == "function" and s.name == "compute_checksum" for s in ext_map["native.c"].symbols)
    assert "api" in ext_map["docker-compose.yml"].metadata.get("services", [])

    fws = {fw.name for fw in detect_frameworks_and_tech(scanned, exts)}
    assert {"Flask", "Node.js", "PostgreSQL", "MySQL", "Docker", "REST APIs"}.issubset(fws)

    # Test file deletion snapshot diff
    settings = SWISettings(db_path=tmp_path / "del.db")
    store = KnowledgeStore(settings.resolved_db_path())
    router = ProviderRouter(settings.providers, settings.privacy, RuntimeKeyStore(), store)
    pipe = WorkspacePipeline(settings, store, router)
    ws = store.register_workspace(proj)
    pipe.analyze_workspace(ws["workspace_id"], run_semantic_enrichment=False)

    (proj / "native.c").unlink()
    res2 = pipe.analyze_workspace(ws["workspace_id"], run_semantic_enrichment=False)
    assert "native.c" in res2["diff_report"]["files_deleted"]
    assert any(s["name"] == "compute_checksum" for s in res2["diff_report"]["components_removed"])
