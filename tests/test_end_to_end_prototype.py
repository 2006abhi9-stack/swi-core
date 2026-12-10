"""End-to-end tests covering messy workspaces, logical modules, Strategist Q&A, LLM provider mocking, and Snapshot Diffs."""

from __future__ import annotations

from pathlib import Path

from swi.analysis.pipeline import WorkspacePipeline
from swi.config import RuntimeKeyStore, SWISettings
from swi.knowledge.store import KnowledgeStore
from swi.providers.base import LLMProvider, LLMRequest, LLMResponse
from swi.providers.router import ProviderRouter
from swi.strategist.engine import StrategistEngine


class MockLLMProvider(LLMProvider):
    name = "mock_llm"

    def __init__(self) -> None:
        self.calls: list[LLMRequest] = []

    def complete(self, request: LLMRequest, api_key: str | None) -> LLMResponse:
        self.calls.append(request)
        if request.response_json_schema is not None:
            return LLMResponse(
                text='{"responsibility": "Handles user authentication and session verification.", "assumptions": "Uses token validation.", "inconsistencies": "None"}',
                parsed_json={
                    "responsibility": "Handles user authentication and session verification.",
                    "assumptions": "Uses token validation.",
                    "inconsistencies": "None",
                },
                provider=self.name,
                model=request.model or "mock-1",
                prompt_tokens=120,
                completion_tokens=45,
                latency_ms=12,
            )
        return LLMResponse(
            text="### Verified Authentication Flow\n- **[Verified]** `legacy_scripts/auth_logic.py:L1-L16` defines `verify_credentials`, called by `backend/routes.py`.",
            provider=self.name,
            model=request.model or "mock-1",
            prompt_tokens=200,
            completion_tokens=60,
            latency_ms=15,
        )


def _create_messy_workspace(root: Path) -> None:
    files = {
        ".env": "JWT_SECRET=do_not_read_me\n",
        "requirements.txt": "fastapi==0.115.0\nsqlalchemy==2.0.30\n",
        "package.json": '{"name": "messy-app", "dependencies": {"react": "^18.3.0"}}',
        "db/schema.sql": (
            "CREATE TABLE users (\n"
            "  id INTEGER PRIMARY KEY,\n"
            "  email TEXT NOT NULL\n"
            ");\n"
        ),
        "backend/models.py": (
            "from sqlalchemy import Column, Integer, String\n"
            "class Base:\n    pass\n"
            "class UserAccount(Base):\n"
            '    __tablename__ = "users"\n'
            "    id = Column(Integer, primary_key=True)\n"
            "    email = Column(String)\n"
        ),
        "legacy_scripts/auth_logic.py": (
            "from backend.models import UserAccount\n\n"
            "def verify_credentials(db, email: str) -> bool:\n"
            '    """Verify whether an account exists in users table."""\n'
            "    user = db.query(UserAccount)\n"
            "    return user is not None\n"
        ),
        "backend/routes.py": (
            "from fastapi import APIRouter\n"
            "from legacy_scripts.auth_logic import verify_credentials\n\n"
            'router = APIRouter(prefix="/api/auth")\n\n'
            '@router.post("/login")\n'
            "def login_endpoint(db, email: str):\n"
            "    return {'ok': verify_credentials(db, email)}\n"
        ),
        "ui/LoginPanel.tsx": (
            'import React from "react";\n'
            "export function LoginPanel() {\n"
            '  fetch("/api/auth/login");\n'
            "  return <button>Sign In</button>;\n"
            "}\n"
        ),
        "docs/AUTH_SPEC.md": (
            "# Authentication Specification\n"
            "Login uses `login_endpoint` and `verify_credentials` in `legacy_scripts/auth_logic.py`.\n"
        ),
        "tests/test_auth.py": (
            "from legacy_scripts.auth_logic import verify_credentials\n\n"
            "def test_verify_credentials_works():\n"
            "    assert verify_credentials(None, 'a@b.com') is not None\n"
        ),
    }
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    (root / "misc_binary.bin").write_bytes(b"\x00\x01\x02\x03")


def test_full_prototype_lifecycle_deterministic_and_snapshot_diff(tmp_path: Path) -> None:
    proj = tmp_path / "sample_proj"
    _create_messy_workspace(proj)

    settings = SWISettings(db_path=tmp_path / "swi.db")
    store = KnowledgeStore(settings.resolved_db_path())
    mock_llm = MockLLMProvider()
    settings.providers.default_provider = "mock_llm"  # type: ignore[assignment]
    router = ProviderRouter(settings.providers, settings.privacy, RuntimeKeyStore(), store)
    router.register_provider("mock_llm", mock_llm)

    pipeline = WorkspacePipeline(settings, store, router)
    strategist = StrategistEngine(settings, store, router)

    ws = store.register_workspace(proj, name="MessyApp")
    ws_id = ws["workspace_id"]

    # Step 1-6: Scan, extract, reconstruct logical modules, store persistent Snapshot V1
    res_v1 = pipeline.analyze_workspace(ws_id, run_semantic_enrichment=True)
    assert res_v1["changed"] is True
    assert res_v1["version_number"] == 1
    assert res_v1["validation"]["passed"] is True

    files_v1 = {f["rel_path"]: f for f in store.get_files(res_v1["snapshot_id"])}
    assert files_v1[".env"]["status"] == "excluded_secret"
    assert files_v1[".env"]["sha256"] is None
    assert files_v1["misc_binary.bin"]["status"] == "unsupported"

    # Logical modules reconstruct cross-folder subsystems (not just 1:1 physical directories)
    modules_v1 = store.get_logical_modules(res_v1["snapshot_id"])
    assert any(len({Path(f).parent for f in m["files"]}) >= 2 for m in modules_v1)
    assert any(
        "backend/models.py" in m["files"] and "legacy_scripts/auth_logic.py" in m["files"] and "db/schema.sql" in m["files"]
        for m in modules_v1
    )
    assert any(
        "backend/routes.py" in m["files"] and "ui/LoginPanel.tsx" in m["files"] and m["dependency_modules"]
        for m in modules_v1
    )

    # Step 7-8: Strategist Q&A with real workspace evidence across multiple intents
    ans_api_db = strategist.ask(ws_id, "Which API routes interact with database tables?")
    assert any("/api/auth/login" in f["statement"] and "users" in f["statement"] for f in ans_api_db.verified_facts)
    assert any(ev.file_path == "backend/routes.py" for ev in ans_api_db.evidence)

    ans_fe_be = strategist.ask(ws_id, "How does the frontend communicate with the backend?")
    assert any("LoginPanel" in c["statement"] and "/api/auth/login" in c["statement"] for c in ans_fe_be.inferred_conclusions)

    ans_tests = strategist.ask(ws_id, "Which tests verify verify_credentials?")
    assert any("test_verify_credentials_works" in f["statement"] for f in ans_tests.verified_facts)

    assert len(mock_llm.calls) > 0
    assert store.get_usage_summary(ws_id)["total_tokens"] > 0

    # Step 9-10: Modify a source file and verify incremental re-analysis, Outdated claims & Diff Report
    (proj / "legacy_scripts" / "auth_logic.py").write_text(
        "from backend.models import UserAccount\n\n"
        "def verify_credentials(db, email: str, mfa_code: str) -> bool:\n"
        '    """Verify account and MFA token."""\n'
        "    user = db.query(UserAccount)\n"
        "    return user is not None and bool(mfa_code)\n\n"
        "def revoke_session(session_id: str) -> None:\n"
        "    pass\n",
        encoding="utf-8",
    )

    # Disable LLM on re-scan temporarily so invalidated claims stay explicitly marked 'outdated'
    settings.providers.default_provider = "none"
    res_v2 = pipeline.analyze_workspace(ws_id, run_semantic_enrichment=False)
    assert res_v2["changed"] is True
    assert res_v2["version_number"] == 2
    assert res_v2["summary"]["reanalyzed_file_count"] == 1
    assert res_v2["summary"]["reused_file_count"] >= 8

    diff = res_v2["diff_report"]
    assert diff is not None
    assert "legacy_scripts/auth_logic.py" in diff["files_modified"]
    assert any(c["name"] == "revoke_session" for c in diff["components_added"])
    assert any(d["doc_file"] == "docs/AUTH_SPEC.md" for d in diff["outdated_documentation"])
    assert any(d["dependent_file"] in ("backend/routes.py", "tests/test_auth.py") for d in diff["affected_dependencies"])
    assert len(diff["invalidated_conclusions"]) >= 1

    # Verify both Snapshot V1 and Snapshot V2 exist and V2 preserves outdated claims
    snapshots = store.list_snapshots(ws_id)
    assert len(snapshots) == 2
    outdated_claims = store.get_claims(res_v2["snapshot_id"], status="outdated")
    assert len(outdated_claims) >= 1
