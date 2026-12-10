"""FastAPI backend API serving SWI analysis, Strategist Q&A, snapshots, and the web UI."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from swi.analysis import versioning
from swi.analysis.pipeline import WorkspacePipeline
from swi.config import EXPLAIN_MODEL_CHOICES, ProviderName, RuntimeKeyStore, SWISettings, TaskModelSpec, TaskType
from swi.connector.scanner import read_file_line_range
from swi.knowledge.store import KnowledgeStore
from swi.models import ExplanationAction, ExplanationStyle
from swi.organization import WorkspaceOrganizationAnalyzer, WorkspaceOrganizationService
from swi.providers.base import LLMProvider
from swi.providers.router import ProviderRouter
from swi.strategist.engine import StrategistEngine
from swi.strategist.explainer import StrategistExplainer


class RegisterWorkspaceRequest(BaseModel):
    path: str
    name: str | None = None
    analyze_now: bool = True
    background_enrichment: bool = True


class AnalyzeWorkspaceRequest(BaseModel):
    force_full: bool = False
    background_enrichment: bool = True


class UpgradeWorkspacesRequest(BaseModel):
    workspace_id: str | None = None
    run_semantic_enrichment: bool = False


class AskQuestionRequest(BaseModel):
    question: str = Field(min_length=2)
    mode: Literal["auto", "inspect"] = "auto"


class ExplainQaRequest(BaseModel):
    action: ExplanationAction = "explain_result"
    style: ExplanationStyle = "simple"
    section_title: str = ""
    target_term: str = ""
    follow_up_question: str = ""
    parent_explanation_id: str | None = None


class OrganizationAnalyzeRequest(BaseModel):
    use_llm: bool = False


class OrganizationProposalDecisionItem(BaseModel):
    move_id: str
    decision: str
    custom_destination: str | None = None


class OrganizationDecisionsRequest(BaseModel):
    updates: list[OrganizationProposalDecisionItem] = Field(default_factory=list)
    keep_existing_structure: bool = False


class OrganizationPlanRequest(BaseModel):
    assessment_id: str
    include_ref_updates: bool = True
    allow_protected_move_ids: list[str] = Field(default_factory=list)


class OrganizationExecuteRequest(BaseModel):
    plan_id: str
    approved: bool = False
    run_tests: bool = False


class OrganizationRollbackRequest(BaseModel):
    journal_id: str


class ProviderConfigUpdateRequest(BaseModel):
    default_provider: ProviderName | None = None
    tasks: dict[TaskType, TaskModelSpec] | None = None
    gemini_thinking_level: str | None = None
    allow_external_llm_transmission: bool | None = None
    max_llm_context_chars: int | None = None
    api_keys: dict[str, str] | None = None
    base_urls: dict[str, str] | None = None


class SWIServiceContainer:
    def __init__(self, settings: SWISettings, custom_providers: dict[str, LLMProvider] | None = None) -> None:
        self.settings = settings
        self.key_store = RuntimeKeyStore()
        self.store = KnowledgeStore(settings.resolved_db_path())
        self.router = ProviderRouter(settings.providers, settings.privacy, self.key_store, self.store)
        if custom_providers:
            for name, prov in custom_providers.items():
                self.router.register_provider(name, prov)
        self.pipeline = WorkspacePipeline(settings, self.store, self.router)
        self.strategist = StrategistEngine(settings, self.store, self.router)
        self.explainer = StrategistExplainer(settings, self.store, self.router)
        self.org_analyzer = WorkspaceOrganizationAnalyzer(settings, self.store, self.router)
        self.org_service = WorkspaceOrganizationService(settings, self.store, self.router)


def create_app(
    settings: SWISettings | None = None,
    custom_providers: dict[str, LLMProvider] | None = None,
) -> FastAPI:
    cfg = settings or SWISettings()
    svc = SWIServiceContainer(cfg, custom_providers=custom_providers)

    app = FastAPI(title="Strategic Workspace Intelligence (SWI)", version="0.1.0")
    app.state.swi = svc

    web_dir = Path(__file__).resolve().parent.parent / "web"

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "0.1.0",
            "db_path": str(cfg.resolved_db_path()),
            "usage": svc.store.get_usage_summary(),
        }

    @app.get("/api/fs/browse")
    def browse_directories(path: str = Query(default="")) -> dict[str, Any]:
        """Safe local directory browser for selecting a project folder in the UI."""
        if not path.strip():
            if os.name == "nt":
                drives = [f"{chr(c)}:\\" for c in range(ord("A"), ord("Z") + 1) if Path(f"{chr(c)}:\\").exists()]
                return {"current_path": "", "parent_path": None, "directories": [{"name": d, "path": d} for d in drives]}
            target = Path.home()
        else:
            target = Path(path).expanduser().resolve()

        if not target.exists() or not target.is_dir():
            raise HTTPException(status_code=400, detail=f"Directory not found: {path}")

        dirs: list[dict[str, str]] = []
        try:
            for entry in sorted(target.iterdir(), key=lambda p: p.name.lower()):
                if entry.is_dir() and not entry.name.startswith("."):
                    dirs.append({"name": entry.name, "path": str(entry)})
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=f"Permission denied: {exc}") from exc

        parent = str(target.parent) if target.parent != target else None
        return {"current_path": str(target), "parent_path": parent, "directories": dirs[:120]}

    @app.get("/api/workspaces")
    def list_workspaces() -> list[dict[str, Any]]:
        workspaces = svc.store.list_workspaces()
        enriched: list[dict[str, Any]] = []
        for ws in workspaces:
            snap = svc.store.get_latest_published_snapshot(ws["workspace_id"])
            ws["active_snapshot"] = snap
            ws["snapshot_staleness"] = versioning.check_snapshot_staleness(snap, svc.pipeline.registry) if snap else None
            enriched.append(ws)
        return enriched

    @app.post("/api/workspaces")
    def register_workspace(req: RegisterWorkspaceRequest, background_tasks: BackgroundTasks) -> dict[str, Any]:
        folder = Path(req.path).expanduser().resolve()
        if not folder.exists() or not folder.is_dir():
            raise HTTPException(status_code=400, detail=f"Selected path is not a valid local directory: {req.path}")
        ws = svc.store.register_workspace(folder, name=req.name)
        analysis_result: dict[str, Any] | None = None
        if req.analyze_now:
            analysis_result = svc.pipeline.analyze_workspace(
                ws["workspace_id"],
                run_semantic_enrichment=not req.background_enrichment,
            )
            if req.background_enrichment and analysis_result.get("changed"):
                background_tasks.add_task(
                    svc.pipeline.enrich_snapshot,
                    ws["workspace_id"],
                    analysis_result["snapshot_id"],
                )
        return {"workspace": svc.store.get_workspace(ws["workspace_id"]), "analysis": analysis_result}

    @app.post("/api/workspaces/{workspace_id}/analyze")
    def analyze_workspace(
        workspace_id: str,
        req: AnalyzeWorkspaceRequest,
        background_tasks: BackgroundTasks,
    ) -> dict[str, Any]:
        ws = svc.store.get_workspace(workspace_id)
        if not ws:
            raise HTTPException(status_code=404, detail="Workspace not found")
        result = svc.pipeline.analyze_workspace(
            workspace_id,
            force_full=req.force_full,
            run_semantic_enrichment=not req.background_enrichment,
        )
        if req.background_enrichment and result.get("changed"):
            background_tasks.add_task(svc.pipeline.enrich_snapshot, workspace_id, result["snapshot_id"])
        return result

    @app.post("/api/workspaces/{workspace_id}/rebuild")
    def rebuild_workspace(
        workspace_id: str,
        req: AnalyzeWorkspaceRequest,
        background_tasks: BackgroundTasks,
    ) -> dict[str, Any]:
        ws = svc.store.get_workspace(workspace_id)
        if not ws:
            raise HTTPException(status_code=404, detail="Workspace not found")
        result = svc.pipeline.analyze_workspace(
            workspace_id,
            force_full=True,
            run_semantic_enrichment=not req.background_enrichment,
        )
        if req.background_enrichment and result.get("changed"):
            background_tasks.add_task(svc.pipeline.enrich_snapshot, workspace_id, result["snapshot_id"])
        return result

    @app.post("/api/workspaces/upgrade-stale")
    def upgrade_stale_workspaces(req: UpgradeWorkspacesRequest) -> dict[str, Any]:
        if req.workspace_id and not svc.store.get_workspace(req.workspace_id):
            raise HTTPException(status_code=404, detail="Workspace not found")
        return svc.pipeline.upgrade_stale_workspaces(
            workspace_id=req.workspace_id,
            run_semantic_enrichment=req.run_semantic_enrichment,
        )

    @app.get("/api/workspaces/{workspace_id}/overview")
    def workspace_overview(workspace_id: str) -> dict[str, Any]:
        ws = svc.store.get_workspace(workspace_id)
        if not ws:
            raise HTTPException(status_code=404, detail="Workspace not found")
        snap = svc.store.get_latest_published_snapshot(workspace_id)
        jobs = svc.store.get_latest_jobs(workspace_id, limit=8)
        usage = svc.store.get_usage_summary(workspace_id)
        staleness = versioning.check_snapshot_staleness(snap, svc.pipeline.registry)
        if not snap:
            return {"workspace": ws, "snapshot": None, "snapshot_staleness": staleness, "jobs": jobs, "usage": usage}
        claims = svc.store.get_claims(snap["snapshot_id"])
        return {
            "workspace": ws,
            "snapshot": snap,
            "snapshot_staleness": staleness,
            "jobs": jobs,
            "usage": usage,
            "claims_counts": {
                "verified": sum(1 for c in claims if c["status"] == "verified"),
                "inferred": sum(1 for c in claims if c["status"] == "inferred"),
                "unknown": sum(1 for c in claims if c["status"] == "unknown"),
                "outdated": sum(1 for c in claims if c["status"] == "outdated"),
            },
        }

    @app.get("/api/workspaces/{workspace_id}/files")
    def workspace_files(workspace_id: str) -> dict[str, Any]:
        snap = svc.store.get_latest_published_snapshot(workspace_id)
        if not snap:
            raise HTTPException(status_code=404, detail="No snapshot found for workspace")
        files = svc.store.get_files(snap["snapshot_id"])
        symbols = svc.store.get_symbols(snap["snapshot_id"])
        syms_by_file: dict[str, list[dict[str, Any]]] = {}
        for s in symbols:
            syms_by_file.setdefault(s["file_path"], []).append(s)
        for f in files:
            f["symbols"] = syms_by_file.get(f["rel_path"], [])
        return {"snapshot_id": snap["snapshot_id"], "files": files}

    @app.get("/api/workspaces/{workspace_id}/files/content")
    def workspace_file_content(
        workspace_id: str,
        path: str = Query(...),
        line_start: int = Query(default=1, ge=1),
        line_end: int = Query(default=200, ge=1),
    ) -> dict[str, Any]:
        ws = svc.store.get_workspace(workspace_id)
        if not ws:
            raise HTTPException(status_code=404, detail="Workspace not found")
        try:
            content, s1, s2 = read_file_line_range(Path(ws["root_path"]), path, line_start, line_end, svc.settings.privacy)
            return {"file_path": path, "line_start": s1, "line_end": s2, "content": content}
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/workspaces/{workspace_id}/architecture")
    def workspace_architecture(workspace_id: str) -> dict[str, Any]:
        snap = svc.store.get_latest_published_snapshot(workspace_id)
        if not snap:
            raise HTTPException(status_code=404, detail="No snapshot found")
        sid = snap["snapshot_id"]
        modules = svc.store.get_logical_modules(sid)
        edges = svc.store.get_edges(sid)
        symbols = svc.store.get_symbols(sid)
        claims = svc.store.get_claims(sid)
        files = svc.store.get_files(sid)
        return {
            "snapshot": snap,
            "logical_modules": modules,
            "physical_dirs": sorted({str(Path(f["rel_path"]).parent.as_posix()) for f in files if f["status"] == "supported"}),
            "dependency_edges": [
                e
                for e in edges
                if e["edge_type"]
                in (
                    "imports_file",
                    "references_file_resolved",
                    "calls_symbol",
                    "routes_to",
                    "mounts_router",
                    "frontend_calls_api",
                    "frontend_calls_api_route",
                    "consumes_api_response",
                    "calls_external_api",
                    "interacts_with_table",
                    "uses_model",
                    "foreign_key",
                    "tests",
                    "documents",
                )
            ][:300],
            "api_routes": [s for s in symbols if s["kind"] == "api_route"],
            "db_entities": [s for s in symbols if s["kind"] in ("db_model", "sql_table")],
            "react_components": [s for s in symbols if s["kind"] == "react_component"],
            "claims": claims,
        }

    @app.get("/api/workspaces/{workspace_id}/search")
    def workspace_search(workspace_id: str, q: str = Query(min_length=1)) -> dict[str, Any]:
        from swi.providers.base import ProviderError

        snap = svc.store.get_latest_published_snapshot(workspace_id)
        if not snap:
            raise HTTPException(status_code=404, detail="No snapshot found")
        query_vec = None
        embedding_error = ""
        emb_spec = svc.settings.providers.resolve_task("embeddings")
        if emb_spec.provider != "none":
            try:
                emb_resp = svc.router.embed_texts(
                    workspace_id=workspace_id,
                    texts=[q],
                    task_type="RETRIEVAL_QUERY",
                )
                if emb_resp.vectors:
                    query_vec = emb_resp.to_numpy()[0]
            except ProviderError as exc:
                embedding_error = str(exc)
        result = svc.store.hybrid_search(snap["snapshot_id"], q, limit=20, query_vector=query_vec)
        if embedding_error:
            result["embedding_error"] = embedding_error
        return result

    @app.post("/api/workspaces/{workspace_id}/ask")
    def ask_strategist(workspace_id: str, req: AskQuestionRequest) -> dict[str, Any]:
        try:
            ans = svc.strategist.ask(workspace_id, req.question, mode=req.mode)
            return ans.model_dump()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/workspaces/{workspace_id}/qa-history")
    def qa_history(workspace_id: str) -> list[dict[str, Any]]:
        return svc.store.get_qa_history(workspace_id)

    @app.post("/api/workspaces/{workspace_id}/qa/{qa_id}/explain")
    def explain_qa_answer(workspace_id: str, qa_id: int, req: ExplainQaRequest) -> dict[str, Any]:
        try:
            rec = svc.explainer.explain(
                workspace_id,
                qa_id,
                action=req.action,
                style=req.style,
                section_title=req.section_title,
                target_term=req.target_term,
                follow_up_question=req.follow_up_question,
                parent_explanation_id=req.parent_explanation_id,
            )
            return rec.model_dump()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/workspaces/{workspace_id}/qa/{qa_id}/explanations")
    def list_qa_explanations(workspace_id: str, qa_id: int) -> dict[str, Any]:
        entry = svc.store.get_qa_entry(qa_id)
        if not entry or entry.get("workspace_id") != workspace_id:
            raise HTTPException(status_code=404, detail="Investigation record not found")
        return {"explanations": svc.store.list_qa_explanations(workspace_id, qa_id)}

    @app.get("/api/workspaces/{workspace_id}/snapshots")
    def list_workspace_snapshots(workspace_id: str) -> dict[str, Any]:
        snaps = svc.store.list_snapshots(workspace_id)
        for s in snaps:
            s["staleness"] = versioning.check_snapshot_staleness(s, svc.pipeline.registry)
        active = svc.store.get_latest_published_snapshot(workspace_id)
        return {
            "snapshots": snaps,
            "diffs": svc.store.get_diff_reports(workspace_id),
            "snapshot_staleness": versioning.check_snapshot_staleness(active, svc.pipeline.registry),
            "current_versions": versioning.build_analysis_versions(svc.pipeline.registry),
        }

    # ------------------------------------------------------------------
    # Workspace Organization Intelligence Routes
    # ------------------------------------------------------------------
    @app.get("/api/workspaces/{workspace_id}/organization")
    def get_workspace_organization(workspace_id: str) -> dict[str, Any]:
        ws = svc.store.get_workspace(workspace_id)
        if not ws:
            raise HTTPException(status_code=404, detail="Workspace not found")
        snap = svc.store.get_latest_published_snapshot(workspace_id)
        assessment = svc.store.get_latest_organization_assessment(workspace_id)
        plan = svc.store.get_latest_organization_plan(workspace_id)
        journals = svc.store.list_organization_journals(workspace_id, limit=15)
        interrupted = [j["journal"] for j in journals if j["journal"].get("status") in ("executing", "interrupted")]
        snap_staleness = versioning.check_snapshot_staleness(snap, svc.pipeline.registry)
        assessment_stale = bool(
            assessment
            and (
                snap_staleness["is_stale"]
                or (snap and assessment.get("snapshot_id") != snap.get("snapshot_id"))
                or assessment.get("analyzer_version") != versioning.ORGANIZATION_ANALYZER_VERSION
            )
        )
        return {
            "assessment": assessment,
            "plan": plan,
            "journals": journals,
            "interrupted_journals": interrupted,
            "snapshot_staleness": snap_staleness,
            "assessment_stale": assessment_stale,
        }

    @app.post("/api/workspaces/{workspace_id}/organization/analyze")
    def analyze_workspace_organization(
        workspace_id: str,
        req: OrganizationAnalyzeRequest,
    ) -> dict[str, Any]:
        try:
            res = svc.org_analyzer.analyze(workspace_id, use_llm=req.use_llm)
            return res.model_dump()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.patch("/api/workspaces/{workspace_id}/organization/proposals/{assessment_id}")
    def update_organization_proposals(
        workspace_id: str,
        assessment_id: str,
        req: OrganizationDecisionsRequest,
    ) -> dict[str, Any]:
        try:
            res = svc.org_service.update_proposal_decisions(
                workspace_id,
                assessment_id,
                [u.model_dump() for u in req.updates],
                keep_existing_structure=req.keep_existing_structure,
            )
            return res.model_dump()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/workspaces/{workspace_id}/organization/plans")
    def create_organization_plan(
        workspace_id: str,
        req: OrganizationPlanRequest,
    ) -> dict[str, Any]:
        try:
            plan = svc.org_service.create_execution_plan(
                workspace_id,
                req.assessment_id,
                include_ref_updates=req.include_ref_updates,
                allow_protected_move_ids=req.allow_protected_move_ids,
            )
            return plan.model_dump()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/workspaces/{workspace_id}/organization/execute")
    def execute_organization_plan(
        workspace_id: str,
        req: OrganizationExecuteRequest,
    ) -> dict[str, Any]:
        if not req.approved:
            raise HTTPException(status_code=403, detail="Explicit user approval (approved=true) is required before executing file moves.")
        try:
            report = svc.org_service.execute_plan(
                workspace_id,
                req.plan_id,
                approved=req.approved,
                run_tests=req.run_tests,
            )
            return report.model_dump()
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/workspaces/{workspace_id}/organization/rollback")
    def rollback_organization_journal(
        workspace_id: str,
        req: OrganizationRollbackRequest,
    ) -> dict[str, Any]:
        try:
            report = svc.org_service.rollback_journal(workspace_id, req.journal_id)
            return report.model_dump()
        except (ValueError, PermissionError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/workspaces/{workspace_id}/organization/journals")
    def list_organization_journals(workspace_id: str) -> dict[str, Any]:
        ws = svc.store.get_workspace(workspace_id)
        if not ws:
            raise HTTPException(status_code=404, detail="Workspace not found")
        journals = svc.store.list_organization_journals(workspace_id, limit=20)
        return {"journals": journals}

    @app.get("/api/settings/providers")
    def get_provider_settings() -> dict[str, Any]:
        return {
            "default_provider": svc.settings.providers.default_provider,
            "gemini_thinking_level": svc.settings.providers.gemini_thinking_level,
            "explain_model_choices": list(EXPLAIN_MODEL_CHOICES),
            "tasks": {k: v.model_dump() for k, v in svc.settings.providers.tasks.items()},
            "resolved_tasks": {k: svc.settings.providers.resolve_task(k).model_dump() for k in svc.settings.providers.tasks},
            "base_urls": {
                "openai": svc.settings.providers.openai_base_url,
                "openai_compatible": svc.settings.providers.openai_compatible_base_url,
                "anthropic": svc.settings.providers.anthropic_base_url,
                "gemini": svc.settings.providers.gemini_base_url,
                "ollama": svc.settings.providers.ollama_base_url,
            },
            "privacy": {
                "allow_external_llm_transmission": svc.settings.privacy.allow_external_llm_transmission,
                "max_llm_context_chars": svc.settings.privacy.max_llm_context_chars,
                "ignored_dirs": svc.settings.privacy.ignored_dirs,
                "secret_globs": svc.settings.privacy.secret_globs,
            },
            "keys": svc.key_store.masked_status(),
        }

    @app.post("/api/settings/providers")
    def update_provider_settings(req: ProviderConfigUpdateRequest) -> dict[str, Any]:
        if req.default_provider is not None:
            svc.settings.providers.default_provider = req.default_provider
        if req.gemini_thinking_level is not None:
            if req.gemini_thinking_level not in ("minimal", "low", "medium", "high"):
                raise HTTPException(status_code=400, detail="Invalid gemini_thinking_level")
            svc.settings.providers.gemini_thinking_level = req.gemini_thinking_level  # type: ignore[assignment]
        if req.tasks is not None:
            for tname, tspec in req.tasks.items():
                svc.settings.providers.tasks[tname] = tspec
        if req.allow_external_llm_transmission is not None:
            svc.settings.privacy.allow_external_llm_transmission = req.allow_external_llm_transmission
        if req.max_llm_context_chars is not None:
            svc.settings.privacy.max_llm_context_chars = max(1000, min(100_000, req.max_llm_context_chars))
        if req.base_urls:
            if "openai" in req.base_urls:
                svc.settings.providers.openai_base_url = req.base_urls["openai"]
            if "openai_compatible" in req.base_urls:
                svc.settings.providers.openai_compatible_base_url = req.base_urls["openai_compatible"]
            if "anthropic" in req.base_urls:
                svc.settings.providers.anthropic_base_url = req.base_urls["anthropic"]
            if "gemini" in req.base_urls:
                svc.settings.providers.gemini_base_url = req.base_urls["gemini"]
            if "ollama" in req.base_urls:
                svc.settings.providers.ollama_base_url = req.base_urls["ollama"]
        if req.api_keys:
            for pname, key_val in req.api_keys.items():
                if pname in ("openai", "openai_compatible", "anthropic", "gemini", "ollama"):
                    svc.key_store.set_key(pname, key_val)  # type: ignore[arg-type]
        return get_provider_settings()

    if web_dir.is_dir():
        @app.middleware("http")
        async def _no_cache_web_assets(request: Request, call_next: Any) -> Response:
            resp = await call_next(request)
            if request.url.path == "/" or request.url.path.startswith("/static/"):
                resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
                resp.headers["Pragma"] = "no-cache"
                resp.headers["Expires"] = "0"
            return resp

        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

        def _web_asset_version() -> str:
            try:
                latest_ns = max((p.stat().st_mtime_ns for p in web_dir.rglob("*") if p.is_file()), default=1)
                return format(latest_ns, "x")
            except OSError:
                return "1"

        @app.get("/")
        def serve_index() -> HTMLResponse:
            html_text = (web_dir / "index.html").read_text(encoding="utf-8")
            ver = _web_asset_version()
            for asset_path in ("/static/styles.css", "/static/app.js"):
                html_text = re.sub(
                    rf"({re.escape(asset_path)})(?:\?v=[A-Za-z0-9_-]+)?",
                    rf"\1?v={ver}",
                    html_text,
                )
            return HTMLResponse(
                content=html_text,
                headers={
                    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                    "Pragma": "no-cache",
                    "Expires": "0",
                },
            )

    return app
