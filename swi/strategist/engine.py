"""The Strategist: deterministic graph/retrieval investigation + provider-independent LLM synthesis."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import networkx as nx

from swi.analysis import versioning
from swi.config import SWISettings
from swi.connector.scanner import read_file_line_range
from swi.knowledge.store import KnowledgeStore
from swi.models import EvidenceRef, KnowledgeClaim, StrategistAnswer
from swi.providers.router import ProviderRouter
from swi.strategist.lifecycle import (
    build_lifecycle_llm_packet,
    format_lifecycle_markdown,
    investigate_project_lifecycle,
)


FRONTEND_CUES = (
    "frontend",
    "react",
    "ui",
    "html",
    "client",
    "browser",
    "page",
    "component",
    "onclick",
    "onsubmit",
    "dom",
)
BACKEND_COMM_CUES = (
    "backend",
    "api",
    "communicate",
    "communication",
    "server",
    "endpoint",
    "route",
    "fetch",
    "axios",
    "xhr",
    "xmlhttprequest",
    "websocket",
    "form",
    "flask",
    "fastapi",
    "express",
    "request",
    "talk",
    "connect",
)
TRANSPORT_ONLY_CUES = ("fetch", "axios", "xhr", "xmlhttprequest", "websocket")
SERVER_TARGET_CUES = ("backend", "server", "endpoint", "route", "flask", "fastapi", "express")

LIFECYCLE_STRONG_PHRASES = (
    "execution lifecycle",
    "application lifecycle",
    "project lifecycle",
    "full lifecycle",
    "complete lifecycle",
    "entire project works",
    "entire application works",
    "how this entire project",
    "how the entire project",
    "starting from when",
    "from start to finish",
    "from beginning to end",
    "when a user opens",
    "until they receive",
    "startup and initialization",
    "application startup",
    "how all modules cooperate",
    "how modules cooperate",
    "how modules work together",
    "end-to-end execution",
    "end-to-end lifecycle",
    "step-by-step execution",
    "step by step how the app",
)
LIFECYCLE_STARTUP_CUES = ("startup", "start up", "entry point", "entrypoint", "initializ", "boots up", "opens the app", "launches")
LIFECYCLE_RUNTIME_CUES = ("lifecycle", "execution", "final result", "final output", "end to end", "end-to-end", "user interaction")
ORG_CUES = (
    "messy",
    "folder structure",
    "directory structure",
    "reorganize",
    "reorganise",
    "workspace organization",
    "file organization",
    "misplaced",
    "duplicate file",
    "duplicates",
    "clean folder",
    "well organized",
    "well-organized",
    "project organized",
    "workspace organized",
    "codebase organized",
    "files organized",
    "folders organized",
)


def classify_question_intent(question: str) -> str:
    q = question.lower()
    if any(k in q for k in ("consistent", "documentation match", "doc mismatch", "outdated doc", "docs match")):
        return "doc_consistency"
    if any(p in q for p in LIFECYCLE_STRONG_PHRASES) or (
        any(k in q for k in LIFECYCLE_STARTUP_CUES) and any(k in q for k in LIFECYCLE_RUNTIME_CUES)
    ):
        return "project_lifecycle"
    if any(k in q for k in ORG_CUES):
        return "organization"
    if (any(k in q for k in FRONTEND_CUES) and any(k in q for k in BACKEND_COMM_CUES)) or (
        any(k in q for k in TRANSPORT_ONLY_CUES) and any(k in q for k in SERVER_TARGET_CUES)
    ):
        return "frontend_backend"
    if any(k in q for k in ("route", "endpoint", "api")) and any(k in q for k in ("database", "table", "sql", "model", "db")):
        return "api_to_db"
    if any(k in q for k in ("test", "tests", "verify", "spec")):
        return "tests"
    if any(k in q for k in ("what calls", "who calls", "callers", "depend on", "depends on", "dependencies")):
        return "callers_dependencies"
    if any(k in q for k in ("data move", "data flow", "through this application", "how data")):
        return "data_flow"
    if "documentation" in q:
        return "doc_consistency"
    if any(k in q for k in ("overall architecture", "entire project", "project architecture", "overview", "how does this app")):
        return "architecture"
    return "targeted_investigation"


class StrategistEngine:
    """Investigates workspace knowledge, reads targeted file slices, and produces evidence-backed answers."""

    def __init__(self, settings: SWISettings, store: KnowledgeStore, router: ProviderRouter) -> None:
        self.settings = settings
        self.store = store
        self.router = router

    def ask(
        self,
        workspace_id: str,
        question: str,
        *,
        mode: Literal["auto", "inspect"] = "auto",
        auto_upgrade_stale: bool = True,
    ) -> StrategistAnswer:
        ws = self.store.get_workspace(workspace_id)
        if not ws:
            raise ValueError(f"Unknown workspace_id: {workspace_id}")
        snap = self.store.get_latest_published_snapshot(workspace_id)
        if not snap:
            raise ValueError("Workspace has no published knowledge snapshot yet. Run analysis first.")

        root = Path(ws["root_path"])
        upgrade_warning = ""
        staleness = versioning.check_snapshot_staleness(snap)
        if staleness["is_stale"] and auto_upgrade_stale and root.exists() and root.is_dir():
            try:
                from swi.analysis.pipeline import WorkspacePipeline

                pipeline = WorkspacePipeline(self.settings, self.store, self.router)
                pipeline.analyze_workspace(workspace_id, force_full=False, run_semantic_enrichment=False)
                refreshed = self.store.get_latest_published_snapshot(workspace_id)
                if refreshed:
                    snap = refreshed
            except Exception as exc:
                upgrade_warning = (
                    f"Active snapshot #{snap['snapshot_id']} has outdated analysis versions; "
                    f"re-indexing failed so previous published snapshot was preserved ({exc})."
                )

        snapshot_id = snap["snapshot_id"]
        intent = classify_question_intent(question)

        query_vector = None
        emb_spec = self.router.config.resolve_task("embeddings")
        if emb_spec.provider != "none":
            try:
                emb_resp = self.router.embed_texts(
                    workspace_id=workspace_id,
                    texts=[question],
                    task_type="RETRIEVAL_QUERY",
                )
                vecs = emb_resp.to_numpy()
                if vecs:
                    query_vector = vecs[0]
            except Exception as exc:
                # Surface embedding error without blocking deterministic lexical/graph search
                query_vector = None
                embedding_error = f"Embedding provider ({emb_spec.provider}/{emb_spec.model}) failed: {exc}"
            else:
                embedding_error = ""
        else:
            embedding_error = ""

        search_hits = self.store.hybrid_search(snapshot_id, question, limit=12, query_vector=query_vector)
        all_files = self.store.get_files(snapshot_id)
        all_symbols = self.store.get_symbols(snapshot_id)
        all_modules = self.store.get_logical_modules(snapshot_id)
        all_claims = self.store.get_claims(snapshot_id)
        graph = self.store.build_graph(snapshot_id)

        sym_by_id = {s["symbol_id"]: s for s in all_symbols}

        verified_facts: list[dict[str, Any]] = []
        inferred_conclusions: list[dict[str, Any]] = []
        unknowns: list[str] = []
        if upgrade_warning:
            unknowns.append(upgrade_warning)
        if embedding_error:
            unknowns.append(embedding_error)
        evidence_refs: list[EvidenceRef] = []
        seen_ev_keys: set[tuple[Any, ...]] = set()

        def add_evidence(ev: EvidenceRef) -> None:
            key = (ev.file_path, ev.line_start, ev.line_end, ev.page, ev.section)
            if key not in seen_ev_keys:
                seen_ev_keys.add(key)
                evidence_refs.append(ev)

        # 1. Surface workspace gaps honestly
        unsupported = [f["rel_path"] for f in all_files if f["status"] == "unsupported"]
        excluded_secrets = [f["rel_path"] for f in all_files if f["status"] == "excluded_secret"]
        skipped_large = [f["rel_path"] for f in all_files if f["status"] == "skipped_too_large"]
        if excluded_secrets:
            verified_facts.append(
                {
                    "statement": f"{len(excluded_secrets)} sensitive/secret file(s) excluded by privacy policy and never read.",
                    "files": excluded_secrets[:5],
                }
            )
        if unsupported and intent not in ("frontend_backend", "project_lifecycle"):
            unknowns.append(f"{len(unsupported)} unsupported file(s) were not parsed: {', '.join(unsupported[:5])}.")
        if skipped_large and intent not in ("frontend_backend", "project_lifecycle"):
            unknowns.append(f"{len(skipped_large)} file(s) skipped due to size limits: {', '.join(skipped_large[:5])}.")

        # 2. Intent-specific deterministic graph investigation
        if intent == "architecture":
            summary = snap.get("summary", {})
            fws = summary.get("frameworks", [])
            langs = summary.get("languages", {})
            verified_facts.append(
                {
                    "statement": f"Indexed {len([f for f in all_files if f['status'] == 'supported'])} files across languages: {langs}.",
                    "evidence": "snapshot summary",
                }
            )
            for fw in fws:
                verified_facts.append(
                    {
                        "statement": f"Technology '{fw['name']}' ({fw['category']}): {fw['usage_notes']}",
                        "evidence": fw.get("evidence", [])[:2],
                    }
                )
                for ev in fw.get("evidence", [])[:2]:
                    add_evidence(EvidenceRef(**ev))
            for mod in all_modules:
                inferred_conclusions.append(
                    {
                        "statement": f"Logical module '{mod['name']}': {mod['responsibility']} Files: {', '.join(mod['files'][:6])}",
                        "confidence": mod["confidence"],
                        "status": mod["status"],
                    }
                )
                for ev in mod.get("evidence", [])[:2]:
                    add_evidence(EvidenceRef(**ev))

        if intent in ("api_to_db", "data_flow", "architecture"):
            routes = [s for s in all_symbols if s["kind"] == "api_route"]
            for route in routes[:20]:
                rid = route["symbol_id"]
                handlers = [v for _, v, d in graph.out_edges(rid, data=True) if d.get("edge_type") == "routes_to"]
                touched_tables: set[str] = set()
                touched_models: set[str] = set()
                hop_queue = list(handlers)
                visited = set(handlers)
                depth = 0
                while hop_queue and depth < 3:
                    nxt: list[str] = []
                    for cur in hop_queue:
                        for _, target, ed in graph.out_edges(cur, data=True):
                            et = ed.get("edge_type")
                            if et == "interacts_with_table":
                                touched_tables.add(target.split("::", 1)[-1])
                            elif et == "uses_model":
                                ms = sym_by_id.get(target)
                                if ms:
                                    touched_models.add(ms["name"])
                            elif et == "calls_symbol" and target not in visited:
                                visited.add(target)
                                nxt.append(target)
                    hop_queue = nxt
                    depth += 1

                if touched_tables or touched_models or handlers:
                    h_names = [sym_by_id[h]["qualified_name"] for h in handlers if h in sym_by_id]
                    verified_facts.append(
                        {
                            "statement": (
                                f"Route `{route['name']}` ({route['file_path']}:L{route['line_start']}) -> handler(s) {h_names or ['unknown']} "
                                f"-> models {sorted(touched_models) or ['none']} -> table(s) {sorted(touched_tables) or ['none']}."
                            ),
                            "file_path": route["file_path"],
                            "line_start": route["line_start"],
                        }
                    )
                    add_evidence(
                        EvidenceRef(
                            file_path=route["file_path"],
                            line_start=route["line_start"],
                            line_end=route["line_end"],
                            symbol_name=route["name"],
                            snippet=route["signature"],
                        )
                    )
            if not routes and intent == "api_to_db":
                unknowns.append("No HTTP API routes were detected in the extracted symbols.")

        fe_be_report: dict[str, list[str]] | None = None
        fe_inspect_targets: list[tuple[str, int, int, int | None, str | None]] = []
        lifecycle_report: dict[str, list[str]] | None = None
        lifecycle_inspect_targets: list[tuple[str, int, int, int | None, str | None]] = []
        if intent == "project_lifecycle":
            lifecycle_report, lc_facts, lc_inferred, lc_unknowns, lifecycle_inspect_targets = investigate_project_lifecycle(
                summary=snap.get("summary", {}),
                graph=graph,
                all_symbols=all_symbols,
                all_files=all_files,
                all_modules=all_modules,
                sym_by_id=sym_by_id,
                add_evidence=add_evidence,
            )
            verified_facts.extend(lc_facts)
            inferred_conclusions.extend(lc_inferred)
            for u_msg in lc_unknowns:
                if u_msg not in unknowns:
                    unknowns.append(u_msg)
        elif intent == "organization":
            from swi.organization.analyzer import WorkspaceOrganizationAnalyzer

            org_res = WorkspaceOrganizationAnalyzer(self.settings, self.store, self.router).analyze(workspace_id, use_llm=False)
            verified_facts.append({"statement": org_res.messiness_summary})
            verified_facts.append({"statement": org_res.score_breakdown.explanation})
            if org_res.framework_insights:
                fw_names = ", ".join(fw.name for fw in org_res.framework_insights)
                verified_facts.append(
                    {
                        "statement": f"Framework conventions recognized for: {fw_names}.",
                        "confidence": 0.92,
                        "status": "verified",
                    }
                )
            for fn in org_res.findings[:12]:
                target_bucket = (
                    inferred_conclusions
                    if fn.severity in ("low", "informational") or fn.epistemic_status in ("inferred", "heuristic", "unknown") or fn.confidence < 0.8
                    else verified_facts
                )
                target_bucket.append(
                    {
                        "statement": f"[{fn.severity.upper()} · {fn.epistemic_status}] {fn.title}: {fn.reason} Recommended: {fn.recommendation}",
                        "confidence": fn.confidence,
                        "status": "verified" if fn.epistemic_status == "verified" and fn.confidence >= 0.8 else "inferred",
                    }
                )
                for ev in fn.evidence[:2]:
                    add_evidence(ev)
            for fg in org_res.feature_groups[:8]:
                inferred_conclusions.append(
                    {
                        "statement": f"Logical feature `{fg.name}` spans layer(s) [{', '.join(fg.layers)}]: {len(fg.files)} file(s).",
                        "confidence": fg.confidence,
                        "status": "inferred",
                    }
                )
                for ev in fg.evidence[:1]:
                    add_evidence(ev)
            for grp in org_res.logical_groups:
                inferred_conclusions.append(
                    {
                        "statement": f"Logical group `{grp.name}` ({grp.role}): {len(grp.files)} file(s), target hint `{grp.target_dir_hint}`.",
                        "confidence": grp.confidence,
                        "status": "inferred",
                    }
                )
            if org_res.architecture_analysis.violations:
                inferred_conclusions.append(
                    {
                        "statement": (
                            f"Architecture style `{org_res.architecture_analysis.architecture_style}` with "
                            f"{len(org_res.architecture_analysis.violations)} boundary violation(s) "
                            f"({org_res.architecture_analysis.notes})."
                        ),
                        "confidence": org_res.architecture_analysis.confidence,
                        "status": "inferred",
                    }
                )
            if org_res.unused_symbols:
                verified_dead = [u for u in org_res.unused_symbols if u.status == "verified_unused"]
                dyn_unk = [u for u in org_res.unused_symbols if u.status == "unknown"]
                if verified_dead:
                    inferred_conclusions.append(
                        {
                            "statement": f"Static analysis flagged {len(verified_dead)} candidate unused symbol(s) for manual review (never auto-deleted).",
                            "confidence": 0.85,
                            "status": "inferred",
                        }
                    )
                if dyn_unk:
                    unknowns.append(f"{len(dyn_unk)} symbol(s) kept as unknown due to dynamic dispatch/reflection/string references.")
            for uf in org_res.uncertain_files[:6]:
                unknowns.append(f"Uncertain file kept unclassified: `{uf}`.")
        elif intent == "frontend_backend":
            fe_be_report, fe_facts, fe_inferred, fe_unknowns, fe_inspect_targets = self._investigate_frontend_backend(
                graph=graph,
                all_symbols=all_symbols,
                all_files=all_files,
                sym_by_id=sym_by_id,
                add_evidence=add_evidence,
            )
            verified_facts.extend(fe_facts)
            inferred_conclusions.extend(fe_inferred)
            for u_msg in fe_unknowns:
                if u_msg not in unknowns:
                    unknowns.append(u_msg)
        elif intent in ("data_flow", "architecture"):
            fe_edges = [
                (u, v, d)
                for u, v, d in graph.edges(data=True)
                if d.get("edge_type") in ("frontend_calls_api_route", "frontend_calls_api")
            ]
            for u, v, d in fe_edges[:20]:
                src_sym = sym_by_id.get(u)
                src_label = f"{src_sym['qualified_name']} ({src_sym['file_path']})" if src_sym else u
                if d.get("edge_type") == "frontend_calls_api_route" and v in sym_by_id:
                    tgt = sym_by_id[v]
                    inferred_conclusions.append(
                        {
                            "statement": f"Frontend `{src_label}` invokes backend route `{tgt['name']}` ({tgt['file_path']}:L{tgt['line_start']}).",
                            "status": d.get("status", "inferred"),
                            "confidence": d.get("confidence", 0.85),
                        }
                    )
                else:
                    inferred_conclusions.append(
                        {
                            "statement": f"Frontend `{src_label}` makes API call to `{v.split('::', 1)[-1]}`.",
                            "status": d.get("status", "inferred"),
                            "confidence": d.get("confidence", 0.8),
                        }
                    )
                if d.get("evidence"):
                    add_evidence(EvidenceRef(**d["evidence"]))

        if intent == "callers_dependencies":
            for sym in search_hits["symbols"][:5]:
                sid = sym["symbol_id"]
                callers = []
                for u, _, d in graph.in_edges(sid, data=True):
                    if d.get("edge_type") in ("calls_symbol", "routes_to", "tests"):
                        cs = sym_by_id.get(u)
                        callers.append(f"{cs['qualified_name']} ({cs['file_path']}:L{cs['line_start']})" if cs else u)
                callees = []
                for _, v, d in graph.out_edges(sid, data=True):
                    if d.get("edge_type") == "calls_symbol":
                        cs = sym_by_id.get(v)
                        callees.append(f"{cs['qualified_name']} ({cs['file_path']}:L{cs['line_start']})" if cs else v)
                verified_facts.append(
                    {
                        "statement": f"Symbol `{sym['qualified_name']}` ({sym['file_path']}:L{sym['line_start']}-{sym['line_end']}): callers={callers or ['none observed']}, calls={callees or ['none resolved']}.",
                    }
                )
                add_evidence(
                    EvidenceRef(
                        file_path=sym["file_path"],
                        line_start=sym["line_start"],
                        line_end=sym["line_end"],
                        symbol_name=sym["qualified_name"],
                        snippet=sym["signature"],
                    )
                )
            # File-level reverse imports for matched files
            matched_files = {s["file_path"] for s in search_hits["symbols"]} | {c["file_path"] for c in search_hits["chunks"]}
            for fp in list(matched_files)[:4]:
                fn_node = f"file::{fp}"
                dependents = [
                    u.split("::", 1)[-1]
                    for u, _, d in graph.in_edges(fn_node, data=True)
                    if d.get("edge_type") == "imports_file"
                ]
                deps = [
                    v.split("::", 1)[-1]
                    for _, v, d in graph.out_edges(fn_node, data=True)
                    if d.get("edge_type") == "imports_file"
                ]
                verified_facts.append(
                    {
                        "statement": f"File `{fp}` is imported by {dependents or ['no indexed files']} and imports {deps or ['no local files']}.",
                    }
                )

        if intent == "tests":
            test_syms = [s for s in all_symbols if s["kind"] == "test_case"]
            matched_targets = {s["symbol_id"] for s in search_hits["symbols"] if s["kind"] != "test_case"}
            linked_tests = []
            for ts in test_syms:
                targets = [v for _, v, d in graph.out_edges(ts["symbol_id"], data=True) if d.get("edge_type") == "tests"]
                if not matched_targets or any(t in matched_targets for t in targets):
                    t_names = [sym_by_id[t]["qualified_name"] for t in targets if t in sym_by_id]
                    linked_tests.append((ts, t_names))
            for ts, t_names in linked_tests[:12]:
                verified_facts.append(
                    {
                        "statement": f"Test `{ts['qualified_name']}` ({ts['file_path']}:L{ts['line_start']}-{ts['line_end']}) exercises {t_names or ['imported module symbols']}.",
                    }
                )
                add_evidence(
                    EvidenceRef(
                        file_path=ts["file_path"],
                        line_start=ts["line_start"],
                        line_end=ts["line_end"],
                        symbol_name=ts["qualified_name"],
                        snippet=ts["signature"],
                    )
                )
            if not linked_tests:
                unknowns.append("No test cases in the workspace matched or linked directly to the queried functionality.")

        if intent == "doc_consistency":
            doc_edges = [(u, v, d) for u, v, d in graph.edges(data=True) if d.get("edge_type") == "documents"]
            outdated_claims = [c for c in all_claims if c["status"] == "outdated"]
            diffs = self.store.get_diff_reports(workspace_id)
            outdated_doc_flags = diffs[0].get("outdated_documentation", []) if diffs else []
            for dflag in outdated_doc_flags:
                inferred_conclusions.append(
                    {
                        "statement": f"Potentially stale documentation: `{dflag['doc_file']}` documents `{dflag['documented_target']}`, which changed in the latest snapshot.",
                        "status": "outdated",
                    }
                )
            for oc in outdated_claims:
                inferred_conclusions.append(
                    {
                        "statement": f"Outdated claim '{oc['title']}': {oc['statement']}",
                        "status": "outdated",
                    }
                )
            for u, v, d in doc_edges[:10]:
                tgt = sym_by_id.get(v)
                tgt_label = f"{tgt['qualified_name']} ({tgt['file_path']})" if tgt else v
                inferred_conclusions.append(
                    {
                        "statement": f"Doc `{u.split('::', 1)[-1]}` references `{tgt_label}`.",
                        "status": "inferred",
                    }
                )
                if d.get("evidence"):
                    add_evidence(EvidenceRef(**d["evidence"]))
            if not doc_edges and not outdated_doc_flags:
                unknowns.append("No explicit symbol/file cross-references were found between documentation files and code symbols.")

        # 3. General symbol & chunk evidence + targeted on-disk slice inspection
        if intent not in ("frontend_backend", "project_lifecycle"):
            for sym in search_hits["symbols"][:6]:
                verified_facts.append(
                    {
                        "statement": f"`{sym['qualified_name']}` ({sym['kind']}, {sym['language']}) at `{sym['file_path']}:L{sym['line_start']}-{sym['line_end']}` — signature: `{sym['signature']}`"
                        + (f" | doc: {sym['docstring'][:140]}" if sym.get("docstring") else "")
                    }
                )
                add_evidence(
                    EvidenceRef(
                        file_path=sym["file_path"],
                        line_start=sym["line_start"],
                        line_end=sym["line_end"],
                        symbol_name=sym["qualified_name"],
                        snippet=sym["signature"],
                    )
                )

        inspected_files: list[str] = []
        targeted_snippets: list[str] = []

        inspect_targets: list[tuple[str, int, int, int | None, str | None]] = []
        if intent in ("frontend_backend", "project_lifecycle"):
            # Read targeted spans directly from lifecycle entry points, handlers, DB initializers, and external service callers
            src_targets = lifecycle_inspect_targets if intent == "project_lifecycle" else fe_inspect_targets
            seen_span_keys: set[tuple[str, int, int]] = set()
            for tgt_item in src_targets:
                sk = (tgt_item[0], tgt_item[1], tgt_item[2])
                if sk not in seen_span_keys:
                    seen_span_keys.add(sk)
                    inspect_targets.append(tgt_item)
        else:
            # Prioritize top symbol line ranges, then top chunk ranges
            for sym in search_hits["symbols"][:3]:
                inspect_targets.append((sym["file_path"], sym["line_start"], min(sym["line_end"], sym["line_start"] + 45), None, sym["qualified_name"]))
            for ch in search_hits["chunks"][:4]:
                inspect_targets.append((ch["file_path"], ch.get("line_start") or 1, ch.get("line_end") or 40, ch.get("page"), ch.get("section")))

        max_inspect = 10 if intent == "project_lifecycle" else (8 if intent == "frontend_backend" else 5)
        for fp, ls, le, page, section in inspect_targets[:max_inspect]:
            if fp.endswith((".pdf", ".docx")):
                # Binary document chunks are already extracted cleanly by page/section
                matching_ch = next((c for c in search_hits["chunks"] if c["file_path"] == fp), None)
                if matching_ch:
                    inspected_files.append(fp)
                    targeted_snippets.append(f"[{fp} page={page} section={section}]\n{matching_ch['content'][:1200]}")
                    add_evidence(
                        EvidenceRef(
                            file_path=fp,
                            page=page,
                            section=section,
                            snippet=matching_ch["content"][:220],
                        )
                    )
                continue
            try:
                content, a_s, a_e = read_file_line_range(root, fp, ls, min(le, ls + 50), self.settings.privacy)
                if content:
                    if fp not in inspected_files:
                        inspected_files.append(fp)
                    targeted_snippets.append(f"[{fp}:L{a_s}-L{a_e}]\n{content[:1400]}")
                    add_evidence(
                        EvidenceRef(
                            file_path=fp,
                            line_start=a_s,
                            line_end=a_e,
                            section=section,
                            snippet=content[:220],
                        )
                    )
            except Exception:
                continue

        if intent not in ("frontend_backend", "project_lifecycle"):
            for cl in search_hits["claims"][:5]:
                if cl["status"] == "verified":
                    verified_facts.append({"statement": f"{cl['title']}: {cl['statement']}"})
                elif cl["status"] == "inferred":
                    inferred_conclusions.append({"statement": f"{cl['title']}: {cl['statement']}", "status": "inferred", "confidence": cl["confidence"]})
                elif cl["status"] == "outdated":
                    inferred_conclusions.append({"statement": f"[OUTDATED] {cl['title']}: {cl['statement']}", "status": "outdated"})

        # Deduplicate statements preserving order
        verified_facts = self._dedup_dicts(verified_facts, "statement")
        inferred_conclusions = self._dedup_dicts(inferred_conclusions, "statement")

        if not verified_facts and not inferred_conclusions:
            unknowns.append("No matching symbols, documents, or relationships were found in the current knowledge snapshot for this query.")

        # 4. LLM synthesis with SWI function calling tools (never silently falls back across providers)
        provider_used = "deterministic"
        model_used = ""
        provider_error = ""
        token_usage: dict[str, int] = {}
        tool_calls_made: list[dict[str, Any]] = []
        answer_md = ""

        avail, avail_reason = self.router.is_available("qa_synthesis")
        if mode != "inspect" and avail:
            swi_tools, tool_executor = self._build_swi_tools(
                snapshot_id=snapshot_id,
                root=root,
                graph=graph,
                all_symbols=all_symbols,
                all_modules=all_modules,
                sym_by_id=sym_by_id,
                inspected_files=inspected_files,
                add_evidence=add_evidence,
                query_vector=query_vector,
            )
            context_packet = self._build_llm_packet(
                question=question,
                intent=intent,
                verified_facts=verified_facts,
                inferred_conclusions=inferred_conclusions,
                unknowns=unknowns,
                targeted_snippets=targeted_snippets,
                fe_be_report=fe_be_report,
                lifecycle_report=lifecycle_report,
            )
            system_prompt = (
                "You are The Strategist in Strategic Workspace Intelligence (SWI). "
                "Answer the user's question strictly from the provided workspace evidence and SWI tools. "
                "Use the available tools (`search_workspace_knowledge`, `get_symbol_relationships`, `read_workspace_file_lines`, `list_logical_modules`) "
                "if additional symbols, callers, routes, or source lines are needed. "
                "Explicitly separate Verified Facts, Inferred Interpretations, and Unknowns/Gaps. "
                "Cite exact file paths and line ranges (e.g. `path/to/file.py:L10-L25`). "
                "Never fabricate symbols, routes, tables, or behaviors not present in the context."
            )
            if intent == "project_lifecycle":
                system_prompt += (
                    " For full application lifecycle investigations, preserve the 13 ordered sections starting with "
                    "(1) Simple Application Overview, (2) Application Startup and Entry Points, (3) Configuration and Initialization, "
                    "(4) Frontend Initialization, (5) User Interaction and Input Handling, (6) Backend and Internal Processing, "
                    "(7) Database and External Services, (8) Response Construction and Frontend Updates, (9) Complete Execution Flow, "
                    "(10) Major Module Dependencies, (11) Verified Relationships, (12) Inferred Relationships, and (13) Unknowns and Unsupported Files. "
                    "Clearly separate startup execution from per-user-action paths, note async/background work, and never invent unverified steps."
                )
            elif intent == "organization":
                system_prompt += (
                    " For workspace organization investigations, explain physical structure vs. logical components vs. dependencies, "
                    "highlight verified structural, logical, dependency, and duplication findings without penalizing intentional conventions, "
                    "and distinguish read-only analysis from approved relocation plans."
                )
            elif intent == "frontend_backend":
                system_prompt += (
                    " For frontend-backend communication investigations, preserve the 9 structured sections: "
                    "(1) Verified Frontend Requests, (2) Verified Backend Endpoint Matches, (3) Verified Request-to-Handler Connections, "
                    "(4) Verified Handler-to-Service/Database Connections, (5) Verified Response-Processing & UI Updates, "
                    "(6) Likely but Unverified Relationships, (7) Unmatched Frontend Requests, "
                    "(8) Backend Endpoints Without Identified Frontend Callers, and (9) Unsupported Files & Unresolved Relationships."
                )
            try:
                resp = self.router.complete(
                    workspace_id=workspace_id,
                    task="qa_synthesis",
                    system_prompt=system_prompt,
                    user_prompt=context_packet,
                    tools=swi_tools,
                    tool_executor=tool_executor,
                    max_tool_rounds=4,
                )
                if resp and resp.text.strip():
                    answer_md = resp.text.strip()
                    provider_used = resp.provider
                    model_used = resp.model
                    token_usage = {
                        "prompt_tokens": resp.prompt_tokens,
                        "completion_tokens": resp.completion_tokens,
                        "thought_tokens": resp.thought_tokens,
                    }
                    tool_calls_made = list(resp.tool_calls_made)
                    self._record_qa_finding(workspace_id, snapshot_id, question, answer_md, inspected_files, evidence_refs, resp.provider, resp.model)
                elif resp is not None:
                    provider_error = f"{resp.provider}/{resp.model} returned an empty response."
                    unknowns.append(provider_error)
            except Exception as exc:
                provider_error = str(exc)
                unknowns.append(f"LLM synthesis failed ({provider_error}); presenting deterministic evidence-backed findings instead.")
        elif mode != "inspect":
            unknowns.append(f"LLM prose synthesis not active ({avail_reason}); answer built strictly from deterministic extraction and local hybrid retrieval.")

        if not answer_md:
            answer_md = self._format_deterministic_markdown(
                question=question,
                intent=intent,
                verified_facts=verified_facts,
                inferred_conclusions=inferred_conclusions,
                unknowns=unknowns,
                evidence_refs=evidence_refs,
                provider_error=provider_error,
                fe_be_report=fe_be_report,
                lifecycle_report=lifecycle_report,
            )

        result = StrategistAnswer(
            snapshot_id=snapshot_id,
            mode=mode,
            question=question,
            intent=intent,
            answer_markdown=answer_md,
            verified_facts=verified_facts,
            inferred_conclusions=inferred_conclusions,
            unknowns=unknowns,
            evidence=evidence_refs[:16],
            provider_used=provider_used,
            model_used=model_used,
            provider_error=provider_error,
            token_usage=token_usage,
            tool_calls_made=tool_calls_made,
            targeted_files_inspected=inspected_files,
        )
        qa_id = self.store.save_qa_entry(workspace_id, snapshot_id, question, result.model_dump())
        result.qa_id = qa_id
        return result

    def _build_swi_tools(
        self,
        *,
        snapshot_id: int,
        root: Path,
        graph: nx.MultiDiGraph,
        all_symbols: list[dict[str, Any]],
        all_modules: list[dict[str, Any]],
        sym_by_id: dict[str, dict[str, Any]],
        inspected_files: list[str],
        add_evidence: Any,
        query_vector: Any,
    ) -> tuple[list[dict[str, Any]], Any]:
        """Construct privacy-enforced read-only SWI tools for LLM function calling."""
        tool_decls: list[dict[str, Any]] = [
            {
                "name": "search_workspace_knowledge",
                "description": "Search extracted workspace symbols, text/document chunks, and stored claims.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Symbol name, route path, table, or topic."},
                        "limit": {"type": "integer", "description": "Max items per category (1-15)."},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "get_symbol_relationships",
                "description": "Inspect incoming callers/tests/docs and outgoing calls/ORM/table edges for a symbol name.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "symbol_name": {"type": "string", "description": "Exact or qualified symbol name."},
                    },
                    "required": ["symbol_name"],
                },
            },
            {
                "name": "read_workspace_file_lines",
                "description": "Read a bounded line range from a permitted non-secret file in the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string", "description": "Workspace-relative POSIX file path."},
                        "line_start": {"type": "integer", "description": "1-based start line."},
                        "line_end": {"type": "integer", "description": "1-based end line (max 120 lines per read)."},
                    },
                    "required": ["file_path"],
                },
            },
            {
                "name": "list_logical_modules",
                "description": "List reconstructed logical modules, member files, and inter-module dependencies.",
                "parameters": {"type": "object", "properties": {}},
            },
        ]

        def execute_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
            if name == "search_workspace_knowledge":
                q = str(args.get("query", "")).strip()
                lim = max(1, min(15, int(args.get("limit", 8) or 8)))
                hits = self.store.hybrid_search(snapshot_id, q, limit=lim, query_vector=query_vector if q == "" else None)
                return {
                    "symbols": [
                        {
                            "name": s["qualified_name"],
                            "kind": s["kind"],
                            "file_path": s["file_path"],
                            "line_start": s["line_start"],
                            "line_end": s["line_end"],
                            "signature": s["signature"],
                        }
                        for s in hits["symbols"][:lim]
                    ],
                    "chunks": [
                        {
                            "file_path": c["file_path"],
                            "line_start": c.get("line_start"),
                            "line_end": c.get("line_end"),
                            "page": c.get("page"),
                            "section": c.get("section"),
                            "snippet": c["content"][:400],
                        }
                        for c in hits["chunks"][:lim]
                    ],
                }
            if name == "get_symbol_relationships":
                target = str(args.get("symbol_name", "")).strip().lower()
                matched = [
                    s
                    for s in all_symbols
                    if s["name"].lower() == target or s["qualified_name"].lower() == target
                ][:5]
                out = []
                for sym in matched:
                    sid = sym["symbol_id"]
                    incoming = []
                    for u, _, d in graph.in_edges(sid, data=True):
                        cs = sym_by_id.get(u)
                        incoming.append(
                            {
                                "edge_type": d.get("edge_type"),
                                "status": d.get("status"),
                                "source": f"{cs['qualified_name']} ({cs['file_path']}:L{cs['line_start']})" if cs else u,
                            }
                        )
                    outgoing = []
                    for _, v, d in graph.out_edges(sid, data=True):
                        cs = sym_by_id.get(v)
                        outgoing.append(
                            {
                                "edge_type": d.get("edge_type"),
                                "status": d.get("status"),
                                "target": f"{cs['qualified_name']} ({cs['file_path']}:L{cs['line_start']})" if cs else v,
                            }
                        )
                    out.append(
                        {
                            "symbol": sym["qualified_name"],
                            "kind": sym["kind"],
                            "file_path": sym["file_path"],
                            "line_start": sym["line_start"],
                            "line_end": sym["line_end"],
                            "incoming": incoming[:15],
                            "outgoing": outgoing[:15],
                        }
                    )
                return {"matches": out}
            if name == "read_workspace_file_lines":
                fp = str(args.get("file_path", "")).strip()
                ls = max(1, int(args.get("line_start", 1) or 1))
                le = min(ls + 119, max(ls, int(args.get("line_end", ls + 79) or (ls + 79))))
                content, a_s, a_e = read_file_line_range(root, fp, ls, le, self.settings.privacy)
                if fp not in inspected_files:
                    inspected_files.append(fp)
                add_evidence(
                    EvidenceRef(
                        file_path=fp,
                        line_start=a_s,
                        line_end=a_e,
                        snippet=content[:220],
                    )
                )
                return {"file_path": fp, "line_start": a_s, "line_end": a_e, "content": content[:4000]}
            if name == "list_logical_modules":
                return {
                    "modules": [
                        {
                            "module_id": m["module_id"],
                            "name": m["name"],
                            "responsibility": m["responsibility"],
                            "files": m["files"],
                            "dependency_modules": m["dependency_modules"],
                            "status": m["status"],
                        }
                        for m in all_modules
                    ]
                }
            raise ValueError(f"Unknown SWI tool: {name}")

        return tool_decls, execute_tool

    def _record_qa_finding(
        self,
        workspace_id: str,
        snapshot_id: int,
        question: str,
        answer_md: str,
        inspected_files: list[str],
        evidence_refs: list[EvidenceRef],
        provider: str,
        model: str,
    ) -> None:
        if not inspected_files:
            return
        files_map = {f["rel_path"]: f.get("sha256") for f in self.store.get_files(snapshot_id)}
        dep_refs = [f"file:{fp}@{(files_map.get(fp) or '')[:12]}" for fp in inspected_files]
        claim_id = f"qa::{snapshot_id}::{abs(hash(question)) % 10_000_000}"
        claim = KnowledgeClaim(
            claim_id=claim_id,
            workspace_id=workspace_id,
            snapshot_id=snapshot_id,
            scope_type="qa_finding",
            scope_id=workspace_id,
            title=f"Q&A Finding: {question[:72]}",
            statement=answer_md[:800],
            status="inferred",
            confidence=0.8,
            dependency_refs=dep_refs,
            evidence=evidence_refs[:6],
            source=f"llm:{provider}:{model}",
        )
        self.store.upsert_claims(snapshot_id, [claim])

    @staticmethod
    def _dedup_dicts(items: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
        seen: set[str] = set()
        out: list[dict[str, Any]] = []
        for item in items:
            val = str(item.get(key, ""))
            if val and val not in seen:
                seen.add(val)
                out.append(item)
        return out

    @staticmethod
    def _dedup_strs(items: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for s in items:
            if s and s not in seen:
                seen.add(s)
                out.append(s)
        return out

    def _investigate_frontend_backend(
        self,
        *,
        graph: nx.MultiDiGraph,
        all_symbols: list[dict[str, Any]],
        all_files: list[dict[str, Any]],
        sym_by_id: dict[str, dict[str, Any]],
        add_evidence: Any,
    ) -> tuple[
        dict[str, list[str]],
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[str],
        list[tuple[str, int, int, int | None, str | None]],
    ]:
        """Trace end-to-end UI triggers, HTTP requests, backend routes, handlers, DB/services, and response flows."""
        routes_to_handler: dict[str, dict[str, Any]] = {}
        calls_out: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        calls_in: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        db_touches: dict[str, tuple[set[str], set[str], list[dict[str, Any]]]] = {}
        fe_api_edges: list[tuple[str, str, dict[str, Any]]] = []
        fe_route_edges: list[tuple[str, str, dict[str, Any]]] = []
        resp_edges: list[tuple[str, str, dict[str, Any]]] = []
        mounted_by_route: dict[str, dict[str, Any]] = {}

        for u, v, d in graph.edges(data=True):
            etype = d.get("edge_type")
            if etype == "routes_to" and v in sym_by_id:
                routes_to_handler[u] = sym_by_id[v]
            elif etype == "calls_symbol":
                calls_out.setdefault(u, []).append((v, d))
                calls_in.setdefault(v, []).append((u, d))
            elif etype in ("interacts_with_table", "uses_model", "accesses_sql_table_symbol"):
                models, tables, evs = db_touches.setdefault(u, (set(), set(), []))
                if etype == "interacts_with_table":
                    tables.add(v.split("::", 1)[-1])
                elif etype == "uses_model" and v in sym_by_id:
                    models.add(sym_by_id[v]["name"])
                elif etype == "accesses_sql_table_symbol" and v in sym_by_id:
                    tables.add(sym_by_id[v]["name"])
                if d.get("evidence"):
                    evs.append(d["evidence"])
            elif etype == "frontend_calls_api":
                fe_api_edges.append((u, v, d))
            elif etype == "frontend_calls_api_route":
                fe_route_edges.append((u, v, d))
            elif etype == "consumes_api_response":
                resp_edges.append((u, v, d))
            elif etype == "mounts_router":
                mounted_by_route[v] = d.get("metadata") or {}

        def _trace_ui_triggers(sym_id: str) -> list[str]:
            """Find upstream UI event/form triggers or React components leading to `sym_id`."""
            triggers: list[str] = []
            visited: set[str] = {sym_id}
            frontier: list[tuple[str, list[str]]] = [(sym_id, [])]
            while frontier:
                cur, trail = frontier.pop(0)
                if len(trail) >= 4:
                    continue
                for caller_id, _ in calls_in.get(cur, []):
                    if caller_id in visited:
                        continue
                    visited.add(caller_id)
                    csym = sym_by_id.get(caller_id)
                    if not csym:
                        continue
                    new_trail = [f"{csym['qualified_name']} ({csym['file_path']}:L{csym['line_start']})", *trail]
                    if csym["kind"] in ("ui_handler", "react_component"):
                        triggers.append(" -> ".join(new_trail))
                    else:
                        frontier.append((caller_id, new_trail))
            return triggers[:4]

        def _clean_fe_url(v: str, d: dict[str, Any]) -> str:
            meta = d.get("metadata") or {}
            resolved = meta.get("resolved_url")
            if isinstance(resolved, str) and resolved.strip():
                return resolved.strip()
            raw = v.split("::", 1)[-1].strip()
            parts = raw.split(" ", 1)
            if len(parts) == 2 and parts[0] in ("GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS", "WS", "SEND"):
                return parts[1].strip()
            return raw

        matched_call_pairs: set[tuple[str, str]] = set()
        matched_route_ids: set[str] = set()
        for u, v, d in fe_route_edges:
            meta = d.get("metadata") or {}
            matched_route_ids.add(v)
            if meta.get("url"):
                matched_call_pairs.add((u, str(meta["url"]).strip()))

        cat1_requests: list[str] = []
        cat2_endpoints: list[str] = []
        cat3_req_handler: list[str] = []
        cat4_handler_db: list[str] = []
        cat5_resp_proc: list[str] = []
        cat6_likely: list[str] = []
        cat7_unmatched: list[str] = []
        cat8_uncalled: list[str] = []
        cat9_unsupported: list[str] = []

        fe_facts: list[dict[str, Any]] = []
        fe_inferred: list[dict[str, Any]] = []
        fe_unknowns: list[str] = []
        inspect_targets: list[tuple[str, int, int, int | None, str | None]] = []

        # 1 & 7: Inspect extracted frontend HTTP/form/socket request call sites
        for u, v, d in fe_api_edges:
            meta = d.get("metadata") or {}
            url = _clean_fe_url(v, d)
            req_m = str(meta.get("method") or "GET").upper()
            m_explicit = bool(meta.get("method_explicit", False))
            transport = str(meta.get("transport") or "http")
            req_fields = meta.get("request_fields") or []
            via_helper = meta.get("via_helper")
            caller_s = sym_by_id.get(u)
            ev = d.get("evidence") or {}
            ev_fp = ev.get("file_path") or (caller_s["file_path"] if caller_s else "")
            ev_ls = int(ev.get("line_start") or (caller_s["line_start"] if caller_s else 1))
            ev_le = int(ev.get("line_end") or ev_ls)
            loc = f"{ev_fp}:L{ev_ls}" + (f"-L{ev_le}" if ev_le != ev_ls else "")
            caller_name = caller_s["qualified_name"] if caller_s else u
            triggers = _trace_ui_triggers(u)

            m_tag = req_m if m_explicit else f"{req_m} (implicit)"
            parts = [f"`{caller_name}` (`{loc}`) sends `{m_tag} {url}` via `{transport}`"]
            if req_fields:
                parts.append(f"payload keys: `{', '.join(req_fields)}`")
            if triggers:
                parts.append(f"triggered by: {'; '.join(triggers[:2])}")
            stmt = " | ".join(parts) + "."

            if d.get("status") == "verified" and not via_helper:
                cat1_requests.append(stmt)
                fe_facts.append({"statement": stmt, "file_path": ev_fp, "line_start": ev_ls})
            else:
                reason = f"via helper `{via_helper}`" if via_helper else "dynamic/template URL"
                inf_stmt = f"{stmt[:-1]} ({reason})."
                cat6_likely.append(inf_stmt)
                fe_inferred.append({"statement": inf_stmt, "status": "inferred", "confidence": d.get("confidence", 0.8)})

            if ev_fp:
                inspect_targets.append((ev_fp, max(1, ev_ls - 8), ev_ls + 28, None, caller_name))
            if ev:
                add_evidence(EvidenceRef(**ev))

            if (u, url) not in matched_call_pairs:
                unmatched_msg = f"Unmatched frontend request: `{caller_name}` (`{loc}`) calls `{m_tag} {url}` with no matching backend route."
                cat7_unmatched.append(unmatched_msg)
                fe_unknowns.append(unmatched_msg)

        # 2 & 3: Request-to-route-to-handler connections and verified endpoint contracts
        seen_verified_routes: set[str] = set()
        for u, v, d in fe_route_edges:
            meta = d.get("metadata") or {}
            caller_s = sym_by_id.get(u)
            rsym = sym_by_id.get(v)
            handler = routes_to_handler.get(v)
            ev = d.get("evidence") or {}
            ev_fp = ev.get("file_path") or (caller_s["file_path"] if caller_s else "")
            ev_ls = int(ev.get("line_start") or (caller_s["line_start"] if caller_s else 1))
            caller_label = f"{caller_s['qualified_name']} ({ev_fp}:L{ev_ls})" if caller_s else u

            rmeta = (rsym.get("metadata") or {}) if rsym else {}
            eff_path = meta.get("effective_path") or rmeta.get("effective_path") or rmeta.get("path") or meta.get("url") or ""
            route_label = f"{rsym['name']} (path `{eff_path}`, `{rsym['file_path']}:L{rsym['line_start']}-{rsym['line_end']}`)" if rsym else v
            handler_label = f"`{handler['qualified_name']}` (`{handler['file_path']}:L{handler['line_start']}-{handler['line_end']}`)" if handler else "`unknown`"

            if d.get("status") == "verified":
                conn_stmt = f"`{caller_label}` -> `{meta.get('request_method', '')} {meta.get('url', eff_path)}` -> route {route_label} -> handler {handler_label}."
                cat3_req_handler.append(conn_stmt)
                fe_facts.append({"statement": conn_stmt, "file_path": rsym["file_path"] if rsym else ev_fp, "line_start": rsym["line_start"] if rsym else ev_ls})

                if rsym and v not in seen_verified_routes:
                    seen_verified_routes.add(v)
                    ep_details: list[str] = [f"Route `{rsym['name']}` at `{eff_path}` (`{rsym['file_path']}:L{rsym['line_start']}`) handled by {handler_label}"]
                    if v in mounted_by_route and mounted_by_route[v].get("prefix"):
                        ep_details.append(f"mounted prefix `{mounted_by_route[v]['prefix']}`")
                    req_f = rmeta.get("request_fields") or []
                    req_p = rmeta.get("request_parsing") or []
                    resp_k = rmeta.get("response_keys") or []
                    scodes = rmeta.get("status_codes") or []
                    if req_f or req_p:
                        ep_details.append(f"parses {', '.join(req_p) or 'request'} fields [{', '.join(req_f)}]" if req_f else f"parses {', '.join(req_p)}")
                    if resp_k:
                        ep_details.append(f"returns JSON keys [{', '.join(resp_k)}]")
                    if scodes:
                        ep_details.append(f"status codes {scodes}")
                    ep_stmt = " | ".join(ep_details) + "."
                    cat2_endpoints.append(ep_stmt)
                    fe_facts.append({"statement": ep_stmt, "file_path": rsym["file_path"], "line_start": rsym["line_start"]})
            else:
                reasons: list[str] = []
                if meta.get("via_helper"):
                    reasons.append(f"via helper `{meta['via_helper']}`")
                if not meta.get("method_explicit") and not meta.get("method_match"):
                    reasons.append(f"implicit `{meta.get('request_method', 'GET')}` vs backend route `{rsym['name'] if rsym else v}`")
                elif meta.get("method_explicit") and not meta.get("method_match"):
                    reasons.append(f"HTTP method mismatch (`{meta.get('request_method')}` vs `{rsym['name'] if rsym else v}`)")
                if meta.get("match_kind") and meta.get("match_kind") != "exact_path":
                    reasons.append(f"match: {meta['match_kind']}")
                if not reasons:
                    reasons.append("inferred route link")
                inf_conn = f"Frontend `{caller_label}` calls `{meta.get('url', eff_path)}` matching route {route_label} -> {handler_label} ({'; '.join(reasons)})."
                cat6_likely.append(inf_conn)
                fe_inferred.append({"statement": inf_conn, "status": "inferred", "confidence": d.get("confidence", 0.8)})

            if rsym:
                inspect_targets.append((rsym["file_path"], rsym["line_start"], min(rsym["line_end"], rsym["line_start"] + 45), None, rsym["name"]))
                add_evidence(
                    EvidenceRef(
                        file_path=rsym["file_path"],
                        line_start=rsym["line_start"],
                        line_end=rsym["line_end"],
                        symbol_name=rsym["name"],
                        snippet=rsym["signature"],
                    )
                )

        # 4: Handler -> downstream service/business-logic/database calls (ONLY reachable from matched handlers)
        matched_handler_ids = [routes_to_handler[r_id]["symbol_id"] for r_id in matched_route_ids if r_id in routes_to_handler]
        seen_hop_edges: set[tuple[str, str]] = set()
        seen_direct_db: set[str] = set()
        for h_id in matched_handler_ids:
            frontier: list[tuple[str, int]] = [(h_id, 0)]
            visited_h: set[str] = {h_id}
            while frontier:
                cur_id, depth = frontier.pop(0)
                cur_sym = sym_by_id.get(cur_id)
                if not cur_sym:
                    continue
                models_here, tables_here, _ = db_touches.get(cur_id, (set(), set(), []))
                if (models_here or tables_here) and cur_id not in seen_direct_db:
                    seen_direct_db.add(cur_id)
                    db_desc = ", ".join(
                        (["models: " + ", ".join(sorted(models_here))] if models_here else [])
                        + (["SQL tables: " + ", ".join(sorted(tables_here))] if tables_here else [])
                    )
                    db_stmt = f"`{cur_sym['qualified_name']}` (`{cur_sym['file_path']}:L{cur_sym['line_start']}-{cur_sym['line_end']}`) accesses {db_desc}."
                    cat4_handler_db.append(db_stmt)
                    fe_facts.append({"statement": db_stmt, "file_path": cur_sym["file_path"], "line_start": cur_sym["line_start"]})

                if depth >= 3:
                    continue
                for nxt_id, cd in calls_out.get(cur_id, []):
                    nxt_sym = sym_by_id.get(nxt_id)
                    if not nxt_sym or (cur_id, nxt_id) in seen_hop_edges:
                        continue
                    seen_hop_edges.add((cur_id, nxt_id))
                    m_nxt, t_nxt, _ = db_touches.get(nxt_id, (set(), set(), []))
                    nxt_meta = nxt_sym.get("metadata") or {}
                    extra_notes: list[str] = []
                    if t_nxt:
                        extra_notes.append(f"tables: {', '.join(sorted(t_nxt))}")
                    if m_nxt:
                        extra_notes.append(f"models: {', '.join(sorted(m_nxt))}")
                    if nxt_meta.get("response_keys"):
                        extra_notes.append(f"builds JSON keys: {', '.join(nxt_meta['response_keys'])}")
                    suffix = f" [{'; '.join(extra_notes)}]" if extra_notes else ""
                    hop_stmt = (
                        f"`{cur_sym['qualified_name']}` (`{cur_sym['file_path']}:L{cur_sym['line_start']}`) -> "
                        f"`{nxt_sym['qualified_name']}` (`{nxt_sym['file_path']}:L{nxt_sym['line_start']}-{nxt_sym['line_end']}`){suffix}."
                    )
                    if cd.get("status") == "verified":
                        cat4_handler_db.append(hop_stmt)
                        fe_facts.append({"statement": hop_stmt, "file_path": nxt_sym["file_path"], "line_start": nxt_sym["line_start"]})
                    else:
                        cat6_likely.append(hop_stmt)
                        fe_inferred.append({"statement": hop_stmt, "status": "inferred", "confidence": cd.get("confidence", 0.75)})
                    inspect_targets.append((nxt_sym["file_path"], nxt_sym["line_start"], min(nxt_sym["line_end"], nxt_sym["line_start"] + 40), None, nxt_sym["qualified_name"]))
                    if nxt_id not in visited_h:
                        visited_h.add(nxt_id)
                        frontier.append((nxt_id, depth + 1))

        # 5: Response processing & UI update connections
        for u, v, d in resp_edges:
            meta = d.get("metadata") or {}
            rsym = sym_by_id.get(u)
            csym = sym_by_id.get(v)
            shared = meta.get("shared_fields") or []
            cmeta = (csym.get("metadata") or {}) if csym else {}
            ui_ops = cmeta.get("ui_updates") or []
            resp_ops = cmeta.get("response_ops") or []
            r_label = meta.get("via_route") or (rsym["name"] if rsym else u)
            c_label = f"`{csym['qualified_name']}` (`{csym['file_path']}:L{csym['line_start']}-{csym['line_end']}`)" if csym else v
            details = [f"Response from `{r_label}` is consumed by {c_label} on shared JSON keys [{', '.join(shared)}]"]
            if resp_ops:
                details.append(f"parses {', '.join(resp_ops)}")
            if ui_ops:
                details.append(f"UI/DOM updates: {', '.join(ui_ops[:6])}")
            r_stmt = " | ".join(details) + "."
            if d.get("status") == "verified":
                cat5_resp_proc.append(r_stmt)
                fe_facts.append({"statement": r_stmt, "file_path": csym["file_path"] if csym else "", "line_start": csym["line_start"] if csym else 1})
            else:
                cat6_likely.append(r_stmt)
                fe_inferred.append({"statement": r_stmt, "status": "inferred", "confidence": d.get("confidence", 0.78)})

        # Also surface direct response UI handlers observed on frontend_calls_api edges if not already covered by consumes_api_response
        if not cat5_resp_proc:
            for u, v, d in fe_api_edges:
                meta = d.get("metadata") or {}
                r_handlers = meta.get("response_handlers") or []
                r_fields = meta.get("response_fields") or []
                if r_handlers or r_fields:
                    caller_s = sym_by_id.get(u)
                    c_name = caller_s["qualified_name"] if caller_s else u
                    loc = f"{caller_s['file_path']}:L{caller_s['line_start']}" if caller_s else ""
                    ui_stmt = f"`{c_name}` (`{loc}`) processes response ({', '.join(meta.get('response_ops') or ['HTTP response'])}; fields: {r_fields or ['unspecified']}) -> UI handlers: {', '.join(r_handlers[:5]) or 'none'}."
                    cat6_likely.append(ui_stmt)
                    fe_inferred.append({"statement": ui_stmt, "status": "inferred", "confidence": 0.76})

        # 8: Backend endpoints without identified frontend callers
        for r in [s for s in all_symbols if s["kind"] == "api_route"]:
            if r["symbol_id"] not in matched_route_ids:
                h = routes_to_handler.get(r["symbol_id"])
                eff_p = (r.get("metadata") or {}).get("effective_path") or (r.get("metadata") or {}).get("path") or r["name"]
                h_name = h["qualified_name"] if h else "unknown"
                msg = f"Backend endpoint `{r['name']}` (path `{eff_p}`, `{r['file_path']}:L{r['line_start']}`) -> handler `{h_name}` has no identified frontend caller."
                cat8_uncalled.append(msg)
                fe_unknowns.append(msg)

        # 9: Unsupported files, excluded secrets, and unresolved dynamic wrappers/triggers
        unsupported = [f["rel_path"] for f in all_files if f["status"] == "unsupported"]
        excluded = [f["rel_path"] for f in all_files if f["status"] == "excluded_secret"]
        skipped = [f["rel_path"] for f in all_files if f["status"] == "skipped_too_large"]
        if unsupported:
            cat9_unsupported.append(f"Unsupported binary/unparsed files ({len(unsupported)}): `{', '.join(unsupported)}`.")
        if excluded:
            cat9_unsupported.append(f"Excluded secret/sensitive files ({len(excluded)}): `{', '.join(excluded)}`.")
        if skipped:
            cat9_unsupported.append(f"Skipped oversized files ({len(skipped)}): `{', '.join(skipped)}`.")
        for s in all_symbols:
            smeta = s.get("metadata") or {}
            if smeta.get("http_wrapper") and not calls_in.get(s["symbol_id"]):
                cat9_unsupported.append(
                    f"HTTP helper wrapper `{s['qualified_name']}` (`{s['file_path']}:L{s['line_start']}`) accepts dynamic URL parameters with no resolved callers."
                )

        if not fe_api_edges and not fe_route_edges:
            fe_unknowns.append("No frontend HTTP requests (fetch, axios, XMLHttpRequest, WebSocket, or HTML forms) or backend route links were detected.")

        report = {
            "verified_frontend_requests": self._dedup_strs(cat1_requests),
            "verified_backend_endpoints": self._dedup_strs(cat2_endpoints),
            "verified_request_to_handler": self._dedup_strs(cat3_req_handler),
            "verified_handler_to_services_db": self._dedup_strs(cat4_handler_db),
            "verified_response_processing": self._dedup_strs(cat5_resp_proc),
            "likely_relationships": self._dedup_strs(cat6_likely),
            "unmatched_frontend_requests": self._dedup_strs(cat7_unmatched),
            "uncalled_backend_endpoints": self._dedup_strs(cat8_uncalled),
            "unsupported_and_unresolved": self._dedup_strs(cat9_unsupported),
        }
        return report, fe_facts, fe_inferred, self._dedup_strs(fe_unknowns), inspect_targets

    @staticmethod
    def _build_llm_packet(
        *,
        question: str,
        intent: str,
        verified_facts: list[dict[str, Any]],
        inferred_conclusions: list[dict[str, Any]],
        unknowns: list[str],
        targeted_snippets: list[str],
        fe_be_report: dict[str, list[str]] | None = None,
        lifecycle_report: dict[str, list[str]] | None = None,
    ) -> str:
        sections = [
            f"Question: {question}",
            f"Detected Investigation Intent: {intent}",
        ]
        if intent == "project_lifecycle" and lifecycle_report is not None:
            sections.extend(build_lifecycle_llm_packet(lifecycle_report))
        elif intent == "frontend_backend" and fe_be_report is not None:
            cat_titles = [
                ("1. Verified Frontend Requests", "verified_frontend_requests"),
                ("2. Verified Backend Endpoint Matches", "verified_backend_endpoints"),
                ("3. Verified Request-to-Handler Connections", "verified_request_to_handler"),
                ("4. Verified Handler-to-Service / Database Connections", "verified_handler_to_services_db"),
                ("5. Verified Response-Processing & UI Updates", "verified_response_processing"),
                ("6. Likely but Unverified Relationships", "likely_relationships"),
                ("7. Unmatched Frontend Requests", "unmatched_frontend_requests"),
                ("8. Backend Endpoints Without Identified Frontend Callers", "uncalled_backend_endpoints"),
                ("9. Unsupported Files & Unresolved Relationships", "unsupported_and_unresolved"),
            ]
            for heading, key in cat_titles:
                items = fe_be_report.get(key) or []
                sections.append(f"## {heading}\n" + ("\n".join(f"- {it}" for it in items) or "- None"))
        else:
            sections.extend(
                [
                    "## Verified Structural/Graph Facts\n" + ("\n".join(f"- {f['statement']}" for f in verified_facts[:15]) or "- None"),
                    "## Inferred Relationships/Conclusions\n" + ("\n".join(f"- {c['statement']}" for c in inferred_conclusions[:12]) or "- None"),
                    "## Known Gaps / Unknowns\n" + ("\n".join(f"- {u}" for u in unknowns) or "- None"),
                ]
            )
        sections.append("## Targeted Source & Document Slices\n" + ("\n\n".join(targeted_snippets) or "(No slices loaded)"))
        return "\n\n".join(sections)

    @staticmethod
    def _format_deterministic_markdown(
        *,
        question: str,
        intent: str,
        verified_facts: list[dict[str, Any]],
        inferred_conclusions: list[dict[str, Any]],
        unknowns: list[str],
        evidence_refs: list[EvidenceRef],
        provider_error: str = "",
        fe_be_report: dict[str, list[str]] | None = None,
        lifecycle_report: dict[str, list[str]] | None = None,
    ) -> str:
        if intent == "project_lifecycle" and lifecycle_report is not None:
            return format_lifecycle_markdown(
                report=lifecycle_report,
                evidence_refs=evidence_refs,
                provider_error=provider_error,
            )

        lines: list[str] = []
        if provider_error:
            lines.extend(["### Provider Error", f"- **Error:** {provider_error}", ""])
        lines.extend([f"### Investigation Summary (`{intent}`)", ""])

        if intent == "frontend_backend" and fe_be_report is not None:
            section_defs = [
                ("#### 1. Verified Frontend Requests", "verified_frontend_requests", "Verified"),
                ("#### 2. Verified Backend Endpoint Matches", "verified_backend_endpoints", "Verified"),
                ("#### 3. Verified Request-to-Handler Connections", "verified_request_to_handler", "Verified"),
                ("#### 4. Verified Handler-to-Service / Database Connections", "verified_handler_to_services_db", "Verified"),
                ("#### 5. Verified Response-Processing & UI Updates", "verified_response_processing", "Verified"),
                ("#### 6. Likely (Unverified / Inferred) Relationships", "likely_relationships", "INFERRED"),
                ("#### 7. Unmatched Frontend Requests", "unmatched_frontend_requests", "Unknown"),
                ("#### 8. Backend Endpoints Without Identified Frontend Callers", "uncalled_backend_endpoints", "Unknown"),
                ("#### 9. Unsupported Files & Unresolved Relationships", "unsupported_and_unresolved", "Unknown"),
            ]
            for heading, key, badge in section_defs:
                lines.append(heading)
                items = fe_be_report.get(key) or []
                if items:
                    for item in items[:15]:
                        lines.append(f"- **[{badge}]** {item}")
                else:
                    lines.append("- None identified.")
                lines.append("")

            if evidence_refs:
                lines.append("#### Cited Evidence")
                for ev in evidence_refs[:12]:
                    loc = f"{ev.file_path}"
                    if ev.line_start:
                        loc += f":L{ev.line_start}" + (f"-L{ev.line_end}" if ev.line_end and ev.line_end != ev.line_start else "")
                    elif ev.page:
                        loc += f" (page {ev.page})"
                    lines.append(f"- `{loc}`" + (f" — {ev.symbol_name}" if ev.symbol_name else ""))
            return "\n".join(lines)

        lines.append("#### Verified Facts")
        if verified_facts:
            for item in verified_facts[:12]:
                lines.append(f"- **[Verified]** {item['statement']}")
        else:
            lines.append("- No direct verified structural matches found for this query.")

        lines.append("")
        lines.append("#### Inferred Relationships & Architecture")
        if inferred_conclusions:
            for item in inferred_conclusions[:10]:
                tag = item.get("status", "inferred").upper()
                lines.append(f"- **[{tag}]** {item['statement']}")
        else:
            lines.append("- None.")

        lines.append("")
        lines.append("#### Unknowns & Limitations")
        if unknowns:
            for u in unknowns:
                lines.append(f"- **[Unknown]** {u}")
        else:
            lines.append("- No gaps flagged for the matched scope.")

        if evidence_refs:
            lines.append("")
            lines.append("#### Cited Evidence")
            for ev in evidence_refs[:8]:
                loc = f"{ev.file_path}"
                if ev.line_start:
                    loc += f":L{ev.line_start}" + (f"-L{ev.line_end}" if ev.line_end and ev.line_end != ev.line_start else "")
                elif ev.page:
                    loc += f" (page {ev.page})"
                lines.append(f"- `{loc}`" + (f" — {ev.symbol_name}" if ev.symbol_name else ""))
        return "\n".join(lines)
