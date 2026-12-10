"""Hybrid analysis pipeline: Stage 1 structural, Stage 2 semantic enrichment, and versioned snapshots."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from swi.analysis import versioning
from swi.analysis.linker import CrossFileLinker, reconstruct_logical_modules
from swi.config import SWISettings
from swi.connector.scanner import WorkspaceScanner, read_file_line_range
from swi.extractors.frameworks import detect_frameworks_and_tech
from swi.extractors.registry import ExtractorRegistry, create_default_registry
from swi.knowledge.store import KnowledgeStore
from swi.models import (
    EvidenceRef,
    ExtractionResult,
    KnowledgeClaim,
    KnowledgeDiffReport,
    ScannedFile,
    WorkspaceScanDiff,
)
from swi.providers.router import ProviderRouter


class WorkspacePipeline:
    """Coordinates scanning, incremental extraction, linking, snapshots, and enrichment."""

    def __init__(
        self,
        settings: SWISettings,
        store: KnowledgeStore,
        router: ProviderRouter,
        registry: ExtractorRegistry | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.router = router
        self.registry = registry or create_default_registry()
        self.linker = CrossFileLinker()

    def analyze_workspace(
        self,
        workspace_id: str,
        *,
        force_full: bool = False,
        run_semantic_enrichment: bool = True,
    ) -> dict[str, Any]:
        ws = self.store.get_workspace(workspace_id)
        if not ws:
            raise ValueError(f"Unknown workspace_id: {workspace_id}")

        root = Path(ws["root_path"])
        scanner = WorkspaceScanner(self.settings.privacy)
        prev_snapshot = self.store.get_latest_published_snapshot(workspace_id)
        prev_snapshot_id = prev_snapshot["snapshot_id"] if prev_snapshot else None

        job_id = self.store.create_job(workspace_id, None, stage="structural_scan", total_items=1)
        self.store.update_workspace_status(workspace_id, "analyzing")
        cand_id: int | None = None

        try:
            scanned_files, scan_warnings = scanner.scan(root)
            if prev_snapshot_id and not force_full:
                prev_hashes = self.store.get_snapshot_file_hashes(prev_snapshot_id)
                prev_file_state = self.store.get_snapshot_file_state(prev_snapshot_id)
                scan_diff = scanner.compute_diff(scanned_files, prev_hashes)
            else:
                prev_file_state = {}
                scan_diff = WorkspaceScanDiff(
                    added=[f.rel_path for f in scanned_files],
                )

            invalidation = versioning.plan_snapshot_invalidation(
                prev_snapshot=prev_snapshot,
                scanned_files=scanned_files,
                scan_diff=scan_diff,
                prev_file_state=prev_file_state,
                registry=self.registry,
                force_full=force_full,
            )

            if prev_snapshot_id is not None and not invalidation.requires_rebuild:
                self.store.update_job(
                    job_id,
                    status="completed",
                    processed=len(scanned_files),
                    total=len(scanned_files),
                    current_item="No changes detected",
                    warnings=scan_warnings,
                )
                self.store.update_workspace_status(workspace_id, "ready")
                return {
                    "snapshot_id": prev_snapshot_id,
                    "version_number": prev_snapshot["version_number"],
                    "changed": False,
                    "scan_diff": scan_diff.model_dump(),
                    "diff_report": None,
                    "validation": prev_snapshot.get("validation", {}),
                    "analysis_versions": invalidation.current_versions,
                    "version_invalidation": invalidation.to_dict(),
                }

            cand_id, cand_ver = self.store.create_candidate_snapshot(workspace_id, prev_snapshot_id)
            supported_files = [f for f in scanned_files if f.status == "supported"]
            self.store.update_job(job_id, total=max(1, len(supported_files)), processed=0, current_item="Extracting files")

            reusable_set = invalidation.reusable_files
            reused_extractions: dict[str, ExtractionResult] = (
                self.store.load_snapshot_extractions(prev_snapshot_id, reusable_set)
                if prev_snapshot_id and reusable_set and not invalidation.reextract_all
                else {}
            )

            extractions: list[ExtractionResult] = []
            extraction_warnings: list[str] = list(scan_warnings)
            file_extractor_versions: dict[str, str] = {}
            reanalyzed_count = 0
            actual_reused_count = 0

            for idx, sf in enumerate(supported_files, start=1):
                file_extractor_versions[sf.rel_path] = self.registry.effective_version_for_language(sf.language)
                if sf.rel_path in reused_extractions and sf.rel_path not in invalidation.reextract_files:
                    ext = reused_extractions[sf.rel_path]
                    actual_reused_count += 1
                else:
                    ext = self.registry.extract(sf)
                    reanalyzed_count += 1
                extractions.append(ext)
                for w in ext.warnings:
                    extraction_warnings.append(f"{sf.rel_path}: {w}")
                self.store.update_job(job_id, processed=idx, current_item=sf.rel_path)

            frameworks = detect_frameworks_and_tech(scanned_files, extractions)
            extra_edges = (
                self.linker.link(extractions)
                if (invalidation.relink or prev_snapshot_id is None)
                else self.store.load_snapshot_linker_edges(prev_snapshot_id)
            )
            logical_modules = reconstruct_logical_modules(extractions, extra_edges)

            claims = self._build_deterministic_claims(
                workspace_id=workspace_id,
                snapshot_id=cand_id,
                ws_name=ws["name"],
                scanned_files=scanned_files,
                extractions=extractions,
                frameworks=frameworks,
                logical_modules=logical_modules,
            )

            diff_report: KnowledgeDiffReport | None = None
            if prev_snapshot_id is not None:
                diff_report, carried_claims = self._compute_diff_and_invalidate(
                    workspace_id=workspace_id,
                    prev_snapshot_id=prev_snapshot_id,
                    new_snapshot_id=cand_id,
                    scan_diff=scan_diff,
                    scanned_files=scanned_files,
                    extractions=extractions,
                    extra_edges=extra_edges,
                    version_invalidated_files=invalidation.version_invalidated_files,
                    linker_rebuilt=invalidation.linker_changed,
                )
                # Merge carried-forward (valid or newly outdated) semantic claims
                existing_ids = {c.claim_id for c in claims}
                for cc in carried_claims:
                    if cc.claim_id not in existing_ids:
                        claims.append(cc)

            chunk_embeddings: dict[str, bytes] = {}
            emb_spec = self.router.config.resolve_task("embeddings")
            if emb_spec.provider != "none":
                all_chunks = [ch for ext in extractions for ch in ext.chunks]
                batch_size = 32
                for start in range(0, len(all_chunks), batch_size):
                    sub = all_chunks[start : start + batch_size]
                    try:
                        emb_resp = self.router.embed_texts(
                            workspace_id=workspace_id,
                            texts=[f"{c.file_path} {c.section or ''} {c.content}" for c in sub],
                            task_type="RETRIEVAL_DOCUMENT",
                        )
                        for ch, vec in zip(sub, emb_resp.to_numpy()):
                            chunk_embeddings[ch.chunk_id] = self.store.embedder.to_blob(vec)
                    except Exception as exc:
                        extraction_warnings.append(f"Embedding provider ({emb_spec.provider}/{emb_spec.model}) failed: {exc}")
                        break

            self.store.populate_candidate_snapshot(
                snapshot_id=cand_id,
                scanned_files=scanned_files,
                extractions=extractions,
                extra_edges=extra_edges,
                logical_modules=logical_modules,
                claims=claims,
                chunk_embeddings=chunk_embeddings or None,
                file_extractor_versions=file_extractor_versions,
            )

            lang_counts: dict[str, int] = {}
            status_counts: dict[str, int] = {}
            for sf in scanned_files:
                status_counts[sf.status] = status_counts.get(sf.status, 0) + 1
                if sf.status == "supported":
                    lang_counts[sf.language] = lang_counts.get(sf.language, 0) + 1

            summary = {
                "languages": lang_counts,
                "file_statuses": status_counts,
                "frameworks": [fw.model_dump() for fw in frameworks],
                "logical_module_count": len(logical_modules),
                "symbol_count": sum(len(e.symbols) for e in extractions),
                "reanalyzed_file_count": reanalyzed_count,
                "reused_file_count": actual_reused_count,
                "warnings_count": len(extraction_warnings),
                "embedding_provider": emb_spec.provider if chunk_embeddings else "none",
                "embedding_model": emb_spec.model if chunk_embeddings else "local-hash-256",
                "analysis_versions": invalidation.current_versions,
                "version_invalidation": invalidation.to_dict(),
            }

            validation = self.store.validate_and_publish_snapshot(
                workspace_id,
                cand_id,
                summary,
                analysis_versions=invalidation.current_versions,
            )
            if not validation.get("passed"):
                raise RuntimeError(f"Candidate snapshot validation failed: {validation.get('issues')}")

            if diff_report is not None:
                self.store.save_diff_report(diff_report)

            self.store.update_job(
                job_id,
                status="completed",
                processed=len(supported_files),
                total=len(supported_files),
                current_item="Published snapshot",
                warnings=extraction_warnings,
            )

            if run_semantic_enrichment:
                self.enrich_snapshot(workspace_id, cand_id)

            self.store.update_workspace_status(workspace_id, "ready")
            return {
                "snapshot_id": cand_id,
                "version_number": cand_ver,
                "changed": True,
                "scan_diff": scan_diff.model_dump(),
                "diff_report": diff_report.model_dump() if diff_report else None,
                "validation": validation,
                "summary": summary,
                "analysis_versions": invalidation.current_versions,
                "version_invalidation": invalidation.to_dict(),
            }
        except Exception as exc:
            if cand_id is not None:
                try:
                    self.store.mark_snapshot_failed(cand_id, str(exc))
                except Exception:
                    pass
            self.store.update_job(job_id, status="failed", error_message=str(exc))
            self.store.update_workspace_status(workspace_id, "error", str(exc))
            raise

    def enrich_snapshot(self, workspace_id: str, snapshot_id: int) -> dict[str, Any]:
        """Stage 2 progressive semantic enrichment (LLM when available, honest Unknown notice otherwise)."""
        available, reason = self.router.is_available("semantic_enrichment")
        job_id = self.store.create_job(workspace_id, snapshot_id, stage="semantic_enrichment", total_items=1)
        if not available:
            claim = KnowledgeClaim(
                claim_id=f"semantic_status::{snapshot_id}",
                workspace_id=workspace_id,
                snapshot_id=snapshot_id,
                scope_type="workspace",
                scope_id=workspace_id,
                title="Semantic Enrichment Status",
                statement=f"Deterministic structural, behavioural, and dependency analysis is complete. Deep LLM prose synthesis is pending ({reason}).",
                status="unknown",
                confidence=1.0,
                source="deterministic",
            )
            self.store.upsert_claims(snapshot_id, [claim])
            self.store.update_job(job_id, status="completed", processed=1, total=1, current_item=reason)
            return {"enriched": False, "reason": reason}

        ws = self.store.get_workspace(workspace_id)
        root = Path(ws["root_path"])
        modules = self.store.get_logical_modules(snapshot_id)
        files = {f["rel_path"]: f for f in self.store.get_files(snapshot_id)}
        symbols = self.store.get_symbols(snapshot_id)
        syms_by_file: dict[str, list[dict[str, Any]]] = {}
        for s in symbols:
            syms_by_file.setdefault(s["file_path"], []).append(s)

        batch = modules[: self.settings.background_batch_size]
        self.store.update_job(job_id, total=max(1, len(batch) + 1), processed=0, current_item="Synthesizing logical modules")
        new_claims: list[KnowledgeClaim] = []
        warnings: list[str] = []

        for idx, mod in enumerate(batch, start=1):
            context_blocks: list[str] = []
            dep_refs: list[str] = []
            ev_refs: list[EvidenceRef] = []
            for fp in mod["files"][:6]:
                fmeta = files.get(fp)
                if fmeta and fmeta.get("sha256"):
                    dep_refs.append(f"file:{fp}@{fmeta['sha256'][:12]}")
                else:
                    dep_refs.append(f"file:{fp}")
                sym_lines = [f"- {s['kind']} {s['qualified_name']} (L{s['line_start']}-{s['line_end']}): {s['signature']}" for s in syms_by_file.get(fp, [])[:10]]
                snippet = ""
                try:
                    snippet, s1, s2 = read_file_line_range(root, fp, 1, 35, self.settings.privacy)
                    ev_refs.append(EvidenceRef(file_path=fp, line_start=s1, line_end=s2, snippet=snippet[:200]))
                except Exception:
                    pass
                context_blocks.append(f"FILE: {fp}\nSymbols:\n" + ("\n".join(sym_lines) or "(none)") + f"\nHead:\n{snippet[:600]}")

            prompt = (
                f"Logical Module Candidate: {mod['name']}\n"
                f"Languages: {', '.join(mod['languages'])}\n"
                f"Context:\n\n" + "\n---\n".join(context_blocks)
            )
            try:
                enrich_schema = {
                    "type": "object",
                    "properties": {
                        "responsibility": {"type": "string"},
                        "assumptions": {"type": "string"},
                        "inconsistencies": {"type": "string"},
                    },
                    "required": ["responsibility", "assumptions", "inconsistencies"],
                }
                resp = self.router.complete(
                    workspace_id=workspace_id,
                    task="semantic_enrichment",
                    system_prompt=(
                        "You are SWI Semantic Analyzer. Explain what this logical module does, why it exists if evidenced, "
                        "key assumptions, and any doc/code mismatch. Never invent files or symbols not present in the context. "
                        'Return JSON with required string keys: {"responsibility": "...", "assumptions": "...", "inconsistencies": "..."}.'
                    ),
                    user_prompt=prompt,
                    response_json_schema=enrich_schema,
                )
                if resp:
                    parsed = resp.parsed_json
                    if not isinstance(parsed, dict) or not str(parsed.get("responsibility", "")).strip():
                        raise ValueError("Structured output missing non-empty 'responsibility' field.")
                    text = str(parsed["responsibility"]).strip()
                    assump = str(parsed.get("assumptions", "")).strip()
                    if assump and assump.lower() not in ("none", "n/a"):
                        text += f" Assumptions: {assump}"
                    incons = str(parsed.get("inconsistencies", "")).strip()
                    if incons and incons.lower() not in ("none", "n/a", ""):
                        text += f" Potential inconsistencies: {incons}"
                    new_claims.append(
                        KnowledgeClaim(
                            claim_id=f"semantic_mod::{mod['module_id']}",
                            workspace_id=workspace_id,
                            snapshot_id=snapshot_id,
                            scope_type="module",
                            scope_id=mod["module_id"],
                            title=f"Semantic Analysis: {mod['name']}",
                            statement=text,
                            status="inferred",
                            confidence=0.82,
                            dependency_refs=dep_refs,
                            evidence=ev_refs,
                            source=f"llm:{resp.provider}:{resp.model}",
                        )
                    )
            except Exception as exc:
                warnings.append(f"Module {mod['name']}: {exc}")
            self.store.update_job(job_id, processed=idx, current_item=mod["name"])

        if new_claims:
            self.store.upsert_claims(snapshot_id, new_claims)
        self.store.update_job(
            job_id,
            status="completed",
            processed=len(batch) + 1,
            total=len(batch) + 1,
            current_item="Semantic enrichment complete",
            warnings=warnings,
        )
        return {"enriched": True, "claims_added": len(new_claims), "warnings": warnings}

    def _build_deterministic_claims(
        self,
        *,
        workspace_id: str,
        snapshot_id: int,
        ws_name: str,
        scanned_files: list[ScannedFile],
        extractions: list[ExtractionResult],
        frameworks: list[Any],
        logical_modules: list[dict[str, Any]],
    ) -> list[KnowledgeClaim]:
        claims: list[KnowledgeClaim] = []
        file_sha = {f.rel_path: f.sha256 for f in scanned_files}
        supported_count = sum(1 for f in scanned_files if f.status == "supported")
        excluded_secrets = [f.rel_path for f in scanned_files if f.status == "excluded_secret"]
        unsupported = [f.rel_path for f in scanned_files if f.status == "unsupported"]
        langs = sorted({e.language for e in extractions})

        fw_names = ", ".join(fw.name for fw in frameworks) if frameworks else "None conclusively detected"
        claims.append(
            KnowledgeClaim(
                claim_id="ws_inventory",
                workspace_id=workspace_id,
                snapshot_id=snapshot_id,
                scope_type="workspace",
                scope_id=workspace_id,
                title=f"Workspace Inventory: {ws_name}",
                statement=(
                    f"Indexed {supported_count} supported files across languages [{', '.join(langs)}]. "
                    f"Detected technologies: {fw_names}. "
                    f"Privacy boundary excluded {len(excluded_secrets)} secret file(s); reported {len(unsupported)} unsupported file(s)."
                ),
                status="verified",
                confidence=1.0,
                dependency_refs=[f"file:{f.rel_path}@{f.sha256[:12]}" for f in scanned_files if f.sha256][:80],
                evidence=[ev for fw in frameworks for ev in fw.evidence[:2]][:8],
                source="deterministic",
            )
        )

        for fw in frameworks:
            claims.append(
                KnowledgeClaim(
                    claim_id=f"fw::{fw.name.lower().replace(' ', '_')}",
                    workspace_id=workspace_id,
                    snapshot_id=snapshot_id,
                    scope_type="workspace",
                    scope_id=fw.name,
                    title=f"Technology Detected: {fw.name} ({fw.category})",
                    statement=fw.usage_notes,
                    status="verified",
                    confidence=fw.confidence,
                    dependency_refs=[f"file:{ev.file_path}@{(file_sha.get(ev.file_path) or '')[:12]}" for ev in fw.evidence],
                    evidence=fw.evidence,
                    source="deterministic",
                )
            )

        for mod in logical_modules:
            claims.append(
                KnowledgeClaim(
                    claim_id=f"det_mod::{mod['module_id']}",
                    workspace_id=workspace_id,
                    snapshot_id=snapshot_id,
                    scope_type="module",
                    scope_id=mod["module_id"],
                    title=f"Logical Module: {mod['name']}",
                    statement=mod["responsibility"],
                    status="inferred",
                    confidence=mod["confidence"],
                    dependency_refs=[f"file:{fp}@{(file_sha.get(fp) or '')[:12]}" for fp in mod["files"]],
                    evidence=[EvidenceRef(**ev) for ev in mod["evidence"]],
                    source="deterministic",
                )
            )

        return claims

    def _compute_diff_and_invalidate(
        self,
        *,
        workspace_id: str,
        prev_snapshot_id: int,
        new_snapshot_id: int,
        scan_diff: WorkspaceScanDiff,
        scanned_files: list[ScannedFile],
        extractions: list[ExtractionResult],
        extra_edges: list[Any],
        version_invalidated_files: set[str] | None = None,
        linker_rebuilt: bool = False,
    ) -> tuple[KnowledgeDiffReport, list[KnowledgeClaim]]:
        prev_syms = {s["symbol_id"]: s for s in self.store.get_symbols(prev_snapshot_id)}
        new_syms = {s.symbol_id: s for ext in extractions for s in ext.symbols}

        added_syms = [{"symbol_id": sid, "name": s.name, "kind": s.kind, "file_path": s.file_path} for sid, s in new_syms.items() if sid not in prev_syms]
        removed_syms = [{"symbol_id": sid, "name": s["name"], "kind": s["kind"], "file_path": s["file_path"]} for sid, s in prev_syms.items() if sid not in new_syms]

        v_inv_set = set(version_invalidated_files or ())
        changed_files_set = set(scan_diff.modified) | v_inv_set
        modified_syms = [
            {"symbol_id": sid, "name": s.name, "kind": s.kind, "file_path": s.file_path}
            for sid, s in new_syms.items()
            if sid in prev_syms and s.file_path in changed_files_set
        ]

        def edge_sig(src: str, tgt: str, etype: str) -> tuple[str, str, str]:
            return (src, tgt, etype)

        prev_edge_rows = self.store.get_edges(prev_snapshot_id)
        prev_edge_map = {edge_sig(e["source_id"], e["target_id"], e["edge_type"]): e for e in prev_edge_rows}

        new_edges = [e for ext in extractions for e in ext.edges] + list(extra_edges)
        new_edge_map = {edge_sig(e.source_id, e.target_id, e.edge_type): e for e in new_edges}

        rel_added = [
            {"source_id": k[0], "target_id": k[1], "edge_type": k[2], "status": v.status}
            for k, v in new_edge_map.items()
            if k not in prev_edge_map
        ][:50]
        rel_removed = [
            {"source_id": k[0], "target_id": k[1], "edge_type": k[2], "status": v["status"]}
            for k, v in prev_edge_map.items()
            if k not in new_edge_map
        ][:50]

        # Identify downstream dependent files of modified/deleted files
        dirty_files = set(scan_diff.modified) | set(scan_diff.deleted)
        sym_to_file = {s.symbol_id: s.file_path for s in new_syms.values()}
        for sid, ps in prev_syms.items():
            sym_to_file.setdefault(sid, ps["file_path"])

        def edge_file(eid: str) -> str | None:
            if eid.startswith("file::"):
                return eid.split("::", 1)[1]
            return sym_to_file.get(eid)

        affected_deps: list[dict[str, Any]] = []
        outdated_docs: list[dict[str, Any]] = []
        seen_dep_files: set[str] = set()
        seen_doc_files: set[str] = set()

        for e in new_edges:
            sf = edge_file(e.source_id)
            tf = edge_file(e.target_id)
            if sf and tf and tf in dirty_files and sf not in dirty_files:
                if e.edge_type == "documents" and sf not in seen_doc_files:
                    seen_doc_files.add(sf)
                    outdated_docs.append(
                        {
                            "doc_file": sf,
                            "documented_target": tf,
                            "status": "inferred",
                            "reason": f"'{sf}' references '{tf}', which changed in this update.",
                        }
                    )
                elif sf not in seen_dep_files:
                    seen_dep_files.add(sf)
                    affected_deps.append(
                        {
                            "dependent_file": sf,
                            "changed_dependency": tf,
                            "edge_type": e.edge_type,
                            "status": e.status,
                        }
                    )

        changed_edge_files: set[str] = set()
        if linker_rebuilt or v_inv_set:
            for item in rel_added + rel_removed:
                for node_id in (item["source_id"], item["target_id"]):
                    fp = edge_file(node_id)
                    if fp:
                        changed_edge_files.add(fp)

        # Cascade invalidation over previous snapshot claims (preserving them with status='outdated')
        prev_claims = self.store.get_claims(prev_snapshot_id)
        file_sha_now = {f.rel_path: f.sha256 for f in scanned_files}
        invalidated: list[dict[str, Any]] = []
        carried_claims: list[KnowledgeClaim] = []
        impacted_paths = dirty_files | seen_dep_files | v_inv_set

        for pc in prev_claims:
            if not pc["source"].startswith("llm:") and pc["claim_id"].startswith(("ws_inventory", "fw::", "det_mod::")):
                continue
            dep_refs: list[str] = pc.get("dependency_refs", [])
            is_stale = False
            stale_reasons: list[str] = []
            for ref in dep_refs:
                if ref.startswith("file:"):
                    body = ref[5:]
                    fpath, _, old_h = body.partition("@")
                    if fpath in dirty_files:
                        is_stale = True
                        stale_reasons.append(f"source file modified/deleted: {fpath}")
                    elif fpath in v_inv_set:
                        is_stale = True
                        stale_reasons.append(f"extractor version updated for: {fpath}")
                    elif fpath in changed_edge_files:
                        is_stale = True
                        stale_reasons.append(f"dependency links changed for: {fpath}")
                    elif fpath in seen_dep_files:
                        is_stale = True
                        stale_reasons.append(f"upstream dependency changed for: {fpath}")
                    elif old_h and file_sha_now.get(fpath) and not file_sha_now[fpath].startswith(old_h):
                        is_stale = True
                        stale_reasons.append(f"content hash mismatch: {fpath}")

            ev_list = [EvidenceRef(**e) for e in pc.get("evidence", [])]
            if is_stale:
                invalidated.append(
                    {
                        "claim_id": pc["claim_id"],
                        "title": pc["title"],
                        "previous_status": pc["status"],
                        "new_status": "outdated",
                        "reasons": stale_reasons,
                    }
                )
                carried_claims.append(
                    KnowledgeClaim(
                        claim_id=pc["claim_id"],
                        workspace_id=workspace_id,
                        snapshot_id=new_snapshot_id,
                        scope_type=pc["scope_type"],
                        scope_id=pc["scope_id"],
                        title=pc["title"],
                        statement=pc["statement"],
                        status="outdated",
                        confidence=pc["confidence"],
                        dependency_refs=dep_refs,
                        evidence=ev_list,
                        source=pc["source"],
                    )
                )
            elif pc["source"].startswith("llm:"):
                carried_claims.append(
                    KnowledgeClaim(
                        claim_id=pc["claim_id"],
                        workspace_id=workspace_id,
                        snapshot_id=new_snapshot_id,
                        scope_type=pc["scope_type"],
                        scope_id=pc["scope_id"],
                        title=pc["title"],
                        statement=pc["statement"],
                        status=pc["status"],
                        confidence=pc["confidence"],
                        dependency_refs=dep_refs,
                        evidence=ev_list,
                        source=pc["source"],
                    )
                )

        uncertainties: list[str] = []
        if impacted_paths and not self.router.is_available("semantic_enrichment")[0]:
            uncertainties.append(
                f"{len(impacted_paths)} file(s) impacted; structural diffs are verified, while semantic re-interpretation requires an LLM provider."
            )
        if any(e["status"] == "inferred" for e in rel_added + rel_removed):
            uncertainties.append("Some relationship changes involve inferred cross-boundary links (frontend/doc heuristics).")

        report = KnowledgeDiffReport(
            workspace_id=workspace_id,
            from_snapshot_id=prev_snapshot_id,
            to_snapshot_id=new_snapshot_id,
            files_added=scan_diff.added,
            files_modified=scan_diff.modified,
            files_deleted=scan_diff.deleted,
            components_added=added_syms[:50],
            components_removed=removed_syms[:50],
            components_modified=modified_syms[:50],
            relationships_added=rel_added,
            relationships_removed=rel_removed,
            affected_dependencies=affected_deps[:50],
            outdated_documentation=outdated_docs,
            invalidated_conclusions=invalidated,
            uncertainties=uncertainties,
        )
        return report, carried_claims

    def check_workspace_staleness(self, workspace_id: str) -> dict[str, Any]:
        """Return version staleness status for a workspace's active published snapshot."""
        snap = self.store.get_latest_published_snapshot(workspace_id)
        return versioning.check_snapshot_staleness(snap, self.registry)

    def upgrade_stale_workspaces(
        self,
        *,
        workspace_id: str | None = None,
        run_semantic_enrichment: bool = False,
    ) -> dict[str, Any]:
        """Safely upgrade legacy or outdated workspaces via candidate validation without mutating source files."""
        targets = (
            [self.store.get_workspace(workspace_id)]
            if workspace_id is not None
            else self.store.list_workspaces()
        )
        upgraded: list[dict[str, Any]] = []
        skipped_current: list[dict[str, Any]] = []
        failed: list[dict[str, Any]] = []

        for ws in targets:
            if not ws:
                continue
            wid = ws["workspace_id"]
            root = Path(ws["root_path"])
            staleness = self.check_workspace_staleness(wid)
            if not staleness["is_stale"]:
                snap = self.store.get_latest_published_snapshot(wid)
                skipped_current.append(
                    {
                        "workspace_id": wid,
                        "root_path": ws["root_path"],
                        "snapshot_id": snap["snapshot_id"] if snap else None,
                        "version_number": snap["version_number"] if snap else None,
                    }
                )
                continue
            if not root.exists() or not root.is_dir():
                failed.append(
                    {
                        "workspace_id": wid,
                        "root_path": ws["root_path"],
                        "error": f"Workspace folder does not exist on disk: {ws['root_path']}",
                    }
                )
                continue
            try:
                res = self.analyze_workspace(
                    wid,
                    force_full=False,
                    run_semantic_enrichment=run_semantic_enrichment,
                )
                upgraded.append(
                    {
                        "workspace_id": wid,
                        "root_path": ws["root_path"],
                        "snapshot_id": res["snapshot_id"],
                        "version_number": res["version_number"],
                        "reasons": staleness["reasons"],
                    }
                )
            except Exception as exc:
                failed.append(
                    {
                        "workspace_id": wid,
                        "root_path": ws["root_path"],
                        "error": str(exc),
                    }
                )

        return {
            "upgraded": upgraded,
            "skipped_current": skipped_current,
            "failed": failed,
            "current_versions": versioning.build_analysis_versions(self.registry),
        }
