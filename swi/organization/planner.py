"""Preflight plan validation, journaled execution, interruption recovery, rollback, and verification."""

from __future__ import annotations

import ast
import os
import posixpath
import shutil
import subprocess
import sys
import uuid
from pathlib import Path, PurePosixPath
from typing import Any

from swi.analysis.pipeline import WorkspacePipeline
from swi.config import SWISettings
from swi.connector.scanner import WorkspaceScanner, _sha256_streaming, read_file_line_range
from swi.knowledge.store import KnowledgeStore
from swi.models import utc_now_iso
from swi.organization.analyzer import (
    WorkspaceOrganizationAnalyzer,
    _build_folder_tree,
    _build_py_file_index,
    _dotted_py_module,
    _rel_ref_between,
    _resolve_py_file_by_mod_path,
)
from swi.organization.models import (
    ExecutionPlan,
    ExecutionPlanItem,
    FileMoveProposal,
    JournalOperationRecord,
    OrganizationAssessment,
    OrganizationExecutionReport,
    OrganizationJournal,
    OrganizationVerificationResult,
    ReferenceUpdate,
)
from swi.providers.router import ProviderRouter


class WorkspaceOrganizationService:
    """Orchestrates organization decisions, validation, safe execution, recovery, and rollback."""

    def __init__(self, settings: SWISettings, store: KnowledgeStore, router: ProviderRouter) -> None:
        self.settings = settings
        self.store = store
        self.router = router
        self.scanner = WorkspaceScanner(settings.privacy)

    def _safe_resolve_under_root(self, root: Path, rel_path: str) -> Path:
        clean = rel_path.replace("\\", "/").strip("/")
        if not clean or clean in (".", "..") or "/../" in f"/{clean}/" or clean.startswith("../"):
            raise PermissionError(f"Unsafe relative path rejected: {rel_path}")
        candidate = (root / clean).resolve()
        try:
            candidate.relative_to(root.resolve())
        except ValueError as exc:
            raise PermissionError(f"Path escapes workspace boundary: {rel_path}") from exc
        return candidate

    def _is_forbidden_path(self, rel_path: str, allow_protected_paths: set[str] | None = None) -> str | None:
        norm = rel_path.replace("\\", "/").strip("/")
        parts = [p.lower() for p in PurePosixPath(norm).parts]
        # Never touch .git, virtual environments, caches, or secret files automatically
        if ".git" in parts or ".swi" in parts:
            return "Refusing to modify repository internals (`.git`/`.swi`)."
        for part in parts[:-1]:
            if part in {d.lower() for d in self.settings.privacy.ignored_dirs}:
                return f"Protected/ignored directory `{part}` cannot be reorganized."
        if self.scanner.is_secret_path(norm):
            return f"Secret/credential file `{norm}` is protected by privacy boundary."
        return None

    def update_proposal_decisions(
        self,
        workspace_id: str,
        assessment_id: str,
        updates: list[dict[str, Any]],
        *,
        keep_existing_structure: bool = False,
    ) -> OrganizationAssessment:
        raw = self.store.get_organization_assessment(assessment_id)
        if not raw or raw.get("workspace_id") != workspace_id:
            raise ValueError(f"Unknown organization assessment: {assessment_id}")
        assessment = OrganizationAssessment.model_validate(raw)

        ws = self.store.get_workspace(workspace_id)
        if not ws:
            raise ValueError(f"Unknown workspace_id: {workspace_id}")
        root = Path(ws["root_path"]).resolve()

        by_id = {p.move_id: p for p in assessment.proposals}
        if keep_existing_structure:
            for p in assessment.proposals:
                p.decision = "rejected"
        for upd in updates:
            mid = str(upd.get("move_id") or "")
            if mid not in by_id:
                continue
            prop = by_id[mid]
            dec = upd.get("decision")
            if dec in ("pending", "accepted", "rejected", "modified"):
                prop.decision = dec
            if "custom_destination" in upd:
                cdest = str(upd["custom_destination"] or "").replace("\\", "/").strip("/")
                if cdest:
                    prop.custom_destination = cdest
                    if prop.decision != "rejected":
                        prop.decision = "modified"
                        prop.action = "move" if cdest != prop.source_path else "keep"
                else:
                    prop.custom_destination = None

        # Refresh proposed folder tree to reflect accepted/modified/rejected choices accurately
        final_dest_map: dict[str, str] = {}
        for p in assessment.proposals:
            if p.decision == "rejected":
                final_dest_map[p.source_path] = p.source_path
            elif p.decision == "modified":
                final_dest_map[p.source_path] = p.effective_destination()
            elif p.decision in ("accepted", "pending") and p.action == "move":
                final_dest_map[p.source_path] = p.effective_destination()
            else:
                final_dest_map[p.source_path] = p.source_path

        moving_sources = {
            p.source_path
            for p in assessment.proposals
            if final_dest_map.get(p.source_path, p.source_path) != p.source_path
        }

        # Recompute all incoming and outgoing reference updates using shared snapshot graph logic
        analyzer = WorkspaceOrganizationAnalyzer(self.settings, self.store, self.router)
        analyzer.recompute_proposal_references(
            assessment,
            final_dest_map,
            root=root,
            moving_sources=moving_sources,
        )

        tree_entries: list[dict[str, Any]] = []
        file_map = {f["rel_path"]: f for f in self.store.get_files(assessment.snapshot_id)}
        for p in assessment.proposals:
            fmeta = file_map.get(p.source_path, {})
            dest = final_dest_map.get(p.source_path, p.source_path)
            tree_entries.append(
                {
                    "path": dest,
                    "role": p.logical_component,
                    "language": fmeta.get("language", ""),
                    "status": fmeta.get("status", "supported"),
                    "moved_from": p.source_path if dest != p.source_path else None,
                }
            )
        assessment.proposed_tree = _build_folder_tree(tree_entries, [], is_proposed=True)
        self.store.save_organization_assessment(assessment.assessment_id, workspace_id, assessment.snapshot_id, assessment.model_dump())
        return assessment

    def _refresh_custom_ref_updates(
        self,
        prop: FileMoveProposal,
        final_dest_map: dict[str, str],
        root: Path,
    ) -> list[ReferenceUpdate]:
        src = prop.source_path
        dst = prop.effective_destination()
        old_mod = _dotted_py_module(src)
        new_mod = _dotted_py_module(dst)
        old_stem = PurePosixPath(src).stem
        refreshed: list[ReferenceUpdate] = []
        for u in prop.references_to_update:
            nu = u.model_copy()
            if u.source_file == src:
                refreshed.append(nu)
                continue
            ref_final = final_dest_map.get(u.source_file, u.source_file)
            if u.update_kind == "python_import" and old_mod and new_mod:
                if u.old_ref.startswith(f"import {old_mod}") and "." in new_mod:
                    pkg, leaf = new_mod.rsplit(".", 1)
                    nu.new_ref = f"from {pkg} import {leaf}" if leaf == old_stem else f"import {new_mod} as {old_stem}"
                else:
                    nu.new_ref = u.old_ref.replace(old_mod, new_mod) if old_mod in u.old_ref else nu.new_ref
            elif u.update_kind in ("html_asset", "css_import", "markdown_link"):
                rel_ref = _rel_ref_between(ref_final, dst)
                nu.new_ref = rel_ref[2:] if rel_ref.startswith("./") else rel_ref
            elif u.update_kind == "js_import":
                new_rel = _rel_ref_between(ref_final, dst)
                nu.new_ref = new_rel.rsplit(".", 1)[0] if not PurePosixPath(u.old_ref).suffix and dst.endswith((".js", ".ts", ".jsx", ".tsx")) else new_rel
            elif u.update_kind == "manual_review":
                nu.new_ref = dst
            refreshed.append(nu)
        return refreshed

    def create_execution_plan(
        self,
        workspace_id: str,
        assessment_id: str,
        *,
        include_ref_updates: bool = True,
        allow_protected_move_ids: list[str] | None = None,
    ) -> ExecutionPlan:
        ws = self.store.get_workspace(workspace_id)
        if not ws:
            raise ValueError(f"Unknown workspace_id: {workspace_id}")
        raw = self.store.get_organization_assessment(assessment_id)
        if not raw or raw.get("workspace_id") != workspace_id:
            raise ValueError(f"Unknown organization assessment: {assessment_id}")
        assessment = OrganizationAssessment.model_validate(raw)

        root = Path(ws["root_path"]).resolve()
        allow_ids = set(allow_protected_move_ids or [])
        snap = self.store.get_latest_published_snapshot(workspace_id)
        snap_files = {f["rel_path"]: f for f in self.store.get_files(assessment.snapshot_id)}

        selected: list[FileMoveProposal] = [
            p
            for p in assessment.proposals
            if p.decision in ("accepted", "modified") and p.effective_destination() != p.source_path
        ]

        # Recompute exact reference updates for the actual subset of files moving in this plan
        plan_dest_map: dict[str, str] = {p.source_path: p.source_path for p in assessment.proposals}
        eligible_moving: set[str] = set()
        for p in selected:
            if self._is_forbidden_path(p.source_path) or self._is_forbidden_path(p.effective_destination()):
                continue
            if p.risk == "blocked" and p.move_id not in allow_ids:
                continue
            if p.blocked_reason and p.risk == "high" and p.move_id not in allow_ids:
                continue
            plan_dest_map[p.source_path] = p.effective_destination()
            eligible_moving.add(p.source_path)

        plan_ref_map: dict[str, list[ReferenceUpdate]] = {}
        if include_ref_updates and eligible_moving:
            work_assessment = assessment.model_copy(deep=True)
            WorkspaceOrganizationAnalyzer(self.settings, self.store, self.router).recompute_proposal_references(
                work_assessment,
                plan_dest_map,
                root=root,
                moving_sources=eligible_moving,
            )
            plan_ref_map = {p.source_path: p.references_to_update for p in work_assessment.proposals}

        items: list[ExecutionPlanItem] = []
        collisions: list[str] = []
        permission_issues: list[str] = []
        changed_since_analysis: list[str] = []
        blocked_items: list[str] = []

        if snap and snap["snapshot_id"] != assessment.snapshot_id:
            changed_since_analysis.append(
                f"Workspace snapshot advanced from V{assessment.snapshot_id} to V{snap['snapshot_id']}; re-run organization analysis first."
            )

        moving_sources = {p.source_path for p in selected}
        dest_counts: dict[str, list[str]] = {}
        manifest_files: list[dict[str, Any]] = []

        for p in selected:
            src_rel = p.source_path
            dst_rel = p.effective_destination()

            # Check blocked/protected rules
            forb_src = self._is_forbidden_path(src_rel)
            forb_dst = self._is_forbidden_path(dst_rel)
            if forb_src:
                blocked_items.append(f"{src_rel}: {forb_src}")
                continue
            if forb_dst:
                blocked_items.append(f"{dst_rel}: {forb_dst}")
                continue
            if p.risk == "blocked" and p.move_id not in allow_ids:
                blocked_items.append(f"{src_rel}: {p.blocked_reason or 'Blocked manifest/protected file (requires explicit override)'}")
                continue
            if p.blocked_reason and p.risk == "high" and p.move_id not in allow_ids:
                blocked_items.append(f"{src_rel}: {p.blocked_reason} (explicit override required)")
                continue

            try:
                src_abs = self._safe_resolve_under_root(root, src_rel)
                dst_abs = self._safe_resolve_under_root(root, dst_rel)
            except PermissionError as exc:
                permission_issues.append(str(exc))
                continue

            if not src_abs.is_file():
                changed_since_analysis.append(f"Source file no longer exists on disk: {src_rel}")
                continue

            try:
                st = src_abs.stat()
                live_sha, _, _ = _sha256_streaming(src_abs)
            except OSError as exc:
                permission_issues.append(f"Cannot read {src_rel}: {exc}")
                continue

            snap_meta = snap_files.get(src_rel) or {}
            expected_sha = snap_meta.get("sha256")
            if expected_sha and live_sha != expected_sha:
                changed_since_analysis.append(f"Source file modified since snapshot analysis: {src_rel}")
                continue
            if not expected_sha and snap_meta and (
                st.st_size != snap_meta.get("size_bytes", st.st_size)
                or st.st_mtime_ns != snap_meta.get("mtime_ns", st.st_mtime_ns)
            ):
                changed_since_analysis.append(f"Binary/unsupported file modified since snapshot analysis: {src_rel}")
                continue

            # Permission check: source parent writable (to unlink/move) and nearest existing destination ancestor writable
            if not os.access(src_abs.parent, os.W_OK):
                permission_issues.append(f"Source directory is not writable: {src_abs.parent}")
            anc = dst_abs.parent
            while not anc.exists() and anc != root and anc.parent != anc:
                anc = anc.parent
            if not os.access(anc, os.W_OK):
                permission_issues.append(f"Destination parent directory is not writable: {anc}")

            dest_counts.setdefault(dst_rel, []).append(src_rel)
            if dst_abs.exists() and dst_rel not in moving_sources:
                collisions.append(f"Destination `{dst_rel}` already exists on disk (cannot overwrite when moving `{src_rel}`).")

            # Also snapshot affected reference files into manifest (from exact plan subset ref computation)
            cand_refs = plan_ref_map.get(src_rel, p.references_to_update) if include_ref_updates else []
            ref_list = [u for u in cand_refs if u.auto_applicable] if include_ref_updates else []
            for u in ref_list:
                try:
                    r_abs = self._safe_resolve_under_root(root, u.source_file)
                    if r_abs.is_file():
                        r_sha, _, _ = _sha256_streaming(r_abs)
                        manifest_files.append({"path": u.source_file, "role": "reference_target", "sha256": r_sha})
                except Exception as exc:
                    permission_issues.append(f"Cannot validate referencer `{u.source_file}`: {exc}")

            manifest_files.append(
                {
                    "path": src_rel,
                    "destination": dst_rel,
                    "role": "move_source",
                    "sha256": live_sha,
                    "size_bytes": st.st_size,
                    "mtime_ns": st.st_mtime_ns,
                }
            )
            items.append(
                ExecutionPlanItem(
                    move_id=p.move_id,
                    source_path=src_rel,
                    destination_path=dst_rel,
                    source_sha256=live_sha,
                    source_size=st.st_size,
                    source_mtime_ns=st.st_mtime_ns,
                    decision=p.decision,
                    risk=p.risk,
                    reference_updates=ref_list,
                )
            )

        for dst_rel, srcs in dest_counts.items():
            if len(srcs) > 1:
                collisions.append(f"Multiple files target the same destination `{dst_rel}`: {', '.join(srcs)}.")

        if not selected:
            blocked_items.append("No accepted or modified file movements were selected in the proposal.")

        preflight_passed = not (collisions or permission_issues or changed_since_analysis or blocked_items or not items)
        plan = ExecutionPlan(
            plan_id=f"plan_{uuid.uuid4().hex[:12]}",
            assessment_id=assessment_id,
            workspace_id=workspace_id,
            snapshot_id=assessment.snapshot_id,
            approved_by_user=False,
            include_ref_updates=include_ref_updates,
            preflight_passed=preflight_passed,
            collisions=collisions,
            permission_issues=permission_issues,
            changed_since_analysis=changed_since_analysis,
            blocked_items=blocked_items,
            items=items,
            manifest={
                "snapshot_id": assessment.snapshot_id,
                "assessment_id": assessment_id,
                "files": manifest_files,
                "total_moves": len(items),
                "total_ref_updates": len(
                    {
                        (u.source_file, u.line_start, u.old_ref, u.new_ref)
                        for it in items
                        for u in it.reference_updates
                    }
                ),
            },
        )
        self.store.save_organization_plan(plan.plan_id, assessment_id, workspace_id, plan.model_dump())
        return plan

    def execute_plan(
        self,
        workspace_id: str,
        plan_id: str,
        *,
        approved: bool,
        run_tests: bool = False,
        _simulate_interrupt_after_op: int | None = None,
    ) -> OrganizationExecutionReport:
        """Execute an approved, preflight-validated ExecutionPlan with recovery journaling and verification."""
        if not approved:
            raise PermissionError("Explicit user approval (approved=True) is required before modifying workspace files.")

        raw_plan = self.store.get_organization_plan(plan_id)
        if not raw_plan or raw_plan.get("workspace_id") != workspace_id:
            raise ValueError(f"Unknown execution plan: {plan_id}")
        plan = ExecutionPlan.model_validate(raw_plan)

        if not plan.preflight_passed or not plan.items:
            raise ValueError("Execution plan did not pass preflight validation or contains no approved file moves.")

        ws = self.store.get_workspace(workspace_id)
        if not ws:
            raise ValueError(f"Unknown workspace_id: {workspace_id}")
        root = Path(ws["root_path"]).resolve()

        # Re-verify preflight conditions right before execution so disk changes since planning are caught
        move_sources = {it.source_path for it in plan.items}
        for it in plan.items:
            src_abs = self._safe_resolve_under_root(root, it.source_path)
            dst_abs = self._safe_resolve_under_root(root, it.destination_path)
            if not src_abs.is_file():
                raise ValueError(f"Preflight re-check failed: missing `{it.source_path}`.")
            live_sha, _, _ = _sha256_streaming(src_abs)
            if it.source_sha256 and live_sha != it.source_sha256:
                raise ValueError(f"Preflight re-check failed: `{it.source_path}` changed since plan creation.")
            if dst_abs.exists() and it.destination_path not in move_sources:
                raise ValueError(f"Preflight re-check failed: collision at `{it.destination_path}`.")

        plan.approved_by_user = True
        plan.approved_at = utc_now_iso()
        self.store.save_organization_plan(plan.plan_id, plan.assessment_id, workspace_id, plan.model_dump())

        journal_id = f"orgj_{uuid.uuid4().hex[:12]}"
        backup_dir = (self.store.db_path.parent / "org_journals" / journal_id).resolve()
        backup_dir.mkdir(parents=True, exist_ok=True)

        journal = OrganizationJournal(
            journal_id=journal_id,
            plan_id=plan.plan_id,
            workspace_id=workspace_id,
            pre_snapshot_id=plan.snapshot_id,
            status="executing",
            backup_dir=str(backup_dir),
            rollback_available=True,
        )

        # Build step-by-step journal operations before starting disk writes
        ops: list[JournalOperationRecord] = []
        op_idx = 0
        for it in plan.items:
            op_idx += 1
            ops.append(
                JournalOperationRecord(
                    op_id=f"op_{op_idx:03d}",
                    kind="move_file",
                    source_path=it.source_path,
                    destination_path=it.destination_path,
                    pre_sha256=it.source_sha256 or "",
                )
            )

        move_map = {it.source_path: it.destination_path for it in plan.items}
        ref_ops_payload: list[tuple[JournalOperationRecord, list[ReferenceUpdate]]] = []
        if plan.include_ref_updates:
            by_ref_file: dict[str, list[ReferenceUpdate]] = {}
            seen_ref_keys: set[tuple[str, int, str]] = set()
            for it in plan.items:
                for u in it.reference_updates:
                    if u.auto_applicable:
                        target_on_disk = move_map.get(u.source_file, u.source_file)
                        dedup_key = (target_on_disk, u.line_start, u.old_ref)
                        if dedup_key in seen_ref_keys:
                            continue
                        seen_ref_keys.add(dedup_key)
                        by_ref_file.setdefault(target_on_disk, []).append(u)
            for ref_disk_path, rlist in sorted(by_ref_file.items()):
                op_idx += 1
                rec = JournalOperationRecord(
                    op_id=f"op_{op_idx:03d}",
                    kind="update_ref",
                    source_path=ref_disk_path,
                    destination_path=ref_disk_path,
                )
                ops.append(rec)
                ref_ops_payload.append((rec, rlist))

        journal.operations = ops
        self.store.save_organization_journal(journal_id, plan.plan_id, workspace_id, journal.status, journal.model_dump())

        files_moved: list[dict[str, str]] = []
        references_updated: list[dict[str, Any]] = []
        failed_ops: list[dict[str, str]] = []
        completed_steps = 0

        try:
            # Phase 0: Create verifiable pre-execution backups of every moved original file before touching workspace
            for op in ops:
                if op.kind != "move_file":
                    continue
                src_abs = self._safe_resolve_under_root(root, op.source_path)
                bak_rel = f"{op.op_id}.bak"
                bak_path = backup_dir / bak_rel
                shutil.copy2(src_abs, bak_path)
                bak_sha, _, _ = _sha256_streaming(bak_path)
                if op.pre_sha256 and bak_sha != op.pre_sha256:
                    op.status = "failed"
                    op.error = f"Pre-move backup SHA-256 mismatch for `{op.source_path}`."
                    raise RuntimeError(op.error)
                op.backup_rel = bak_rel
            self.store.save_organization_journal(journal_id, plan.plan_id, workspace_id, journal.status, journal.model_dump())

            # Phase 1: Execute approved file moves sequentially with post-move hash verification
            for op in ops:
                if op.kind != "move_file":
                    continue
                if _simulate_interrupt_after_op is not None and completed_steps >= _simulate_interrupt_after_op:
                    raise RuntimeError(f"Simulated interruption after {completed_steps} completed operation(s).")

                src_abs = self._safe_resolve_under_root(root, op.source_path)
                dst_abs = self._safe_resolve_under_root(root, op.destination_path)
                dst_abs.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src_abs), str(dst_abs))
                post_sha, _, _ = _sha256_streaming(dst_abs)
                if op.pre_sha256 and post_sha != op.pre_sha256:
                    op.status = "failed"
                    op.error = f"Post-move SHA-256 mismatch ({post_sha} != {op.pre_sha256})."
                    raise RuntimeError(op.error)

                op.post_sha256 = post_sha
                op.status = "completed"
                completed_steps += 1
                files_moved.append({"from": op.source_path, "to": op.destination_path, "sha256": post_sha})
                self.store.save_organization_journal(journal_id, plan.plan_id, workspace_id, journal.status, journal.model_dump())

            # Phase 2: Apply approved reference updates (reverse line order + multi-line support + full backups)
            for rec, rlist in ref_ops_payload:
                if _simulate_interrupt_after_op is not None and completed_steps >= _simulate_interrupt_after_op:
                    raise RuntimeError(f"Simulated interruption after {completed_steps} completed operation(s).")

                target_abs = self._safe_resolve_under_root(root, rec.source_path)
                if not target_abs.is_file():
                    rec.status = "failed"
                    rec.error = f"Referencing file `{rec.source_path}` missing on disk."
                    failed_ops.append({"op_id": rec.op_id, "path": rec.source_path, "error": rec.error})
                    continue

                pre_sha, _, _ = _sha256_streaming(target_abs)
                rec.pre_sha256 = pre_sha
                bak_rel = f"{rec.op_id}.bak"
                bak_path = backup_dir / bak_rel
                shutil.copy2(target_abs, bak_path)
                rec.backup_rel = bak_rel
                self.store.save_organization_journal(journal_id, plan.plan_id, workspace_id, journal.status, journal.model_dump())

                orig_text = target_abs.read_text(encoding="utf-8", errors="replace")
                eol = "\r\n" if "\r\n" in orig_text else "\n"
                lines = orig_text.splitlines(keepends=True)
                updated_any = False

                for u in sorted(rlist, key=lambda x: (x.line_start, x.old_ref), reverse=True):
                    idx = u.line_start - 1
                    if idx < 0 or idx >= len(lines):
                        continue

                    if "\n" in u.old_ref:
                        span = u.old_ref.count("\n") + 1
                        if idx + span > len(lines):
                            continue
                        block = "".join(lines[idx : idx + span])
                        block_lf = block.replace("\r\n", "\n")
                        if u.old_ref not in block_lf:
                            continue
                        replaced_lf = block_lf.replace(u.old_ref, u.new_ref, 1)
                        if replaced_lf != block_lf:
                            replaced_raw = replaced_lf.replace("\n", eol) if eol != "\n" else replaced_lf
                            lines[idx : idx + span] = replaced_raw.splitlines(keepends=True)
                            updated_any = True
                            references_updated.append(
                                {
                                    "file": rec.source_path,
                                    "line": u.line_start,
                                    "old_ref": u.old_ref,
                                    "new_ref": u.new_ref,
                                    "kind": u.update_kind,
                                }
                            )
                    elif u.old_ref in lines[idx]:
                        ln = lines[idx]
                        replaced_ln: str | None = None
                        if u.update_kind == "markdown_link":
                            if f"]({u.old_ref})" in ln:
                                replaced_ln = ln.replace(f"]({u.old_ref})", f"]({u.new_ref})", 1)
                            elif f"]({u.old_ref}#" in ln:
                                replaced_ln = ln.replace(f"]({u.old_ref}#", f"]({u.new_ref}#", 1)
                        elif u.update_kind in ("html_asset", "css_import", "js_import"):
                            for delim_l, delim_r in (('"', '"'), ("'", "'"), ("(", ")")):
                                tok_old = f"{delim_l}{u.old_ref}{delim_r}"
                                if tok_old in ln:
                                    replaced_ln = ln.replace(tok_old, f"{delim_l}{u.new_ref}{delim_r}", 1)
                                    break
                        if replaced_ln is None:
                            new_ref_eol = u.new_ref.replace("\n", eol) if eol != "\n" else u.new_ref
                            replaced_ln = ln.replace(u.old_ref, new_ref_eol, 1)
                        if replaced_ln != ln:
                            lines[idx : idx + 1] = replaced_ln.splitlines(keepends=True)
                            updated_any = True
                            references_updated.append(
                                {
                                    "file": rec.source_path,
                                    "line": u.line_start,
                                    "old_ref": u.old_ref,
                                    "new_ref": u.new_ref,
                                    "kind": u.update_kind,
                                }
                            )

                if updated_any:
                    target_abs.write_text("".join(lines), encoding="utf-8")
                post_sha, _, _ = _sha256_streaming(target_abs)
                rec.post_sha256 = post_sha
                rec.status = "completed"
                completed_steps += 1
                self.store.save_organization_journal(journal_id, plan.plan_id, workspace_id, journal.status, journal.model_dump())

            # Phase 3: Prune source parent directories that became strictly empty from moves
            pruned_dirs: list[str] = []
            for it in plan.items:
                cur_dir = PurePosixPath(it.source_path).parent
                while cur_dir != PurePosixPath(".") and str(cur_dir):
                    dir_abs = (root / str(cur_dir)).resolve()
                    if dir_abs.is_dir() and not any(dir_abs.iterdir()):
                        dir_abs.rmdir()
                        pruned_dirs.append(cur_dir.as_posix())
                        op_idx += 1
                        journal.operations.append(
                            JournalOperationRecord(
                                op_id=f"op_{op_idx:03d}",
                                kind="prune_empty_dir",
                                source_path=cur_dir.as_posix(),
                                status="completed",
                            )
                        )
                    else:
                        break
                    cur_dir = cur_dir.parent
            if pruned_dirs:
                self.store.save_organization_journal(journal_id, plan.plan_id, workspace_id, journal.status, journal.model_dump())

        except Exception as exc:
            journal.status = "interrupted"
            journal.finished_at = utc_now_iso()
            journal.rollback_available = True
            failed_ops.append({"op_id": "journal", "path": workspace_id, "error": str(exc)})
            report = OrganizationExecutionReport(
                journal_id=journal_id,
                plan_id=plan.plan_id,
                workspace_id=workspace_id,
                status=journal.status,
                files_moved=files_moved,
                references_updated=references_updated,
                failed_operations=failed_ops,
                warnings=[
                    f"Execution interrupted: {exc}. Rollback is available to restore completed steps."
                ],
                rollback_available=True,
                non_atomic_notice=journal.non_atomic_notice,
            )
            self.store.save_organization_journal(
                journal_id,
                plan.plan_id,
                workspace_id,
                journal.status,
                journal.model_dump(),
                report.model_dump(),
            )
            return report

        # Phase 4: Post-organization verification (re-scan + diff + integrity checks)
        updated_file_hashes = {
            op.source_path: op.post_sha256
            for op in journal.operations
            if op.kind == "update_ref" and op.status == "completed" and op.post_sha256
        }
        verification = self.verify_execution(
            workspace_id,
            root,
            plan,
            run_tests=run_tests,
            updated_file_hashes=updated_file_hashes,
        )
        journal.post_snapshot_id = verification.post_scan_snapshot_id
        journal.finished_at = utc_now_iso()
        journal.rollback_available = True

        if not verification.passed:
            journal.status = "failed_validation"
        else:
            journal.status = "completed"
            # Mark originating assessment executed
            raw_assess = self.store.get_organization_assessment(plan.assessment_id)
            if raw_assess:
                raw_assess["executed"] = True
                self.store.save_organization_assessment(
                    plan.assessment_id,
                    workspace_id,
                    raw_assess.get("snapshot_id", plan.snapshot_id),
                    raw_assess,
                )

        report = OrganizationExecutionReport(
            journal_id=journal_id,
            plan_id=plan.plan_id,
            workspace_id=workspace_id,
            status=journal.status,
            files_moved=files_moved,
            references_updated=references_updated,
            structural_changes={
                "moved_count": len(files_moved),
                "references_updated_count": len(references_updated),
                "architecture_diff": verification.architecture_diff_summary,
            },
            verification=verification,
            failed_operations=failed_ops,
            warnings=verification.warnings + verification.issues,
            rollback_available=journal.rollback_available,
            non_atomic_notice=journal.non_atomic_notice,
        )
        self.store.save_organization_journal(
            journal_id,
            plan.plan_id,
            workspace_id,
            journal.status,
            journal.model_dump(),
            report.model_dump(),
        )
        return report

    def verify_execution(
        self,
        workspace_id: str,
        root: Path,
        plan: ExecutionPlan,
        *,
        run_tests: bool = False,
        updated_file_hashes: dict[str, str] | None = None,
    ) -> OrganizationVerificationResult:
        issues: list[str] = []
        warnings: list[str] = []
        files_exist_ok = True
        sha256_preserved_ok = True

        pre_routes = [s for s in self.store.get_symbols(plan.snapshot_id) if s["kind"] == "api_route"]

        for it in plan.items:
            dst_abs = self._safe_resolve_under_root(root, it.destination_path)
            src_abs = self._safe_resolve_under_root(root, it.source_path)
            if not dst_abs.is_file():
                files_exist_ok = False
                issues.append(f"Moved file missing at destination: `{it.destination_path}`.")
                continue
            if it.destination_path != it.source_path and src_abs.exists():
                files_exist_ok = False
                issues.append(f"Original source still exists unexpectedly: `{it.source_path}`.")
            live_sha, _, _ = _sha256_streaming(dst_abs)
            expected_sha = (updated_file_hashes or {}).get(it.destination_path) or it.source_sha256
            if expected_sha and live_sha != expected_sha:
                sha256_preserved_ok = False
                issues.append(f"SHA-256 checksum changed for `{it.destination_path}`.")

        # Re-scan workspace incrementally against baseline snapshot so diff stays accurate
        pipeline = WorkspacePipeline(self.settings, self.store, self.router)
        scan_res = pipeline.analyze_workspace(workspace_id, force_full=False, run_semantic_enrichment=False)
        post_sid = scan_res["snapshot_id"]
        diff_report = scan_res.get("diff_report") or {}
        validation = scan_res.get("validation") or {}

        pre_files = self.store.get_files(plan.snapshot_id)
        pre_edges = self.store.get_edges(plan.snapshot_id)
        post_files = self.store.get_files(post_sid)
        post_edges = self.store.get_edges(post_sid)
        post_routes = [s for s in self.store.get_symbols(post_sid) if s["kind"] == "api_route"]

        # Verify imports and references across moved, updated, and previously linked files
        imports_verified_ok = True
        assets_configs_ok = True
        move_map = {it.source_path: it.destination_path for it in plan.items}
        moved_sources = {it.source_path for it in plan.items}
        moved_dests = {it.destination_path for it in plan.items}
        pre_file_set = {f["rel_path"] for f in pre_files}
        post_file_set = {f["rel_path"] for f in post_files}
        pre_py_files = {f["rel_path"] for f in pre_files if f["rel_path"].endswith(".py") and f["status"] == "supported"}
        post_py_files = {f["rel_path"] for f in post_files if f["rel_path"].endswith(".py") and f["status"] == "supported"}
        exact_pre_py, _ = _build_py_file_index(pre_py_files)
        exact_post_py, _ = _build_py_file_index(post_py_files)

        if not validation.get("passed", True):
            imports_verified_ok = False
            issues.append("Post-organization snapshot validation failed: " + "; ".join(validation.get("issues") or []))

        resolved_pairs: set[tuple[str, str]] = set()
        resolved_import_lines: set[tuple[str, int]] = set()
        resolved_asset_pairs: set[tuple[str, str]] = set()
        for e in post_edges:
            if e["edge_type"] in ("imports_file", "references_file_resolved"):
                src_fp = e["source_id"].split("::", 1)[-1]
                tgt_fp = e["target_id"].split("::", 1)[-1]
                resolved_pairs.add((src_fp, tgt_fp))
                line_no = int((e.get("evidence") or {}).get("line_start", 1) or 1)
                resolved_import_lines.add((src_fp, line_no))
                if e["edge_type"] == "references_file_resolved":
                    resolved_asset_pairs.add((src_fp, tgt_fp))

        updated_sources = {
            (move_map[u.source_file] if u.source_file in move_map else u.source_file)
            for it in plan.items
            for u in it.reference_updates
            if u.auto_applicable
        }
        updated_sources |= set((updated_file_hashes or {}).keys())
        checked_post_files = moved_dests | updated_sources

        # Surface warnings for manual config/build refs that were NOT auto-updated
        for it in plan.items:
            for u in it.reference_updates:
                if not u.auto_applicable:
                    warnings.append(
                        f"Manual reference review required for `{u.source_file}:L{u.line_start}` (`{u.old_ref}` -> `{u.new_ref}`)."
                    )

        # Helper for strict Python runtime-faithful import verification (workspace root, sibling dir, or relative dot depth)
        def _py_strict_resolve(src_fp: str, mod: str, level: int, names: list[str], py_set: set[str], exact_map: dict[str, str]) -> list[str]:
            src_dir = PurePosixPath(src_fp).parent
            src_dir_str = "" if str(src_dir) in ("", ".") else src_dir.as_posix()
            targets: list[str] = []
            if level > 0:
                parent_parts = [] if not src_dir_str else src_dir_str.split("/")
                ascend = level - 1
                if ascend > len(parent_parts):
                    return []
                base_parts = parent_parts[: len(parent_parts) - ascend]
                mod_clean = mod.lstrip(".")
                tparts = base_parts + ([p for p in mod_clean.split(".") if p] if mod_clean else [])
                joined = "/".join(tparts)
                direct = _resolve_py_file_by_mod_path(joined, py_set) if joined else None
                for nm in names:
                    if nm == "*":
                        continue
                    sub_fp = _resolve_py_file_by_mod_path(f"{joined}/{nm}" if joined else nm, py_set)
                    if sub_fp and sub_fp not in targets:
                        targets.append(sub_fp)
                if direct and (not targets or direct.endswith("/__init__.py")):
                    if direct not in targets:
                        targets.append(direct)
                return targets

            if not mod:
                return []
            mod_rel = mod.replace(".", "/")
            sib_base = f"{src_dir_str}/{mod_rel}".strip("/") if src_dir_str else mod_rel
            sib_direct = _resolve_py_file_by_mod_path(sib_base, py_set) if src_dir_str else None
            root_direct = exact_map.get(mod)
            direct_fp = sib_direct or root_direct
            for nm in names:
                if nm == "*":
                    continue
                sub_fp = _resolve_py_file_by_mod_path(f"{sib_base}/{nm}", py_set) if src_dir_str else None
                if sub_fp is None:
                    sub_fp = exact_map.get(f"{mod}.{nm}")
                if sub_fp and sub_fp not in targets:
                    targets.append(sub_fp)
            if direct_fp and (not targets or direct_fp.endswith("/__init__.py")):
                if direct_fp not in targets:
                    targets.append(direct_fp)
            return targets

        # 1) Compare pre-move resolved imports/references against post-move resolved_pairs
        pre_import_pairs: list[tuple[str, str]] = []
        pre_ref_pairs: list[tuple[str, str]] = []
        pre_strict_py_pairs: set[tuple[str, str]] = set()
        for e in pre_edges:
            if not (e["source_id"].startswith("file::") and e["target_id"].startswith("file::")):
                continue
            pre_src = e["source_id"].split("::", 1)[1]
            pre_tgt = e["target_id"].split("::", 1)[1]
            if e["edge_type"] == "imports_file":
                pre_import_pairs.append((pre_src, pre_tgt))
            elif e["edge_type"] == "references_file_resolved":
                pre_ref_pairs.append((pre_src, pre_tgt))

        # Check which pre-move Python edges were strictly root/sibling/relative resolvable prior to move
        pre_files_map = {f["rel_path"]: f for f in pre_files}
        for pre_src in sorted({s for s, _ in pre_import_pairs if s.endswith(".py") and s in pre_py_files}):
            pf_pre = pre_files_map.get(pre_src) or {}
            for imp in pf_pre.get("imports") or []:
                for hit in _py_strict_resolve(
                    pre_src,
                    str(imp.get("module") or ""),
                    int(imp.get("level") or 0),
                    [str(n) for n in (imp.get("names") or [])],
                    pre_py_files,
                    exact_pre_py,
                ):
                    pre_strict_py_pairs.add((pre_src, hit))

        post_strict_py_pairs: set[tuple[str, str]] = set()
        post_py_to_check = (moved_dests & post_py_files) | (updated_sources & post_py_files) | {
            move_map.get(s, s) for s, _ in pre_import_pairs if move_map.get(s, s) in post_py_files
        }
        seen_import_issues: set[str] = set()

        def _add_import_issue(msg: str) -> None:
            nonlocal imports_verified_ok
            imports_verified_ok = False
            if msg not in seen_import_issues:
                seen_import_issues.add(msg)
                issues.append(msg)

        for py_fp in sorted(post_py_to_check):
            try:
                src_text, _, _ = read_file_line_range(root, py_fp, 1, 100000, self.settings.privacy)
                tree = ast.parse(src_text, filename=py_fp)
            except SyntaxError as exc:
                _add_import_issue(f"Syntax error in `{py_fp}:L{exc.lineno}` after reorganization: {exc.msg}")
                continue
            except Exception as exc:
                _add_import_issue(f"Cannot read `{py_fp}` for post-move verification: {exc}")
                continue

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for al in node.names:
                        hits = _py_strict_resolve(py_fp, al.name, 0, [], post_py_files, exact_post_py)
                        for h in hits:
                            post_strict_py_pairs.add((py_fp, h))
                elif isinstance(node, ast.ImportFrom):
                    if node.module == "__future__":
                        continue
                    mod = node.module or ""
                    lvl = int(node.level or 0)
                    names = [a.name for a in node.names]
                    hits = _py_strict_resolve(py_fp, mod, lvl, names, post_py_files, exact_post_py)
                    for h in hits:
                        post_strict_py_pairs.add((py_fp, h))
                    if lvl > 0 and not hits:
                        raw_txt = f"from {'.' * lvl}{mod} import {', '.join(names)}"
                        _add_import_issue(
                            f"Unresolved Python relative import in `{py_fp}:L{node.lineno}`: `{raw_txt}`."
                        )

        for pre_src, pre_tgt in pre_import_pairs:
            post_src = move_map.get(pre_src, pre_src)
            post_tgt = move_map.get(pre_tgt, pre_tgt)
            if post_src not in post_file_set or post_tgt not in post_file_set:
                continue
            if (post_src, post_tgt) not in resolved_pairs:
                _add_import_issue(
                    f"Broken dependency after reorganization: `{post_src}` no longer resolves import of `{post_tgt}`."
                )
            elif (pre_src, pre_tgt) in pre_strict_py_pairs and (post_src, post_tgt) not in post_strict_py_pairs:
                _add_import_issue(
                    f"Broken Python import path after move: `{post_src}` still imports moved `{post_tgt}` using an unreachable module path."
                )

        # 2) Check extractor syntax warnings and JS/TS relative imports (`./`, `../`)
        for pf in post_files:
            rp = pf["rel_path"]
            if pf["status"] == "supported" and rp in checked_post_files and pf.get("warnings"):
                for w in pf["warnings"]:
                    if "syntax error" in w.lower():
                        _add_import_issue(f"Syntax error in `{rp}` after reorganization: {w}")

        js_checked = checked_post_files | {
            move_map.get(s, s) for s, _ in pre_import_pairs if move_map.get(s, s) in post_file_set
        }
        js_exts = ("", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".css", ".scss", "/index.js", "/index.jsx", "/index.ts", "/index.tsx")
        for e in post_edges:
            if e["edge_type"] == "imports" and e["source_id"].startswith("file::"):
                src_fp = e["source_id"].split("::", 1)[1]
                raw_spec = e["target_id"].split("::", 1)[-1]
                line_no = int((e.get("evidence") or {}).get("line_start", 1) or 1)
                if (src_fp in checked_post_files or src_fp in js_checked) and raw_spec.startswith(("./", "../")):
                    clean_spec = raw_spec.split("?", 1)[0].split("#", 1)[0]
                    src_dir = PurePosixPath(src_fp).parent.as_posix()
                    joined = clean_spec if src_dir == "." else f"{src_dir}/{clean_spec}"
                    norm_spec = posixpath.normpath(joined).lstrip("./")
                    spec_ok = any((norm_spec + suf) in post_file_set for suf in js_exts)
                    if not spec_ok:
                        _add_import_issue(
                            f"Unresolved relative import `{raw_spec}` in `{src_fp}:L{line_no}` after move."
                        )

        # 3) Check internal asset/doc file references across moved, updated, and previously linked stationary files
        pre_moved_ref_sources = {pre_src for pre_src, pre_tgt in pre_ref_pairs if pre_tgt in moved_sources or pre_src in moved_sources}
        post_moved_ref_sources = {move_map.get(s, s) for s in pre_moved_ref_sources}
        for pre_src, pre_tgt in pre_ref_pairs:
            post_src = move_map.get(pre_src, pre_src)
            post_tgt = move_map.get(pre_tgt, pre_tgt)
            if post_src in post_file_set and post_tgt in post_file_set:
                if (post_src, post_tgt) not in resolved_asset_pairs and (post_src, post_tgt) not in resolved_pairs:
                    assets_configs_ok = False
                    issues.append(
                        f"Broken file reference after reorganization: `{post_src}` no longer resolves `{post_tgt}`."
                    )

        for e in post_edges:
            if e["edge_type"] == "references_file" and e["source_id"].startswith("file::"):
                src_fp = e["source_id"].split("::", 1)[1]
                raw_ref = (e.get("metadata") or {}).get("ref") or e["target_id"].split("::", 1)[-1]
                clean_ref = str(raw_ref).split("?", 1)[0].split("#", 1)[0]
                if not clean_ref or clean_ref.startswith(("http://", "https://", "data:", "mailto:")):
                    continue
                src_dir = PurePosixPath(src_fp).parent.as_posix()
                cand = posixpath.normpath(clean_ref if src_dir == "." else f"{src_dir}/{clean_ref}")
                root_clean = clean_ref[2:] if clean_ref.startswith("./") else clean_ref
                if cand in post_file_set or root_clean in post_file_set:
                    continue
                orig_cand = posixpath.normpath(clean_ref if src_dir == "." else f"{src_dir}/{clean_ref}")
                if (
                    src_fp in checked_post_files
                    or src_fp in post_moved_ref_sources
                    or orig_cand in pre_file_set
                    or root_clean in pre_file_set
                ):
                    assets_configs_ok = False
                    msg = f"Unresolved reference `{raw_ref}` inside `{src_fp}` after move."
                    if msg not in issues:
                        issues.append(msg)

        api_routes_ok = len(post_routes) >= len(pre_routes)
        if not api_routes_ok:
            issues.append(f"API route count dropped from {len(pre_routes)} to {len(post_routes)} after reorganization.")

        # Optional test execution check
        tests_status = "skipped"
        tests_output = ""
        has_tests = any(
            PurePosixPath(f["rel_path"]).name.startswith("test_") or PurePosixPath(f["rel_path"]).name.endswith("_test.py")
            for f in post_files
            if f["status"] == "supported"
        )
        if run_tests and has_tests:
            try:
                proc = subprocess.run(
                    [sys.executable, "-m", "pytest", "-q", "-o", "cache_dir=.swi_pytest_cache"],
                    cwd=str(root),
                    capture_output=True,
                    text=True,
                    timeout=25,
                )
                tests_output = (proc.stdout + "\n" + proc.stderr).strip()[:2000]
                if proc.returncode == 0:
                    tests_status = "passed"
                else:
                    tests_status = "failed"
                    issues.append(f"Workspace tests failed after organization (exit code {proc.returncode}).")
            except Exception as exc:
                tests_status = "failed"
                tests_output = str(exc)
                issues.append(f"Test runner execution error: {exc}")
            finally:
                cache_tmp = root / ".swi_pytest_cache"
                if cache_tmp.exists():
                    shutil.rmtree(cache_tmp, ignore_errors=True)
        elif has_tests:
            warnings.append("Tests exist in workspace (`run_tests=False`); enable post-move pytest verification if desired.")

        passed = (
            files_exist_ok
            and sha256_preserved_ok
            and imports_verified_ok
            and assets_configs_ok
            and api_routes_ok
            and validation.get("passed", True)
            and tests_status != "failed"
        )
        return OrganizationVerificationResult(
            passed=passed,
            files_exist_ok=files_exist_ok,
            sha256_preserved_ok=sha256_preserved_ok,
            imports_verified_ok=imports_verified_ok,
            api_routes_ok=api_routes_ok,
            assets_configs_ok=assets_configs_ok,
            tests_run_status=tests_status,
            tests_output=tests_output,
            post_scan_snapshot_id=post_sid,
            architecture_diff_summary={
                "files_added": diff_report.get("files_added", []),
                "files_deleted": diff_report.get("files_deleted", []),
                "components_modified": diff_report.get("components_modified", []),
                "validation": validation,
            },
            issues=issues,
            warnings=warnings,
        )

    def rollback_journal(self, workspace_id: str, journal_id: str) -> OrganizationExecutionReport:
        """Roll back completed or interrupted journal operations in reverse order and preserve backups."""
        rec = self.store.get_organization_journal(journal_id)
        if not rec:
            raise ValueError(f"Unknown organization journal: {journal_id}")
        journal = OrganizationJournal.model_validate(rec["journal"])
        if journal.workspace_id != workspace_id:
            raise ValueError(f"Journal `{journal_id}` does not belong to workspace `{workspace_id}`.")
        if journal.status == "rolled_back":
            raise ValueError(f"Journal `{journal_id}` has already been rolled back.")

        ws = self.store.get_workspace(workspace_id)
        if not ws:
            raise ValueError(f"Unknown workspace_id: {workspace_id}")
        root = Path(ws["root_path"]).resolve()
        backup_dir = Path(journal.backup_dir)

        restored_moves: list[dict[str, str]] = []
        restored_refs: list[dict[str, Any]] = []
        failed_ops: list[dict[str, str]] = []

        def _prune_empty_target_parents(rel_path: str) -> None:
            cur_dir = PurePosixPath(rel_path).parent
            while cur_dir != PurePosixPath(".") and str(cur_dir):
                cand_dir = (root / str(cur_dir)).resolve()
                if cand_dir.is_dir() and not any(cand_dir.iterdir()):
                    cand_dir.rmdir()
                else:
                    break
                cur_dir = cur_dir.parent

        # Reverse order restoration (handles completed ops AND mid-step pending/failed ops with backups)
        for op in reversed(journal.operations):
            try:
                if op.kind == "prune_empty_dir":
                    if op.status != "completed":
                        continue
                    d_abs = self._safe_resolve_under_root(root, op.source_path)
                    d_abs.mkdir(parents=True, exist_ok=True)
                    op.status = "rolled_back"
                elif op.kind == "update_ref":
                    if not op.backup_rel:
                        if op.status == "completed":
                            raise RuntimeError(f"Missing backup file for ref restore of `{op.source_path}`.")
                        continue
                    bak_path = backup_dir / op.backup_rel
                    if not bak_path.is_file():
                        if op.status == "completed":
                            raise RuntimeError(f"Backup missing on disk: {bak_path}")
                        continue
                    target_abs = self._safe_resolve_under_root(root, op.source_path)
                    shutil.copy2(bak_path, target_abs)
                    live_sha, _, _ = _sha256_streaming(target_abs)
                    if op.pre_sha256 and live_sha != op.pre_sha256:
                        raise RuntimeError(f"Rollback hash mismatch for `{op.source_path}`.")
                    op.status = "rolled_back"
                    restored_refs.append({"file": op.source_path, "restored_sha256": live_sha})
                elif op.kind == "move_file":
                    dst_abs = self._safe_resolve_under_root(root, op.destination_path)
                    src_abs = self._safe_resolve_under_root(root, op.source_path)
                    bak_path = (backup_dir / op.backup_rel) if op.backup_rel else None

                    if op.status == "completed":
                        if dst_abs.is_file():
                            dst_sha, _, _ = _sha256_streaming(dst_abs)
                            if not op.pre_sha256 or dst_sha == op.pre_sha256:
                                src_abs.parent.mkdir(parents=True, exist_ok=True)
                                shutil.move(str(dst_abs), str(src_abs))
                                live_sha, _, _ = _sha256_streaming(src_abs)
                                if op.pre_sha256 and live_sha != op.pre_sha256:
                                    raise RuntimeError(f"Rollback SHA-256 mismatch restoring `{op.source_path}`.")
                                _prune_empty_target_parents(op.destination_path)
                                op.status = "rolled_back"
                                restored_moves.append({"from": op.destination_path, "to": op.source_path, "sha256": live_sha})
                                continue
                        # Destination missing or damaged after interruption: restore original from journal backup
                        if bak_path is not None and bak_path.is_file():
                            src_abs.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(bak_path, src_abs)
                            live_sha, _, _ = _sha256_streaming(src_abs)
                            if op.pre_sha256 and live_sha != op.pre_sha256:
                                raise RuntimeError(f"Backup SHA-256 mismatch restoring `{op.source_path}`.")
                            if dst_abs.is_file():
                                dst_abs.unlink()
                            _prune_empty_target_parents(op.destination_path)
                            op.status = "rolled_back"
                            restored_moves.append({"from": f"backup:{op.backup_rel}", "to": op.source_path, "sha256": live_sha})
                            continue
                        raise RuntimeError(f"Moved file missing during rollback and no backup available: `{op.destination_path}`.")

                    elif op.status in ("failed", "pending"):
                        # Recover partial mid-move states safely without touching untouched source files
                        src_intact = False
                        if src_abs.is_file():
                            cur_src_sha, _, _ = _sha256_streaming(src_abs)
                            src_intact = (not op.pre_sha256) or (cur_src_sha == op.pre_sha256)
                        if not src_intact:
                            if dst_abs.is_file():
                                dst_sha, _, _ = _sha256_streaming(dst_abs)
                                if not op.pre_sha256 or dst_sha == op.pre_sha256:
                                    src_abs.parent.mkdir(parents=True, exist_ok=True)
                                    shutil.move(str(dst_abs), str(src_abs))
                                    live_sha, _, _ = _sha256_streaming(src_abs)
                                    _prune_empty_target_parents(op.destination_path)
                                    op.status = "rolled_back"
                                    restored_moves.append({"from": op.destination_path, "to": op.source_path, "sha256": live_sha})
                                    continue
                            if bak_path is not None and bak_path.is_file():
                                src_abs.parent.mkdir(parents=True, exist_ok=True)
                                shutil.copy2(bak_path, src_abs)
                                live_sha, _, _ = _sha256_streaming(src_abs)
                                if op.pre_sha256 and live_sha != op.pre_sha256:
                                    raise RuntimeError(f"Backup SHA-256 mismatch recovering `{op.source_path}`.")
                                if dst_abs.is_file():
                                    dst_abs.unlink()
                                _prune_empty_target_parents(op.destination_path)
                                op.status = "rolled_back"
                                restored_moves.append({"from": f"backup:{op.backup_rel}", "to": op.source_path, "sha256": live_sha})
            except Exception as exc:
                failed_ops.append({"op_id": op.op_id, "path": op.source_path, "error": str(exc)})

        journal.status = "rolled_back" if not failed_ops else "failed_validation"
        journal.finished_at = utc_now_iso()
        journal.rollback_available = bool(failed_ops)

        # Re-scan restored workspace cleanly
        pipeline = WorkspacePipeline(self.settings, self.store, self.router)
        scan_res = pipeline.analyze_workspace(workspace_id, force_full=True, run_semantic_enrichment=False)
        journal.post_snapshot_id = scan_res["snapshot_id"]

        # Clear executed flag on assessment if rollback fully succeeded
        if not failed_ops:
            raw_plan = self.store.get_organization_plan(journal.plan_id)
            if raw_plan:
                raw_assess = self.store.get_organization_assessment(raw_plan["assessment_id"])
                if raw_assess:
                    raw_assess["executed"] = False
                    self.store.save_organization_assessment(
                        raw_assess["assessment_id"],
                        workspace_id,
                        raw_assess.get("snapshot_id", journal.pre_snapshot_id),
                        raw_assess,
                    )

        report = OrganizationExecutionReport(
            journal_id=journal.journal_id,
            plan_id=journal.plan_id,
            workspace_id=workspace_id,
            status=journal.status,
            files_moved=restored_moves,
            references_updated=restored_refs,
            structural_changes={"reverted_moves": len(restored_moves), "reverted_refs": len(restored_refs), "post_snapshot_id": scan_res["snapshot_id"]},
            failed_operations=failed_ops,
            warnings=[] if not failed_ops else ["Some rollback steps reported errors; inspect failed_operations."],
            rollback_available=journal.rollback_available,
            non_atomic_notice=journal.non_atomic_notice,
        )
        self.store.save_organization_journal(
            journal.journal_id,
            journal.plan_id,
            workspace_id,
            journal.status,
            journal.model_dump(),
            report.model_dump(),
        )
        return report
