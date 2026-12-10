"""SQLite-backed hybrid persistent Knowledge System with versioned snapshots & diffs."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import networkx as nx

from swi.knowledge.vectors import LocalTextEmbedder
from swi.models import (
    EvidenceRef,
    ExtractedEdge,
    ExtractedSymbol,
    ExtractionResult,
    KnowledgeClaim,
    KnowledgeDiffReport,
    ScannedFile,
    utc_now_iso,
)


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def _workspace_id_for_path(root_path: str) -> str:
    norm = str(Path(root_path).resolve()).lower()
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:12]
    slug = Path(root_path).resolve().name.lower().replace(" ", "-")[:24] or "workspace"
    return f"{slug}-{digest}"


LEGACY_LINKER_EDGE_TYPES = {
    "imports_file",
    "references_file_resolved",
    "routes_to",
    "calls_symbol",
    "tests",
    "mounts_router",
    "frontend_calls_api",
    "frontend_calls_api_route",
    "consumes_api_response",
    "uses_model",
    "accesses_sql_table_symbol",
    "documents",
}


class KnowledgeStore:
    """Hybrid relational + FTS5 + vector + graph persistent knowledge repository."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.embedder = LocalTextEmbedder(dims=256)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS workspaces (
                    workspace_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    root_path TEXT NOT NULL UNIQUE,
                    active_snapshot_id INTEGER,
                    status TEXT NOT NULL DEFAULT 'idle',
                    last_error TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS snapshots (
                    snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
                    version_number INTEGER NOT NULL,
                    parent_snapshot_id INTEGER,
                    lifecycle_state TEXT NOT NULL,
                    summary_json TEXT NOT NULL DEFAULT '{}',
                    analysis_versions_json TEXT NOT NULL DEFAULT '{}',
                    validation_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    published_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_snapshots_ws ON snapshots(workspace_id, version_number);

                CREATE TABLE IF NOT EXISTS files (
                    snapshot_id INTEGER NOT NULL REFERENCES snapshots(snapshot_id) ON DELETE CASCADE,
                    rel_path TEXT NOT NULL,
                    abs_path TEXT NOT NULL,
                    extension TEXT NOT NULL,
                    file_kind TEXT NOT NULL,
                    language TEXT NOT NULL,
                    status TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    mtime_ns INTEGER NOT NULL DEFAULT 0,
                    sha256 TEXT,
                    line_count INTEGER NOT NULL DEFAULT 0,
                    purpose_hint TEXT NOT NULL DEFAULT '',
                    extraction_method TEXT NOT NULL DEFAULT '',
                    extractor_version TEXT NOT NULL DEFAULT '',
                    imports_json TEXT NOT NULL DEFAULT '[]',
                    exports_json TEXT NOT NULL DEFAULT '[]',
                    references_json TEXT NOT NULL DEFAULT '[]',
                    warnings_json TEXT NOT NULL DEFAULT '[]',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    PRIMARY KEY (snapshot_id, rel_path)
                );

                CREATE TABLE IF NOT EXISTS symbols (
                    snapshot_id INTEGER NOT NULL REFERENCES snapshots(snapshot_id) ON DELETE CASCADE,
                    symbol_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    qualified_name TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    language TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    line_start INTEGER NOT NULL,
                    line_end INTEGER NOT NULL,
                    signature TEXT NOT NULL DEFAULT '',
                    docstring TEXT NOT NULL DEFAULT '',
                    inputs_json TEXT NOT NULL DEFAULT '[]',
                    outputs TEXT NOT NULL DEFAULT '',
                    decorators_json TEXT NOT NULL DEFAULT '[]',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    extraction_method TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'verified',
                    PRIMARY KEY (snapshot_id, symbol_id)
                );

                CREATE INDEX IF NOT EXISTS idx_symbols_file ON symbols(snapshot_id, file_path);
                CREATE INDEX IF NOT EXISTS idx_symbols_kind ON symbols(snapshot_id, kind);

                CREATE TABLE IF NOT EXISTS edges (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    snapshot_id INTEGER NOT NULL REFERENCES snapshots(snapshot_id) ON DELETE CASCADE,
                    source_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    edge_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    evidence_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(snapshot_id, source_id);
                CREATE INDEX IF NOT EXISTS idx_edges_tgt ON edges(snapshot_id, target_id);
                CREATE INDEX IF NOT EXISTS idx_edges_type ON edges(snapshot_id, edge_type);

                CREATE TABLE IF NOT EXISTS logical_modules (
                    snapshot_id INTEGER NOT NULL REFERENCES snapshots(snapshot_id) ON DELETE CASCADE,
                    module_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    responsibility TEXT NOT NULL,
                    files_json TEXT NOT NULL,
                    languages_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    evidence_json TEXT NOT NULL,
                    dependency_modules_json TEXT NOT NULL DEFAULT '[]',
                    PRIMARY KEY (snapshot_id, module_id)
                );

                CREATE TABLE IF NOT EXISTS claims (
                    snapshot_id INTEGER NOT NULL REFERENCES snapshots(snapshot_id) ON DELETE CASCADE,
                    claim_id TEXT NOT NULL,
                    workspace_id TEXT NOT NULL,
                    scope_type TEXT NOT NULL,
                    scope_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    statement TEXT NOT NULL,
                    status TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    dependency_refs_json TEXT NOT NULL DEFAULT '[]',
                    evidence_json TEXT NOT NULL DEFAULT '[]',
                    source TEXT NOT NULL DEFAULT 'deterministic',
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (snapshot_id, claim_id)
                );

                CREATE INDEX IF NOT EXISTS idx_claims_scope ON claims(snapshot_id, scope_type, scope_id);

                CREATE TABLE IF NOT EXISTS chunks (
                    snapshot_id INTEGER NOT NULL REFERENCES snapshots(snapshot_id) ON DELETE CASCADE,
                    chunk_id TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    line_start INTEGER,
                    line_end INTEGER,
                    page INTEGER,
                    section TEXT,
                    symbol_id TEXT,
                    content TEXT NOT NULL,
                    embedding_blob BLOB,
                    PRIMARY KEY (snapshot_id, chunk_id)
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    snapshot_id UNINDEXED,
                    chunk_id UNINDEXED,
                    file_path,
                    section,
                    content
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS symbols_fts USING fts5(
                    snapshot_id UNINDEXED,
                    symbol_id UNINDEXED,
                    name,
                    qualified_name,
                    kind,
                    file_path,
                    signature,
                    docstring
                );

                CREATE TABLE IF NOT EXISTS snapshot_diffs (
                    diff_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
                    from_snapshot_id INTEGER,
                    to_snapshot_id INTEGER NOT NULL,
                    report_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS analysis_jobs (
                    job_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
                    snapshot_id INTEGER,
                    stage TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress_pct REAL NOT NULL DEFAULT 0.0,
                    processed_items INTEGER NOT NULL DEFAULT 0,
                    total_items INTEGER NOT NULL DEFAULT 0,
                    current_item TEXT NOT NULL DEFAULT '',
                    warnings_json TEXT NOT NULL DEFAULT '[]',
                    error_message TEXT NOT NULL DEFAULT '',
                    started_at TEXT NOT NULL,
                    finished_at TEXT
                );

                CREATE TABLE IF NOT EXISTS llm_usage_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workspace_id TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    latency_ms INTEGER NOT NULL DEFAULT 0,
                    success INTEGER NOT NULL DEFAULT 1,
                    error_message TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS qa_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workspace_id TEXT NOT NULL,
                    snapshot_id INTEGER,
                    question TEXT NOT NULL,
                    answer_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS organization_assessments (
                    assessment_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
                    snapshot_id INTEGER NOT NULL,
                    assessment_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_org_assess_ws ON organization_assessments(workspace_id, created_at);

                CREATE TABLE IF NOT EXISTS organization_plans (
                    plan_id TEXT PRIMARY KEY,
                    assessment_id TEXT NOT NULL,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
                    plan_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_org_plans_ws ON organization_plans(workspace_id, updated_at);

                CREATE TABLE IF NOT EXISTS organization_journals (
                    journal_id TEXT PRIMARY KEY,
                    plan_id TEXT NOT NULL,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
                    status TEXT NOT NULL,
                    journal_json TEXT NOT NULL,
                    report_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_org_journals_ws ON organization_journals(workspace_id, created_at);

                CREATE TABLE IF NOT EXISTS qa_explanations (
                    explanation_id TEXT PRIMARY KEY,
                    qa_id INTEGER NOT NULL,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
                    snapshot_id INTEGER,
                    parent_explanation_id TEXT,
                    action TEXT NOT NULL,
                    style TEXT NOT NULL,
                    status TEXT NOT NULL,
                    provider_used TEXT NOT NULL,
                    model_used TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_qa_explanations_qa ON qa_explanations(workspace_id, qa_id, created_at);
                """
            )
            self._ensure_column(conn, "snapshots", "analysis_versions_json", "TEXT NOT NULL DEFAULT '{}'")
            self._ensure_column(conn, "files", "extractor_version", "TEXT NOT NULL DEFAULT ''")

    @staticmethod
    def _ensure_column(conn: sqlite3.Connection, table: str, column: str, ddl_type: str) -> None:
        cols = {str(r["name"]) for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl_type}")

    # ------------------------------------------------------------------
    # Workspace management
    # ------------------------------------------------------------------
    def register_workspace(self, root_path: Path, name: str | None = None) -> dict[str, Any]:
        resolved = str(Path(root_path).resolve())
        ws_id = _workspace_id_for_path(resolved)
        ws_name = name or Path(resolved).name or ws_id
        now = utc_now_iso()
        with self._connect() as conn:
            existing = conn.execute("SELECT * FROM workspaces WHERE root_path = ?", (resolved,)).fetchone()
            if existing:
                return dict(existing)
            conn.execute(
                """
                INSERT INTO workspaces (workspace_id, name, root_path, status, created_at, updated_at)
                VALUES (?, ?, ?, 'registered', ?, ?)
                """,
                (ws_id, ws_name, resolved, now, now),
            )
            row = conn.execute("SELECT * FROM workspaces WHERE workspace_id = ?", (ws_id,)).fetchone()
            return dict(row)

    def list_workspaces(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM workspaces ORDER BY updated_at DESC").fetchall()
            return [dict(r) for r in rows]

    def get_workspace(self, workspace_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM workspaces WHERE workspace_id = ?", (workspace_id,)).fetchone()
            return dict(row) if row else None

    def update_workspace_status(self, workspace_id: str, status: str, error: str = "") -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE workspaces SET status = ?, last_error = ?, updated_at = ? WHERE workspace_id = ?",
                (status, error, utc_now_iso(), workspace_id),
            )

    # ------------------------------------------------------------------
    # Jobs & Usage logs
    # ------------------------------------------------------------------
    def create_job(self, workspace_id: str, snapshot_id: int | None, stage: str, total_items: int = 0) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO analysis_jobs (workspace_id, snapshot_id, stage, status, total_items, started_at)
                VALUES (?, ?, ?, 'running', ?, ?)
                """,
                (workspace_id, snapshot_id, stage, total_items, utc_now_iso()),
            )
            return int(cur.lastrowid)

    def update_job(
        self,
        job_id: int,
        *,
        status: str | None = None,
        processed: int | None = None,
        total: int | None = None,
        current_item: str | None = None,
        warnings: list[str] | None = None,
        error_message: str | None = None,
    ) -> None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM analysis_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not row:
                return
            proc = processed if processed is not None else row["processed_items"]
            tot = total if total is not None else row["total_items"]
            pct = round((proc / tot) * 100.0, 1) if tot > 0 else (100.0 if status == "completed" else 0.0)
            st = status or row["status"]
            fin = utc_now_iso() if st in ("completed", "failed") else row["finished_at"]
            conn.execute(
                """
                UPDATE analysis_jobs
                SET status = ?, processed_items = ?, total_items = ?, progress_pct = ?,
                    current_item = ?, warnings_json = ?, error_message = ?, finished_at = ?
                WHERE job_id = ?
                """,
                (
                    st,
                    proc,
                    tot,
                    pct,
                    current_item if current_item is not None else row["current_item"],
                    _json_dumps(warnings) if warnings is not None else row["warnings_json"],
                    error_message if error_message is not None else row["error_message"],
                    fin,
                    job_id,
                ),
            )

    def get_latest_jobs(self, workspace_id: str, limit: int = 10) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM analysis_jobs WHERE workspace_id = ? ORDER BY job_id DESC LIMIT ?",
                (workspace_id, limit),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["warnings"] = json.loads(d.pop("warnings_json") or "[]")
                out.append(d)
            return out

    def log_llm_usage(
        self,
        workspace_id: str,
        task_type: str,
        provider: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: int,
        success: bool = True,
        error_message: str = "",
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO llm_usage_logs
                (workspace_id, task_type, provider, model, prompt_tokens, completion_tokens, total_tokens, latency_ms, success, error_message, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    workspace_id,
                    task_type,
                    provider,
                    model,
                    prompt_tokens,
                    completion_tokens,
                    prompt_tokens + completion_tokens,
                    latency_ms,
                    1 if success else 0,
                    error_message,
                    utc_now_iso(),
                ),
            )

    def get_usage_summary(self, workspace_id: str | None = None) -> dict[str, Any]:
        with self._connect() as conn:
            if workspace_id:
                row = conn.execute(
                    """
                    SELECT COUNT(*) as calls,
                           COALESCE(SUM(prompt_tokens), 0) as prompt_tokens,
                           COALESCE(SUM(completion_tokens), 0) as completion_tokens,
                           COALESCE(SUM(total_tokens), 0) as total_tokens
                    FROM llm_usage_logs WHERE workspace_id = ?
                    """,
                    (workspace_id,),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT COUNT(*) as calls,
                           COALESCE(SUM(prompt_tokens), 0) as prompt_tokens,
                           COALESCE(SUM(completion_tokens), 0) as completion_tokens,
                           COALESCE(SUM(total_tokens), 0) as total_tokens
                    FROM llm_usage_logs
                    """
                ).fetchone()
            return dict(row) if row else {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    # ------------------------------------------------------------------
    # Snapshot Lifecycle (Candidate -> Validated -> Published)
    # ------------------------------------------------------------------
    def create_candidate_snapshot(self, workspace_id: str, parent_snapshot_id: int | None) -> tuple[int, int]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(version_number), 0) as max_v FROM snapshots WHERE workspace_id = ?",
                (workspace_id,),
            ).fetchone()
            next_ver = int(row["max_v"]) + 1
            cur = conn.execute(
                """
                INSERT INTO snapshots (workspace_id, version_number, parent_snapshot_id, lifecycle_state, created_at)
                VALUES (?, ?, ?, 'candidate', ?)
                """,
                (workspace_id, next_ver, parent_snapshot_id, utc_now_iso()),
            )
            return int(cur.lastrowid), next_ver

    def get_latest_published_snapshot(self, workspace_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            ws = conn.execute("SELECT active_snapshot_id FROM workspaces WHERE workspace_id = ?", (workspace_id,)).fetchone()
            if ws and ws["active_snapshot_id"]:
                row = conn.execute("SELECT * FROM snapshots WHERE snapshot_id = ?", (ws["active_snapshot_id"],)).fetchone()
                if row:
                    return self._hydrate_snapshot_row(row)
            row = conn.execute(
                """
                SELECT * FROM snapshots
                WHERE workspace_id = ? AND lifecycle_state = 'published'
                ORDER BY version_number DESC LIMIT 1
                """,
                (workspace_id,),
            ).fetchone()
            return self._hydrate_snapshot_row(row) if row else None

    def list_snapshots(self, workspace_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM snapshots WHERE workspace_id = ? ORDER BY version_number DESC",
                (workspace_id,),
            ).fetchall()
            return [self._hydrate_snapshot_row(r) for r in rows]

    @staticmethod
    def _hydrate_snapshot_row(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["summary"] = json.loads(d.pop("summary_json") or "{}")
        raw_versions = json.loads(d.pop("analysis_versions_json", "{}") or "{}")
        if not raw_versions and isinstance(d["summary"], dict):
            raw_versions = d["summary"].get("analysis_versions") or {}
        d["analysis_versions"] = raw_versions if isinstance(raw_versions, dict) else {}
        d["validation"] = json.loads(d.pop("validation_json") or "{}")
        return d

    def get_snapshot_file_hashes(self, snapshot_id: int) -> dict[str, tuple[str | None, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT rel_path, sha256, status FROM files WHERE snapshot_id = ?",
                (snapshot_id,),
            ).fetchall()
            return {r["rel_path"]: (r["sha256"], r["status"]) for r in rows}

    def get_snapshot_file_state(self, snapshot_id: int) -> dict[str, dict[str, Any]]:
        """Return per-file hash, status, classification, and extractor version for invalidation checks."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT rel_path, sha256, status, language, file_kind, extraction_method, extractor_version
                FROM files WHERE snapshot_id = ?
                """,
                (snapshot_id,),
            ).fetchall()
            return {
                r["rel_path"]: {
                    "sha256": r["sha256"],
                    "status": r["status"],
                    "language": r["language"],
                    "file_kind": r["file_kind"],
                    "extraction_method": r["extraction_method"],
                    "extractor_version": r["extractor_version"] or "",
                }
                for r in rows
            }

    def load_snapshot_extractions(
        self,
        snapshot_id: int,
        paths: set[str] | None = None,
        *,
        include_linker_edges: bool = False,
    ) -> dict[str, ExtractionResult]:
        """Reconstruct ExtractionResult records from a previous snapshot for unchanged files."""
        with self._connect() as conn:
            file_rows = conn.execute("SELECT * FROM files WHERE snapshot_id = ?", (snapshot_id,)).fetchall()
            sym_rows = conn.execute("SELECT * FROM symbols WHERE snapshot_id = ?", (snapshot_id,)).fetchall()
            edge_rows = conn.execute("SELECT * FROM edges WHERE snapshot_id = ?", (snapshot_id,)).fetchall()
            chunk_rows = conn.execute("SELECT * FROM chunks WHERE snapshot_id = ?", (snapshot_id,)).fetchall()

        syms_by_file: dict[str, list[ExtractedSymbol]] = {}
        for sr in sym_rows:
            if paths is not None and sr["file_path"] not in paths:
                continue
            syms_by_file.setdefault(sr["file_path"], []).append(
                ExtractedSymbol(
                    symbol_id=sr["symbol_id"],
                    name=sr["name"],
                    qualified_name=sr["qualified_name"],
                    kind=sr["kind"],
                    language=sr["language"],
                    file_path=sr["file_path"],
                    line_start=sr["line_start"],
                    line_end=sr["line_end"],
                    signature=sr["signature"],
                    docstring=sr["docstring"],
                    inputs=json.loads(sr["inputs_json"]),
                    outputs=sr["outputs"],
                    decorators=json.loads(sr["decorators_json"]),
                    metadata=json.loads(sr["metadata_json"]),
                    extraction_method=sr["extraction_method"],
                    status=sr["status"],
                )
            )

        edges_by_file: dict[str, list[ExtractedEdge]] = {}
        for er in edge_rows:
            meta = json.loads(er["metadata_json"] or "{}")
            is_linker_edge = meta.get("_swi_stage") == "linker" or (
                not meta.get("_swi_stage") and er["edge_type"] in LEGACY_LINKER_EDGE_TYPES
            )
            if not include_linker_edges and is_linker_edge:
                continue
            ev = EvidenceRef(**json.loads(er["evidence_json"]))
            if paths is not None and ev.file_path not in paths:
                continue
            edges_by_file.setdefault(ev.file_path, []).append(
                ExtractedEdge(
                    source_id=er["source_id"],
                    target_id=er["target_id"],
                    edge_type=er["edge_type"],
                    status=er["status"],
                    confidence=er["confidence"],
                    evidence=ev,
                    metadata=meta,
                )
            )

        from swi.models import TextChunk

        chunks_by_file: dict[str, list[TextChunk]] = {}
        for cr in chunk_rows:
            if paths is not None and cr["file_path"] not in paths:
                continue
            chunks_by_file.setdefault(cr["file_path"], []).append(
                TextChunk(
                    chunk_id=cr["chunk_id"],
                    file_path=cr["file_path"],
                    line_start=cr["line_start"],
                    line_end=cr["line_end"],
                    page=cr["page"],
                    section=cr["section"],
                    symbol_id=cr["symbol_id"],
                    content=cr["content"],
                )
            )

        results: dict[str, ExtractionResult] = {}
        for fr in file_rows:
            rp = fr["rel_path"]
            if paths is not None and rp not in paths:
                continue
            if fr["status"] != "supported":
                continue
            results[rp] = ExtractionResult(
                file_path=rp,
                language=fr["language"],
                purpose_hint=fr["purpose_hint"],
                extraction_method=fr["extraction_method"],
                imports=json.loads(fr["imports_json"]),
                exports=json.loads(fr["exports_json"]),
                references=json.loads(fr["references_json"]),
                symbols=syms_by_file.get(rp, []),
                edges=edges_by_file.get(rp, []),
                chunks=chunks_by_file.get(rp, []),
                warnings=json.loads(fr["warnings_json"]),
                metadata=json.loads(fr["metadata_json"]),
            )
        return results

    def load_snapshot_linker_edges(self, snapshot_id: int) -> list[ExtractedEdge]:
        """Load cross-file linker edges stored in a published snapshot."""
        with self._connect() as conn:
            edge_rows = conn.execute("SELECT * FROM edges WHERE snapshot_id = ?", (snapshot_id,)).fetchall()
        out: list[ExtractedEdge] = []
        for er in edge_rows:
            meta = json.loads(er["metadata_json"] or "{}")
            is_linker_edge = meta.get("_swi_stage") == "linker" or (
                not meta.get("_swi_stage") and er["edge_type"] in LEGACY_LINKER_EDGE_TYPES
            )
            if not is_linker_edge:
                continue
            clean_meta = {k: v for k, v in meta.items() if k != "_swi_stage"}
            out.append(
                ExtractedEdge(
                    source_id=er["source_id"],
                    target_id=er["target_id"],
                    edge_type=er["edge_type"],
                    status=er["status"],
                    confidence=er["confidence"],
                    evidence=EvidenceRef(**json.loads(er["evidence_json"])),
                    metadata=clean_meta,
                )
            )
        return out

    def populate_candidate_snapshot(
        self,
        snapshot_id: int,
        scanned_files: list[ScannedFile],
        extractions: list[ExtractionResult],
        extra_edges: list[ExtractedEdge],
        logical_modules: list[dict[str, Any]],
        claims: list[KnowledgeClaim],
        chunk_embeddings: dict[str, bytes] | None = None,
        file_extractor_versions: dict[str, str] | None = None,
    ) -> None:
        ext_map = {e.file_path: e for e in extractions}
        fvers = file_extractor_versions or {}
        with self._connect() as conn:
            for sf in scanned_files:
                ext = ext_map.get(sf.rel_path)
                conn.execute(
                    """
                    INSERT INTO files (
                        snapshot_id, rel_path, abs_path, extension, file_kind, language, status, reason,
                        size_bytes, mtime_ns, sha256, line_count, purpose_hint, extraction_method,
                        extractor_version, imports_json, exports_json, references_json, warnings_json, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        snapshot_id,
                        sf.rel_path,
                        sf.abs_path,
                        sf.extension,
                        sf.file_kind,
                        sf.language,
                        sf.status,
                        sf.reason,
                        sf.size_bytes,
                        sf.mtime_ns,
                        sf.sha256,
                        sf.line_count,
                        ext.purpose_hint if ext else "",
                        ext.extraction_method if ext else "",
                        fvers.get(sf.rel_path, ""),
                        _json_dumps(ext.imports if ext else []),
                        _json_dumps(ext.exports if ext else []),
                        _json_dumps(ext.references if ext else []),
                        _json_dumps(ext.warnings if ext else []),
                        _json_dumps(ext.metadata if ext else {}),
                    ),
                )

            seen_sym_ids: set[str] = set()
            for ext in extractions:
                for sym in ext.symbols:
                    sid = sym.symbol_id
                    if sid in seen_sym_ids:
                        continue
                    seen_sym_ids.add(sid)
                    conn.execute(
                        """
                        INSERT INTO symbols (
                            snapshot_id, symbol_id, name, qualified_name, kind, language, file_path,
                            line_start, line_end, signature, docstring, inputs_json, outputs,
                            decorators_json, metadata_json, extraction_method, status
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            snapshot_id,
                            sid,
                            sym.name,
                            sym.qualified_name,
                            sym.kind,
                            sym.language,
                            sym.file_path,
                            sym.line_start,
                            sym.line_end,
                            sym.signature,
                            sym.docstring,
                            _json_dumps(sym.inputs),
                            sym.outputs,
                            _json_dumps(sym.decorators),
                            _json_dumps(sym.metadata),
                            sym.extraction_method,
                            sym.status,
                        ),
                    )
                    conn.execute(
                        """
                        INSERT INTO symbols_fts (
                            snapshot_id, symbol_id, name, qualified_name, kind, file_path, signature, docstring
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            snapshot_id,
                            sid,
                            sym.name,
                            sym.qualified_name,
                            sym.kind,
                            sym.file_path,
                            sym.signature,
                            sym.docstring,
                        ),
                    )

                for ch in ext.chunks:
                    if chunk_embeddings and ch.chunk_id in chunk_embeddings:
                        emb = chunk_embeddings[ch.chunk_id]
                    else:
                        emb = self.embedder.to_blob(self.embedder.embed(f"{ch.file_path} {ch.section or ''} {ch.content}"))
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO chunks (
                            snapshot_id, chunk_id, file_path, line_start, line_end, page, section, symbol_id, content, embedding_blob
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            snapshot_id,
                            ch.chunk_id,
                            ch.file_path,
                            ch.line_start,
                            ch.line_end,
                            ch.page,
                            ch.section,
                            ch.symbol_id,
                            ch.content,
                            emb,
                        ),
                    )
                    conn.execute(
                        """
                        INSERT INTO chunks_fts (snapshot_id, chunk_id, file_path, section, content)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (snapshot_id, ch.chunk_id, ch.file_path, ch.section or "", ch.content),
                    )

            tagged_edges = [
                (e, e.metadata) for ext in extractions for e in ext.edges
            ] + [
                (e, {**e.metadata, "_swi_stage": "linker"}) for e in extra_edges
            ]
            for edge, meta_payload in tagged_edges:
                conn.execute(
                    """
                    INSERT INTO edges (snapshot_id, source_id, target_id, edge_type, status, confidence, evidence_json, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        snapshot_id,
                        edge.source_id,
                        edge.target_id,
                        edge.edge_type,
                        edge.status,
                        edge.confidence,
                        edge.evidence.model_dump_json(),
                        _json_dumps(meta_payload),
                    ),
                )

            for mod in logical_modules:
                conn.execute(
                    """
                    INSERT INTO logical_modules (
                        snapshot_id, module_id, name, responsibility, files_json, languages_json,
                        status, confidence, evidence_json, dependency_modules_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        snapshot_id,
                        mod["module_id"],
                        mod["name"],
                        mod["responsibility"],
                        _json_dumps(mod["files"]),
                        _json_dumps(mod["languages"]),
                        mod["status"],
                        mod["confidence"],
                        _json_dumps(mod["evidence"]),
                        _json_dumps(mod.get("dependency_modules", [])),
                    ),
                )

            for claim in claims:
                self._insert_claim(conn, snapshot_id, claim)

    @staticmethod
    def _insert_claim(conn: sqlite3.Connection, snapshot_id: int, claim: KnowledgeClaim) -> None:
        conn.execute(
            """
            INSERT OR REPLACE INTO claims (
                snapshot_id, claim_id, workspace_id, scope_type, scope_id, title, statement,
                status, confidence, dependency_refs_json, evidence_json, source, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                snapshot_id,
                claim.claim_id,
                claim.workspace_id,
                claim.scope_type,
                claim.scope_id,
                claim.title,
                claim.statement,
                claim.status,
                claim.confidence,
                _json_dumps(claim.dependency_refs),
                _json_dumps([e.model_dump() for e in claim.evidence]),
                claim.source,
                claim.created_at,
            ),
        )

    def upsert_claims(self, snapshot_id: int, claims: list[KnowledgeClaim]) -> None:
        with self._connect() as conn:
            for claim in claims:
                self._insert_claim(conn, snapshot_id, claim)

    def mark_snapshot_failed(self, snapshot_id: int, error_message: str = "") -> None:
        """Mark an un-published candidate snapshot as failed without changing active_snapshot_id."""
        with self._connect() as conn:
            validation = {
                "passed": False,
                "issues": [error_message] if error_message else ["Analysis failed before publication"],
                "validated_at": utc_now_iso(),
            }
            conn.execute(
                """
                UPDATE snapshots
                SET lifecycle_state = 'failed', validation_json = ?
                WHERE snapshot_id = ? AND lifecycle_state = 'candidate'
                """,
                (_json_dumps(validation), snapshot_id),
            )

    def validate_and_publish_snapshot(
        self,
        workspace_id: str,
        snapshot_id: int,
        summary: dict[str, Any],
        analysis_versions: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Validate candidate snapshot integrity before atomically switching active_snapshot_id."""
        versions_payload = (
            analysis_versions
            if analysis_versions is not None
            else (summary.get("analysis_versions") if isinstance(summary, dict) else {}) or {}
        )
        with self._connect() as conn:
            counts = conn.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM files WHERE snapshot_id = ?) AS files_total,
                    (SELECT COUNT(*) FROM files WHERE snapshot_id = ? AND status = 'supported') AS files_supported,
                    (SELECT COUNT(*) FROM symbols WHERE snapshot_id = ?) AS symbols_total,
                    (SELECT COUNT(*) FROM edges WHERE snapshot_id = ?) AS edges_total,
                    (SELECT COUNT(*) FROM claims WHERE snapshot_id = ?) AS claims_total
                """,
                (snapshot_id, snapshot_id, snapshot_id, snapshot_id, snapshot_id),
            ).fetchone()
            orphan_symbols = conn.execute(
                """
                SELECT COUNT(*) as cnt FROM symbols s
                LEFT JOIN files f ON s.snapshot_id = f.snapshot_id AND s.file_path = f.rel_path
                WHERE s.snapshot_id = ? AND f.rel_path IS NULL
                """,
                (snapshot_id,),
            ).fetchone()["cnt"]

            issues: list[str] = []
            if orphan_symbols > 0:
                issues.append(f"{orphan_symbols} symbol(s) reference missing files")

            passed = len(issues) == 0
            validation = {
                "passed": passed,
                "issues": issues,
                "counts": dict(counts),
                "validated_at": utc_now_iso(),
            }
            if not passed:
                conn.execute(
                    "UPDATE snapshots SET lifecycle_state = 'failed', validation_json = ? WHERE snapshot_id = ?",
                    (_json_dumps(validation), snapshot_id),
                )
                return validation

            now = utc_now_iso()
            conn.execute(
                """
                UPDATE snapshots
                SET lifecycle_state = 'published', summary_json = ?, analysis_versions_json = ?, validation_json = ?, published_at = ?
                WHERE snapshot_id = ?
                """,
                (_json_dumps(summary), _json_dumps(versions_payload), _json_dumps(validation), now, snapshot_id),
            )
            conn.execute(
                "UPDATE workspaces SET active_snapshot_id = ?, updated_at = ? WHERE workspace_id = ?",
                (snapshot_id, now, workspace_id),
            )
            return validation

    def save_diff_report(self, report: KnowledgeDiffReport) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO snapshot_diffs (workspace_id, from_snapshot_id, to_snapshot_id, report_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    report.workspace_id,
                    report.from_snapshot_id,
                    report.to_snapshot_id,
                    report.model_dump_json(),
                    report.created_at,
                ),
            )
            return int(cur.lastrowid)

    def get_diff_reports(self, workspace_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM snapshot_diffs WHERE workspace_id = ? ORDER BY diff_id DESC",
                (workspace_id,),
            ).fetchall()
            out = []
            for r in rows:
                data = json.loads(r["report_json"])
                data["diff_id"] = r["diff_id"]
                out.append(data)
            return out

    # ------------------------------------------------------------------
    # Querying, Graph Construction & Hybrid Retrieval
    # ------------------------------------------------------------------
    def get_files(self, snapshot_id: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM files WHERE snapshot_id = ? ORDER BY rel_path", (snapshot_id,)).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                for col in ("imports_json", "exports_json", "references_json", "warnings_json"):
                    d[col.removesuffix("_json")] = json.loads(d.pop(col) or "[]")
                d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
                out.append(d)
            return out

    def get_symbols(self, snapshot_id: int, file_path: str | None = None, kind: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            sql = "SELECT * FROM symbols WHERE snapshot_id = ?"
            params: list[Any] = [snapshot_id]
            if file_path:
                sql += " AND file_path = ?"
                params.append(file_path)
            if kind:
                sql += " AND kind = ?"
                params.append(kind)
            sql += " ORDER BY file_path, line_start"
            rows = conn.execute(sql, params).fetchall()
            return [self._hydrate_symbol(r) for r in rows]

    @staticmethod
    def _hydrate_symbol(r: sqlite3.Row) -> dict[str, Any]:
        d = dict(r)
        d["inputs"] = json.loads(d.pop("inputs_json") or "[]")
        d["decorators"] = json.loads(d.pop("decorators_json") or "[]")
        d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
        return d

    def get_edges(self, snapshot_id: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM edges WHERE snapshot_id = ?", (snapshot_id,)).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["evidence"] = json.loads(d.pop("evidence_json") or "{}")
                d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
                out.append(d)
            return out

    def get_logical_modules(self, snapshot_id: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM logical_modules WHERE snapshot_id = ? ORDER BY name", (snapshot_id,)).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["files"] = json.loads(d.pop("files_json") or "[]")
                d["languages"] = json.loads(d.pop("languages_json") or "[]")
                d["evidence"] = json.loads(d.pop("evidence_json") or "[]")
                d["dependency_modules"] = json.loads(d.pop("dependency_modules_json") or "[]")
                out.append(d)
            return out

    def get_claims(self, snapshot_id: int, scope_type: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            sql = "SELECT * FROM claims WHERE snapshot_id = ?"
            params: list[Any] = [snapshot_id]
            if scope_type:
                sql += " AND scope_type = ?"
                params.append(scope_type)
            if status:
                sql += " AND status = ?"
                params.append(status)
            sql += " ORDER BY created_at DESC"
            rows = conn.execute(sql, params).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["dependency_refs"] = json.loads(d.pop("dependency_refs_json") or "[]")
                d["evidence"] = json.loads(d.pop("evidence_json") or "[]")
                out.append(d)
            return out

    def build_graph(self, snapshot_id: int) -> nx.MultiDiGraph:
        graph = nx.MultiDiGraph()
        for sym in self.get_symbols(snapshot_id):
            graph.add_node(sym["symbol_id"], node_type="symbol", **sym)
        for f in self.get_files(snapshot_id):
            graph.add_node(f"file::{f['rel_path']}", node_type="file", rel_path=f["rel_path"], language=f["language"])
        for edge in self.get_edges(snapshot_id):
            graph.add_edge(
                edge["source_id"],
                edge["target_id"],
                edge_type=edge["edge_type"],
                status=edge["status"],
                confidence=edge["confidence"],
                evidence=edge["evidence"],
                metadata=edge.get("metadata", {}),
            )
        return graph

    def hybrid_search(
        self,
        snapshot_id: int,
        query: str,
        limit: int = 15,
        query_vector: Any = None,
    ) -> dict[str, Any]:
        """Combine FTS5 lexical search, vector cosine search, and claim matching."""
        cleaned_terms = [t for t in query.strip().split() if len(t) >= 2]
        fts_query = " OR ".join(f'"{t.replace(chr(34), "")}"' for t in cleaned_terms[:10])

        symbol_hits: list[dict[str, Any]] = []
        chunk_hits: dict[str, dict[str, Any]] = {}

        with self._connect() as conn:
            if fts_query:
                try:
                    s_rows = conn.execute(
                        """
                        SELECT s.*, bm25(symbols_fts) AS rank
                        FROM symbols_fts f
                        JOIN symbols s ON s.snapshot_id = f.snapshot_id AND s.symbol_id = f.symbol_id
                        WHERE f.snapshot_id = ? AND symbols_fts MATCH ?
                        ORDER BY rank LIMIT ?
                        """,
                        (snapshot_id, fts_query, limit),
                    ).fetchall()
                    for r in s_rows:
                        d = self._hydrate_symbol(r)
                        d["score"] = round(abs(float(r["rank"])) + 1.0, 3)
                        symbol_hits.append(d)
                except sqlite3.OperationalError:
                    pass

                try:
                    c_rows = conn.execute(
                        """
                        SELECT c.chunk_id, c.file_path, c.line_start, c.line_end, c.page, c.section, c.symbol_id, c.content,
                               bm25(chunks_fts) AS rank
                        FROM chunks_fts f
                        JOIN chunks c ON c.snapshot_id = f.snapshot_id AND c.chunk_id = f.chunk_id
                        WHERE f.snapshot_id = ? AND chunks_fts MATCH ?
                        ORDER BY rank LIMIT ?
                        """,
                        (snapshot_id, fts_query, limit),
                    ).fetchall()
                    for r in c_rows:
                        cid = r["chunk_id"]
                        chunk_hits[cid] = {
                            "chunk_id": cid,
                            "file_path": r["file_path"],
                            "line_start": r["line_start"],
                            "line_end": r["line_end"],
                            "page": r["page"],
                            "section": r["section"],
                            "symbol_id": r["symbol_id"],
                            "content": r["content"],
                            "score": round(1.0 / (1.0 + abs(float(r["rank"]))) + 0.5, 4),
                            "match_mode": "lexical",
                        }
                except sqlite3.OperationalError:
                    pass

            # Vector semantic similarity over stored chunk blobs
            all_chunks = conn.execute(
                "SELECT chunk_id, file_path, line_start, line_end, page, section, symbol_id, content, embedding_blob FROM chunks WHERE snapshot_id = ?",
                (snapshot_id,),
            ).fetchall()
            chunk_items = [(r["chunk_id"], r["embedding_blob"]) for r in all_chunks]
            vec_ranked = (
                self.embedder.rank_with_vector(query_vector, chunk_items, top_k=limit)
                if query_vector is not None
                else self.embedder.rank(query, chunk_items, top_k=limit)
            )
            chunk_by_id = {r["chunk_id"]: r for r in all_chunks}
            for cid, sim in vec_ranked:
                if cid in chunk_hits:
                    chunk_hits[cid]["score"] = round(chunk_hits[cid]["score"] + sim, 4)
                    chunk_hits[cid]["match_mode"] = "hybrid"
                else:
                    r = chunk_by_id[cid]
                    chunk_hits[cid] = {
                        "chunk_id": cid,
                        "file_path": r["file_path"],
                        "line_start": r["line_start"],
                        "line_end": r["line_end"],
                        "page": r["page"],
                        "section": r["section"],
                        "symbol_id": r["symbol_id"],
                        "content": r["content"],
                        "score": round(sim, 4),
                        "match_mode": "vector",
                    }

        ranked_chunks = sorted(chunk_hits.values(), key=lambda x: x["score"], reverse=True)[:limit]
        claims = self.get_claims(snapshot_id)
        q_lower = query.lower()
        q_tokens = {t.lower() for t in cleaned_terms}
        matching_claims = [
            c
            for c in claims
            if any(tok in (c["title"] + " " + c["statement"]).lower() for tok in q_tokens) or q_lower in c["statement"].lower()
        ][:limit]

        return {
            "symbols": symbol_hits[:limit],
            "chunks": ranked_chunks,
            "claims": matching_claims,
        }

    def save_qa_entry(self, workspace_id: str, snapshot_id: int | None, question: str, answer: dict[str, Any]) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO qa_history (workspace_id, snapshot_id, question, answer_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (workspace_id, snapshot_id, question, _json_dumps(answer), utc_now_iso()),
            )
            return int(cur.lastrowid or 0)

    def get_qa_entry(self, qa_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM qa_history WHERE id = ?", (qa_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            ans = json.loads(d.pop("answer_json"))
            ans.setdefault("qa_id", d["id"])
            ans.setdefault("snapshot_id", d["snapshot_id"])
            d["answer"] = ans
            d["explanations"] = self.list_qa_explanations(d["workspace_id"], d["id"])
            return d

    def get_qa_history(self, workspace_id: str, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM qa_history WHERE workspace_id = ? ORDER BY id DESC LIMIT ?",
                (workspace_id, limit),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                ans = json.loads(d.pop("answer_json"))
                ans.setdefault("qa_id", d["id"])
                ans.setdefault("snapshot_id", d["snapshot_id"])
                d["answer"] = ans
                d["explanations"] = self.list_qa_explanations(workspace_id, d["id"])
                out.append(d)
            return out

    def save_qa_explanation(self, record: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO qa_explanations (
                    explanation_id, qa_id, workspace_id, snapshot_id, parent_explanation_id,
                    action, style, status, provider_used, model_used, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["explanation_id"],
                    int(record["qa_id"]),
                    record["workspace_id"],
                    record.get("snapshot_id"),
                    record.get("parent_explanation_id"),
                    record.get("action", "explain_result"),
                    record.get("style", "simple"),
                    record.get("status", "completed"),
                    record.get("provider_used", ""),
                    record.get("model_used", ""),
                    _json_dumps(record),
                    record.get("created_at") or utc_now_iso(),
                ),
            )

    def get_qa_explanation(self, explanation_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM qa_explanations WHERE explanation_id = ?",
                (explanation_id,),
            ).fetchone()
            return json.loads(row["payload_json"]) if row else None

    def list_qa_explanations(self, workspace_id: str, qa_id: int, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT payload_json FROM qa_explanations
                WHERE workspace_id = ? AND qa_id = ?
                ORDER BY created_at ASC, rowid ASC LIMIT ?
                """,
                (workspace_id, qa_id, limit),
            ).fetchall()
            return [json.loads(r["payload_json"]) for r in rows]

    # ------------------------------------------------------------------
    # Workspace Organization Intelligence persistence
    # ------------------------------------------------------------------
    def save_organization_assessment(self, assessment_id: str, workspace_id: str, snapshot_id: int, data: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO organization_assessments
                (assessment_id, workspace_id, snapshot_id, assessment_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (assessment_id, workspace_id, snapshot_id, _json_dumps(data), data.get("created_at") or utc_now_iso()),
            )

    def get_organization_assessment(self, assessment_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT assessment_json FROM organization_assessments WHERE assessment_id = ?",
                (assessment_id,),
            ).fetchone()
            return json.loads(row["assessment_json"]) if row else None

    def get_latest_organization_assessment(self, workspace_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT assessment_json FROM organization_assessments WHERE workspace_id = ? ORDER BY rowid DESC LIMIT 1",
                (workspace_id,),
            ).fetchone()
            return json.loads(row["assessment_json"]) if row else None

    def save_organization_plan(self, plan_id: str, assessment_id: str, workspace_id: str, data: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO organization_plans
                (plan_id, assessment_id, workspace_id, plan_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (plan_id, assessment_id, workspace_id, _json_dumps(data), utc_now_iso()),
            )

    def get_organization_plan(self, plan_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT plan_json FROM organization_plans WHERE plan_id = ?",
                (plan_id,),
            ).fetchone()
            return json.loads(row["plan_json"]) if row else None

    def get_latest_organization_plan(self, workspace_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT plan_json FROM organization_plans WHERE workspace_id = ? ORDER BY rowid DESC LIMIT 1",
                (workspace_id,),
            ).fetchone()
            return json.loads(row["plan_json"]) if row else None

    def save_organization_journal(
        self,
        journal_id: str,
        plan_id: str,
        workspace_id: str,
        status: str,
        journal_data: dict[str, Any],
        report_data: dict[str, Any] | None = None,
    ) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO organization_journals
                (journal_id, plan_id, workspace_id, status, journal_json, report_json, created_at, updated_at)
                VALUES (
                    ?, ?, ?, ?, ?, ?,
                    COALESCE((SELECT created_at FROM organization_journals WHERE journal_id = ?), ?),
                    ?
                )
                """,
                (
                    journal_id,
                    plan_id,
                    workspace_id,
                    status,
                    _json_dumps(journal_data),
                    _json_dumps(report_data) if report_data is not None else None,
                    journal_id,
                    journal_data.get("started_at") or now,
                    now,
                ),
            )

    def get_organization_journal(self, journal_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT journal_json, report_json FROM organization_journals WHERE journal_id = ?",
                (journal_id,),
            ).fetchone()
            if not row:
                return None
            return {
                "journal": json.loads(row["journal_json"]),
                "report": json.loads(row["report_json"]) if row["report_json"] else None,
            }

    def list_organization_journals(self, workspace_id: str, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT journal_json, report_json FROM organization_journals WHERE workspace_id = ? ORDER BY rowid DESC LIMIT ?",
                (workspace_id, limit),
            ).fetchall()
            return [
                {
                    "journal": json.loads(r["journal_json"]),
                    "report": json.loads(r["report_json"]) if r["report_json"] else None,
                }
                for r in rows
            ]
