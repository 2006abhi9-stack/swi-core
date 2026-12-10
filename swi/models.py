"""Shared domain models for Strategic Workspace Intelligence (SWI)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

KnowledgeStatus = Literal["verified", "inferred", "unknown", "outdated"]
FileStatus = Literal[
    "supported",
    "unsupported",
    "excluded_secret",
    "excluded_ignored",
    "skipped_too_large",
    "read_error",
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class EvidenceRef(BaseModel):
    """Traceable reference to original workspace evidence."""

    file_path: str
    line_start: int | None = None
    line_end: int | None = None
    symbol_name: str | None = None
    page: int | None = None
    section: str | None = None
    source_hash: str | None = None
    snippet: str = ""


class ScannedFile(BaseModel):
    """Metadata produced by Layer 1 Workspace Connector without storing secret payloads."""

    rel_path: str
    abs_path: str
    extension: str
    file_kind: str
    language: str
    status: FileStatus
    reason: str = ""
    size_bytes: int = 0
    mtime_ns: int = 0
    sha256: str | None = None
    line_count: int = 0


class WorkspaceScanDiff(BaseModel):
    """Incremental file change set compared against the latest published snapshot."""

    added: list[str] = Field(default_factory=list)
    modified: list[str] = Field(default_factory=list)
    deleted: list[str] = Field(default_factory=list)
    unchanged: list[str] = Field(default_factory=list)


class ExtractedSymbol(BaseModel):
    """A structural code, API, database, test, or document entity."""

    symbol_id: str
    name: str
    qualified_name: str
    kind: str
    language: str
    file_path: str
    line_start: int
    line_end: int
    signature: str = ""
    docstring: str = ""
    inputs: list[str] = Field(default_factory=list)
    outputs: str = ""
    decorators: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    extraction_method: str = "ast_treesitter"
    status: KnowledgeStatus = "verified"


class ExtractedEdge(BaseModel):
    """Directed relationship between two workspace entities."""

    source_id: str
    target_id: str
    edge_type: str
    status: KnowledgeStatus = "verified"
    confidence: float = 1.0
    evidence: EvidenceRef
    metadata: dict[str, Any] = Field(default_factory=dict)


class TextChunk(BaseModel):
    """Indexed slice of a file or document for lexical + semantic retrieval."""

    chunk_id: str
    file_path: str
    line_start: int | None = None
    line_end: int | None = None
    page: int | None = None
    section: str | None = None
    symbol_id: str | None = None
    content: str


class ExtractionResult(BaseModel):
    """Normalized Layer 2 output across all languages and document formats."""

    file_path: str
    language: str
    purpose_hint: str = ""
    extraction_method: str = "unknown"
    imports: list[dict[str, Any]] = Field(default_factory=list)
    exports: list[str] = Field(default_factory=list)
    references: list[str] = Field(default_factory=list)
    symbols: list[ExtractedSymbol] = Field(default_factory=list)
    edges: list[ExtractedEdge] = Field(default_factory=list)
    chunks: list[TextChunk] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class FrameworkEvidence(BaseModel):
    """Evidence-backed detection of a framework, database, or technology."""

    name: str
    category: str
    confidence: float
    status: KnowledgeStatus = "verified"
    evidence: list[EvidenceRef] = Field(default_factory=list)
    usage_notes: str = ""


class KnowledgeClaim(BaseModel):
    """A persistent architectural, behavioural, or semantic conclusion."""

    claim_id: str
    workspace_id: str
    snapshot_id: int
    scope_type: str  # workspace | module | file | symbol | consistency
    scope_id: str
    title: str
    statement: str
    status: KnowledgeStatus
    confidence: float
    dependency_refs: list[str] = Field(default_factory=list)
    evidence: list[EvidenceRef] = Field(default_factory=list)
    source: str = "deterministic"  # deterministic | llm:<provider>:<model>
    created_at: str = Field(default_factory=utc_now_iso)


ExplanationStyle = Literal["simple", "technical"]
ExplanationAction = Literal[
    "explain_result",
    "explain_section",
    "explain_term",
    "why_verified",
    "explain_function",
    "simple_analogy",
    "step_by_step_flow",
    "follow_up",
]


class ExplanationCitation(BaseModel):
    """Source citation preserved alongside optional origin and snapshot verification flags."""

    file_path: str
    line_start: int | None = None
    line_end: int | None = None
    symbol_name: str | None = None
    page: int | None = None
    section: str | None = None
    note: str = ""
    origin: Literal["original_report", "gemini_referenced"] = "original_report"
    verified_in_snapshot: bool = True


class QaExplanationRecord(BaseModel):
    """Persistent Explain Mode commentary separate from deterministic SWI knowledge."""

    explanation_id: str
    qa_id: int
    workspace_id: str
    snapshot_id: int | None = None
    parent_explanation_id: str | None = None
    action: ExplanationAction = "explain_result"
    style: ExplanationStyle = "simple"
    section_title: str = ""
    target_term: str = ""
    follow_up_question: str = ""
    status: Literal["completed", "error"] = "completed"
    provider_used: str = ""
    model_used: str = ""
    explanation_markdown: str = ""
    analogy_or_example: str = ""
    verified_points: list[str] = Field(default_factory=list)
    inferred_points: list[str] = Field(default_factory=list)
    unknown_points: list[str] = Field(default_factory=list)
    citations: list[ExplanationCitation] = Field(default_factory=list)
    unsupported_claims_detected: list[str] = Field(default_factory=list)
    token_usage: dict[str, int] = Field(default_factory=dict)
    latency_ms: int = 0
    error_message: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class StrategistAnswer(BaseModel):
    """Structured, evidence-grounded answer returned by The Strategist."""

    qa_id: int | None = None
    snapshot_id: int | None = None
    mode: Literal["auto", "inspect"] = "auto"
    question: str
    intent: str
    answer_markdown: str
    verified_facts: list[dict[str, Any]] = Field(default_factory=list)
    inferred_conclusions: list[dict[str, Any]] = Field(default_factory=list)
    unknowns: list[str] = Field(default_factory=list)
    evidence: list[EvidenceRef] = Field(default_factory=list)
    provider_used: str = "deterministic"
    model_used: str = ""
    provider_error: str = ""
    token_usage: dict[str, int] = Field(default_factory=dict)
    tool_calls_made: list[dict[str, Any]] = Field(default_factory=list)
    targeted_files_inspected: list[str] = Field(default_factory=list)


class KnowledgeDiffReport(BaseModel):
    """Versioned difference report between two knowledge snapshots."""

    workspace_id: str
    from_snapshot_id: int | None
    to_snapshot_id: int
    created_at: str = Field(default_factory=utc_now_iso)
    files_added: list[str] = Field(default_factory=list)
    files_modified: list[str] = Field(default_factory=list)
    files_deleted: list[str] = Field(default_factory=list)
    components_added: list[dict[str, Any]] = Field(default_factory=list)
    components_removed: list[dict[str, Any]] = Field(default_factory=list)
    components_modified: list[dict[str, Any]] = Field(default_factory=list)
    relationships_added: list[dict[str, Any]] = Field(default_factory=list)
    relationships_removed: list[dict[str, Any]] = Field(default_factory=list)
    affected_dependencies: list[dict[str, Any]] = Field(default_factory=list)
    outdated_documentation: list[dict[str, Any]] = Field(default_factory=list)
    invalidated_conclusions: list[dict[str, Any]] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
