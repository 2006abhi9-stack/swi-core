"""Pydantic schemas for Workspace Organization Intelligence assessments, plans, journals, and verification."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from swi.models import EvidenceRef, utc_now_iso

FindingSeverity = Literal["critical", "high", "medium", "low", "informational"]
FindingCategory = Literal["structural", "logical", "dependency", "duplicate"]
EpistemicStatus = Literal["verified", "inferred", "heuristic", "unresolved_dynamic"]
UnusedSymbolStatus = Literal["verified_unused", "probable_unused", "unknown"]
ArchLayer = Literal[
    "presentation",
    "api",
    "service_domain",
    "persistence",
    "infrastructure",
    "tests",
    "docs",
    "ambiguous",
]
MoveAction = Literal["move", "keep", "review"]
MoveDecision = Literal["pending", "accepted", "rejected", "modified"]
RiskLevel = Literal["low", "medium", "high", "blocked"]
JournalStatus = Literal["planned", "executing", "completed", "interrupted", "failed_validation", "rolled_back"]


class StructuralFinding(BaseModel):
    """A single transparent organizational finding backed by evidence and consequences."""

    finding_id: str
    category: FindingCategory
    severity: FindingSeverity
    title: str
    reason: str
    affected_files: list[str] = Field(default_factory=list)
    affected_dirs: list[str] = Field(default_factory=list)
    evidence: list[EvidenceRef] = Field(default_factory=list)
    confidence: float
    consequences: str
    recommendation: str
    detection_method: str = "deterministic"
    epistemic_status: EpistemicStatus = "verified"
    supporting_edges: list[str] = Field(default_factory=list)
    symbol_names: list[str] = Field(default_factory=list)


class LogicalFeatureGroup(BaseModel):
    """Feature-oriented component reconstructed across layers, routes, DB models, tests, and docs."""

    feature_id: str
    name: str
    description: str
    files: list[str] = Field(default_factory=list)
    symbols: list[dict[str, Any]] = Field(default_factory=list)
    layers: list[str] = Field(default_factory=list)
    dependency_relationships: list[dict[str, Any]] = Field(default_factory=list)
    evidence: list[EvidenceRef] = Field(default_factory=list)
    confidence: float = 0.0
    epistemic_status: Literal["verified", "inferred", "heuristic"] = "inferred"
    ambiguous_files: list[str] = Field(default_factory=list)


class FrameworkInsight(BaseModel):
    """Framework-specific convention analysis grounded in extracted dependencies and source code."""

    framework_id: str
    name: str
    category: str
    confidence: float
    evidence: list[EvidenceRef] = Field(default_factory=list)
    conventions_recognized: list[str] = Field(default_factory=list)
    convention_matched_files: dict[str, list[str]] = Field(default_factory=dict)
    findings_supported: list[str] = Field(default_factory=list)
    usage_notes: str = ""


class UnusedSymbolCandidate(BaseModel):
    """Candidate unreferenced symbol with static vs dynamic uncertainty classification."""

    symbol_id: str
    name: str
    qualified_name: str
    kind: Literal["function", "class", "method", "constant", "variable"]
    language: str
    file_path: str
    line_start: int
    line_end: int
    status: UnusedSymbolStatus
    detection_method: str
    confidence: float
    reason: str
    evidence: EvidenceRef
    exclusion_checked: list[str] = Field(default_factory=list)


class ArchitectureLayerAssignment(BaseModel):
    """Inferred architectural role of a file from framework profiles, AST, routes, and persistence links."""

    file_path: str
    layer: ArchLayer
    source: Literal["framework_profile", "configured", "inferred"] = "inferred"
    confidence: float = 0.75
    rationale: str = ""
    evidence: EvidenceRef | None = None


class ArchitecturalViolation(BaseModel):
    """Advisory architectural dependency or circular component boundary finding."""

    violation_id: str
    violation_type: Literal["layer_violation", "component_cycle", "cross_feature_coupling", "infrastructure_leak"]
    severity: FindingSeverity
    confidence: float
    epistemic_status: EpistemicStatus = "inferred"
    source_file: str
    target_file: str
    source_layer: str = "ambiguous"
    target_layer: str = "ambiguous"
    source_feature: str = ""
    target_feature: str = ""
    reason: str
    recommendation: str
    source_evidence: EvidenceRef | None = None
    target_evidence: EvidenceRef | None = None


class ArchitecturalSummary(BaseModel):
    """Inferred layer mapping, component cycles, and boundary violations for a workspace."""

    architecture_style: Literal["layered", "feature_modular", "mixed", "ambiguous"] = "ambiguous"
    confidence: float = 0.0
    inferred_layers: list[ArchitectureLayerAssignment] = Field(default_factory=list)
    violations: list[ArchitecturalViolation] = Field(default_factory=list)
    component_cycles: list[list[str]] = Field(default_factory=list)
    ambiguous_files: list[str] = Field(default_factory=list)
    notes: str = ""


class LogicalComponentGroup(BaseModel):
    """Reconstructed logical component derived from SWI dependencies and symbol roles."""

    group_id: str
    name: str
    role: str  # frontend | backend_api | database | domain_logic | tests | docs | config | assets | shared | uncertain
    files: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    target_dir_hint: str
    evidence: list[EvidenceRef] = Field(default_factory=list)
    confidence: float
    dependency_refs: list[str] = Field(default_factory=list)
    rationale: str = ""


class FolderTreeNode(BaseModel):
    """Recursive directory/file tree node for current and proposed structure views."""

    name: str
    path: str
    kind: Literal["dir", "file"]
    role: str = ""
    language: str = ""
    status: str = ""
    file_count: int = 0
    is_empty: bool = False
    moved_from: str | None = None
    children: list[FolderTreeNode] = Field(default_factory=list)


class ReferenceUpdate(BaseModel):
    """Concrete path or import reference that may need updating if target file moves."""

    source_file: str
    line_start: int = 1
    edge_type: str
    old_ref: str
    new_ref: str
    update_kind: Literal["python_import", "js_import", "html_asset", "css_import", "markdown_link", "manual_review"]
    auto_applicable: bool = False
    status: Literal["planned", "applied", "skipped_manual", "failed"] = "planned"
    snippet: str = ""


class FileMoveProposal(BaseModel):
    """Proposed action (move, keep, or review) for a single workspace file."""

    move_id: str
    source_path: str
    proposed_path: str
    action: MoveAction
    decision: MoveDecision = "pending"
    custom_destination: str | None = None
    reason: str
    logical_component: str
    evidence: list[EvidenceRef] = Field(default_factory=list)
    confidence: float
    dependencies_affected: list[str] = Field(default_factory=list)
    references_to_update: list[ReferenceUpdate] = Field(default_factory=list)
    risk: RiskLevel = "low"
    blocked_reason: str = ""

    def effective_destination(self) -> str:
        if self.decision == "modified" and self.custom_destination:
            return self.custom_destination.replace("\\", "/").strip("/")
        return self.proposed_path


class OrganizationScoreBreakdown(BaseModel):
    """Optional, fully explainable organization index (0-100) with explicit criteria."""

    score: int
    explanation: str
    criteria: list[dict[str, Any]] = Field(default_factory=list)


class DuplicateCluster(BaseModel):
    """Files sharing an identical SHA-256 digest."""

    sha256: str
    size_bytes: int
    files: list[str] = Field(default_factory=list)


class DependencyImpactSummary(BaseModel):
    """Cross-file dependency impact metrics detected during organization analysis."""

    circular_dependencies: list[list[str]] = Field(default_factory=list)
    relative_imports: list[dict[str, Any]] = Field(default_factory=list)
    dynamic_imports: list[dict[str, Any]] = Field(default_factory=list)
    runtime_asset_refs: list[dict[str, Any]] = Field(default_factory=list)
    config_build_refs: list[dict[str, Any]] = Field(default_factory=list)
    doc_refs: list[dict[str, Any]] = Field(default_factory=list)
    unexpected_cross_imports: list[dict[str, Any]] = Field(default_factory=list)


class OrganizationAssessment(BaseModel):
    """Complete read-only Workspace Organization assessment attached to a SWI snapshot."""

    assessment_id: str
    workspace_id: str
    snapshot_id: int
    analyzer_version: str = ""
    snapshot_analysis_versions: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)
    read_only_verified: bool = True
    executed: bool = False
    layout_style: str = "mixed"  # clean_conventional | clean_feature_grouped | dispersed | flat_mixed | nested_unbalanced
    messiness_summary: str
    severity_counts: dict[str, int] = Field(default_factory=dict)
    score_breakdown: OrganizationScoreBreakdown
    findings: list[StructuralFinding] = Field(default_factory=list)
    logical_groups: list[LogicalComponentGroup] = Field(default_factory=list)
    feature_groups: list[LogicalFeatureGroup] = Field(default_factory=list)
    framework_insights: list[FrameworkInsight] = Field(default_factory=list)
    unused_symbols: list[UnusedSymbolCandidate] = Field(default_factory=list)
    architecture_analysis: ArchitecturalSummary = Field(default_factory=ArchitecturalSummary)
    evidence_summary: dict[str, int] = Field(default_factory=dict)
    uncertain_files: list[str] = Field(default_factory=list)
    protected_files: list[str] = Field(default_factory=list)
    empty_dirs: list[str] = Field(default_factory=list)
    empty_files: list[str] = Field(default_factory=list)
    duplicate_clusters: list[DuplicateCluster] = Field(default_factory=list)
    potential_code_duplications: list[dict[str, Any]] = Field(default_factory=list)
    unused_candidates: list[str] = Field(default_factory=list)
    dependency_impacts: DependencyImpactSummary = Field(default_factory=DependencyImpactSummary)
    current_tree: FolderTreeNode
    proposed_tree: FolderTreeNode
    proposals: list[FileMoveProposal] = Field(default_factory=list)
    llm_refinements: list[dict[str, Any]] = Field(default_factory=list)


class ExecutionPlanItem(BaseModel):
    """Preflight-verified single file relocation + its approved reference updates."""

    move_id: str
    source_path: str
    destination_path: str
    source_sha256: str | None = None
    source_size: int = 0
    source_mtime_ns: int = 0
    decision: MoveDecision
    risk: RiskLevel
    reference_updates: list[ReferenceUpdate] = Field(default_factory=list)


class ExecutionPlan(BaseModel):
    """Approved preflight execution plan with snapshot, file hashes, collision, and permission checks."""

    plan_id: str
    assessment_id: str
    workspace_id: str
    snapshot_id: int
    created_at: str = Field(default_factory=utc_now_iso)
    approved_by_user: bool = False
    approved_at: str = ""
    include_ref_updates: bool = True
    preflight_passed: bool = False
    collisions: list[str] = Field(default_factory=list)
    permission_issues: list[str] = Field(default_factory=list)
    changed_since_analysis: list[str] = Field(default_factory=list)
    blocked_items: list[str] = Field(default_factory=list)
    items: list[ExecutionPlanItem] = Field(default_factory=list)
    manifest: dict[str, Any] = Field(default_factory=dict)


class JournalOperationRecord(BaseModel):
    """Single step logged in the recovery journal."""

    op_id: str
    kind: Literal["move_file", "update_ref", "prune_empty_dir"]
    source_path: str
    destination_path: str = ""
    pre_sha256: str = ""
    post_sha256: str = ""
    backup_rel: str = ""
    status: Literal["pending", "completed", "failed", "rolled_back"] = "pending"
    error: str = ""


class OrganizationJournal(BaseModel):
    """Transaction-like sequential journal enabling interruption detection and rollback."""

    journal_id: str
    plan_id: str
    workspace_id: str
    pre_snapshot_id: int
    post_snapshot_id: int | None = None
    status: JournalStatus = "planned"
    started_at: str = Field(default_factory=utc_now_iso)
    finished_at: str = ""
    backup_dir: str = ""
    operations: list[JournalOperationRecord] = Field(default_factory=list)
    rollback_available: bool = False
    non_atomic_notice: str = (
        "Operations execute sequentially with SHA-256 verification and file backups recorded before writes; "
        "host filesystems do not provide multi-file kernel atomicity across moves and reference updates."
    )


class OrganizationVerificationResult(BaseModel):
    """Post-execution verification across files, hashes, imports, routes, assets, tests, and snapshot diff."""

    passed: bool
    files_exist_ok: bool
    sha256_preserved_ok: bool
    imports_verified_ok: bool
    api_routes_ok: bool
    assets_configs_ok: bool
    tests_run_status: Literal["skipped", "passed", "failed"] = "skipped"
    tests_output: str = ""
    post_scan_snapshot_id: int | None = None
    architecture_diff_summary: dict[str, Any] = Field(default_factory=dict)
    issues: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class OrganizationExecutionReport(BaseModel):
    """Complete result returned after execution or rollback."""

    journal_id: str
    plan_id: str
    workspace_id: str
    status: JournalStatus
    files_moved: list[dict[str, str]] = Field(default_factory=list)
    references_updated: list[dict[str, Any]] = Field(default_factory=list)
    structural_changes: dict[str, Any] = Field(default_factory=dict)
    verification: OrganizationVerificationResult | None = None
    failed_operations: list[dict[str, str]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    rollback_available: bool = False
    non_atomic_notice: str = ""
