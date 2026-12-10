"""Universal, workspace-agnostic analysis version metadata and snapshot invalidation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from swi.extractors.registry import ExtractorRegistry, create_default_registry
from swi.models import ScannedFile, WorkspaceScanDiff

# Component versions updated whenever analysis logic, schemas, or extractors evolve.
# Never embed workspace names, IDs, or filesystem paths in version metadata.
ANALYSIS_SCHEMA_VERSION = "2.0.0"
SCANNER_VERSION = "2.0.0"
LINKER_VERSION = "2.0.0"
FRAMEWORK_DETECTOR_VERSION = "2.0.0"
ORGANIZATION_ANALYZER_VERSION = "2.1.0"

REQUIRED_VERSION_KEYS = (
    "analysis_schema_version",
    "scanner_version",
    "linker_version",
    "framework_detector_version",
    "organization_analyzer_version",
    "extractors",
)


def build_analysis_versions(registry: ExtractorRegistry | None = None) -> dict[str, Any]:
    """Build current workspace-agnostic version metadata and canonical fingerprint."""
    reg = registry or create_default_registry()
    extractors_map = reg.extractor_versions_map()
    payload: dict[str, Any] = {
        "analysis_schema_version": str(ANALYSIS_SCHEMA_VERSION),
        "scanner_version": str(SCANNER_VERSION),
        "linker_version": str(LINKER_VERSION),
        "framework_detector_version": str(FRAMEWORK_DETECTOR_VERSION),
        "organization_analyzer_version": str(ORGANIZATION_ANALYZER_VERSION),
        "extractors": dict(sorted(extractors_map.items())),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["fingerprint"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return payload


def extract_snapshot_versions(snapshot: dict[str, Any] | None) -> dict[str, Any]:
    """Read persisted analysis version metadata from either snapshot column or summary payload."""
    if not isinstance(snapshot, dict):
        return {}
    raw = snapshot.get("analysis_versions")
    if isinstance(raw, dict) and raw:
        return raw
    summary = snapshot.get("summary")
    if isinstance(summary, dict):
        from_summary = summary.get("analysis_versions")
        if isinstance(from_summary, dict) and from_summary:
            return from_summary
    return {}


def check_snapshot_staleness(
    snapshot: dict[str, Any] | None,
    registry: ExtractorRegistry | None = None,
) -> dict[str, Any]:
    """Compare a published snapshot's stored analysis versions against currently installed versions."""
    current = build_analysis_versions(registry)
    if snapshot is None:
        return {
            "is_stale": True,
            "is_legacy": False,
            "stale_components": ["missing_snapshot"],
            "stale_languages": [],
            "reasons": ["Workspace does not have a published snapshot yet."],
            "snapshot_versions": {},
            "current_versions": current,
        }

    stored = extract_snapshot_versions(snapshot)
    if not stored or not all(k in stored for k in REQUIRED_VERSION_KEYS) or not isinstance(stored.get("extractors"), dict):
        return {
            "is_stale": True,
            "is_legacy": True,
            "stale_components": ["legacy_unversioned"],
            "stale_languages": sorted(current["extractors"].keys()),
            "reasons": ["Snapshot predates universal analysis version tracking and requires safe re-indexing."],
            "snapshot_versions": stored,
            "current_versions": current,
        }

    stale_components: list[str] = []
    stale_languages: list[str] = []
    reasons: list[str] = []

    scalar_checks = (
        ("analysis_schema_version", "analysis_schema", "Analysis schema version"),
        ("scanner_version", "scanner", "Scanner version"),
        ("linker_version", "linker", "Linker version"),
        ("framework_detector_version", "framework_detector", "Framework detector version"),
        ("organization_analyzer_version", "organization_analyzer", "Structural/organization analyzer version"),
    )
    for key, comp_id, label in scalar_checks:
        old_v = str(stored.get(key) or "")
        cur_v = str(current.get(key) or "")
        if old_v != cur_v:
            stale_components.append(comp_id)
            reasons.append(f"{label} changed ({old_v or 'none'} -> {cur_v}).")

    stored_ext: dict[str, Any] = stored.get("extractors") or {}
    cur_ext: dict[str, str] = current["extractors"]
    for lang, cur_v in sorted(cur_ext.items()):
        old_v = str(stored_ext.get(lang) or "")
        if old_v != str(cur_v):
            stale_languages.append(lang)
            stale_components.append(f"extractor:{lang}")
            reasons.append(f"Extractor for '{lang}' changed ({old_v or 'none'} -> {cur_v}).")

    for old_lang in sorted(set(stored_ext.keys()) - set(cur_ext.keys())):
        stale_languages.append(old_lang)
        stale_components.append(f"extractor:{old_lang}")
        reasons.append(f"Extractor mapping removed for '{old_lang}'.")

    is_stale = bool(stale_components)
    return {
        "is_stale": is_stale,
        "is_legacy": False,
        "stale_components": stale_components,
        "stale_languages": sorted(set(stale_languages)),
        "reasons": reasons,
        "snapshot_versions": stored,
        "current_versions": current,
    }


@dataclass
class SnapshotInvalidationPlan:
    """Fine-grained execution plan determining which stages and files must recompute."""

    prev_versions: dict[str, Any]
    current_versions: dict[str, Any]
    is_legacy_snapshot: bool = False
    schema_changed: bool = False
    scanner_changed: bool = False
    linker_changed: bool = False
    frameworks_changed: bool = False
    structural_changed: bool = False
    stale_languages: set[str] = field(default_factory=set)
    reextract_all: bool = False
    reextract_files: set[str] = field(default_factory=set)
    reusable_files: set[str] = field(default_factory=set)
    version_invalidated_files: set[str] = field(default_factory=set)
    relink: bool = False
    recompute_frameworks: bool = False
    recompute_modules: bool = False
    recompute_claims: bool = False
    requires_rebuild: bool = False
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "triggered": bool(
                self.is_legacy_snapshot
                or self.schema_changed
                or self.scanner_changed
                or self.linker_changed
                or self.frameworks_changed
                or self.structural_changed
                or bool(self.stale_languages)
                or bool(self.version_invalidated_files)
            ),
            "is_legacy_snapshot": self.is_legacy_snapshot,
            "schema_changed": self.schema_changed,
            "scanner_changed": self.scanner_changed,
            "linker_changed": self.linker_changed,
            "frameworks_changed": self.frameworks_changed,
            "structural_changed": self.structural_changed,
            "stale_languages": sorted(self.stale_languages),
            "reextract_all": self.reextract_all,
            "reextract_files": sorted(self.reextract_files),
            "reusable_files": sorted(self.reusable_files),
            "version_invalidated_files": sorted(self.version_invalidated_files),
            "relink": self.relink,
            "recompute_frameworks": self.recompute_frameworks,
            "recompute_modules": self.recompute_modules,
            "recompute_claims": self.recompute_claims,
            "requires_rebuild": self.requires_rebuild,
            "reasons": list(self.reasons),
            "previous_fingerprint": self.prev_versions.get("fingerprint", ""),
            "current_fingerprint": self.current_versions.get("fingerprint", ""),
        }


def plan_snapshot_invalidation(
    *,
    prev_snapshot: dict[str, Any] | None,
    scanned_files: list[ScannedFile],
    scan_diff: WorkspaceScanDiff,
    prev_file_state: dict[str, dict[str, Any]],
    registry: ExtractorRegistry | None = None,
    force_full: bool = False,
) -> SnapshotInvalidationPlan:
    """Compute minimal safe invalidation scope across files and analysis stages."""
    reg = registry or create_default_registry()
    current_versions = build_analysis_versions(reg)
    files_changed = bool(scan_diff.added or scan_diff.modified or scan_diff.deleted)

    if prev_snapshot is None:
        all_supported = {sf.rel_path for sf in scanned_files if sf.status == "supported"}
        return SnapshotInvalidationPlan(
            prev_versions={},
            current_versions=current_versions,
            reextract_all=True,
            reextract_files=all_supported,
            reusable_files=set(),
            relink=True,
            recompute_frameworks=True,
            recompute_modules=True,
            recompute_claims=True,
            requires_rebuild=True,
            reasons=["Initial workspace indexing."],
        )

    staleness = check_snapshot_staleness(prev_snapshot, reg)
    prev_versions = staleness["snapshot_versions"]
    is_legacy = bool(staleness["is_legacy"])
    stale_comps = set(staleness["stale_components"])
    schema_changed = "analysis_schema" in stale_comps
    scanner_changed = "scanner" in stale_comps
    linker_changed = "linker" in stale_comps
    frameworks_changed = "framework_detector" in stale_comps
    structural_changed = "organization_analyzer" in stale_comps
    stale_languages = set(staleness["stale_languages"])
    reasons = list(staleness["reasons"])

    if force_full:
        reasons.insert(0, "Explicit full rebuild requested.")
    elif files_changed:
        reasons.append(
            f"Workspace files changed (added={len(scan_diff.added)}, modified={len(scan_diff.modified)}, deleted={len(scan_diff.deleted)})."
        )

    reextract_all = bool(force_full or is_legacy or schema_changed or scanner_changed)
    added_or_modified = set(scan_diff.added) | set(scan_diff.modified)

    reextract_files: set[str] = set()
    reusable_files: set[str] = set()
    version_invalidated_files: set[str] = set()

    for sf in scanned_files:
        if sf.status != "supported":
            continue
        if reextract_all:
            reextract_files.add(sf.rel_path)
            if sf.rel_path not in added_or_modified:
                version_invalidated_files.add(sf.rel_path)
            continue

        if sf.rel_path in added_or_modified:
            reextract_files.add(sf.rel_path)
            continue

        # Check language-level and file-level extractor freshness
        pmeta = prev_file_state.get(sf.rel_path) or {}
        cur_ext_ver = reg.effective_version_for_language(sf.language)
        prev_ext_ver = str(pmeta.get("extractor_version") or "")
        prev_lang = str(pmeta.get("language") or "")
        lang_key = sf.language if sf.language in current_versions["extractors"] else "fallback"

        if (
            lang_key in stale_languages
            or prev_ext_ver != cur_ext_ver
            or prev_lang != sf.language
        ):
            reextract_files.add(sf.rel_path)
            version_invalidated_files.add(sf.rel_path)
            if sf.language not in stale_languages and prev_ext_ver != cur_ext_ver:
                reasons.append(f"Cached extractor state mismatch on '{sf.rel_path}' ({prev_ext_ver or 'none'} -> {cur_ext_ver}).")
        else:
            reusable_files.add(sf.rel_path)

    # Also detect unsupported -> supported transitions or file_kind drift
    file_classification_changed = False
    if not reextract_all and not files_changed:
        for sf in scanned_files:
            pmeta = prev_file_state.get(sf.rel_path) or {}
            if not pmeta or pmeta.get("file_kind") != sf.file_kind or pmeta.get("language") != sf.language:
                file_classification_changed = True
                reasons.append(f"Scanner classification changed for '{sf.rel_path}'.")
                if sf.status == "supported":
                    reextract_files.add(sf.rel_path)
                    reusable_files.discard(sf.rel_path)
                    version_invalidated_files.add(sf.rel_path)

    relink = bool(reextract_all or bool(reextract_files) or files_changed or linker_changed)
    recompute_modules = relink
    recompute_frameworks = bool(relink or frameworks_changed)
    recompute_claims = bool(recompute_modules or recompute_frameworks or structural_changed or file_classification_changed)
    requires_rebuild = bool(
        force_full
        or files_changed
        or staleness["is_stale"]
        or bool(reextract_files)
        or file_classification_changed
    )

    return SnapshotInvalidationPlan(
        prev_versions=prev_versions,
        current_versions=current_versions,
        is_legacy_snapshot=is_legacy,
        schema_changed=schema_changed,
        scanner_changed=scanner_changed,
        linker_changed=linker_changed,
        frameworks_changed=frameworks_changed,
        structural_changed=structural_changed,
        stale_languages=stale_languages,
        reextract_all=reextract_all,
        reextract_files=reextract_files,
        reusable_files=reusable_files,
        version_invalidated_files=version_invalidated_files,
        relink=relink,
        recompute_frameworks=recompute_frameworks,
        recompute_modules=recompute_modules,
        recompute_claims=recompute_claims,
        requires_rebuild=requires_rebuild,
        reasons=list(dict.fromkeys(reasons)),
    )
