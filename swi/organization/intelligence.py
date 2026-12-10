"""Deterministic Phase 2 Workspace Organization Intelligence analyzers.

Implements:
1. Feature-level logical grouping across directories and technical layers.
2. Module-level and folder-level mixed-responsibility detection with cohesion guards.
3. Language-aware unused symbol detection (Python AST + JS/TS Tree-sitter) with safeguards.
4. Architectural layer inference and dependency boundary violation analysis.

Strictly READ-ONLY and deterministic; never mutates workspace files.
"""

from __future__ import annotations

import ast
import re
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

import networkx as nx
import tree_sitter as ts

from swi.connector.scanner import read_file_line_range
from swi.extractors.treesitter_code import _get_language, _node_text, _walk
from swi.models import EvidenceRef
from swi.organization.frameworks import FrameworkEvaluationResult
from swi.organization.models import (
    ArchitecturalSummary,
    ArchitecturalViolation,
    ArchitectureLayerAssignment,
    LogicalFeatureGroup,
    StructuralFinding,
    UnusedSymbolCandidate,
)

# ---------------------------------------------------------------------------
# Shared domain normalization & safeguards
# ---------------------------------------------------------------------------

GENERIC_DOMAIN_TOKENS = {
    "app",
    "main",
    "index",
    "server",
    "client",
    "api",
    "db",
    "store",
    "database",
    "schema",
    "schemas",
    "model",
    "models",
    "route",
    "routes",
    "router",
    "routers",
    "endpoint",
    "endpoints",
    "url",
    "urls",
    "view",
    "views",
    "admin",
    "service",
    "services",
    "controller",
    "controllers",
    "middleware",
    "middlewares",
    "util",
    "utils",
    "helper",
    "helpers",
    "common",
    "shared",
    "base",
    "core",
    "config",
    "settings",
    "test",
    "tests",
    "spec",
    "specs",
    "doc",
    "docs",
    "guide",
    "readme",
    "changelog",
    "license",
    "style",
    "styles",
    "theme",
    "layout",
    "page",
    "pages",
    "component",
    "components",
    "hook",
    "hooks",
    "panel",
    "card",
    "list",
    "form",
    "modal",
    "manager",
    "handler",
    "handlers",
    "repository",
    "repo",
    "type",
    "types",
    "constant",
    "constants",
    "init",
    "__init__",
    "manage",
    "wsgi",
    "asgi",
    "conftest",
    "dockerfile",
    "package",
    "requirements",
    "vite",
    "next",
    "v1",
    "v2",
    "v3",
    "src",
    "lib",
    "backend",
    "frontend",
    "feature",
    "features",
    "module",
    "modules",
    "data",
    "misc",
    "old",
    "tmp",
    "temp",
    "health",
    "status",
    "error",
    "loading",
    "static",
    "templates",
    "public",
    "assets",
    "migrations",
}

PRESERVE_TRAILING_S = {
    "status",
    "auth",
    "billing",
    "healthcare",
    "chronon",
    "analytics",
    "settings",
    "cms",
    "ops",
    "news",
    "metrics",
    "access",
    "address",
    "process",
}

DUNDER_AND_HOOK_METHODS = {
    "__init__",
    "__new__",
    "__del__",
    "__repr__",
    "__str__",
    "__bytes__",
    "__format__",
    "__lt__",
    "__le__",
    "__eq__",
    "__ne__",
    "__gt__",
    "__ge__",
    "__hash__",
    "__bool__",
    "__getattr__",
    "__getattribute__",
    "__setattr__",
    "__delattr__",
    "__dir__",
    "__get__",
    "__set__",
    "__delete__",
    "__init_subclass__",
    "__call__",
    "__len__",
    "__getitem__",
    "__setitem__",
    "__delitem__",
    "__iter__",
    "__next__",
    "__reversed__",
    "__contains__",
    "__enter__",
    "__exit__",
    "__aenter__",
    "__aexit__",
    "__aiter__",
    "__anext__",
    "setUp",
    "tearDown",
    "setUpClass",
    "tearDownClass",
    "constructor",
    "render",
    "componentDidMount",
    "componentWillUnmount",
    "ngOnInit",
}

TEST_FIXTURE_OR_HOOK_NAMES = {
    "setup",
    "teardown",
    "setup_method",
    "teardown_method",
    "setup_module",
    "teardown_module",
    "pytest_configure",
    "pytest_collection_modifyitems",
}

PYTHON_ENTRY_NAMES = {
    "main",
    "cli",
    "run",
    "serve",
    "create_app",
    "get_application",
    "app",
    "application",
    "handler",
    "lambda_handler",
    "upgrade",
    "downgrade",
}

SQL_KW_RE = re.compile(
    r"\b(?:SELECT|INSERT\s+INTO|UPDATE\s+[A-Za-z_]|DELETE\s+FROM|CREATE\s+TABLE|ALTER\s+TABLE|FROM\s+[A-Za-z_])\b",
    re.IGNORECASE,
)


def _norm_token(tok: str) -> str:
    low = tok.strip().lower()
    if len(low) <= 2 or low in GENERIC_DOMAIN_TOKENS:
        return ""
    if low in PRESERVE_TRAILING_S:
        return low
    if low.endswith("ies") and len(low) > 4:
        return low[:-3] + "y"
    if low.endswith("s") and not low.endswith(("ss", "us", "is")) and len(low) > 3:
        return low[:-1]
    return low


def _split_identifier_words(raw: str) -> list[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", raw)
    parts = [p.lower() for p in re.split(r"[^A-Za-z0-9]+", spaced) if p]
    return parts


def _extract_file_domain_stems(
    rel_path: str,
    fsyms: list[dict[str, Any]],
    file_tables: dict[str, set[str]],
    file_routes: dict[str, set[str]],
) -> set[str]:
    """Extract normalized domain/feature identifiers without relying solely on generic filenames."""
    stems: set[str] = set()
    p = PurePosixPath(rel_path)

    # Directory domain token (excluding generic technical layer names)
    for part in p.parts[:-1]:
        for w in _split_identifier_words(part):
            nt = _norm_token(w)
            if nt:
                stems.add(nt)

    # Filename stem stripped of role prefixes/suffixes (`order_service` -> `order`, `OrderPanel` -> `order`)
    for w in _split_identifier_words(p.stem):
        nt = _norm_token(w)
        if nt:
            stems.add(nt)

    # Route URL segments (`/api/orders/{id}` -> `order`)
    for rpath in file_routes.get(rel_path, set()):
        for seg in rpath.split("/"):
            if seg.startswith(("{", "<", ":")) or not seg:
                continue
            for w in _split_identifier_words(seg):
                nt = _norm_token(w)
                if nt:
                    stems.add(nt)

    # SQL table / DB model entities (`CREATE TABLE orders` -> `order`)
    for tbl in file_tables.get(rel_path, set()):
        for w in _split_identifier_words(tbl):
            nt = _norm_token(w)
            if nt:
                stems.add(nt)

    # Explicit domain classes / models (`OrderModel`, `BillingService`) + repeated UI feature functions (`*Healthcare*`)
    ui_fn_counts: Counter[str] = Counter()
    for s in fsyms:
        sk = s.get("kind")
        if sk in ("class", "db_model", "sql_table", "react_component"):
            for w in _split_identifier_words(s.get("name", "")):
                nt = _norm_token(w)
                if nt:
                    stems.add(nt)
        elif sk == "function" and p.suffix.lower() in (".html", ".htm", ".js", ".jsx", ".ts", ".tsx"):
            seen_in_sym: set[str] = set()
            for w in _split_identifier_words(s.get("name", "")):
                nt = _norm_token(w)
                if nt and nt not in seen_in_sym:
                    seen_in_sym.add(nt)
                    ui_fn_counts[nt] += 1
    for nt, cnt in ui_fn_counts.items():
        if cnt >= 2:
            stems.add(nt)

    return stems


def _plural_feature_label(stem: str) -> str:
    if not stem:
        return "Feature"
    if stem in PRESERVE_TRAILING_S or stem.endswith(("s", "ing", "tion", "ment")):
        return stem.capitalize()
    if stem.endswith("y") and len(stem) > 3 and stem[-2] not in "aeiou":
        return f"{stem[:-1].capitalize()}ies"
    return f"{stem.capitalize()}s"


# ---------------------------------------------------------------------------
# 1. Feature-Level Logical Grouping
# ---------------------------------------------------------------------------

def build_feature_groups(
    *,
    files: list[dict[str, Any]],
    symbols: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    file_roles: dict[str, str],
    syms_by_file: dict[str, list[dict[str, Any]]],
    sym_by_id: dict[str, dict[str, Any]],
    file_imports_out: dict[str, list[dict[str, Any]]],
    file_imports_in: dict[str, set[str]],
    file_refs_out: dict[str, list[dict[str, Any]]],
    file_refs_in: dict[str, set[str]],
    fe_to_be_files: dict[str, set[str]],
    be_from_fe_files: dict[str, set[str]],
    doc_edges: list[dict[str, Any]],
    protected_files: set[str],
    uncertain_files: set[str],
    framework_eval: FrameworkEvaluationResult | None = None,
) -> list[LogicalFeatureGroup]:
    """Reconstruct cross-layer, domain-oriented features from dependencies, routes, models, tests, and docs."""
    active_files = [
        f
        for f in files
        if f["status"] not in ("excluded_secret", "excluded_ignored")
        and f["rel_path"] not in protected_files
        and f["rel_path"] not in uncertain_files
        and file_roles.get(f["rel_path"]) not in ("compiled_artifact", "config", "protected")
    ]
    active_set = {f["rel_path"] for f in active_files}
    file_by_path = {f["rel_path"]: f for f in active_files}

    # Collect per-file SQL tables and route paths from AST/linker edges
    file_tables: dict[str, set[str]] = defaultdict(set)
    file_routes: dict[str, set[str]] = defaultdict(set)
    for fp in active_set:
        for sym in syms_by_file.get(fp, []):
            if sym["kind"] == "api_route":
                p = str((sym.get("metadata") or {}).get("path") or "").strip()
                if p:
                    file_routes[fp].add(p)
            elif sym["kind"] == "db_model":
                t = str((sym.get("metadata") or {}).get("tablename") or sym["name"]).lower()
                if t:
                    file_tables[fp].add(t)
            elif sym["kind"] == "sql_table":
                file_tables[fp].add(sym["name"].lower())

    for e in edges:
        et = e.get("edge_type")
        if et in ("interacts_with_table", "foreign_key"):
            src = e["source_id"]
            tgt = e["target_id"]
            sfp = src.split("::", 1)[1] if src.startswith("file::") else sym_by_id.get(src, {}).get("file_path", "")
            if sfp in active_set and tgt.startswith("sql_table::"):
                file_tables[sfp].add(tgt.split("::", 1)[1].lower())

    # Extract domain stems per file
    file_stems: dict[str, set[str]] = {
        fp: _extract_file_domain_stems(fp, syms_by_file.get(fp, []), file_tables, file_routes)
        for fp in active_set
    }

    # Build direct structural edges with evidence tracking
    # Pair key (sorted u, v) -> list of edge records
    pair_edges: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    def _add_pair(u: str, v: str, etype: str, status: str, weight: float, ev: dict[str, Any] | None) -> None:
        if u not in active_set or v not in active_set or u == v:
            return
        a, b = (u, v) if u < v else (v, u)
        pair_edges[(a, b)].append(
            {
                "source_file": u,
                "target_file": v,
                "edge_type": etype,
                "status": status,
                "weight": weight,
                "evidence": ev,
            }
        )

    for e in edges:
        et = e.get("edge_type", "")
        src = e["source_id"]
        tgt = e["target_id"]
        sfp = src.split("::", 1)[1] if src.startswith("file::") else sym_by_id.get(src, {}).get("file_path", "")
        tfp = tgt.split("::", 1)[1] if tgt.startswith("file::") else sym_by_id.get(tgt, {}).get("file_path", "")
        if not sfp or not tfp or sfp == tfp:
            continue
        if et == "frontend_calls_api_route":
            _add_pair(sfp, tfp, et, e.get("status", "inferred"), 4.2, e.get("evidence"))
        elif et == "consumes_api_response":
            _add_pair(sfp, tfp, et, e.get("status", "inferred"), 3.8, e.get("evidence"))
        elif et in ("uses_model", "tests"):
            _add_pair(sfp, tfp, et, e.get("status", "verified"), 3.6, e.get("evidence"))
        elif et == "imports_file":
            _add_pair(sfp, tfp, et, e.get("status", "verified"), 3.0, e.get("evidence"))
        elif et in ("calls_symbol", "references_file_resolved", "mounts_router"):
            _add_pair(sfp, tfp, et, e.get("status", "inferred"), 2.8, e.get("evidence"))
        elif et == "documents":
            _add_pair(sfp, tfp, et, e.get("status", "inferred"), 2.6, e.get("evidence"))

    for src, refs in file_refs_out.items():
        for ref in refs:
            tgt = ref.get("target")
            raw_ev = (ref.get("edge") or {}).get("evidence")
            if tgt and src in active_set and tgt in active_set and src != tgt:
                _add_pair(src, tgt, ref.get("edge", {}).get("edge_type", "references_file"), "inferred", 2.4, raw_ev)

    # Identify SQL table co-membership
    table_owners: dict[str, set[str]] = defaultdict(set)
    for fp, tbls in file_tables.items():
        for t in tbls:
            table_owners[t].add(fp)
    for tbl, owners in table_owners.items():
        if 2 <= len(owners) <= 8:
            olist = sorted(owners)
            for i in range(len(olist)):
                for j in range(i + 1, len(olist)):
                    _add_pair(
                        olist[i],
                        olist[j],
                        f"shared_sql_table:{tbl}",
                        "verified",
                        3.5,
                        {"file_path": olist[i], "line_start": 1, "line_end": 1, "snippet": f"Shared SQL table `{tbl}`"},
                    )

    # Identify candidate hubs & competing multi-file feature stems so splitters (shared app/mapper across 2+ independent
    # features) keep features separate, while single-application orchestrators (`main.py` linking FE->BE->helpers) stay whole!
    adj_files: dict[str, set[str]] = defaultdict(set)
    for a, b in pair_edges:
        adj_files[a].add(b)
        adj_files[b].add(a)

    global_stem_freq: Counter[str] = Counter()
    for fp in active_set:
        for st in file_stems.get(fp, set()):
            global_stem_freq[st] += 1

    def _dir_feature_token(fp: str) -> str:
        p = PurePosixPath(fp)
        for part in p.parts[:-1]:
            nt = _norm_token(part)
            if nt:
                return nt
        return ""

    def _belongs_to_competing_features(a: str, b: str, plist: list[dict[str, Any]]) -> bool:
        sa = file_stems.get(a, set())
        sb = file_stems.get(b, set())
        if sa & sb:
            return False
        strong_cross = any(
            p["edge_type"] in ("frontend_calls_api_route", "consumes_api_response", "tests", "documents")
            or str(p["edge_type"]).startswith("shared_sql_table:")
            for p in plist
        )
        if strong_cross:
            return False
        dir_a = _dir_feature_token(a)
        dir_b = _dir_feature_token(b)
        if dir_a and dir_b and dir_a != dir_b:
            return True
        multi_a = {s for s in sa if global_stem_freq[s] >= 2}
        multi_b = {s for s in sb if global_stem_freq[s] >= 2}
        if multi_a and multi_b and not (multi_a & multi_b):
            return True
        return False

    cand_hubs: set[str] = set()
    for fp in active_set:
        neighbors = adj_files.get(fp, set())
        if len(neighbors) < 2:
            continue
        stem_tok = _norm_token(PurePosixPath(fp).stem)
        is_root_or_infra = not stem_tok or file_roles.get(fp) == "config"
        distinct_neighbor_stems = {st for nb in neighbors for st in file_stems.get(nb, set())}
        nb_competing_dirs = {_dir_feature_token(nb) for nb in neighbors if _dir_feature_token(nb)}
        nb_multi_stems = {
            st for nb in neighbors for st in file_stems.get(nb, set()) if global_stem_freq[st] >= 2
        }
        bridges_competing = (
            (len(nb_competing_dirs) >= 2 or len(nb_multi_stems) >= 2)
            and not (file_stems.get(fp, set()) & nb_multi_stems)
        )
        if is_root_or_infra and len(distinct_neighbor_stems) >= 2:
            cand_hubs.add(fp)
        elif bridges_competing:
            cand_hubs.add(fp)
        elif len(neighbors) >= 3 and len(distinct_neighbor_stems) >= 3:
            cand_hubs.add(fp)
        elif (not file_stems.get(fp)) and file_roles.get(fp) in ("config", "database"):
            cand_hubs.add(fp)

    # Probe which candidate hubs actually connect 2+ distinct multi-file sub-clusters vs. orchestrating ONE app
    probe_graph = nx.Graph()
    for fp in active_set:
        if fp not in cand_hubs and file_roles.get(fp) != "config":
            probe_graph.add_node(fp)
    for (a, b), plist in pair_edges.items():
        if a in cand_hubs or b in cand_hubs or a not in probe_graph or b not in probe_graph:
            continue
        if _belongs_to_competing_features(a, b, plist):
            continue
        probe_graph.add_edge(a, b)

    # Also include cross-layer shared stems in probe_graph before testing hub multiplicity
    probe_by_stem: dict[str, list[str]] = defaultdict(list)
    for fp in probe_graph.nodes:
        for st in file_stems.get(fp, set()):
            probe_by_stem[st].append(fp)
    for st, cfiles in probe_by_stem.items():
        if 2 <= len(cfiles) <= 12:
            layers_r = {file_roles.get(fp, "domain_logic") for fp in cfiles}
            has_anch = any(
                pair_edges.get((min(cfiles[i], cfiles[j]), max(cfiles[i], cfiles[j])))
                for i in range(len(cfiles))
                for j in range(i + 1, len(cfiles))
            )
            if len(layers_r) >= 2 and (has_anch or len(layers_r) >= 3):
                for other in sorted(cfiles)[1:]:
                    probe_graph.add_edge(sorted(cfiles)[0], other)

    comp_of_node: dict[str, int] = {}
    for cid, comp in enumerate(nx.connected_components(probe_graph)):
        if len(comp) >= 2:
            for node in comp:
                comp_of_node[node] = cid

    hub_files: set[str] = set()
    for h in cand_hubs:
        if file_roles.get(h) == "config":
            hub_files.add(h)
            continue
        nbs = adj_files.get(h, set())
        neighbor_comps = {comp_of_node[nb] for nb in nbs if nb in comp_of_node}
        # Also detect competing multi-file domain clusters among neighbors even if single-layer
        neighbor_competing_domains = {
            st
            for nb in nbs
            for st in file_stems.get(nb, set())
            if global_stem_freq[st] >= 2
        }
        if len(neighbor_comps) >= 2 or len(neighbor_competing_domains) >= 2:
            hub_files.add(h)

    # Build final feature-clustering graph (only genuine multi-feature splitters withheld as hubs!)
    feat_graph = nx.Graph()
    for fp in active_set:
        if fp not in hub_files and file_roles.get(fp) != "config":
            feat_graph.add_node(fp)

    for (a, b), plist in pair_edges.items():
        if a in hub_files or b in hub_files or a not in feat_graph or b not in feat_graph:
            continue
        if _belongs_to_competing_features(a, b, plist):
            continue
        base_w = max(p["weight"] for p in plist)
        if file_stems.get(a, set()) & file_stems.get(b, set()):
            base_w += 1.5
        feat_graph.add_edge(a, b, weight=base_w, relations=plist)

    # Anti-keyword-only safeguard: join by shared domain stem ONLY across DIFFERENT layers OR when structurally anchored!
    by_stem_files: dict[str, list[str]] = defaultdict(list)
    for fp in feat_graph.nodes:
        for st in file_stems.get(fp, set()):
            by_stem_files[st].append(fp)

    for st, cand_files in sorted(by_stem_files.items()):
        if len(cand_files) < 2 or len(cand_files) > 12:
            continue
        layers_represented = {file_roles.get(fp, "domain_logic") for fp in cand_files}
        has_structural_anchor = any(
            pair_edges.get((min(cand_files[i], cand_files[j]), max(cand_files[i], cand_files[j])))
            for i in range(len(cand_files))
            for j in range(i + 1, len(cand_files))
        )
        # Only bridge multi-layer feature files (`backend` + `database`/`tests`/`docs`/`frontend`) when non-generic domain matches,
        # never clustering two single-layer random files sharing one keyword without any dependency edge!
        if len(layers_represented) >= 2 and (has_structural_anchor or len(layers_represented) >= 3):
            anchor = sorted(cand_files)[0]
            for other in sorted(cand_files)[1:]:
                if not feat_graph.has_edge(anchor, other):
                    feat_graph.add_edge(
                        anchor,
                        other,
                        weight=1.4,
                        relations=[
                            {
                                "source_file": anchor,
                                "target_file": other,
                                "edge_type": f"domain_entity:{st}",
                                "status": "inferred",
                                "weight": 1.4,
                                "evidence": {
                                    "file_path": other,
                                    "line_start": 1,
                                    "line_end": 1,
                                    "snippet": f"Shared domain entity `{st}` across layers ({', '.join(sorted(layers_represented))})",
                                },
                            }
                        ],
                    )

    # Extract connected feature communities; refine large heterogeneous components via modularity if needed
    raw_clusters: list[set[str]] = []
    for comp in nx.connected_components(feat_graph):
        if len(comp) < 2:
            continue
        if len(comp) <= 10:
            raw_clusters.append(set(comp))
        else:
            sub = feat_graph.subgraph(comp)
            try:
                comms = nx.algorithms.community.greedy_modularity_communities(sub, weight="weight")
                for c in comms:
                    if len(c) >= 2:
                        raw_clusters.append(set(c))
            except Exception:
                raw_clusters.append(set(comp))

    # Build LogicalFeatureGroup records + identify multi-feature bridges (`ambiguous_files`)
    prelim_groups: list[dict[str, Any]] = []
    file_primary_feature: dict[str, str] = {}

    for idx, fset in enumerate(sorted(raw_clusters, key=lambda s: sorted(s)[0]), start=1):
        stem_counts: Counter[str] = Counter()
        for fp in fset:
            for st in file_stems.get(fp, set()):
                stem_counts[st] += 1
        top_stem = stem_counts.most_common(1)[0][0] if stem_counts else f"feature_{idx}"
        feat_name = _plural_feature_label(top_stem)

        # Avoid duplicate naming if two components picked same top_stem
        if any(g["name"] == feat_name for g in prelim_groups):
            feat_name = f"{feat_name} ({idx})"

        prelim_groups.append(
            {
                "idx": idx,
                "name": feat_name,
                "stem": top_stem,
                "files": set(fset),
            }
        )
        for fp in fset:
            file_primary_feature[fp] = feat_name

    # Detect justified multi-feature membership (`cross_cutting` / bridge files connected to 2+ features)
    multi_feature_notes: dict[str, list[str]] = {}
    for fp in active_set:
        if file_roles.get(fp) in ("docs", "config", "assets"):
            continue
        connected_features: Counter[str] = Counter()
        for nb in adj_files.get(fp, set()):
            fname = file_primary_feature.get(nb)
            if fname and fname != file_primary_feature.get(fp):
                connected_features[fname] += 1
        if fp not in file_primary_feature and len(connected_features) >= 2:
            # Hub/bridge file shared meaningfully across 2+ features -> include in justified features and flag ambiguous!
            top_feats = [f for f, _ in connected_features.most_common(3)]
            multi_feature_notes[fp] = top_feats
            for g in prelim_groups:
                if g["name"] in top_feats:
                    g["files"].add(fp)
        elif fp in file_primary_feature and connected_features:
            # Member of feature A that ALSO connects deeply to feature B+ -> keep primary + mark bridge if >=2 external links
            heavy_ext = [f for f, cnt in connected_features.items() if cnt >= 1]
            if fp in hub_files or len(heavy_ext) >= 2:
                multi_feature_notes[fp] = [file_primary_feature[fp]] + heavy_ext

    features: list[LogicalFeatureGroup] = []
    for g in prelim_groups:
        f_list = sorted(g["files"])
        layers = sorted({file_roles.get(fp, "domain_logic") for fp in f_list})
        feat_syms: list[dict[str, Any]] = []
        for fp in f_list:
            for s in syms_by_file.get(fp, []):
                if s["kind"] in ("api_route", "db_model", "sql_table", "react_component", "function", "class", "test_case", "doc_section"):
                    feat_syms.append(
                        {
                            "symbol_id": s["symbol_id"],
                            "name": s["name"],
                            "kind": s["kind"],
                            "file_path": fp,
                            "line_start": s["line_start"],
                            "line_end": s["line_end"],
                        }
                    )

        dep_rels: list[dict[str, Any]] = []
        ev_refs: list[EvidenceRef] = []
        seen_ev: set[tuple[str, int, str]] = set()
        verified_edge_count = 0
        total_edge_count = 0

        for i in range(len(f_list)):
            for j in range(i + 1, len(f_list)):
                a, b = f_list[i], f_list[j]
                for rel in pair_edges.get((a, b), []):
                    total_edge_count += 1
                    if rel["status"] == "verified":
                        verified_edge_count += 1
                    dep_rels.append(
                        {
                            "source_file": rel["source_file"],
                            "target_file": rel["target_file"],
                            "edge_type": rel["edge_type"],
                            "status": rel["status"],
                        }
                    )
                    ev = rel.get("evidence")
                    if isinstance(ev, dict) and ev.get("file_path"):
                        k = (ev["file_path"], int(ev.get("line_start") or 1), str(ev.get("snippet") or "")[:40])
                        if k not in seen_ev and len(ev_refs) < 8:
                            seen_ev.add(k)
                            ev_refs.append(
                                EvidenceRef(
                                    file_path=ev["file_path"],
                                    line_start=int(ev.get("line_start") or 1),
                                    line_end=int(ev.get("line_end") or ev.get("line_start") or 1),
                                    symbol_name=ev.get("symbol_name"),
                                    snippet=str(ev.get("snippet") or rel["edge_type"])[:200],
                                )
                            )

        # Fallback real symbol line evidence when linked primarily by cross-layer domain entity + SQL/API routes
        if len(ev_refs) < 3:
            for fp in f_list:
                fs = syms_by_file.get(fp, [])
                if fs and len(ev_refs) < 8:
                    s0 = fs[0]
                    k = (fp, int(s0["line_start"]), s0["name"])
                    if k not in seen_ev:
                        seen_ev.add(k)
                        ev_refs.append(
                            EvidenceRef(
                                file_path=fp,
                                line_start=int(s0["line_start"]),
                                line_end=int(s0["line_end"]),
                                symbol_name=s0["name"],
                                snippet=s0.get("signature") or fp,
                            )
                        )

        ambig = [fp for fp in f_list if fp in multi_feature_notes]
        ep_status = "verified" if (verified_edge_count >= 2 and total_edge_count >= 2) else ("inferred" if total_edge_count >= 1 else "heuristic")
        conf = min(0.95, round(0.58 + 0.08 * min(4, len(layers)) + (0.12 if verified_edge_count >= 1 else 0.0) - (0.08 if ambig else 0.0), 2))

        features.append(
            LogicalFeatureGroup(
                feature_id=f"feat_{g['idx']:03d}_{g['stem'][:16]}",
                name=g["name"],
                description=(
                    f"Cohesive feature grouping `{g['name']}` spanning {len(layers)} technical layer(s) "
                    f"({', '.join(layers)}) across {len(f_list)} file(s)."
                ),
                files=f_list,
                symbols=feat_syms[:40],
                layers=layers,
                dependency_relationships=dep_rels[:30],
                evidence=ev_refs,
                confidence=conf,
                epistemic_status=ep_status,  # type: ignore[arg-type]
                ambiguous_files=ambig,
            )
        )

    return features


# ---------------------------------------------------------------------------
# 2. Mixed-Responsibility Detection (Module & Folder Level)
# ---------------------------------------------------------------------------

def detect_mixed_responsibilities(
    *,
    files: list[dict[str, Any]],
    symbols: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    file_roles: dict[str, str],
    syms_by_file: dict[str, list[dict[str, Any]]],
    feature_groups: list[LogicalFeatureGroup],
    framework_eval: FrameworkEvaluationResult,
    root: Path,
    privacy: Any,
) -> list[StructuralFinding]:
    """Identify files mixing unrelated architectural concerns and folders mixing unrelated features."""
    findings: list[StructuralFinding] = []
    seq = 0

    def next_mid(prefix: str) -> str:
        nonlocal seq
        seq += 1
        return f"{prefix}_{seq:03d}"

    # Map feature membership per file
    features_by_file: dict[str, list[str]] = defaultdict(list)
    for fg in feature_groups:
        for fp in fg.files:
            features_by_file[fp].append(fg.name)

    # Intra-file symbol call edges + DB table edges
    sym_calls_in_file: dict[str, list[tuple[str, str]]] = defaultdict(list)
    sym_to_tables: dict[str, set[str]] = defaultdict(set)
    sym_by_id = {s["symbol_id"]: s for s in symbols}
    for e in edges:
        et = e.get("edge_type")
        src, tgt = e["source_id"], e["target_id"]
        if et == "calls" and src in sym_by_id:
            sfp = sym_by_id[src]["file_path"]
            raw_callee = tgt.split("::", 1)[-1].split(".")[-1]
            sym_calls_in_file[sfp].append((src, raw_callee))
        elif et == "interacts_with_table" and src in sym_by_id and tgt.startswith("sql_table::"):
            sym_to_tables[src].add(tgt.split("::", 1)[1].lower())

    for f in files:
        if f["status"] != "supported":
            continue
        fp = f["rel_path"]
        role = file_roles.get(fp, "")
        if role in ("protected", "tests", "docs", "config", "assets", "uncertain"):
            continue
        if f["language"] not in ("python", "javascript", "typescript", "jsx", "tsx"):
            continue

        fsyms = syms_by_file.get(fp, [])
        if len(fsyms) < 3:
            continue

        meta = f.get("metadata") or {}
        top_syms = [
            s
            for s in fsyms
            if s["kind"] in ("function", "class", "db_model", "react_component", "api_route")
            and not s["name"].startswith("_")
        ]
        if len(top_syms) < 3:
            continue

        # Classify distinct responsibility facets present in this module
        route_syms = [s for s in top_syms if s["kind"] == "api_route"]
        model_syms = [s for s in top_syms if s["kind"] in ("db_model", "sql_table")]
        ui_syms = [
            s
            for s in top_syms
            if s["kind"] in ("react_component", "ui_handler")
            or bool((s.get("metadata") or {}).get("ui_updates"))
            or any("render_template" in str(c).lower() for c in (s.get("metadata") or {}).get("calls", []))
        ]
        # Detect direct SQL execution / persistence logic inside functions (not just calling a repo!)
        sql_fn_syms: list[dict[str, Any]] = []
        if f["language"] == "python":
            try:
                content, _, _ = read_file_line_range(root, fp, 1, 2000, privacy)
                lines = content.splitlines()
                for s in top_syms:
                    if s["kind"] in ("function", "method"):
                        seg = "\n".join(lines[max(0, s["line_start"] - 1) : min(len(lines), s["line_end"])])
                        calls_low = " ".join(str(c).lower() for c in (s.get("metadata") or {}).get("calls", []))
                        if SQL_KW_RE.search(seg) or any(tok in calls_low for tok in ("sqlite3.connect", "create_engine", "cursor", "execute")):
                            sql_fn_syms.append(s)
            except Exception:
                pass
        for s in top_syms:
            if sym_to_tables.get(s["symbol_id"]) and s not in sql_fn_syms:
                sql_fn_syms.append(s)

        # Build intra-file cohesion graph among top-level functions/classes (excluding synthetic api_route nodes to inspect handlers + logic)
        code_units = [s for s in top_syms if s["kind"] != "api_route"]
        unit_by_name = {s["name"]: s for s in code_units}
        cohesion_g = nx.Graph()
        for s in code_units:
            cohesion_g.add_node(s["name"], sym=s)

        for i in range(len(code_units)):
            u = code_units[i]
            u_calls = {str(c).split(".")[-1] for c in (u.get("metadata") or {}).get("calls", [])}
            u_tbls = sym_to_tables.get(u["symbol_id"], set())
            u_stems = {_norm_token(w) for w in _split_identifier_words(u["name"]) if _norm_token(w)}
            u_is_route_handler = any(
                "route" in str(d).lower() or any(rt.get("metadata", {}).get("handler") == u["qualified_name"] for rt in route_syms)
                for d in (u.get("decorators") or [])
            )
            for j in range(i + 1, len(code_units)):
                v = code_units[j]
                v_calls = {str(c).split(".")[-1] for c in (v.get("metadata") or {}).get("calls", [])}
                v_tbls = sym_to_tables.get(v["symbol_id"], set())
                v_stems = {_norm_token(w) for w in _split_identifier_words(v["name"]) if _norm_token(w)}
                v_is_route_handler = any(
                    "route" in str(d).lower() or any(rt.get("metadata", {}).get("handler") == v["qualified_name"] for rt in route_syms)
                    for d in (v.get("decorators") or [])
                )
                connected = (
                    (v["name"] in u_calls or u["name"] in v_calls)
                    or bool(u_tbls & v_tbls)
                    or bool(u_stems & v_stems)
                    or (u_is_route_handler and v_is_route_handler)
                )
                if connected:
                    cohesion_g.add_edge(u["name"], v["name"])

        components = [sorted(c) for c in nx.connected_components(cohesion_g)]
        has_api = bool(route_syms) or any("request." in str(r) for s in top_syms for r in (s.get("metadata") or {}).get("request_parsing", []))
        has_persistence = bool(model_syms) or bool(sql_fn_syms)
        has_ui = bool(ui_syms)
        has_unconnected_domain = len(components) >= 3 and len(code_units) >= 6

        detected_concerns: list[str] = []
        concern_evidence: list[EvidenceRef] = []
        concern_symbols: list[str] = []

        if has_api:
            rs0 = route_syms[0] if route_syms else top_syms[0]
            detected_concerns.append("HTTP API routing / request handling")
            concern_evidence.append(
                EvidenceRef(file_path=fp, line_start=rs0["line_start"], line_end=rs0["line_end"], symbol_name=rs0["name"], snippet=rs0["signature"])
            )
            concern_symbols.append(rs0["name"])
        if has_persistence:
            ps0 = model_syms[0] if model_syms else sql_fn_syms[0]
            detected_concerns.append("database ORM schema / SQL persistence")
            concern_evidence.append(
                EvidenceRef(file_path=fp, line_start=ps0["line_start"], line_end=ps0["line_end"], symbol_name=ps0["name"], snippet=ps0["signature"])
            )
            concern_symbols.append(ps0["name"])
        if has_ui:
            us0 = ui_syms[0]
            detected_concerns.append("UI rendering / presentation")
            concern_evidence.append(
                EvidenceRef(file_path=fp, line_start=us0["line_start"], line_end=us0["line_end"], symbol_name=us0["name"], snippet=us0["signature"])
            )
            concern_symbols.append(us0["name"])

        # Flag architectural layer mixing when incompatible responsibilities coexist (`API + Persistence + UI`,
        # `ORM model + API/UI`, or `API + persistence + unrelated domain clusters`)
        layer_mix_trigger = (
            (len(detected_concerns) >= 3)
            or (bool(model_syms) and (has_api or has_ui))
            or (has_api and has_ui and not any(tgt_s in framework_eval.preserved_files for tgt_s in [fp]))
            or (has_persistence and has_ui)
        )
        # Disjoint unrelated feature/domain clusters in one module (`>= 3` disconnected components with distinct non-empty domain stems!)
        component_stems = [
            {_norm_token(w) for n in comp for w in _split_identifier_words(n) if _norm_token(w)}
            for comp in components
        ]
        distinct_comp_stems = len({st for sset in component_stems for st in sset})
        disjoint_cluster_trigger = (len(components) >= 3 and len(code_units) >= 6 and distinct_comp_stems >= 3)

        if layer_mix_trigger or disjoint_cluster_trigger:
            if disjoint_cluster_trigger and not layer_mix_trigger:
                detected_concerns.append(f"{len(components)} disconnected symbol clusters ({distinct_comp_stems} distinct domain stems)")
                for comp in components[:3]:
                    s0 = unit_by_name[comp[0]]
                    concern_symbols.extend(comp[:2])
                    concern_evidence.append(
                        EvidenceRef(file_path=fp, line_start=s0["line_start"], line_end=s0["line_end"], symbol_name=s0["name"], snippet=s0["signature"])
                    )
            elif len(components) >= 2 and not layer_mix_trigger:
                continue

            sev = "high" if (len(detected_concerns) >= 3 or (layer_mix_trigger and disjoint_cluster_trigger)) else "medium"
            conf = 0.88 if (layer_mix_trigger and concern_evidence) else 0.78
            cluster_summary = "; ".join(", ".join(c[:3]) for c in components[:4])
            findings.append(
                StructuralFinding(
                    finding_id=next_mid("mixed_module"),
                    category="logical",
                    severity=sev,  # type: ignore[arg-type]
                    title=f"Module `{fp}` mixes unrelated responsibilities",
                    reason=(
                        f"`{fp}` combines {', '.join(detected_concerns)}. "
                        f"Intra-file symbol graph shows {len(components)} weakly/unconnected component(s): [{cluster_summary}]."
                    ),
                    affected_files=[fp],
                    affected_dirs=[PurePosixPath(fp).parent.as_posix() if "/" in fp else "."],
                    evidence=concern_evidence[:6],
                    confidence=conf,
                    consequences="Coupling distinct concerns (e.g., routing, ORM schema, UI, or unrelated utilities) in one file increases blast radius and hampers reuse/testing.",
                    recommendation=(
                        "Consider splitting separate concerns into dedicated modules (e.g., routes/controllers, domain services, DB models/repositories, and UI presentation) without automatic refactoring."
                    ),
                    detection_method="ast_and_cohesion_graph",
                    epistemic_status="verified" if layer_mix_trigger else "inferred",
                    symbol_names=sorted(set(concern_symbols))[:12],
                )
            )

    # Folder-level mixed unrelated features (strictly avoiding horizontal layers & framework app folders!)
    horizontal_layer_dirs = {
        "routes",
        "routers",
        "api",
        "controllers",
        "services",
        "models",
        "schemas",
        "db",
        "database",
        "components",
        "hooks",
        "pages",
        "views",
        "utils",
        "tests",
        "test",
        "docs",
        "config",
        "frontend",
        "backend",
        "src",
    }
    by_dir_files: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in files:
        if f["status"] == "supported" and f["rel_path"] not in framework_eval.preserved_files:
            d = PurePosixPath(f["rel_path"]).parent.as_posix() if "/" in f["rel_path"] else "."
            if d in framework_eval.preserved_dirs:
                continue
            by_dir_files[d].append(f)

    for dpath, dfiles in sorted(by_dir_files.items()):
        leaf_dir = dpath.split("/")[-1].lower() if dpath != "." else ""
        leaf_tokens = set(re.split(r"[/._-]+", leaf_dir)) if leaf_dir else set()
        if leaf_dir in horizontal_layer_dirs or len(dfiles) < 3 or dpath == ".":
            continue
        dir_file_set = {f["rel_path"] for f in dfiles}
        feats_here: dict[str, list[str]] = defaultdict(list)
        stem_groups: dict[str, list[str]] = defaultdict(list)
        roles_here: set[str] = set()
        for f in dfiles:
            fp = f["rel_path"]
            roles_here.add(file_roles.get(fp, "domain_logic"))
            for fg_name in features_by_file.get(fp, []):
                feats_here[fg_name].append(fp)
            stems = _extract_file_domain_stems(fp, syms_by_file.get(fp, []), {}, {}) - leaf_tokens
            if stems:
                stem_groups[sorted(stems)[0]].append(fp)

        internal_edges_here = sum(
            1
            for e in edges
            if e.get("edge_type") == "imports_file"
            and e["source_id"].startswith("file::")
            and e["target_id"].startswith("file::")
            and e["source_id"].split("::", 1)[1] in dir_file_set
            and e["target_id"].split("::", 1)[1] in dir_file_set
            and e["source_id"] != e["target_id"]
        )

        is_catchall = bool(leaf_tokens & {"misc", "old", "temp", "tmp", "stuff", "junk", "common", "dump", "legacy"})
        mixed_feats = (len(feats_here) >= 3) or (is_catchall and len(feats_here) >= 2)
        mixed_unrelated_domains = (
            internal_edges_here == 0
            and ((is_catchall and len(stem_groups) >= 2) or (len(stem_groups) >= 3 and len(dfiles) >= 3))
        )
        if mixed_feats or mixed_unrelated_domains:
            source_buckets = feats_here if mixed_feats else {f"domain:{k}": v for k, v in stem_groups.items()}
            sample_ev = []
            for fn, flist in list(sorted(source_buckets.items()))[:4]:
                fp0 = flist[0]
                s0 = syms_by_file.get(fp0, [{}])[0] if syms_by_file.get(fp0) else {}
                sample_ev.append(
                    EvidenceRef(
                        file_path=fp0,
                        line_start=int(s0.get("line_start") or 1),
                        line_end=int(s0.get("line_end") or 1),
                        symbol_name=s0.get("name"),
                        snippet=f"Unrelated item `{fn}` inside `{dpath}`",
                    )
                )
            findings.append(
                StructuralFinding(
                    finding_id=next_mid("mixed_feature_dir"),
                    category="structural",
                    severity="medium",
                    title=f"Folder `{dpath}` combines {len(source_buckets)} unrelated feature/domain items",
                    reason=(
                        f"Directory `{dpath}` mixes distinct features/domains ({', '.join(sorted(source_buckets.keys()))}) across roles ({', '.join(sorted(roles_here))}) with weak intra-folder cohesion."
                    ),
                    affected_files=sorted(dir_file_set)[:12],
                    affected_dirs=[dpath],
                    evidence=sample_ev,
                    confidence=0.84 if mixed_feats else 0.78,
                    consequences="Unrelated features share one catch-all directory, obscuring ownership and coupling unrelated changes.",
                    recommendation=f"Separate distinct features out of `{dpath}` into feature-specific or layer-specific subdirectories.",
                    detection_method="feature_cohesion_analysis",
                    epistemic_status="verified" if mixed_feats else "inferred",
                )
            )

    return findings


# ---------------------------------------------------------------------------
# 3. Language-Aware Unused Symbol Detection (Python AST + JS/TS Tree-sitter)
# ---------------------------------------------------------------------------

def _inspect_python_file_usage(content: str, file_path: str) -> dict[str, Any]:
    """Extract Python AST symbol declarations, internal Name/Attribute refs, __all__, decorators, and dynamic flags."""
    info: dict[str, Any] = {
        "decls": [],
        "__all__": set(),
        "wildcard_imported_from": set(),
        "imported_names": set(),
        "referenced_names": set(),
        "referenced_attrs": set(),
        "string_literals": set(),
        "has_dynamic_dispatch": False,
        "parsed": False,
    }
    try:
        tree = ast.parse(content, filename=file_path)
    except SyntaxError:
        return info
    info["parsed"] = True

    def _rec_names(node: ast.AST, target_set: set[str]) -> None:
        if isinstance(node, (ast.Constant,)) and isinstance(node.value, str):
            target_set.add(node.value)
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            for el in node.elts:
                _rec_names(el, target_set)

    # First collect declarations cleanly along with exact decorator lines and base classes
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            decs = [ast.unparse(d) for d in node.decorator_list]
            info["decls"].append(
                {
                    "name": node.name,
                    "qname": node.name,
                    "kind": "function",
                    "line_start": node.lineno,
                    "line_end": node.end_lineno or node.lineno,
                    "decorators": decs,
                    "bases": [],
                    "sig": f"def {node.name}(...)",
                }
            )
        elif isinstance(node, ast.ClassDef):
            decs = [ast.unparse(d) for d in node.decorator_list]
            bases = [ast.unparse(b) for b in node.bases]
            info["decls"].append(
                {
                    "name": node.name,
                    "qname": node.name,
                    "kind": "class",
                    "line_start": node.lineno,
                    "line_end": node.end_lineno or node.lineno,
                    "decorators": decs,
                    "bases": bases,
                    "sig": f"class {node.name}",
                }
            )
            for stmt in node.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    m_decs = [ast.unparse(d) for d in stmt.decorator_list]
                    info["decls"].append(
                        {
                            "name": stmt.name,
                            "qname": f"{node.name}.{stmt.name}",
                            "kind": "method",
                            "line_start": stmt.lineno,
                            "line_end": stmt.end_lineno or stmt.lineno,
                            "decorators": m_decs,
                            "bases": bases,
                            "sig": f"def {node.name}.{stmt.name}(...)",
                        }
                    )
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    if t.id == "__all__":
                        _rec_names(node.value, info["__all__"])
                    elif t.id.isupper() and len(t.id) >= 3 and not t.id.startswith("_"):
                        info["decls"].append(
                            {
                                "name": t.id,
                                "qname": t.id,
                                "kind": "constant",
                                "line_start": node.lineno,
                                "line_end": node.end_lineno or node.lineno,
                                "decorators": [],
                                "bases": [],
                                "sig": f"{t.id} = ...",
                            }
                        )
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            tid = node.target.id
            if tid.isupper() and len(tid) >= 3 and not tid.startswith("_"):
                info["decls"].append(
                    {
                        "name": tid,
                        "qname": tid,
                        "kind": "constant",
                        "line_start": node.lineno,
                        "line_end": node.end_lineno or node.lineno,
                        "decorators": [],
                        "bases": [],
                        "sig": f"{tid}: ...",
                    }
                )
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == "__all__":
            _rec_names(node.value, info["__all__"])

    # Walk ENTIRE AST for references, imports, and dynamic reflection indicators
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            info["referenced_names"].add(node.id)
        elif isinstance(node, ast.Attribute):
            info["referenced_attrs"].add(node.attr)
        elif isinstance(node, ast.ImportFrom):
            for al in node.names:
                if al.name == "*":
                    if node.module:
                        info["wildcard_imported_from"].add(node.module)
                    info["has_dynamic_dispatch"] = True
                else:
                    info["imported_names"].add(al.name)
        elif isinstance(node, ast.Call):
            fn = node.func
            fn_name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if fn_name in ("getattr", "globals", "locals", "eval", "exec", "import_module", "__import__"):
                info["has_dynamic_dispatch"] = True
            # Detect decorator/callback identifiers passed as keywords/args or decorators
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value.strip()
            if val.isidentifier() and len(val) >= 3:
                info["string_literals"].add(val)

    return info


def _inspect_jsts_file_usage(content: str, lang: str) -> dict[str, Any]:
    """Inspect JS/JSX/TS/TSX identifiers, exports, JSX tags, and dynamic lookups via Tree-sitter."""
    info: dict[str, Any] = {
        "decls": [],
        "exports": set(),
        "referenced_identifiers": set(),
        "referenced_props": set(),
        "string_literals": set(),
        "has_dynamic_dispatch": False,
        "parsed": False,
    }
    ts_lang_key = "tsx" if lang in ("tsx", "jsx") else ("typescript" if lang == "typescript" else "javascript")
    try:
        parser = ts.Parser(_get_language(ts_lang_key))
        tree = parser.parse(content.encode("utf-8", errors="replace"))
        root = tree.root_node
    except Exception:
        return info
    info["parsed"] = True
    lines = content.splitlines()

    def _span(n: Any) -> tuple[int, int]:
        return n.start_point[0] + 1, n.end_point[0] + 1

    def _is_exported(node: Any) -> bool:
        cur = node.parent
        while cur is not None:
            if cur.type == "export_statement":
                return True
            if cur.type in ("program", "statement_block"):
                break
            cur = cur.parent
        return False

    decl_name_node_ids: set[int] = set()

    for n in _walk(root):
        if n.type == "function_declaration":
            nn = n.child_by_field_name("name")
            if nn:
                decl_name_node_ids.add(nn.id)
                name = _node_text(nn).strip()
                ls, le = _span(n)
                exported = _is_exported(n)
                if exported:
                    info["exports"].add(name)
                info["decls"].append(
                    {"name": name, "qname": name, "kind": "function", "line_start": ls, "line_end": le, "exported": exported, "sig": f"function {name}(...)"}
                )
        elif n.type == "class_declaration":
            nn = n.child_by_field_name("name")
            if nn:
                decl_name_node_ids.add(nn.id)
                name = _node_text(nn).strip()
                ls, le = _span(n)
                exported = _is_exported(n)
                if exported:
                    info["exports"].add(name)
                info["decls"].append(
                    {"name": name, "qname": name, "kind": "class", "line_start": ls, "line_end": le, "exported": exported, "sig": f"class {name}"}
                )
        elif n.type == "variable_declarator":
            nn = n.child_by_field_name("name")
            val = n.child_by_field_name("value")
            if nn and val and nn.type == "identifier":
                decl_name_node_ids.add(nn.id)
                name = _node_text(nn).strip()
                ls, le = _span(n)
                exported = _is_exported(n)
                if exported:
                    info["exports"].add(name)
                if val.type in ("arrow_function", "function_expression"):
                    info["decls"].append(
                        {"name": name, "qname": name, "kind": "function", "line_start": ls, "line_end": le, "exported": exported, "sig": f"const {name} = (...) => ..."}
                    )
                elif name.isupper() and len(name) >= 3:
                    info["decls"].append(
                        {"name": name, "qname": name, "kind": "constant", "line_start": ls, "line_end": le, "exported": exported, "sig": f"const {name} = ..."}
                    )
        elif n.type == "export_statement":
            txt = _node_text(n)
            if "default" in txt[:30]:
                for idn in _walk(n):
                    if idn.type in ("identifier", "type_identifier"):
                        info["exports"].add(_node_text(idn).strip())
            # `export { foo, bar }`
            for sub in _walk(n):
                if sub.type == "export_specifier":
                    nm = sub.child_by_field_name("name")
                    if nm:
                        info["exports"].add(_node_text(nm).strip())
        elif n.type == "subscript_expression":
            idx_n = n.child_by_field_name("index")
            if idx_n and idx_n.type not in ("number", "string"):
                info["has_dynamic_dispatch"] = True

    for n in _walk(root):
        if n.type == "identifier" and n.id not in decl_name_node_ids:
            info["referenced_identifiers"].add(_node_text(n).strip())
        elif n.type == "property_identifier" and n.parent and n.parent.type != "method_definition":
            info["referenced_props"].add(_node_text(n).strip())
        elif n.type in ("jsx_opening_element", "jsx_self_closing_element"):
            tag = n.child_by_field_name("name")
            if tag:
                info["referenced_identifiers"].add(_node_text(tag).strip().split(".")[0])
        elif n.type == "string":
            raw_s = _node_text(n).strip("'\"` ")
            if raw_s.isidentifier() and len(raw_s) >= 3:
                info["string_literals"].add(raw_s)

    if any(tok in content for tok in ("module.exports", "window[", "globalThis[", "eval(")):
        info["has_dynamic_dispatch"] = True

    info["snippet_lines"] = lines
    return info


def detect_unused_symbols(
    *,
    files: list[dict[str, Any]],
    symbols: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    file_roles: dict[str, str],
    syms_by_file: dict[str, list[dict[str, Any]]],
    file_imports_in: dict[str, set[str]],
    framework_eval: FrameworkEvaluationResult,
    root: Path,
    privacy: Any,
) -> tuple[list[UnusedSymbolCandidate], list[StructuralFinding]]:
    """Detect unused functions, classes, methods, constants with strict export, framework, and dynamic safeguards."""
    candidates: list[UnusedSymbolCandidate] = []
    findings: list[StructuralFinding] = []

    py_usage: dict[str, dict[str, Any]] = {}
    js_usage: dict[str, dict[str, Any]] = {}

    global_py_refs: set[str] = set()
    global_py_attrs: set[str] = set()
    global_py_imported_names: set[str] = set()
    global_py_strings: set[str] = set()
    wildcard_modules: set[str] = set()

    global_js_refs: set[str] = set()
    global_js_props: set[str] = set()
    global_js_strings: set[str] = set()
    global_html_refs: set[str] = set()
    global_called_short_names: set[str] = set()
    script_entry_targets: set[tuple[str, str]] = set()
    script_entry_files: set[str] = set()

    for e in edges:
        if e.get("edge_type") in ("calls", "calls_symbol", "routes_to", "routes_to_ref", "tests"):
            tgt = e["target_id"].split("::", 1)[-1]
            global_called_short_names.add(tgt.split(".")[-1])

    for f in files:
        if f["status"] != "supported":
            continue
        fp = f["rel_path"]
        lang = f["language"]
        meta = f.get("metadata") or {}
        for _, sv in (meta.get("scripts") or {}).items():
            sv_str = str(sv)
            m_ep = re.search(r"([A-Za-z_][A-Za-z0-9_.]*):([A-Za-z_][A-Za-z0-9_.]*)", sv_str)
            if m_ep:
                script_entry_targets.add((m_ep.group(1), m_ep.group(2).split(".")[0]))
            for m_js in re.findall(r"([A-Za-z0-9_./-]+\.(?:py|js|jsx|ts|tsx))", sv_str):
                script_entry_files.add(m_js.lstrip("./"))
        if isinstance(meta.get("main"), str):
            script_entry_files.add(meta["main"].lstrip("./"))

        try:
            content, _, _ = read_file_line_range(root, fp, 1, 20000, privacy)
        except Exception:
            continue

        if fp.endswith(("pyproject.toml", "setup.cfg", "setup.py")):
            for m_ep in re.finditer(r"['\"]([A-Za-z_][A-Za-z0-9_.]*):([A-Za-z_][A-Za-z0-9_.]*)['\"]", content):
                script_entry_targets.add((m_ep.group(1), m_ep.group(2).split(".")[0]))
            for m_cfg in re.finditer(r"^\s*[A-Za-z0-9_-]+\s*=\s*([A-Za-z_][A-Za-z0-9_.]*):([A-Za-z_][A-Za-z0-9_.]*)\s*$", content, re.MULTILINE):
                script_entry_targets.add((m_cfg.group(1), m_cfg.group(2).split(".")[0]))
        elif fp.endswith("package.json"):
            for m_js in re.findall(r"([A-Za-z0-9_./-]+\.(?:js|jsx|ts|tsx|mjs|cjs))", content):
                script_entry_files.add(m_js.lstrip("./"))

        if lang == "python":
            u = _inspect_python_file_usage(content, fp)
            py_usage[fp] = u
            global_py_refs.update(u["referenced_names"])
            global_py_attrs.update(u["referenced_attrs"])
            global_py_imported_names.update(u["imported_names"])
            global_py_strings.update(u["string_literals"])
            wildcard_modules.update(u["wildcard_imported_from"])
        elif lang in ("javascript", "typescript", "jsx", "tsx"):
            u = _inspect_jsts_file_usage(content, lang)
            js_usage[fp] = u
            global_js_refs.update(u["referenced_identifiers"])
            global_js_props.update(u["referenced_props"])
            global_js_strings.update(u["string_literals"])
        elif lang == "html":
            for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", content):
                global_html_refs.add(m.group(1))

    # Cross-file reference tracking scoped cleanly to non-declaring files too
    other_py_refs: dict[str, set[str]] = {}
    all_py_files = list(py_usage.keys())
    for fp in all_py_files:
        acc: set[str] = set()
        for other_fp, u in py_usage.items():
            if other_fp == fp:
                continue
            acc.update(u["referenced_names"])
            acc.update(u["referenced_attrs"])
            acc.update(u["imported_names"])
        other_py_refs[fp] = acc

    other_js_refs: dict[str, set[str]] = {}
    for fp in js_usage:
        acc = set(global_html_refs)
        for other_fp, u in js_usage.items():
            if other_fp == fp:
                continue
            acc.update(u["referenced_identifiers"])
            acc.update(u["referenced_props"])
        other_js_refs[fp] = acc

    sym_lookup = {(s["file_path"], s["qualified_name"], int(s["line_start"])): s["symbol_id"] for s in symbols}

    # Analyze Python declarations cleanly
    for fp, u in sorted(py_usage.items()):
        if not u["parsed"]:
            continue
        role = file_roles.get(fp, "")
        fname = PurePosixPath(fp).name.lower()
        if role in ("tests", "docs", "config", "protected") or fname == "__init__.py":
            continue

        all_exports = set(u["__all__"])
        mod_stem = PurePosixPath(fp).stem
        dotted_mod = fp[: -len(".py")].replace("/", ".")
        has_wildcard_export = dotted_mod in wildcard_modules or mod_stem in wildcard_modules
        file_has_dynamic = bool(u["has_dynamic_dispatch"])
        other_refs = other_py_refs.get(fp, set())
        lines_cache: list[str] | None = None

        for decl in u["decls"]:
            name = decl["name"]
            qname = decl["qname"]
            kind = decl["kind"]
            ls, le = int(decl["line_start"]), int(decl["line_end"])

            # Exclusions & safeguards
            if name in DUNDER_AND_HOOK_METHODS or name in TEST_FIXTURE_OR_HOOK_NAMES:
                continue
            if (fp, name) in framework_eval.registered_symbols or (fp, qname) in framework_eval.registered_symbols:
                continue
            if name in all_exports or qname in all_exports:
                continue
            if name in PYTHON_ENTRY_NAMES and kind in ("function", "constant"):
                continue
            if any(
                (dotted_mod == ep_mod or dotted_mod.endswith(f".{ep_mod}") or fp in script_entry_files) and name == ep_fn
                for ep_mod, ep_fn in script_entry_targets
            ):
                continue
            if fp in script_entry_files and kind == "function" and name in ("main", "cli", "run", "start"):
                continue
            reg_tokens = set(framework_eval.registered_decorator_tokens) | {
                "register",
                "hook",
                "listener",
                "subscribe",
                "endpoint",
                "mcp",
                "tool",
            }
            if any(tok in dec.lower() for dec in decl["decorators"] for tok in reg_tokens):
                continue
            if kind == "method" and any(
                any(b_tok in b.lower() for b_tok in ("testcase", "basemodel", "model", "exception", "abc", "middleware", "migration", "view"))
                for b in decl["bases"]
            ):
                continue

            # Check intra-file and cross-file static usage
            is_used_intra = (name in u["referenced_names"]) or (name in u["referenced_attrs"])
            is_used_cross = (name in other_refs) or (name in global_called_short_names) or (name in global_html_refs)
            if is_used_intra or is_used_cross:
                continue

            # Dynamic / string-reflection / wildcard safeguard -> mark UNKNOWN, never verified_unused!
            mentioned_in_string = (name in u["string_literals"]) or (name in global_py_strings)
            if file_has_dynamic or has_wildcard_export or mentioned_in_string:
                status = "unknown"
                ep_reason = (
                    "Dynamic dispatch (`getattr`/`globals`/`importlib`/`eval`), wildcard import, or string reference detected; cannot safely classify as dead code."
                )
                conf = 0.42
            elif kind == "method":
                status = "probable_unused"
                ep_reason = f"Method `{qname}` has no static attribute/call references in workspace (polymorphic or dynamic dispatch still possible)."
                conf = 0.72
            elif fp in file_imports_in and file_imports_in[fp]:
                status = "verified_unused"
                ep_reason = f"{kind.capitalize()} `{qname}` is not referenced inside `{fp}`, not imported/called across files, and not listed in `__all__`."
                conf = 0.88
            else:
                status = "verified_unused"
                ep_reason = f"{kind.capitalize()} `{qname}` has no static callers, decorators, or `__all__` export."
                conf = 0.86

            if lines_cache is None:
                try:
                    txt, _, _ = read_file_line_range(root, fp, 1, 20000, privacy)
                    lines_cache = txt.splitlines()
                except Exception:
                    lines_cache = []
            snip = lines_cache[ls - 1].strip()[:180] if 0 < ls <= len(lines_cache) else decl["sig"]
            sid = sym_lookup.get((fp, qname, ls), f"{fp}::{kind}::{qname}::{ls}")
            candidates.append(
                UnusedSymbolCandidate(
                    symbol_id=sid,
                    name=name,
                    qualified_name=qname,
                    kind=kind,  # type: ignore[arg-type]
                    language="python",
                    file_path=fp,
                    line_start=ls,
                    line_end=le,
                    status=status,  # type: ignore[arg-type]
                    detection_method="python_ast",
                    confidence=conf,
                    reason=ep_reason,
                    evidence=EvidenceRef(file_path=fp, line_start=ls, line_end=le, symbol_name=qname, snippet=snip),
                    exclusion_checked=["__all__", "decorators", "entry_points", "dynamic_dispatch", "cross_file_refs"],
                )
            )

    # Analyze JS / TS unreferenced declarations cleanly
    for fp, u in sorted(js_usage.items()):
        if not u["parsed"]:
            continue
        role = file_roles.get(fp, "")
        fname = PurePosixPath(fp).name.lower()
        if role in ("tests", "docs", "config", "protected") or fname.startswith(("index.", "main.", "app.")):
            continue
        file_has_dynamic = bool(u["has_dynamic_dispatch"])
        other_refs = other_js_refs.get(fp, set())
        lines_cache = u.get("snippet_lines") or []

        for decl in u["decls"]:
            name = decl["name"]
            ls, le = int(decl["line_start"]), int(decl["line_end"])
            if name in DUNDER_AND_HOOK_METHODS or (fp, name) in framework_eval.registered_symbols:
                continue
            if decl.get("exported") or name in u["exports"]:
                # Respect public module / component exports cleanly so shared APIs aren't falsely flagged
                continue
            if fp in script_entry_files and name in ("main", "cli", "start", "handler"):
                continue
            used_intra = name in u["referenced_identifiers"] or name in u["referenced_props"]
            used_cross = name in other_refs or name in global_called_short_names
            if used_intra or used_cross:
                continue
            if file_has_dynamic or name in u["string_literals"] or name in global_js_strings:
                status = "unknown"
                reason = "Dynamic property lookup or string reference present in JS/TS module; cannot reliably mark unused."
                conf = 0.4
            else:
                status = "verified_unused"
                reason = f"Local unexported {decl['kind']} `{name}` is never referenced within `{fp}` or templates."
                conf = 0.85

            snip = lines_cache[ls - 1].strip()[:180] if 0 < ls <= len(lines_cache) else decl["sig"]
            sid = sym_lookup.get((fp, name, ls), f"{fp}::{decl['kind']}::{name}::{ls}")
            candidates.append(
                UnusedSymbolCandidate(
                    symbol_id=sid,
                    name=name,
                    qualified_name=decl.get("qname") or name,
                    kind=decl["kind"],  # type: ignore[arg-type]
                    language="typescript" if fp.endswith((".ts", ".tsx")) else "javascript",
                    file_path=fp,
                    line_start=ls,
                    line_end=le,
                    status=status,  # type: ignore[arg-type]
                    detection_method="treesitter_ast",
                    confidence=conf,
                    reason=reason,
                    evidence=EvidenceRef(file_path=fp, line_start=ls, line_end=le, symbol_name=name, snippet=snip),
                    exclusion_checked=["esm_exports", "jsx_tags", "dynamic_dispatch", "html_handlers"],
                )
            )

    # Emit consolidated advisory StructuralFindings separated by verified/probable vs unknown-dynamic!
    static_unused = [c for c in candidates if c.status in ("verified_unused", "probable_unused")]
    dynamic_uncertain = [c for c in candidates if c.status == "unknown"]

    if static_unused:
        findings.append(
            StructuralFinding(
                finding_id="unused_symbols_001",
                category="duplicate",
                severity="low" if len(static_unused) <= 3 else "medium",
                title=f"{len(static_unused)} candidate unused symbol(s) detected across codebase",
                reason=(
                    "Static AST and cross-file reference checks found declarations without observed callers, decorators, exports, or dynamic dispatch: "
                    + ", ".join(f"`{c.file_path}:{c.name}` ({c.status})" for c in static_unused[:6])
                    + "."
                ),
                affected_files=sorted({c.file_path for c in static_unused})[:15],
                affected_dirs=sorted({PurePosixPath(c.file_path).parent.as_posix() if "/" in c.file_path else "." for c in static_unused}),
                evidence=[c.evidence for c in static_unused[:6]],
                confidence=round(sum(c.confidence for c in static_unused) / len(static_unused), 2),
                consequences="Dead helpers/classes increase cognitive load and confuse safe refactoring scope (review manually; SWI never auto-deletes code).",
                recommendation="Confirm no external entrypoints or plugins consume these symbols before manual cleanup.",
                detection_method="python_ast+treesitter_ast",
                epistemic_status="verified" if any(c.status == "verified_unused" for c in static_unused) else "inferred",
                symbol_names=[c.qualified_name for c in static_unused[:15]],
            )
        )

    if dynamic_uncertain:
        findings.append(
            StructuralFinding(
                finding_id="unused_symbols_dynamic_001",
                category="dependency",
                severity="informational",
                title=f"{len(dynamic_uncertain)} symbol(s) kept uncertain due to dynamic dispatch or reflection",
                reason=(
                    "Symbols reside in modules using `getattr`/`globals`/`importlib`/`eval`/bracket lookups, so static absence of callers does not prove they are dead."
                ),
                affected_files=sorted({c.file_path for c in dynamic_uncertain})[:12],
                affected_dirs=sorted({PurePosixPath(c.file_path).parent.as_posix() if "/" in c.file_path else "." for c in dynamic_uncertain}),
                evidence=[c.evidence for c in dynamic_uncertain[:5]],
                confidence=0.42,
                consequences="Dynamic callers are invisible to static AST matching; treating them as dead code risks runtime failures.",
                recommendation="Do not delete dynamically dispatched symbols without runtime verification.",
                detection_method="dynamic_safeguard_check",
                epistemic_status="unresolved_dynamic",
                symbol_names=[c.qualified_name for c in dynamic_uncertain[:12]],
            )
        )

    return candidates, findings


# ---------------------------------------------------------------------------
# 4. Architectural Dependency & Boundary Analysis
# ---------------------------------------------------------------------------

def analyze_architecture_boundaries(
    *,
    files: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    file_roles: dict[str, str],
    syms_by_file: dict[str, list[dict[str, Any]]],
    sym_by_id: dict[str, dict[str, Any]],
    feature_groups: list[LogicalFeatureGroup],
    framework_eval: FrameworkEvaluationResult,
    protected_files: set[str],
) -> tuple[ArchitecturalSummary, list[StructuralFinding]]:
    """Infer architectural layers cleanly and report high-confidence boundary violations & component cycles."""
    active_files = [
        f
        for f in files
        if f["status"] not in ("excluded_secret", "excluded_ignored")
        and f["rel_path"] not in protected_files
    ]
    file_by_path = {f["rel_path"]: f for f in active_files}

    layer_map: dict[str, ArchitectureLayerAssignment] = {}
    ambiguous_files: list[str] = []

    for f in active_files:
        fp = f["rel_path"]
        role = file_roles.get(fp, "uncertain")
        fsyms = syms_by_file.get(fp, [])
        ev = (
            EvidenceRef(
                file_path=fp,
                line_start=int(fsyms[0]["line_start"]),
                line_end=int(fsyms[0]["line_end"]),
                symbol_name=fsyms[0]["name"],
                snippet=fsyms[0].get("signature") or fp,
            )
            if fsyms
            else EvidenceRef(file_path=fp, line_start=1, line_end=1, snippet=f.get("purpose_hint") or fp)
        )

        if fp in framework_eval.layer_hints:
            lay, src_kind, conf, rat = framework_eval.layer_hints[fp]
            layer_map[fp] = ArchitectureLayerAssignment(
                file_path=fp, layer=lay, source=src_kind, confidence=conf, rationale=rat, evidence=ev  # type: ignore[arg-type]
            )
            continue

        if role == "frontend":
            lay, conf, rat = "presentation", 0.88, "Frontend / UI components or client script"
        elif role == "backend_api":
            lay, conf, rat = "api", 0.9, "Backend API route handlers / app entrypoint"
        elif role == "database":
            lay, conf, rat = "persistence", 0.9, "ORM model classes or SQL table schema"
        elif role == "domain_logic":
            lay, conf, rat = "service_domain", 0.8, "Core domain / business logic helpers"
        elif role in ("standalone_c", "standalone_java"):
            lay, conf, rat = "service_domain", 0.85, f"Independent standalone executable program (`{role}`)"
        elif role == "compiled_artifact":
            lay, conf, rat = "infrastructure", 0.8, "Compiled binary/bytecode artifact (not source runtime layer)"
        elif role == "tests":
            lay, conf, rat = "tests", 0.95, "Automated test suite module"
        elif role == "docs":
            lay, conf, rat = "docs", 0.95, "Documentation specification"
        elif role == "config":
            lay, conf, rat = "infrastructure", 0.9, "Configuration / manifest / build script"
        else:
            lay, conf, rat = "ambiguous", 0.45, "Insufficient evidence to assign architectural layer"
            ambiguous_files.append(fp)

        layer_map[fp] = ArchitectureLayerAssignment(
            file_path=fp, layer=lay, source="inferred", confidence=conf, rationale=rat, evidence=ev  # type: ignore[arg-type]
        )

    # Feature map per file (only primary non-ambiguous feature so bridge files don't trigger false cross-feature violations)
    feat_of_file: dict[str, str] = {}
    ambiguous_feat_files: set[str] = set()
    for fg in feature_groups:
        ambiguous_feat_files.update(fg.ambiguous_files)
        for fp in fg.files:
            if fp not in fg.ambiguous_files:
                feat_of_file.setdefault(fp, fg.name)

    violations: list[ArchitecturalViolation] = []
    seen_viol: set[tuple[str, str, str]] = set()
    v_seq = 0

    def _next_vid() -> str:
        nonlocal v_seq
        v_seq += 1
        return f"arch_v_{v_seq:03d}"

    # Inspect directed static dependencies (`imports_file`, `calls_symbol`, `uses_model`)
    comp_graph = nx.DiGraph()
    comp_edge_evidence: dict[tuple[str, str], list[tuple[str, str, EvidenceRef]]] = defaultdict(list)

    for e in edges:
        et = e.get("edge_type")
        if et not in ("imports_file", "uses_model", "calls_symbol"):
            continue
        if et == "calls_symbol" and e.get("status") != "verified":
            continue
        src, tgt = e["source_id"], e["target_id"]
        sfp = src.split("::", 1)[1] if src.startswith("file::") else sym_by_id.get(src, {}).get("file_path", "")
        tfp = tgt.split("::", 1)[1] if tgt.startswith("file::") else sym_by_id.get(tgt, {}).get("file_path", "")
        if not sfp or not tfp or sfp == tfp or sfp not in layer_map or tfp not in layer_map:
            continue
        if (sfp, tfp) in framework_eval.server_rendered_edges_allowed:
            continue

        sl = layer_map[sfp].layer
        tl = layer_map[tfp].layer
        s_feat = feat_of_file.get(sfp, "")
        t_feat = feat_of_file.get(tfp, "")

        raw_ev = e.get("evidence") or {}
        src_ev = EvidenceRef(
            file_path=sfp,
            line_start=int(raw_ev.get("line_start") or 1),
            line_end=int(raw_ev.get("line_end") or raw_ev.get("line_start") or 1),
            symbol_name=raw_ev.get("symbol_name"),
            snippet=str(raw_ev.get("snippet") or f"{et} -> {tfp}")[:200],
        )
        tgt_ev = layer_map[tfp].evidence

        # Build component graph across features (or non-test architectural component directories when features absent)
        if et == "imports_file":
            s_comp = s_feat or (PurePosixPath(sfp).parts[0] if len(PurePosixPath(sfp).parts) > 1 and file_roles.get(sfp) not in ("tests", "docs", "config") else "")
            t_comp = t_feat or (PurePosixPath(tfp).parts[0] if len(PurePosixPath(tfp).parts) > 1 and file_roles.get(tfp) not in ("tests", "docs", "config") else "")
            if s_comp and t_comp and s_comp != t_comp and sl != "tests" and tl != "tests":
                comp_graph.add_edge(s_comp, t_comp)
                comp_edge_evidence[(s_comp, t_comp)].append((sfp, tfp, src_ev))

        if sl in ("tests", "docs", "ambiguous") or tl == "ambiguous":
            continue

        # 1) Presentation accessing Persistence internals directly
        if sl == "presentation" and tl == "persistence":
            key = ("layer_violation", sfp, tfp)
            if key not in seen_viol:
                seen_viol.add(key)
                violations.append(
                    ArchitecturalViolation(
                        violation_id=_next_vid(),
                        violation_type="layer_violation",
                        severity="high",
                        confidence=round(min(layer_map[sfp].confidence, layer_map[tfp].confidence), 2),
                        epistemic_status="verified" if et == "imports_file" else "inferred",
                        source_file=sfp,
                        target_file=tfp,
                        source_layer=sl,
                        target_layer=tl,
                        source_feature=s_feat,
                        target_feature=t_feat,
                        reason=f"Presentation module `{sfp}` imports/references persistence module `{tfp}` directly, bypassing API/service boundaries.",
                        recommendation="Route presentation data fetching through an explicit API endpoint or backend service interface.",
                        source_evidence=src_ev,
                        target_evidence=tgt_ev,
                    )
                )

        # 2) Domain / Persistence / API depending on Presentation UI
        elif sl in ("service_domain", "persistence", "api") and tl == "presentation":
            key = ("layer_violation", sfp, tfp)
            if key not in seen_viol:
                seen_viol.add(key)
                violations.append(
                    ArchitecturalViolation(
                        violation_id=_next_vid(),
                        violation_type="layer_violation",
                        severity="high",
                        confidence=round(min(layer_map[sfp].confidence, layer_map[tfp].confidence), 2),
                        epistemic_status="verified" if et == "imports_file" else "inferred",
                        source_file=sfp,
                        target_file=tfp,
                        source_layer=sl,
                        target_layer=tl,
                        source_feature=s_feat,
                        target_feature=t_feat,
                        reason=f"Backend `{sl}` module `{sfp}` depends on presentation module `{tfp}`, inverting dependency direction.",
                        recommendation="Remove presentation imports from backend business/persistence code; emit structured API responses instead.",
                        source_evidence=src_ev,
                        target_evidence=tgt_ev,
                    )
                )

        # 3) Infrastructure / test leaks into production runtime layers
        elif tl == "tests" and sl in ("presentation", "api", "service_domain", "persistence"):
            key = ("infrastructure_leak", sfp, tfp)
            if key not in seen_viol:
                seen_viol.add(key)
                violations.append(
                    ArchitecturalViolation(
                        violation_id=_next_vid(),
                        violation_type="infrastructure_leak",
                        severity="high",
                        confidence=0.92,
                        epistemic_status="verified",
                        source_file=sfp,
                        target_file=tfp,
                        source_layer=sl,
                        target_layer=tl,
                        source_feature=s_feat,
                        target_feature=t_feat,
                        reason=f"Production `{sl}` file `{sfp}` imports test module `{tfp}`.",
                        recommendation="Move shared helpers out of test directories into runtime code.",
                        source_evidence=src_ev,
                        target_evidence=tgt_ev,
                    )
                )

        # 4) Cross-feature coupling directly into another feature's persistence internals
        elif (
            s_feat
            and t_feat
            and s_feat != t_feat
            and sfp not in ambiguous_feat_files
            and tfp not in ambiguous_feat_files
            and tl == "persistence"
            and et == "imports_file"
        ):
            key = ("cross_feature_coupling", sfp, tfp)
            if key not in seen_viol:
                seen_viol.add(key)
                violations.append(
                    ArchitecturalViolation(
                        violation_id=_next_vid(),
                        violation_type="cross_feature_coupling",
                        severity="medium",
                        confidence=0.78,
                        epistemic_status="inferred",
                        source_file=sfp,
                        target_file=tfp,
                        source_layer=sl,
                        target_layer=tl,
                        source_feature=s_feat,
                        target_feature=t_feat,
                        reason=f"Feature `{s_feat}` (`{sfp}`) directly imports persistence internals (`{tfp}`) of feature `{t_feat}`.",
                        recommendation=f"Expose data operations through `{t_feat}`'s service/API boundary rather than coupling directly to its schema/models.",
                        source_evidence=src_ev,
                        target_evidence=tgt_ev,
                    )
                )

    # 5) Logical component / feature circular dependencies
    comp_cycles: list[list[str]] = []
    seen_cycs: set[tuple[str, ...]] = set()
    for raw_c in nx.simple_cycles(comp_graph):
        if len(raw_c) < 2:
            continue
        k = tuple(sorted(raw_c))
        if k not in seen_cycs:
            seen_cycs.add(k)
            comp_cycles.append(raw_c)
            pairs_cyc = [(raw_c[i], raw_c[(i + 1) % len(raw_c)]) for i in range(len(raw_c))]
            first_ev = comp_edge_evidence.get(pairs_cyc[0], [])
            second_ev = comp_edge_evidence.get(pairs_cyc[-1], [])
            sfp = first_ev[0][0] if first_ev else ""
            tfp = first_ev[0][1] if first_ev else ""
            violations.append(
                ArchitecturalViolation(
                    violation_id=_next_vid(),
                    violation_type="component_cycle",
                    severity="critical" if len(raw_c) >= 3 else "high",
                    confidence=0.9,
                    epistemic_status="verified",
                    source_file=sfp,
                    target_file=tfp,
                    source_feature=pairs_cyc[0][0],
                    target_feature=pairs_cyc[0][1],
                    reason=f"Circular dependency cycle across logical components: {' -> '.join([*raw_c, raw_c[0]])}.",
                    recommendation="Extract shared contracts/interfaces into an independent shared module to break the component cycle.",
                    source_evidence=first_ev[0][2] if first_ev else None,
                    target_evidence=second_ev[0][2] if second_ev else (first_ev[0][2] if first_ev else None),
                )
            )

    # Infer high-level architecture style honestly
    distinct_layers = {la.layer for la in layer_map.values() if la.layer not in ("tests", "docs", "ambiguous")}
    if len(feature_groups) >= 2 and any(len(fg.layers) >= 2 for fg in feature_groups):
        arch_style = "feature_modular" if len(violations) == 0 else "mixed"
    elif len(distinct_layers) >= 3:
        arch_style = "layered" if len(violations) == 0 else "mixed"
    elif ambiguous_files and len(ambiguous_files) >= len(active_files) * 0.5:
        arch_style = "ambiguous"
    else:
        arch_style = "mixed" if violations else "ambiguous"

    arch_conf = 0.85 if distinct_layers else 0.5
    summary = ArchitecturalSummary(
        architecture_style=arch_style,  # type: ignore[arg-type]
        confidence=round(arch_conf, 2),
        inferred_layers=sorted(layer_map.values(), key=lambda x: x.file_path),
        violations=violations,
        component_cycles=comp_cycles,
        ambiguous_files=sorted(ambiguous_files),
        notes=(
            f"Inferred {len(distinct_layers)} layer(s) ({', '.join(sorted(distinct_layers))}) and evaluated "
            f"{len(feature_groups)} logical feature component(s); observed {len(violations)} architectural issue(s)."
        ),
    )

    findings: list[StructuralFinding] = []
    for v in violations:
        evs = [ev for ev in (v.source_evidence, v.target_evidence) if ev is not None]
        aff = sorted({p for p in (v.source_file, v.target_file) if p})
        findings.append(
            StructuralFinding(
                finding_id=v.violation_id,
                category="dependency" if v.violation_type != "cross_feature_coupling" else "logical",
                severity=v.severity,
                title=f"Architecture: {v.violation_type.replace('_', ' ')} ({v.source_feature or v.source_layer} -> {v.target_feature or v.target_layer})",
                reason=v.reason,
                affected_files=aff,
                affected_dirs=sorted({PurePosixPath(p).parent.as_posix() if "/" in p else "." for p in aff}),
                evidence=evs,
                confidence=v.confidence,
                consequences="Architectural boundary violations increase coupling and prevent independent testing/deployment of layers or features.",
                recommendation=v.recommendation,
                detection_method="architecture_boundary_analysis",
                epistemic_status=v.epistemic_status,
                supporting_edges=[f"{v.source_file} -> {v.target_file}"],
            )
        )

    return summary, findings
