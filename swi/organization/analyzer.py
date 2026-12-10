"""Deterministic Workspace Organization Analyzer, Logical Grouper, and Target Structure Proposer.

Strictly READ-ONLY: analysis never modifies files or directories in the target workspace.
"""

from __future__ import annotations

import ast
import os
import posixpath
import re
import uuid
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

import networkx as nx

from swi.analysis import versioning
from swi.config import SWISettings
from swi.connector.scanner import COMPILED_ARTIFACT_EXTENSIONS, WorkspaceScanner, _load_gitignore_patterns, _sha256_streaming, read_file_line_range
from swi.extractors.frameworks import detect_frameworks_and_tech
from swi.knowledge.store import KnowledgeStore
from swi.models import EvidenceRef, ScannedFile
from swi.organization.frameworks import FrameworkEvaluationResult, evaluate_framework_profiles
from swi.organization.intelligence import (
    analyze_architecture_boundaries,
    build_feature_groups,
    detect_mixed_responsibilities,
    detect_unused_symbols,
)
from swi.organization.models import (
    ArchitecturalSummary,
    DependencyImpactSummary,
    DuplicateCluster,
    FileMoveProposal,
    FolderTreeNode,
    LogicalComponentGroup,
    LogicalFeatureGroup,
    OrganizationAssessment,
    OrganizationScoreBreakdown,
    ReferenceUpdate,
    StructuralFinding,
    UnusedSymbolCandidate,
)
from swi.providers.router import ProviderRouter

ASSET_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".webp",
    ".ico",
    ".bmp",
    ".woff",
    ".woff2",
    ".ttf",
    ".eot",
    ".otf",
    ".mp3",
    ".wav",
    ".mp4",
}
STYLE_EXTENSIONS = {".css", ".scss"}
DOC_LANGUAGES = {"markdown", "text", "pdf", "docx"}
CONFIG_LANGUAGES = {"json", "toml", "yaml", "xml", "ini", "properties", "docker", "requirements", "makefile", "gradle", "env_template"}
ROOT_ANCHOR_NAMES = {
    "readme.md",
    "changelog.md",
    "license",
    "license.md",
    "license.txt",
    "contributing.md",
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "requirements.txt",
    "requirements-dev.txt",
    "pipfile",
    "package.json",
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "tsconfig.json",
    "vite.config.js",
    "vite.config.ts",
    "dockerfile",
    "containerfile",
    "docker-compose.yml",
    "docker-compose.yaml",
    "makefile",
    "pom.xml",
    "build.gradle",
    ".gitignore",
    ".env.example",
    ".env.template",
    ".env.sample",
    "index.html",
}
AMBIGUOUS_NAME_TOKENS = {
    "misc",
    "temp",
    "tmp",
    "old",
    "new",
    "backup",
    "copy",
    "stuff",
    "final",
    "draft",
    "scratch",
    "untitled",
    "junk",
}
TEST_PATH_HINTS = ("/tests/", "/test/", "test_", "_test.", ".test.", ".spec.")
CONVENTIONAL_FRONTEND_DIRS = {"frontend", "client", "web", "ui", "src/frontend", "src/components"}
CONVENTIONAL_BACKEND_DIRS = {"backend", "server", "api", "src/backend", "src/api", "app"}
STYLE_CAMEL_RE = re.compile(r"^[a-z][a-zA-Z0-9]*$")
STYLE_PASCAL_RE = re.compile(r"^[A-Z][a-zA-Z0-9]*$")
STYLE_SNAKE_RE = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)*$")
STYLE_KEBAB_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)+$")
ARTIFACT_SOURCE_EXTS: dict[str, tuple[str, ...]] = {
    ".exe": (".c", ".cpp", ".cc", ".cxx"),
    ".o": (".c", ".cpp", ".cc", ".cxx"),
    ".obj": (".c", ".cpp", ".cc", ".cxx"),
    ".dll": (".c", ".cpp", ".cc", ".cxx"),
    ".so": (".c", ".cpp", ".cc", ".cxx"),
    ".dylib": (".c", ".cpp", ".cc", ".cxx"),
    ".class": (".java",),
    ".pyc": (".py",),
}
PERSISTENCE_NAME_TOKENS = {
    "db",
    "database",
    "store",
    "storage",
    "repo",
    "repository",
    "dao",
    "sqlite",
    "sql",
    "models",
    "schema",
    "persistence",
    "migrations",
}
PERSISTENCE_IMPORT_HINTS = {
    "sqlite3",
    "sqlalchemy",
    "sqlmodel",
    "psycopg",
    "psycopg2",
    "pymysql",
    "pymongo",
    "peewee",
    "tortoise",
    "aiosqlite",
}


def _find_inferred_artifact_source(artifact_fp: str, file_by_path: dict[str, dict[str, Any]]) -> str | None:
    """Heuristically associate a compiled binary/bytecode file with a sibling source file by directory and stem."""
    ext = PurePosixPath(artifact_fp).suffix.lower()
    cand_exts = ARTIFACT_SOURCE_EXTS.get(ext)
    if not cand_exts:
        return None
    cur_dir = _norm_rel_dir(artifact_fp)
    raw_stem = PurePosixPath(artifact_fp).stem
    base_stem = raw_stem.split("$", 1)[0] if ext == ".class" else raw_stem
    stems_to_try = [base_stem]
    if ext in (".so", ".dylib") and base_stem.startswith("lib") and len(base_stem) > 3:
        stems_to_try.append(base_stem[3:])

    exact_hits: list[str] = []
    icase_hits: list[str] = []
    for fp, fobj in sorted(file_by_path.items()):
        if fobj.get("status") != "supported" or _norm_rel_dir(fp) != cur_dir:
            continue
        p = PurePosixPath(fp)
        if p.suffix.lower() not in cand_exts:
            continue
        if p.stem in stems_to_try:
            exact_hits.append(fp)
        elif p.stem.lower() in {s.lower() for s in stems_to_try}:
            icase_hits.append(fp)
    if exact_hits:
        return exact_hits[0]
    if icase_hits:
        return icase_hits[0]
    return None


def _is_python_persistence_module(
    fp: str,
    fobj: dict[str, Any],
    fsyms: list[dict[str, Any]],
    file_tables_touched: dict[str, set[str]],
    file_ddl_creators: set[str],
) -> bool:
    """Detect Python database/persistence modules from SQL DDL or table/SQLite I/O evidence."""
    if fobj.get("language") != "python":
        return False
    if any(s["kind"] == "api_route" for s in fsyms) or (fobj.get("metadata") or {}).get("app_instances"):
        return False
    if fp in file_ddl_creators:
        return True
    touched = file_tables_touched.get(fp, set())
    if not touched:
        return False
    stem_toks = {t.lower() for t in re.split(r"[^A-Za-z0-9]+", PurePosixPath(fp).stem) if t}
    if stem_toks & PERSISTENCE_NAME_TOKENS:
        return True
    if stem_toks & {"service", "services", "handler", "handlers", "controller", "controllers", "worker", "engine", "llm"}:
        return False
    imp_mods = {str(imp.get("module") or "").split(".")[0].lower() for imp in (fobj.get("imports") or [])}
    side_effects = {se for s in fsyms for se in (s.get("metadata") or {}).get("side_effects", [])}
    return bool(imp_mods & PERSISTENCE_IMPORT_HINTS and "database_io" in side_effects)


def _is_test_file(rel_path: str, file_symbols: list[dict[str, Any]]) -> bool:
    low = f"/{rel_path.lower().replace(chr(92), '/')}"
    if any(tok in low for tok in TEST_PATH_HINTS):
        return True
    return any(s["kind"] == "test_case" for s in file_symbols)


def _naming_style(stem: str) -> str:
    if not stem or stem.startswith("."):
        return "other"
    if STYLE_SNAKE_RE.match(stem):
        return "snake_case"
    if STYLE_KEBAB_RE.match(stem):
        return "kebab-case"
    if STYLE_PASCAL_RE.match(stem):
        return "PascalCase"
    if STYLE_CAMEL_RE.match(stem):
        return "camelCase"
    return "other"


def _norm_rel_dir(rel_path: str) -> str:
    parent = PurePosixPath(rel_path).parent.as_posix()
    return "." if parent in ("", ".") else parent


def _rel_ref_between(from_file: str, to_file: str) -> str:
    from_dir = _norm_rel_dir(from_file)
    rel = posixpath.relpath(to_file, start="." if from_dir == "." else from_dir)
    if not rel.startswith("."):
        return f"./{rel}"
    return rel


def _dotted_py_module(rel_path: str) -> str:
    p = PurePosixPath(rel_path)
    if p.suffix != ".py":
        return ""
    no_ext = rel_path[: -len(".py")]
    dotted = no_ext.replace("/", ".")
    if dotted.endswith(".__init__"):
        dotted = dotted[: -len(".__init__")]
    return dotted


def _build_folder_tree(
    file_entries: list[dict[str, Any]],
    empty_dirs: list[str],
    *,
    is_proposed: bool = False,
) -> FolderTreeNode:
    root_children: dict[str, Any] = {}

    def ensure_dir(parts: tuple[str, ...]) -> dict[str, Any]:
        cur = root_children
        for idx, part in enumerate(parts):
            sub_path = "/".join(parts[: idx + 1])
            if part not in cur:
                cur[part] = {
                    "name": part,
                    "path": sub_path,
                    "kind": "dir",
                    "children": {},
                    "is_empty": False,
                    "files": [],
                }
            cur = cur[part]["children"]
        # Return leaf dir dict
        cur_parent = root_children
        node: dict[str, Any] | None = None
        for part in parts:
            node = cur_parent[part]
            cur_parent = node["children"]
        assert node is not None
        return node

    for ed in empty_dirs:
        clean = ed.strip("/")
        if clean and clean != ".":
            node = ensure_dir(tuple(clean.split("/")))
            node["is_empty"] = True

    root_files: list[FolderTreeNode] = []
    for entry in sorted(file_entries, key=lambda x: x["path"]):
        rel = entry["path"]
        p = PurePosixPath(rel)
        parts = p.parts
        fnode = FolderTreeNode(
            name=p.name,
            path=rel,
            kind="file",
            role=entry.get("role", ""),
            language=entry.get("language", ""),
            status=entry.get("status", ""),
            file_count=1,
            moved_from=entry.get("moved_from") if is_proposed else None,
        )
        if len(parts) <= 1:
            root_files.append(fnode)
        else:
            dnode = ensure_dir(parts[:-1])
            dnode["files"].append(fnode)
            dnode["is_empty"] = False

    def materialize_dir(d: dict[str, Any]) -> FolderTreeNode:
        child_nodes = [materialize_dir(ch) for ch in sorted(d["children"].values(), key=lambda x: x["name"])]
        child_nodes.extend(sorted(d["files"], key=lambda x: x.name))
        total_files = sum(ch.file_count for ch in child_nodes)
        return FolderTreeNode(
            name=d["name"],
            path=d["path"],
            kind="dir",
            is_empty=bool(d.get("is_empty") and total_files == 0 and not child_nodes),
            file_count=total_files,
            children=child_nodes,
        )

    top_dirs = [materialize_dir(d) for d in sorted(root_children.values(), key=lambda x: x["name"])]
    all_children = top_dirs + root_files
    return FolderTreeNode(
        name=".",
        path=".",
        kind="dir",
        file_count=sum(c.file_count for c in all_children),
        children=all_children,
    )


def _normalize_code_tokens(text: str) -> set[str]:
    """Build normalized 3-line shingles ignoring comments/blank lines for duplicate-code heuristic."""
    cleaned_lines: list[str] = []
    for raw in text.splitlines():
        ln = raw.strip()
        if not ln or ln.startswith(("#", "//", "/*", "*", "import ", "from ")):
            continue
        cleaned_lines.append(re.sub(r"\s+", " ", ln))
    if len(cleaned_lines) < 6:
        return set()
    if len(cleaned_lines) < 8:
        return set(cleaned_lines)
    return {"\n".join(cleaned_lines[i : i + 3]) for i in range(len(cleaned_lines) - 2)}


def _build_py_file_index(py_files: set[str]) -> tuple[dict[str, str], dict[str, str]]:
    """Build exact and suffix-slice Python dotted-module lookup maps cleanly."""
    exact_map: dict[str, str] = {}
    suffix_map: dict[str, str] = {}
    sorted_py = sorted(py_files)
    for fp in sorted_py:
        dotted = _dotted_py_module(fp)
        if dotted:
            exact_map[dotted] = fp
    for fp in sorted_py:
        dotted = _dotted_py_module(fp)
        if not dotted:
            continue
        parts = dotted.split(".")
        for idx in range(1, len(parts)):
            suffix_map.setdefault(".".join(parts[idx:]), fp)
    return exact_map, suffix_map


def _resolve_py_file_by_mod_path(mod_path: str, py_files: set[str]) -> str | None:
    clean = mod_path.strip("/")
    if not clean:
        return None
    for cand in (f"{clean}.py", f"{clean}/__init__.py"):
        if cand in py_files:
            return cand
    return None


def _has_py_files_under_dir(dir_path: str, py_files: set[str]) -> bool:
    clean = dir_path.strip("/")
    if not clean:
        return False
    prefix = f"{clean}/"
    return any(fp.startswith(prefix) for fp in py_files)


def _format_py_alias(alias: ast.alias, override_name: str | None = None) -> str:
    name = override_name or alias.name
    if alias.asname:
        return f"{name} as {alias.asname}"
    return name


def _collect_python_statement_updates(
    *,
    referencer_orig_fp: str,
    referencer_final_fp: str,
    final_dest_map: dict[str, str],
    py_files: set[str],
    exact_py_map: dict[str, str],
    suffix_py_map: dict[str, str],
    root: Path,
    privacy: Any,
) -> list[tuple[ReferenceUpdate, set[str]]]:
    """Inspect all AST import statements in a Python file and emit exact statement updates."""
    try:
        content, _, _ = read_file_line_range(root, referencer_orig_fp, 1, 100000, privacy)
    except Exception:
        return []
    lines = content.splitlines()
    try:
        tree = ast.parse(content, filename=referencer_orig_fp)
    except SyntaxError:
        return []

    stmt_line_counts: Counter[int] = Counter()
    import_nodes: list[ast.Import | ast.ImportFrom] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.stmt) and hasattr(node, "lineno"):
            stmt_line_counts[int(node.lineno)] += 1
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            import_nodes.append(node)
    import_nodes.sort(key=lambda n: (n.lineno, getattr(n, "col_offset", 0)))

    orig_src_dir = _norm_rel_dir(referencer_orig_fp)
    final_src_dir = _norm_rel_dir(referencer_final_fp)
    src_dir_parts = [] if orig_src_dir == "." else orig_src_dir.split("/")
    base_dir_str = "" if orig_src_dir == "." else orig_src_dir

    results: list[tuple[ReferenceUpdate, set[str]]] = []

    for node in import_nodes:
        lineno = int(node.lineno)
        end_lineno = int(getattr(node, "end_lineno", lineno) or lineno)
        if lineno < 1 or end_lineno > len(lines):
            continue

        raw_block = "\n".join(lines[lineno - 1 : end_lineno])
        first_line = lines[lineno - 1]
        indent = first_line[: len(first_line) - len(first_line.lstrip(" \t"))]
        old_stmt_body = raw_block[len(indent) :] if raw_block.startswith(indent) else raw_block.lstrip(" \t")

        # Skip compound single-line statements sharing one line (e.g., `import a; b = 1`) safely
        is_compound_line = lineno == end_lineno and stmt_line_counts[lineno] > 1

        if isinstance(node, ast.Import):
            clauses: list[tuple[str, str, str]] = []
            touched_targets: set[str] = set()
            manual_targets: list[tuple[str, str, str]] = []
            changed = False

            for alias in node.names:
                mod_rel = alias.name.replace(".", "/")
                sib_path = f"{base_dir_str}/{mod_rel}".strip("/")
                sib_hit = _resolve_py_file_by_mod_path(sib_path, py_files) if base_dir_str else None
                root_hit = exact_py_map.get(alias.name)
                suf_hit = suffix_py_map.get(alias.name)
                tgt_orig = sib_hit or root_hit
                used_sib = bool(sib_hit and not root_hit)
                if tgt_orig is None and suf_hit and final_dest_map.get(suf_hit, suf_hit) != suf_hit:
                    tgt_orig = suf_hit

                if not tgt_orig or tgt_orig == referencer_orig_fp:
                    clauses.append(("import", "", _format_py_alias(alias)))
                    continue

                tgt_final = final_dest_map.get(tgt_orig, tgt_orig)
                new_mod = _dotted_py_module(tgt_final)
                old_mod = _dotted_py_module(tgt_orig)
                dir_changed = used_sib and orig_src_dir != final_src_dir
                mod_changed = tgt_final != tgt_orig and new_mod != old_mod

                if not (dir_changed or (tgt_final != tgt_orig and (mod_changed or used_sib))):
                    clauses.append(("import", "", _format_py_alias(alias)))
                    continue

                touched_targets.add(tgt_orig)
                if alias.asname:
                    clauses.append(("import", "", f"{new_mod} as {alias.asname}"))
                    changed = True
                elif "." not in alias.name:
                    if "." in new_mod:
                        pkg, leaf = new_mod.rsplit(".", 1)
                        if leaf == alias.name:
                            clauses.append(("from", pkg, leaf))
                        else:
                            clauses.append(("import", "", f"{new_mod} as {alias.name}"))
                    else:
                        clauses.append(("import", "", new_mod))
                    changed = True
                else:
                    # Dotted `import pkg.mod` without `as`: rewriting binds wrong top-level name at call sites
                    manual_targets.append((tgt_orig, alias.name, new_mod))

            if manual_targets:
                for _, old_name, new_mod_name in manual_targets:
                    results.append(
                        (
                            ReferenceUpdate(
                                source_file=referencer_orig_fp,
                                line_start=lineno,
                                edge_type="imports_file",
                                old_ref=old_stmt_body[:160],
                                new_ref=f"from {new_mod_name.rsplit('.', 1)[0]} import {new_mod_name.rsplit('.', 1)[1]}" if "." in new_mod_name else f"import {new_mod_name}",
                                update_kind="manual_review",
                                auto_applicable=False,
                                status="planned",
                                snippet=old_stmt_body.splitlines()[0][:160],
                            ),
                            set(touched_targets),
                        )
                    )
                if not changed:
                    continue

            if not changed or not touched_targets:
                continue
            if is_compound_line:
                results.append(
                    (
                        ReferenceUpdate(
                            source_file=referencer_orig_fp,
                            line_start=lineno,
                            edge_type="imports_file",
                            old_ref=old_stmt_body[:160],
                            new_ref=old_stmt_body[:160],
                            update_kind="manual_review",
                            auto_applicable=False,
                            status="planned",
                            snippet=old_stmt_body[:160],
                        ),
                        touched_targets,
                    )
                )
                continue

            rendered_lines: list[str] = []
            for kind, pkg_mod, item_expr in clauses:
                if kind == "import":
                    rendered_lines.append(f"import {item_expr}")
                else:
                    rendered_lines.append(f"from {pkg_mod} import {item_expr}")
            new_stmt = f"\n{indent}".join(rendered_lines)
            if new_stmt != old_stmt_body:
                results.append(
                    (
                        ReferenceUpdate(
                            source_file=referencer_orig_fp,
                            line_start=lineno,
                            edge_type="imports_file",
                            old_ref=old_stmt_body,
                            new_ref=new_stmt,
                            update_kind="python_import",
                            auto_applicable=True,
                            snippet=old_stmt_body.splitlines()[0][:160],
                        ),
                        touched_targets,
                    )
                )
            continue

        # ast.ImportFrom
        if node.module == "__future__":
            continue
        mod_raw = node.module or ""
        level = int(node.level or 0)

        sib_base = ""
        base_dotted = mod_raw
        direct_fp: str | None = None
        used_sib = False
        has_subpkg_dir = False

        if level > 0:
            ascend = level - 1
            if ascend > len(src_dir_parts):
                continue
            base_parts = src_dir_parts[: len(src_dir_parts) - ascend]
            mod_clean = mod_raw.lstrip(".")
            target_parts = base_parts + ([p for p in mod_clean.split(".") if p] if mod_clean else [])
            sib_base = "/".join(target_parts)
            base_dotted = ".".join(target_parts)
            direct_fp = _resolve_py_file_by_mod_path(sib_base, py_files) if sib_base else None
            has_subpkg_dir = _has_py_files_under_dir(sib_base, py_files)
        else:
            mod_rel = mod_raw.replace(".", "/")
            sib_base_cand = f"{base_dir_str}/{mod_rel}".strip("/") if base_dir_str else mod_rel
            sib_direct = _resolve_py_file_by_mod_path(sib_base_cand, py_files) if base_dir_str else None
            root_direct = exact_py_map.get(mod_raw)
            suf_direct = suffix_py_map.get(mod_raw)
            direct_fp = sib_direct or root_direct
            if direct_fp is None and suf_direct and final_dest_map.get(suf_direct, suf_direct) != suf_direct:
                direct_fp = suf_direct
            used_sib = bool(sib_direct and not root_direct and base_dir_str != "")
            if base_dir_str and not root_direct and (sib_direct or _has_py_files_under_dir(sib_base_cand, py_files)):
                sib_base = sib_base_cand
                base_dotted = sib_base.replace("/", ".")
                used_sib = True
                has_subpkg_dir = True
            else:
                sib_base = mod_rel
                has_subpkg_dir = _has_py_files_under_dir(sib_base, py_files)

        can_check_submod = (direct_fp is None and has_subpkg_dir) or (
            direct_fp is not None and direct_fp.endswith("/__init__.py")
        )

        # Evaluate each imported item (symbol or submodule inside package / namespace package)
        group_order: list[tuple[str, str]] = []
        grouped_items: dict[tuple[str, str], list[str]] = defaultdict(list)
        touched_targets = set()
        changed = False
        orig_from_hdr = ("." * level) + mod_raw

        for alias in node.names:
            sub_fp: str | None = None
            if can_check_submod and alias.name != "*":
                sub_path = f"{sib_base}/{alias.name}" if sib_base else alias.name
                sub_fp = _resolve_py_file_by_mod_path(sub_path, py_files)
                if sub_fp is None and level == 0:
                    sub_dotted = f"{mod_raw}.{alias.name}" if mod_raw else alias.name
                    sub_fp = exact_py_map.get(sub_dotted)
                    if sub_fp is None:
                        cand_suf = suffix_py_map.get(sub_dotted)
                        if cand_suf and final_dest_map.get(cand_suf, cand_suf) != cand_suf:
                            sub_fp = cand_suf

            if sub_fp and sub_fp != referencer_orig_fp:
                tgt_orig = sub_fp
                tgt_final = final_dest_map.get(tgt_orig, tgt_orig)
                new_mod = _dotted_py_module(tgt_final)
                old_mod = _dotted_py_module(tgt_orig)
                needs_sub = (
                    (tgt_final != tgt_orig and new_mod != old_mod)
                    or (level > 0 and (referencer_final_fp != referencer_orig_fp or tgt_final != tgt_orig))
                    or (used_sib and orig_src_dir != final_src_dir)
                )
                if needs_sub:
                    touched_targets.add(tgt_orig)
                    changed = True
                    if "." in new_mod:
                        p_mod, leaf = new_mod.rsplit(".", 1)
                        if leaf == alias.name:
                            item_spec = _format_py_alias(alias)
                        elif alias.asname:
                            item_spec = f"{leaf} as {alias.asname}"
                        else:
                            item_spec = f"{leaf} as {alias.name}"
                        gkey = ("from", p_mod)
                    else:
                        item_spec = (
                            f"{new_mod} as {alias.asname or alias.name}"
                            if new_mod != alias.name
                            else _format_py_alias(alias)
                        )
                        gkey = ("import", "")
                    if gkey not in grouped_items:
                        group_order.append(gkey)
                    grouped_items[gkey].append(item_spec)
                    continue

                # Unmoved submodule inside same `from ... import`: keep valid module prefix if referencer moved
                keep_hdr = base_dotted if (level > 0 and referencer_final_fp != referencer_orig_fp and base_dotted) else orig_from_hdr
                if keep_hdr != orig_from_hdr:
                    changed = True
                    touched_targets.add(tgt_orig)
                gkey = ("from", keep_hdr)
                if gkey not in grouped_items:
                    group_order.append(gkey)
                grouped_items[gkey].append(_format_py_alias(alias))
                continue

            if direct_fp and direct_fp != referencer_orig_fp:
                tgt_orig = direct_fp
                tgt_final = final_dest_map.get(tgt_orig, tgt_orig)
                new_mod = _dotted_py_module(tgt_final)
                old_mod = _dotted_py_module(tgt_orig)
                needs_mod = (
                    (tgt_final != tgt_orig and new_mod != old_mod)
                    or (level > 0 and (referencer_final_fp != referencer_orig_fp or tgt_final != tgt_orig))
                    or (used_sib and orig_src_dir != final_src_dir)
                )
                if needs_mod and new_mod:
                    touched_targets.add(tgt_orig)
                    changed = True
                    gkey = ("from", new_mod)
                    if gkey not in grouped_items:
                        group_order.append(gkey)
                    grouped_items[gkey].append(_format_py_alias(alias))
                    continue

            keep_hdr = base_dotted if (level > 0 and changed and base_dotted) else orig_from_hdr
            gkey = ("from", keep_hdr)
            if gkey not in grouped_items:
                group_order.append(gkey)
            grouped_items[gkey].append(_format_py_alias(alias))

        if not changed or not touched_targets:
            continue
        if is_compound_line:
            results.append(
                (
                    ReferenceUpdate(
                        source_file=referencer_orig_fp,
                        line_start=lineno,
                        edge_type="imports_file",
                        old_ref=old_stmt_body[:160],
                        new_ref=old_stmt_body[:160],
                        update_kind="manual_review",
                        auto_applicable=False,
                        status="planned",
                        snippet=old_stmt_body[:160],
                    ),
                    touched_targets,
                )
            )
            continue

        # Fast-path header replacement preserves multiline parentheses & item comments intact
        new_stmt: str | None = None
        if len(group_order) == 1 and group_order[0][0] == "from":
            target_hdr = group_order[0][1]
            hdr_match = re.match(r"^(from\s*(?:\.+[A-Za-z0-9_.]*|[A-Za-z0-9_.]+)\s*import\b)", old_stmt_body)
            if hdr_match and target_hdr:
                new_stmt = old_stmt_body.replace(hdr_match.group(1), f"from {target_hdr} import", 1)

        if new_stmt is None:
            out_lines: list[str] = []
            for gkey in group_order:
                kind, pkg_mod = gkey
                items = grouped_items[gkey]
                if kind == "import":
                    for it_s in items:
                        out_lines.append(f"import {it_s}")
                else:
                    out_lines.append(f"from {pkg_mod} import {', '.join(items)}")
            new_stmt = f"\n{indent}".join(out_lines)

        if new_stmt != old_stmt_body:
            results.append(
                (
                    ReferenceUpdate(
                        source_file=referencer_orig_fp,
                        line_start=lineno,
                        edge_type="imports_file",
                        old_ref=old_stmt_body,
                        new_ref=new_stmt,
                        update_kind="python_import",
                        auto_applicable=True,
                        snippet=old_stmt_body.splitlines()[0][:160],
                    ),
                    touched_targets,
                )
            )

    return results


def _js_spec_matches_target(referencer_orig_fp: str, old_spec: str, target_orig_fp: str) -> bool:
    """Verify whether a JS/TS import specifier resolves accurately to target_orig_fp."""
    if not old_spec.startswith("."):
        return False
    ref_dir = _norm_rel_dir(referencer_orig_fp)
    joined = old_spec if ref_dir == "." else f"{ref_dir}/{old_spec}"
    norm = posixpath.normpath(joined).lstrip("./")
    if norm == target_orig_fp:
        return True
    tgt_p = PurePosixPath(target_orig_fp)
    tgt_no_ext = target_orig_fp[: -len(tgt_p.suffix)] if tgt_p.suffix else target_orig_fp
    if norm == tgt_no_ext:
        return True
    if tgt_p.stem == "index" and tgt_p.suffix in (".js", ".ts", ".jsx", ".tsx"):
        tgt_dir = tgt_p.parent.as_posix()
        if norm == tgt_dir:
            return True
    return False


class WorkspaceOrganizationAnalyzer:
    """Reuses SWI scans, extractors, linker, knowledge graph, and optional LLM hints cleanly."""

    def __init__(self, settings: SWISettings, store: KnowledgeStore, router: ProviderRouter) -> None:
        self.settings = settings
        self.store = store
        self.router = router

    def analyze(
        self,
        workspace_id: str,
        *,
        use_llm: bool = False,
        auto_upgrade_stale: bool = True,
    ) -> OrganizationAssessment:
        ws = self.store.get_workspace(workspace_id)
        if not ws:
            raise ValueError(f"Unknown workspace_id: {workspace_id}")
        snap = self.store.get_latest_published_snapshot(workspace_id)
        if not snap:
            raise ValueError("Workspace has no published snapshot yet. Run analysis first.")

        root = Path(ws["root_path"]).resolve()
        staleness = versioning.check_snapshot_staleness(snap)
        stale_upgrade_warning: str | None = None
        if staleness["is_stale"] and auto_upgrade_stale and root.exists() and root.is_dir():
            try:
                from swi.analysis.pipeline import WorkspacePipeline

                pipeline = WorkspacePipeline(self.settings, self.store, self.router)
                pipeline.analyze_workspace(
                    workspace_id,
                    force_full=False,
                    run_semantic_enrichment=False,
                )
                refreshed = self.store.get_latest_published_snapshot(workspace_id)
                if refreshed:
                    snap = refreshed
                    staleness = versioning.check_snapshot_staleness(snap)
            except Exception as exc:
                stale_upgrade_warning = (
                    f"Automatic re-indexing from stale snapshot #{snap['snapshot_id']} failed "
                    f"(previous published snapshot preserved): {exc}"
                )

        snapshot_id = snap["snapshot_id"]
        files = self.store.get_files(snapshot_id)
        symbols = self.store.get_symbols(snapshot_id)
        edges = self.store.get_edges(snapshot_id)
        logical_modules = self.store.get_logical_modules(snapshot_id)
        graph = self.store.build_graph(snapshot_id)

        # Ensure up-to-date framework detection (covers snapshots indexed prior to Phase 2 too)
        snap_frameworks = list((snap.get("summary") or {}).get("frameworks") or [])
        ext_map = self.store.load_snapshot_extractions(
            snapshot_id, {f["rel_path"] for f in files if f["status"] == "supported"}
        )
        scanned_objs = [
            ScannedFile(
                rel_path=f["rel_path"],
                abs_path=(root / f["rel_path"]).as_posix(),
                extension=f.get("extension", ""),
                file_kind=f.get("file_kind", "code"),
                language=f.get("language", "unknown"),
                status=f.get("status", "supported"),
                reason=f.get("reason", ""),
                size_bytes=int(f.get("size_bytes", 0)),
                mtime_ns=int(f.get("mtime_ns", 0)),
                sha256=f.get("sha256") or "",
                line_count=int(f.get("line_count", 0)),
            )
            for f in files
        ]
        fresh_fws = [fw.model_dump() for fw in detect_frameworks_and_tech(scanned_objs, list(ext_map.values()))]
        fw_merged: dict[str, dict[str, Any]] = {}
        for fw in snap_frameworks:
            fw_merged[str(fw.get("name", "")).lower()] = fw
        for fw in fresh_fws:
            fw_merged[str(fw.get("name", "")).lower()] = fw
        detected_frameworks = list(fw_merged.values())

        return self._run_assessment(
            workspace_id=workspace_id,
            snapshot_id=snapshot_id,
            root=root,
            files=files,
            symbols=symbols,
            edges=edges,
            logical_modules=logical_modules,
            graph=graph,
            detected_frameworks=detected_frameworks,
            use_llm=use_llm,
            snapshot_analysis_versions=versioning.extract_snapshot_versions(snap),
            stale_upgrade_warning=stale_upgrade_warning,
        )

    def _inspect_disk_read_only(
        self,
        root: Path,
        files: list[dict[str, Any]],
    ) -> tuple[list[str], dict[str, str]]:
        """Read-only walk for empty directories and SHA-256 of non-secret unsupported assets."""
        scanner = WorkspaceScanner(self.settings.privacy)
        ignored_dirs = {d.lower() for d in self.settings.privacy.ignored_dirs}
        ignore_patterns = _load_gitignore_patterns(root) + list(self.settings.privacy.custom_exclude_globs)

        empty_dirs: list[str] = []
        if root.is_dir():
            for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
                cur = Path(dirpath)
                rel_dir = cur.relative_to(root).as_posix()
                rel_dir = "" if rel_dir == "." else rel_dir
                kept: list[str] = []
                for dname in sorted(dirnames):
                    sub_rel = f"{rel_dir}/{dname}" if rel_dir else dname
                    if dname.lower() in ignored_dirs:
                        continue
                    if scanner._matches_ignore_pattern(sub_rel, is_dir=True, patterns=ignore_patterns):
                        continue
                    kept.append(dname)
                dirnames[:] = kept
                if rel_dir and not dirnames and not filenames:
                    empty_dirs.append(rel_dir)

        extra_hashes: dict[str, str] = {}
        for f in files:
            rel_path = f["rel_path"]
            if f.get("sha256"):
                extra_hashes[rel_path] = f["sha256"]
                continue
            if f["status"] in ("excluded_secret", "excluded_ignored", "skipped_too_large"):
                continue
            p = (root / rel_path).resolve()
            try:
                p.relative_to(root)
            except ValueError:
                continue
            if p.is_file() and f.get("size_bytes", 0) <= self.settings.privacy.max_binary_doc_bytes:
                try:
                    sha, _, _ = _sha256_streaming(p)
                    extra_hashes[rel_path] = sha
                except OSError:
                    continue

        return sorted(empty_dirs), extra_hashes

    def _build_cross_file_index(
        self,
        files: list[dict[str, Any]],
        symbols: list[dict[str, Any]],
        edges: list[dict[str, Any]],
    ) -> dict[str, Any]:
        file_by_path = {f["rel_path"]: f for f in files}
        syms_by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
        sym_by_id: dict[str, dict[str, Any]] = {}
        for sym in symbols:
            syms_by_file[sym["file_path"]].append(sym)
            sym_by_id[sym["symbol_id"]] = sym

        file_imports_out: dict[str, list[dict[str, Any]]] = defaultdict(list)
        file_imports_in: dict[str, set[str]] = defaultdict(set)
        file_refs_out: dict[str, list[dict[str, Any]]] = defaultdict(list)
        file_refs_in: dict[str, set[str]] = defaultdict(set)
        fe_to_be_files: dict[str, set[str]] = defaultdict(set)
        be_from_fe_files: dict[str, set[str]] = defaultdict(set)
        doc_edges: list[dict[str, Any]] = []
        raw_asset_matches: dict[str, set[str]] = defaultdict(set)
        file_tables_touched: dict[str, set[str]] = defaultdict(set)
        file_ddl_creators: set[str] = set()

        all_known_paths = set(file_by_path.keys())
        by_basename: dict[str, list[str]] = defaultdict(list)
        for fp in all_known_paths:
            by_basename[PurePosixPath(fp).name].append(fp)

        def resolve_candidate_ref(src_fp: str, raw_ref: str) -> str | None:
            clean = raw_ref.strip().split("?", 1)[0].split("#", 1)[0]
            if not clean or clean.startswith(("http://", "https://", "data:", "mailto:")):
                return None
            src_dir = _norm_rel_dir(src_fp)
            joined = clean if src_dir == "." else f"{src_dir}/{clean}"
            norm = posixpath.normpath(joined.lstrip("/"))
            if norm in all_known_paths:
                return norm
            clean_root = clean.lstrip("./")
            if clean_root in all_known_paths:
                return clean_root
            name_hits = by_basename.get(PurePosixPath(clean).name, [])
            if len(name_hits) == 1:
                return name_hits[0]
            return None

        for edge in edges:
            et = edge["edge_type"]
            src = edge["source_id"]
            tgt = edge["target_id"]
            src_fp = src.split("::", 1)[1] if src.startswith("file::") else (sym_by_id[src]["file_path"] if src in sym_by_id else "")
            tgt_fp = tgt.split("::", 1)[1] if tgt.startswith("file::") else (sym_by_id[tgt]["file_path"] if tgt in sym_by_id else "")

            if et == "imports_file" and src_fp and tgt_fp:
                file_imports_out[src_fp].append({"target": tgt_fp, "edge": edge})
                file_imports_in[tgt_fp].add(src_fp)
            elif et in ("references_file_resolved", "calls_symbol", "routes_to", "mounts_router") and src_fp and tgt_fp and src_fp != tgt_fp:
                file_refs_out[src_fp].append({"target": tgt_fp, "edge": edge})
                file_refs_in[tgt_fp].add(src_fp)
            elif et in ("references_file", "imports") and src_fp:
                raw_tgt = tgt.split("::", 1)[-1]
                resolved_asset = resolve_candidate_ref(src_fp, raw_tgt)
                if resolved_asset and resolved_asset != src_fp:
                    raw_asset_matches[src_fp].add(resolved_asset)
                    file_refs_out[src_fp].append({"target": resolved_asset, "edge": edge, "raw_ref": raw_tgt})
                    file_refs_in[resolved_asset].add(src_fp)
            elif et in ("frontend_calls_api_route", "consumes_api_response") and src_fp and tgt_fp:
                if et == "frontend_calls_api_route":
                    fe_to_be_files[src_fp].add(tgt_fp)
                    be_from_fe_files[tgt_fp].add(src_fp)
                else:
                    fe_to_be_files[tgt_fp].add(src_fp)
                    be_from_fe_files[src_fp].add(tgt_fp)
            elif et == "documents" and src_fp and tgt_fp:
                doc_edges.append({"doc": src_fp, "target": tgt_fp, "edge": edge})
                file_refs_out[src_fp].append({"target": tgt_fp, "edge": edge})
                file_refs_in[tgt_fp].add(src_fp)
            elif et in ("interacts_with_table", "foreign_key") and src_fp and tgt.startswith("sql_table::"):
                file_tables_touched[src_fp].add(tgt.split("::", 1)[1].lower())
                snip = str((edge.get("evidence") or {}).get("snippet") or "")
                if re.search(r"\bCREATE\s+(?:TEMP(?:ORARY)?\s+)?TABLE\b", snip, re.I):
                    file_ddl_creators.add(src_fp)

        config_build_refs: list[dict[str, Any]] = []
        for f in files:
            meta = f.get("metadata") or {}
            for pref in meta.get("path_refs") or []:
                ref_str = str(pref.get("ref") or "")
                tgt = resolve_candidate_ref(f["rel_path"], ref_str)
                config_build_refs.append(
                    {
                        "source_file": f["rel_path"],
                        "raw_ref": ref_str,
                        "resolved_target": tgt,
                        "kind": pref.get("kind", "config"),
                        "line": pref.get("line", 1),
                    }
                )
                if tgt and tgt != f["rel_path"]:
                    file_refs_in[tgt].add(f["rel_path"])

        return {
            "file_by_path": file_by_path,
            "syms_by_file": syms_by_file,
            "sym_by_id": sym_by_id,
            "file_imports_out": file_imports_out,
            "file_imports_in": file_imports_in,
            "file_refs_out": file_refs_out,
            "file_refs_in": file_refs_in,
            "fe_to_be_files": fe_to_be_files,
            "be_from_fe_files": be_from_fe_files,
            "doc_edges": doc_edges,
            "raw_asset_matches": raw_asset_matches,
            "config_build_refs": config_build_refs,
            "file_tables_touched": file_tables_touched,
            "file_ddl_creators": file_ddl_creators,
            "resolve_candidate_ref": resolve_candidate_ref,
        }

    def recompute_proposal_references(
        self,
        assessment: OrganizationAssessment,
        dest_map: dict[str, str],
        *,
        root: Path,
        moving_sources: set[str] | None = None,
    ) -> OrganizationAssessment:
        """Recompute all incoming and outgoing reference updates for custom or updated moves."""
        files = self.store.get_files(assessment.snapshot_id)
        symbols = self.store.get_symbols(assessment.snapshot_id)
        edges = self.store.get_edges(assessment.snapshot_id)
        idx = self._build_cross_file_index(files, symbols, edges)
        self._populate_proposal_reference_updates(
            proposals=assessment.proposals,
            final_dest_map=dest_map,
            idx=idx,
            root=root,
            moving_sources=moving_sources,
        )
        return assessment

    def _populate_proposal_reference_updates(
        self,
        *,
        proposals: list[FileMoveProposal],
        final_dest_map: dict[str, str],
        idx: dict[str, Any],
        root: Path,
        moving_sources: set[str] | None = None,
    ) -> None:
        file_by_path = idx["file_by_path"]
        file_imports_in = idx["file_imports_in"]
        file_imports_out = idx["file_imports_out"]
        file_refs_in = idx["file_refs_in"]
        file_refs_out = idx["file_refs_out"]
        raw_asset_matches = idx["raw_asset_matches"]
        config_build_refs = idx["config_build_refs"]
        doc_edges = idx["doc_edges"]

        active_moves = (
            set(moving_sources)
            if moving_sources is not None
            else {p.source_path for p in proposals if final_dest_map.get(p.source_path, p.source_path) != p.source_path}
        )

        # Precompute AST Python statement rewrites once per Python referencer touching active moves
        py_files = {fp for fp in file_by_path if fp.endswith(".py")}
        exact_py_map, suffix_py_map = _build_py_file_index(py_files)
        candidate_py_referencers: set[str] = {fp for fp in active_moves if fp.endswith(".py")}
        for m_fp in active_moves:
            for ref_fp in file_imports_in.get(m_fp, set()) | file_refs_in.get(m_fp, set()):
                if ref_fp.endswith(".py"):
                    candidate_py_referencers.add(ref_fp)
        for fp, f in file_by_path.items():
            if f.get("language") == "python" and f.get("status") == "supported" and (f.get("imports") or file_imports_out.get(fp)):
                candidate_py_referencers.add(fp)

        py_updates_cache: dict[str, list[tuple[ReferenceUpdate, set[str]]]] = {}
        for ref_fp in sorted(candidate_py_referencers):
            if file_by_path.get(ref_fp, {}).get("status") != "supported":
                continue
            py_updates_cache[ref_fp] = _collect_python_statement_updates(
                referencer_orig_fp=ref_fp,
                referencer_final_fp=final_dest_map.get(ref_fp, ref_fp),
                final_dest_map=final_dest_map,
                py_files=py_files,
                exact_py_map=exact_py_map,
                suffix_py_map=suffix_py_map,
                root=root,
                privacy=self.settings.privacy,
            )

        for prop in proposals:
            src_fp = prop.source_path
            dst_fp = final_dest_map.get(src_fp, src_fp)
            if src_fp not in active_moves or dst_fp == src_fp:
                prop.references_to_update = []
                continue
            prop.references_to_update = self._compute_reference_updates(
                src_path=src_fp,
                dst_path=dst_fp,
                final_dest_map=final_dest_map,
                file_imports_in=file_imports_in,
                file_imports_out=file_imports_out,
                file_refs_in=file_refs_in,
                file_refs_out=file_refs_out,
                raw_asset_matches=raw_asset_matches,
                file_by_path=file_by_path,
                config_build_refs=config_build_refs,
                doc_edges=doc_edges,
                root=root,
                py_updates_cache=py_updates_cache,
            )

    def _run_assessment(
        self,
        *,
        workspace_id: str,
        snapshot_id: int,
        root: Path,
        files: list[dict[str, Any]],
        symbols: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        logical_modules: list[dict[str, Any]],
        graph: nx.MultiDiGraph,
        detected_frameworks: list[dict[str, Any]] | None = None,
        use_llm: bool,
        snapshot_analysis_versions: dict[str, Any] | None = None,
        stale_upgrade_warning: str | None = None,
    ) -> OrganizationAssessment:
        empty_dirs, file_hashes = self._inspect_disk_read_only(root, files)
        cross_idx = self._build_cross_file_index(files, symbols, edges)
        file_by_path = cross_idx["file_by_path"]
        syms_by_file = cross_idx["syms_by_file"]
        sym_by_id = cross_idx["sym_by_id"]
        file_imports_out = cross_idx["file_imports_out"]
        file_imports_in = cross_idx["file_imports_in"]
        file_refs_out = cross_idx["file_refs_out"]
        file_refs_in = cross_idx["file_refs_in"]
        fe_to_be_files = cross_idx["fe_to_be_files"]
        be_from_fe_files = cross_idx["be_from_fe_files"]
        doc_edges = cross_idx["doc_edges"]
        raw_asset_matches = cross_idx["raw_asset_matches"]
        config_build_refs = cross_idx["config_build_refs"]
        file_tables_touched = cross_idx["file_tables_touched"]
        file_ddl_creators = cross_idx["file_ddl_creators"]
        resolve_candidate_ref = cross_idx["resolve_candidate_ref"]

        # Track protected, empty, dynamic, and uncertain files cleanly
        protected_files: list[str] = []
        empty_files: list[str] = []
        uncertain_files: list[str] = []
        file_roles: dict[str, str] = {}
        dynamic_import_items: list[dict[str, Any]] = []
        runtime_asset_items: list[dict[str, Any]] = []
        dynamic_uncertain_files: set[str] = set()

        for f in files:
            fp = f["rel_path"]
            lang = f["language"]
            ext = f["extension"].lower()
            meta = f.get("metadata") or {}
            fsyms = syms_by_file.get(fp, [])

            if f["status"] in ("excluded_secret", "excluded_ignored"):
                protected_files.append(fp)
                file_roles[fp] = "protected"
                continue

            if f.get("size_bytes", 0) == 0:
                empty_files.append(fp)

            for di in meta.get("dynamic_imports") or []:
                dynamic_import_items.append({"file": fp, **di})
                if di.get("is_dynamic"):
                    dynamic_uncertain_files.add(fp)
            for rp in meta.get("runtime_paths") or []:
                resolved_rt = resolve_candidate_ref(fp, str(rp.get("path", "")))
                runtime_asset_items.append({"file": fp, "resolved_target": resolved_rt, **rp})
                if resolved_rt:
                    file_refs_in[resolved_rt].add(fp)
                if rp.get("is_dynamic"):
                    dynamic_uncertain_files.add(fp)

            if PurePosixPath(fp).name.lower() in ROOT_ANCHOR_NAMES and _norm_rel_dir(fp) == ".":
                protected_files.append(fp)

            if _is_test_file(fp, fsyms):
                file_roles[fp] = "tests"
            elif f.get("file_kind") == "compiled_artifact" or ext in COMPILED_ARTIFACT_EXTENSIONS:
                file_roles[fp] = "compiled_artifact"
            elif ext in ASSET_EXTENSIONS:
                file_roles[fp] = "assets"
            elif lang in DOC_LANGUAGES:
                file_roles[fp] = "docs"
            elif lang in CONFIG_LANGUAGES or f["file_kind"] == "config":
                file_roles[fp] = "config"
            elif lang in ("html", "jsx", "tsx") or lang in ("css",) or ext in STYLE_EXTENSIONS:
                file_roles[fp] = "frontend"
            elif any(s["kind"] in ("react_component", "ui_handler") for s in fsyms) or fp in fe_to_be_files:
                file_roles[fp] = "frontend"
            elif any(s["kind"] == "api_route" for s in fsyms) or meta.get("app_instances"):
                file_roles[fp] = "backend_api"
            elif (
                lang == "sql"
                or any(s["kind"] in ("db_model", "sql_table") for s in fsyms)
                or _is_python_persistence_module(fp, f, fsyms, file_tables_touched, file_ddl_creators)
            ):
                file_roles[fp] = "database"
            elif f["status"] == "supported" and (
                fsyms
                or f.get("imports")
                or f.get("exports")
                or file_imports_in.get(fp)
                or file_refs_in.get(fp)
            ):
                has_app_link = bool(
                    file_imports_in.get(fp)
                    or file_imports_out.get(fp)
                    or file_refs_in.get(fp)
                    or file_refs_out.get(fp)
                    or fp in fe_to_be_files
                    or fp in be_from_fe_files
                    or any(cr.get("resolved_target") == fp for cr in config_build_refs)
                )
                has_entry_sym = any(s["kind"] == "entry_point" for s in fsyms)
                if lang in ("c", "cpp") and has_entry_sym and not has_app_link:
                    file_roles[fp] = "standalone_c"
                elif (
                    lang == "java"
                    and has_entry_sym
                    and not has_app_link
                    and not any(s["kind"] in ("api_route", "db_model") for s in fsyms)
                ):
                    file_roles[fp] = "standalone_java"
                # Distinguish JS/TS UI helpers vs Python/backend helpers cleanly
                elif lang in ("javascript", "typescript") and (
                    any(fe in file_refs_in.get(fp, set()) or fe in file_imports_in.get(fp, set()) for fe in file_roles if file_roles[fe] == "frontend")
                    or any(tok in fp.lower() for tok in ("client", "ui", "browser", "component"))
                ):
                    file_roles[fp] = "frontend"
                else:
                    file_roles[fp] = "domain_logic"
            else:
                file_roles[fp] = "uncertain"
                uncertain_files.append(fp)

        # Inferred plausible associations between compiled binaries (.exe/.class/...) and sibling source files
        artifact_to_source: dict[str, str] = {}
        source_to_artifacts: dict[str, list[str]] = defaultdict(list)
        inferred_artifact_links: list[dict[str, Any]] = []
        for f in files:
            fp = f["rel_path"]
            if file_roles.get(fp) == "compiled_artifact":
                src_fp = _find_inferred_artifact_source(fp, file_by_path)
                if src_fp:
                    artifact_to_source[fp] = src_fp
                    source_to_artifacts[src_fp].append(fp)
                    inferred_artifact_links.append(
                        {
                            "artifact": fp,
                            "source": src_fp,
                            "epistemic_status": "inferred",
                            "confidence": 0.65,
                            "basis": "same_directory_basename_match",
                            "note": "Plausible compiled artifact sharing basename and directory; build provenance is not verified without build logs.",
                        }
                    )

        # Second pass: promote JS/TS domain_logic imported exclusively by frontend -> frontend
        for fp, role in list(file_roles.items()):
            f = file_by_path[fp]
            if role == "domain_logic" and f["language"] in ("javascript", "typescript"):
                importers = file_imports_in.get(fp, set()) | file_refs_in.get(fp, set())
                if importers and all(file_roles.get(imp) == "frontend" for imp in importers):
                    file_roles[fp] = "frontend"

        # Evaluate extensible framework conventions based strictly on verified imports/dependencies
        all_refs_out_items = [
            {"source": src_fp, **item}
            for src_fp, items in file_refs_out.items()
            for item in items
        ]
        framework_eval = evaluate_framework_profiles(
            detected_frameworks=detected_frameworks or [],
            files=files,
            syms_by_file=syms_by_file,
            file_roles=file_roles,
            file_refs_out_items=all_refs_out_items,
        )
        for fp_hint, r_hint in framework_eval.role_hints.items():
            if fp_hint in file_roles and file_roles[fp_hint] != "protected":
                file_roles[fp_hint] = r_hint
                if fp_hint in uncertain_files and r_hint != "uncertain":
                    uncertain_files.remove(fp_hint)

        # ------------------------------------------------------------------
        # Build Findings across all assessment pillars
        # ------------------------------------------------------------------
        findings: list[StructuralFinding] = list(framework_eval.convention_findings)
        seq = 0

        def next_id(prefix: str) -> str:
            nonlocal seq
            seq += 1
            return f"{prefix}_{seq:03d}"

        def _file_ev(fp: str, default_snippet: str = "", *, prefer_kind: str | None = None) -> EvidenceRef:
            fsyms = syms_by_file.get(fp, [])
            if prefer_kind:
                matched_s = next((s for s in fsyms if s.get("kind") == prefer_kind), None)
                if matched_s:
                    return EvidenceRef(
                        file_path=fp,
                        line_start=int(matched_s["line_start"]),
                        line_end=int(matched_s["line_end"]),
                        symbol_name=matched_s.get("name"),
                        snippet=str(matched_s.get("signature") or default_snippet or fp)[:180],
                    )
            if fsyms:
                s0 = fsyms[0]
                return EvidenceRef(
                    file_path=fp,
                    line_start=int(s0["line_start"]),
                    line_end=int(s0["line_end"]),
                    symbol_name=s0.get("name"),
                    snippet=str(default_snippet or s0.get("signature") or fp)[:180],
                )
            return EvidenceRef(
                file_path=fp,
                line_start=1,
                line_end=1,
                snippet=str(default_snippet or (file_by_path.get(fp, {}).get("purpose_hint") or fp))[:180],
            )

        active_files = [f for f in files if f["status"] not in ("excluded_secret", "excluded_ignored")]
        by_dir: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for f in active_files:
            by_dir[_norm_rel_dir(f["rel_path"])].append(f)

        # 1) Excessively large catch-all / mixed directories vs flat multi-project roots
        for dpath, dfiles in sorted(by_dir.items()):
            if dpath in framework_eval.preserved_dirs:
                continue
            non_anchor = [
                f
                for f in dfiles
                if not (dpath == "." and PurePosixPath(f["rel_path"]).name.lower() in ROOT_ANCHOR_NAMES)
                and f["rel_path"] not in framework_eval.preserved_files
            ]
            roles_here = {
                file_roles[f["rel_path"]]
                for f in non_anchor
                if file_roles[f["rel_path"]] not in ("uncertain", "compiled_artifact")
            }
            standalone_here = sorted(
                f["rel_path"]
                for f in non_anchor
                if file_roles[f["rel_path"]] in ("standalone_c", "standalone_java")
            )
            artifacts_here = sorted(
                f["rel_path"]
                for f in non_anchor
                if file_roles[f["rel_path"]] == "compiled_artifact"
            )
            app_files_here = sorted(
                f["rel_path"]
                for f in non_anchor
                if file_roles[f["rel_path"]] not in ("uncertain", "compiled_artifact", "standalone_c", "standalone_java")
            )
            app_roles_here = {file_roles[p] for p in app_files_here}

            if len(non_anchor) >= 6 and standalone_here and (len(app_files_here) >= 2 or len(standalone_here) >= 2):
                sev = "high"
                art_note = f" alongside compiled artifact(s) ({', '.join(artifacts_here[:4])})" if artifacts_here else ""
                findings.append(
                    StructuralFinding(
                        finding_id=next_id("struct_multiproject"),
                        category="structural",
                        severity=sev,
                        title=f"Flat multi-project directory `{dpath}` mixes web/app modules with standalone programs",
                        reason=(
                            f"Directory `{dpath}` co-locates an application stack ({', '.join(sorted(app_roles_here))}: {', '.join(app_files_here[:6])}) "
                            f"with independent standalone executable program(s) ({', '.join(standalone_here)}){art_note}."
                        ),
                        affected_files=[f["rel_path"] for f in non_anchor[:15]],
                        affected_dirs=[dpath],
                        evidence=[_file_ev(f["rel_path"], f.get("purpose_hint") or f["rel_path"]) for f in non_anchor[:4]],
                        confidence=0.9,
                        consequences=(
                            "Independent exercises/executables look like part of the same runtime backend at the filesystem level, "
                            "risking mistaken relocation of standalone programs into application `backend/` folders."
                        ),
                        recommendation=(
                            f"Separate cohesive web application layers (`frontend/`, `backend/`) out of `{dpath}`, "
                            "while reviewing independent standalone C/Java source-and-artifact pairs separately instead of moving them into `backend/`."
                        ),
                        detection_method="directory_role_and_entrypoint_census",
                        epistemic_status="verified",
                    )
                )
            elif len(non_anchor) >= 6 and len(roles_here) >= 3:
                sev = "critical" if (len(non_anchor) >= 10 and len(roles_here) >= 4) else "high"
                findings.append(
                    StructuralFinding(
                        finding_id=next_id("struct_mixed"),
                        category="structural",
                        severity=sev,
                        title=f"Overloaded mixed-role directory `{dpath}`",
                        reason=f"Directory `{dpath}` mixes {len(non_anchor)} non-manifest files across {len(roles_here)} distinct roles ({', '.join(sorted(roles_here))}).",
                        affected_files=[f["rel_path"] for f in non_anchor[:15]],
                        affected_dirs=[dpath],
                        evidence=[_file_ev(f["rel_path"], f.get("purpose_hint") or f["rel_path"]) for f in non_anchor[:4]],
                        confidence=0.92,
                        consequences="Changes in frontend, backend, tests, or documentation collide in the same folder, making module ownership and dependency boundaries opaque.",
                        recommendation=f"Separate unrelated concerns out of `{dpath}` into dedicated logical directories while leaving intentional manifests in place.",
                        detection_method="directory_role_census",
                        epistemic_status="verified",
                    )
                )

        # 2) Check intentional feature-cohesive directories vs scattered components
        domain_cohesive_dirs: set[str] = set()
        for dpath, dfiles in by_dir.items():
            if dpath == ".":
                continue
            code_or_test = [
                f["rel_path"]
                for f in dfiles
                if file_roles[f["rel_path"]] in ("backend_api", "database", "domain_logic", "frontend", "tests")
            ]
            non_test_code = [
                fp for fp in code_or_test if file_roles[fp] != "tests"
            ]
            if non_test_code and 2 <= len(code_or_test) <= 10:
                # Cohesive if >= 1 internal dependency links files inside the same folder (including co-located tests)
                code_set = set(code_or_test)
                internal_links = sum(
                    1
                    for fp in code_or_test
                    for dep in (file_imports_in.get(fp, set()) | file_refs_in.get(fp, set()))
                    if dep in code_set
                )
                if internal_links > 0:
                    domain_cohesive_dirs.add(dpath)

        # Scattered logical modules (community spans >= 3 distinct top-level dirs with weak local cohesion)
        for mod in logical_modules:
            mfiles = [fp for fp in mod.get("files", []) if file_roles.get(fp) not in ("protected", "docs", "config")]
            mdirs = {_norm_rel_dir(fp) for fp in mfiles}
            top_roots = {d.split("/")[0] for d in mdirs}
            if len(mfiles) >= 3 and len(top_roots) >= 3:
                findings.append(
                    StructuralFinding(
                        finding_id=next_id("struct_scatter"),
                        category="logical",
                        severity="high" if len(top_roots) >= 4 else "medium",
                        title=f"Logical component `{mod['name']}` scattered across {len(top_roots)} top-level folders",
                        reason=f"Tightly coupled files belonging to `{mod['name']}` reside across `{', '.join(sorted(mdirs))}` instead of a unified module boundary.",
                        affected_files=mfiles,
                        affected_dirs=sorted(mdirs),
                        evidence=[EvidenceRef(**ev) for ev in (mod.get("evidence") or [])[:4]],
                        confidence=float(mod.get("confidence", 0.82)),
                        consequences="Engineers must jump across unrelated folders to trace one feature or flow, increasing broken import risks.",
                        recommendation=f"Consolidate `{mod['name']}` files under a coherent component directory.",
                        detection_method="community_graph_analysis",
                        epistemic_status="inferred",
                    )
                )

        # 3) Misplaced tests, documentation, configurations, and assets (framework-aware)
        misplaced_tests = [
            f["rel_path"]
            for f in active_files
            if file_roles[f["rel_path"]] == "tests"
            and "test" not in _norm_rel_dir(f["rel_path"]).lower()
            and _norm_rel_dir(f["rel_path"]) not in domain_cohesive_dirs
            and f["rel_path"] not in framework_eval.preserved_files
            and _norm_rel_dir(f["rel_path"]) not in framework_eval.preserved_dirs
        ]
        if misplaced_tests:
            findings.append(
                StructuralFinding(
                    finding_id=next_id("misplaced_tests"),
                    category="structural",
                    severity="medium",
                    title=f"{len(misplaced_tests)} test file(s) outside test directories or feature homes",
                    reason=f"Test files (`{', '.join(misplaced_tests[:6])}`) sit at root or mixed inside non-test source folders.",
                    affected_files=misplaced_tests,
                    affected_dirs=sorted({_norm_rel_dir(p) for p in misplaced_tests}),
                    evidence=[_file_ev(p, "Detected test file / test_case symbols", prefer_kind="test_case") for p in misplaced_tests[:4]],
                    confidence=0.9,
                    consequences="Test runners and packaging builds can accidentally bundle test code or miss test discovery paths.",
                    recommendation="Group unplaced test modules under `tests/` (or co-located alongside their verified target module if feature-grouped).",
                    detection_method="role_and_path_analysis",
                    epistemic_status="verified",
                )
            )

        # Tests that cannot be associated with any target symbol/import
        unlinked_tests = [
            f["rel_path"]
            for f in active_files
            if file_roles[f["rel_path"]] == "tests"
            and f["rel_path"] not in framework_eval.preserved_files
            and not file_imports_out.get(f["rel_path"])
            and not any(e["edge_type"] == "tests" and sym_by_id.get(e["source_id"], {}).get("file_path") == f["rel_path"] for e in edges)
        ]
        if unlinked_tests:
            findings.append(
                StructuralFinding(
                    finding_id=next_id("unlinked_tests"),
                    category="logical",
                    severity="medium",
                    title=f"{len(unlinked_tests)} test file(s) lack verified links to production targets",
                    reason=f"No resolved imports or `tests` call edges link `{', '.join(unlinked_tests[:5])}` to source modules.",
                    affected_files=unlinked_tests,
                    affected_dirs=sorted({_norm_rel_dir(p) for p in unlinked_tests}),
                    evidence=[_file_ev(p, "No verified target imports/calls", prefer_kind="test_case") for p in unlinked_tests[:3]],
                    confidence=0.78,
                    consequences="Stale or orphaned tests cannot reliably validate target module refactors.",
                    recommendation="Verify what modules these tests cover before relocating or archiving them.",
                    detection_method="call_import_graph",
                    epistemic_status="inferred",
                )
            )

        misplaced_docs = [
            f["rel_path"]
            for f in active_files
            if file_roles[f["rel_path"]] == "docs"
            and PurePosixPath(f["rel_path"]).name.lower() not in ROOT_ANCHOR_NAMES
            and not any(tok in _norm_rel_dir(f["rel_path"]).lower() for tok in ("doc", "docs", "guide", "spec", "adr"))
            and _norm_rel_dir(f["rel_path"]) not in domain_cohesive_dirs
            and f["rel_path"] not in framework_eval.preserved_files
            and _norm_rel_dir(f["rel_path"]) not in framework_eval.preserved_dirs
        ]
        if misplaced_docs:
            findings.append(
                StructuralFinding(
                    finding_id=next_id("misplaced_docs"),
                    category="structural",
                    severity="low",
                    title=f"{len(misplaced_docs)} documentation file(s) scattered outside documentation folders",
                    reason=f"Non-root documentation files (`{', '.join(misplaced_docs[:6])}`) sit directly in root or code directories.",
                    affected_files=misplaced_docs,
                    affected_dirs=sorted({_norm_rel_dir(p) for p in misplaced_docs}),
                    evidence=[_file_ev(p) for p in misplaced_docs[:4]],
                    confidence=0.86,
                    consequences="Specifications, architecture notes, and Markdown relative links become hard to locate cleanly.",
                    recommendation="Group general guides and reports under `docs/` and update Markdown links where referenced.",
                    detection_method="role_and_path_analysis",
                    epistemic_status="verified",
                )
            )

        # Docs separated from single-component targets they document
        separated_docs: list[str] = []
        for f in active_files:
            if file_roles[f["rel_path"]] == "docs":
                targets = [d["target"] for d in doc_edges if d["doc"] == f["rel_path"]]
                if targets:
                    t_roots = {_norm_rel_dir(t).split("/")[0] for t in targets}
                    doc_dir = _norm_rel_dir(f["rel_path"])
                    if len(t_roots) == 1 and doc_dir not in (".", "docs") and next(iter(t_roots)) not in doc_dir:
                        separated_docs.append(f["rel_path"])
        if separated_docs:
            findings.append(
                StructuralFinding(
                    finding_id=next_id("doc_separated"),
                    category="logical",
                    severity="low",
                    title=f"{len(separated_docs)} doc file(s) located far from their documented subsystem",
                    reason=f"Documents (`{', '.join(separated_docs[:5])}`) reference symbols in another directory subtree.",
                    affected_files=separated_docs,
                    affected_dirs=sorted({_norm_rel_dir(p) for p in separated_docs}),
                    evidence=[_file_ev(p, "Cross-directory `documents` references") for p in separated_docs[:3]],
                    confidence=0.75,
                    consequences="Documentation drift is more likely when component guides live in unrelated folders.",
                    recommendation="Move component docs to `docs/` or next to the documented subsystem.",
                    detection_method="markdown_link_analysis",
                    epistemic_status="inferred",
                )
            )

        misplaced_assets = [
            f["rel_path"]
            for f in active_files
            if file_roles[f["rel_path"]] == "assets"
            and not any(tok in _norm_rel_dir(f["rel_path"]).lower() for tok in ("asset", "img", "image", "static", "public", "media", "icon"))
            and f["rel_path"] not in framework_eval.preserved_files
            and _norm_rel_dir(f["rel_path"]) not in framework_eval.preserved_dirs
        ]
        if misplaced_assets:
            findings.append(
                StructuralFinding(
                    finding_id=next_id("misplaced_assets"),
                    category="structural",
                    severity="medium",
                    title=f"{len(misplaced_assets)} media/asset file(s) outside asset/static folders",
                    reason=f"Asset files (`{', '.join(misplaced_assets[:6])}`) reside in root or source-code folders.",
                    affected_files=misplaced_assets,
                    affected_dirs=sorted({_norm_rel_dir(p) for p in misplaced_assets}),
                    evidence=[_file_ev(p, "Static asset outside assets/static dir") for p in misplaced_assets[:4]],
                    confidence=0.88,
                    consequences="Build tools and asset bundlers often require explicit copies when images sit next to backend code.",
                    recommendation="Consolidate images and static assets into `assets/` (or `frontend/assets/`) and update HTML/CSS/JS asset paths.",
                    detection_method="role_and_path_analysis",
                    epistemic_status="verified",
                )
            )

        # Config files separated from subsystems or nested oddly
        misplaced_configs = [
            f["rel_path"]
            for f in active_files
            if file_roles[f["rel_path"]] == "config"
            and PurePosixPath(f["rel_path"]).name.lower() not in ROOT_ANCHOR_NAMES
            and not any(tok in _norm_rel_dir(f["rel_path"]).lower() for tok in ("config", "conf", "settings", "deploy", "infra"))
            and _norm_rel_dir(f["rel_path"]) != "."
            and _norm_rel_dir(f["rel_path"]) not in domain_cohesive_dirs
            and f["rel_path"] not in framework_eval.preserved_files
            and _norm_rel_dir(f["rel_path"]) not in framework_eval.preserved_dirs
        ]
        if misplaced_configs:
            findings.append(
                StructuralFinding(
                    finding_id=next_id("misplaced_configs"),
                    category="logical",
                    severity="medium",
                    title=f"{len(misplaced_configs)} non-manifest config file(s) in unrelated subdirectories",
                    reason=f"Configuration file(s) (`{', '.join(misplaced_configs[:6])}`) sit inside feature/misc dirs rather than root or `config/`.",
                    affected_files=misplaced_configs,
                    affected_dirs=sorted({_norm_rel_dir(p) for p in misplaced_configs}),
                    evidence=[_file_ev(p) for p in misplaced_configs[:4]],
                    confidence=0.8,
                    consequences="Configuration loading breaks or duplicates when config files sit outside predictable paths.",
                    recommendation="Group shared non-root configs under `config/` after checking runtime config loaders.",
                    detection_method="role_and_path_analysis",
                    epistemic_status="inferred",
                )
            )

        # 4) Deeply nested redundant wrappers & empty dirs/files
        deep_files = [f["rel_path"] for f in active_files if len(PurePosixPath(f["rel_path"]).parts) >= 5]
        if deep_files:
            findings.append(
                StructuralFinding(
                    finding_id=next_id("deep_nesting"),
                    category="structural",
                    severity="low",
                    title=f"{len(deep_files)} file(s) inside deeply nested folder chains (depth >= 5)",
                    reason=f"Paths like `{deep_files[0]}` span >= 5 directory levels, often adding single-child wrapper directories.",
                    affected_files=deep_files[:15],
                    affected_dirs=sorted({_norm_rel_dir(p) for p in deep_files}),
                    evidence=[EvidenceRef(file_path=p, line_start=1, line_end=1, snippet=f"Depth {len(PurePosixPath(p).parts)}") for p in deep_files[:4]],
                    confidence=0.84,
                    consequences="Deep directory chains lengthen relative imports (`../../../../`) and slow developer navigation.",
                    recommendation="Flatten redundant single-purpose wrapper directories while preserving package namespaces.",
                    detection_method="path_depth_scan",
                    epistemic_status="verified",
                )
            )

        if empty_dirs or empty_files:
            findings.append(
                StructuralFinding(
                    finding_id=next_id("empty_items"),
                    category="duplicate",
                    severity="low",
                    title=f"{len(empty_dirs)} empty directory(s) and {len(empty_files)} empty file(s) detected",
                    reason="Empty directories or 0-byte files clutter workspace trees and may signal abandoned stubs.",
                    affected_files=empty_files[:15],
                    affected_dirs=empty_dirs[:15],
                    evidence=[EvidenceRef(file_path=p, line_start=1, line_end=1, snippet="0-byte file") for p in empty_files[:3]],
                    confidence=0.95,
                    consequences="Confuses contributors about whether a module or package is active.",
                    recommendation="Review empty placeholders cleanly; keep only intentional `.gitkeep` markers.",
                    detection_method="filesystem_size_scan",
                    epistemic_status="verified",
                )
            )

        # 5) Unclear / ambiguous naming or mixed naming conventions inside the same directory
        ambiguous_named = [
            f["rel_path"]
            for f in active_files
            if any(tok in re.split(r"[/._-]+", f["rel_path"].lower()) for tok in AMBIGUOUS_NAME_TOKENS)
        ]
        if ambiguous_named:
            findings.append(
                StructuralFinding(
                    finding_id=next_id("unclear_names"),
                    category="structural",
                    severity="low",
                    title=f"{len(ambiguous_named)} path(s) use generic or temporary names (`misc`/`old`/`temp`/`final`)",
                    reason=f"Paths (`{', '.join(ambiguous_named[:6])}`) contain ambiguous directory or file names.",
                    affected_files=ambiguous_named,
                    affected_dirs=sorted({_norm_rel_dir(p) for p in ambiguous_named}),
                    evidence=[EvidenceRef(file_path=p, line_start=1, line_end=1, snippet="Generic/temporary naming token") for p in ambiguous_named[:4]],
                    confidence=0.87,
                    consequences="Unclear naming encourages developers to dump unrelated code into catch-all folders.",
                    recommendation="Move active modules into responsibility-named directories and audit `old`/`temp` files.",
                    detection_method="path_token_analysis",
                    epistemic_status="heuristic",
                )
            )

        for dpath, dfiles in sorted(by_dir.items()):
            code_stems = [
                _naming_style(PurePosixPath(f["rel_path"]).stem)
                for f in dfiles
                if file_roles[f["rel_path"]] in ("frontend", "backend_api", "database", "domain_logic")
                and PurePosixPath(f["rel_path"]).stem not in ("__init__", "main", "index", "app")
            ]
            distinct = {st for st in code_stems if st != "other"}
            if len(code_stems) >= 3 and len(distinct) >= 3:
                findings.append(
                    StructuralFinding(
                        finding_id=next_id("inconsistent_naming"),
                        category="structural",
                        severity="low",
                        title=f"Inconsistent file naming conventions inside `{dpath}`",
                        reason=f"Sibling source files in `{dpath}` mix naming styles ({', '.join(sorted(distinct))}).",
                        affected_files=[f["rel_path"] for f in dfiles[:8]],
                        affected_dirs=[dpath],
                        evidence=[EvidenceRef(file_path=dfiles[0]["rel_path"], line_start=1, line_end=1, snippet="Mixed sibling naming conventions")],
                        confidence=0.76,
                        consequences="Mixed casing causes case-sensitivity bugs across Linux/Windows and inconsistent import paths.",
                        recommendation=f"Standardize naming conventions inside `{dpath}` for new modules.",
                        detection_method="filename_style_analysis",
                        epistemic_status="heuristic",
                    )
                )

        # 6) Dependency checks: cycles, fragile relative imports, dynamic imports, build refs, cross-location imports
        dep_graph = nx.DiGraph()
        for src_fp, outs in file_imports_out.items():
            for o in outs:
                if o["target"] != src_fp:
                    dep_graph.add_edge(src_fp, o["target"])
        cycles = [sorted(c) for c in nx.simple_cycles(dep_graph) if len(c) >= 2]
        # Deduplicate equivalent sorted cycles
        seen_cycles: set[tuple[str, ...]] = set()
        unique_cycles: list[list[str]] = []
        for raw_c in nx.simple_cycles(dep_graph):
            if len(raw_c) < 2:
                continue
            key = tuple(sorted(raw_c))
            if key not in seen_cycles:
                seen_cycles.add(key)
                unique_cycles.append(raw_c)

        if unique_cycles:
            cyc_files = sorted({fp for c in unique_cycles for fp in c})
            cyc_edges_ev: list[EvidenceRef] = []
            cyc_edge_strs: list[str] = []
            cyc_file_set = set(cyc_files)
            for src_fp in cyc_files:
                for o in file_imports_out.get(src_fp, []):
                    if o["target"] in cyc_file_set and o["target"] != src_fp:
                        cyc_edge_strs.append(f"{src_fp} -> {o['target']}")
                        raw_ev = o["edge"].get("evidence") or {}
                        cyc_edges_ev.append(
                            EvidenceRef(
                                file_path=src_fp,
                                line_start=int(raw_ev.get("line_start") or 1),
                                line_end=int(raw_ev.get("line_end") or raw_ev.get("line_start") or 1),
                                snippet=str(raw_ev.get("snippet") or f"imports {o['target']}")[:180],
                            )
                        )
            findings.append(
                StructuralFinding(
                    finding_id=next_id("dep_cycles"),
                    category="dependency",
                    severity="critical" if any(len(c) >= 3 for c in unique_cycles) else "high",
                    title=f"{len(unique_cycles)} circular file dependency cycle(s) detected",
                    reason=f"Circular imports exist: {'; '.join(' -> '.join([*c, c[0]]) for c in unique_cycles[:4])}.",
                    affected_files=cyc_files,
                    affected_dirs=sorted({_norm_rel_dir(p) for p in cyc_files}),
                    evidence=cyc_edges_ev[:6] if cyc_edges_ev else [_file_ev(p, "Part of circular import cycle") for p in cyc_files[:4]],
                    confidence=0.96,
                    consequences="Circular imports cause partial module initialization errors and tightly lock folders together during reorganization.",
                    recommendation="Extract shared contracts/types into a dependency-free shared module before relocating cyclic files.",
                    detection_method="import_cycle_graph",
                    epistemic_status="verified",
                    supporting_edges=cyc_edge_strs[:10],
                )
            )

        relative_imports_list: list[dict[str, Any]] = []
        unexpected_cross_imports: list[dict[str, Any]] = []
        for src_fp, outs in file_imports_out.items():
            src_role = file_roles.get(src_fp, "")
            for o in outs:
                tgt_fp = o["target"]
                tgt_role = file_roles.get(tgt_fp, "")
                ev = o["edge"].get("evidence") or {}
                snippet = str(ev.get("snippet") or "")
                if ".." in snippet or "from ." in snippet or snippet.strip().startswith(("import ", "import(")) and ("./" in snippet or "../" in snippet):
                    relative_imports_list.append(
                        {"source": src_fp, "target": tgt_fp, "line": ev.get("line_start", 1), "snippet": snippet[:120]}
                    )
                if src_role in ("backend_api", "domain_logic", "frontend", "database") and (
                    tgt_role == "tests" or any(tok in tgt_fp.lower() for tok in ("/misc/", "/old/", "/temp/", "/scripts/"))
                ):
                    unexpected_cross_imports.append({"source": src_fp, "target": tgt_fp, "line": ev.get("line_start", 1)})

        if relative_imports_list:
            rel_files = sorted({r["source"] for r in relative_imports_list})
            has_parent_hop = any(".." in r["snippet"] for r in relative_imports_list)
            findings.append(
                StructuralFinding(
                    finding_id=next_id("dep_relative"),
                    category="dependency",
                    severity="high" if has_parent_hop else "informational",
                    title=f"{len(relative_imports_list)} relative import/path reference(s) affected by relocation",
                    reason="Relative imports/references (`./` or `../` or `from .`) depend directly on source-to-target relative folder geometry.",
                    affected_files=rel_files[:15],
                    affected_dirs=sorted({_norm_rel_dir(p) for p in rel_files}),
                    evidence=[EvidenceRef(file_path=r["source"], line_start=int(r["line"]), line_end=int(r["line"]), snippet=r["snippet"]) for r in relative_imports_list[:4]],
                    confidence=0.94,
                    consequences="Moving either the importer or imported file without rewriting relative paths causes immediate ImportError / 404 failures.",
                    recommendation="Include approved reference updates in the Execution Plan when moving these files.",
                    detection_method="ast_import_path_analysis",
                    epistemic_status="verified",
                    supporting_edges=[f"{r['source']} -> {r['target']}" for r in relative_imports_list[:10]],
                )
            )

        if unexpected_cross_imports:
            findings.append(
                StructuralFinding(
                    finding_id=next_id("dep_unexpected"),
                    category="dependency",
                    severity="high",
                    title=f"{len(unexpected_cross_imports)} import(s) reach into unexpected directories (tests/misc/old/scripts)",
                    reason="Core application code imports from non-runtime or temporary locations (`tests`, `misc`, `old`, `scripts`).",
                    affected_files=sorted({x["source"] for x in unexpected_cross_imports} | {x["target"] for x in unexpected_cross_imports}),
                    affected_dirs=sorted({_norm_rel_dir(x["target"]) for x in unexpected_cross_imports}),
                    evidence=[EvidenceRef(file_path=x["source"], line_start=int(x["line"]), line_end=int(x["line"]), snippet=f"Imports `{x['target']}`") for x in unexpected_cross_imports[:4]],
                    confidence=0.91,
                    consequences="Production deployments may fail if `tests` or `scripts` are excluded, and relocation risks hidden breakage.",
                    recommendation="Promote shared utilities out of ad-hoc folders into production modules before clean reorganization.",
                    detection_method="dependency_boundary_check",
                    epistemic_status="verified",
                    supporting_edges=[f"{x['source']} -> {x['target']}" for x in unexpected_cross_imports[:10]],
                )
            )

        if dynamic_import_items or runtime_asset_items:
            dyn_files = sorted({d["file"] for d in dynamic_import_items} | {r["file"] for r in runtime_asset_items})
            has_unresolvable = bool(dynamic_uncertain_files)
            findings.append(
                StructuralFinding(
                    finding_id=next_id("dep_dynamic"),
                    category="dependency",
                    severity="critical" if has_unresolvable else "high",
                    title=f"{len(dynamic_import_items)} dynamic import(s) and {len(runtime_asset_items)} runtime file/asset lookup(s)",
                    reason="Files load modules or assets dynamically via `importlib`, `import()`, `require()`, `open()`, or `Path()`, which static AST rewrites cannot always follow automatically.",
                    affected_files=dyn_files,
                    affected_dirs=sorted({_norm_rel_dir(p) for p in dyn_files}),
                    evidence=[
                        EvidenceRef(
                            file_path=(dynamic_import_items + runtime_asset_items)[0]["file"],
                            line_start=int((dynamic_import_items + runtime_asset_items)[0].get("line", 1)),
                            line_end=int((dynamic_import_items + runtime_asset_items)[0].get("line", 1)),
                            snippet=str((dynamic_import_items + runtime_asset_items)[0])[:160],
                        )
                    ],
                    confidence=0.9,
                    consequences="Blindly relocating dynamically loaded plugins or runtime asset directories breaks runtime resolution without static compiler errors.",
                    recommendation="Mark dynamically dependent files for manual path audit before allowing automated movement.",
                    detection_method="ast_dynamic_pattern_scan",
                    epistemic_status="unresolved_dynamic" if has_unresolvable else "verified",
                )
            )

        if config_build_refs:
            cfg_files = sorted({c["source_file"] for c in config_build_refs})
            findings.append(
                StructuralFinding(
                    finding_id=next_id("dep_config"),
                    category="dependency",
                    severity="high",
                    title=f"{len(config_build_refs)} build/config/Docker path reference(s) depend on fixed paths",
                    reason="Build manifests, Dockerfiles, or YAML configs reference specific source paths (`COPY`, scripts, `main`).",
                    affected_files=cfg_files,
                    affected_dirs=sorted({_norm_rel_dir(p) for p in cfg_files}),
                    evidence=[EvidenceRef(file_path=c["source_file"], line_start=int(c["line"]), line_end=int(c["line"]), snippet=f"{c['kind']}: {c['raw_ref']}") for c in config_build_refs[:4]],
                    confidence=0.92,
                    consequences="Container builds or CLI entrypoints fail immediately if referenced paths move without updating config files.",
                    recommendation="Review affected build/config references alongside any proposed file moves.",
                    detection_method="config_path_extraction",
                    epistemic_status="verified",
                )
            )

        # 7) Duplicate SHA-256 content + potential source-code duplication + apparently unused files
        sha_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for f in active_files:
            sha = file_hashes.get(f["rel_path"])
            if sha and f.get("size_bytes", 0) > 0:
                sha_groups[sha].append(f)

        duplicate_clusters: list[DuplicateCluster] = []
        for sha, group in sorted(sha_groups.items()):
            if len(group) >= 2:
                paths = sorted(x["rel_path"] for x in group)
                duplicate_clusters.append(DuplicateCluster(sha256=sha, size_bytes=int(group[0].get("size_bytes", 0)), files=paths))
                findings.append(
                    StructuralFinding(
                        finding_id=next_id("dup_sha256"),
                        category="duplicate",
                        severity="critical" if len(paths) >= 3 or any(file_roles[p] != "assets" for p in paths) else "high",
                        title=f"Identical duplicate content (SHA-256 verified) across {len(paths)} files",
                        reason=f"SHA-256 digest `{sha[:12]}...` proves byte-for-byte identical contents across: `{'`, `'.join(paths)}`.",
                        affected_files=paths,
                        affected_dirs=sorted({_norm_rel_dir(p) for p in paths}),
                        evidence=[EvidenceRef(file_path=p, line_start=1, line_end=1, snippet=f"sha256={sha[:16]} ({group[0].get('size_bytes', 0)} bytes)") for p in paths[:4]],
                        confidence=1.0,
                        consequences="Bug fixes applied to one copy silently diverge from the identical duplicate.",
                        recommendation="Keep one canonical copy and audit callers before removing duplicates manually (SWI never deletes files automatically).",
                        detection_method="sha256_exact_digest",
                        epistemic_status="verified",
                    )
                )

        # Potentially duplicated source code (different hashes, similar normalized line shingles)
        code_shingles: list[tuple[str, str, set[str]]] = []
        for f in active_files:
            fp = f["rel_path"]
            if f["status"] == "supported" and file_roles[fp] in ("frontend", "backend_api", "database", "domain_logic") and f.get("size_bytes", 0) > 0:
                try:
                    txt, _, _ = read_file_line_range(root, fp, 1, 250, self.settings.privacy)
                except Exception:
                    continue
                toks = _normalize_code_tokens(txt)
                if len(toks) >= 5:
                    code_shingles.append((fp, f["language"], toks))

        potential_dups: list[dict[str, Any]] = []
        for i in range(len(code_shingles)):
            fp1, lang1, s1 = code_shingles[i]
            for j in range(i + 1, len(code_shingles)):
                fp2, lang2, s2 = code_shingles[j]
                if lang1 != lang2 or file_hashes.get(fp1) == file_hashes.get(fp2):
                    continue
                inter = len(s1 & s2)
                union = len(s1 | s2)
                jaccard = round(inter / union, 2) if union else 0.0
                if jaccard >= 0.72 and inter >= 5:
                    potential_dups.append({"file_a": fp1, "file_b": fp2, "similarity": jaccard, "language": lang1})
                    findings.append(
                        StructuralFinding(
                            finding_id=next_id("dup_code"),
                            category="duplicate",
                            severity="medium",
                            title=f"Potentially duplicated {lang1} implementation ({int(jaccard * 100)}% structural similarity)",
                            reason=f"`{fp1}` and `{fp2}` share {int(jaccard * 100)}% normalized line shingles ({inter} matching blocks) despite different SHA-256 digests.",
                            affected_files=[fp1, fp2],
                            affected_dirs=sorted({_norm_rel_dir(fp1), _norm_rel_dir(fp2)}),
                            evidence=[
                                EvidenceRef(file_path=fp1, line_start=1, line_end=15, snippet="High normalized code overlap"),
                                EvidenceRef(file_path=fp2, line_start=1, line_end=15, snippet="High normalized code overlap"),
                            ],
                            confidence=min(0.88, round(0.55 + jaccard * 0.35, 2)),
                            consequences="Divergent copies of similar logic often indicate copy-pasted modules left after partial refactors.",
                            recommendation="Inspect both modules manually to determine whether shared helpers should be extracted.",
                            detection_method="token_shingle_similarity",
                            epistemic_status="inferred",
                        )
                    )

        # Plausible source-to-compiled-artifact associations (strictly inferred, never claimed as verified build logs)
        if inferred_artifact_links:
            art_files = sorted({x["artifact"] for x in inferred_artifact_links} | {x["source"] for x in inferred_artifact_links})
            pairs_txt = "; ".join(f"`{x['artifact']}` -> plausible output of `{x['source']}`" for x in inferred_artifact_links[:6])
            findings.append(
                StructuralFinding(
                    finding_id=next_id("inferred_artifacts"),
                    category="logical",
                    severity="informational",
                    title=f"{len(inferred_artifact_links)} plausible compiled artifact association(s) inferred",
                    reason=f"Sibling compiled binaries and sources share basename and directory ({pairs_txt}); build provenance is not verified without build logs.",
                    affected_files=art_files,
                    affected_dirs=sorted({_norm_rel_dir(p) for p in art_files}),
                    evidence=[_file_ev(x["source"], f"Matching source for `{x['artifact']}` (inferred by name/dir)") for x in inferred_artifact_links[:4]],
                    confidence=0.65,
                    consequences="Separating compiled binaries from their corresponding source files can confuse manual builds or cleanup.",
                    recommendation="Keep matching source and compiled artifacts paired if organized, and verify build outputs via actual build scripts.",
                    detection_method="name_location_heuristic",
                    epistemic_status="inferred",
                )
            )

        # Apparently unused / obsolete candidates (excluding unsupported compiled artifacts, uncertain files, and entry points)
        unused_candidates: list[str] = []
        for f in active_files:
            fp = f["rel_path"]
            role = file_roles[fp]
            ext = f["extension"].lower()
            if (
                role in ("protected", "docs", "config", "tests", "compiled_artifact", "uncertain", "standalone_c", "standalone_java")
                or f["status"] in ("unsupported", "skipped_too_large")
                or ext in COMPILED_ARTIFACT_EXTENSIONS
                or fp in protected_files
                or fp in framework_eval.preserved_files
            ):
                continue
            fsyms = syms_by_file.get(fp, [])
            is_entry = any(s["kind"] in ("entry_point", "api_route") for s in fsyms) or bool((f.get("metadata") or {}).get("app_instances"))
            has_incoming = bool(file_imports_in.get(fp) or file_refs_in.get(fp) or be_from_fe_files.get(fp))
            has_outgoing_fe = bool(fe_to_be_files.get(fp))
            if not is_entry and not has_incoming and not has_outgoing_fe and fp not in empty_files:
                unused_candidates.append(fp)

        if unused_candidates:
            findings.append(
                StructuralFinding(
                    finding_id=next_id("unused_files"),
                    category="duplicate",
                    severity="low" if len(unused_candidates) <= 2 else "medium",
                    title=f"{len(unused_candidates)} apparently unreferenced file(s) detected",
                    reason=f"No static imports, UI triggers, asset refs, or config path refs target `{', '.join(unused_candidates[:6])}`.",
                    affected_files=unused_candidates,
                    affected_dirs=sorted({_norm_rel_dir(p) for p in unused_candidates}),
                    evidence=[_file_ev(p, "Zero resolved incoming graph edges") for p in unused_candidates[:4]],
                    confidence=0.72,
                    consequences="May be obsolete leftovers, standalone scripts, or dynamically invoked assets.",
                    recommendation="Review whether these files are loaded outside static analysis before moving or archiving; never auto-delete.",
                    detection_method="incoming_reference_graph",
                    epistemic_status="inferred",
                )
            )

        # ------------------------------------------------------------------
        # Phase 2 Intelligence Depth: Features, Mixed Concerns, Unused Symbols, Architecture
        # ------------------------------------------------------------------
        feature_groups = build_feature_groups(
            files=files,
            symbols=symbols,
            edges=edges,
            file_roles=file_roles,
            syms_by_file=syms_by_file,
            sym_by_id=sym_by_id,
            file_imports_out=file_imports_out,
            file_imports_in=file_imports_in,
            file_refs_out=file_refs_out,
            file_refs_in=file_refs_in,
            fe_to_be_files=fe_to_be_files,
            be_from_fe_files=be_from_fe_files,
            doc_edges=doc_edges,
            protected_files=set(protected_files),
            uncertain_files=set(uncertain_files),
            framework_eval=framework_eval,
        )
        mixed_findings = detect_mixed_responsibilities(
            files=files,
            symbols=symbols,
            edges=edges,
            file_roles=file_roles,
            syms_by_file=syms_by_file,
            feature_groups=feature_groups,
            framework_eval=framework_eval,
            root=root,
            privacy=self.settings.privacy,
        )
        unused_symbols, unused_sym_findings = detect_unused_symbols(
            files=files,
            symbols=symbols,
            edges=edges,
            file_roles=file_roles,
            syms_by_file=syms_by_file,
            file_imports_in=file_imports_in,
            framework_eval=framework_eval,
            root=root,
            privacy=self.settings.privacy,
        )
        arch_summary, arch_findings = analyze_architecture_boundaries(
            files=files,
            edges=edges,
            file_roles=file_roles,
            syms_by_file=syms_by_file,
            sym_by_id=sym_by_id,
            feature_groups=feature_groups,
            framework_eval=framework_eval,
            protected_files=set(protected_files),
        )
        findings.extend(mixed_findings)
        findings.extend(unused_sym_findings)
        findings.extend(arch_findings)

        # Respect unconventional but cohesive organization explicitly (Informational)
        serious_count = sum(1 for fn in findings if fn.severity in ("critical", "high", "medium"))
        if domain_cohesive_dirs and serious_count == 0:
            layout_style = "clean_feature_grouped"
            findings.append(
                StructuralFinding(
                    finding_id=next_id("info_feature_layout"),
                    category="structural",
                    severity="informational",
                    title="Cohesive domain/feature-grouped layout preserved",
                    reason=f"Directories `{', '.join(sorted(domain_cohesive_dirs))}` intentionally co-locate related code/models/routes without structural mixing.",
                    affected_dirs=sorted(domain_cohesive_dirs),
                    affected_files=[],
                    evidence=[],
                    confidence=0.92,
                    consequences="No maintenance penalty; SWI treats intentional feature/domain grouping as clean.",
                    recommendation="Keep existing intentional domain directories unchanged.",
                    detection_method="directory_cohesion_analysis",
                    epistemic_status="verified",
                )
            )
        elif serious_count == 0:
            layout_style = "clean_conventional"
        elif any(fn.finding_id.startswith(("struct_mixed", "struct_multiproject")) for fn in findings):
            layout_style = "flat_mixed"
        elif any(fn.finding_id.startswith("struct_scatter") for fn in findings):
            layout_style = "dispersed"
        else:
            layout_style = "mixed"

        # ------------------------------------------------------------------
        # Reconstruct Logical Component Groups (never force uncertain files!)
        # ------------------------------------------------------------------
        role_labels = {
            "frontend": ("Frontend UI & Client", "frontend"),
            "backend_api": ("Backend API, Routing & Orchestration", "backend"),
            "database": ("Database Schema & Persistence", "backend/db"),
            "domain_logic": ("Core Domain & Service Logic", "backend"),
            "standalone_c": ("Standalone C Programs", "(keep separate or under c_programs/)"),
            "standalone_java": ("Standalone Java Programs", "(keep separate or under java_programs/)"),
            "compiled_artifact": ("Compiled & Generated Artifacts", "(keep paired with source)"),
            "tests": ("Automated Tests", "tests"),
            "docs": ("Documentation & Specifications", "docs"),
            "config": ("Configuration & Build", "config"),
            "assets": ("Static Media & Assets", "assets"),
        }
        grouped_files_by_role: dict[str, list[str]] = defaultdict(list)
        for f in active_files:
            r = file_roles[f["rel_path"]]
            if r in role_labels:
                grouped_files_by_role[r].append(f["rel_path"])

        # Build clean technical / standalone / artifact groups without conflating unrelated languages
        logical_groups: list[LogicalComponentGroup] = []
        gid = 0
        for rkey, gfiles in sorted(grouped_files_by_role.items()):
            gid += 1
            gname, target_hint = role_labels[rkey]
            langs = sorted({file_by_path[fp]["language"] for fp in gfiles})
            dep_refs = sorted(
                {
                    tgt
                    for fp in gfiles
                    for tgt in (
                        [d["target"] for d in file_imports_out.get(fp, [])]
                        + list(fe_to_be_files.get(fp, set()))
                        + ([artifact_to_source[fp]] if fp in artifact_to_source else [])
                        + source_to_artifacts.get(fp, [])
                    )
                    if tgt not in gfiles
                }
            )
            if rkey == "compiled_artifact":
                rationale = f"Unsupported compiled binary/bytecode artifact(s) ({len(gfiles)} file(s)); kept isolated from dead source candidates with inferred source associations only."
                grp_conf = 0.65 if any(fp in artifact_to_source for fp in gfiles) else 0.78
            elif rkey in ("standalone_c", "standalone_java"):
                rationale = f"Independent standalone executable program(s) with own `entry_point`; separated from the main application stack."
                grp_conf = 0.92
            else:
                rationale = f"Grouped {len(gfiles)} file(s) sharing `{rkey}` symbols, edges, and dependencies."
                grp_conf = 0.88
            logical_groups.append(
                LogicalComponentGroup(
                    group_id=f"grp_{rkey}_{gid}",
                    name=gname,
                    role=rkey,
                    files=sorted(gfiles),
                    languages=langs,
                    target_dir_hint=target_hint,
                    evidence=[EvidenceRef(file_path=fp, line_start=1, line_end=1, snippet=file_by_path[fp].get("purpose_hint") or fp) for fp in sorted(gfiles)[:4]],
                    confidence=grp_conf,
                    dependency_refs=dep_refs[:12],
                    rationale=rationale,
                )
            )

        if uncertain_files:
            logical_groups.append(
                LogicalComponentGroup(
                    group_id="grp_uncertain",
                    name="Uncertain / Unclassified Files",
                    role="uncertain",
                    files=sorted(uncertain_files),
                    languages=sorted({file_by_path[fp]["language"] for fp in uncertain_files}),
                    target_dir_hint="(keep in place until reviewed)",
                    evidence=[EvidenceRef(file_path=fp, line_start=1, line_end=1, snippet="Insufficient symbols/edges to establish component ownership") for fp in sorted(uncertain_files)[:4]],
                    confidence=0.4,
                    rationale="Uncertain files are deliberately kept isolated rather than forced into incorrect groups.",
                )
            )

        # Optional LLM ambiguity interpretation for uncertain files (never mandatory!)
        llm_refinements: list[dict[str, Any]] = []
        if use_llm and uncertain_files:
            avail, _ = self.router.is_available("qa_synthesis")
            if avail:
                llm_refinements = self._optional_llm_hints(workspace_id, root, uncertain_files[:6], file_by_path)

        # ------------------------------------------------------------------
        # Generate Proposed Target Directory Structure & Move Proposals
        # ------------------------------------------------------------------
        proposal_files = [f for f in files if f["status"] != "excluded_ignored"]
        proposals = self._build_move_proposals(
            files=proposal_files,
            file_roles=file_roles,
            protected_files=set(protected_files),
            uncertain_files=set(uncertain_files),
            dynamic_uncertain_files=dynamic_uncertain_files,
            domain_cohesive_dirs=domain_cohesive_dirs,
            findings=findings,
            file_imports_in=file_imports_in,
            file_imports_out=file_imports_out,
            file_refs_in=file_refs_in,
            file_refs_out=file_refs_out,
            config_build_refs=config_build_refs,
            doc_edges=doc_edges,
            root=root,
            framework_eval=framework_eval,
            artifact_to_source=artifact_to_source,
            source_to_artifacts=source_to_artifacts,
        )

        # Recompute relative references between moved/unmoved files accurately (incoming AND outgoing)
        final_dest_map = {p.source_path: p.proposed_path for p in proposals}
        self._populate_proposal_reference_updates(
            proposals=proposals,
            final_dest_map=final_dest_map,
            idx=cross_idx,
            root=root,
            moving_sources={p.source_path for p in proposals if p.action == "move"},
        )

        # Build Current & Proposed Folder Trees
        current_entries = [
            {
                "path": f["rel_path"],
                "role": file_roles.get(f["rel_path"], ""),
                "language": f["language"],
                "status": f["status"],
            }
            for f in files
        ]
        proposed_entries: list[dict[str, Any]] = []
        for f in files:
            fp = f["rel_path"]
            dest = final_dest_map.get(fp, fp)
            proposed_entries.append(
                {
                    "path": dest,
                    "role": file_roles.get(fp, ""),
                    "language": f["language"],
                    "status": f["status"],
                    "moved_from": fp if dest != fp else None,
                }
            )
        current_tree = _build_folder_tree(current_entries, empty_dirs, is_proposed=False)
        proposed_tree = _build_folder_tree(proposed_entries, [], is_proposed=True)

        # Compute transparent, explainable severity counts & optional health index
        sev_counts = {sev: sum(1 for fn in findings if fn.severity == sev) for sev in ("critical", "high", "medium", "low", "informational")}
        score_breakdown = self._compute_explainable_score(findings)

        move_count = sum(1 for p in proposals if p.action == "move")
        messiness_summary = (
            f"Layout assessment: `{layout_style}` across {len(active_files)} files. "
            f"Detected {sev_counts['critical']} critical, {sev_counts['high']} high, {sev_counts['medium']} medium, and {sev_counts['low']} low findings; "
            f"proposed {move_count} safe relocation(s) and kept {len(proposals) - move_count} file(s) untouched (read-only analysis)."
        )

        html_css_js_refs = [
            {"source": s, "target": o["target"], "raw_ref": o.get("raw_ref", "")}
            for s, outs in file_refs_out.items()
            for o in outs
            if o.get("raw_ref")
        ]
        dep_summary = DependencyImpactSummary(
            circular_dependencies=unique_cycles,
            relative_imports=relative_imports_list,
            dynamic_imports=dynamic_import_items,
            runtime_asset_refs=runtime_asset_items + html_css_js_refs,
            config_build_refs=config_build_refs,
            doc_refs=[{"doc": d["doc"], "target": d["target"]} for d in doc_edges],
            unexpected_cross_imports=unexpected_cross_imports,
        )

        epistemic_counts = Counter(fn.epistemic_status for fn in findings)
        unused_status_counts = Counter(u.status for u in unused_symbols)
        evidence_summary = {
            "verified_findings": int(epistemic_counts.get("verified", 0)),
            "inferred_findings": int(epistemic_counts.get("inferred", 0)),
            "heuristic_findings": int(epistemic_counts.get("heuristic", 0)),
            "unresolved_dynamic_findings": int(epistemic_counts.get("unresolved_dynamic", 0)),
            "verified_unused_symbols": int(unused_status_counts.get("verified_unused", 0)),
            "probable_unused_symbols": int(unused_status_counts.get("probable_unused", 0)),
            "unknown_symbols": int(unused_status_counts.get("unknown", 0)),
            "architecture_violations": len(arch_summary.violations),
            "feature_groups": len(feature_groups),
            "frameworks": len(framework_eval.insights),
        }

        if stale_upgrade_warning:
            findings.append(
                StructuralFinding(
                    finding_id=next_id("stale_snapshot"),
                    category="structural",
                    severity="low",
                    title="Persisted snapshot uses older analysis versions",
                    reason=stale_upgrade_warning,
                    affected_files=[],
                    affected_dirs=[],
                    evidence=[],
                    confidence=0.95,
                    consequences="Older symbol or scanner metadata may affect role detection until a fresh snapshot publishes.",
                    recommendation="Run Re-scan or Full Rebuild when the workspace path is accessible.",
                    detection_method="version_metadata_check",
                    epistemic_status="verified",
                )
            )

        assessment = OrganizationAssessment(
            assessment_id=f"org_{uuid.uuid4().hex[:12]}",
            workspace_id=workspace_id,
            snapshot_id=snapshot_id,
            analyzer_version=versioning.ORGANIZATION_ANALYZER_VERSION,
            snapshot_analysis_versions=snapshot_analysis_versions or {},
            read_only_verified=True,
            executed=False,
            layout_style=layout_style,
            messiness_summary=messiness_summary,
            severity_counts=sev_counts,
            score_breakdown=score_breakdown,
            findings=findings,
            logical_groups=logical_groups,
            feature_groups=feature_groups,
            framework_insights=framework_eval.insights,
            unused_symbols=unused_symbols,
            architecture_analysis=arch_summary,
            evidence_summary=evidence_summary,
            uncertain_files=sorted(uncertain_files),
            protected_files=sorted(set(protected_files)),
            empty_dirs=empty_dirs,
            empty_files=sorted(empty_files),
            duplicate_clusters=duplicate_clusters,
            potential_code_duplications=potential_dups,
            unused_candidates=sorted(unused_candidates),
            dependency_impacts=dep_summary,
            current_tree=current_tree,
            proposed_tree=proposed_tree,
            proposals=proposals,
            llm_refinements=llm_refinements,
        )
        self.store.save_organization_assessment(assessment.assessment_id, workspace_id, snapshot_id, assessment.model_dump())
        return assessment

    def _compute_explainable_score(self, findings: list[StructuralFinding]) -> OrganizationScoreBreakdown:
        weights = {"critical": 18, "high": 10, "medium": 5, "low": 2, "informational": 0}
        caps = {"critical": 45, "high": 30, "medium": 20, "low": 10, "informational": 0}
        criteria: list[dict[str, Any]] = []
        total_deduction = 0
        for sev in ("critical", "high", "medium", "low", "informational"):
            cnt = sum(1 for f in findings if f.severity == sev)
            ded = min(caps[sev], cnt * weights[sev])
            total_deduction += ded
            criteria.append(
                {
                    "severity": sev,
                    "count": cnt,
                    "weight_per_finding": weights[sev],
                    "cap": caps[sev],
                    "deduction": ded,
                }
            )
        score = max(0, 100 - total_deduction)
        explanation = (
            f"Optional structural health index = 100 - sum(capped severity deductions) = {score}/100. "
            "Informational notes incur 0 deduction so intentional unconventional layouts are not penalized."
        )
        return OrganizationScoreBreakdown(score=score, explanation=explanation, criteria=criteria)

    def _build_move_proposals(
        self,
        *,
        files: list[dict[str, Any]],
        file_roles: dict[str, str],
        protected_files: set[str],
        uncertain_files: set[str],
        dynamic_uncertain_files: set[str],
        domain_cohesive_dirs: set[str],
        findings: list[StructuralFinding],
        file_imports_in: dict[str, set[str]],
        file_imports_out: dict[str, list[dict[str, Any]]],
        file_refs_in: dict[str, set[str]],
        file_refs_out: dict[str, list[dict[str, Any]]],
        config_build_refs: list[dict[str, Any]],
        doc_edges: list[dict[str, Any]],
        root: Path,
        framework_eval: FrameworkEvaluationResult | None = None,
        artifact_to_source: dict[str, str] | None = None,
        source_to_artifacts: dict[str, list[str]] | None = None,
    ) -> list[FileMoveProposal]:
        # Detect existing clean folders so we reuse established project conventions instead of churning paths
        lang_by_path = {f["rel_path"]: f.get("language", "") for f in files}
        all_dirs = {_norm_rel_dir(f["rel_path"]) for f in files}
        has_frontend_dir = next((d for d in sorted(all_dirs) if d.lower() in CONVENTIONAL_FRONTEND_DIRS), None)
        has_backend_dir = next((d for d in sorted(all_dirs) if d.lower() in CONVENTIONAL_BACKEND_DIRS), None)
        has_tests_dir = next((d for d in sorted(all_dirs) if d.lower() in ("tests", "test")), None)
        has_docs_dir = next((d for d in sorted(all_dirs) if d.lower() in ("docs", "doc")), None)
        has_assets_dir = next((d for d in sorted(all_dirs) if d.lower() in ("assets", "static", "public/assets", "frontend/assets")), None)

        has_backend_and_frontend = any(r == "frontend" for r in file_roles.values()) and any(
            r in ("backend_api", "database", "domain_logic") for r in file_roles.values()
        )
        # Flag dirs with mixed structural problems that need cleanup
        problem_dirs = {
            d
            for fn in findings
            if fn.finding_id.startswith(("struct_mixed", "struct_multiproject", "struct_scatter", "misplaced_", "unclear_names"))
            for d in fn.affected_dirs
        }
        # Map files referenced by a single config/subsystem for smarter config placement
        config_ref_targets: dict[str, set[str]] = defaultdict(set)
        for cr in config_build_refs:
            if cr.get("resolved_target"):
                config_ref_targets[cr["source_file"]].add(cr["resolved_target"])

        art_to_src = artifact_to_source or {}
        src_to_arts = source_to_artifacts or {}
        planned_dest_by_path: dict[str, str] = {}
        planned_action_by_path: dict[str, str] = {}
        reserved_destinations: set[str] = set()
        proposals: list[FileMoveProposal] = []
        move_seq = 0

        # Evaluate source files before compiled artifacts so paired binaries never split from their sources
        ordered_files = sorted(
            files,
            key=lambda x: (1 if file_roles.get(x["rel_path"]) == "compiled_artifact" else 0, x["rel_path"]),
        )
        for f in ordered_files:
            fp = f["rel_path"]
            role = file_roles.get(fp, "uncertain")
            cur_dir = _norm_rel_dir(fp)
            fname = PurePosixPath(fp).name
            deps = sorted(
                file_imports_in.get(fp, set())
                | file_refs_in.get(fp, set())
                | {o["target"] for o in file_imports_out.get(fp, [])}
                | {o["target"] for o in file_refs_out.get(fp, [])}
            )
            ev = [EvidenceRef(file_path=fp, line_start=1, line_end=1, snippet=f.get("purpose_hint") or fp)]

            move_seq += 1
            mid = f"move_{move_seq:03d}"

            def _record_prop(prop: FileMoveProposal) -> None:
                planned_dest_by_path[fp] = prop.proposed_path
                planned_action_by_path[fp] = prop.action
                proposals.append(prop)

            # 1) Never auto-move protected root manifests/secrets/locks
            if fp in protected_files:
                reserved_destinations.add(fp)
                is_secret = f.get("status") == "excluded_secret"
                _record_prop(
                    FileMoveProposal(
                        move_id=mid,
                        source_path=fp,
                        proposed_path=fp,
                        action="keep",
                        reason=(
                            "Excluded by privacy boundary; secrets are never read or moved automatically."
                            if is_secret
                            else "Root project manifest, build descriptor, or protected entry file stays anchored in place."
                        ),
                        logical_component=role,
                        evidence=ev,
                        confidence=1.0 if is_secret else 0.95,
                        dependencies_affected=deps,
                        risk="blocked",
                        blocked_reason=(
                            "Secret/credential file protected by privacy boundary"
                            if is_secret
                            else "Protected manifest/anchor file"
                        ),
                    )
                )
                continue

            # 2) Never automatically move files whose runtime usage is uncertain or dynamic
            if fp in uncertain_files:
                reserved_destinations.add(fp)
                _record_prop(
                    FileMoveProposal(
                        move_id=mid,
                        source_path=fp,
                        proposed_path=fp,
                        action="review",
                        reason="File purpose and runtime consumers could not be verified deterministically; kept in place pending review.",
                        logical_component="uncertain",
                        evidence=ev,
                        confidence=0.4,
                        dependencies_affected=deps,
                        risk="medium",
                        blocked_reason="Uncertain file role",
                    )
                )
                continue

            if fp in dynamic_uncertain_files:
                reserved_destinations.add(fp)
                _record_prop(
                    FileMoveProposal(
                        move_id=mid,
                        source_path=fp,
                        proposed_path=fp,
                        action="review",
                        reason="Contains unresolved dynamic import(s) or dynamic runtime path access; automatic move blocked for safety.",
                        logical_component=role,
                        evidence=ev,
                        confidence=0.6,
                        dependencies_affected=deps,
                        risk="high",
                        blocked_reason="Dynamic runtime path/import detected",
                    )
                )
                continue

            # 2b) Standalone C/Java executable entry points & compiled artifacts (never auto-route into Python backend/)
            if role in ("standalone_c", "standalone_java"):
                reserved_destinations.add(fp)
                paired_arts = src_to_arts.get(fp, [])
                art_note = (
                    f" Plausibly paired compiled artifact(s): `{'`, `'.join(paired_arts)}`."
                    if paired_arts
                    else ""
                )
                is_clean_lang_dir = cur_dir != "." and cur_dir not in problem_dirs
                _record_prop(
                    FileMoveProposal(
                        move_id=mid,
                        source_path=fp,
                        proposed_path=fp,
                        action="keep" if is_clean_lang_dir else "review",
                        reason=(
                            f"Standalone executable program (`{role}`) with independent entry point; kept separate from the web application's `backend/` stack.{art_note}"
                        ),
                        logical_component=role,
                        evidence=ev,
                        confidence=0.92,
                        dependencies_affected=sorted(set(deps) | set(paired_arts)),
                        risk="low",
                        blocked_reason="" if is_clean_lang_dir else "Standalone executable program — confirm destination before moving",
                    )
                )
                continue

            if role == "compiled_artifact":
                src_fp = art_to_src.get(fp)
                src_dest = planned_dest_by_path.get(src_fp, "") if src_fp else ""
                unsafe_generic_c_java_move = bool(
                    src_fp
                    and lang_by_path.get(src_fp) in ("c", "cpp", "java")
                    and src_dest.startswith("backend/")
                    and file_roles.get(src_fp) == "domain_logic"
                )
                if src_fp and planned_action_by_path.get(src_fp) == "move" and not unsafe_generic_c_java_move:
                    src_dest_dir = _norm_rel_dir(src_dest)
                    paired_dest = fname if src_dest_dir == "." else f"{src_dest_dir}/{fname}"
                    reserved_destinations.add(paired_dest)
                    _record_prop(
                        FileMoveProposal(
                            move_id=mid,
                            source_path=fp,
                            proposed_path=paired_dest,
                            action="move",
                            reason=f"Keep plausibly associated compiled artifact paired with moved source `{src_fp}` in `{src_dest_dir}/`.",
                            logical_component=role,
                            evidence=ev,
                            confidence=0.65,
                            dependencies_affected=[src_fp],
                            risk="medium",
                        )
                    )
                else:
                    reserved_destinations.add(fp)
                    assoc_note = (
                        f" Plausible compiled output of `{src_fp}` (inferred by matching name and directory; kept paired in place)."
                        if src_fp
                        else " Unsupported compiled binary/bytecode artifact with unknown build provenance."
                    )
                    _record_prop(
                        FileMoveProposal(
                            move_id=mid,
                            source_path=fp,
                            proposed_path=fp,
                            action="review",
                            reason=f"Compiled binary/bytecode artifact left untouched pending manual review.{assoc_note}",
                            logical_component=role,
                            evidence=ev,
                            confidence=0.65 if src_fp else 0.5,
                            dependencies_affected=[src_fp] if src_fp else deps,
                            risk="medium",
                            blocked_reason="Unsupported compiled artifact (build provenance unverified)",
                        )
                    )
                continue

            # 3) Respect intentional cohesive domain directories & recognized framework conventions
            preserved_files_map = framework_eval.preserved_files if framework_eval else {}
            preserved_dirs_map = framework_eval.preserved_dirs if framework_eval else {}
            if fp in preserved_files_map or (cur_dir in preserved_dirs_map and cur_dir not in problem_dirs):
                conv_reason = preserved_files_map.get(fp) or preserved_dirs_map.get(cur_dir) or "Framework layout convention"
                reserved_destinations.add(fp)
                _record_prop(
                    FileMoveProposal(
                        move_id=mid,
                        source_path=fp,
                        proposed_path=fp,
                        action="keep",
                        reason=f"Preserved by framework convention: {conv_reason}.",
                        logical_component=role,
                        evidence=ev,
                        confidence=0.94,
                        dependencies_affected=deps,
                        risk="low",
                    )
                )
                continue

            if cur_dir in domain_cohesive_dirs and cur_dir not in problem_dirs:
                reserved_destinations.add(fp)
                _record_prop(
                    FileMoveProposal(
                        move_id=mid,
                        source_path=fp,
                        proposed_path=fp,
                        action="keep",
                        reason=f"Belongs to cohesive feature/domain directory `{cur_dir}` with verified internal links.",
                        logical_component=role,
                        evidence=ev,
                        confidence=0.92,
                        dependencies_affected=deps,
                        risk="low",
                    )
                )
                continue

            # 4) Compute clean target folder ONLY when current location causes structural/logical problems
            target_dir = cur_dir
            move_reason = "Existing location aligns with its logical role."
            risk = "low"

            is_ambiguous_dir = any(tok in re.split(r"[/._-]+", cur_dir.lower()) for tok in AMBIGUOUS_NAME_TOKENS)
            needs_relocation = cur_dir in problem_dirs or is_ambiguous_dir

            if role == "tests":
                desired = has_tests_dir or "tests"
                if "test" not in cur_dir.lower() or is_ambiguous_dir:
                    target_dir = desired
                    move_reason = f"Relocate misplaced test file from `{cur_dir}` into `{desired}/`."
            elif role == "docs":
                desired = has_docs_dir or "docs"
                if not any(tok in cur_dir.lower() for tok in ("doc", "docs", "guide", "spec")) or is_ambiguous_dir:
                    if needs_relocation or cur_dir == ".":
                        target_dir = desired
                        move_reason = f"Consolidate non-root documentation from `{cur_dir}` into `{desired}/`."
            elif role == "assets":
                desired = has_assets_dir or ("frontend/assets" if has_backend_and_frontend and (has_frontend_dir == "frontend" or cur_dir.startswith("frontend")) else "assets")
                if not any(tok in cur_dir.lower() for tok in ("asset", "img", "image", "static", "public", "media", "icon")) or is_ambiguous_dir:
                    target_dir = desired
                    move_reason = f"Group static/media asset from `{cur_dir}` into `{desired}/`."
            elif role == "config":
                if cur_dir != "." and (needs_relocation or not any(tok in cur_dir.lower() for tok in ("config", "conf", "settings"))):
                    target_roles = {file_roles.get(t) for t in config_ref_targets.get(fp, set())}
                    if target_roles == {"frontend"} and (has_frontend_dir or has_backend_and_frontend):
                        target_dir = has_frontend_dir or "frontend"
                    elif target_roles.issubset({"backend_api", "database", "domain_logic"}) and target_roles and (has_backend_dir or has_backend_and_frontend):
                        target_dir = has_backend_dir or "backend"
                    else:
                        target_dir = "config"
                    move_reason = f"Place misplaced configuration file in `{target_dir}/` aligned with configured components."
                    risk = "medium"
            elif role == "frontend":
                desired = has_frontend_dir or ("frontend" if has_backend_and_frontend else "src/frontend")
                if (f["extension"].lower() in STYLE_EXTENSIONS or f["language"] == "css") and (
                    cur_dir == desired or cur_dir == "." or needs_relocation
                ):
                    if f["extension"].lower() in STYLE_EXTENSIONS and needs_relocation:
                        desired = f"{desired}/styles" if desired != "." else "styles"
                if (cur_dir != desired and not cur_dir.startswith(f"{desired}/") and needs_relocation) or is_ambiguous_dir:
                    target_dir = desired
                    move_reason = f"Co-locate frontend UI/style module with frontend components under `{desired}/`."
                    risk = "medium" if deps else "low"
            elif role == "database":
                base_be = has_backend_dir or ("backend" if has_backend_and_frontend else "src")
                desired = f"{base_be}/db" if base_be != "." else "db"
                if needs_relocation or is_ambiguous_dir or (not cur_dir.startswith(base_be) and has_backend_and_frontend):
                    target_dir = desired
                    move_reason = f"Group database models/schema cleanly under `{desired}/`."
                    risk = "medium" if deps else "low"
            elif role in ("backend_api", "domain_logic"):
                base_be = has_backend_dir or ("backend" if has_backend_and_frontend else "src")
                desired = base_be
                if role == "backend_api" and len([x for x, rv in file_roles.items() if rv == "backend_api"]) >= 2 and needs_relocation:
                    desired = f"{base_be}/routes"
                if (cur_dir != desired and not cur_dir.startswith(f"{base_be}/") and cur_dir != base_be and needs_relocation) or is_ambiguous_dir:
                    target_dir = desired
                    move_reason = f"Move scattered {role.replace('_', ' ')} file from `{cur_dir}` into `{desired}/`."
                    risk = "medium" if deps else "low"

            cand_path = fname if target_dir in ("", ".") else f"{target_dir.strip('/')}/{fname}"
            if cand_path == fp:
                reserved_destinations.add(fp)
                _record_prop(
                    FileMoveProposal(
                        move_id=mid,
                        source_path=fp,
                        proposed_path=fp,
                        action="keep",
                        reason=move_reason,
                        logical_component=role,
                        evidence=ev,
                        confidence=0.88,
                        dependencies_affected=deps,
                        risk="low",
                    )
                )
            else:
                # Ensure unique non-colliding proposal unless user resolves or keep distinct
                unique_dest = cand_path
                suffix_idx = 2
                while unique_dest in reserved_destinations or (unique_dest != fp and (root / unique_dest).exists() and unique_dest not in {x["rel_path"] for x in files}):
                    stem = PurePosixPath(fname).stem
                    suf = PurePosixPath(fname).suffix
                    alt_name = f"{stem}_{suffix_idx}{suf}"
                    unique_dest = alt_name if target_dir in ("", ".") else f"{target_dir.strip('/')}/{alt_name}"
                    suffix_idx += 1
                if unique_dest != cand_path:
                    move_reason += f" (Disambiguated target filename to `{unique_dest}` to prevent collision with `{cand_path}`.)"
                    risk = "medium"
                reserved_destinations.add(unique_dest)
                if any(re.search(r"docker|package\.json|pyproject", ref_c["source_file"], re.I) for ref_c in config_build_refs if ref_c.get("resolved_target") == fp):
                    risk = "high"
                _record_prop(
                    FileMoveProposal(
                        move_id=mid,
                        source_path=fp,
                        proposed_path=unique_dest,
                        action="move",
                        reason=move_reason,
                        logical_component=role,
                        evidence=ev,
                        confidence=0.86 if risk != "high" else 0.74,
                        dependencies_affected=deps,
                        risk=risk,
                    )
                )

        return sorted(proposals, key=lambda p: p.source_path)

    def _compute_reference_updates(
        self,
        *,
        src_path: str,
        dst_path: str,
        final_dest_map: dict[str, str],
        file_imports_in: dict[str, set[str]],
        file_imports_out: dict[str, list[dict[str, Any]]],
        file_refs_in: dict[str, set[str]],
        file_refs_out: dict[str, list[dict[str, Any]]],
        raw_asset_matches: dict[str, set[str]],
        file_by_path: dict[str, dict[str, Any]],
        config_build_refs: list[dict[str, Any]],
        doc_edges: list[dict[str, Any]],
        root: Path,
        py_updates_cache: dict[str, list[tuple[ReferenceUpdate, set[str]]]] | None = None,
    ) -> list[ReferenceUpdate]:
        updates: list[ReferenceUpdate] = []
        py_files = {fp for fp in file_by_path if fp.endswith(".py")}
        exact_py_map, suffix_py_map = _build_py_file_index(py_files)

        def collect_python_updates_from_cache(referencer_fp: str, expected_target_orig: str | None) -> None:
            if referencer_fp not in py_files:
                return
            if py_updates_cache is not None and referencer_fp in py_updates_cache:
                stmt_updates = py_updates_cache[referencer_fp]
            else:
                stmt_updates = _collect_python_statement_updates(
                    referencer_orig_fp=referencer_fp,
                    referencer_final_fp=final_dest_map.get(referencer_fp, referencer_fp),
                    final_dest_map=final_dest_map,
                    py_files=py_files,
                    exact_py_map=exact_py_map,
                    suffix_py_map=suffix_py_map,
                    root=root,
                    privacy=self.settings.privacy,
                )
                if py_updates_cache is not None:
                    py_updates_cache[referencer_fp] = stmt_updates
            for upd, touched in stmt_updates:
                if expected_target_orig is None or expected_target_orig in touched or referencer_fp == src_path:
                    updates.append(upd.model_copy())

        def collect_pair_updates(referencer_fp: str, target_orig_fp: str, referencer_final_fp: str, target_final_fp: str) -> None:
            ref_lang = file_by_path.get(referencer_fp, {}).get("language", "")
            if ref_lang == "python" and target_orig_fp.endswith(".py"):
                collect_python_updates_from_cache(referencer_fp, target_orig_fp)
                return

            try:
                content, _, _ = read_file_line_range(root, referencer_fp, 1, 100000, self.settings.privacy)
            except Exception:
                return
            lines = content.splitlines()
            if ref_lang in ("javascript", "typescript", "jsx", "tsx"):
                new_rel = _rel_ref_between(referencer_final_fp, target_final_fp)
                for idx, ln in enumerate(lines, start=1):
                    for m in re.finditer(r"""(?:from|import|require\()\s*['"]([^'"]+)['"]""", ln):
                        old_spec = m.group(1)
                        if _js_spec_matches_target(referencer_fp, old_spec, target_orig_fp):
                            new_spec = (
                                new_rel.rsplit(".", 1)[0]
                                if not PurePosixPath(old_spec).suffix and target_orig_fp.endswith((".js", ".ts", ".jsx", ".tsx"))
                                else new_rel
                            )
                            if old_spec != new_spec:
                                updates.append(
                                    ReferenceUpdate(
                                        source_file=referencer_fp,
                                        line_start=idx,
                                        edge_type="imports_file",
                                        old_ref=old_spec,
                                        new_ref=new_spec,
                                        update_kind="js_import",
                                        auto_applicable=True,
                                        snippet=ln.strip()[:160],
                                    )
                                )
            elif ref_lang in ("html", "css", "markdown"):
                new_rel = re.sub(r"^\./", "", _rel_ref_between(referencer_final_fp, target_final_fp))
                src_name = PurePosixPath(target_orig_fp).name
                ref_orig_dir = _norm_rel_dir(referencer_fp)
                kind = "html_asset" if ref_lang == "html" else ("css_import" if ref_lang == "css" else "markdown_link")
                for idx, ln in enumerate(lines, start=1):
                    if src_name in ln:
                        for qm in re.finditer(r"""(?:['"]([^'"]+)['"]|\]\(([^)#\s]+)\))""", ln):
                            raw_tok = qm.group(1) or qm.group(2) or ""
                            if not raw_tok or raw_tok.startswith(("http://", "https://", "data:", "mailto:")):
                                continue
                            # Split optional ?query and #fragment so relative anchors/cache-busters stay preserved
                            base_tok = raw_tok
                            suffix = ""
                            q_idx = base_tok.find("?")
                            h_idx = base_tok.find("#")
                            cut = min([i for i in (q_idx, h_idx) if i >= 0], default=-1)
                            if cut >= 0:
                                suffix = base_tok[cut:]
                                base_tok = base_tok[:cut]
                            if not base_tok or PurePosixPath(base_tok).name != src_name:
                                continue
                            joined = base_tok if ref_orig_dir == "." else f"{ref_orig_dir}/{base_tok}"
                            norm_tok = posixpath.normpath(joined.lstrip("/"))
                            root_clean = base_tok.lstrip("./")
                            path_matches = (norm_tok == target_orig_fp) or (root_clean == target_orig_fp) or ("/" not in base_tok.lstrip("./"))
                            if not path_matches:
                                continue
                            replacement_tok = f"{new_rel}{suffix}"
                            if raw_tok != replacement_tok:
                                updates.append(
                                    ReferenceUpdate(
                                        source_file=referencer_fp,
                                        line_start=idx,
                                        edge_type="references_file",
                                        old_ref=raw_tok,
                                        new_ref=replacement_tok,
                                        update_kind=kind,
                                        auto_applicable=True,
                                        snippet=ln.strip()[:160],
                                    )
                                )

        # Incoming referencers -> this moved file (also inspect cached AST Python referencers for namespace/sibling hits)
        referencers = set(file_imports_in.get(src_path, set()) | file_refs_in.get(src_path, set()))
        if py_updates_cache:
            for ref_fp, stmt_list in py_updates_cache.items():
                if any(src_path in touched for _, touched in stmt_list):
                    referencers.add(ref_fp)
        for ref_fp in sorted(referencers):
            collect_pair_updates(ref_fp, src_path, final_dest_map.get(ref_fp, ref_fp), dst_path)

        # Outgoing references from this moved file -> ALL targets (both stationary AND co-moving!)
        if file_by_path.get(src_path, {}).get("language") == "python":
            collect_python_updates_from_cache(src_path, None)
        out_targets = sorted(
            {o["target"] for o in file_imports_out.get(src_path, [])}
            | {o["target"] for o in file_refs_out.get(src_path, [])}
        )
        for tgt_fp in out_targets:
            tgt_final = final_dest_map.get(tgt_fp, tgt_fp)
            if file_by_path.get(src_path, {}).get("language") == "python" and tgt_fp.endswith(".py"):
                continue
            collect_pair_updates(src_path, tgt_fp, dst_path, tgt_final)

        for cr in config_build_refs:
            if cr.get("resolved_target") == src_path:
                new_rel = dst_path
                updates.append(
                    ReferenceUpdate(
                        source_file=cr["source_file"],
                        line_start=int(cr.get("line", 1)),
                        edge_type="config_path_ref",
                        old_ref=cr["raw_ref"],
                        new_ref=new_rel,
                        update_kind="manual_review",
                        auto_applicable=False,
                        status="planned",
                        snippet=f"{cr['kind']}: {cr['raw_ref']} -> {new_rel}",
                    )
                )

        # Deduplicate updates by (source_file, line_start, old_ref)
        seen_u: set[tuple[str, int, str]] = set()
        deduped: list[ReferenceUpdate] = []
        for u in updates:
            key = (u.source_file, u.line_start, u.old_ref)
            if key not in seen_u:
                seen_u.add(key)
                deduped.append(u)
        return deduped

    def _optional_llm_hints(
        self,
        workspace_id: str,
        root: Path,
        uncertain_paths: list[str],
        file_by_path: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Optional read-only LLM interpretation for ambiguous files (never mandatory)."""
        excerpts: list[str] = []
        for fp in uncertain_paths:
            f = file_by_path[fp]
            if f["status"] in ("excluded_secret", "excluded_ignored", "unsupported", "skipped_too_large"):
                continue
            try:
                txt, _, _ = read_file_line_range(root, fp, 1, 40, self.settings.privacy)
            except Exception:
                continue
            excerpts.append(f"FILE: {fp}\n{txt[:600]}")
        if not excerpts:
            return []
        try:
            resp = self.router.complete(
                workspace_id=workspace_id,
                task="qa_synthesis",
                system_prompt=(
                    "Classify ambiguous workspace file roles cautiously. "
                    "Return JSON list of {file_path, suggested_role, confidence, note}. "
                    "If unclear, keep suggested_role='uncertain'."
                ),
                user_prompt="\n\n".join(excerpts),
            )
            if resp and resp.text.strip():
                return [{"status": "inferred", "provider": resp.provider, "model": resp.model, "notes": resp.text.strip()[:1200]}]
        except Exception:
            return []
        return []
