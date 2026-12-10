"""Cross-file deterministic/inferred linker and logical module reconstructor."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import PurePosixPath
from typing import Any

import networkx as nx

from swi.models import EvidenceRef, ExtractedEdge, ExtractedSymbol, ExtractionResult

STOP_WORDS = {
    "src",
    "app",
    "lib",
    "utils",
    "util",
    "helpers",
    "common",
    "core",
    "index",
    "main",
    "init",
    "__init__",
    "py",
    "js",
    "ts",
    "tsx",
    "jsx",
    "md",
    "json",
    "test",
    "tests",
    "spec",
    "docs",
    "doc",
    "components",
    "routes",
    "models",
    "services",
    "api",
}


def _normalize_route_pattern(path: str) -> str:
    # Strip fragment, query string, and origin if present
    clean = path.split("#", 1)[0].split("?", 1)[0].strip()
    if "://" in clean:
        parts = clean.split("://", 1)[1]
        slash = parts.find("/")
        clean = parts[slash:] if slash != -1 else "/"
    # Normalize path parameters: <int:id>, <id>, ${id}, {id}, :id -> {}
    clean = re.sub(r"\$\{[^}]+\}", "{}", clean)
    clean = re.sub(r"<[^>]+>", "{}", clean)
    clean = re.sub(r"\{[^}]+\}", "{}", clean)
    clean = re.sub(r":([A-Za-z_][A-Za-z0-9_]*)", "{}", clean)
    return "/" + clean.strip("/")


def _extract_request_url(edge: ExtractedEdge) -> str:
    resolved = edge.metadata.get("resolved_url")
    if isinstance(resolved, str) and resolved.strip():
        return resolved.strip()
    raw = edge.target_id.split("::", 1)[-1].strip()
    m = re.match(r"^(?:GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS|WS|SEND)\s+(.+)$", raw)
    if m:
        return m.group(1).strip()
    return raw


def _join_url_paths(prefix: str, sub: str) -> str:
    if not prefix:
        return sub
    if not sub:
        return prefix
    if "://" in sub or sub.startswith("http"):
        return sub
    if "{}" in prefix:
        idx = prefix.find("{}")
        before = prefix[:idx]
        after = prefix[idx + 2 :]
        if before.endswith("/") and sub.startswith("/"):
            mid = sub.lstrip("/")
        elif before and not before.endswith("/") and not sub.startswith("/") and not before.endswith(":"):
            mid = "/" + sub
        else:
            mid = sub
        return f"{before}{mid}{after}"
    return f"{prefix.rstrip('/')}/{sub.lstrip('/')}"


def _substitute_constants_in_url(raw_url: str, constants: dict[str, str]) -> tuple[str, bool]:
    """Resolve remaining `${IDENT}` placeholders or exact constant names using cross-file constants."""
    if not raw_url or not constants:
        return raw_url, False
    updated = raw_url
    changed = False

    def _repl(match: re.Match[str]) -> str:
        nonlocal changed
        key = match.group(1).strip()
        if key in constants:
            changed = True
            return constants[key]
        return match.group(0)

    if "${" in updated:
        updated = re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_.]*)\}", _repl, updated)
    if updated in constants:
        updated = constants[updated]
        changed = True
    return updated, changed


class CrossFileLinker:
    """Resolves raw per-file imports, calls, API paths, ORM tables, tests, and docs."""

    def link(self, extractions: list[ExtractionResult]) -> list[ExtractedEdge]:
        extra_edges: list[ExtractedEdge] = []
        file_paths = {ext.file_path for ext in extractions}

        # Build file lookup indexes
        sorted_paths = sorted(file_paths)
        py_files: set[str] = {fp for fp in sorted_paths if fp.endswith(".py")}
        by_stem: dict[str, list[str]] = {}
        exact_py_module_map: dict[str, str] = {}
        suffix_py_module_map: dict[str, str] = {}
        py_module_map: dict[str, str] = {}
        no_ext_map: dict[str, str] = {}

        for fp in sorted_paths:
            p = PurePosixPath(fp)
            no_ext = fp[: -len(p.suffix)] if p.suffix else fp
            no_ext_map[no_ext] = fp
            by_stem.setdefault(p.name, []).append(fp)
            by_stem.setdefault(p.stem, []).append(fp)
            if fp.endswith(".py"):
                dotted = no_ext.replace("/", ".")
                if dotted.endswith(".__init__"):
                    dotted = dotted[: -len(".__init__")]
                exact_py_module_map[dotted] = fp
                py_module_map[dotted] = fp

        # Populate suffix slices in a second pass so exact workspace paths always take precedence
        for fp in sorted_paths:
            if fp.endswith(".py"):
                no_ext = fp[: -len(".py")]
                dotted = no_ext.replace("/", ".")
                if dotted.endswith(".__init__"):
                    dotted = dotted[: -len(".__init__")]
                parts = dotted.split(".")
                for i in range(1, len(parts)):
                    sub = ".".join(parts[i:])
                    suffix_py_module_map.setdefault(sub, fp)
                    py_module_map.setdefault(sub, fp)

        # Symbol indexes
        all_symbols: list[ExtractedSymbol] = [s for ext in extractions for s in ext.symbols]
        symbols_by_name: dict[str, list[ExtractedSymbol]] = {}
        symbols_by_qname: dict[str, list[ExtractedSymbol]] = {}
        db_models_by_name: dict[str, ExtractedSymbol] = {}
        sql_tables_by_name: dict[str, ExtractedSymbol] = {}
        api_routes: list[ExtractedSymbol] = []

        for sym in all_symbols:
            symbols_by_name.setdefault(sym.name, []).append(sym)
            symbols_by_qname.setdefault(sym.qualified_name, []).append(sym)
            if sym.kind == "db_model":
                db_models_by_name[sym.name] = sym
            elif sym.kind == "sql_table":
                sql_tables_by_name[sym.name.lower()] = sym
            elif sym.kind == "api_route":
                api_routes.append(sym)

        # Track resolved imports per file: source_file -> set(target_files)
        imported_files_by_file: dict[str, set[str]] = {}

        def _resolve_py_mod_path(mod_path: str) -> str | None:
            clean_path = mod_path.strip("/")
            if not clean_path:
                return None
            for cand in (f"{clean_path}.py", f"{clean_path}/__init__.py"):
                if cand in py_files:
                    return cand
            return None

        def resolve_import_targets(
            src_file: str,
            raw_target: str,
            level: int = 0,
            names: list[str] | None = None,
        ) -> list[tuple[str, str, list[str], bool]]:
            """Resolve import/reference to [(target_file, status, bound_names, is_submodule_alias), ...]."""
            src_dir = PurePosixPath(src_file).parent
            clean = raw_target.strip()
            name_list = [str(n).strip() for n in (names or []) if str(n).strip()]

            # 1) Python relative imports (`from . import sibling`, `from .sub import a`, `from ..ns import b`)
            if level > 0 and src_file.endswith(".py"):
                parent_parts = [] if str(src_dir) in ("", ".") else list(src_dir.parts)
                ascend = level - 1
                if ascend > len(parent_parts):
                    return []
                base_parts = parent_parts[: len(parent_parts) - ascend]
                mod_clean = clean.lstrip(".")
                target_parts = base_parts + ([p for p in mod_clean.split(".") if p] if mod_clean else [])
                joined_base = "/".join(target_parts)
                direct = _resolve_py_mod_path(joined_base) if joined_base else None

                resolved_entries: list[tuple[str, str, list[str], bool]] = []
                unmatched_names: list[str] = []
                if name_list:
                    for item_name in name_list:
                        if item_name == "*":
                            unmatched_names.append(item_name)
                            continue
                        sub_path = f"{joined_base}/{item_name}" if joined_base else item_name
                        sub_fp = _resolve_py_mod_path(sub_path)
                        if sub_fp and sub_fp != src_file:
                            resolved_entries.append((sub_fp, "verified", [item_name], True))
                        else:
                            unmatched_names.append(item_name)
                    if direct and direct != src_file and (unmatched_names or direct.endswith("/__init__.py")):
                        resolved_entries.append((direct, "verified", unmatched_names, False))
                elif direct and direct != src_file:
                    resolved_entries.append((direct, "verified", [], False))
                return resolved_entries

            if not clean:
                return []

            # 2) Explicit relative / slash path (JS/TS/MD/HTML/CSS)
            if clean.startswith(("./", "../")) or "/" in clean:
                base_dir = src_dir
                rel_clean = clean
                if clean.startswith(".") and level > 0:
                    for _ in range(level - 1):
                        base_dir = base_dir.parent
                    rel_clean = clean.lstrip(".")
                candidate = base_dir / rel_clean.replace(".", "/") if level > 0 else base_dir / rel_clean
                parts: list[str] = []
                for part in candidate.parts:
                    if part in ("", "."):
                        continue
                    if part == "..":
                        if parts:
                            parts.pop()
                    else:
                        parts.append(part)
                norm = "/".join(parts)
                if norm in file_paths:
                    return [(norm, "verified", name_list, False)]
                if norm in no_ext_map:
                    return [(no_ext_map[norm], "verified", name_list, False)]
                for idx_suffix in ("/index.ts", "/index.tsx", "/index.js", "/index.jsx", "/__init__.py"):
                    if (norm + idx_suffix) in file_paths:
                        return [(norm + idx_suffix, "verified", name_list, False)]

            # 3) Dotted Python module & PEP 420 namespace package resolution (`from pkg import mod1, mod2`)
            if src_file.endswith(".py") and level == 0:
                base_str = "" if str(src_dir) in ("", ".") else src_dir.as_posix()
                mod_rel = clean.replace(".", "/")
                sib_base = f"{base_str}/{mod_rel}".strip("/")
                sib_direct = _resolve_py_mod_path(sib_base)
                exact_direct = exact_py_module_map.get(clean)
                suffix_direct = suffix_py_module_map.get(clean)
                direct_fp = sib_direct or exact_direct or suffix_direct

                resolved_entries = []
                unmatched_names = []
                if name_list:
                    for item_name in name_list:
                        if item_name == "*":
                            unmatched_names.append(item_name)
                            continue
                        sib_sub = _resolve_py_mod_path(f"{sib_base}/{item_name}")
                        sub_dotted = f"{clean}.{item_name}"
                        exact_sub = exact_py_module_map.get(sub_dotted)
                        suffix_sub = suffix_py_module_map.get(sub_dotted)
                        sub_fp = sib_sub or exact_sub or suffix_sub
                        if sub_fp and sub_fp != src_file:
                            resolved_entries.append((sub_fp, "verified", [item_name], True))
                        else:
                            unmatched_names.append(item_name)
                    if direct_fp and direct_fp != src_file and (unmatched_names or direct_fp.endswith("/__init__.py")):
                        resolved_entries.append((direct_fp, "verified", unmatched_names, False))
                    if resolved_entries:
                        return resolved_entries

                if direct_fp and direct_fp != src_file:
                    return [(direct_fp, "verified", name_list, False)]

            # 4) C/C++ header or unambiguous stem fallback
            basename = clean.split("/")[-1]
            cands = by_stem.get(basename) or by_stem.get(clean)
            if cands and len(cands) == 1:
                return [(cands[0], "inferred", name_list, False)]

            return []

        def resolve_import_target(src_file: str, raw_target: str, level: int = 0) -> tuple[str | None, str]:
            hits = resolve_import_targets(src_file, raw_target, level=level)
            if hits:
                return hits[0][0], hits[0][1]
            return None, "inferred"

        imported_symbol_sources: dict[str, dict[str, tuple[str, str]]] = {}

        # 1) Resolve file-level import / reference edges
        for ext in extractions:
            src_file = ext.file_path
            for edge in ext.edges:
                if edge.edge_type in ("imports", "references_file"):
                    raw = edge.target_id.split("::", 1)[-1]
                    level = int(edge.metadata.get("level", 0) or 0)
                    names = edge.metadata.get("names", []) or []
                    hits = resolve_import_targets(src_file, raw, level=level, names=names)
                    seen_hit_targets: set[str] = set()
                    for resolved, status, bound_names, is_submod in hits:
                        if not resolved or resolved == src_file or resolved in seen_hit_targets:
                            continue
                        seen_hit_targets.add(resolved)
                        imported_files_by_file.setdefault(src_file, set()).add(resolved)
                        sym_map = imported_symbol_sources.setdefault(src_file, {})
                        if is_submod:
                            for n in bound_names:
                                sym_map[n] = (resolved, "*")
                        elif bound_names:
                            for n in bound_names:
                                sym_map[n] = (resolved, n)
                        else:
                            alias_key = raw.lstrip(".").split(".")[-1]
                            if alias_key:
                                sym_map[alias_key] = (resolved, "*")
                        edge_meta = dict(edge.metadata or {})
                        if is_submod:
                            edge_meta["resolved_submodule"] = bound_names[0] if bound_names else ""
                        extra_edges.append(
                            ExtractedEdge(
                                source_id=f"file::{src_file}",
                                target_id=f"file::{resolved}",
                                edge_type="imports_file" if edge.edge_type == "imports" else "references_file_resolved",
                                status=status,
                                confidence=1.0 if status == "verified" else 0.75,
                                evidence=edge.evidence,
                                metadata=edge_meta,
                            )
                        )

        # 2) Resolve function/method calls, Express handler refs, and test links
        symbol_by_id = {s.symbol_id: s for s in all_symbols}
        symbols_by_file: dict[str, list[ExtractedSymbol]] = {}
        for s in all_symbols:
            symbols_by_file.setdefault(s.file_path, []).append(s)

        resolved_calls_symbol: list[ExtractedEdge] = []
        call_adj: dict[str, set[str]] = {}
        route_to_handler: dict[str, str] = {}
        for ext in extractions:
            for edge in ext.edges:
                if edge.edge_type == "routes_to" and edge.target_id in symbol_by_id:
                    route_to_handler[edge.source_id] = edge.target_id

        for ext in extractions:
            src_file = ext.file_path
            allowed_files = {src_file} | imported_files_by_file.get(src_file, set())
            for edge in ext.edges:
                if edge.edge_type not in ("calls", "routes_to_ref"):
                    continue
                raw_call = edge.target_id.split("::", 1)[-1]
                short_name = raw_call.split(".")[-1]
                if len(short_name) < 2:
                    continue
                cands = symbols_by_qname.get(raw_call) or symbols_by_name.get(short_name) or []
                cands = [
                    c
                    for c in cands
                    if c.symbol_id != edge.source_id
                    and c.kind in ("function", "method", "react_component", "class", "db_model")
                ]
                if not cands:
                    continue

                in_scope = [c for c in cands if c.file_path in allowed_files]
                target: ExtractedSymbol | None = None
                status = "inferred"
                conf = 0.7
                if len(in_scope) == 1:
                    target = in_scope[0]
                    status = "verified"
                    conf = 0.95
                elif len(cands) == 1:
                    target = cands[0]
                    status = "inferred"
                    conf = 0.75

                if target is None:
                    continue

                if edge.edge_type == "routes_to_ref":
                    route_to_handler[edge.source_id] = target.symbol_id
                    extra_edges.append(
                        ExtractedEdge(
                            source_id=edge.source_id,
                            target_id=target.symbol_id,
                            edge_type="routes_to",
                            status=status,
                            confidence=conf,
                            evidence=edge.evidence,
                        )
                    )
                    continue

                call_meta = dict(edge.metadata or {})
                call_meta["raw_call"] = raw_call
                csym_edge = ExtractedEdge(
                    source_id=edge.source_id,
                    target_id=target.symbol_id,
                    edge_type="calls_symbol",
                    status=status,
                    confidence=conf,
                    evidence=edge.evidence,
                    metadata=call_meta,
                )
                extra_edges.append(csym_edge)
                resolved_calls_symbol.append(csym_edge)
                call_adj.setdefault(edge.source_id, set()).add(target.symbol_id)

                src_sym = symbol_by_id.get(edge.source_id)
                if src_sym and src_sym.kind == "test_case" and target.kind != "test_case":
                    extra_edges.append(
                        ExtractedEdge(
                            source_id=src_sym.symbol_id,
                            target_id=target.symbol_id,
                            edge_type="tests",
                            status="inferred" if status == "inferred" else "verified",
                            confidence=conf,
                            evidence=edge.evidence,
                        )
                    )

        # 2b) Apply Flask Blueprint / FastAPI APIRouter mount prefixes onto registered routes
        routes_by_file: dict[str, list[ExtractedSymbol]] = {}
        for r in api_routes:
            routes_by_file.setdefault(r.file_path, []).append(r)

        for ext in extractions:
            for reg in ext.metadata.get("router_registrations", []):
                router_ref = str(reg.get("router") or "").strip()
                mount_prefix = str(reg.get("prefix") or "").strip()
                reg_kind = str(reg.get("kind") or "")
                if not router_ref:
                    continue
                src_imp_map = imported_symbol_sources.get(ext.file_path, {})
                matched_routes_reg: list[ExtractedSymbol] = []
                if "." in router_ref:
                    mod_alias, attr_name = router_ref.split(".", 1)
                    if mod_alias in src_imp_map:
                        tgt_fp = src_imp_map[mod_alias][0]
                        matched_routes_reg = [
                            r for r in routes_by_file.get(tgt_fp, []) if r.metadata.get("router") == attr_name
                        ]
                elif router_ref in src_imp_map:
                    tgt_fp, orig_name = src_imp_map[router_ref]
                    matched_routes_reg = [
                        r
                        for r in routes_by_file.get(tgt_fp, [])
                        if orig_name == "*" or r.metadata.get("router") == orig_name
                    ]
                    if not matched_routes_reg:
                        non_app = [r for r in routes_by_file.get(tgt_fp, []) if r.metadata.get("router") != "app"]
                        if len({r.metadata.get("router") for r in non_app}) == 1:
                            matched_routes_reg = non_app
                else:
                    matched_routes_reg = [
                        r for r in routes_by_file.get(ext.file_path, []) if r.metadata.get("router") == router_ref
                    ]

                for rsym in matched_routes_reg:
                    base_path = rsym.metadata.get("raw_path") or rsym.metadata.get("path") or "/"
                    own_prefix = rsym.metadata.get("router_prefix") or ""
                    if mount_prefix:
                        if reg_kind == "flask_blueprint" and own_prefix and base_path.startswith(own_prefix):
                            sub_path = base_path[len(own_prefix) :] or "/"
                        else:
                            sub_path = base_path
                        effective = _join_url_paths(mount_prefix, sub_path)
                    else:
                        effective = base_path
                    if not effective.startswith("/"):
                        effective = "/" + effective
                    rsym.metadata.setdefault("raw_path", base_path)
                    rsym.metadata["effective_path"] = effective
                    rsym.metadata["path"] = effective
                    rsym.metadata["mounted_by"] = ext.file_path
                    rsym.metadata["mount_prefix"] = mount_prefix
                    extra_edges.append(
                        ExtractedEdge(
                            source_id=f"file::{ext.file_path}",
                            target_id=rsym.symbol_id,
                            edge_type="mounts_router",
                            status="verified",
                            confidence=0.95,
                            evidence=EvidenceRef(
                                file_path=ext.file_path,
                                line_start=int(reg.get("line", 1)),
                                line_end=int(reg.get("line", 1)),
                                snippet=f"{router_ref} mounted at {effective}",
                            ),
                            metadata={"prefix": mount_prefix, "effective_path": effective, "kind": reg_kind},
                        )
                    )

        # 3) Resolve cross-file JS constants, multi-hop HTTP helper wrappers, and backend routes
        constants_by_file: dict[str, dict[str, str]] = {
            ext.file_path: dict(ext.metadata.get("constants", {})) for ext in extractions if ext.metadata.get("constants")
        }
        scoped_constants_by_file: dict[str, dict[str, str]] = {}
        for ext in extractions:
            merged_consts = dict(constants_by_file.get(ext.file_path, {}))
            for imp_fp in imported_files_by_file.get(ext.file_path, set()):
                merged_consts.update(constants_by_file.get(imp_fp, {}))
            if merged_consts:
                scoped_constants_by_file[ext.file_path] = merged_consts

        direct_fe_edges: list[ExtractedEdge] = []
        for ext in extractions:
            src_consts = scoped_constants_by_file.get(ext.file_path, {})
            for edge in ext.edges:
                if edge.edge_type != "frontend_calls_api":
                    continue
                raw_expr = str(edge.metadata.get("raw_url") or "")
                if raw_expr and "${" in raw_expr and src_consts:
                    substituted, changed = _substitute_constants_in_url(raw_expr, src_consts)
                    if changed and "${" not in substituted:
                        edge.metadata["resolved_url"] = substituted
                        edge.metadata["is_dynamic_url"] = False
                bp_expr = str(edge.metadata.get("base_prefix_expr") or "")
                if bp_expr and bp_expr in src_consts:
                    cur_res = str(edge.metadata.get("resolved_url") or "")
                    if cur_res and not cur_res.startswith(("http://", "https://")):
                        edge.metadata["resolved_url"] = _join_url_paths(src_consts[bp_expr], cur_res)
                direct_fe_edges.append(edge)

        # Multi-hop wrapper propagation (up to 3 hops across `calls_symbol`)
        wrappers: dict[str, list[dict[str, Any]]] = {}
        for sym in all_symbols:
            hints = sym.metadata.get("http_wrapper") or []
            if hints:
                w_consts = scoped_constants_by_file.get(sym.file_path, {})
                resolved_hints: list[dict[str, Any]] = []
                for h in hints:
                    bp = h.get("base_prefix", "")
                    bp_expr = h.get("base_prefix_expr", "")
                    if not bp and bp_expr and bp_expr in w_consts:
                        bp = w_consts[bp_expr]
                    resolved_hints.append(
                        {
                            "transport": h.get("transport", "fetch"),
                            "url_param": h.get("url_param"),
                            "base_prefix": bp,
                            "method": h.get("method"),
                            "chain": [sym.qualified_name],
                        }
                    )
                wrappers[sym.symbol_id] = resolved_hints

        synthesized_fe_edges: list[ExtractedEdge] = []
        seen_synth_keys: set[tuple[str, str, str]] = set()
        for _hop in range(3):
            new_wrappers: dict[str, list[dict[str, Any]]] = {}
            for cedge in resolved_calls_symbol:
                if cedge.target_id not in wrappers:
                    continue
                src_sym = symbol_by_id.get(cedge.source_id)
                call_args = cedge.metadata.get("call_args") or []
                if not call_args:
                    continue
                src_consts = scoped_constants_by_file.get(cedge.evidence.file_path, {})
                opt_props = next((a["options"] for a in call_args if isinstance(a, dict) and "options" in a), {})

                for w in wrappers[cedge.target_id]:
                    url_arg = call_args[0] if isinstance(call_args[0], dict) else None
                    if url_arg is None or "options" in url_arg:
                        url_arg = next((a for a in call_args if isinstance(a, dict) and ("value" in a or "param" in a)), None)
                    if url_arg is None:
                        continue

                    passed_val = url_arg.get("value")
                    raw_arg = str(url_arg.get("raw") or "")
                    passed_param = url_arg.get("param")
                    is_dyn = bool(url_arg.get("dynamic", False))
                    if raw_arg and src_consts:
                        sub_val, sub_changed = _substitute_constants_in_url(raw_arg.strip("\"'`"), src_consts)
                        if sub_changed and "${" not in sub_val:
                            passed_val = sub_val
                            is_dyn = False

                    req_method = str(opt_props.get("method") or w.get("method") or "GET").upper()
                    method_explicit = bool(opt_props.get("method_explicit") or w.get("method"))
                    req_fields = opt_props.get("request_fields", [])

                    if passed_val:
                        full_url = _join_url_paths(w.get("base_prefix", ""), str(passed_val))
                        synth_key = (cedge.source_id, req_method if method_explicit else "*", full_url)
                        if synth_key not in seen_synth_keys:
                            seen_synth_keys.add(synth_key)
                            via_chain = " -> ".join(w["chain"])
                            norm_target = f"{req_method} {full_url}" if method_explicit else full_url
                            synth_edge = ExtractedEdge(
                                source_id=cedge.source_id,
                                target_id=f"api_url::{norm_target}",
                                edge_type="frontend_calls_api",
                                status="inferred",
                                confidence=0.86,
                                evidence=cedge.evidence,
                                metadata={
                                    "transport": w["transport"],
                                    "method": req_method,
                                    "method_explicit": method_explicit,
                                    "raw_url": raw_arg or full_url,
                                    "resolved_url": full_url,
                                    "is_dynamic_url": is_dyn,
                                    "via_helper": via_chain,
                                    "wrapper_chain": list(w["chain"]),
                                    "request_fields": req_fields,
                                    "response_fields": (src_sym.metadata.get("response_fields", []) if src_sym else []),
                                    "caller_symbol": src_sym.qualified_name if src_sym else cedge.source_id,
                                },
                            )
                            synthesized_fe_edges.append(synth_edge)
                    elif passed_param and src_sym:
                        new_wrappers.setdefault(cedge.source_id, []).append(
                            {
                                "transport": w["transport"],
                                "url_param": passed_param,
                                "base_prefix": w.get("base_prefix", ""),
                                "method": req_method if method_explicit else w.get("method"),
                                "chain": [src_sym.qualified_name, *w["chain"]],
                            }
                        )
            if not new_wrappers:
                break
            for k, v in new_wrappers.items():
                wrappers.setdefault(k, []).extend(v)

        extra_edges.extend(synthesized_fe_edges)

        # Link frontend API calls -> backend API routes with path normalization & HTTP method verification
        routes_by_norm: dict[str, list[ExtractedSymbol]] = {}
        for r in api_routes:
            rpath = r.metadata.get("effective_path") or r.metadata.get("path") or r.name.split(" ", 1)[-1]
            routes_by_norm.setdefault(_normalize_route_pattern(rpath), []).append(r)

        # Collect transitive backend response_keys for each route handler
        def collect_backend_response_keys(route_id: str) -> set[str]:
            handler_id = route_to_handler.get(route_id)
            rsym_obj = symbol_by_id.get(route_id)
            keys: set[str] = set((rsym_obj.metadata.get("response_keys", []) if rsym_obj else []))
            if not handler_id:
                return keys
            visited: set[str] = set()
            frontier: list[tuple[str, int]] = [(handler_id, 0)]
            while frontier:
                cur, depth = frontier.pop(0)
                if cur in visited or depth > 3:
                    continue
                visited.add(cur)
                csym = symbol_by_id.get(cur)
                if csym:
                    keys.update(csym.metadata.get("response_keys", []))
                for nxt in call_adj.get(cur, set()):
                    if nxt not in visited:
                        frontier.append((nxt, depth + 1))
            return keys

        seen_route_links: set[tuple[str, str]] = set()
        seen_resp_links: set[tuple[str, str]] = set()
        for fe_edge in direct_fe_edges + synthesized_fe_edges:
            raw_url = _extract_request_url(fe_edge)
            norm_url = _normalize_route_pattern(raw_url)
            matched_routes: list[ExtractedSymbol] = list(routes_by_norm.get(norm_url, []))
            match_kind = "exact_path" if matched_routes else ""

            if not matched_routes and norm_url.startswith("/{}/"):
                sub_norm = "/" + norm_url[len("/{}/") :]
                if sub_norm in routes_by_norm:
                    matched_routes = list(routes_by_norm[sub_norm])
                    match_kind = "dynamic_base_prefix"

            if not matched_routes and norm_url != "/":
                fe_segs = [s for s in norm_url.strip("/").split("/") if s]
                for rnorm, rsyms in routes_by_norm.items():
                    if "{}" not in rnorm:
                        continue
                    r_segs = [s for s in rnorm.strip("/").split("/") if s]
                    if len(fe_segs) == len(r_segs) and all(
                        fs == rs or rs == "{}" or fs == "{}" for fs, rs in zip(fe_segs, r_segs)
                    ):
                        matched_routes.extend(rsyms)
                if matched_routes:
                    match_kind = "parameterized_path"

            if not matched_routes and norm_url != "/":
                for rnorm, rsyms in routes_by_norm.items():
                    if rnorm != "/" and (norm_url.endswith(rnorm) or rnorm.endswith(norm_url)):
                        matched_routes.extend(rsyms)
                if matched_routes:
                    match_kind = "suffix_match"

            if not matched_routes:
                continue

            req_method = str(fe_edge.metadata.get("method") or "GET").upper()
            method_explicit = bool(fe_edge.metadata.get("method_explicit", False))
            transport = str(fe_edge.metadata.get("transport") or "http")
            via_helper = fe_edge.metadata.get("via_helper")

            def _route_accepts_method(rs: ExtractedSymbol) -> bool:
                if transport == "websocket":
                    return True
                rmethods = [str(m).upper() for m in rs.metadata.get("methods", ["GET"])]
                return req_method in rmethods or "ANY" in rmethods

            method_matching = [r for r in matched_routes if _route_accepts_method(r)]
            candidates_to_link = method_matching if method_matching else matched_routes

            fe_resp_fields: set[str] = set(fe_edge.metadata.get("response_fields", []))
            fe_src_sym = symbol_by_id.get(fe_edge.source_id)
            if fe_src_sym:
                fe_resp_fields.update(fe_src_sym.metadata.get("response_fields", []))
            best_consumer_id = fe_edge.source_id
            best_consumer_fields: set[str] = set()
            for callee_id in call_adj.get(fe_edge.source_id, set()):
                callee_sym = symbol_by_id.get(callee_id)
                if callee_sym:
                    cfields = set(callee_sym.metadata.get("response_fields", []))
                    if cfields:
                        fe_resp_fields.update(cfields)
                        if len(cfields) > len(best_consumer_fields):
                            best_consumer_fields = cfields
                            best_consumer_id = callee_id

            for rsym in candidates_to_link:
                link_key = (fe_edge.source_id, rsym.symbol_id)
                if link_key in seen_route_links:
                    continue
                seen_route_links.add(link_key)

                m_match = _route_accepts_method(rsym)
                is_verified = (
                    match_kind == "exact_path"
                    and method_explicit
                    and m_match
                    and not via_helper
                    and not fe_edge.metadata.get("is_dynamic_url")
                    and len(candidates_to_link) == 1
                )
                link_status = "verified" if is_verified else "inferred"
                if is_verified:
                    link_conf = 0.96
                elif match_kind == "exact_path" and method_explicit and m_match:
                    link_conf = 0.88
                elif match_kind in ("exact_path", "suffix_match") and m_match:
                    link_conf = 0.84
                elif not m_match and method_explicit:
                    link_conf = 0.58
                else:
                    link_conf = 0.78

                eff_path = rsym.metadata.get("effective_path") or rsym.metadata.get("path") or ""
                extra_edges.append(
                    ExtractedEdge(
                        source_id=fe_edge.source_id,
                        target_id=rsym.symbol_id,
                        edge_type="frontend_calls_api_route",
                        status=link_status,
                        confidence=link_conf,
                        evidence=fe_edge.evidence,
                        metadata={
                            "url": raw_url,
                            "matched_route": rsym.name,
                            "effective_path": eff_path,
                            "transport": transport,
                            "request_method": req_method,
                            "method_explicit": method_explicit,
                            "method_match": m_match,
                            "match_kind": match_kind,
                            "via_helper": via_helper,
                            "request_fields": fe_edge.metadata.get("request_fields", []),
                            "response_fields": sorted(fe_resp_fields),
                        },
                    )
                )

                be_keys = collect_backend_response_keys(rsym.symbol_id)
                shared = sorted(be_keys & fe_resp_fields)
                if shared:
                    consumer_target = best_consumer_id if (best_consumer_fields & set(shared)) else fe_edge.source_id
                    resp_key = (rsym.symbol_id, consumer_target)
                    if resp_key not in seen_resp_links:
                        seen_resp_links.add(resp_key)
                        resp_status = "verified" if (link_status == "verified" and len(shared) >= 2) else "inferred"
                        extra_edges.append(
                            ExtractedEdge(
                                source_id=rsym.symbol_id,
                                target_id=consumer_target,
                                edge_type="consumes_api_response",
                                status=resp_status,
                                confidence=0.92 if resp_status == "verified" else 0.78,
                                evidence=fe_edge.evidence,
                                metadata={
                                    "shared_fields": shared,
                                    "backend_keys": sorted(be_keys),
                                    "frontend_fields": sorted(fe_resp_fields),
                                    "via_route": rsym.name,
                                    "frontend_caller": fe_edge.source_id,
                                },
                            )
                        )

        # 4) Link model_ref -> db_model -> sql_table
        for ext in extractions:
            for edge in ext.edges:
                if edge.edge_type == "interacts_with_model":
                    mname = edge.target_id.split("::", 1)[-1]
                    db_sym = db_models_by_name.get(mname)
                    if db_sym:
                        extra_edges.append(
                            ExtractedEdge(
                                source_id=edge.source_id,
                                target_id=db_sym.symbol_id,
                                edge_type="uses_model",
                                status="verified",
                                confidence=0.95,
                                evidence=edge.evidence,
                            )
                        )
                        tbl = (db_sym.metadata.get("tablename") or db_sym.name).lower()
                        extra_edges.append(
                            ExtractedEdge(
                                source_id=edge.source_id,
                                target_id=f"sql_table::{tbl}",
                                edge_type="interacts_with_table",
                                status="verified",
                                confidence=0.9,
                                evidence=edge.evidence,
                            )
                        )
                elif edge.edge_type == "interacts_with_table":
                    tbl_key = edge.target_id.split("::", 1)[-1].lower()
                    if tbl_key in sql_tables_by_name:
                        tsym = sql_tables_by_name[tbl_key]
                        extra_edges.append(
                            ExtractedEdge(
                                source_id=edge.source_id,
                                target_id=tsym.symbol_id,
                                edge_type="accesses_sql_table_symbol",
                                status="verified",
                                confidence=0.95,
                                evidence=edge.evidence,
                            )
                        )

        # 5) Link documentation chunks mentioning non-trivial file paths or symbol names
        significant_symbols = [
            s
            for s in all_symbols
            if s.kind in ("function", "class", "react_component", "api_route", "db_model", "sql_table")
            and len(s.name) >= 5
        ]
        for ext in extractions:
            if ext.language not in ("markdown", "text", "html", "pdf", "docx"):
                continue
            for ch in ext.chunks:
                txt = ch.content
                txt_lower = txt.lower()
                ev = EvidenceRef(
                    file_path=ext.file_path,
                    line_start=ch.line_start,
                    line_end=ch.line_end,
                    page=ch.page,
                    section=ch.section,
                    snippet=txt[:200],
                )
                for fp in file_paths:
                    if fp != ext.file_path and (fp in txt or PurePosixPath(fp).name in txt):
                        if len(PurePosixPath(fp).name) >= 6:
                            extra_edges.append(
                                ExtractedEdge(
                                    source_id=f"file::{ext.file_path}",
                                    target_id=f"file::{fp}",
                                    edge_type="documents",
                                    status="inferred",
                                    confidence=0.82,
                                    evidence=ev,
                                )
                            )
                for sym in significant_symbols:
                    target_token = sym.name
                    if target_token in txt or (sym.kind == "api_route" and sym.metadata.get("path", "") in txt_lower):
                        extra_edges.append(
                            ExtractedEdge(
                                source_id=f"file::{ext.file_path}",
                                target_id=sym.symbol_id,
                                edge_type="documents",
                                status="inferred",
                                confidence=0.78,
                                evidence=ev,
                            )
                        )

        return extra_edges


def reconstruct_logical_modules(
    extractions: list[ExtractionResult],
    extra_edges: list[ExtractedEdge],
) -> list[dict[str, Any]]:
    """Reconstruct logical modules from dependency & behavioral evidence (ignoring physical folders)."""
    if not extractions:
        return []

    ext_by_file = {e.file_path: e for e in extractions}
    sym_to_file: dict[str, str] = {}
    for ext in extractions:
        for sym in ext.symbols:
            sym_to_file[sym.symbol_id] = ext.file_path

    g = nx.Graph()
    for fp in ext_by_file:
        g.add_node(fp)

    def node_to_file(node_id: str) -> str | None:
        if node_id.startswith("file::"):
            fp = node_id.split("::", 1)[1]
            return fp if fp in ext_by_file else None
        return sym_to_file.get(node_id)

    all_edges = [e for ext in extractions for e in ext.edges] + list(extra_edges)
    directed_file_deps: dict[str, set[str]] = {fp: set() for fp in ext_by_file}

    for edge in all_edges:
        sf = node_to_file(edge.source_id)
        tf = node_to_file(edge.target_id)
        if sf and tf and sf != tf:
            weight = 3.0 if edge.edge_type in ("imports_file", "calls_symbol", "frontend_calls_api_route") else 1.5
            if g.has_edge(sf, tf):
                g[sf][tf]["weight"] += weight
            else:
                g.add_edge(sf, tf, weight=weight)
            directed_file_deps[sf].add(tf)

    # Also bridge files sharing the same sql_table
    table_users: dict[str, list[str]] = {}
    for edge in all_edges:
        if edge.edge_type in ("interacts_with_table", "foreign_key") and edge.target_id.startswith("sql_table::"):
            sf = node_to_file(edge.source_id)
            if sf:
                table_users.setdefault(edge.target_id, []).append(sf)
    for users in table_users.values():
        uniq = sorted(set(users))
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                u, v = uniq[i], uniq[j]
                if g.has_edge(u, v):
                    g[u][v]["weight"] += 1.5
                else:
                    g.add_edge(u, v, weight=1.5)

    communities: list[list[str]] = []
    if g.number_of_edges() > 0:
        try:
            raw_comms = nx.algorithms.community.greedy_modularity_communities(g, weight="weight")
            communities = [sorted(c) for c in raw_comms]
        except Exception:
            communities = [sorted(c) for c in nx.connected_components(g)]
    else:
        communities = [sorted(ext_by_file.keys())]

    # Group isolated singletons that belong to the same technology/role (e.g. docs or config) rather than folder
    multi_groups: list[list[str]] = []
    isolated_docs: list[str] = []
    isolated_configs: list[str] = []
    isolated_other: list[str] = []

    for comm in communities:
        if len(comm) == 1 and g.degree(comm[0]) == 0:
            fp = comm[0]
            ext = ext_by_file[fp]
            if ext.language in ("markdown", "text", "pdf", "docx"):
                isolated_docs.append(fp)
            elif ext.language in ("json", "toml", "yaml", "xml", "docker", "requirements", "ini", "env_template"):
                isolated_configs.append(fp)
            else:
                isolated_other.append(fp)
        else:
            multi_groups.append(comm)

    if isolated_docs:
        multi_groups.append(sorted(isolated_docs))
    if isolated_configs:
        multi_groups.append(sorted(isolated_configs))
    if isolated_other:
        multi_groups.append(sorted(isolated_other))

    # Build module records and inter-module dependencies
    file_to_mod: dict[str, str] = {}
    modules: list[dict[str, Any]] = []

    for idx, files in enumerate(multi_groups, start=1):
        mod_id = f"mod_{idx}"
        for fp in files:
            file_to_mod[fp] = mod_id

        langs = sorted({ext_by_file[fp].language for fp in files})
        kinds_counter: Counter[str] = Counter()
        term_counter: Counter[str] = Counter()
        ev_refs: list[dict[str, Any]] = []

        for fp in files:
            ext = ext_by_file[fp]
            for part in re.split(r"[/._-]+", fp.lower()):
                if len(part) >= 3 and part not in STOP_WORDS:
                    term_counter[part] += 1
            for sym in ext.symbols:
                kinds_counter[sym.kind] += 1
                for part in re.split(r"[^a-z0-9]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", sym.name).lower()):
                    if len(part) >= 3 and part not in STOP_WORDS:
                        term_counter[part] += 1
            if len(ev_refs) < 4:
                ev_refs.append(
                    EvidenceRef(
                        file_path=fp,
                        line_start=1,
                        line_end=1,
                        snippet=ext.purpose_hint or fp,
                    ).model_dump()
                )

        top_terms = [t.capitalize() for t, _ in term_counter.most_common(2)]
        if set(langs).issubset({"markdown", "text", "pdf", "docx"}):
            name = "Documentation & Specifications"
        elif set(langs).issubset({"json", "toml", "yaml", "xml", "docker", "requirements", "ini", "env_template"}):
            name = "Configuration & Build Infrastructure"
        elif kinds_counter.get("react_component", 0) > 0 and kinds_counter.get("api_route", 0) > 0:
            name = f"{' & '.join(top_terms) or 'Full-Stack'} Feature Flow"
        elif kinds_counter.get("api_route", 0) > 0:
            name = f"{' & '.join(top_terms) or 'API'} Service & Routes"
        elif kinds_counter.get("db_model", 0) > 0 or kinds_counter.get("sql_table", 0) > 0:
            name = f"{' & '.join(top_terms) or 'Data'} Persistence & Schema"
        elif kinds_counter.get("react_component", 0) > 0:
            name = f"{' & '.join(top_terms) or 'Frontend'} UI Module"
        else:
            name = f"{' & '.join(top_terms) or f'Subsystem {idx}'} Module"

        kind_summary = ", ".join(f"{cnt} {k}" for k, cnt in kinds_counter.most_common(4)) or "files/chunks"
        responsibility = f"Groups {len(files)} file(s) across {', '.join(langs)} ({kind_summary}) connected by dependency/behavioral edges."

        modules.append(
            {
                "module_id": mod_id,
                "name": name,
                "responsibility": responsibility,
                "files": files,
                "languages": langs,
                "status": "inferred",
                "confidence": 0.85 if g.number_of_edges() > 0 else 0.65,
                "evidence": ev_refs,
                "dependency_modules": [],
            }
        )

    for mod in modules:
        dep_mods: set[str] = set()
        for fp in mod["files"]:
            for target_fp in directed_file_deps.get(fp, set()):
                tmod = file_to_mod.get(target_fp)
                if tmod and tmod != mod["module_id"]:
                    dep_mods.add(tmod)
        mod["dependency_modules"] = sorted(dep_mods)

    return modules
