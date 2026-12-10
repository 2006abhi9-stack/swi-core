"""Deterministic full-application lifecycle investigation and 13-section reporting."""

from __future__ import annotations

import builtins
from collections import deque
from typing import Any

from swi.models import EvidenceRef

PY_BUILTINS = set(dir(builtins))

LIFECYCLE_SECTIONS: list[tuple[str, str, str, str]] = [
    ("1. Simple Application Overview", "simple_overview", "Overview", "Verified"),
    ("2. Application Startup and Entry Points", "startup_and_entry_points", "Startup", "Verified"),
    ("3. Configuration and Initialization", "configuration_and_initialization", "Init/Config", "Verified"),
    ("4. Frontend Initialization", "frontend_initialization", "Frontend Init", "Verified"),
    ("5. User Interaction and Input Handling", "user_interaction_and_input_handling", "User Input", "Verified"),
    ("6. Backend and Internal Processing", "backend_and_internal_processing", "Processing", "Verified"),
    ("7. Database and External Services", "database_and_external_services", "DB & Services", "Verified"),
    ("8. Response Construction and Frontend Updates", "response_construction_and_frontend_updates", "Response/UI", "Verified"),
    ("9. Complete Execution Flow", "complete_execution_flow", "End-to-End Flow", "Verified"),
    ("10. Major Module Dependencies", "major_module_dependencies", "Dependencies", "Verified"),
    ("11. Verified Relationships", "verified_relationships", "Verified", "Verified"),
    ("12. Inferred Relationships", "inferred_relationships", "Inferred", "INFERRED"),
    ("13. Unknowns and Unsupported Files", "unknowns_and_unsupported_files", "Unknowns/Gaps", "Unknown"),
]

TEST_FILE_HINTS = ("/tests/", "/test/", "test_", "_test.", ".test.", ".spec.")
CODE_LANGS = {"python", "javascript", "typescript", "tsx", "jsx", "html", "java", "c", "cpp"}
SERVER_RUN_HINTS = ("app.run", "uvicorn.run", "socketio.run", "hypercorn", "gunicorn", ".listen", "serve")


def _fmt_loc(file_path: str, line_start: int | None = None, line_end: int | None = None) -> str:
    if not file_path:
        return "unknown"
    if line_start and line_end and line_end != line_start:
        return f"`{file_path}:L{line_start}-L{line_end}`"
    if line_start:
        return f"`{file_path}:L{line_start}`"
    return f"`{file_path}`"


def _sym_loc(sym: dict[str, Any]) -> str:
    return _fmt_loc(sym.get("file_path", ""), sym.get("line_start"), sym.get("line_end"))


def _dedup_keep_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        s = str(item).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _is_test_path(rel_path: str) -> bool:
    low = f"/{rel_path.lower().replace(chr(92), '/')}"
    return any(tok in low for tok in TEST_FILE_HINTS)


def _describe_handler_flow(
    start_id: str,
    calls_out: dict[str, list[tuple[str, dict[str, Any]]]],
    sym_by_id: dict[str, dict[str, Any]],
    db_touches: dict[str, tuple[set[str], set[str]]],
    ext_calls: dict[str, list[dict[str, Any]]],
    max_depth: int = 3,
) -> tuple[list[str], set[str], set[str], list[dict[str, Any]], list[dict[str, Any]]]:
    """BFS reachable internal symbols, touched DB tables/models, and external API calls."""
    visited: set[str] = {start_id}
    queue: deque[tuple[str, int]] = deque([(start_id, 0)])
    called_syms: list[str] = []
    tables: set[str] = set()
    models: set[str] = set()
    externals: list[dict[str, Any]] = []
    reachable_syms: list[dict[str, Any]] = []

    while queue:
        cur, depth = queue.popleft()
        cur_sym = sym_by_id.get(cur)
        if cur_sym and cur != start_id:
            reachable_syms.append(cur_sym)
        if cur in db_touches:
            mset, tset = db_touches[cur]
            models.update(mset)
            tables.update(tset)
        if cur in ext_calls:
            for ec in ext_calls[cur]:
                if ec not in externals:
                    externals.append(ec)
        if depth >= max_depth:
            continue
        for nxt, _ in calls_out.get(cur, []):
            if nxt not in visited:
                visited.add(nxt)
                nsym = sym_by_id.get(nxt)
                if nsym:
                    called_syms.append(f"`{nsym['qualified_name']}` ({_sym_loc(nsym)})")
                queue.append((nxt, depth + 1))

    return _dedup_keep_order(called_syms), tables, models, externals, reachable_syms


def investigate_project_lifecycle(
    *,
    summary: dict[str, Any],
    graph: Any,
    all_symbols: list[dict[str, Any]],
    all_files: list[dict[str, Any]],
    all_modules: list[dict[str, Any]],
    sym_by_id: dict[str, dict[str, Any]],
    add_evidence: Any,
) -> tuple[
    dict[str, list[str]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[str],
    list[tuple[str, int, int, int | None, str | None]],
]:
    """Reconstruct complete application lifecycle across 13 structured sections."""
    files_by_path = {f["rel_path"]: f for f in all_files}
    supported_files = [f for f in all_files if f["status"] == "supported"]
    unsupported_files = [f["rel_path"] for f in all_files if f["status"] == "unsupported"]
    excluded_secrets = [f["rel_path"] for f in all_files if f["status"] == "excluded_secret"]
    skipped_large = [f["rel_path"] for f in all_files if f["status"] == "skipped_too_large"]

    # Partition graph edges once so downstream sections stay concise and deterministic
    calls_out: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    calls_in: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    routes_to_handler: dict[str, dict[str, Any]] = {}
    imports_by_file: dict[str, list[tuple[str, str]]] = {}
    imported_by_file: dict[str, set[str]] = {}
    refs_resolved: list[tuple[str, str, dict[str, Any]]] = []
    fe_route_edges: list[tuple[str, str, dict[str, Any]]] = []
    fe_api_edges: list[tuple[str, str, dict[str, Any]]] = []
    resp_edges: list[tuple[str, str, dict[str, Any]]] = []
    db_touches: dict[str, tuple[set[str], set[str]]] = {}
    ext_calls_by_sym: dict[str, list[dict[str, Any]]] = {}
    mounted_by_route: dict[str, dict[str, Any]] = {}
    raw_call_edges: dict[str, list[str]] = {}

    for u, v, d in graph.edges(data=True):
        etype = d.get("edge_type")
        if etype == "calls_symbol":
            calls_out.setdefault(u, []).append((v, d))
            calls_in.setdefault(v, []).append((u, d))
        elif etype == "calls":
            raw_call_edges.setdefault(u, []).append(v.split("::", 1)[-1])
        elif etype == "routes_to" and v in sym_by_id:
            routes_to_handler[u] = sym_by_id[v]
        elif etype == "mounts_router":
            mounted_by_route[v] = d.get("metadata") or {}
        elif etype == "imports_file":
            src_fp = u.split("::", 1)[-1]
            tgt_fp = v.split("::", 1)[-1]
            imports_by_file.setdefault(src_fp, []).append((tgt_fp, d.get("status", "verified")))
            imported_by_file.setdefault(tgt_fp, set()).add(src_fp)
        elif etype == "references_file_resolved":
            src_fp = u.split("::", 1)[-1]
            tgt_fp = v.split("::", 1)[-1]
            refs_resolved.append((src_fp, tgt_fp, d.get("metadata") or {}))
        elif etype == "frontend_calls_api_route":
            fe_route_edges.append((u, v, d))
        elif etype == "frontend_calls_api":
            fe_api_edges.append((u, v, d))
        elif etype == "consumes_api_response":
            resp_edges.append((u, v, d))
        elif etype in ("interacts_with_table", "uses_model", "accesses_sql_table_symbol"):
            models, tables = db_touches.setdefault(u, (set(), set()))
            if etype == "interacts_with_table":
                tables.add(v.split("::", 1)[-1])
            elif etype == "uses_model" and v in sym_by_id:
                models.add(sym_by_id[v]["name"])
            elif etype == "accesses_sql_table_symbol" and v in sym_by_id:
                tables.add(sym_by_id[v]["name"])
        elif etype == "calls_external_api":
            meta = dict(d.get("metadata") or {})
            ev = d.get("evidence") or {}
            meta.setdefault("url", v.split("::", 1)[-1])
            meta.setdefault("file_path", ev.get("file_path", ""))
            meta.setdefault("line", ev.get("line_start", 1))
            ext_calls_by_sym.setdefault(u, []).append(meta)

    entry_points = [s for s in all_symbols if s["kind"] == "entry_point"]
    api_routes = [s for s in all_symbols if s["kind"] == "api_route"]
    ui_handlers = [s for s in all_symbols if s["kind"] == "ui_handler"]
    react_components = [s for s in all_symbols if s["kind"] == "react_component"]
    db_tables = [s for s in all_symbols if s["kind"] in ("sql_table", "db_model")]

    routes_by_file: dict[str, list[dict[str, Any]]] = {}
    for r in api_routes:
        routes_by_file.setdefault(r["file_path"], []).append(r)

    inspect_targets: list[tuple[str, int, int, int | None, str | None]] = []

    def queue_span(file_path: str, line_start: int, line_end: int, section: str) -> None:
        if not file_path:
            return
        ls = max(1, int(line_start or 1))
        le = max(ls, min(int(line_end or ls), ls + 45))
        inspect_targets.append((file_path, ls, le, None, section))

    def record_sym_evidence(sym: dict[str, Any]) -> None:
        add_evidence(
            EvidenceRef(
                file_path=sym["file_path"],
                line_start=sym["line_start"],
                line_end=sym["line_end"],
                symbol_name=sym["qualified_name"],
                snippet=sym.get("signature", "")[:220],
            )
        )

    # Partition entry points cleanly: HTML, JS init, Python module_init, Python primary __main__, utility __main__
    html_entries = [s for s in entry_points if (s.get("metadata") or {}).get("entry_kind") == "html_entry"]
    js_entries = [s for s in entry_points if (s.get("metadata") or {}).get("entry_kind") == "js_init"]
    py_inits = [s for s in entry_points if (s.get("metadata") or {}).get("entry_kind") == "module_init"]
    py_mains = [s for s in entry_points if (s.get("metadata") or {}).get("entry_kind") == "python_main"]
    standalone_program_mains = [
        s for s in entry_points if (s.get("metadata") or {}).get("entry_kind") in ("c_main", "cpp_main", "java_main")
    ]

    primary_py_mains: list[dict[str, Any]] = []
    standalone_py_mains: list[dict[str, Any]] = []
    for pm in py_mains:
        pmeta = pm.get("metadata") or {}
        calls_txt = " ".join(pmeta.get("calls") or []).lower()
        is_server_or_app = bool(
            pmeta.get("server_bind")
            or any(h in calls_txt for h in SERVER_RUN_HINTS)
            or pm["file_path"] in routes_by_file
            or bool((files_by_path.get(pm["file_path"], {}).get("metadata") or {}).get("app_instances"))
        )
        if is_server_or_app or len(py_mains) == 1:
            primary_py_mains.append(pm)
        else:
            standalone_py_mains.append(pm)

    # Also detect Node/Express app.listen or FastAPI startup/lifespan hooks
    startup_hooks: list[tuple[str, dict[str, Any]]] = []
    server_listen_hooks: list[tuple[str, dict[str, Any]]] = []
    for f in supported_files:
        fmeta = f.get("metadata") or {}
        for sh in fmeta.get("startup_hooks") or []:
            startup_hooks.append((f["rel_path"], sh))
        for lh in fmeta.get("lifecycle_hooks") or []:
            if lh.get("event") == "server_listen":
                server_listen_hooks.append((f["rel_path"], lh))

    # Build sections
    s1_overview: list[str] = []
    s2_startup: list[str] = []
    s3_config: list[str] = []
    s4_fe_init: list[str] = []
    s5_user_input: list[str] = []
    s6_backend: list[str] = []
    s7_db_ext: list[str] = []
    s8_resp_ui: list[str] = []
    s9_flow: list[str] = []
    s10_deps: list[str] = []
    s11_verified: list[str] = []
    s12_inferred: list[str] = []
    s13_unknowns: list[str] = []

    verified_facts: list[dict[str, Any]] = []
    inferred_conclusions: list[dict[str, Any]] = []

    def add_verified(statement: str, sym: dict[str, Any] | None = None, file_path: str = "", line: int = 1) -> None:
        s11_verified.append(statement)
        verified_facts.append(
            {
                "statement": statement,
                "file_path": sym["file_path"] if sym else file_path,
                "line_start": sym["line_start"] if sym else line,
            }
        )
        if sym:
            record_sym_evidence(sym)

    def add_inferred(statement: str, confidence: float = 0.8) -> None:
        s12_inferred.append(statement)
        inferred_conclusions.append({"statement": statement, "status": "inferred", "confidence": confidence})

    # ------------------------------------------------------------------
    # Section 2: Application Startup & Entry Points
    # ------------------------------------------------------------------
    startup_init_fns: list[dict[str, Any]] = []
    for mi in py_inits:
        mmeta = mi.get("metadata") or {}
        apps = mmeta.get("app_instances") or []
        app_desc = ", ".join(f"`{a['var']} = {a['framework'].capitalize()}(...)` (L{a['line']})" for a in apps)
        cors_txt = "; CORS enabled (`CORS(app)`)" if mmeta.get("cors_enabled") else ""
        s2_startup.append(
            f"Backend module initialization in {_sym_loc(mi)}: creates {app_desc or 'module-level application state'}{cors_txt}."
        )
        add_verified(f"Module initialization at {_sym_loc(mi)} sets up {app_desc or 'app context'}{cors_txt}.", sym=mi)
        queue_span(mi["file_path"], mi["line_start"], mi["line_end"], "module_init")

    for pm in primary_py_mains:
        pmeta = pm.get("metadata") or {}
        called_names, _, _, _, reach = _describe_handler_flow(pm["symbol_id"], calls_out, sym_by_id, db_touches, ext_calls_by_sym, max_depth=2)
        startup_init_fns.extend(reach)
        bind = pmeta.get("server_bind")
        bind_txt = ""
        if bind:
            host = bind.get("host") or "default"
            port = bind.get("port") or "default"
            bind_txt = f" Starts HTTP server via `{bind.get('target', 'run')}` on `{host}:{port}` (L{bind.get('line')})."
        raw_non_sym = [c for c in (pmeta.get("calls") or []) if not any(c.split(".")[-1] in cs for cs in called_names)]
        calls_desc = ", ".join(called_names) if called_names else ", ".join(f"`{c}`" for c in raw_non_sym[:4])
        s2_startup.append(
            f"Primary Python entry point `__main__` at {_sym_loc(pm)}: executes startup calls [{calls_desc or 'server start'}].{bind_txt}"
        )
        add_verified(
            f"Entry point `__main__` ({_sym_loc(pm)}) runs [{calls_desc or 'startup'}] on startup.{bind_txt}",
            sym=pm,
        )
        queue_span(pm["file_path"], pm["line_start"], pm["line_end"], "python_main")

    for fp, hook in startup_hooks:
        s2_startup.append(
            f"Framework `{hook.get('kind', 'startup')}` hook `{hook.get('name')}` (`{fp}:L{hook.get('line')}`) runs during backend startup."
        )
        queue_span(fp, int(hook.get("line", 1)), int(hook.get("line", 1)) + 25, str(hook.get("name")))

    for fp, lh in server_listen_hooks:
        s2_startup.append(
            f"Node/JS HTTP listener `{lh.get('target')}.listen` (`{fp}:L{lh.get('line')}`) starts the backend server."
        )
        queue_span(fp, max(1, int(lh.get("line", 1)) - 10), int(lh.get("line", 1)) + 5, "server_listen")

    for he in html_entries:
        hmeta = he.get("metadata") or {}
        title = hmeta.get("title") or he["file_path"]
        ext_scripts = [sc.get("src") for sc in (hmeta.get("external_scripts") or []) if sc.get("src")]
        extra_bits: list[str] = []
        if hmeta.get("inline_scripts"):
            cnt = int(hmeta["inline_scripts"])
            extra_bits.append(f"{cnt} inline `<script>` {'block' if cnt == 1 else 'blocks'}")
        if ext_scripts:
            extra_bits.append(f"external script{'s' if len(ext_scripts) != 1 else ''} `{', '.join(ext_scripts[:4])}`")
        s2_startup.append(
            f"Frontend HTML entry point `{he['file_path']}` (page title: \"{title}\"): browser loads {', '.join(extra_bits) or 'DOM & handlers'}."
        )
        add_verified(f"HTML entry `{he['file_path']}` defines UI page \"{title}\" with {hmeta.get('ui_handler_count', 0)} inline UI handler(s).", sym=he)
        queue_span(he["file_path"], 1, 80, "html_entry")

    if not html_entries:
        for je in js_entries:
            jmeta = je.get("metadata") or {}
            s2_startup.append(
                f"Frontend JS/TS entry point `js_startup` at {_sym_loc(je)} runs top-level initialization calls {jmeta.get('calls', [])[:5]}."
            )
            queue_span(je["file_path"], je["line_start"], je["line_end"], "js_startup")

    # Manifest CLI scripts / Docker CMD / package.json entry points
    for f in supported_files:
        fmeta = f.get("metadata") or {}
        if fmeta.get("scripts") and isinstance(fmeta["scripts"], dict):
            pairs = [f"`{k}` -> `{v}`" for k, v in list(fmeta["scripts"].items())[:4]]
            s2_startup.append(f"Manifest `{f['rel_path']}` defines runnable scripts: {', '.join(pairs)}.")
        if fmeta.get("entry_point"):
            s2_startup.append(f"Manifest `{f['rel_path']}` declares module entry point `{fmeta['entry_point']}`.")
        if fmeta.get("entrypoint_cmds"):
            cmds = [f"{c['directive']} {c['command']} (L{c['line']})" for c in fmeta["entrypoint_cmds"]]
            s2_startup.append(f"Container entrypoint in `{f['rel_path']}`: {'; '.join(cmds)}.")

    if standalone_py_mains:
        notes = []
        for sm in standalone_py_mains:
            smeta = sm.get("metadata") or {}
            notes.append(f"{_sym_loc(sm)} (calls: {smeta.get('calls', [])[:4]})")
        s2_startup.append(
            "Standalone utility/test `__main__` blocks (only execute when run directly as scripts, NOT during main server startup): "
            + "; ".join(notes)
            + "."
        )

    # ------------------------------------------------------------------
    # Section 3: Configuration and Initialization
    # ------------------------------------------------------------------
    for f in supported_files:
        fmeta = f.get("metadata") or {}
        fp = f["rel_path"]
        cfgs = fmeta.get("config_refs") or []
        if cfgs:
            cfg_items = [
                f"`{c['name']}` = `{c['value']}` (L{c['line']})" if c.get("value") else f"`{c['name']}` (L{c['line']})"
                for c in cfgs[:6]
            ]
            s3_config.append(f"Configuration settings in `{fp}`: {', '.join(cfg_items)}.")
        if fmeta.get("constants"):
            api_consts = {
                k: v
                for k, v in fmeta["constants"].items()
                if any(tok in str(v).lower() or tok in str(k).lower() for tok in ("http", "/api", "url", "host", "port", "base"))
            }
            if api_consts:
                pairs = [f"`{k}` = `{v}`" for k, v in list(api_consts.items())[:5]]
                s3_config.append(f"Frontend endpoint/URL constants in `{fp}`: {', '.join(pairs)}.")
        if fmeta.get("dependencies") and f["language"] in ("json", "toml", "requirements", "xml"):
            deps = fmeta["dependencies"][:8]
            s3_config.append(f"Declared dependencies in `{fp}`: `{', '.join(deps)}`{' ...' if len(fmeta['dependencies']) > 8 else ''}.")

    # Inspect database/service initialization functions called from startup
    for init_sym in startup_init_fns:
        _, init_tables, init_models, _, init_sub_syms = _describe_handler_flow(
            init_sym["symbol_id"], calls_out, sym_by_id, db_touches, ext_calls_by_sym, max_depth=2
        )
        helpers = _dedup_keep_order([f"`{s['qualified_name']}` ({_sym_loc(s)})" for s in init_sub_syms])
        tbl_txt = f" on table(s) `{'`, `'.join(sorted(init_tables))}`" if init_tables else ""
        mdl_txt = f" via model(s) `{'`, `'.join(sorted(init_models))}`" if init_models else ""
        helper_txt = f"; invokes {', '.join(helpers[:4])}" if helpers else ""
        s3_config.append(
            f"Startup initializer `{init_sym['qualified_name']}` ({_sym_loc(init_sym)}) runs once at launch{tbl_txt}{mdl_txt}{helper_txt}."
        )
        add_verified(
            f"Startup executes `{init_sym['qualified_name']}` ({_sym_loc(init_sym)}){tbl_txt}{helper_txt}.",
            sym=init_sym,
        )
        queue_span(init_sym["file_path"], init_sym["line_start"], init_sym["line_end"], init_sym["qualified_name"])

    # Also catch startup functions discovered purely via hooks (e.g. lifespan calling init_db)
    for fp, hook in startup_hooks:
        hname = hook.get("name")
        hsym = next((s for s in all_symbols if s["file_path"] == fp and s["qualified_name"] == hname), None)
        if hsym and hsym not in startup_init_fns:
            cnames, htables, hmodels, _, _ = _describe_handler_flow(
                hsym["symbol_id"], calls_out, sym_by_id, db_touches, ext_calls_by_sym, max_depth=2
            )
            s3_config.append(
                f"Startup hook `{hname}` ({_sym_loc(hsym)}) runs calls {cnames or ['none']} touching tables {sorted(htables) or ['none']}."
            )

    # ------------------------------------------------------------------
    # Section 4: Frontend Initialization
    # ------------------------------------------------------------------
    if html_entries or js_entries or react_components:
        for je in js_entries:
            jmeta = je.get("metadata") or {}
            hooks = jmeta.get("lifecycle_hooks") or []
            listeners = jmeta.get("event_listeners") or []
            calls = jmeta.get("calls") or []
            hook_desc = ", ".join(
                f"`{h.get('target', '')}.{h.get('event')}` -> `{h.get('handler')}` (L{h.get('line')})" for h in hooks
            )
            s4_fe_init.append(
                f"On page/script load, top-level `js_startup` ({_sym_loc(je)}) executes {', '.join(f'`{c}`' for c in calls[:6]) or 'top-level code'}"
                + (f" and registers lifecycle hook(s): {hook_desc}." if hook_desc else ".")
            )
            add_verified(
                f"Frontend script load in {_sym_loc(je)} executes {', '.join(f'`{c}`' for c in calls[:6])}"
                + (f" and binds {hook_desc}" if hook_desc else ""),
                sym=je,
            )
            queue_span(je["file_path"], je["line_start"], max(je["line_end"], je["line_start"] + 15), "js_startup")

        # Also check any deferred client initialization functions triggered right after unlock/auth or DOMContentLoaded
        init_named_js = [
            s
            for s in all_symbols
            if s["language"] in ("javascript", "typescript", "tsx", "jsx")
            and s["kind"] in ("function", "method")
            and (
                s["name"].lower().startswith(("init", "unlock", "setup", "populate", "build"))
                or any(tok in s["name"].lower() for tok in ("mount", "bootstrap", "voices"))
            )
        ]
        for s in init_named_js[:8]:
            smeta = s.get("metadata") or {}
            callers = [sym_by_id[u] for u, _ in calls_in.get(s["symbol_id"], []) if u in sym_by_id]
            caller_desc = ", ".join(f"`{c['qualified_name']}` ({_sym_loc(c)})" for c in callers[:3])
            listeners = smeta.get("event_listeners") or []
            bg = smeta.get("background_ops") or []
            details: list[str] = []
            if caller_desc:
                details.append(f"invoked by {caller_desc}")
            else:
                details.append("defined for setup/initialization")
            if smeta.get("calls"):
                details.append(f"calls `{', '.join(smeta['calls'][:5])}`")
            if listeners:
                details.append(
                    "binds handlers "
                    + ", ".join(f"`{l.get('target', '')}.{l.get('event')}`" for l in listeners[:5])
                )
            if bg:
                details.append(f"uses `{', '.join(b.get('kind', '') for b in bg[:3])}`")
            s4_fe_init.append(f"`{s['qualified_name']}` ({_sym_loc(s)}): {'; '.join(details)}.")
            queue_span(s["file_path"], s["line_start"], s["line_end"], s["qualified_name"])

        if react_components:
            comp_names = [f"`{rc['qualified_name']}` ({_sym_loc(rc)})" for rc in react_components[:8]]
            s4_fe_init.append(f"React UI components available for rendering: {', '.join(comp_names)}.")

        # Mention external scripts loaded via HTML <script src>
        for src_fp, tgt_fp, rmeta in refs_resolved:
            if rmeta.get("tag") == "script":
                s4_fe_init.append(f"HTML page `{src_fp}` loads external script module `{tgt_fp}`.")
    else:
        s4_fe_init.append("No frontend HTML/JS/UI initialization was detected in this workspace.")

    # ------------------------------------------------------------------
    # Section 5: User Interaction and Input Handling
    # ------------------------------------------------------------------
    # Connect UI handlers and client dispatchers -> HTTP requests
    fe_callers_by_sym: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for u, v, d in fe_route_edges + fe_api_edges:
        fe_callers_by_sym.setdefault(u, []).append((v, d))

    if ui_handlers or react_components or fe_callers_by_sym:
        for ui in ui_handlers[:12]:
            umeta = ui.get("metadata") or {}
            out_targets = [sym_by_id[v] for v, _ in calls_out.get(ui["symbol_id"], []) if v in sym_by_id]
            target_desc = ", ".join(f"`{t['qualified_name']}` ({_sym_loc(t)})" for t in out_targets)
            if not target_desc and umeta.get("action"):
                target_desc = f"form submit `{umeta.get('method', 'GET')} {umeta.get('action')}`"
            s5_user_input.append(
                f"UI trigger `{ui['qualified_name']}` ({_sym_loc(ui)}, signature `{ui['signature']}`) -> {target_desc or ', '.join(umeta.get('calls', [])) or 'DOM handler'}."
            )
            queue_span(ui["file_path"], ui["line_start"], ui["line_end"], ui["qualified_name"])

        # Trace frontend coordinator / dispatcher functions that invoke HTTP calls or handle local commands
        for u_id, items in fe_callers_by_sym.items():
            usym = sym_by_id.get(u_id)
            if not usym:
                continue
            by_url_method: dict[str, str] = {}
            for v, d in items:
                meta = d.get("metadata") or {}
                u_url = str(meta.get("resolved_url") or meta.get("url") or v.split("::", 1)[-1]).strip()
                m_str = str(meta.get("method") or "").strip().upper()
                if not u_url:
                    continue
                if u_url not in by_url_method or (m_str and not by_url_method[u_url]):
                    by_url_method[u_url] = m_str
            urls = [f"`{m or 'HTTP'} {u}`" for u, m in by_url_method.items()]
            # Check upstream callers (e.g. UI handlers, speech recognition, typed submit)
            up_callers = [sym_by_id[cu] for cu, _ in calls_in.get(u_id, []) if cu in sym_by_id]
            up_desc = ", ".join(f"`{c['qualified_name']}` ({_sym_loc(c)})" for c in up_callers[:6])
            umeta = usym.get("metadata") or {}
            local_calls = [c for c in (umeta.get("calls") or []) if c in ("window.open", "speak", "addLog", "logAction")]
            branch_note = (
                f" Also supports client-side browser/local actions ({', '.join(f'`{c}`' for c in local_calls)})."
                if local_calls
                else ""
            )
            s5_user_input.append(
                f"Input coordinator `{usym['qualified_name']}` ({_sym_loc(usym)}, triggered by {up_desc or 'UI events'}): sends HTTP request(s) {', '.join(urls)}.{branch_note}"
            )
            add_verified(
                f"Frontend `{usym['qualified_name']}` ({_sym_loc(usym)}) dispatches {', '.join(urls)} on user action.",
                sym=usym,
            )
            queue_span(usym["file_path"], usym["line_start"], min(usym["line_end"], usym["line_start"] + 80), usym["qualified_name"])
    else:
        if api_routes:
            s5_user_input.append(
                "No browser UI handlers were found; user/client interactions enter directly through the backend HTTP API endpoints listed below."
            )
        elif primary_py_mains:
            s5_user_input.append("User interaction occurs via the CLI/script entry point(s) rather than a graphical web UI.")
        else:
            s5_user_input.append("No user interaction triggers or UI event handlers were detected.")

    # ------------------------------------------------------------------
    # Section 6: Backend and Internal Processing
    # ------------------------------------------------------------------
    route_flows_summary: list[str] = []
    if api_routes:
        for route in api_routes[:20]:
            rid = route["symbol_id"]
            rmeta = route.get("metadata") or {}
            eff_path = rmeta.get("effective_path") or rmeta.get("path") or route["name"]
            handler = routes_to_handler.get(rid)
            if handler:
                h_called, h_tables, h_models, h_exts, _ = _describe_handler_flow(
                    handler["symbol_id"], calls_out, sym_by_id, db_touches, ext_calls_by_sym, max_depth=3
                )
                req_fields = rmeta.get("request_fields") or (handler.get("metadata") or {}).get("request_fields") or []
                req_parse = rmeta.get("request_parsing") or (handler.get("metadata") or {}).get("request_parsing") or []
                call_chain_str = " -> ".join(h_called) if h_called else "no downstream project symbol calls"
                ext_str = (
                    "; external HTTP call(s): " + ", ".join(f"`{e.get('method', 'HTTP')} {e.get('url')}`" for e in h_exts)
                    if h_exts
                    else ""
                )
                db_str = f"; DB table(s): `{'`, `'.join(sorted(h_tables))}`" if h_tables else ""
                req_str = (
                    f"parses {', '.join(req_parse)} fields `{', '.join(req_fields)}`"
                    if req_fields
                    else (f"reads {', '.join(req_parse)}" if req_parse else "no explicit request body fields parsed")
                )
                msg = (
                    f"Endpoint `{route['name']}` (path `{eff_path}`, {_sym_loc(route)}) -> handler `{handler['qualified_name']}` ({_sym_loc(handler)}): "
                    f"{req_str}; calls {call_chain_str}{ext_str}{db_str}."
                )
                s6_backend.append(msg)
                route_flows_summary.append(msg)
                add_verified(
                    f"Route `{route['name']}` ({_sym_loc(route)}) -> `{handler['qualified_name']}` -> {call_chain_str}.",
                    sym=handler,
                )
                queue_span(handler["file_path"], handler["line_start"], handler["line_end"], handler["qualified_name"])
            else:
                s6_backend.append(f"Endpoint `{route['name']}` (path `{eff_path}`, {_sym_loc(route)}) with unresolved handler.")
                queue_span(route["file_path"], route["line_start"], route["line_end"], route["name"])
    else:
        # Non-API backend/worker processing path from entry points
        for pm in primary_py_mains:
            called, _, _, exts, reach = _describe_handler_flow(
                pm["symbol_id"], calls_out, sym_by_id, db_touches, ext_calls_by_sym, max_depth=3
            )
            if called:
                s6_backend.append(f"Entry `{pm['qualified_name']}` executes internal processing chain: {' -> '.join(called)}.")
            for rsym in reach[:6]:
                queue_span(rsym["file_path"], rsym["line_start"], rsym["line_end"], rsym["qualified_name"])
        if not s6_backend:
            s6_backend.append("No HTTP API routes or backend request handlers were detected.")

    # ------------------------------------------------------------------
    # Section 7: Database and External Services
    # ------------------------------------------------------------------
    # Group DB interactions clearly by startup init vs request-time access + schema
    if db_tables or db_touches:
        if db_tables:
            tbl_desc = ", ".join(f"`{t['name']}` ({t['kind']}, {_sym_loc(t)})" for t in db_tables[:10])
            s7_db_ext.append(f"Database tables/models detected: {tbl_desc}.")
        for sym_id, (models, tables) in db_touches.items():
            sym = sym_by_id.get(sym_id)
            if not sym:
                continue
            role = "startup initialization" if sym in startup_init_fns or "init" in sym["name"].lower() else "runtime query/persistence"
            tlist = sorted(tables)
            mlist = sorted(models)
            parts = []
            if tlist:
                parts.append(f"table(s) `{'`, `'.join(tlist)}`")
            if mlist:
                parts.append(f"model(s) `{'`, `'.join(mlist)}`")
            stmt = f"During {role}, `{sym['qualified_name']}` ({_sym_loc(sym)}) accesses {' and '.join(parts)}."
            s7_db_ext.append(stmt)
            add_verified(stmt, sym=sym)
            queue_span(sym["file_path"], sym["line_start"], sym["line_end"], sym["qualified_name"])

    # External HTTP / LLM / API calls
    all_ext_records: list[tuple[dict[str, Any] | None, dict[str, Any]]] = []
    for sym_id, elist in ext_calls_by_sym.items():
        sym = sym_by_id.get(sym_id)
        for ec in elist:
            all_ext_records.append((sym, ec))

    if all_ext_records:
        for sym, ec in all_ext_records:
            caller = f"`{sym['qualified_name']}` ({_sym_loc(sym)})" if sym else f"`{ec.get('file_path')}:L{ec.get('line')}`"
            url = ec.get("url", "unknown URL")
            client = ec.get("client", "HTTP client")
            stmt = f"External service call in {caller}: sends HTTP request via `{client}` to `{url}` (at L{ec.get('line')})."
            s7_db_ext.append(stmt)
            if sym:
                add_verified(stmt, sym=sym)
                queue_span(sym["file_path"], sym["line_start"], sym["line_end"], sym["qualified_name"])
    elif not db_tables and not db_touches:
        s7_db_ext.append("No database schemas, SQL operations, or external HTTP service calls were detected.")
    else:
        s7_db_ext.append("No outbound external HTTP/API service calls were detected in source files.")

    # Surface background / async browser or worker mechanisms
    bg_items: list[str] = []
    for f in supported_files:
        for bg in (f.get("metadata") or {}).get("background_ops") or []:
            bg_items.append(f"`{bg.get('kind')}` in `{bg.get('owner')}` (`{f['rel_path']}:L{bg.get('line')}`)")
    bg_items = _dedup_keep_order(bg_items)
    if bg_items:
        s7_db_ext.append(f"Asynchronous / background mechanisms detected: {', '.join(bg_items[:8])}.")

    # ------------------------------------------------------------------
    # Section 8: Response Construction and Frontend Updates
    # ------------------------------------------------------------------
    for route in api_routes:
        rmeta = route.get("metadata") or {}
        handler = routes_to_handler.get(route["symbol_id"])
        hmeta = (handler.get("metadata") or {}) if handler else {}
        rkeys = list(rmeta.get("response_keys") or hmeta.get("response_keys") or [])
        rfmts = list(rmeta.get("response_formats") or hmeta.get("response_formats") or [])
        codes = list(rmeta.get("status_codes") or hmeta.get("status_codes") or [])
        if handler:
            _, _, _, _, h_reach = _describe_handler_flow(
                handler["symbol_id"], calls_out, sym_by_id, db_touches, ext_calls_by_sym, max_depth=2
            )
            for rs in h_reach:
                rs_meta = rs.get("metadata") or {}
                for k in rs_meta.get("response_keys") or []:
                    if k not in rkeys:
                        rkeys.append(k)
                for fmt in rs_meta.get("response_formats") or []:
                    if fmt not in rfmts:
                        rfmts.append(fmt)
                for sc in rs_meta.get("status_codes") or []:
                    if sc not in codes:
                        codes.append(sc)
        if rkeys or rfmts or codes:
            loc = _sym_loc(handler or route)
            s8_resp_ui.append(
                f"Backend `{route['name']}` ({loc}) builds {', '.join(rfmts) or 'HTTP'} response"
                + (f" with JSON keys `{', '.join(rkeys[:12])}`" if rkeys else "")
                + (f" (status codes: {codes})" if codes else "")
                + "."
            )

    seen_resp_pairs: set[tuple[str, str]] = set()
    for u, v, d in resp_edges:
        if (u, v) in seen_resp_pairs:
            continue
        seen_resp_pairs.add((u, v))
        meta = d.get("metadata") or {}
        csym = sym_by_id.get(v)
        rsym = sym_by_id.get(u)
        shared = meta.get("shared_fields") or []
        cmeta = (csym.get("metadata") or {}) if csym else {}
        ui_ops = cmeta.get("ui_updates") or []
        resp_ops = cmeta.get("response_ops") or []
        r_label = meta.get("via_route") or (rsym["name"] if rsym else u)
        c_label = f"`{csym['qualified_name']}` ({_sym_loc(csym)})" if csym else v
        stmt = (
            f"Frontend handler {c_label} consumes `{r_label}` response (matched keys: `{', '.join(shared)}`"
            + (f", parses via {', '.join(resp_ops)}" if resp_ops else "")
            + (f", updates UI/output via `{', '.join(ui_ops[:6])}`" if ui_ops else "")
            + ")."
        )
        s8_resp_ui.append(stmt)
        if d.get("status") == "verified":
            add_verified(stmt, sym=csym)
        else:
            add_inferred(stmt, confidence=float(d.get("confidence", 0.78)))
        if csym:
            queue_span(csym["file_path"], csym["line_start"], csym["line_end"], csym["qualified_name"])

    if not resp_edges and fe_api_edges:
        for u, v, d in fe_api_edges[:5]:
            meta = d.get("metadata") or {}
            if meta.get("response_handlers") or meta.get("response_fields"):
                csym = sym_by_id.get(u)
                c_label = f"`{csym['qualified_name']}` ({_sym_loc(csym)})" if csym else u
                s8_resp_ui.append(
                    f"Frontend {c_label} handles response from `{v.split('::', 1)[-1]}` using {meta.get('response_handlers') or meta.get('response_fields')}."
                )

    if not s8_resp_ui:
        s8_resp_ui.append("No explicit HTTP response construction or frontend DOM update chains were identified.")

    # ------------------------------------------------------------------
    # Section 1 & Section 9: Plain-language Overview + Complete Execution Flow
    # ------------------------------------------------------------------
    has_fe = bool(html_entries or js_entries or ui_handlers or react_components)
    has_be_api = bool(api_routes)
    has_db = bool(db_tables or db_touches)
    has_ext = bool(all_ext_records)
    fws = summary.get("frameworks", [])
    fw_names = [fw["name"] for fw in fws if isinstance(fw, dict) and fw.get("name")]

    if has_fe and has_be_api:
        s1_overview.append(
            f"This is a web application combining a browser frontend ({', '.join(e['file_path'] for e in html_entries[:2]) or 'JS/UI modules'}) "
            f"with a backend API service ({', '.join(fw_names) or 'HTTP server'})"
            + (" backed by local database persistence" if has_db else "")
            + (" and external service integration" if has_ext else "")
            + "."
        )
    elif has_be_api:
        s1_overview.append(
            f"This is a backend API service ({', '.join(fw_names) or 'HTTP API'}) exposing {len(api_routes)} route(s)"
            + (" connected to database persistence." if has_db else ".")
        )
    elif has_fe:
        s1_overview.append(
            f"This is a client-side web/UI application ({', '.join(fw_names) or 'HTML/JS'}) without detected backend API routes."
        )
    else:
        s1_overview.append(
            f"This workspace contains {len(supported_files)} analyzed file(s) across languages {list((summary.get('languages') or {}).keys())}."
        )

    startup_bits: list[str] = []
    if primary_py_mains:
        pm0 = primary_py_mains[0]
        bind0 = (pm0.get("metadata") or {}).get("server_bind")
        init_names = ", ".join(f"`{s['qualified_name']}`" for s in startup_init_fns[:2])
        startup_bits.append(
            f"Launching `{pm0['file_path']}` (`__main__`)"
            + (f" runs {init_names} to initialize startup state" if init_names else "")
            + (f" and starts the server on `{bind0.get('host') or 'default'}:{bind0.get('port') or 'default'}`" if bind0 else "")
        )
    elif startup_hooks:
        fp0, hk0 = startup_hooks[0]
        startup_bits.append(f"Backend runs `{hk0.get('name')}` (`{hk0.get('kind')}`) in `{fp0}` on startup")
    elif server_listen_hooks:
        fp0, lh0 = server_listen_hooks[0]
        startup_bits.append(f"Backend starts `{lh0.get('target')}.listen` in `{fp0}`")
    if html_entries:
        startup_bits.append(
            f"opening `{html_entries[0]['file_path']}` runs initial script setup and attaches UI controls"
        )
    elif js_entries:
        startup_bits.append(f"loading `{js_entries[0]['file_path']}` runs top-level UI initialization")
    if startup_bits:
        s1_overview.append(f"**Startup:** {'; '.join(startup_bits)}.")

    if has_fe and fe_callers_by_sym:
        coord_names = ", ".join(f"`{sym_by_id[u]['qualified_name']}`" for u in fe_callers_by_sym if u in sym_by_id)
        s1_overview.append(
            f"**User Interaction:** User actions ({len(ui_handlers)} UI trigger(s)) flow through {coord_names or 'client handlers'} to perform local browser actions or send HTTP requests to the backend."
        )
    elif s5_user_input:
        s1_overview.append(f"**User Interaction:** {s5_user_input[0]}")

    if api_routes:
        route_summaries = []
        for rt in api_routes[:4]:
            h_sym = routes_to_handler.get(rt["symbol_id"])
            route_summaries.append(f"`{rt['name']}`" + (f" -> `{h_sym['qualified_name']}`" if h_sym else ""))
        s1_overview.append(
            f"**Backend Processing:** {len(api_routes)} HTTP endpoint(s) process incoming requests: {', '.join(route_summaries)}."
        )
    elif s6_backend:
        s1_overview.append(f"**Processing:** {s6_backend[0]}")

    persistence_bits: list[str] = []
    if db_tables or db_touches:
        all_t_names = sorted({t for _, ts in db_touches.values() for t in ts} | {t["name"] for t in db_tables})
        if all_t_names:
            persistence_bits.append(f"stores/queries database table(s) `{'`, `'.join(all_t_names[:5])}`")
    if all_ext_records:
        ext_urls = _dedup_keep_order([f"`{ec.get('url')}`" for _, ec in all_ext_records])
        persistence_bits.append(f"calls external HTTP service(s) {', '.join(ext_urls[:3])}")
    if persistence_bits:
        p_joined = "; ".join(persistence_bits)
        s1_overview.append(f"**Data & External Services:** {p_joined[0].upper() + p_joined[1:]}.")

    if resp_edges:
        resp_consumers = _dedup_keep_order(
            [f"`{sym_by_id[v]['qualified_name']}`" for _, v, _ in resp_edges if v in sym_by_id]
        )
        s1_overview.append(
            f"**Output Delivered:** Backend responses return structured JSON, which {', '.join(resp_consumers[:3]) or 'the frontend'} uses to update the visible UI and user feedback."
        )
    elif s8_resp_ui:
        s1_overview.append(f"**Output Delivered:** {s8_resp_ui[0]}")

    # Build ordered chronological Phase A (Startup) + Phase B (Per-User-Action) execution flow
    step_no = 1
    if py_inits or startup_hooks or server_listen_hooks:
        load_parts: list[str] = []
        if py_inits:
            load_parts.extend(_sym_loc(m) for m in py_inits[:2])
        if startup_hooks:
            load_parts.extend(f"`{h.get('name')}` (`{fp}:L{h.get('line')}`)" for fp, h in startup_hooks[:2])
        if server_listen_hooks:
            load_parts.extend(f"`{lh.get('target')}.listen` (`{fp}:L{lh.get('line')}`)" for fp, lh in server_listen_hooks[:2])
        s9_flow.append(f"{step_no}. **[Startup - Backend Load]** Application instance and framework middleware initialize ({', '.join(load_parts)}).")
        step_no += 1
    for pm in primary_py_mains:
        init_call_summary = ", ".join(f"`{s['qualified_name']}`" for s in startup_init_fns[:3]) or "entry calls"
        s9_flow.append(
            f"{step_no}. **[Startup - Entry Execution]** Running {_sym_loc(pm)} initializes runtime state/database ({init_call_summary}) and binds the listening server."
        )
        step_no += 1
    if html_entries or js_entries:
        s9_flow.append(
            f"{step_no}. **[Startup - Frontend Open]** Opening `{html_entries[0]['file_path'] if html_entries else js_entries[0]['file_path']}` executes immediate page-load initialization (`js_startup`, lifecycle hooks) and renders the interface."
        )
        step_no += 1
    if ui_handlers or fe_callers_by_sym:
        s9_flow.append(
            f"{step_no}. **[Per-User Action]** When the user interacts (e.g. clicking UI triggers, typing input, submitting forms, or activating initialized voice/event listeners), frontend handlers route either to local browser behavior or dispatch HTTP request(s) to the backend."
        )
        step_no += 1
    if route_flows_summary:
        s9_flow.append(
            f"{step_no}. **[Backend Request & Internal Logic]** Backend routes ({len(route_flows_summary)} verified path(s)) parse inputs and execute internal processing helpers"
            + (" as well as external HTTP calls" if has_ext else "")
            + (" and database lookups." if has_db else ".")
        )
        step_no += 1
    if s8_resp_ui:
        s9_flow.append(
            f"{step_no}. **[Response & Final User Output]** Backend serializes results as JSON/HTTP responses; frontend handlers receive them, reconcile/process output fields, and update the UI / user-facing feedback."
        )
        step_no += 1
    s9_flow.append(
        "*Scope note:* Multiple trigger paths and request routes may run independently or concurrently depending on user action; not every branch executes on a single interaction."
    )

    # ------------------------------------------------------------------
    # Section 10: Major Module Dependencies
    # ------------------------------------------------------------------
    for src_fp, targets in sorted(imports_by_file.items()):
        tgt_list = _dedup_keep_order([f"`{tgt}` ({st})" for tgt, st in targets])
        if tgt_list:
            s10_deps.append(f"`{src_fp}` imports: {', '.join(tgt_list)}.")
    for src_fp, tgt_fp, rmeta in refs_resolved:
        s10_deps.append(f"`{src_fp}` references `{tgt_fp}` via `<{rmeta.get('tag', 'link')}>`.")
    for route_id, mmeta in mounted_by_route.items():
        rsym = sym_by_id.get(route_id)
        if rsym:
            s10_deps.append(f"`{mmeta.get('mounted_by', rsym['file_path'])}` mounts `{rsym['name']}` at `{mmeta.get('effective_path', '')}`.")
    for u, v, d in fe_route_edges:
        usym = sym_by_id.get(u)
        vsym = sym_by_id.get(v)
        if usym and vsym:
            s10_deps.append(f"HTTP link: `{usym['file_path']}` (`{usym['qualified_name']}`) -> `{vsym['name']}` (`{vsym['file_path']}`).")
    for mod in all_modules:
        add_inferred(
            f"Logical module `{mod['name']}`: {mod['responsibility']} Files: {', '.join(mod['files'][:6])}",
            confidence=float(mod.get("confidence", 0.8)),
        )

    # ------------------------------------------------------------------
    # Section 12 & 13: Inferred Relationships, Isolated Files, Unknowns & Gaps
    # ------------------------------------------------------------------
    # Unmatched frontend HTTP requests or uncalled backend routes
    matched_route_ids = {v for _, v, _ in fe_route_edges}
    matched_fe_pairs = {
        (u, str((d.get("metadata") or {}).get("url") or "").strip())
        for u, _, d in fe_route_edges
        if (d.get("metadata") or {}).get("url")
    }
    for u, v, d in fe_api_edges:
        meta = d.get("metadata") or {}
        u_url = str(meta.get("resolved_url") or v.split("::", 1)[-1]).strip()
        if (u, u_url) not in matched_fe_pairs:
            usym = sym_by_id.get(u)
            s13_unknowns.append(
                f"Frontend call `{u_url}` from `{usym['qualified_name'] if usym else u}` has no verified backend route match in this workspace."
            )
    for r in api_routes:
        if r["symbol_id"] not in matched_route_ids:
            s13_unknowns.append(f"Backend route `{r['name']}` ({_sym_loc(r)}) has no identified frontend caller in the workspace.")

    # Check unresolved calls in standalone or active entry blocks (e.g., undefined symbol called by script block)
    has_primary_runtime = bool(
        primary_py_mains or py_inits or api_routes or html_entries or js_entries or server_listen_hooks or startup_hooks
    )
    active_code_files: set[str] = set()
    for s in entry_points + api_routes:
        if s not in standalone_py_mains and not (has_primary_runtime and s in standalone_program_mains):
            active_code_files.add(s["file_path"])
            for imp_tgt, _ in imports_by_file.get(s["file_path"], []):
                active_code_files.add(imp_tgt)
    # Transitive closure over imports_by_file + calls_out
    changed = True
    while changed:
        changed = False
        for fp in list(active_code_files):
            for imp_tgt, _ in imports_by_file.get(fp, []):
                if imp_tgt not in active_code_files:
                    active_code_files.add(imp_tgt)
                    changed = True
        for src_fp, tgt_fp, _ in refs_resolved:
            if src_fp in active_code_files and tgt_fp not in active_code_files:
                active_code_files.add(tgt_fp)
                changed = True

    isolated_code: list[str] = []
    if active_code_files:
        for f in supported_files:
            fp = f["rel_path"]
            if f["language"] in CODE_LANGS and not _is_test_path(fp) and fp not in active_code_files:
                # Check if any symbol in fp is called or calls_in
                fp_syms = [s for s in all_symbols if s["file_path"] == fp]
                has_link = any(calls_in.get(s["symbol_id"]) or calls_out.get(s["symbol_id"]) for s in fp_syms)
                if not has_link:
                    isolated_code.append(f"`{fp}` ({f['language']})")
    if isolated_code:
        msg = (
            "Supported source file(s) with no verified runtime connection from primary entry points/routes: "
            + ", ".join(isolated_code)
            + "."
        )
        s13_unknowns.append(msg)
        add_inferred(
            f"{', '.join(isolated_code)} appear standalone or auxiliary rather than part of the main application execution chain.",
            confidence=0.72,
        )

    # Check unresolved raw calls inside entry points / handlers that look like missing definitions or dynamic dispatch
    for sym in standalone_py_mains + primary_py_mains:
        unresolved = [
            rc
            for rc in raw_call_edges.get(sym["symbol_id"], [])
            if "." not in rc and rc not in PY_BUILTINS and not any(s["name"] == rc for s in all_symbols)
        ]
        if unresolved:
            s13_unknowns.append(
                f"`{sym['qualified_name']}` ({_sym_loc(sym)}) references unlinked/unrecognized function name(s) `{', '.join(_dedup_keep_order(unresolved))}`."
            )

    if has_ext:
        ext_urls = _dedup_keep_order([str(ec.get("url")) for _, ec in all_ext_records])
        s13_unknowns.append(
            f"External service runtime state cannot be verified statically: {', '.join(f'`{u}`' for u in ext_urls)} must be reachable and configured at runtime."
        )
    if unsupported_files:
        s13_unknowns.append(f"Unsupported binary/unparsed file(s) ({len(unsupported_files)}): {', '.join(f'`{u}`' for u in unsupported_files)}.")
    if excluded_secrets:
        s13_unknowns.append(f"Excluded secret file(s) ({len(excluded_secrets)}) never read by policy: {', '.join(f'`{u}`' for u in excluded_secrets)}.")
    if skipped_large:
        s13_unknowns.append(f"Skipped oversized file(s) ({len(skipped_large)}): {', '.join(f'`{u}`' for u in skipped_large)}.")

    report = {
        "simple_overview": _dedup_keep_order(s1_overview),
        "startup_and_entry_points": _dedup_keep_order(s2_startup) or ["No explicit startup entry point symbols detected."],
        "configuration_and_initialization": _dedup_keep_order(s3_config) or ["No explicit configuration files or startup initializers detected."],
        "frontend_initialization": _dedup_keep_order(s4_fe_init),
        "user_interaction_and_input_handling": _dedup_keep_order(s5_user_input),
        "backend_and_internal_processing": _dedup_keep_order(s6_backend),
        "database_and_external_services": _dedup_keep_order(s7_db_ext),
        "response_construction_and_frontend_updates": _dedup_keep_order(s8_resp_ui),
        "complete_execution_flow": _dedup_keep_order(s9_flow),
        "major_module_dependencies": _dedup_keep_order(s10_deps) or ["No cross-file imports or API dependency links resolved."],
        "verified_relationships": _dedup_keep_order(s11_verified)[:18],
        "inferred_relationships": _dedup_keep_order(s12_inferred)[:12],
        "unknowns_and_unsupported_files": _dedup_keep_order(s13_unknowns) or ["No unresolved gaps flagged beyond static-analysis boundaries."],
    }
    return report, verified_facts, inferred_conclusions, _dedup_keep_order(s13_unknowns), inspect_targets


def build_lifecycle_llm_packet(report: dict[str, list[str]]) -> list[str]:
    """Render the 13 structured lifecycle sections for LLM synthesis context."""
    blocks: list[str] = []
    for title, key, _, _ in LIFECYCLE_SECTIONS:
        items = report.get(key) or []
        blocks.append(f"## {title}\n" + ("\n".join(f"- {it}" for it in items) or "- None"))
    return blocks


def format_lifecycle_markdown(
    *,
    report: dict[str, list[str]],
    evidence_refs: list[EvidenceRef],
    provider_error: str = "",
) -> str:
    """Format deterministic 13-section project lifecycle Markdown report."""
    lines: list[str] = []
    if provider_error:
        lines.extend(["### Provider Error", f"- **Error:** {provider_error}", ""])
    lines.extend(["### Full Application Lifecycle (`project_lifecycle`)", ""])

    for title, key, _, default_badge in LIFECYCLE_SECTIONS:
        lines.append(f"#### {title}")
        items = report.get(key) or []
        if items:
            for item in items[:18]:
                if key == "complete_execution_flow" or key == "simple_overview":
                    lines.append(f"- {item}" if not item[0].isdigit() else item)
                else:
                    lines.append(f"- **[{default_badge}]** {item}")
        else:
            lines.append("- None identified.")
        lines.append("")

    if evidence_refs:
        lines.append("#### Cited Evidence")
        for ev in evidence_refs[:14]:
            loc = f"{ev.file_path}"
            if ev.line_start:
                loc += f":L{ev.line_start}" + (f"-L{ev.line_end}" if ev.line_end and ev.line_end != ev.line_start else "")
            elif ev.page:
                loc += f" (page {ev.page})"
            lines.append(f"- `{loc}`" + (f" — {ev.symbol_name}" if ev.symbol_name else ""))
    return "\n".join(lines)
