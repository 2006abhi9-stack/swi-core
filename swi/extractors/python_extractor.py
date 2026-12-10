"""Python AST-based structural & behavioral extractor (with Tree-sitter fallback on syntax error)."""

from __future__ import annotations

import ast
import re
from typing import Any

from swi.extractors.base import BaseExtractor
from swi.models import (
    EvidenceRef,
    ExtractedEdge,
    ExtractedSymbol,
    ExtractionResult,
    ScannedFile,
)

ROUTE_DECORATORS = {"get", "post", "put", "delete", "patch", "options", "head", "route", "api_route"}
SQLALCHEMY_BASES = {"Base", "DeclarativeBase", "Model", "db.Model", "SQLModel"}
SQL_TABLE_HINT_RE = re.compile(
    r"\b(?:FROM|INTO|UPDATE|JOIN|CREATE\s+TABLE(?:\s+IF\s+NOT\s+EXISTS)?|ALTER\s+TABLE|DROP\s+TABLE(?:\s+IF\s+EXISTS)?)\s+[`\"']?([a-zA-Z_][a-zA-Z0-9_]*)[`\"']?",
    re.IGNORECASE,
)
SQL_STOPWORDS = {"select", "where", "values", "set", "table", "if", "not", "exists", "and", "or", "as"}
REQUEST_SOURCES = {
    "request.json",
    "request.form",
    "request.args",
    "request.values",
    "request.files",
    "request.data",
    "request.headers",
    "request.query_params",
}
RESPONSE_JSON_CALLS = ("jsonify", "jsonresponse")
ROUTE_PARAM_RE = re.compile(r"<(?:[^:>]+:)?([^>]+)>|\{([^}]+)\}")
INIT_CALL_NAMES = {
    "Flask",
    "FastAPI",
    "APIRouter",
    "Blueprint",
    "CORS",
    "CORSMiddleware",
    "load_dotenv",
    "basicConfig",
    "create_all",
    "create_app",
    "create_engine",
    "sessionmaker",
    "SQLAlchemy",
    "init_db",
    "init_app",
    "initialize_database",
    "add_middleware",
    "register_blueprint",
    "include_router",
    "mount",
    "run",
    "serve",
    "connect",
}
CONFIG_NAME_RE = re.compile(
    r"^(?:.*_)?(?:DB|DB_FILE|DATABASE|URL|URI|ENDPOINT|HOST|PORT|MODEL|TIMEOUT|ENV|CORS)(?:_.*)?$"
)


def _is_main_guard(node: ast.stmt) -> bool:
    """Return True if *node* is an `if __name__ == '__main__':` block."""
    if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
        return False
    if len(node.test.ops) != 1 or not isinstance(node.test.ops[0], ast.Eq) or len(node.test.comparators) != 1:
        return False
    left_name = isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__"
    right_name = isinstance(node.test.comparators[0], ast.Name) and node.test.comparators[0].id == "__name__"
    left_main = _const_str(node.test.left) == "__main__"
    right_main = _const_str(node.test.comparators[0]) == "__main__"
    return (left_name and right_main) or (right_name and left_main)


def _unparse(node: ast.AST | None) -> str:
    if node is None:
        return ""
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def _const_str(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _const_or_template_str(node: ast.AST | None) -> str | None:
    s = _const_str(node)
    if s is not None:
        return s
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for val in node.values:
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                parts.append(val.value)
            else:
                parts.append(" _param_ ")
        return "".join(parts)
    return None


def _extract_dict_keys(node: ast.AST | None, local_dict_keys: dict[str, set[str]]) -> list[str]:
    if node is None:
        return []
    if isinstance(node, ast.Dict):
        keys: list[str] = []
        for k in node.keys:
            ks = _const_str(k)
            if ks:
                keys.append(ks)
        return keys
    if isinstance(node, ast.Name) and node.id in local_dict_keys:
        return sorted(local_dict_keys[node.id])
    if isinstance(node, ast.Call):
        cname = _unparse(node.func).split(".")[-1]
        if cname == "dict":
            return [kw.arg for kw in node.keywords if kw.arg]
    return []


class _CallAndEffectVisitor(ast.NodeVisitor):
    """Collects calls, DB table interactions, request/response schemas, and side-effect markers."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []
        self.side_effects: set[str] = set()
        self.sql_tables: list[tuple[str, int]] = []
        self.model_refs: list[tuple[str, int]] = []
        self.external_urls: list[tuple[str, str, int]] = []
        self.dynamic_imports: list[dict[str, Any]] = []
        self.runtime_paths: list[dict[str, Any]] = []
        self.request_parsing: set[str] = set()
        self.request_fields: set[str] = set()
        self.request_vars: set[str] = set()
        self.response_keys: set[str] = set()
        self.response_formats: set[str] = set()
        self.status_codes: set[int] = set()
        self.local_str_vars: dict[str, str] = {}
        self.local_dict_keys: dict[str, set[str]] = {}

    def _record_sql_tables(self, sql_str: str | None, lineno: int) -> None:
        if not sql_str:
            return
        for m in SQL_TABLE_HINT_RE.finditer(sql_str):
            tbl = m.group(1)
            if tbl.lower() not in SQL_STOPWORDS:
                self.sql_tables.append((tbl, lineno))

    def _is_request_expr(self, node: ast.AST | None) -> str | None:
        if node is None:
            return None
        expr = _unparse(node)
        if expr in REQUEST_SOURCES:
            return expr
        if isinstance(node, ast.Name) and node.id in self.request_vars:
            return expr
        if isinstance(node, ast.BoolOp) and any(self._is_request_expr(v) for v in node.values):
            return expr
        if isinstance(node, ast.Call):
            cname = _unparse(node.func).lower()
            if cname in ("request.get_json", "request.json", "request.form", "request.args"):
                return cname
        if isinstance(node, ast.Await):
            return self._is_request_expr(node.value)
        return None

    def _inspect_response_expr(self, node: ast.AST | None) -> None:
        if node is None:
            return
        if isinstance(node, ast.Dict):
            keys = _extract_dict_keys(node, self.local_dict_keys)
            if keys:
                self.response_keys.update(keys)
                self.response_formats.add("json")
            return
        if isinstance(node, ast.Name) and node.id in self.local_dict_keys:
            keys = self.local_dict_keys[node.id]
            if keys:
                self.response_keys.update(keys)
                self.response_formats.add("json")
            return
        if isinstance(node, ast.Call):
            lower = _unparse(node.func).lower()
            base = lower.split(".")[-1]
            if base in RESPONSE_JSON_CALLS or base == "make_response":
                self.response_formats.add("json" if base in RESPONSE_JSON_CALLS else "http_response")
                for kw in node.keywords:
                    if kw.arg == "status_code" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, int):
                        self.status_codes.add(kw.value.value)
                    elif kw.arg == "content":
                        self.response_keys.update(_extract_dict_keys(kw.value, self.local_dict_keys))
                    elif base == "jsonify" and kw.arg:
                        self.response_keys.add(kw.arg)
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, int) and 100 <= arg.value <= 599:
                        self.status_codes.add(arg.value)
                    else:
                        keys = _extract_dict_keys(arg, self.local_dict_keys)
                        if keys:
                            self.response_keys.update(keys)
                            self.response_formats.add("json")
            elif base == "render_template":
                self.response_formats.add("html")

    def visit_Assign(self, node: ast.Assign) -> None:
        # Track request payload aliases (`data = request.json or {}`), local dicts, and SQL query vars.
        req_marker = self._is_request_expr(node.value)
        str_val = _const_or_template_str(node.value)
        dict_keys = _extract_dict_keys(node.value, self.local_dict_keys)
        for tgt in node.targets:
            if isinstance(tgt, ast.Name):
                if req_marker:
                    self.request_vars.add(tgt.id)
                    self.request_parsing.add(req_marker)
                if str_val:
                    self.local_str_vars[tgt.id] = str_val
                if dict_keys:
                    self.local_dict_keys.setdefault(tgt.id, set()).update(dict_keys)
            elif isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
                k = _const_str(tgt.slice)
                if k:
                    self.local_dict_keys.setdefault(tgt.value.id, set()).add(k)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if isinstance(node.target, ast.Name) and node.value is not None:
            if self._is_request_expr(node.value):
                self.request_vars.add(node.target.id)
            str_val = _const_or_template_str(node.value)
            if str_val:
                self.local_str_vars[node.target.id] = str_val
            dict_keys = _extract_dict_keys(node.value, self.local_dict_keys)
            if dict_keys:
                self.local_dict_keys.setdefault(node.target.id, set()).update(dict_keys)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        expr = _unparse(node)
        if expr in REQUEST_SOURCES:
            self.request_parsing.add(expr)
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if self._is_request_expr(node.value):
            k = _const_str(node.slice)
            if k:
                self.request_fields.add(k)
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return) -> None:
        if node.value is not None:
            expr = node.value
            if isinstance(expr, ast.Tuple) and len(expr.elts) >= 2:
                status_node = expr.elts[1]
                if isinstance(status_node, ast.Constant) and isinstance(status_node.value, int) and 100 <= status_node.value <= 599:
                    self.status_codes.add(status_node.value)
                self._inspect_response_expr(expr.elts[0])
            else:
                self._inspect_response_expr(expr)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        name = _unparse(node.func)
        lineno = getattr(node, "lineno", 1)
        if name:
            self.calls.append((name, lineno))
            lower = name.lower()
            if any(
                tok in lower
                for tok in (".commit", ".add", ".delete", ".flush", ".execute", ".scalars", ".query", "sqlite3.connect", "create_engine")
            ):
                self.side_effects.add("database_io")
            if any(tok in lower for tok in ("open(", "write_text", "write_bytes", ".unlink", "shutil.")):
                self.side_effects.add("filesystem_io")
            if name == "__import__" or name.endswith("import_module"):
                mod_arg = node.args[0] if node.args else None
                const_mod = _const_str(mod_arg)
                self.dynamic_imports.append(
                    {
                        "call": name,
                        "target": const_mod or _unparse(mod_arg)[:120],
                        "is_dynamic": const_mod is None,
                        "line": lineno,
                    }
                )
            elif name in ("open", "Path", "pathlib.Path") and node.args:
                p_arg = node.args[0]
                const_p = _const_or_template_str(p_arg)
                if const_p and ("/" in const_p or "." in const_p) and not const_p.startswith(("http://", "https://")):
                    self.runtime_paths.append(
                        {
                            "call": name,
                            "path": const_p[:160],
                            "is_dynamic": isinstance(p_arg, ast.JoinedStr),
                            "line": lineno,
                        }
                    )
                elif const_p is None:
                    self.runtime_paths.append(
                        {
                            "call": name,
                            "path": _unparse(p_arg)[:120],
                            "is_dynamic": True,
                            "line": lineno,
                        }
                    )
            if any(tok in lower for tok in ("requests.", "httpx.", "urllib.", "aiohttp.")):
                self.side_effects.add("outbound_http")
                url_node = node.args[0] if node.args else next((kw.value for kw in node.keywords if kw.arg == "url"), None)
                if url_node is not None:
                    ext_url = _const_or_template_str(url_node) or _unparse(url_node)
                    if ext_url:
                        self.external_urls.append((name, ext_url[:200], lineno))
            if lower in ("request.get_json", "flask.request.get_json") or lower.endswith(".get_json"):
                self.request_parsing.add("request.get_json")
            if isinstance(node.func, ast.Attribute) and node.func.attr == "get" and node.args:
                if self._is_request_expr(node.func.value):
                    k = _const_str(node.args[0])
                    if k:
                        self.request_fields.add(k)
            if lower.split(".")[-1] in RESPONSE_JSON_CALLS or lower.split(".")[-1] in ("make_response", "render_template", "abort"):
                self._inspect_response_expr(node)
                if lower.split(".")[-1] == "abort" and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, int):
                    self.status_codes.add(node.args[0].value)
            if any(tok in lower for tok in ("select(", "insert(", "update(", "delete(")) and node.args:
                arg0 = _unparse(node.args[0])
                if arg0 and arg0[0].isupper() and arg0.isidentifier():
                    self.model_refs.append((arg0, lineno))
            if ".query" in lower and node.args:
                arg0 = _unparse(node.args[0])
                if arg0 and arg0[0].isupper() and arg0.isidentifier():
                    self.model_refs.append((arg0, lineno))
            if ".execute" in lower and node.args:
                sql_str = _const_or_template_str(node.args[0])
                if sql_str is None and isinstance(node.args[0], ast.Name):
                    sql_str = self.local_str_vars.get(node.args[0].id)
                self._record_sql_tables(sql_str, lineno)
        self.generic_visit(node)

    def visit_Raise(self, node: ast.Raise) -> None:
        self.side_effects.add("raises_exception")
        self.generic_visit(node)


class PythonExtractor(BaseExtractor):
    supported_languages = ("python",)
    extractor_name = "python_ast"
    extractor_version = "2.0.0"

    def extract(self, scanned_file: ScannedFile) -> ExtractionResult:
        lines = self.read_text(scanned_file.abs_path)
        source = "\n".join(lines)
        try:
            tree = ast.parse(source, filename=scanned_file.rel_path)
        except SyntaxError as exc:
            return self._fallback_extract(scanned_file, lines, f"Python syntax error at line {exc.lineno}: {exc.msg}")

        imports: list[dict[str, Any]] = []
        exports: list[str] = []
        symbols: list[ExtractedSymbol] = []
        edges: list[ExtractedEdge] = []
        warnings: list[str] = []
        router_prefixes: dict[str, str] = {}
        router_registrations: list[dict[str, Any]] = []
        app_instances: list[dict[str, Any]] = []
        config_refs: list[dict[str, Any]] = []
        startup_hooks: list[dict[str, Any]] = []
        lifespan_fn_names: set[str] = set()
        dynamic_imports: list[dict[str, Any]] = []
        runtime_paths: list[dict[str, Any]] = []
        cors_enabled = False
        server_bind: dict[str, Any] | None = None
        has_main = False

        # Collect imports and __all__ from module body
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append({"module": alias.name, "names": [], "level": 0, "line": node.lineno})
                    edges.append(
                        ExtractedEdge(
                            source_id=f"file::{scanned_file.rel_path}",
                            target_id=f"module::{alias.name}",
                            edge_type="imports",
                            status="verified",
                            confidence=1.0,
                            evidence=EvidenceRef(
                                file_path=scanned_file.rel_path,
                                line_start=node.lineno,
                                line_end=node.end_lineno or node.lineno,
                                source_hash=scanned_file.sha256,
                                snippet=self.snippet(lines, node.lineno, node.lineno),
                            ),
                        )
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                names = [a.name for a in node.names]
                imports.append({"module": mod, "names": names, "level": node.level, "line": node.lineno})
                target_mod = ("." * node.level) + mod
                edges.append(
                    ExtractedEdge(
                        source_id=f"file::{scanned_file.rel_path}",
                        target_id=f"module::{target_mod}",
                        edge_type="imports",
                        status="verified",
                        confidence=1.0,
                        evidence=EvidenceRef(
                            file_path=scanned_file.rel_path,
                            line_start=node.lineno,
                            line_end=node.end_lineno or node.lineno,
                            source_hash=scanned_file.sha256,
                            snippet=self.snippet(lines, node.lineno, node.lineno),
                        ),
                        metadata={"names": names, "level": node.level},
                    )
                )
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "__all__" and isinstance(node.value, (ast.List, ast.Tuple)):
                        for el in node.value.elts:
                            s = _const_str(el)
                            if s:
                                exports.append(s)
                    elif isinstance(tgt, ast.Name) and CONFIG_NAME_RE.match(tgt.id) and isinstance(node.value, ast.Constant):
                        if isinstance(node.value.value, (str, int, float, bool)):
                            config_refs.append(
                                {
                                    "name": tgt.id,
                                    "value": str(node.value.value)[:120],
                                    "kind": "module_constant",
                                    "line": node.lineno,
                                }
                            )

        # Scan full AST for router definitions, app instances, Blueprint/APIRouter mounts, CORS, and server bind settings
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                call_name = _unparse(node.value.func)
                base_call = call_name.split(".")[-1]
                if call_name.endswith(("APIRouter", "Blueprint")):
                    for kw in node.value.keywords:
                        if kw.arg in ("prefix", "url_prefix"):
                            pref = _const_str(kw.value)
                            if pref:
                                for tgt in node.targets:
                                    if isinstance(tgt, ast.Name):
                                        router_prefixes[tgt.id] = pref
                elif base_call in ("Flask", "FastAPI"):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            app_instances.append(
                                {"var": tgt.id, "framework": base_call.lower(), "line": getattr(node, "lineno", 1)}
                            )
                    for kw in node.value.keywords:
                        if kw.arg == "lifespan" and isinstance(kw.value, ast.Name):
                            lifespan_fn_names.add(kw.value.id)
            elif isinstance(node, ast.Call):
                call_name = _unparse(node.func)
                attr = node.func.attr if isinstance(node.func, ast.Attribute) else call_name.split(".")[-1]
                if attr in ("register_blueprint", "include_router") and node.args:
                    app_name = _unparse(node.func.value) if isinstance(node.func, ast.Attribute) else ""
                    router_ref = _unparse(node.args[0])
                    mount_prefix = ""
                    for kw in node.keywords:
                        if kw.arg in ("url_prefix", "prefix"):
                            mount_prefix = _const_str(kw.value) or ""
                    router_registrations.append(
                        {
                            "app": app_name,
                            "router": router_ref,
                            "prefix": mount_prefix,
                            "kind": "flask_blueprint" if attr == "register_blueprint" else "fastapi_router",
                            "line": getattr(node, "lineno", 1),
                        }
                    )
                elif call_name.endswith("CORS") or call_name.endswith("CORSMiddleware") or any(
                    _unparse(a).endswith("CORSMiddleware") for a in node.args
                ):
                    cors_enabled = True
                elif attr == "run":
                    host_val = None
                    port_val = None
                    for kw in node.keywords:
                        if kw.arg == "host":
                            host_val = _const_str(kw.value)
                        elif kw.arg == "port" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, int):
                            port_val = kw.value.value
                    if host_val is not None or port_val is not None:
                        server_bind = {"host": host_val, "port": port_val, "target": call_name, "line": getattr(node, "lineno", 1)}
                elif attr in ("load_dotenv", "getenv", "basicConfig") or call_name.startswith("os.environ"):
                    cfg_arg = _const_str(node.args[0]) if node.args else ""
                    config_refs.append({"name": cfg_arg or call_name, "kind": attr, "line": getattr(node, "lineno", 1)})

        def emit_visitor_edges(owner_id: str, owner_name: str, visitor: _CallAndEffectVisitor) -> None:
            seen_calls: set[str] = set()
            for call_name, call_line in visitor.calls:
                base_call = call_name.split("(")[0]
                if base_call in seen_calls:
                    continue
                seen_calls.add(base_call)
                edges.append(
                    ExtractedEdge(
                        source_id=owner_id,
                        target_id=f"call::{base_call}",
                        edge_type="calls",
                        status="verified",
                        confidence=0.95,
                        evidence=EvidenceRef(
                            file_path=scanned_file.rel_path,
                            line_start=call_line,
                            line_end=call_line,
                            symbol_name=owner_name,
                            source_hash=scanned_file.sha256,
                            snippet=self.snippet(lines, call_line, call_line),
                        ),
                    )
                )

            for table_name, tline in visitor.sql_tables:
                edges.append(
                    ExtractedEdge(
                        source_id=owner_id,
                        target_id=f"sql_table::{table_name.lower()}",
                        edge_type="interacts_with_table",
                        status="verified",
                        confidence=0.95,
                        evidence=EvidenceRef(
                            file_path=scanned_file.rel_path,
                            line_start=tline,
                            line_end=tline,
                            symbol_name=owner_name,
                            source_hash=scanned_file.sha256,
                            snippet=self.snippet(lines, tline, tline),
                        ),
                    )
                )

            for model_name, mline in visitor.model_refs:
                edges.append(
                    ExtractedEdge(
                        source_id=owner_id,
                        target_id=f"model_ref::{model_name}",
                        edge_type="interacts_with_model",
                        status="verified",
                        confidence=0.9,
                        evidence=EvidenceRef(
                            file_path=scanned_file.rel_path,
                            line_start=mline,
                            line_end=mline,
                            symbol_name=owner_name,
                            source_hash=scanned_file.sha256,
                            snippet=self.snippet(lines, mline, mline),
                        ),
                    )
                )

            dynamic_imports.extend(visitor.dynamic_imports)
            runtime_paths.extend(visitor.runtime_paths)

            seen_ext: set[tuple[str, int]] = set()
            for cname, ext_url, eline in visitor.external_urls:
                if (ext_url, eline) in seen_ext:
                    continue
                seen_ext.add((ext_url, eline))
                edges.append(
                    ExtractedEdge(
                        source_id=owner_id,
                        target_id=f"external_url::{ext_url}",
                        edge_type="calls_external_api",
                        status="verified",
                        confidence=0.95,
                        evidence=EvidenceRef(
                            file_path=scanned_file.rel_path,
                            line_start=eline,
                            line_end=eline,
                            symbol_name=owner_name,
                            source_hash=scanned_file.sha256,
                            snippet=self.snippet(lines, eline, eline),
                        ),
                        metadata={"client": cname, "url": ext_url, "line": eline},
                    )
                )

        def process_function(
            fn: ast.FunctionDef | ast.AsyncFunctionDef,
            class_name: str | None = None,
            is_test_class: bool = False,
            parent_qname: str | None = None,
        ) -> None:
            qname = f"{parent_qname}.{fn.name}" if parent_qname else (f"{class_name}.{fn.name}" if class_name else fn.name)
            is_test = fn.name.startswith("test_") or is_test_class
            kind = "test_case" if is_test else ("method" if class_name else "function")
            line_start = fn.lineno
            line_end = fn.end_lineno or fn.lineno
            args = [a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs]
            ret = _unparse(fn.returns)
            decs = [_unparse(d) for d in fn.decorator_list]
            doc = ast.get_docstring(fn) or ""

            lifecycle_hook: str | None = "lifespan" if fn.name in lifespan_fn_names else None
            for dec_node in fn.decorator_list:
                d_txt = _unparse(dec_node).lower()
                if "on_event('startup')" in d_txt or 'on_event("startup")' in d_txt or "before_first_request" in d_txt:
                    lifecycle_hook = "startup"
                elif "on_event('shutdown')" in d_txt or 'on_event("shutdown")' in d_txt:
                    lifecycle_hook = "shutdown"
                elif "asynccontextmanager" in d_txt and fn.name == "lifespan":
                    lifecycle_hook = "lifespan"
            if lifecycle_hook:
                startup_hooks.append({"name": qname, "kind": lifecycle_hook, "line": line_start})

            visitor = _CallAndEffectVisitor()
            visitor.visit(fn)

            sig_prefix = "async def" if isinstance(fn, ast.AsyncFunctionDef) else "def"
            sig = f"{sig_prefix} {qname}({', '.join(args)})" + (f" -> {ret}" if ret else "")

            sym_id = self.make_symbol_id(scanned_file.rel_path, kind, qname, line_start)
            fn_meta: dict[str, Any] = {
                "calls": sorted({c for c, _ in visitor.calls}),
                "side_effects": sorted(visitor.side_effects),
                "is_async": isinstance(fn, ast.AsyncFunctionDef),
                "request_parsing": sorted(visitor.request_parsing),
                "request_fields": sorted(visitor.request_fields),
                "response_keys": sorted(visitor.response_keys),
                "response_formats": sorted(visitor.response_formats),
                "status_codes": sorted(visitor.status_codes),
            }
            if visitor.external_urls:
                fn_meta["external_urls"] = sorted({u for _, u, _ in visitor.external_urls})
            if lifecycle_hook:
                fn_meta["lifecycle_hook"] = lifecycle_hook

            symbols.append(
                ExtractedSymbol(
                    symbol_id=sym_id,
                    name=fn.name,
                    qualified_name=qname,
                    kind=kind,
                    language="python",
                    file_path=scanned_file.rel_path,
                    line_start=line_start,
                    line_end=line_end,
                    signature=sig,
                    docstring=doc,
                    inputs=args,
                    outputs=ret or "unspecified",
                    decorators=decs,
                    metadata=fn_meta,
                    extraction_method="python_ast",
                )
            )

            emit_visitor_edges(sym_id, qname, visitor)

            # API route decorators (FastAPI / Flask)
            for dec_node in fn.decorator_list:
                if isinstance(dec_node, ast.Call) and isinstance(dec_node.func, ast.Attribute):
                    attr = dec_node.func.attr.lower()
                    obj_name = _unparse(dec_node.func.value)
                    if attr in ROUTE_DECORATORS:
                        raw_path = _const_str(dec_node.args[0]) if dec_node.args else "/"
                        if raw_path is None:
                            raw_path = "/"
                        prefix = router_prefixes.get(obj_name, "")
                        full_path = f"{prefix.rstrip('/')}/{raw_path.lstrip('/')}" if prefix else raw_path
                        if not full_path.startswith("/"):
                            full_path = "/" + full_path
                        methods = [attr.upper()] if attr not in ("route", "api_route") else ["GET"]
                        for kw in dec_node.keywords:
                            if kw.arg == "methods" and isinstance(kw.value, (ast.List, ast.Tuple)):
                                parsed_m = [_const_str(m) for m in kw.value.elts]
                                methods = [m.upper() for m in parsed_m if m] or methods
                        route_label = f"{','.join(methods)} {full_path}"
                        route_id = self.make_symbol_id(scanned_file.rel_path, "api_route", route_label, dec_node.lineno)
                        path_params = [p1 or p2 for p1, p2 in ROUTE_PARAM_RE.findall(full_path) if (p1 or p2)]
                        symbols.append(
                            ExtractedSymbol(
                                symbol_id=route_id,
                                name=route_label,
                                qualified_name=route_label,
                                kind="api_route",
                                language="python",
                                file_path=scanned_file.rel_path,
                                line_start=dec_node.lineno,
                                line_end=line_end,
                                signature=f"{route_label} -> {qname}",
                                docstring=doc,
                                metadata={
                                    "path": full_path,
                                    "methods": methods,
                                    "handler": qname,
                                    "router": obj_name,
                                    "router_prefix": prefix,
                                    "path_params": path_params,
                                    "request_parsing": sorted(visitor.request_parsing),
                                    "request_fields": sorted(visitor.request_fields),
                                    "response_keys": sorted(visitor.response_keys),
                                    "response_formats": sorted(visitor.response_formats),
                                    "status_codes": sorted(visitor.status_codes),
                                },
                                extraction_method="python_ast",
                            )
                        )
                        edges.append(
                            ExtractedEdge(
                                source_id=route_id,
                                target_id=sym_id,
                                edge_type="routes_to",
                                status="verified",
                                confidence=1.0,
                                evidence=EvidenceRef(
                                    file_path=scanned_file.rel_path,
                                    line_start=dec_node.lineno,
                                    line_end=fn.lineno,
                                    symbol_name=route_label,
                                    source_hash=scanned_file.sha256,
                                    snippet=self.snippet(lines, dec_node.lineno, fn.lineno),
                                ),
                            )
                        )

            # Recurse into nested functions (e.g., FastAPI/Flask factory pattern inside create_app)
            for stmt in fn.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    process_function(stmt, class_name=None, is_test_class=is_test_class, parent_qname=qname)

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                process_function(node)
                if not node.name.startswith("_") and node.name not in exports:
                    exports.append(node.name)
            elif isinstance(node, ast.ClassDef):
                bases = [_unparse(b) for b in node.bases]
                doc = ast.get_docstring(node) or ""
                is_test_cls = node.name.startswith("Test")
                table_name: str | None = None
                columns: list[str] = []
                fk_targets: list[tuple[str, int]] = []

                for stmt in node.body:
                    if isinstance(stmt, ast.Assign):
                        for t in stmt.targets:
                            if isinstance(t, ast.Name) and t.id == "__tablename__":
                                table_name = _const_str(stmt.value)
                            elif isinstance(t, ast.Name):
                                val_src = _unparse(stmt.value)
                                if "Column(" in val_src or "mapped_column(" in val_src or "Field(" in val_src:
                                    columns.append(t.id)
                                    fk_m = re.search(r"ForeignKey\(\s*['\"]([^'\"]+)['\"]", val_src)
                                    if fk_m:
                                        fk_targets.append((fk_m.group(1), stmt.lineno))
                    elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                        val_src = _unparse(stmt.value) if stmt.value else ""
                        if "mapped_column(" in val_src or "Mapped[" in _unparse(stmt.annotation):
                            columns.append(stmt.target.id)
                            fk_m = re.search(r"ForeignKey\(\s*['\"]([^'\"]+)['\"]", val_src)
                            if fk_m:
                                fk_targets.append((fk_m.group(1), stmt.lineno))

                is_db_model = bool(table_name) or any(b in SQLALCHEMY_BASES or b.endswith(".Model") for b in bases)
                cls_kind = "db_model" if is_db_model else "class"
                cls_id = self.make_symbol_id(scanned_file.rel_path, cls_kind, node.name, node.lineno)
                symbols.append(
                    ExtractedSymbol(
                        symbol_id=cls_id,
                        name=node.name,
                        qualified_name=node.name,
                        kind=cls_kind,
                        language="python",
                        file_path=scanned_file.rel_path,
                        line_start=node.lineno,
                        line_end=node.end_lineno or node.lineno,
                        signature=f"class {node.name}({', '.join(bases)})" if bases else f"class {node.name}",
                        docstring=doc,
                        metadata={"bases": bases, "tablename": table_name, "columns": columns},
                        extraction_method="python_ast",
                    )
                )
                if not node.name.startswith("_") and node.name not in exports:
                    exports.append(node.name)

                if is_db_model:
                    tbl = (table_name or node.name).lower()
                    edges.append(
                        ExtractedEdge(
                            source_id=cls_id,
                            target_id=f"sql_table::{tbl}",
                            edge_type="interacts_with_table",
                            status="verified",
                            confidence=1.0,
                            evidence=EvidenceRef(
                                file_path=scanned_file.rel_path,
                                line_start=node.lineno,
                                line_end=node.end_lineno or node.lineno,
                                symbol_name=node.name,
                                source_hash=scanned_file.sha256,
                                snippet=self.snippet(lines, node.lineno, min(node.lineno + 3, node.end_lineno or node.lineno)),
                            ),
                        )
                    )
                    for fk, fk_line in fk_targets:
                        fk_table = fk.split(".")[0].lower()
                        edges.append(
                            ExtractedEdge(
                                source_id=cls_id,
                                target_id=f"sql_table::{fk_table}",
                                edge_type="foreign_key",
                                status="verified",
                                confidence=1.0,
                                evidence=EvidenceRef(
                                    file_path=scanned_file.rel_path,
                                    line_start=fk_line,
                                    line_end=fk_line,
                                    symbol_name=node.name,
                                    source_hash=scanned_file.sha256,
                                    snippet=self.snippet(lines, fk_line, fk_line),
                                ),
                            )
                        )

                for stmt in node.body:
                    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        process_function(stmt, class_name=node.name, is_test_class=is_test_cls)
            elif _is_main_guard(node):
                has_main = True
                main_visitor = _CallAndEffectVisitor()
                for stmt in node.body:
                    main_visitor.visit(stmt)
                line_start = node.lineno
                line_end = node.end_lineno or node.lineno
                main_id = self.make_symbol_id(scanned_file.rel_path, "entry_point", "__main__", line_start)
                main_bind = (
                    server_bind
                    if server_bind and line_start <= int(server_bind.get("line", 0)) <= line_end
                    else None
                )
                main_meta: dict[str, Any] = {
                    "entry_kind": "python_main",
                    "calls": sorted({c for c, _ in main_visitor.calls}),
                    "side_effects": sorted(main_visitor.side_effects),
                }
                if main_bind:
                    main_meta["server_bind"] = main_bind
                if main_visitor.external_urls:
                    main_meta["external_urls"] = sorted({u for _, u, _ in main_visitor.external_urls})
                symbols.append(
                    ExtractedSymbol(
                        symbol_id=main_id,
                        name="__main__",
                        qualified_name=f"__main__:{scanned_file.rel_path}",
                        kind="entry_point",
                        language="python",
                        file_path=scanned_file.rel_path,
                        line_start=line_start,
                        line_end=line_end,
                        signature='if __name__ == "__main__":',
                        docstring="",
                        metadata=main_meta,
                        extraction_method="python_ast",
                    )
                )
                emit_visitor_edges(main_id, "__main__", main_visitor)

        # Capture meaningful module-level framework/server/config initialization outside defs and __main__
        top_init_nodes = [
            stmt
            for stmt in tree.body
            if not isinstance(stmt, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and not _is_main_guard(stmt)
        ]
        if top_init_nodes:
            init_visitor = _CallAndEffectVisitor()
            for stmt in top_init_nodes:
                init_visitor.visit(stmt)
            init_matching_lines = [
                ln
                for c, ln in init_visitor.calls
                if c.split(".")[-1] in INIT_CALL_NAMES or c.split(".")[-1].startswith("initialize_")
            ]
            if init_matching_lines:
                init_start = min(init_matching_lines)
                init_end = max(init_matching_lines)
                init_id = self.make_symbol_id(scanned_file.rel_path, "entry_point", "module_init", init_start)
                symbols.append(
                    ExtractedSymbol(
                        symbol_id=init_id,
                        name="module_init",
                        qualified_name=f"module_init:{scanned_file.rel_path}",
                        kind="entry_point",
                        language="python",
                        file_path=scanned_file.rel_path,
                        line_start=init_start,
                        line_end=init_end,
                        signature=f"module initialization ({scanned_file.rel_path})",
                        docstring="",
                        metadata={
                            "entry_kind": "module_init",
                            "app_instances": app_instances,
                            "cors_enabled": cors_enabled,
                            "router_registrations": router_registrations,
                            "startup_hooks": startup_hooks,
                            "config_refs": config_refs,
                            "calls": sorted({c for c, _ in init_visitor.calls}),
                            "side_effects": sorted(init_visitor.side_effects),
                        },
                        extraction_method="python_ast",
                    )
                )
                emit_visitor_edges(init_id, "module_init", init_visitor)

        mod_doc = ast.get_docstring(tree) or ""
        purpose = mod_doc.splitlines()[0].strip() if mod_doc else f"Python module ({len(symbols)} symbols)"
        return ExtractionResult(
            file_path=scanned_file.rel_path,
            language="python",
            purpose_hint=purpose,
            extraction_method="python_ast",
            imports=imports,
            exports=exports,
            symbols=symbols,
            edges=edges,
            chunks=self.chunk_lines(scanned_file.rel_path, lines),
            warnings=warnings,
            metadata={
                "router_prefixes": router_prefixes,
                "router_registrations": router_registrations,
                "cors_enabled": cors_enabled,
                "server_bind": server_bind,
                "app_instances": app_instances,
                "config_refs": config_refs,
                "startup_hooks": startup_hooks,
                "has_main": has_main,
                "dynamic_imports": dynamic_imports,
                "runtime_paths": runtime_paths,
            },
        )

    def _fallback_extract(self, scanned_file: ScannedFile, lines: list[str], warning: str) -> ExtractionResult:
        symbols: list[ExtractedSymbol] = []
        for idx, ln in enumerate(lines, start=1):
            m = re.match(r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", ln)
            if m:
                name = m.group(1)
                symbols.append(
                    ExtractedSymbol(
                        symbol_id=self.make_symbol_id(scanned_file.rel_path, "function", name, idx),
                        name=name,
                        qualified_name=name,
                        kind="function",
                        language="python",
                        file_path=scanned_file.rel_path,
                        line_start=idx,
                        line_end=idx,
                        signature=ln.strip(),
                        extraction_method="fallback_regex",
                        status="inferred",
                    )
                )
            cm = re.match(r"^\s*class\s+([A-Za-z_][A-Za-z0-9_]*)", ln)
            if cm:
                name = cm.group(1)
                symbols.append(
                    ExtractedSymbol(
                        symbol_id=self.make_symbol_id(scanned_file.rel_path, "class", name, idx),
                        name=name,
                        qualified_name=name,
                        kind="class",
                        language="python",
                        file_path=scanned_file.rel_path,
                        line_start=idx,
                        line_end=idx,
                        signature=ln.strip(),
                        extraction_method="fallback_regex",
                        status="inferred",
                    )
                )
        return ExtractionResult(
            file_path=scanned_file.rel_path,
            language="python",
            purpose_hint="Python file (fallback regex extraction due to syntax error)",
            extraction_method="fallback_regex",
            symbols=symbols,
            chunks=self.chunk_lines(scanned_file.rel_path, lines),
            warnings=[warning],
        )
