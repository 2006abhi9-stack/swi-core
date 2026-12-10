"""Tree-sitter multi-language AST extractor for JS/JSX/TS/TSX, Java, C, and C++."""

from __future__ import annotations

import re
from typing import Any

import tree_sitter as ts
import tree_sitter_c as ts_c
import tree_sitter_cpp as ts_cpp
import tree_sitter_java as ts_java
import tree_sitter_javascript as ts_js
import tree_sitter_typescript as ts_ts

from swi.extractors.base import BaseExtractor
from swi.models import (
    EvidenceRef,
    ExtractedEdge,
    ExtractedSymbol,
    ExtractionResult,
    ScannedFile,
)

EXPRESS_ROUTE_METHODS = {"get", "post", "put", "delete", "patch", "use"}
SPRING_ROUTE_ANNOTATIONS = {
    "GetMapping": "GET",
    "PostMapping": "POST",
    "PutMapping": "PUT",
    "DeleteMapping": "DELETE",
    "PatchMapping": "PATCH",
    "RequestMapping": "REQUEST",
}
HTTP_METHODS_LOWER = {"get", "post", "put", "delete", "patch", "head", "options", "request"}
ASSET_EXT_RE = re.compile(r"\.(?:css|scss|less|png|jpe?g|gif|svg|ico|woff2?|ttf|eot|map)(?:$|\?)", re.IGNORECASE)
NON_HTTP_OBJECTS = {
    "console",
    "math",
    "json",
    "object",
    "array",
    "string",
    "number",
    "boolean",
    "date",
    "promise",
    "map",
    "set",
    "document",
    "window",
    "localstorage",
    "sessionstorage",
    "urlsearchparams",
    "synth",
    "recognition",
    "res",
    "resp",
    "response",
    "err",
    "error",
}


def _build_languages() -> dict[str, ts.Language]:
    return {
        "javascript": ts.Language(ts_js.language()),
        "jsx": ts.Language(ts_js.language()),
        "typescript": ts.Language(ts_ts.language_typescript()),
        "tsx": ts.Language(ts_ts.language_tsx()),
        "c": ts.Language(ts_c.language()),
        "cpp": ts.Language(ts_cpp.language()),
        "java": ts.Language(ts_java.language()),
    }


_LANGUAGES: dict[str, ts.Language] | None = None


def _get_language(lang: str) -> ts.Language:
    global _LANGUAGES
    if _LANGUAGES is None:
        _LANGUAGES = _build_languages()
    return _LANGUAGES[lang]


def _node_text(node: ts.Node | None) -> str:
    if node is None or node.text is None:
        return ""
    return node.text.decode("utf-8", errors="replace")


def _strip_quotes(val: str) -> str:
    val = val.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"', "`"):
        return val[1:-1]
    return val


def _walk(node: ts.Node):
    yield node
    for child in node.children:
        yield from _walk(child)


def _line_span(node: ts.Node) -> tuple[int, int]:
    return node.start_point[0] + 1, node.end_point[0] + 1


class TreeSitterCodeExtractor(BaseExtractor):
    supported_languages = ("javascript", "jsx", "typescript", "tsx", "c", "cpp", "java")
    extractor_name = "treesitter_code"
    extractor_version = "1.0.0"
    language_versions = {
        "javascript": "2.0.0",
        "jsx": "2.0.0",
        "typescript": "2.0.0",
        "tsx": "2.0.0",
        "c": "2.0.0",
        "cpp": "2.0.0",
        "java": "2.0.0",
    }

    def extract(self, scanned_file: ScannedFile) -> ExtractionResult:
        lang = scanned_file.language
        lines = self.read_text(scanned_file.abs_path)
        source_text = "\n".join(lines)
        return self._extract_from_source(scanned_file, lines, source_text, lang, line_offset=0, include_chunks=True)

    def extract_js_fragment(
        self,
        scanned_file: ScannedFile,
        host_lines: list[str],
        script_text: str,
        *,
        line_offset: int = 0,
        lang: str = "javascript",
    ) -> ExtractionResult:
        """Parse an embedded JS/TS snippet (e.g. HTML <script>) preserving host file line offsets."""
        return self._extract_from_source(
            scanned_file,
            host_lines,
            script_text,
            lang,
            line_offset=line_offset,
            include_chunks=False,
        )

    def _extract_from_source(
        self,
        scanned_file: ScannedFile,
        lines: list[str],
        source_text: str,
        lang: str,
        *,
        line_offset: int = 0,
        include_chunks: bool = True,
    ) -> ExtractionResult:
        source_bytes = source_text.encode("utf-8", errors="replace")

        try:
            parser = ts.Parser(_get_language(lang))
            tree = parser.parse(source_bytes)
        except Exception as exc:
            return ExtractionResult(
                file_path=scanned_file.rel_path,
                language=lang,
                purpose_hint=f"{lang} file (Tree-sitter unavailable: {exc})",
                extraction_method="fallback_regex",
                chunks=self.chunk_lines(scanned_file.rel_path, lines) if include_chunks else [],
                warnings=[f"Tree-sitter parse failed: {exc}"],
            )

        warnings: list[str] = []
        if tree.root_node.has_error:
            warnings.append("Tree-sitter reported syntax errors; partial AST extracted.")

        if lang in ("javascript", "jsx", "typescript", "tsx"):
            result = self._extract_js_ts(scanned_file, lines, tree.root_node, lang, line_offset=line_offset)
        elif lang == "java":
            result = self._extract_java(scanned_file, lines, tree.root_node)
        else:
            result = self._extract_c_cpp(scanned_file, lines, tree.root_node, lang)

        result.warnings.extend(warnings)
        if include_chunks:
            result.chunks = self.chunk_lines(scanned_file.rel_path, lines)
        return result

    # ------------------------------------------------------------------
    # JavaScript / JSX / TypeScript / TSX
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_js_url_expr(
        node: ts.Node | None,
        const_env: dict[str, str],
        param_names: set[str] | None = None,
    ) -> tuple[str | None, bool, str | None]:
        """Resolve literal, constant, template literal, or concatenated URL expression.

        Returns (resolved_url, is_dynamic, url_param_name).
        """
        if node is None:
            return None, False, None
        ntype = node.type
        if ntype == "parenthesized_expression" and node.named_child_count:
            return TreeSitterCodeExtractor._resolve_js_url_expr(node.named_children[0], const_env, param_names)
        if ntype == "string":
            return _strip_quotes(_node_text(node)), False, None
        if ntype == "identifier":
            ident = _node_text(node).strip()
            if ident in const_env:
                val = const_env[ident]
                return val, ("{}" in val), None
            if param_names and ident in param_names:
                return None, True, ident
            return None, True, None
        if ntype == "member_expression":
            full = _node_text(node).strip()
            if full in const_env:
                val = const_env[full]
                return val, ("{}" in val), None
            return None, True, None
        if ntype == "template_string":
            parts: list[str] = []
            is_dyn = False
            param_hit: str | None = None
            for ch in node.children:
                if ch.type == "string_fragment":
                    parts.append(_node_text(ch))
                elif ch.type == "template_substitution":
                    expr = ch.named_children[0] if ch.named_child_count else None
                    sub_val, sub_dyn, sub_param = TreeSitterCodeExtractor._resolve_js_url_expr(expr, const_env, param_names)
                    if sub_val is not None:
                        parts.append(sub_val)
                        is_dyn = is_dyn or sub_dyn
                    else:
                        parts.append("{}")
                        is_dyn = True
                        if sub_param and not param_hit:
                            param_hit = sub_param
            joined = "".join(parts)
            return (joined if joined else None), is_dyn, param_hit
        if ntype == "binary_expression":
            text = _node_text(node)
            if "+" not in text or node.named_child_count < 2:
                return None, True, None
            lval, ldyn, lparam = TreeSitterCodeExtractor._resolve_js_url_expr(node.named_children[0], const_env, param_names)
            rval, rdyn, rparam = TreeSitterCodeExtractor._resolve_js_url_expr(node.named_children[1], const_env, param_names)
            if lval is None and rval is None:
                return None, True, lparam or rparam
            lhs = lval if lval is not None else "{}"
            rhs = rval if rval is not None else "{}"
            return lhs + rhs, (ldyn or rdyn or lval is None or rval is None), lparam or rparam
        return None, True, None

    @staticmethod
    def _extract_js_object_props(obj_node: ts.Node | None, const_env: dict[str, str]) -> dict[str, Any]:
        """Extract static HTTP request options (method, url, baseURL, headers, body/data keys) from an object literal."""
        props: dict[str, Any] = {}
        if obj_node is None or obj_node.type != "object":
            return props
        for ch in obj_node.named_children:
            if ch.type != "pair":
                continue
            k_node = ch.child_by_field_name("key")
            v_node = ch.child_by_field_name("value")
            if k_node is None or v_node is None:
                continue
            key = _strip_quotes(_node_text(k_node)).lower()
            if key == "method":
                m_val, _, _ = TreeSitterCodeExtractor._resolve_js_url_expr(v_node, const_env)
                if m_val:
                    props["method"] = m_val.upper()
            elif key in ("url", "baseurl", "prefixurl"):
                u_val, u_dyn, u_param = TreeSitterCodeExtractor._resolve_js_url_expr(v_node, const_env)
                if u_val:
                    props[key] = u_val
                    props[f"{key}_dynamic"] = u_dyn
                else:
                    props[f"{key}_expr"] = _node_text(v_node).strip()
                    if u_param:
                        props[f"{key}_param"] = u_param
            elif key == "headers" and v_node.type == "object":
                hdrs: dict[str, str] = {}
                for hpair in v_node.named_children:
                    if hpair.type == "pair":
                        hk = _strip_quotes(_node_text(hpair.child_by_field_name("key")))
                        hv = _strip_quotes(_node_text(hpair.child_by_field_name("value")))
                        if hk:
                            hdrs[hk] = hv[:80]
                if hdrs:
                    props["headers"] = hdrs
            elif key in ("body", "data", "json"):
                fields = TreeSitterCodeExtractor._extract_payload_keys(v_node)
                if fields:
                    props["request_fields"] = fields
        return props

    @staticmethod
    def _extract_payload_keys(node: ts.Node | None) -> list[str]:
        keys: list[str] = []
        if node is None:
            return keys
        for sub in _walk(node):
            if sub.type == "object":
                for p in sub.named_children:
                    if p.type == "pair":
                        kn = p.child_by_field_name("key")
                        if kn:
                            ktxt = _strip_quotes(_node_text(kn))
                            if ktxt and ktxt not in keys:
                                keys.append(ktxt)
                    elif p.type == "shorthand_property_identifier":
                        ktxt = _node_text(p).strip()
                        if ktxt and ktxt not in keys:
                            keys.append(ktxt)
        return keys[:20]

    def _extract_js_ts(
        self,
        sf: ScannedFile,
        lines: list[str],
        root: ts.Node,
        lang: str,
        *,
        line_offset: int = 0,
    ) -> ExtractionResult:
        imports: list[dict[str, Any]] = []
        exports: list[str] = []
        symbols: list[ExtractedSymbol] = []
        edges: list[ExtractedEdge] = []
        const_env: dict[str, str] = {}
        http_clients: dict[str, dict[str, Any]] = {}
        xhr_vars: set[str] = set()
        recorded_api_call_spans: set[tuple[str, int]] = set()
        recorded_fn_nodes: set[int] = set()
        file_lifecycle_hooks: list[dict[str, Any]] = []
        file_event_listeners: list[dict[str, Any]] = []
        file_background_ops: list[dict[str, Any]] = []
        file_dynamic_imports: list[dict[str, Any]] = []

        def adj_span(node: ts.Node) -> tuple[int, int]:
            ls, le = _line_span(node)
            return ls + line_offset, le + line_offset

        def join_url(base: str, path: str) -> str:
            if not base:
                return path
            if path.startswith(("http://", "https://", "ws://", "wss://")):
                return path
            return f"{base.rstrip('/')}/{path.lstrip('/')}"

        def looks_like_endpoint(url: str | None) -> bool:
            if not url or len(url) < 1:
                return False
            if ASSET_EXT_RE.search(url):
                return False
            if url.startswith(("/", "http://", "https://", "ws://", "wss://")):
                return True
            if "{}/" in url and "/api" in url.lower():
                return True
            return False

        # First pass: gather module/script-level constants and axios.create / ky.create HTTP client instances
        for n in _walk(root):
            if n.type == "variable_declarator":
                vn = n.child_by_field_name("name")
                val_n = n.child_by_field_name("value")
                if vn and val_n and vn.type == "identifier":
                    vname = _node_text(vn).strip()
                    if val_n.type in ("string", "template_string", "binary_expression", "identifier", "member_expression"):
                        resolved, _, _ = self._resolve_js_url_expr(val_n, const_env)
                        if resolved and looks_like_endpoint(resolved):
                            const_env[vname] = resolved
                        elif resolved and resolved.startswith(("http://", "https://", "ws://", "wss://", "/")):
                            const_env[vname] = resolved
                    elif val_n.type == "call_expression":
                        fn_txt = _node_text(val_n.child_by_field_name("function")).strip()
                        if fn_txt in ("axios.create", "ky.create", "ky.extend"):
                            args_n = val_n.child_by_field_name("arguments")
                            if args_n and args_n.named_child_count >= 1:
                                cfg = self._extract_js_object_props(args_n.named_children[0], const_env)
                                base_url = cfg.get("baseurl") or cfg.get("prefixurl") or ""
                                base_url_expr = cfg.get("baseurl_expr") or cfg.get("prefixurl_expr") or ""
                                http_clients[vname] = {
                                    "kind": fn_txt.split(".")[0],
                                    "base_url": base_url,
                                    "base_url_expr": base_url_expr,
                                }
                    elif val_n.type == "new_expression":
                        ctor = _node_text(val_n.child_by_field_name("constructor")).strip()
                        if ctor == "XMLHttpRequest":
                            xhr_vars.add(vname)

        def collect_block_constants(body_node: ts.Node | None, local_env: dict[str, str], local_xhrs: set[str]) -> None:
            if body_node is None:
                return
            for n in _walk(body_node):
                if n.type == "variable_declarator":
                    vn = n.child_by_field_name("name")
                    val_n = n.child_by_field_name("value")
                    if vn and val_n and vn.type == "identifier":
                        vname = _node_text(vn).strip()
                        if val_n.type == "new_expression":
                            if _node_text(val_n.child_by_field_name("constructor")).strip() == "XMLHttpRequest":
                                local_xhrs.add(vname)
                        elif val_n.type in ("string", "template_string", "binary_expression"):
                            resolved, _, _ = self._resolve_js_url_expr(val_n, local_env)
                            if resolved:
                                local_env[vname] = resolved

        def detect_response_context(body_node: ts.Node | None, start_node: ts.Node) -> dict[str, Any]:
            """Find .json(), response payload fields, and UI updates inside enclosing async/then chain."""
            resp_fields: set[str] = set()
            resp_ops: set[str] = set()
            ui_handlers: list[str] = []
            if body_node is None:
                return {}

            # Inspect sibling/parent chained .then() calls from start_node (e.g., fetch(...).then(...).then(...))
            chain_root: ts.Node = start_node
            cur = start_node.parent
            while cur is not None:
                if cur.type in ("member_expression", "call_expression", "await_expression", "variable_declarator", "lexical_declaration"):
                    chain_root = cur
                    if cur.type in ("lexical_declaration", "expression_statement"):
                        break
                    cur = cur.parent
                else:
                    break

            for n in _walk(chain_root):
                if n.type == "call_expression":
                    ftxt = _node_text(n.child_by_field_name("function")).strip()
                    if ftxt.endswith(".json"):
                        resp_ops.add("response.json()")
                    elif ftxt.endswith(".text"):
                        resp_ops.add("response.text()")
                    elif ftxt == "JSON.parse":
                        resp_ops.add("JSON.parse()")
                    # Capture callbacks / UI updaters called in response chain
                    if ".then" in ftxt or ".catch" in ftxt:
                        pass
                    elif not ftxt.endswith((".json", ".text", ".sort", ".join", ".includes", ".trim")):
                        base_fn = ftxt.split(".")[-1]
                        if base_fn and ftxt != _node_text(start_node.child_by_field_name("function")).strip():
                            if base_fn not in ui_handlers and len(base_fn) >= 3:
                                ui_handlers.append(ftxt[:80])
                elif n.type == "member_expression":
                    obj_n = n.child_by_field_name("object")
                    prop_n = n.child_by_field_name("property")
                    if obj_n and prop_n and obj_n.type == "identifier":
                        oname = _node_text(obj_n).strip().lower()
                        pname = _node_text(prop_n).strip()
                        if oname in ("data", "res", "resp", "response", "result", "payload", "json"):
                            if pname not in ("json", "text", "then", "catch", "finally", "ok", "statusText", "headers"):
                                resp_fields.add(pname)
                            elif pname == "data":
                                resp_ops.add("axios.data")

            # Also scan enclosing body for DOM/React updates and common response param property accesses
            for n in _walk(body_node):
                if n.type == "call_expression":
                    ftxt = _node_text(n.child_by_field_name("function")).strip()
                    if any(
                        tok in ftxt
                        for tok in ("appendChild", "replaceChildren", "setState", "innerHTML", "addLog", "logAction", "speak", "render")
                    ):
                        if ftxt not in ui_handlers:
                            ui_handlers.append(ftxt[:80])
                elif n.type == "assignment_expression":
                    lhs = _node_text(n.child_by_field_name("left"))
                    if any(dom_p in lhs for dom_p in (".innerHTML", ".innerText", ".textContent", ".value")):
                        if lhs[:60] not in ui_handlers:
                            ui_handlers.append(lhs[:60])

            return {
                "response_fields": sorted(resp_fields)[:20],
                "response_ops": sorted(resp_ops),
                "response_handlers": ui_handlers[:12],
            }

        def record_api_call_edge(
            *,
            owner_id: str,
            owner_name: str,
            call_node: ts.Node,
            transport: str,
            method: str,
            method_explicit: bool,
            raw_url: str,
            resolved_url: str,
            is_dynamic: bool,
            headers: dict[str, str] | None = None,
            request_fields: list[str] | None = None,
            response_ctx: dict[str, Any] | None = None,
            api_targets_acc: list[str] | None = None,
        ) -> None:
            cl_s, cl_e = adj_span(call_node)
            span_key = (owner_id, cl_s)
            if span_key in recorded_api_call_spans:
                return
            recorded_api_call_spans.add(span_key)
            if api_targets_acc is not None:
                api_targets_acc.append(resolved_url)
            norm_target = f"{method} {resolved_url}" if method_explicit else resolved_url
            meta: dict[str, Any] = {
                "transport": transport,
                "method": method,
                "method_explicit": method_explicit,
                "raw_url": raw_url,
                "resolved_url": resolved_url,
                "is_dynamic_url": is_dynamic,
                "caller_symbol": owner_name,
                "line_start": cl_s,
                "line_end": cl_e,
            }
            if headers:
                meta["headers"] = headers
            if request_fields:
                meta["request_fields"] = request_fields
            if response_ctx:
                meta.update({k: v for k, v in response_ctx.items() if v})
            edges.append(
                ExtractedEdge(
                    source_id=owner_id,
                    target_id=f"api_url::{norm_target}",
                    edge_type="frontend_calls_api",
                    status="inferred" if is_dynamic else "verified",
                    confidence=0.82 if is_dynamic else 0.95,
                    evidence=EvidenceRef(
                        file_path=sf.rel_path,
                        line_start=cl_s,
                        line_end=cl_e,
                        symbol_name=owner_name,
                        source_hash=sf.sha256,
                        snippet=self.snippet(lines, cl_s, min(cl_s + 2, cl_e)),
                    ),
                    metadata=meta,
                )
            )

        def collect_calls(
            body_node: ts.Node | None,
            owner_id: str,
            owner_name: str,
            param_names: set[str] | None = None,
        ) -> tuple[list[str], bool, list[str], dict[str, Any]]:
            if body_node is None:
                return [], False, [], {}
            calls: list[str] = []
            seen: set[str] = set()
            has_jsx = False
            api_targets: list[str] = []
            local_env = dict(const_env)
            local_xhrs = set(xhr_vars)
            collect_block_constants(body_node, local_env, local_xhrs)

            param_usage_hints: list[dict[str, Any]] = []
            body_resp_fields: set[str] = set()
            body_resp_ops: set[str] = set()
            body_ui_updates: set[str] = set()
            local_hooks: list[dict[str, Any]] = []
            local_listeners: list[dict[str, Any]] = []
            local_bg_ops: list[dict[str, Any]] = []

            def add_edge_call(target_name: str, line_s: int, line_e: int, meta: list[dict[str, Any]] | None = None) -> None:
                if target_name not in seen or meta:
                    seen.add(target_name)
                    if target_name not in calls:
                        calls.append(target_name)
                    edges.append(
                        ExtractedEdge(
                            source_id=owner_id,
                            target_id=f"call::{target_name}",
                            edge_type="calls",
                            status="verified",
                            confidence=0.95,
                            evidence=EvidenceRef(
                                file_path=sf.rel_path,
                                line_start=line_s,
                                line_end=line_e,
                                symbol_name=owner_name,
                                source_hash=sf.sha256,
                                snippet=self.snippet(lines, line_s, line_s),
                            ),
                            metadata={"call_args": meta} if meta else {},
                        )
                    )

            def walk_direct(node: ts.Node) -> None:
                # Avoid attributing inner named nested function declarations' bodies to outer functions
                if node is not body_node and node.type in ("function_declaration", "class_declaration"):
                    return
                if node is not body_node and node.type == "variable_declarator":
                    val_child = node.child_by_field_name("value")
                    if val_child and val_child.type in ("arrow_function", "function_expression"):
                        return

                nonlocal has_jsx
                if node.type in ("jsx_element", "jsx_self_closing_element", "jsx_fragment"):
                    has_jsx = True
                elif node.type == "assignment_expression":
                    left_n = node.child_by_field_name("left")
                    right_n = node.child_by_field_name("right")
                    if left_n and left_n.type == "member_expression":
                        obj_n = left_n.child_by_field_name("object")
                        prop_n = left_n.child_by_field_name("property")
                        prop_name = _node_text(prop_n).strip() if prop_n else ""
                        if re.match(r"^on[a-z]{3,}$", prop_name):
                            as_s, as_e = adj_span(node)
                            obj_name = _node_text(obj_n).strip()[:60] if obj_n else ""
                            handler_name = (
                                _node_text(right_n).strip()[:60]
                                if right_n and right_n.type in ("identifier", "member_expression")
                                else "<inline>"
                            )
                            ev_entry = {
                                "target": obj_name,
                                "event": prop_name,
                                "handler": handler_name,
                                "owner": owner_name,
                                "line": as_s,
                            }
                            local_listeners.append(ev_entry)
                            file_event_listeners.append(ev_entry)
                            if prop_name in ("onload", "onvoiceschanged", "onready"):
                                local_hooks.append(ev_entry)
                                file_lifecycle_hooks.append(ev_entry)
                            if right_n and right_n.type == "identifier" and handler_name.isidentifier():
                                add_edge_call(handler_name, as_s, as_e)
                elif node.type in ("call_expression", "new_expression"):
                    is_new = node.type == "new_expression"
                    fn_node = node.child_by_field_name("constructor" if is_new else "function")
                    fn_text = _node_text(fn_node).strip()
                    args_node = node.child_by_field_name("arguments")
                    cl_s, cl_e = adj_span(node)
                    arg_list = list(args_node.named_children) if args_node else []

                    if is_new and (
                        fn_text in ("WebSocket", "Worker", "SharedWorker", "EventSource", "SpeechRecognition", "webkitSpeechRecognition")
                        or fn_text.endswith(("SpeechRecognition", "Worker", "WebSocket", "EventSource"))
                    ):
                        bg_entry = {"kind": fn_text.split(".")[-1], "owner": owner_name, "line": cl_s}
                        local_bg_ops.append(bg_entry)
                        file_background_ops.append(bg_entry)

                    if not is_new and fn_text:
                        short = fn_text.split("\n")[0][:100]
                        short_leaf = short.split(".")[-1]
                        call_args_meta: list[dict[str, Any]] = []
                        for idx_a, a_node in enumerate(arg_list[:3]):
                            if a_node.type in ("string", "template_string", "binary_expression", "identifier", "member_expression"):
                                u_res, u_dyn, u_param = self._resolve_js_url_expr(a_node, local_env, param_names)
                                if u_res or u_param:
                                    call_args_meta.append(
                                        {"index": idx_a, "value": u_res, "raw": _node_text(a_node)[:100], "dynamic": u_dyn, "param": u_param}
                                    )
                            elif a_node.type == "object":
                                obj_props = self._extract_js_object_props(a_node, local_env)
                                if obj_props:
                                    call_args_meta.append({"index": idx_a, "options": obj_props})

                        add_edge_call(short, cl_s, cl_e, call_args_meta or None)

                        if short in ("import", "require") and arg_list:
                            a0 = arg_list[0]
                            a0_str = _strip_quotes(_node_text(a0)) if a0.type == "string" else ""
                            if short == "require" and a0_str:
                                imports.append({"module": a0_str, "line": cl_s, "kind": "require"})
                                edges.append(
                                    ExtractedEdge(
                                        source_id=f"file::{sf.rel_path}",
                                        target_id=f"module::{a0_str}",
                                        edge_type="imports",
                                        status="verified",
                                        confidence=0.95,
                                        evidence=EvidenceRef(
                                            file_path=sf.rel_path,
                                            line_start=cl_s,
                                            line_end=cl_s,
                                            source_hash=sf.sha256,
                                            snippet=self.snippet(lines, cl_s, cl_s),
                                        ),
                                    )
                                )
                            else:
                                file_dynamic_imports.append(
                                    {
                                        "call": short,
                                        "target": a0_str or _node_text(a0).strip()[:120],
                                        "is_dynamic": not bool(a0_str),
                                        "line": cl_s,
                                    }
                                )

                        if short_leaf in ("setInterval", "setTimeout", "requestAnimationFrame"):
                            bg_entry = {"kind": short_leaf, "owner": owner_name, "line": cl_s}
                            local_bg_ops.append(bg_entry)
                            file_background_ops.append(bg_entry)
                        elif short_leaf == "addEventListener" and len(arg_list) >= 2:
                            ev_name = _strip_quotes(_node_text(arg_list[0]))
                            h_node = arg_list[1]
                            h_name = (
                                _node_text(h_node).strip()[:60]
                                if h_node.type in ("identifier", "member_expression")
                                else "<inline>"
                            )
                            obj_name = short.rsplit(".", 1)[0] if "." in short else "window"
                            ev_entry = {
                                "target": obj_name,
                                "event": ev_name,
                                "handler": h_name,
                                "owner": owner_name,
                                "line": cl_s,
                            }
                            local_listeners.append(ev_entry)
                            file_event_listeners.append(ev_entry)
                            if ev_name in ("DOMContentLoaded", "load", "voiceschanged", "beforeunload"):
                                local_hooks.append(ev_entry)
                                file_lifecycle_hooks.append(ev_entry)
                            if h_node.type == "identifier" and h_name.isidentifier():
                                add_edge_call(h_name, cl_s, cl_e)
                        elif short in ("ReactDOM.render", "createRoot", "ReactDOM.createRoot", "createApp") or short.endswith(
                            (".render", ".mount")
                        ):
                            hook_entry = {"target": short, "event": "app_mount", "handler": owner_name, "line": cl_s}
                            local_hooks.append(hook_entry)
                            file_lifecycle_hooks.append(hook_entry)
                        elif short.endswith(".listen"):
                            hook_entry = {
                                "target": short.rsplit(".", 1)[0],
                                "event": "server_listen",
                                "handler": owner_name,
                                "line": cl_s,
                            }
                            local_hooks.append(hook_entry)
                            file_lifecycle_hooks.append(hook_entry)

                    arg_nodes = list(args_node.named_children) if args_node else []

                    # A) new WebSocket(url) / io(url)
                    if (is_new and fn_text == "WebSocket") or (not is_new and fn_text in ("io", "io.connect")):
                        if arg_nodes:
                            u_val, u_dyn, u_param = self._resolve_js_url_expr(arg_nodes[0], local_env, param_names)
                            if u_val and looks_like_endpoint(u_val):
                                record_api_call_edge(
                                    owner_id=owner_id,
                                    owner_name=owner_name,
                                    call_node=node,
                                    transport="websocket" if fn_text == "WebSocket" else "socket_io",
                                    method="WS",
                                    method_explicit=True,
                                    raw_url=_node_text(arg_nodes[0]),
                                    resolved_url=u_val,
                                    is_dynamic=u_dyn,
                                    api_targets_acc=api_targets,
                                )
                            elif u_param:
                                param_usage_hints.append({"transport": "websocket", "url_param": u_param, "method": "WS", "line": cl_s})

                    # B) navigator.sendBeacon(url, data)
                    elif not is_new and fn_text in ("navigator.sendBeacon", "sendBeacon") and arg_nodes:
                        u_val, u_dyn, _ = self._resolve_js_url_expr(arg_nodes[0], local_env, param_names)
                        if u_val and looks_like_endpoint(u_val):
                            record_api_call_edge(
                                owner_id=owner_id,
                                owner_name=owner_name,
                                call_node=node,
                                transport="sendBeacon",
                                method="POST",
                                method_explicit=True,
                                raw_url=_node_text(arg_nodes[0]),
                                resolved_url=u_val,
                                is_dynamic=u_dyn,
                                api_targets_acc=api_targets,
                            )

                    # C) XMLHttpRequest: xhr.open(method, url)
                    elif not is_new and "." in fn_text:
                        obj_p, meth_p = fn_text.rsplit(".", 1)
                        if obj_p in local_xhrs and meth_p == "open" and len(arg_nodes) >= 2:
                            m_val, _, _ = self._resolve_js_url_expr(arg_nodes[0], local_env, param_names)
                            u_val, u_dyn, u_param = self._resolve_js_url_expr(arg_nodes[1], local_env, param_names)
                            if u_val and looks_like_endpoint(u_val):
                                rctx = detect_response_context(body_node, node)
                                record_api_call_edge(
                                    owner_id=owner_id,
                                    owner_name=owner_name,
                                    call_node=node,
                                    transport="xhr",
                                    method=(m_val or "GET").upper(),
                                    method_explicit=bool(m_val),
                                    raw_url=_node_text(arg_nodes[1]),
                                    resolved_url=u_val,
                                    is_dynamic=u_dyn,
                                    response_ctx=rctx,
                                    api_targets_acc=api_targets,
                                )
                            elif u_param:
                                param_usage_hints.append({"transport": "xhr", "url_param": u_param, "method": (m_val or "GET").upper(), "line": cl_s})

                    # D) fetch(), axios.*, axios(cfg), client.get/post(...) etc.
                    if not is_new and fn_text:
                        fn_lower = fn_text.lower()
                        obj_part, _, meth_part = fn_text.rpartition(".")
                        meth_lower = meth_part.lower()
                        obj_root = obj_part.split(".")[0].lower() if obj_part else ""

                        is_known_fetch = fn_text == "fetch" or fn_lower.endswith(".fetch")
                        client_key = obj_part if obj_part in http_clients else (fn_text if fn_text in http_clients else "")
                        is_axios_direct = fn_text in ("axios", "axios.request", "ky") or fn_text in http_clients
                        is_client_instance = bool(client_key) or obj_root in ("axios", "ky", "$", "jquery", "superagent", "got")
                        is_http_method_member = (
                            bool(obj_part)
                            and meth_lower in HTTP_METHODS_LOWER
                            and obj_root not in NON_HTTP_OBJECTS
                        )

                        if is_known_fetch or is_axios_direct or is_client_instance or is_http_method_member:
                            u_val: str | None = None
                            u_dyn = False
                            u_param: str | None = None
                            raw_url = ""
                            req_method = "GET"
                            method_explicit = False
                            headers: dict[str, str] | None = None
                            req_fields: list[str] = []
                            client_info = http_clients.get(client_key, {})
                            base_prefix = client_info.get("base_url", "")
                            base_prefix_expr = client_info.get("base_url_expr", "")

                            if is_axios_direct and arg_nodes and arg_nodes[0].type == "object":
                                opts = self._extract_js_object_props(arg_nodes[0], local_env)
                                raw_url = str(opts.get("url", ""))
                                u_val = join_url(opts.get("baseurl", "") or base_prefix, raw_url) if raw_url else None
                                u_dyn = bool(opts.get("url_dynamic"))
                                u_param = opts.get("url_param")
                                if "method" in opts:
                                    req_method = opts["method"]
                                    method_explicit = True
                                headers = opts.get("headers")
                                req_fields = opts.get("request_fields", [])
                            elif arg_nodes:
                                raw_url = _node_text(arg_nodes[0])
                                u_val, u_dyn, u_param = self._resolve_js_url_expr(arg_nodes[0], local_env, param_names)
                                if u_val and base_prefix:
                                    u_val = join_url(base_prefix, u_val)
                                if is_client_instance or is_http_method_member:
                                    if meth_lower in ("get", "post", "put", "delete", "patch", "head", "options"):
                                        req_method = meth_lower.upper()
                                        method_explicit = True
                                for a_extra in arg_nodes[1:]:
                                    if a_extra.type == "object":
                                        opts = self._extract_js_object_props(a_extra, local_env)
                                        if "method" in opts:
                                            req_method = opts["method"]
                                            method_explicit = True
                                        if opts.get("headers"):
                                            headers = opts["headers"]
                                        if opts.get("request_fields"):
                                            req_fields.extend(opts["request_fields"])

                            transport = (
                                "fetch"
                                if is_known_fetch
                                else ("axios" if ("axios" in fn_lower or client_info.get("kind") == "axios") else fn_text)
                            )
                            rctx = detect_response_context(body_node, node)
                            body_resp_fields.update(rctx.get("response_fields", []))
                            body_resp_ops.update(rctx.get("response_ops", []))
                            body_ui_updates.update(rctx.get("response_handlers", []))

                            if u_val and looks_like_endpoint(u_val):
                                if base_prefix_expr and not base_prefix:
                                    rctx = {**rctx, "base_prefix_expr": base_prefix_expr}
                                record_api_call_edge(
                                    owner_id=owner_id,
                                    owner_name=owner_name,
                                    call_node=node,
                                    transport=transport,
                                    method=req_method,
                                    method_explicit=method_explicit,
                                    raw_url=raw_url,
                                    resolved_url=u_val,
                                    is_dynamic=u_dyn,
                                    headers=headers,
                                    request_fields=req_fields,
                                    response_ctx=rctx,
                                    api_targets_acc=api_targets,
                                )
                            elif u_param or (arg_nodes and not u_val and (is_known_fetch or is_axios_direct or is_client_instance)):
                                # Record parameterized transport wrapper (e.g. function apiFetch(url, opts) { return fetch(url, opts); })
                                param_usage_hints.append(
                                    {
                                        "transport": transport,
                                        "url_param": u_param or (next(iter(param_names), None) if param_names else None),
                                        "base_prefix": base_prefix or (u_val if (u_val and "{}" in u_val) else ""),
                                        "base_prefix_expr": base_prefix_expr,
                                        "method": req_method if method_explicit else None,
                                        "line": cl_s,
                                    }
                                )

                for ch in node.children:
                    walk_direct(ch)

            walk_direct(body_node)

            # Capture response property accesses / UI updates directly inside standalone response handler functions
            for n in _walk(body_node):
                if n.type == "member_expression":
                    obj_n = n.child_by_field_name("object")
                    prop_n = n.child_by_field_name("property")
                    if obj_n and prop_n and obj_n.type == "identifier":
                        oname = _node_text(obj_n).strip().lower()
                        pname = _node_text(prop_n).strip()
                        if oname in ("data", "res", "resp", "response", "payload", "result") and pname not in ("length", "forEach", "map"):
                            body_resp_fields.add(pname)
                elif n.type == "call_expression":
                    ftxt = _node_text(n.child_by_field_name("function")).strip()
                    if ftxt.endswith(".json"):
                        body_resp_ops.add("response.json()")
                    if any(tok in ftxt for tok in ("appendChild", "replaceChildren", "setState", "addLog", "logAction", "speak")):
                        body_ui_updates.add(ftxt[:80])

            extra_meta: dict[str, Any] = {}
            if param_usage_hints:
                extra_meta["http_wrapper"] = param_usage_hints
            if body_resp_fields:
                extra_meta["response_fields"] = sorted(body_resp_fields)[:25]
            if body_resp_ops:
                extra_meta["response_ops"] = sorted(body_resp_ops)
            if body_ui_updates:
                extra_meta["ui_updates"] = sorted(body_ui_updates)[:15]
            if local_listeners:
                extra_meta["event_listeners"] = local_listeners
            if local_hooks:
                extra_meta["lifecycle_hooks"] = local_hooks
            if local_bg_ops:
                extra_meta["background_ops"] = local_bg_ops
            return calls, has_jsx, api_targets, extra_meta

        def extract_param_names(params_node: ts.Node | None) -> list[str]:
            if params_node is None:
                return []
            if params_node.type == "identifier":
                return [_node_text(params_node).strip()]
            names: list[str] = []
            for p in params_node.named_children:
                pt = _node_text(p).strip()
                if not pt:
                    continue
                # Extract clean param identifier from defaults or destructuring/TS types
                clean_id = pt.split("=")[0].split(":")[0].strip().lstrip(".")
                if clean_id.isidentifier():
                    names.append(clean_id)
                else:
                    names.append(pt)
            return names

        def record_fn(
            name: str,
            node: ts.Node,
            body: ts.Node | None,
            params_node: ts.Node | None,
            class_name: str | None = None,
        ) -> ExtractedSymbol:
            recorded_fn_nodes.add(node.id)
            ls, le = adj_span(node)
            qname = f"{class_name}.{name}" if class_name else name
            prelim_kind = "method" if class_name else "function"
            sym_id = self.make_symbol_id(sf.rel_path, prelim_kind, qname, ls)
            params = extract_param_names(params_node)
            param_set = {p for p in params if p.isidentifier()}
            calls, has_jsx, api_targets, extra_meta = collect_calls(body, sym_id, qname, param_set)

            kind = prelim_kind
            if has_jsx and name and name[0].isupper():
                kind = "react_component"
                new_sym_id = self.make_symbol_id(sf.rel_path, kind, qname, ls)
                for edge in edges:
                    if edge.source_id == sym_id:
                        edge.source_id = new_sym_id
                sym_id = new_sym_id

            sig = f"{qname}({', '.join(params)})"
            meta = {"calls": calls, "api_calls": api_targets, "renders_jsx": has_jsx, **extra_meta}
            sym = ExtractedSymbol(
                symbol_id=sym_id,
                name=name,
                qualified_name=qname,
                kind=kind,
                language=lang,
                file_path=sf.rel_path,
                line_start=ls,
                line_end=le,
                signature=sig,
                inputs=params,
                metadata=meta,
                extraction_method="ast_treesitter",
            )
            symbols.append(sym)
            return sym

        # Traverse AST for declarations & top-level API calls
        for n in _walk(root):
            if n.type == "import_statement":
                ls, le = adj_span(n)
                src_node = n.child_by_field_name("source")
                mod = _strip_quotes(_node_text(src_node)) if src_node else ""
                if mod:
                    imports.append({"module": mod, "line": ls})
                    edges.append(
                        ExtractedEdge(
                            source_id=f"file::{sf.rel_path}",
                            target_id=f"module::{mod}",
                            edge_type="imports",
                            status="verified",
                            confidence=1.0,
                            evidence=EvidenceRef(
                                file_path=sf.rel_path,
                                line_start=ls,
                                line_end=le,
                                source_hash=sf.sha256,
                                snippet=self.snippet(lines, ls, le),
                            ),
                        )
                    )
            elif n.type == "export_statement":
                decl = n.child_by_field_name("declaration")
                if decl:
                    name_n = decl.child_by_field_name("name")
                    if name_n:
                        exports.append(_node_text(name_n))
                    elif decl.type == "lexical_declaration":
                        for vd in decl.named_children:
                            if vd.type == "variable_declarator":
                                vn = vd.child_by_field_name("name")
                                if vn:
                                    exports.append(_node_text(vn))
                else:
                    txt = _node_text(n).strip().split("\n")[0]
                    exports.append(txt[:80])
            elif n.type == "function_declaration":
                name_n = n.child_by_field_name("name")
                if name_n:
                    record_fn(
                        _node_text(name_n),
                        n,
                        n.child_by_field_name("body"),
                        n.child_by_field_name("parameters"),
                    )
            elif n.type == "variable_declarator":
                name_n = n.child_by_field_name("name")
                val_n = n.child_by_field_name("value")
                if name_n and val_n and val_n.type in ("arrow_function", "function_expression"):
                    p_n = val_n.child_by_field_name("parameters") or val_n.child_by_field_name("parameter")
                    record_fn(_node_text(name_n), n, val_n.child_by_field_name("body"), p_n)
                elif name_n and val_n and val_n.type == "object":
                    # Capture exported client objects such as `export const swiApi = { askStrategist: (id, q) => apiFetch(...) }`
                    obj_name = _node_text(name_n).strip()
                    for pair in val_n.named_children:
                        if pair.type == "pair":
                            pk = pair.child_by_field_name("key")
                            pv = pair.child_by_field_name("value")
                            if pk and pv and pv.type in ("arrow_function", "function_expression") and pair.id not in recorded_fn_nodes:
                                p_n = pv.child_by_field_name("parameters") or pv.child_by_field_name("parameter")
                                record_fn(
                                    _strip_quotes(_node_text(pk)),
                                    pair,
                                    pv.child_by_field_name("body"),
                                    p_n,
                                    class_name=obj_name,
                                )
                        elif pair.type == "method_definition" and pair.id not in recorded_fn_nodes:
                            mn = pair.child_by_field_name("name")
                            if mn:
                                record_fn(
                                    _node_text(mn),
                                    pair,
                                    pair.child_by_field_name("body"),
                                    pair.child_by_field_name("parameters"),
                                    class_name=obj_name,
                                )
            elif n.type == "class_declaration":
                name_n = n.child_by_field_name("name")
                if name_n:
                    cname = _node_text(name_n)
                    ls, le = adj_span(n)
                    symbols.append(
                        ExtractedSymbol(
                            symbol_id=self.make_symbol_id(sf.rel_path, "class", cname, ls),
                            name=cname,
                            qualified_name=cname,
                            kind="class",
                            language=lang,
                            file_path=sf.rel_path,
                            line_start=ls,
                            line_end=le,
                            signature=f"class {cname}",
                            extraction_method="ast_treesitter",
                        )
                    )
                    body = n.child_by_field_name("body")
                    if body:
                        for m in body.named_children:
                            if m.type == "method_definition":
                                mn = m.child_by_field_name("name")
                                if mn:
                                    record_fn(
                                        _node_text(mn),
                                        m,
                                        m.child_by_field_name("body"),
                                        m.child_by_field_name("parameters"),
                                        class_name=cname,
                                    )
            elif n.type == "interface_declaration":
                name_n = n.child_by_field_name("name")
                if name_n:
                    iname = _node_text(name_n)
                    ls, le = adj_span(n)
                    symbols.append(
                        ExtractedSymbol(
                            symbol_id=self.make_symbol_id(sf.rel_path, "interface", iname, ls),
                            name=iname,
                            qualified_name=iname,
                            kind="class",
                            language=lang,
                            file_path=sf.rel_path,
                            line_start=ls,
                            line_end=le,
                            signature=f"interface {iname}",
                            extraction_method="ast_treesitter",
                        )
                    )
            elif n.type == "call_expression":
                fn_node = n.child_by_field_name("function")
                fn_text = _node_text(fn_node).strip()
                args_node = n.child_by_field_name("arguments")
                # Express/Node route registration: app.get("/users", handler)
                if "." in fn_text and args_node and args_node.named_child_count >= 1:
                    obj, meth = fn_text.rsplit(".", 1)
                    if meth.lower() in EXPRESS_ROUTE_METHODS and obj.split(".")[-1] in ("app", "router", "api", "server"):
                        first_arg = args_node.named_children[0]
                        if first_arg.type == "string":
                            rpath = _strip_quotes(_node_text(first_arg))
                            ls, le = adj_span(n)
                            rlabel = f"{meth.upper()} {rpath}"
                            handler_ref = ""
                            if args_node.named_child_count >= 2:
                                last_arg = args_node.named_children[-1]
                                if last_arg.type in ("identifier", "member_expression"):
                                    handler_ref = _node_text(last_arg).strip()
                                elif last_arg.type in ("arrow_function", "function_expression"):
                                    inline_sym = record_fn(
                                        f"route_handler_{ls}",
                                        last_arg,
                                        last_arg.child_by_field_name("body"),
                                        last_arg.child_by_field_name("parameters"),
                                    )
                                    handler_ref = inline_sym.qualified_name
                            rid = self.make_symbol_id(sf.rel_path, "api_route", rlabel, ls)
                            symbols.append(
                                ExtractedSymbol(
                                    symbol_id=rid,
                                    name=rlabel,
                                    qualified_name=rlabel,
                                    kind="api_route",
                                    language=lang,
                                    file_path=sf.rel_path,
                                    line_start=ls,
                                    line_end=le,
                                    signature=f"{rlabel}" + (f" -> {handler_ref}" if handler_ref else ""),
                                    metadata={"path": rpath, "methods": [meth.upper()], "handler": handler_ref, "router": obj},
                                    extraction_method="ast_treesitter",
                                )
                            )
                            if handler_ref:
                                edges.append(
                                    ExtractedEdge(
                                        source_id=rid,
                                        target_id=f"route_handler_ref::{handler_ref}",
                                        edge_type="routes_to_ref",
                                        status="inferred",
                                        confidence=0.9,
                                        evidence=EvidenceRef(
                                            file_path=sf.rel_path,
                                            line_start=ls,
                                            line_end=le,
                                            symbol_name=rlabel,
                                            source_hash=sf.sha256,
                                            snippet=self.snippet(lines, ls, ls),
                                        ),
                                    )
                                )
                # Jest / Vitest test cases
                if fn_text in ("test", "it", "describe") and args_node and args_node.named_child_count >= 1:
                    tname = _strip_quotes(_node_text(args_node.named_children[0]))
                    ls, le = adj_span(n)
                    symbols.append(
                        ExtractedSymbol(
                            symbol_id=self.make_symbol_id(sf.rel_path, "test_case", tname, ls),
                            name=tname,
                            qualified_name=tname,
                            kind="test_case",
                            language=lang,
                            file_path=sf.rel_path,
                            line_start=ls,
                            line_end=le,
                            signature=f"{fn_text}('{tname}')",
                            extraction_method="ast_treesitter",
                        )
                    )

        # Inspect top-level module/script statements (calls, if-guards, DOM listeners, mounts, fetch)
        top_calls: list[str] = []
        top_api_targets: list[str] = []
        top_listeners: list[dict[str, Any]] = []
        top_hooks: list[dict[str, Any]] = []
        top_bg_ops: list[dict[str, Any]] = []
        top_lines: list[int] = []
        pre_top_edge_idx = len(edges)
        pending_startup_id = f"__pending_js_startup__::{sf.rel_path}"

        for stmt in root.named_children:
            if stmt.type in (
                "import_statement",
                "export_statement",
                "function_declaration",
                "class_declaration",
                "interface_declaration",
                "type_alias_declaration",
                "enum_declaration",
            ):
                continue
            if stmt.type in ("lexical_declaration", "variable_declaration"):
                has_decl_fn = any(sub.id in recorded_fn_nodes for sub in _walk(stmt))
                if has_decl_fn:
                    continue
            c_list, has_jsx_top, a_list, top_meta = collect_calls(stmt, pending_startup_id, "js_startup", set())
            if (
                c_list
                or has_jsx_top
                or a_list
                or top_meta.get("event_listeners")
                or top_meta.get("lifecycle_hooks")
                or top_meta.get("background_ops")
            ):
                sl, el = adj_span(stmt)
                top_lines.extend([sl, el])
                for c in c_list:
                    if c not in top_calls:
                        top_calls.append(c)
                top_api_targets.extend(a_list)
                top_listeners.extend(top_meta.get("event_listeners", []))
                top_hooks.extend(top_meta.get("lifecycle_hooks", []))
                top_bg_ops.extend(top_meta.get("background_ops", []))

        meaningful_top_calls = [c for c in top_calls if c not in ("axios.create", "ky.create", "Symbol", "Object.freeze")]
        if top_lines and (meaningful_top_calls or top_hooks or top_listeners or top_api_targets or top_bg_ops):
            st_ls, st_le = min(top_lines), max(top_lines)
            startup_id = self.make_symbol_id(sf.rel_path, "entry_point", "js_startup", st_ls)
            for edge in edges[pre_top_edge_idx:]:
                if edge.source_id == pending_startup_id:
                    edge.source_id = startup_id
            symbols.append(
                ExtractedSymbol(
                    symbol_id=startup_id,
                    name="js_startup",
                    qualified_name=f"js_startup:{sf.rel_path}",
                    kind="entry_point",
                    language=lang,
                    file_path=sf.rel_path,
                    line_start=st_ls,
                    line_end=st_le,
                    signature=f"top-level script initialization ({sf.rel_path})",
                    metadata={
                        "entry_kind": "js_init",
                        "calls": top_calls,
                        "api_calls": sorted(set(top_api_targets)),
                        "event_listeners": top_listeners,
                        "lifecycle_hooks": top_hooks,
                        "background_ops": top_bg_ops,
                    },
                    extraction_method="ast_treesitter",
                )
            )
        else:
            for edge in edges[pre_top_edge_idx:]:
                if edge.source_id == pending_startup_id:
                    edge.source_id = f"file::{sf.rel_path}"

        comp_count = sum(1 for s in symbols if s.kind == "react_component")
        purpose = (
            f"React/UI module ({comp_count} components)"
            if comp_count
            else f"{lang.upper()} module ({len(symbols)} symbols)"
        )
        return ExtractionResult(
            file_path=sf.rel_path,
            language=lang,
            purpose_hint=purpose,
            extraction_method="ast_treesitter",
            imports=imports,
            exports=sorted(set(exports)),
            symbols=symbols,
            edges=edges,
            metadata={
                "constants": const_env,
                "http_clients": http_clients,
                "lifecycle_hooks": file_lifecycle_hooks,
                "event_listeners": file_event_listeners,
                "background_ops": file_background_ops,
                "dynamic_imports": file_dynamic_imports,
            },
        )

    # ------------------------------------------------------------------
    # Java (including Spring Boot annotations)
    # ------------------------------------------------------------------
    def _extract_java(self, sf: ScannedFile, lines: list[str], root: ts.Node) -> ExtractionResult:
        imports: list[dict[str, Any]] = []
        exports: list[str] = []
        symbols: list[ExtractedSymbol] = []
        edges: list[ExtractedEdge] = []
        package_name = ""

        for child in root.children:
            if child.type == "package_declaration":
                package_name = _node_text(child).replace("package", "").strip(" ;")
            elif child.type == "import_declaration":
                ls, le = _line_span(child)
                imp = _node_text(child).replace("import", "").strip(" ;")
                imports.append({"module": imp, "line": ls})
                edges.append(
                    ExtractedEdge(
                        source_id=f"file::{sf.rel_path}",
                        target_id=f"module::{imp}",
                        edge_type="imports",
                        status="verified",
                        confidence=1.0,
                        evidence=EvidenceRef(
                            file_path=sf.rel_path,
                            line_start=ls,
                            line_end=le,
                            source_hash=sf.sha256,
                            snippet=self.snippet(lines, ls, le),
                        ),
                    )
                )

        def parse_modifier_tokens(node: ts.Node) -> list[str]:
            mods: list[str] = []
            for ch in node.children:
                if ch.type == "modifiers":
                    for mod in ch.children:
                        if "annotation" not in mod.type:
                            tok = _node_text(mod).strip().lower()
                            if tok:
                                mods.append(tok)
            return mods

        def is_java_main_signature(mname: str, mmods: list[str], ret: str, params: list[str]) -> bool:
            if mname != "main" or "public" not in mmods or "static" not in mmods:
                return False
            if ret.strip().lower() != "void" or len(params) != 1:
                return False
            norm_p = re.sub(r"\s+", " ", params[0].strip())
            return bool(
                re.match(
                    r"^(?:final\s+)?(?:java\.lang\.)?String(?:\s*(?:\[\s*\]|\.\.\.)\s+\w+|\s+\w+\s*\[\s*\])$",
                    norm_p,
                )
            )
        def parse_annotations(node: ts.Node) -> list[str]:
            decs: list[str] = []
            for ch in node.children:
                if ch.type == "modifiers":
                    for mod in ch.children:
                        if "annotation" in mod.type:
                            decs.append(_node_text(mod).strip())
            return decs

        def extract_mapping_path(ann_text: str) -> str:
            m = re.search(r"['\"]([^'\"]+)['\"]", ann_text)
            return m.group(1) if m else ""

        for n in _walk(root):
            if n.type in ("class_declaration", "interface_declaration", "record_declaration"):
                name_n = n.child_by_field_name("name")
                if not name_n:
                    continue
                cname = _node_text(name_n)
                qname = f"{package_name}.{cname}" if package_name else cname
                ls, le = _line_span(n)
                anns = parse_annotations(n)
                is_entity = any(a.startswith("@Entity") for a in anns)
                cls_kind = "db_model" if is_entity else "class"
                cls_id = self.make_symbol_id(sf.rel_path, cls_kind, qname, ls)
                exports.append(cname)
                symbols.append(
                    ExtractedSymbol(
                        symbol_id=cls_id,
                        name=cname,
                        qualified_name=qname,
                        kind=cls_kind,
                        language="java",
                        file_path=sf.rel_path,
                        line_start=ls,
                        line_end=le,
                        signature=f"{n.type.replace('_declaration', '')} {cname}",
                        decorators=anns,
                        extraction_method="ast_treesitter",
                    )
                )
                class_prefix = ""
                for a in anns:
                    if a.startswith("@RequestMapping"):
                        class_prefix = extract_mapping_path(a)
                    if a.startswith("@Table"):
                        tbl = extract_mapping_path(a) or cname
                        edges.append(
                            ExtractedEdge(
                                source_id=cls_id,
                                target_id=f"sql_table::{tbl.lower()}",
                                edge_type="interacts_with_table",
                                status="verified",
                                confidence=0.95,
                                evidence=EvidenceRef(
                                    file_path=sf.rel_path,
                                    line_start=ls,
                                    line_end=ls,
                                    symbol_name=cname,
                                    source_hash=sf.sha256,
                                    snippet=a,
                                ),
                            )
                        )
                body = n.child_by_field_name("body")
                if body:
                    for m in body.named_children:
                        if m.type == "method_declaration":
                            mn = m.child_by_field_name("name")
                            if not mn:
                                continue
                            mname = _node_text(mn)
                            mq = f"{cname}.{mname}"
                            mls, mle = _line_span(m)
                            manns = parse_annotations(m)
                            mmods = parse_modifier_tokens(m)
                            params_n = m.child_by_field_name("parameters")
                            params = [_node_text(p).strip() for p in (params_n.named_children if params_n else [])]
                            ret_n = m.child_by_field_name("type")
                            ret = _node_text(ret_n)
                            is_test = any("@Test" in a for a in manns)
                            is_entry = (not is_test) and is_java_main_signature(mname, mmods, ret, params)
                            mkind = "test_case" if is_test else ("entry_point" if is_entry else "method")
                            mid = self.make_symbol_id(sf.rel_path, mkind, mq, mls)

                            mcalls: list[str] = []
                            for inv in _walk(m):
                                if inv.type == "method_invocation":
                                    inv_name = inv.child_by_field_name("name")
                                    obj_n = inv.child_by_field_name("object")
                                    ct = f"{_node_text(obj_n)}.{_node_text(inv_name)}" if obj_n else _node_text(inv_name)
                                    if ct and ct not in mcalls:
                                        mcalls.append(ct)
                                        ils, ile = _line_span(inv)
                                        edges.append(
                                            ExtractedEdge(
                                                source_id=mid,
                                                target_id=f"call::{ct}",
                                                edge_type="calls",
                                                status="verified",
                                                confidence=0.95,
                                                evidence=EvidenceRef(
                                                    file_path=sf.rel_path,
                                                    line_start=ils,
                                                    line_end=ile,
                                                    symbol_name=mq,
                                                    source_hash=sf.sha256,
                                                    snippet=self.snippet(lines, ils, ils),
                                                ),
                                            )
                                        )

                            symbols.append(
                                ExtractedSymbol(
                                    symbol_id=mid,
                                    name=mname,
                                    qualified_name=mq,
                                    kind=mkind,
                                    language="java",
                                    file_path=sf.rel_path,
                                    line_start=mls,
                                    line_end=mle,
                                    signature=f"{ret} {mq}({', '.join(params)})".strip(),
                                    inputs=params,
                                    outputs=ret,
                                    decorators=manns,
                                    metadata=(
                                        {"calls": mcalls, "entry_kind": "java_main"}
                                        if is_entry
                                        else {"calls": mcalls}
                                    ),
                                    extraction_method="ast_treesitter",
                                )
                            )

                            for a in manns:
                                for ann_key, http_meth in SPRING_ROUTE_ANNOTATIONS.items():
                                    if a.startswith(f"@{ann_key}"):
                                        sub = extract_mapping_path(a)
                                        full_p = f"{class_prefix.rstrip('/')}/{sub.lstrip('/')}" if (class_prefix or sub) else "/"
                                        if not full_p.startswith("/"):
                                            full_p = "/" + full_p
                                        rlabel = f"{http_meth} {full_p}"
                                        rid = self.make_symbol_id(sf.rel_path, "api_route", rlabel, mls)
                                        symbols.append(
                                            ExtractedSymbol(
                                                symbol_id=rid,
                                                name=rlabel,
                                                qualified_name=rlabel,
                                                kind="api_route",
                                                language="java",
                                                file_path=sf.rel_path,
                                                line_start=mls,
                                                line_end=mle,
                                                signature=f"{rlabel} -> {mq}",
                                                metadata={"path": full_p, "methods": [http_meth], "handler": mq},
                                                extraction_method="ast_treesitter",
                                            )
                                        )
                                        edges.append(
                                            ExtractedEdge(
                                                source_id=rid,
                                                target_id=mid,
                                                edge_type="routes_to",
                                                status="verified",
                                                confidence=1.0,
                                                evidence=EvidenceRef(
                                                    file_path=sf.rel_path,
                                                    line_start=mls,
                                                    line_end=mls + 1,
                                                    symbol_name=rlabel,
                                                    source_hash=sf.sha256,
                                                    snippet=self.snippet(lines, mls, mls + 1),
                                                ),
                                            )
                                        )

        return ExtractionResult(
            file_path=sf.rel_path,
            language="java",
            purpose_hint=f"Java source ({package_name or 'default package'}, {len(symbols)} symbols)",
            extraction_method="ast_treesitter",
            imports=imports,
            exports=exports,
            symbols=symbols,
            edges=edges,
        )

    # ------------------------------------------------------------------
    # C and C++
    # ------------------------------------------------------------------
    def _extract_c_cpp(self, sf: ScannedFile, lines: list[str], root: ts.Node, lang: str) -> ExtractionResult:
        imports: list[dict[str, Any]] = []
        symbols: list[ExtractedSymbol] = []
        edges: list[ExtractedEdge] = []

        for n in _walk(root):
            if n.type == "preproc_include":
                ls, le = _line_span(n)
                path_n = n.child_by_field_name("path")
                inc = _node_text(path_n).strip("<>\n \"") if path_n else ""
                if inc:
                    imports.append({"module": inc, "line": ls})
                    edges.append(
                        ExtractedEdge(
                            source_id=f"file::{sf.rel_path}",
                            target_id=f"module::{inc}",
                            edge_type="imports",
                            status="verified",
                            confidence=1.0,
                            evidence=EvidenceRef(
                                file_path=sf.rel_path,
                                line_start=ls,
                                line_end=le,
                                source_hash=sf.sha256,
                                snippet=self.snippet(lines, ls, le),
                            ),
                        )
                    )
            elif n.type in ("struct_specifier", "class_specifier"):
                name_n = n.child_by_field_name("name")
                if name_n and n.child_by_field_name("body"):
                    cname = _node_text(name_n)
                    ls, le = _line_span(n)
                    symbols.append(
                        ExtractedSymbol(
                            symbol_id=self.make_symbol_id(sf.rel_path, "class", cname, ls),
                            name=cname,
                            qualified_name=cname,
                            kind="class",
                            language=lang,
                            file_path=sf.rel_path,
                            line_start=ls,
                            line_end=le,
                            signature=f"{'struct' if n.type.startswith('struct') else 'class'} {cname}",
                            extraction_method="ast_treesitter",
                        )
                    )
            elif n.type == "function_definition":
                decl = n.child_by_field_name("declarator")
                if not decl:
                    continue
                fn_name = ""
                for sub in _walk(decl):
                    if sub.type in ("identifier", "qualified_identifier", "field_identifier"):
                        fn_name = _node_text(sub)
                        break
                if not fn_name:
                    continue
                ls, le = _line_span(n)
                short_name = fn_name.split("::")[-1]
                parent_type = n.parent.type if n.parent else ""
                is_top_entry = (
                    "::" not in fn_name
                    and parent_type in ("translation_unit", "linkage_specification")
                    and short_name in ("main", "wmain", "WinMain", "wWinMain")
                )
                fkind = "entry_point" if is_top_entry else "function"
                fid = self.make_symbol_id(sf.rel_path, fkind, fn_name, ls)
                calls: list[str] = []
                body = n.child_by_field_name("body")
                if body:
                    for sub in _walk(body):
                        if sub.type == "call_expression":
                            cf = sub.child_by_field_name("function")
                            ct = _node_text(cf).strip()
                            if ct and ct not in calls:
                                calls.append(ct)
                                cls_s, cls_e = _line_span(sub)
                                edges.append(
                                    ExtractedEdge(
                                        source_id=fid,
                                        target_id=f"call::{ct}",
                                        edge_type="calls",
                                        status="verified",
                                        confidence=0.95,
                                        evidence=EvidenceRef(
                                            file_path=sf.rel_path,
                                            line_start=cls_s,
                                            line_end=cls_e,
                                            symbol_name=fn_name,
                                            source_hash=sf.sha256,
                                            snippet=self.snippet(lines, cls_s, cls_s),
                                        ),
                                    )
                                )
                symbols.append(
                    ExtractedSymbol(
                        symbol_id=fid,
                        name=short_name,
                        qualified_name=fn_name,
                        kind=fkind,
                        language=lang,
                        file_path=sf.rel_path,
                        line_start=ls,
                        line_end=le,
                        signature=_node_text(decl).split("\n")[0][:140],
                        metadata=(
                            {"calls": calls, "entry_kind": f"{lang}_main"}
                            if is_top_entry
                            else {"calls": calls}
                        ),
                        extraction_method="ast_treesitter",
                    )
                )

        return ExtractionResult(
            file_path=sf.rel_path,
            language=lang,
            purpose_hint=f"{lang.upper()} source ({len(symbols)} symbols)",
            extraction_method="ast_treesitter",
            imports=imports,
            symbols=symbols,
            edges=edges,
        )
