"""Document extractors for Markdown, Plain Text, HTML, CSS, PDF, and DOCX."""

from __future__ import annotations

import re
from pathlib import Path

from bs4 import BeautifulSoup

from swi.extractors.base import BaseExtractor
from swi.models import (
    EvidenceRef,
    ExtractedEdge,
    ExtractedSymbol,
    ExtractionResult,
    ScannedFile,
    TextChunk,
)

MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)#\s]+)")
CSS_IMPORT_RE = re.compile(r"@import\s+(?:url\()?['\"]([^'\"]+)['\"]\)?")
CSS_URL_RE = re.compile(r"url\(\s*['\"]?([^)'\"\s]+)['\"]?\s*\)", re.IGNORECASE)
CSS_VAR_RE = re.compile(r"(--[a-zA-Z0-9_-]+)\s*:")
CSS_SELECTOR_RE = re.compile(r"^([.#@a-zA-Z][^{/]+)\s*\{")
HTML_EVENT_ATTRS = ("onclick", "onsubmit", "onchange", "oninput", "onload")
HTML_JS_CALL_RE = re.compile(r"\b([A-Za-z_$][A-Za-z0-9_$.]*)\s*\(")


class MarkdownExtractor(BaseExtractor):
    supported_languages = ("markdown",)
    extractor_name = "markdown_doc"
    extractor_version = "1.0.0"

    def extract(self, scanned_file: ScannedFile) -> ExtractionResult:
        lines = self.read_text(scanned_file.abs_path)
        symbols: list[ExtractedSymbol] = []
        edges: list[ExtractedEdge] = []
        chunks: list[TextChunk] = []
        references: list[str] = []

        sections: list[tuple[int, str, int]] = []
        in_fence = False
        for lineno, line in enumerate(lines, start=1):
            stripped = line.strip()
            if stripped.startswith("```") or stripped.startswith("~~~"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            match = MD_HEADING_RE.match(line)
            if match:
                sections.append((lineno, match.group(2).strip(), len(match.group(1))))
            for link_match in MD_LINK_RE.finditer(line):
                target = link_match.group(1).strip()
                if target and not target.startswith(("http://", "https://", "mailto:")):
                    references.append(target)
                    edges.append(
                        ExtractedEdge(
                            source_id=f"file::{scanned_file.rel_path}",
                            target_id=f"ref::{target}",
                            edge_type="references_file",
                            status="verified",
                            confidence=0.95,
                            evidence=EvidenceRef(
                                file_path=scanned_file.rel_path,
                                line_start=lineno,
                                line_end=lineno,
                                source_hash=scanned_file.sha256,
                                snippet=stripped[:240],
                            ),
                        )
                    )

        for idx, (start_line, title, level) in enumerate(sections):
            end_line = (sections[idx + 1][0] - 1) if idx + 1 < len(sections) else max(start_line, len(lines))
            sym_id = self.make_symbol_id(scanned_file.rel_path, "doc_section", title, start_line)
            body = "\n".join(lines[start_line - 1 : end_line]).strip()
            symbols.append(
                ExtractedSymbol(
                    symbol_id=sym_id,
                    name=title,
                    qualified_name=title,
                    kind="doc_section",
                    language="markdown",
                    file_path=scanned_file.rel_path,
                    line_start=start_line,
                    line_end=end_line,
                    signature=f"{'#' * level} {title}",
                    metadata={"heading_level": level},
                    extraction_method="doc_parser",
                )
            )
            if body:
                chunks.append(
                    TextChunk(
                        chunk_id=f"{scanned_file.rel_path}::sec::{idx + 1}",
                        file_path=scanned_file.rel_path,
                        line_start=start_line,
                        line_end=end_line,
                        section=title,
                        symbol_id=sym_id,
                        content=body[:4000],
                    )
                )

        if not chunks and lines:
            chunks = self.chunk_lines(scanned_file.rel_path, lines)

        purpose = f"Markdown document: {sections[0][1]}" if sections else "Markdown documentation file"
        return ExtractionResult(
            file_path=scanned_file.rel_path,
            language="markdown",
            purpose_hint=purpose,
            extraction_method="doc_parser",
            references=sorted(set(references)),
            symbols=symbols,
            edges=edges,
            chunks=chunks,
        )


class PlainTextExtractor(BaseExtractor):
    supported_languages = ("text",)
    extractor_name = "plain_text"
    extractor_version = "1.0.0"

    def extract(self, scanned_file: ScannedFile) -> ExtractionResult:
        lines = self.read_text(scanned_file.abs_path)
        first_non_empty = next((ln.strip() for ln in lines if ln.strip()), "Plain text document")
        chunks = self.chunk_lines(scanned_file.rel_path, lines)
        return ExtractionResult(
            file_path=scanned_file.rel_path,
            language="text",
            purpose_hint=f"Text document: {first_non_empty[:90]}",
            extraction_method="doc_parser",
            chunks=chunks,
        )


class HtmlExtractor(BaseExtractor):
    supported_languages = ("html",)
    extractor_name = "html_dom"
    extractor_version = "2.0.0"
    transitive_language_deps = {"html": ("javascript", "typescript")}

    def extract(self, scanned_file: ScannedFile) -> ExtractionResult:
        from swi.extractors.treesitter_code import TreeSitterCodeExtractor

        lines = self.read_text(scanned_file.abs_path)
        raw = "\n".join(lines)
        soup = BeautifulSoup(raw, "html.parser")
        symbols: list[ExtractedSymbol] = []
        edges: list[ExtractedEdge] = []
        imports: list[dict] = []
        exports: list[str] = []
        references: list[str] = []
        merged_meta: dict = {
            "constants": {},
            "http_clients": {},
            "inline_scripts": 0,
            "external_scripts": [],
            "lifecycle_hooks": [],
            "event_listeners": [],
            "background_ops": [],
        }

        title_tag = soup.find("title")
        title = title_tag.get_text(strip=True) if title_tag else ""

        for tag_name in ("h1", "h2", "h3"):
            for el in soup.find_all(tag_name):
                text = el.get_text(" ", strip=True)
                if not text:
                    continue
                lineno = getattr(el, "sourceline", None) or 1
                symbols.append(
                    ExtractedSymbol(
                        symbol_id=self.make_symbol_id(scanned_file.rel_path, "doc_section", text, lineno),
                        name=text[:120],
                        qualified_name=text[:120],
                        kind="doc_section",
                        language="html",
                        file_path=scanned_file.rel_path,
                        line_start=lineno,
                        line_end=lineno,
                        signature=f"<{tag_name}>{text[:100]}</{tag_name}>",
                        extraction_method="doc_parser",
                    )
                )

        for tag, attr in (("script", "src"), ("link", "href"), ("a", "href"), ("img", "src"), ("source", "src")):
            for el in soup.find_all(tag):
                val = el.get(attr)
                if isinstance(val, str) and val.strip():
                    ref = val.strip()
                    lineno = getattr(el, "sourceline", None) or 1
                    imports.append({"module": ref, "tag": tag, "line": lineno})
                    if tag == "script":
                        merged_meta["external_scripts"].append({"src": ref, "line": lineno})
                    if not ref.startswith(("http://", "https://", "#", "mailto:")):
                        references.append(ref)
                        edges.append(
                            ExtractedEdge(
                                source_id=f"file::{scanned_file.rel_path}",
                                target_id=f"ref::{ref}",
                                edge_type="references_file",
                                status="verified",
                                confidence=0.95,
                                evidence=EvidenceRef(
                                    file_path=scanned_file.rel_path,
                                    line_start=lineno,
                                    line_end=lineno,
                                    source_hash=scanned_file.sha256,
                                    snippet=str(el)[:220],
                                ),
                                metadata={"tag": tag, "ref": ref},
                            )
                        )

        # Parse inline DOM event triggers (onclick, onsubmit, etc.)
        for el in soup.find_all(True):
            for ev_attr in HTML_EVENT_ATTRS:
                attr_val = el.get(ev_attr)
                if not isinstance(attr_val, str) or not attr_val.strip():
                    continue
                lineno = getattr(el, "sourceline", None) or 1
                el_id = str(el.get("id") or "").strip()
                el_label = f"{el.name}#{el_id}.{ev_attr}" if el_id else f"{el.name}.{ev_attr}@{lineno}"
                called = [m.group(1) for m in HTML_JS_CALL_RE.finditer(attr_val)]
                sym_id = self.make_symbol_id(scanned_file.rel_path, "ui_handler", el_label, lineno)
                symbols.append(
                    ExtractedSymbol(
                        symbol_id=sym_id,
                        name=el_label,
                        qualified_name=el_label,
                        kind="ui_handler",
                        language="html",
                        file_path=scanned_file.rel_path,
                        line_start=lineno,
                        line_end=lineno,
                        signature=f"<{el.name}{' #' + el_id if el_id else ''} {ev_attr}=\"{attr_val.strip()[:80]}\">",
                        metadata={"event": ev_attr, "calls": called},
                        extraction_method="doc_parser",
                    )
                )
                for fn_call in called:
                    edges.append(
                        ExtractedEdge(
                            source_id=sym_id,
                            target_id=f"call::{fn_call}",
                            edge_type="calls",
                            status="verified",
                            confidence=0.95,
                            evidence=EvidenceRef(
                                file_path=scanned_file.rel_path,
                                line_start=lineno,
                                line_end=lineno,
                                symbol_name=el_label,
                                source_hash=scanned_file.sha256,
                                snippet=self.snippet(lines, lineno, lineno),
                            ),
                        )
                    )

        # Parse HTML <form action="..." method="..."> submission endpoints
        for form_el in soup.find_all("form"):
            lineno = getattr(form_el, "sourceline", None) or 1
            action = str(form_el.get("action") or "").strip()
            raw_method = str(form_el.get("method") or "").strip().upper()
            method = raw_method or "GET"
            method_explicit = bool(raw_method)
            form_id = str(form_el.get("id") or form_el.get("name") or f"form@{lineno}").strip()
            fields: list[str] = []
            for inp in form_el.find_all(["input", "textarea", "select"]):
                fname = inp.get("name")
                if isinstance(fname, str) and fname.strip() and fname.strip() not in fields:
                    fields.append(fname.strip())
            sym_id = self.make_symbol_id(scanned_file.rel_path, "ui_handler", f"form.{form_id}", lineno)
            symbols.append(
                ExtractedSymbol(
                    symbol_id=sym_id,
                    name=form_id,
                    qualified_name=f"form.{form_id}",
                    kind="ui_handler",
                    language="html",
                    file_path=scanned_file.rel_path,
                    line_start=lineno,
                    line_end=lineno,
                    signature=f"<form id='{form_id}' method='{method}' action='{action}'>",
                    metadata={"transport": "html_form", "action": action, "method": method, "request_fields": fields},
                    extraction_method="doc_parser",
                )
            )
            if action and not action.startswith(("#", "javascript:")):
                norm_target = f"{method} {action}" if method_explicit else action
                edges.append(
                    ExtractedEdge(
                        source_id=sym_id,
                        target_id=f"api_url::{norm_target}",
                        edge_type="frontend_calls_api",
                        status="verified",
                        confidence=0.92,
                        evidence=EvidenceRef(
                            file_path=scanned_file.rel_path,
                            line_start=lineno,
                            line_end=lineno,
                            symbol_name=form_id,
                            source_hash=scanned_file.sha256,
                            snippet=self.snippet(lines, lineno, lineno),
                        ),
                        metadata={
                            "transport": "html_form",
                            "method": method,
                            "method_explicit": method_explicit,
                            "raw_url": action,
                            "resolved_url": action,
                            "is_dynamic_url": False,
                            "request_fields": fields,
                            "caller_symbol": form_id,
                            "line_start": lineno,
                            "line_end": lineno,
                        },
                    )
                )

        # Parse inline <script> blocks with TreeSitterCodeExtractor preserving exact host line numbers
        line_starts = [0]
        for ln in lines:
            line_starts.append(line_starts[-1] + len(ln) + 1)

        ts_extractor = TreeSitterCodeExtractor()
        search_cursor = 0
        for script_el in soup.find_all("script"):
            stype = str(script_el.get("type") or "").strip().lower()
            if stype not in ("", "text/javascript", "application/javascript", "module"):
                continue
            body_text = script_el.string if script_el.string is not None else script_el.get_text()
            if not body_text or not body_text.strip():
                continue

            open_line = getattr(script_el, "sourceline", None) or 1
            start_pos = line_starts[min(open_line - 1, len(line_starts) - 1)]
            start_pos = max(search_cursor, start_pos)
            open_tag_idx = raw.lower().find("<script", start_pos)
            gt_idx = raw.find(">", open_tag_idx) if open_tag_idx != -1 else -1
            end_tag_idx = raw.lower().find("</script", gt_idx + 1) if gt_idx != -1 else -1
            if gt_idx != -1 and end_tag_idx != -1:
                script_src = raw[gt_idx + 1 : end_tag_idx]
                line_offset = raw[: gt_idx + 1].count("\n")
                search_cursor = end_tag_idx + 9
            else:
                script_src = body_text
                line_offset = max(0, open_line - 1)

            js_res = ts_extractor.extract_js_fragment(
                scanned_file,
                lines,
                script_src,
                line_offset=line_offset,
                lang="javascript",
            )
            merged_meta["inline_scripts"] += 1
            symbols.extend(js_res.symbols)
            edges.extend(js_res.edges)
            imports.extend(js_res.imports)
            exports.extend(js_res.exports)
            if js_res.metadata.get("constants"):
                merged_meta["constants"].update(js_res.metadata["constants"])
            if js_res.metadata.get("http_clients"):
                merged_meta["http_clients"].update(js_res.metadata["http_clients"])
            for meta_key in ("lifecycle_hooks", "event_listeners", "background_ops"):
                if js_res.metadata.get(meta_key):
                    merged_meta[meta_key].extend(js_res.metadata[meta_key])

        ui_handlers = [s for s in symbols if s.kind == "ui_handler"]
        js_startups = [s for s in symbols if s.kind == "entry_point" and s.name == "js_startup"]
        if merged_meta["inline_scripts"] or merged_meta["external_scripts"] or ui_handlers:
            entry_line = 1
            if soup.find("html"):
                entry_line = getattr(soup.find("html"), "sourceline", None) or 1
            elif soup.find("body"):
                entry_line = getattr(soup.find("body"), "sourceline", None) or 1
            entry_name = f"page:{Path(scanned_file.rel_path).name}"
            entry_id = self.make_symbol_id(scanned_file.rel_path, "entry_point", entry_name, entry_line)
            symbols.append(
                ExtractedSymbol(
                    symbol_id=entry_id,
                    name=entry_name,
                    qualified_name=f"html_entry:{scanned_file.rel_path}",
                    kind="entry_point",
                    language="html",
                    file_path=scanned_file.rel_path,
                    line_start=entry_line,
                    line_end=max(1, len(lines)),
                    signature=f"HTML page entry: {title or scanned_file.rel_path}",
                    metadata={
                        "entry_kind": "html_entry",
                        "title": title,
                        "external_scripts": merged_meta["external_scripts"],
                        "inline_scripts": merged_meta["inline_scripts"],
                        "ui_handler_count": len(ui_handlers),
                        "lifecycle_hooks": merged_meta["lifecycle_hooks"],
                        "background_ops": merged_meta["background_ops"],
                    },
                    extraction_method="doc_parser",
                )
            )
            for js_ep in js_startups:
                edges.append(
                    ExtractedEdge(
                        source_id=entry_id,
                        target_id=js_ep.symbol_id,
                        edge_type="calls_symbol",
                        status="verified",
                        confidence=0.98,
                        evidence=EvidenceRef(
                            file_path=scanned_file.rel_path,
                            line_start=js_ep.line_start,
                            line_end=js_ep.line_start,
                            symbol_name=entry_name,
                            source_hash=scanned_file.sha256,
                            snippet=self.snippet(lines, js_ep.line_start, js_ep.line_start),
                        ),
                    )
                )

        text_content = soup.get_text("\n", strip=True)
        chunks = self.chunk_lines(scanned_file.rel_path, lines)
        if text_content:
            chunks.append(
                TextChunk(
                    chunk_id=f"{scanned_file.rel_path}::rendered_text",
                    file_path=scanned_file.rel_path,
                    line_start=1,
                    line_end=max(1, len(lines)),
                    section=title or "HTML visible text",
                    content=text_content[:4000],
                )
            )

        js_fn_count = sum(1 for s in symbols if s.language == "javascript")
        purpose = f"HTML page: {title}" if title else "HTML document"
        if merged_meta["inline_scripts"] or js_fn_count:
            purpose = f"HTML frontend page ({title or scanned_file.rel_path}; {merged_meta['inline_scripts']} inline script(s), {js_fn_count} JS symbol(s))"
        return ExtractionResult(
            file_path=scanned_file.rel_path,
            language="html",
            purpose_hint=purpose,
            extraction_method="doc_parser+ast_treesitter" if merged_meta["inline_scripts"] else "doc_parser",
            imports=imports,
            exports=sorted(set(exports)),
            references=sorted(set(references)),
            symbols=symbols,
            edges=edges,
            chunks=chunks,
            metadata=merged_meta,
        )


class CssExtractor(BaseExtractor):
    supported_languages = ("css",)
    extractor_name = "css_parser"
    extractor_version = "1.0.0"

    def extract(self, scanned_file: ScannedFile) -> ExtractionResult:
        lines = self.read_text(scanned_file.abs_path)
        imports: list[dict] = []
        symbols: list[ExtractedSymbol] = []
        edges: list[ExtractedEdge] = []
        references: list[str] = []

        for lineno, line in enumerate(lines, start=1):
            imp = CSS_IMPORT_RE.search(line)
            if imp:
                target = imp.group(1).strip()
                imports.append({"module": target, "line": lineno})
                references.append(target)
                edges.append(
                    ExtractedEdge(
                        source_id=f"file::{scanned_file.rel_path}",
                        target_id=f"ref::{target}",
                        edge_type="imports",
                        status="verified",
                        confidence=0.95,
                        evidence=EvidenceRef(
                            file_path=scanned_file.rel_path,
                            line_start=lineno,
                            line_end=lineno,
                            source_hash=scanned_file.sha256,
                            snippet=line.strip()[:220],
                        ),
                        metadata={"tag": "css_import", "ref": target},
                    )
                )
            for u_m in CSS_URL_RE.finditer(line):
                u_ref = u_m.group(1).strip()
                if u_ref and not u_ref.startswith(("http://", "https://", "data:", "#")):
                    references.append(u_ref)
                    edges.append(
                        ExtractedEdge(
                            source_id=f"file::{scanned_file.rel_path}",
                            target_id=f"ref::{u_ref}",
                            edge_type="references_file",
                            status="verified",
                            confidence=0.92,
                            evidence=EvidenceRef(
                                file_path=scanned_file.rel_path,
                                line_start=lineno,
                                line_end=lineno,
                                source_hash=scanned_file.sha256,
                                snippet=line.strip()[:220],
                            ),
                            metadata={"tag": "css_url", "ref": u_ref},
                        )
                    )
            var_m = CSS_VAR_RE.search(line)
            if var_m:
                vname = var_m.group(1)
                symbols.append(
                    ExtractedSymbol(
                        symbol_id=self.make_symbol_id(scanned_file.rel_path, "css_token", vname, lineno),
                        name=vname,
                        qualified_name=vname,
                        kind="css_token",
                        language="css",
                        file_path=scanned_file.rel_path,
                        line_start=lineno,
                        line_end=lineno,
                        signature=line.strip()[:160],
                        extraction_method="doc_parser",
                    )
                )
            sel_m = CSS_SELECTOR_RE.match(line.strip())
            if sel_m and not line.strip().startswith("--"):
                sel = sel_m.group(1).strip()
                if len(sel) <= 80:
                    symbols.append(
                        ExtractedSymbol(
                            symbol_id=self.make_symbol_id(scanned_file.rel_path, "css_rule", sel, lineno),
                            name=sel,
                            qualified_name=sel,
                            kind="css_rule",
                            language="css",
                            file_path=scanned_file.rel_path,
                            line_start=lineno,
                            line_end=lineno,
                            signature=sel,
                            extraction_method="doc_parser",
                        )
                    )

        return ExtractionResult(
            file_path=scanned_file.rel_path,
            language="css",
            purpose_hint="Stylesheet defining layout, design tokens, or component styles",
            extraction_method="doc_parser",
            imports=imports,
            references=sorted(set(references)),
            symbols=symbols[:200],
            edges=edges,
            chunks=self.chunk_lines(scanned_file.rel_path, lines),
        )


class PdfExtractor(BaseExtractor):
    supported_languages = ("pdf",)
    extractor_name = "pdf_doc"
    extractor_version = "1.0.0"

    def extract(self, scanned_file: ScannedFile) -> ExtractionResult:
        warnings: list[str] = []
        symbols: list[ExtractedSymbol] = []
        chunks: list[TextChunk] = []

        try:
            from pypdf import PdfReader
        except ImportError:
            return ExtractionResult(
                file_path=scanned_file.rel_path,
                language="pdf",
                purpose_hint="PDF document (pypdf unavailable)",
                extraction_method="fallback_unavailable",
                warnings=["pypdf is not installed; PDF text extraction skipped."],
            )

        try:
            reader = PdfReader(str(Path(scanned_file.abs_path)))
            if reader.is_encrypted:
                warnings.append("PDF is encrypted; text extraction skipped.")
                return ExtractionResult(
                    file_path=scanned_file.rel_path,
                    language="pdf",
                    purpose_hint="Encrypted PDF document",
                    extraction_method="doc_parser",
                    warnings=warnings,
                )

            page_count = len(reader.pages)
            for page_idx, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if not text:
                    continue
                first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), f"Page {page_idx}")
                section_name = f"Page {page_idx}: {first_line[:70]}"
                sym_id = self.make_symbol_id(scanned_file.rel_path, "doc_section", f"page_{page_idx}", page_idx)
                symbols.append(
                    ExtractedSymbol(
                        symbol_id=sym_id,
                        name=section_name,
                        qualified_name=f"page_{page_idx}",
                        kind="doc_section",
                        language="pdf",
                        file_path=scanned_file.rel_path,
                        line_start=page_idx,
                        line_end=page_idx,
                        signature=f"PDF Page {page_idx}/{page_count}",
                        metadata={"page": page_idx, "page_count": page_count},
                        extraction_method="doc_parser",
                    )
                )
                chunks.append(
                    TextChunk(
                        chunk_id=f"{scanned_file.rel_path}::page::{page_idx}",
                        file_path=scanned_file.rel_path,
                        page=page_idx,
                        section=section_name,
                        symbol_id=sym_id,
                        content=text[:5000],
                    )
                )

            if not chunks:
                warnings.append("PDF yielded no extractable text (possibly scanned images).")
            return ExtractionResult(
                file_path=scanned_file.rel_path,
                language="pdf",
                purpose_hint=f"PDF document ({page_count} pages)",
                extraction_method="doc_parser",
                symbols=symbols,
                chunks=chunks,
                warnings=warnings,
                metadata={"page_count": page_count},
            )
        except Exception as exc:
            return ExtractionResult(
                file_path=scanned_file.rel_path,
                language="pdf",
                purpose_hint="PDF document (extraction error)",
                extraction_method="doc_parser",
                warnings=[f"Failed to parse PDF: {exc}"],
            )


class DocxExtractor(BaseExtractor):
    supported_languages = ("docx",)
    extractor_name = "docx_doc"
    extractor_version = "1.0.0"

    def extract(self, scanned_file: ScannedFile) -> ExtractionResult:
        try:
            from docx import Document
        except ImportError:
            return ExtractionResult(
                file_path=scanned_file.rel_path,
                language="docx",
                purpose_hint="Word document (python-docx unavailable)",
                extraction_method="fallback_unavailable",
                warnings=["python-docx is not installed; DOCX extraction skipped."],
            )

        try:
            doc = Document(str(Path(scanned_file.abs_path)))
            symbols: list[ExtractedSymbol] = []
            chunks: list[TextChunk] = []
            current_section = "Document Body"
            buffer: list[str] = []
            sec_counter = 0

            def flush_buffer() -> None:
                nonlocal sec_counter
                text = "\n".join(buffer).strip()
                if text:
                    sec_counter += 1
                    chunks.append(
                        TextChunk(
                            chunk_id=f"{scanned_file.rel_path}::sec::{sec_counter}",
                            file_path=scanned_file.rel_path,
                            section=current_section,
                            content=text[:4500],
                        )
                    )
                buffer.clear()

            for idx, para in enumerate(doc.paragraphs, start=1):
                txt = para.text.strip()
                if not txt:
                    continue
                style_name = (para.style.name if para.style else "") or ""
                if style_name.lower().startswith("heading"):
                    flush_buffer()
                    current_section = txt[:100]
                    symbols.append(
                        ExtractedSymbol(
                            symbol_id=self.make_symbol_id(scanned_file.rel_path, "doc_section", current_section, idx),
                            name=current_section,
                            qualified_name=current_section,
                            kind="doc_section",
                            language="docx",
                            file_path=scanned_file.rel_path,
                            line_start=idx,
                            line_end=idx,
                            signature=f"{style_name}: {current_section}",
                            metadata={"style": style_name, "section": current_section},
                            extraction_method="doc_parser",
                        )
                    )
                else:
                    buffer.append(txt)

            for table_idx, table in enumerate(doc.tables, start=1):
                rows_txt = []
                for row in table.rows:
                    cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                    if any(cells):
                        rows_txt.append(" | ".join(cells))
                if rows_txt:
                    buffer.append(f"[Table {table_idx}]\n" + "\n".join(rows_txt))

            flush_buffer()
            warnings: list[str] = []
            if not chunks:
                warnings.append("DOCX document contained no readable text paragraphs or tables.")
            return ExtractionResult(
                file_path=scanned_file.rel_path,
                language="docx",
                purpose_hint=f"Word document ({len(symbols)} headings, {len(chunks)} sections)",
                extraction_method="doc_parser",
                symbols=symbols,
                chunks=chunks,
                warnings=warnings,
            )
        except Exception as exc:
            return ExtractionResult(
                file_path=scanned_file.rel_path,
                language="docx",
                purpose_hint="Word document (extraction error)",
                extraction_method="doc_parser",
                warnings=[f"Failed to parse DOCX: {exc}"],
            )
