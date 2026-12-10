"""SQL schema & query extractor for tables, columns, foreign keys, and table accesses."""

from __future__ import annotations

import re

from swi.extractors.base import BaseExtractor
from swi.models import (
    EvidenceRef,
    ExtractedEdge,
    ExtractedSymbol,
    ExtractionResult,
    ScannedFile,
)

CREATE_TABLE_RE = re.compile(
    r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?(?:[`\"\[]?([A-Za-z_][A-Za-z0-9_]*)[`\"\]]?\.)?[`\"\[]?([A-Za-z_][A-Za-z0-9_]*)[`\"\]]?\s*\(",
    re.IGNORECASE,
)
CREATE_VIEW_RE = re.compile(
    r"CREATE\s+(?:OR\s+REPLACE\s+)?VIEW\s+(?:IF\s+NOT\s+EXISTS\s+)?(?:[`\"\[]?[A-Za-z_][A-Za-z0-9_]*[`\"\]]?\.)?[`\"\[]?([A-Za-z_][A-Za-z0-9_]*)[`\"\]]?",
    re.IGNORECASE,
)
REFERENCES_RE = re.compile(
    r"REFERENCES\s+(?:[`\"\[]?[A-Za-z_][A-Za-z0-9_]*[`\"\]]?\.)?[`\"\[]?([A-Za-z_][A-Za-z0-9_]*)[`\"\]]?",
    re.IGNORECASE,
)
DML_TABLE_RE = re.compile(
    r"\b(?:FROM|JOIN|INTO|UPDATE)\s+[`\"\[]?([A-Za-z_][A-Za-z0-9_]*)[`\"\]]?",
    re.IGNORECASE,
)


def _find_matching_paren(text: str, open_idx: int) -> int:
    depth = 0
    in_single = False
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if ch == "'" and (idx == 0 or text[idx - 1] != "\\"):
            in_single = not in_single
        elif not in_single:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return idx
    return len(text) - 1


class SqlExtractor(BaseExtractor):
    supported_languages = ("sql",)
    extractor_name = "sql_regex"
    extractor_version = "1.0.0"

    def extract(self, scanned_file: ScannedFile) -> ExtractionResult:
        lines = self.read_text(scanned_file.abs_path)
        raw = "\n".join(lines)
        symbols: list[ExtractedSymbol] = []
        edges: list[ExtractedEdge] = []
        tables: list[str] = []

        for m in CREATE_TABLE_RE.finditer(raw):
            table_name = m.group(2)
            tables.append(table_name)
            start_line = raw[: m.start()].count("\n") + 1
            open_paren = raw.find("(", m.start())
            close_paren = _find_matching_paren(raw, open_paren) if open_paren != -1 else m.end()
            end_line = raw[:close_paren].count("\n") + 1
            body = raw[open_paren + 1 : close_paren] if open_paren != -1 else ""

            cols: list[str] = []
            fks: list[str] = []
            for raw_item in body.splitlines():
                clean = raw_item.split("--")[0].strip().rstrip(",")
                if not clean:
                    continue
                upper = clean.upper()
                for ref_m in REFERENCES_RE.finditer(clean):
                    ref_table = ref_m.group(1)
                    fks.append(ref_table)
                    edges.append(
                        ExtractedEdge(
                            source_id=f"sql_table::{table_name.lower()}",
                            target_id=f"sql_table::{ref_table.lower()}",
                            edge_type="foreign_key",
                            status="verified",
                            confidence=1.0,
                            evidence=EvidenceRef(
                                file_path=scanned_file.rel_path,
                                line_start=start_line,
                                line_end=end_line,
                                symbol_name=table_name,
                                source_hash=scanned_file.sha256,
                                snippet=clean[:220],
                            ),
                        )
                    )
                if upper.startswith(("PRIMARY ", "FOREIGN ", "UNIQUE ", "CONSTRAINT ", "CHECK ", "INDEX ", "KEY ")):
                    continue
                col_name = clean.split()[0].strip("`\"[]")
                if col_name and col_name[0].isalpha():
                    cols.append(col_name)

            sym_id = self.make_symbol_id(scanned_file.rel_path, "sql_table", table_name, start_line)
            symbols.append(
                ExtractedSymbol(
                    symbol_id=sym_id,
                    name=table_name,
                    qualified_name=table_name,
                    kind="sql_table",
                    language="sql",
                    file_path=scanned_file.rel_path,
                    line_start=start_line,
                    line_end=end_line,
                    signature=f"CREATE TABLE {table_name} ({', '.join(cols[:8])}{'...' if len(cols) > 8 else ''})",
                    metadata={"columns": cols, "foreign_keys": sorted(set(fks))},
                    extraction_method="sql_parser",
                )
            )

        for m in CREATE_VIEW_RE.finditer(raw):
            view_name = m.group(1)
            start_line = raw[: m.start()].count("\n") + 1
            symbols.append(
                ExtractedSymbol(
                    symbol_id=self.make_symbol_id(scanned_file.rel_path, "sql_view", view_name, start_line),
                    name=view_name,
                    qualified_name=view_name,
                    kind="sql_table",
                    language="sql",
                    file_path=scanned_file.rel_path,
                    line_start=start_line,
                    line_end=start_line,
                    signature=f"CREATE VIEW {view_name}",
                    extraction_method="sql_parser",
                )
            )

        for lineno, line in enumerate(lines, start=1):
            clean = line.split("--")[0]
            if not clean.strip() or clean.strip().upper().startswith("CREATE "):
                continue
            for dm in DML_TABLE_RE.finditer(clean):
                tbl = dm.group(1)
                if tbl.upper() in {"SELECT", "WHERE", "SET", "VALUES", "NULL"}:
                    continue
                edges.append(
                    ExtractedEdge(
                        source_id=f"file::{scanned_file.rel_path}",
                        target_id=f"sql_table::{tbl.lower()}",
                        edge_type="interacts_with_table",
                        status="verified",
                        confidence=0.95,
                        evidence=EvidenceRef(
                            file_path=scanned_file.rel_path,
                            line_start=lineno,
                            line_end=lineno,
                            source_hash=scanned_file.sha256,
                            snippet=line.strip()[:220],
                        ),
                    )
                )

        purpose = (
            f"SQL schema/queries defining tables: {', '.join(tables)}"
            if tables
            else "SQL query or migration script"
        )
        return ExtractionResult(
            file_path=scanned_file.rel_path,
            language="sql",
            purpose_hint=purpose,
            extraction_method="sql_parser",
            symbols=symbols,
            edges=edges,
            chunks=self.chunk_lines(scanned_file.rel_path, lines),
        )
