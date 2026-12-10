"""Common interfaces and helpers for Layer 2 extractors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from swi.models import ExtractionResult, ScannedFile, TextChunk


class BaseExtractor(ABC):
    """Language- and format-agnostic interface for file extractors."""

    supported_languages: tuple[str, ...] = ()
    extractor_name: str = "base"
    extractor_version: str = "1.0.0"
    language_versions: dict[str, str] = {}
    transitive_language_deps: dict[str, tuple[str, ...]] = {}

    def version_for_language(self, language: str) -> str:
        """Return effective parser version for a specific language."""
        sub_ver = self.language_versions.get(language)
        if sub_ver:
            return f"{self.extractor_version}+{sub_ver}"
        return str(self.extractor_version)

    def dependencies_for_language(self, language: str) -> tuple[str, ...]:
        """Return upstream language extractors invoked when parsing this language."""
        return tuple(self.transitive_language_deps.get(language, ()))

    @abstractmethod
    def extract(self, scanned_file: ScannedFile) -> ExtractionResult:
        """Extract symbols, edges, references, and searchable chunks from a scanned file."""

    @staticmethod
    def read_text(path: str | Path) -> list[str]:
        with Path(path).open("r", encoding="utf-8", errors="replace") as handle:
            return handle.read().splitlines()

    @staticmethod
    def make_symbol_id(file_path: str, kind: str, qualified_name: str, line_start: int = 0) -> str:
        return f"{file_path}::{kind}::{qualified_name}@{line_start}"

    @staticmethod
    def snippet(lines: list[str], line_start: int, line_end: int, max_chars: int = 280) -> str:
        if not lines:
            return ""
        s = max(1, line_start) - 1
        e = min(len(lines), max(line_start, line_end))
        joined = "\n".join(lines[s:e]).strip()
        if len(joined) > max_chars:
            return joined[: max_chars - 3] + "..."
        return joined

    @staticmethod
    def chunk_lines(
        file_path: str,
        lines: list[str],
        window_lines: int = 45,
        overlap: int = 8,
        section: str | None = None,
    ) -> list[TextChunk]:
        if not lines:
            return []
        chunks: list[TextChunk] = []
        step = max(1, window_lines - overlap)
        idx = 0
        chunk_num = 0
        while idx < len(lines):
            start = idx + 1
            end = min(len(lines), idx + window_lines)
            content = "\n".join(lines[idx:end]).strip()
            if content:
                chunk_num += 1
                chunks.append(
                    TextChunk(
                        chunk_id=f"{file_path}::chunk::{chunk_num}",
                        file_path=file_path,
                        line_start=start,
                        line_end=end,
                        section=section,
                        content=content,
                    )
                )
            if end >= len(lines):
                break
            idx += step
        return chunks
