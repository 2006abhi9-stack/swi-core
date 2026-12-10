"""Extractor registry mapping file languages to modular Layer 2 adapters."""

from __future__ import annotations

from swi.extractors.base import BaseExtractor
from swi.extractors.configs import ConfigExtractor
from swi.extractors.documents import (
    CssExtractor,
    DocxExtractor,
    HtmlExtractor,
    MarkdownExtractor,
    PdfExtractor,
    PlainTextExtractor,
)
from swi.extractors.python_extractor import PythonExtractor
from swi.extractors.sql_extractor import SqlExtractor
from swi.extractors.treesitter_code import TreeSitterCodeExtractor
from swi.models import ExtractionResult, ScannedFile


class FallbackTextExtractor(BaseExtractor):
    """Clearly labelled fallback when no specialized parser exists for a text format."""

    supported_languages = ("fallback",)
    extractor_name = "fallback_text"
    extractor_version = "1.0.0"

    def extract(self, scanned_file: ScannedFile) -> ExtractionResult:
        lines = self.read_text(scanned_file.abs_path)
        return ExtractionResult(
            file_path=scanned_file.rel_path,
            language=scanned_file.language,
            purpose_hint=f"Text file ({scanned_file.language}; fallback chunking only)",
            extraction_method="fallback_text",
            chunks=self.chunk_lines(scanned_file.rel_path, lines),
            warnings=["No specialized parser registered; stored line chunks only without inventing symbols."],
        )


class ExtractorRegistry:
    def __init__(self) -> None:
        self._adapters: dict[str, BaseExtractor] = {}
        self._fallback = FallbackTextExtractor()

    def register(self, extractor: BaseExtractor) -> None:
        for lang in extractor.supported_languages:
            self._adapters[lang] = extractor

    def adapter_for_language(self, language: str) -> BaseExtractor:
        return self._adapters.get(language, self._fallback)

    def registered_languages(self) -> tuple[str, ...]:
        return tuple(sorted(set(self._adapters.keys()) | {"fallback"}))

    def base_version_for_language(self, language: str) -> str:
        adapter = self.adapter_for_language(language)
        return adapter.version_for_language(language)

    def effective_version_for_language(self, language: str, *, _visited: set[str] | None = None) -> str:
        """Compute effective extractor version including declared sub-extractor dependencies."""
        visited = set(_visited or ())
        if language in visited:
            return ""
        visited.add(language)
        adapter = self.adapter_for_language(language)
        base_ver = adapter.version_for_language(language)
        deps = sorted(set(adapter.dependencies_for_language(language)))
        if not deps:
            return base_ver
        dep_parts = [
            f"{dep}={self.effective_version_for_language(dep, _visited=visited)}"
            for dep in deps
        ]
        return f"{base_ver}|deps:{','.join(dep_parts)}"

    def extractor_versions_map(self) -> dict[str, str]:
        """Return deterministic map of language -> effective extractor version."""
        return {lang: self.effective_version_for_language(lang) for lang in self.registered_languages()}

    def extract(self, scanned_file: ScannedFile) -> ExtractionResult:
        adapter = self.adapter_for_language(scanned_file.language)
        return adapter.extract(scanned_file)


def create_default_registry() -> ExtractorRegistry:
    registry = ExtractorRegistry()
    for adapter in (
        PythonExtractor(),
        TreeSitterCodeExtractor(),
        SqlExtractor(),
        MarkdownExtractor(),
        PlainTextExtractor(),
        HtmlExtractor(),
        CssExtractor(),
        PdfExtractor(),
        DocxExtractor(),
        ConfigExtractor(),
    ):
        registry.register(adapter)
    return registry
