"""Layer 2: Extensible extraction adapters and framework detector."""

from swi.extractors.base import BaseExtractor
from swi.extractors.registry import ExtractorRegistry, create_default_registry

__all__ = ["BaseExtractor", "ExtractorRegistry", "create_default_registry"]
