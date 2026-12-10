"""Layer 4: Hybrid Knowledge System (Relational + Graph + FTS5 + Vector + Snapshots)."""

from swi.knowledge.store import KnowledgeStore
from swi.knowledge.vectors import LocalTextEmbedder

__all__ = ["KnowledgeStore", "LocalTextEmbedder"]
