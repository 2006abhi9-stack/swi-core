"""Lightweight local-first deterministic vector embedder for hybrid semantic search."""

from __future__ import annotations

import hashlib
import re
from typing import Sequence

import numpy as np

TOKEN_SPLIT_RE = re.compile(r"[A-Za-z0-9]+")
CAMEL_SPLIT_RE = re.compile(r"([a-z0-9])([A-Z])")


def tokenize_code_and_prose(text: str) -> list[str]:
    """Split camelCase, snake_case, and prose into normalized sub-tokens."""
    expanded = CAMEL_SPLIT_RE.sub(r"\1 \2", text)
    raw_tokens = TOKEN_SPLIT_RE.findall(expanded.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        if len(tok) < 2:
            continue
        tokens.append(tok)
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                tokens.append("~" + tok[i : i + 3])
    return tokens


class LocalTextEmbedder:
    """Feature-hashed L2-normalized embedding (zero external dependencies or network)."""

    def __init__(self, dims: int = 256) -> None:
        self.dims = dims

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dims, dtype=np.float32)
        tokens = tokenize_code_and_prose(text)
        if not tokens:
            return vec
        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dims
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            weight = 1.0 if not tok.startswith("~") else 0.45
            vec[idx] += sign * weight
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    @staticmethod
    def to_blob(vec: np.ndarray) -> bytes:
        return vec.astype(np.float32).tobytes()

    @staticmethod
    def from_blob(blob: bytes | None, dims: int | None = None) -> np.ndarray | None:
        if not blob:
            return None
        arr = np.frombuffer(blob, dtype=np.float32)
        if dims is not None and arr.shape[0] != dims:
            return None
        return arr

    def rank_with_vector(
        self,
        qvec: np.ndarray,
        items: Sequence[tuple[str, bytes | None]],
        top_k: int = 12,
    ) -> list[tuple[str, float]]:
        qnorm = float(np.linalg.norm(qvec))
        if qnorm == 0.0:
            return []
        qdims = int(qvec.shape[0])
        scored: list[tuple[str, float]] = []
        for item_id, blob in items:
            ivec = self.from_blob(blob, qdims)
            if ivec is None:
                continue
            sim = float(np.dot(qvec, ivec))
            if sim > 0.05:
                scored.append((item_id, sim))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    def rank(self, query: str, items: Sequence[tuple[str, bytes | None]], top_k: int = 12) -> list[tuple[str, float]]:
        return self.rank_with_vector(self.embed(query), items, top_k=top_k)
