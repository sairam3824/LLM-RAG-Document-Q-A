"""Retrieval-Augmented Generation pipeline.

Retrieval runs fully offline (TF-IDF cosine).
"""

from __future__ import annotations

from pathlib import Path
from vectorstore import Chunk, VectorStore

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "data" / "index"

SYSTEM_PROMPT = (
    "You are a precise company-handbook assistant. Answer ONLY from the provided "
    "context. If the answer is not in the context, say you don't have that "
    "information. Cite the source filename in square brackets after each claim."
)


def _format_context(hits: list[tuple[Chunk, float]]) -> str:
    return "\n\n".join(f"[{c.doc}] {c.text}" for c, _ in hits)
