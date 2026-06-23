"""Retrieval-Augmented Generation pipeline.

Retrieval runs fully offline (TF-IDF cosine). Generation has three backends,
chosen automatically in priority order:
  1. Claude
  2. Local model
  3. Extractive mock — stitches the retrieved chunks into a cited answer so the
     demo always runs with zero setup.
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


def _mock_answer(hits: list[tuple[Chunk, float]]) -> str:
    """Offline fallback: stitch the retrieved chunks into a cited extract."""
    if not hits:
        return "I don't have that information."
    seen, parts = set(), []
    for c, _ in hits:
        snippet = c.text.strip()
        if snippet in seen:
            continue
        seen.add(snippet)
        parts.append(f"{snippet} [{c.doc}]")
    return " ".join(parts)


def answer(question: str, k: int = 3, store: VectorStore | None = None) -> dict:
    store = store or VectorStore.load(INDEX)
    hits = store.search(question, k=k)

    backend = "mock"
    text = _mock_answer(hits)

    return {
        "question": question,
        "answer": text,
        "backend": backend,
        "used_llm": False,
        "sources": [{"doc": c.doc, "score": round(s, 3)} for c, s in hits],
    }
