"""A tiny, dependency-light vector store.

Documents are split into overlapping chunks, embedded with a TF-IDF vectorizer
(so the whole retrieval path runs offline with no embedding API), and queried by
cosine similarity. Swap `TfidfVectorizer` for a real embedding model
(e.g. Voyage/OpenAI/sentence-transformers) and the rest of the code is unchanged.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Chunk:
    doc: str
    chunk_id: int
    text: str


def chunk_text(text: str, size: int = 60, overlap: int = 15) -> list[str]:
    """Split text into overlapping word windows."""
    words = text.split()
    if not words:
        return []
    if size <= overlap:
        raise ValueError("chunk size must be greater than overlap")
    chunks, start = [], 0
    while start < len(words):
        chunks.append(" ".join(words[start:start + size]))
        start += size - overlap
    return chunks


class VectorStore:
    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.matrix = None

    def build(self, docs: dict[str, str], size: int = 60, overlap: int = 15) -> None:
        self.chunks = []
        for doc_name, text in docs.items():
            for i, ch in enumerate(chunk_text(text, size, overlap)):
                self.chunks.append(Chunk(doc=doc_name, chunk_id=i, text=ch))
        corpus = [c.text for c in self.chunks]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(corpus)

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        assert self.vectorizer is not None, "build() the store first"
        qv = self.vectorizer.transform([query])
        sims = cosine_similarity(qv, self.matrix)[0]
        top = np.argsort(sims)[::-1][:k]
        return [(self.chunks[i], float(sims[i])) for i in top]

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        (path / "chunks.json").write_text(
            json.dumps([asdict(c) for c in self.chunks], indent=2))
        with (path / "model.pkl").open("wb") as f:
            pickle.dump({"vectorizer": self.vectorizer, "matrix": self.matrix}, f)

    @classmethod
    def load(cls, path: Path) -> "VectorStore":
        store = cls()
        chunks = json.loads((path / "chunks.json").read_text())
        store.chunks = [Chunk(**c) for c in chunks]
        with (path / "model.pkl").open("rb") as f:
            blob = pickle.load(f)
        store.vectorizer = blob["vectorizer"]
        store.matrix = blob["matrix"]
        return store
