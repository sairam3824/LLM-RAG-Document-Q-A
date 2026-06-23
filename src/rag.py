"""Retrieval-Augmented Generation pipeline.

Retrieval runs fully offline (TF-IDF cosine). Generation has three backends,
chosen automatically in priority order:
  1. Claude  — when ANTHROPIC_API_KEY is set to a real value.
  2. Local model — when USE_LOCAL_LLM=1 (or LOCAL_LLM_MODEL is set); talks to a
     local Ollama server over plain HTTP (no cloud key, no extra dependency).
  3. Extractive mock — stitches the retrieved chunks into a cited answer so the
     demo always runs with zero setup.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from vectorstore import Chunk, VectorStore

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "data" / "index"

# --- Placeholder. Export the real value before running for live generation: ---
#     export ANTHROPIC_API_KEY="sk-ant-..."
PLACEHOLDER_KEY = "sk-ant-REPLACE_ME"
MODEL = "claude-sonnet-4-6"

# --- Local model defaults (override via env vars) ---
LOCAL_LLM_URL = os.environ.get("LOCAL_LLM_URL", "http://localhost:11434")
LOCAL_LLM_MODEL = os.environ.get("LOCAL_LLM_MODEL", "llama3")

SYSTEM_PROMPT = (
    "You are a precise company-handbook assistant. Answer ONLY from the provided "
    "context. If the answer is not in the context, say you don't have that "
    "information. Cite the source filename in square brackets after each claim."
)


def _format_context(hits: list[tuple[Chunk, float]]) -> str:
    return "\n\n".join(f"[{c.doc}] {c.text}" for c, _ in hits)


def _local_requested() -> bool:
    return (os.environ.get("USE_LOCAL_LLM", "").lower() in {"1", "true", "yes"}
            or "LOCAL_LLM_MODEL" in os.environ)


def _generate_claude(key: str, context: str, question: str) -> str:
    import anthropic

    client = anthropic.Anthropic(api_key=key)
    msg = client.messages.create(
        model=MODEL, max_tokens=400, system=SYSTEM_PROMPT,
        messages=[{"role": "user",
                   "content": f"Context:\n{context}\n\nQuestion: {question}"}])
    return msg.content[0].text


def _generate_local(context: str, question: str) -> str:
    """Generate via a local Ollama server (Ollama /api/chat)."""
    payload = json.dumps({
        "model": LOCAL_LLM_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",
             "content": f"Context:\n{context}\n\nQuestion: {question}"}],
        "stream": False,
    }).encode()
    req = urllib.request.Request(
        LOCAL_LLM_URL.rstrip("/") + "/api/chat", data=payload,
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read())["message"]["content"]
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise RuntimeError(
                f"Local model '{LOCAL_LLM_MODEL}' not found. Pull it first: "
                f"ollama pull {LOCAL_LLM_MODEL}") from exc
        raise


def _mock_answer(hits: list[tuple[Chunk, float]]) -> str:
    """Offline fallback: stitch the retrieved chunks into a cited extract.

    The real LLM path synthesizes across all k chunks; this mirrors that by
    returning the deduplicated retrieved context with per-source citations,
    so the grounding fact is present whenever retrieval succeeded.
    """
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
    context = _format_context(hits)

    key = os.environ.get("ANTHROPIC_API_KEY", PLACEHOLDER_KEY)
    backend = "mock"
    try:
        if key and key != PLACEHOLDER_KEY:
            backend = "claude"
            text = _generate_claude(key, context, question)
        elif _local_requested():
            backend = "local"
            text = _generate_local(context, question)
        else:
            text = _mock_answer(hits)
    except Exception as exc:  # noqa: BLE001 - demo resilience
        text = f"[{backend} generation failed: {exc}] Falling back.\n" + \
            _mock_answer(hits)
        backend = "mock"

    return {
        "question": question,
        "answer": text,
        "backend": backend,
        "used_llm": backend != "mock",
        "sources": [{"doc": c.doc, "score": round(s, 3)} for c, s in hits],
    }


def main() -> None:
    import sys

    q = " ".join(sys.argv[1:]) or "How many PTO days do full-time employees get?"
    res = answer(q)
    print(f"\nQ: {res['question']}")
    print(f"A: {res['answer']}")
    print(f"\n(backend={res['backend']})  sources: {res['sources']}")


if __name__ == "__main__":
    main()
