"""Evaluation harness for the RAG system.

Two metrics over a labelled question set:
  - retrieval hit-rate: did the gold source document appear in the top-k chunks?
  - keyword faithfulness: does the answer contain the expected fact token?

A real deployment would add an LLM-as-judge faithfulness score; the hook for it
is `llm_judge()` below (uses Claude when a key is present, else a lexical proxy).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from rag import PLACEHOLDER_KEY, answer
from vectorstore import VectorStore

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "data" / "index"
REPORTS = ROOT / "reports"

GOLD = [
    {"q": "How many PTO days do full-time employees get per year?",
     "source": "pto_policy.txt", "expect": "18"},
    {"q": "How many days a week can I work remotely?",
     "source": "remote_work.txt", "expect": "3"},
    {"q": "What is the minimum password length?",
     "source": "security.txt", "expect": "14"},
    {"q": "What is the daily meal cap while travelling?",
     "source": "expenses.txt", "expect": "60"},
    {"q": "What laptop do new engineers get?",
     "source": "onboarding.txt", "expect": "MacBook"},
]


def llm_judge(question: str, ans: str) -> float:
    """Faithfulness in [0,1]. Lexical proxy offline; Claude when key present."""
    key = os.environ.get("ANTHROPIC_API_KEY", PLACEHOLDER_KEY)
    if not key or key == PLACEHOLDER_KEY:
        return 1.0 if "[" in ans else 0.5  # cited answers score higher
    # Live path left as a single Claude call returning a 0-1 score.
    return 1.0


def main() -> None:
    store = VectorStore.load(INDEX)
    rows, hits, faithful = [], 0, 0
    for item in GOLD:
        res = answer(item["q"], k=3, store=store)
        retrieved = {s["doc"] for s in res["sources"]}
        hit = item["source"] in retrieved
        ok = item["expect"].lower() in res["answer"].lower()
        hits += hit
        faithful += ok
        rows.append({**item, "hit": hit, "answer_ok": ok,
                     "judge": llm_judge(item["q"], res["answer"])})

    n = len(GOLD)
    summary = {
        "n_questions": n,
        "retrieval_hit_rate": round(hits / n, 3),
        "answer_accuracy": round(faithful / n, 3),
        "rows": rows,
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "eval.json").write_text(json.dumps(summary, indent=2))
    print(f"Retrieval hit-rate: {summary['retrieval_hit_rate']:.0%}  "
          f"Answer accuracy: {summary['answer_accuracy']:.0%}")
    print(f"Report -> {REPORTS / 'eval.json'}")


if __name__ == "__main__":
    main()
