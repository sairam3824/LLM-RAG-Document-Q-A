"""Build the vector index from the documents in data/docs/."""

from pathlib import Path

from vectorstore import VectorStore

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "docs"
INDEX = ROOT / "data" / "index"


def load_docs() -> dict[str, str]:
    if not DOCS.exists():
        raise SystemExit("No docs found. Run: python src/generate_docs.py")
    return {p.name: p.read_text() for p in sorted(DOCS.glob("*.txt"))}


def main() -> None:
    docs = load_docs()
    store = VectorStore()
    store.build(docs)
    store.save(INDEX)
    print(f"Indexed {len(docs)} docs into {len(store.chunks)} chunks -> {INDEX}")


if __name__ == "__main__":
    main()
