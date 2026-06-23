# LLM RAG Document Q&A

A compact, dependency-light **Retrieval-Augmented Generation (RAG)** system that
answers questions over a small company-handbook corpus. It ships with a seeded
knowledge base, an offline retrieval pipeline, three pluggable generation
backends, an evaluation harness, and a Streamlit chat UI.

The whole thing runs **with zero setup and no API key** — retrieval is fully
offline (TF-IDF cosine), and generation falls back to a cited extractive answer
so the demo always works. Add a Claude key or a local Ollama model to get true
generative answers.

---

## Features

- **Offline retrieval** — documents are chunked and embedded with a TF-IDF
  vectorizer, queried by cosine similarity. No embedding API required.
- **Three generation backends**, chosen automatically in priority order:
  1. **Claude** — when `ANTHROPIC_API_KEY` is set to a real value.
  2. **Local model** — when `USE_LOCAL_LLM=1`, via a local [Ollama](https://ollama.com) server.
  3. **Extractive mock** — stitches retrieved chunks into a cited answer; needs nothing.
- **Evaluation harness** — retrieval hit-rate and answer accuracy over a labelled
  gold question set, with a hook for LLM-as-judge faithfulness scoring.
- **Streamlit chat UI** — ask questions and inspect the retrieved sources and scores.
- **Swappable components** — replace `TfidfVectorizer` with any real embedding
  model (Voyage / OpenAI / sentence-transformers) and the rest is unchanged.

---

## Project structure

```
llm-rag-document-qa/
├── app.py                  # Streamlit chat UI
├── run.sh                  # Build → index → evaluate → sample query
├── requirements.txt
├── data/
│   ├── docs/               # Seeded knowledge base (.txt)
│   └── index/              # Built vector index (generated)
├── reports/
│   └── eval.json           # Latest evaluation report (generated)
└── src/
    ├── generate_docs.py    # Writes the sample corpus
    ├── ingest.py           # Builds + saves the vector index
    ├── vectorstore.py      # Chunking + TF-IDF vector store
    ├── rag.py              # Retrieval + generation pipeline (+ CLI)
    └── evaluate.py         # Evaluation harness
```

---

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Build the knowledge base and index it
python3 src/generate_docs.py
python3 src/ingest.py

# 3. Ask a question from the CLI
python3 src/rag.py "How many PTO days do full-time employees get?"

# 4. Launch the chat UI
streamlit run app.py
```

Or run the whole pipeline (install → build → index → evaluate → sample query)
in one shot:

```bash
./run.sh
```

---

## Choosing a generation backend

Retrieval is always offline. The generation step is selected automatically:

| Priority | Backend | How to enable |
|----------|---------|---------------|
| 1 | **Claude** | `export ANTHROPIC_API_KEY="sk-ant-..."` |
| 2 | **Local (Ollama)** | `export USE_LOCAL_LLM=1` and optionally `export LOCAL_LLM_MODEL="qwen3:4b"` (needs a running [Ollama](https://ollama.com) server) |
| 3 | **Extractive mock** | nothing — the default fallback |

With no key and no local model set, the system runs fully offline and returns
extractive cited answers, so it always produces a grounded response.

### Local model environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `USE_LOCAL_LLM` | _unset_ | Set to `1`/`true`/`yes` to request the local backend |
| `LOCAL_LLM_URL` | `http://localhost:11434` | Ollama server URL |
| `LOCAL_LLM_MODEL` | `llama3` | Any model pulled into Ollama |

---

## Evaluation

The harness scores two metrics over a labelled gold question set in
`src/evaluate.py`:

- **Retrieval hit-rate** — did the gold source document appear in the top-k chunks?
- **Answer accuracy** — does the answer contain the expected fact token?

```bash
python3 src/evaluate.py
# Retrieval hit-rate: 100%  Answer accuracy: 100%
# Report -> reports/eval.json
```

A real deployment would add an LLM-as-judge faithfulness score; the hook for it
is `llm_judge()` (uses Claude when a key is present, else a lexical proxy).

---

## How it works

1. **`generate_docs.py`** writes a fictional "Northwind Robotics" handbook so
   there are unambiguous ground-truth answers to evaluate against.
2. **`vectorstore.py`** splits each document into overlapping word windows,
   fits a TF-IDF vectorizer over the chunks, and serves cosine-similarity search.
3. **`ingest.py`** builds the index and persists it to `data/index/`.
4. **`rag.py`** retrieves the top-k chunks, formats them as cited context, and
   passes them to the active generation backend with a strict
   "answer only from context and cite sources" system prompt.
5. **`evaluate.py`** runs the gold set through the pipeline and reports metrics.
6. **`app.py`** wraps it all in a Streamlit chat UI.

---

## Requirements

- Python 3.10+
- `numpy`, `scikit-learn`, `anthropic`, `streamlit` (see `requirements.txt`)

---

## License

Released under the [MIT License](LICENSE). 