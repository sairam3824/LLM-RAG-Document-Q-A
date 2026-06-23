#!/usr/bin/env bash
# Build the knowledge base, index it, run the evaluation, and launch the UI.
set -e
cd "$(dirname "$0")"

pip install -r requirements.txt
python3 src/generate_docs.py
python3 src/ingest.py
python3 src/evaluate.py
echo ""
echo "Sample query:"
python3 src/rag.py "How many PTO days do full-time employees get?"
echo ""
echo "Launch the chat UI with:  streamlit run app.py"
