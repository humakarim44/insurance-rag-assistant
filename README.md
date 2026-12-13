# Insurance Policy RAG Assistant

A retrieval-augmented generation (RAG) assistant that answers questions about insurance policies
and cites the exact policy section each answer comes from. When the documents don't contain the
answer, it says so instead of guessing.

**Stack:** Python · LangChain · ChromaDB · sentence-transformers · Llama 3.3 70B on Groq · FastAPI · Streamlit · Docker · pytest · GitHub Actions

```mermaid
flowchart LR
    A[Policy PDFs / Markdown] --> B[Chunk by section<br/>800 chars, 120 overlap]
    B --> C[Embed<br/>all-MiniLM-L6-v2]
    C --> D[(ChromaDB<br/>cosine index)]
    Q[User question] --> E[Embed question]
    E --> D
    D --> F{Top-4 chunks<br/>relevance >= 0.30?}
    F -- no --> G["I couldn't find this"]
    F -- yes --> H[Llama 3.3 on Groq<br/>answer only from excerpts, cite n]
    H --> I[Answer + cited sources]
```

## Features

- **Grounded answers with citations.** Every sentence cites a numbered excerpt; the API returns the file, section and relevance score of each cited source.
- **Hallucination guardrail.** If no chunk passes the relevance threshold, the LLM is never called and the assistant replies that the answer isn't in the documents.
- **Section-aware chunking.** Markdown is split on headings before splitting by size, so each chunk knows its policy section. PDFs are split per page and keep page numbers.
- **Evaluation pipeline.** 21 labelled questions (including 3 the documents can't answer) measure hit rate, MRR, answer accuracy, citation rate, refusal accuracy and latency.
- **Production basics.** REST API with request validation and Swagger docs, config through environment variables, Docker image, offline unit tests and CI on every push.

## Quick start

```bash
git clone https://github.com/humakarim44/insurance-rag-assistant.git
cd insurance-rag-assistant
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

cp .env.example .env          # then paste your free Groq key from https://console.groq.com/keys

python -m app.ingest          # build the vector index from data/policies
uvicorn app.api:app --reload  # API on http://localhost:8000  (Swagger UI at /docs)
streamlit run ui/streamlit_app.py   # in a second terminal: chat UI on http://localhost:8501
```

Ask the API directly:

```bash
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "What is the waiting period for pre-existing conditions?"}'
```

### Docker

```bash
docker build -t insurance-rag .
docker run -p 8000:8000 --env-file .env insurance-rag
```

## Evaluation

```bash
python -m eval.run_eval --retrieval-only   # retrieval metrics, no API calls
python -m eval.run_eval                    # full evaluation with the LLM
```

The script writes a table to `eval/results.md`. Metrics are defined in [`eval/run_eval.py`](eval/run_eval.py).

## Tests

```bash
pytest -q
```

Tests run offline: a keyword-hashing embedding and a fake chat model replace the real models, so CI needs no API key.

## Project structure

```
app/
  config.py        settings from environment variables
  ingest.py        load -> chunk -> embed -> store
  vectorstore.py   embedding model and ChromaDB factories
  prompts.py       grounded-answer prompt
  rag.py           retrieval, guardrail, LLM call, citation parsing
  api.py           FastAPI service
ui/streamlit_app.py  chat UI that calls the API
eval/              labelled questions and evaluation script
tests/             unit and API tests
data/policies/     sample policies (fictional insurer)
docs/WALKTHROUGH.md  detailed explanation of the design
```

## Using your own documents

Put `.pdf`, `.md` or `.txt` files in `data/policies/` (or pass `--docs-dir`), run `python -m app.ingest`, and restart the API.

The sample policies describe a fictional insurer, "Crescent Shield Insurance", and are not real insurance terms.
