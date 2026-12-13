# Walkthrough: how this project works and how to explain it

Read this alongside the code. Each section maps to one file, says what it does, why it was built
that way, and what an interviewer is likely to ask about it.

---

## 1. The problem in one paragraph

Insurance customers and support agents need quick answers to questions like "Is IVF covered?" or
"What's my deductible?". The answers are buried in long policy documents. A plain LLM would answer
from its general knowledge and could invent terms that aren't in the policy, which is dangerous in
insurance. RAG fixes this: first **retrieve** the relevant passages from the actual policy, then have
the LLM **generate** an answer using only those passages, and show the sources so a human can check.

**30-second pitch for interviews:**
> "I built a RAG assistant for insurance policy Q&A. Documents are chunked by section, embedded with
> a sentence-transformer and stored in ChromaDB. At question time I retrieve the top 4 chunks, drop
> any below a relevance threshold, and pass the rest as numbered excerpts to Llama 3.3 on Groq, which
> must cite them. If nothing relevant is retrieved, the LLM isn't called and the assistant says it
> can't find the answer. It's served through FastAPI, has a Streamlit UI, is Dockerized, and I
> evaluate it on a labelled set for hit rate, MRR, answer accuracy and refusal accuracy."

---

## 2. Two phases

| Phase | When it runs | File | Steps |
| --- | --- | --- | --- |
| Indexing (offline) | Once, or when documents change | `app/ingest.py` | load files → split into chunks → embed → store in ChromaDB |
| Answering (online) | Every question | `app/rag.py` | embed question → search ChromaDB → filter → prompt LLM → parse citations |

---

## 3. File by file

### `app/config.py`: settings
Uses **pydantic-settings**: each field reads from an environment variable of the same name
(`GROQ_API_KEY`, `TOP_K`, ...) or from `.env`. The API key never sits in code or in Git.
`@lru_cache` makes `get_settings()` build the object once.

**Q: Why environment variables?** The same code runs locally, in Docker and in CI. Only the
environment changes (12-factor app principle), and secrets stay out of the repository.

### `app/ingest.py`: indexing
1. **`load_documents`**: reads `.md`/`.txt` whole and `.pdf` page by page with `pypdf`, keeping
   `source` and `page` metadata for citations.
2. **`split_documents`**: two-stage chunking.
   - `MarkdownHeaderTextSplitter` cuts at `#`, `##` and `###` headings, so a chunk never mixes two
     policy sections and records its section name in metadata.
   - `RecursiveCharacterTextSplitter` then cuts long sections to at most **800 characters** with
     **120 characters of overlap**. It tries to split on paragraphs first, then lines, then words.
   - Each chunk gets a stable id (a SHA-1 hash of file, position and text).
3. **`build_index`**: resets the collection and adds all chunks with their ids, so re-running
   ingestion never creates duplicates and deleted files disappear from the index.

**Q: How did you choose chunk size?** Small chunks are precise but can lose context; big chunks
carry context but dilute the embedding and waste prompt tokens. 800 characters (~150-200 words)
fits one policy clause plus its context. The overlap keeps a sentence cut at a boundary whole in at
least one chunk. *Try 400 and 1500 yourself, run the evaluation, and quote your own numbers.*

**Q: Why split by headings first?** Policy documents are structured by sections (Exclusions,
Waiting Periods). Splitting on those keeps related rules together and lets the answer cite the section.

### `app/vectorstore.py`: embeddings and vector database
- **Embedding model:** `all-MiniLM-L6-v2` turns text into a 384-number vector so that texts with
  similar meaning get nearby vectors. It's small (~90 MB), free and runs on CPU.
  `normalize_embeddings=True` makes every vector length 1.
- **ChromaDB** stores the vectors on disk (`chroma_db/`) and finds the nearest ones quickly using an
  HNSW index (a graph-based approximate nearest-neighbour search).
- **Cosine space:** relevance = 1 - cosine distance, a score between 0 and 1 that is easy to threshold.

**Q: Why ChromaDB and not Pinecone/FAISS?** Chroma is open source, runs locally with no account and
persists to disk, which suits a project of this size. FAISS is a library without persistence or
metadata filtering out of the box; Pinecone is a managed cloud service, better at large scale.
LangChain's `VectorStore` interface means swapping is a one-file change.

### `app/prompts.py`: the prompt
The system prompt numbers each excerpt and sets rules: use only the excerpts, cite `[n]` after every
fact, quote amounts exactly, state conditions, and reply with a fixed sentence when the answer is
missing. Temperature is 0 for consistent, factual answers.

**Q: How do you reduce hallucination?** Three layers: (1) the relevance threshold, so the LLM never
sees an empty or irrelevant context; (2) the prompt restricts it to the excerpts and gives it an exact
refusal sentence; (3) citations let a user verify each claim, and the evaluation measures refusal
accuracy on questions the documents can't answer.

### `app/rag.py`: the pipeline
- **`retrieve`**: `similarity_search_with_relevance_scores(question, k=4)`, then keeps chunks with
  score ≥ `min_relevance` (0.30).
- **Guardrail**: if nothing survives the filter, return the "couldn't find" answer without calling
  the LLM. That prevents made-up answers and saves an API call.
- **`format_context`**: builds `[1] health_policy.md - 3. Waiting Periods` + chunk text, and so on.
- **The chain**: `QA_PROMPT | llm | StrOutputParser()` is LangChain Expression Language (LCEL):
  fill the prompt, call the model, return plain text.
- **`extract_citations`**: a regex finds `[n]` in the answer and returns only the sources the LLM
  actually cited, ignoring numbers that don't exist.
- Latency is measured for every answer.

**Q: What is k and why 4?** k is how many chunks are retrieved. Too few and the answer may be missed;
too many adds noise and cost. With chunks of 800 characters, 4 chunks is about 3,200 characters of context.

**Q: What would you improve?** Hybrid search (BM25 keywords + vectors) for exact terms like "FIR"
or policy numbers; a cross-encoder reranker after retrieval; conversation memory for follow-up
questions; streaming responses; metadata filters (e.g. only the motor policy); caching frequent
questions; LLM-as-judge evaluation for faithfulness (e.g. RAGAS).

### `app/api.py`: FastAPI service
- `GET /health` for load balancers and container health checks.
- `POST /ask` takes `{"question": "..."}`. **Pydantic** validates it (3-500 characters, otherwise 422)
  and defines the response shape, which also generates the Swagger page at `/docs`.
- `Depends(get_pipeline)` injects the pipeline. `@lru_cache` builds it once, because loading the
  embedding model is slow. Tests replace it with `app.dependency_overrides`.
- LLM failures return **502** with a message instead of crashing, and every request is logged with its latency.

### `ui/streamlit_app.py`: chat UI
A thin client: it sends the question to the API and shows the answer with an expandable list of
sources. The UI and the model are separate services, which is how it would run in production.

### `eval/`: evaluation
`questions.jsonl` holds 21 questions with the policy file that should be retrieved and keywords the
answer must contain. 3 questions can't be answered from the documents on purpose.

| Metric | Measures |
| --- | --- |
| Hit rate@4 | Was the right policy file in the top 4 chunks? |
| MRR | How high was it ranked? 1.0 = always first |
| Answer accuracy | Does the answer contain the expected facts? |
| Citation rate | Did the answer cite a source? |
| Refusal accuracy | On unanswerable questions, did it refuse instead of inventing? |
| Mean latency | Seconds per answer, end to end |

**Q: How do you know your RAG system works?** "I built a labelled evaluation set and measure
retrieval and answer quality separately, so I can tell whether a wrong answer came from retrieval or
generation." Run it and put your real numbers in the README and on your CV.

### `tests/`: tests
They run offline in under 2 seconds: `KeywordHashEmbeddings` (bag-of-words hashing) stands in for
the real embedding model and `FakeListChatModel` returns canned LLM answers. They check chunking and
metadata, duplicate-free re-indexing, correct retrieval, the guardrail, citation parsing and the API.

### `Dockerfile` and `.github/workflows/ci.yml`
The image installs CPU-only PyTorch (much smaller), builds the index during the build, and starts
uvicorn. GitHub Actions installs the dependencies and runs `pytest` on every push and pull request.

---

## 4. Run it yourself, in this order

1. Get a free Groq key at https://console.groq.com/keys and put it in `.env`.
2. `pip install -r requirements-dev.txt`, then `pytest -q` (all should pass).
3. `python -m app.ingest`, and check how many chunks were indexed.
4. `uvicorn app.api:app --reload`, open http://localhost:8000/docs and try `/ask`.
5. Ask something the policies don't cover and watch it refuse.
6. `python -m eval.run_eval` and read `eval/results.md`.
7. `streamlit run ui/streamlit_app.py`, then take a screenshot for the README.

## 5. Make it yours (do these, and commit each one yourself)

Interviewers ask "what did *you* decide?". These small experiments give you real answers:

1. **Chunk-size experiment:** run the evaluation with `CHUNK_SIZE` 400, 800 and 1500 and add a
   results table to the README.
2. **Add a real PDF:** download a public insurance policy wording PDF, ingest it, and add 5 questions
   about it to the evaluation set.
3. **Add a reranker or hybrid search,** then show the before/after MRR.
4. **Add a `policy_type` filter** to `/ask` (health, motor or travel) using Chroma metadata filtering.
5. **Deploy** the Streamlit app on Hugging Face Spaces or Render, and put the live link in the README and your CV.

## 6. Glossary

- **Embedding:** a list of numbers representing the meaning of a text.
- **Vector database:** stores embeddings and finds the most similar ones to a query vector.
- **Cosine similarity:** how closely two vectors point in the same direction (1 = same meaning).
- **HNSW:** the approximate nearest-neighbour index Chroma uses for fast search.
- **LCEL:** LangChain's `|` syntax for chaining prompt → model → parser.
- **Grounding:** making the model answer from provided sources rather than its memory.
- **MRR:** mean reciprocal rank, the average of 1/rank of the first correct result.
