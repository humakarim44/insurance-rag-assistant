"""The RAG pipeline: retrieve relevant chunks, then ask the LLM to answer from them with citations.

    question -> vector search (top-k) -> relevance filter -> numbered context -> LLM -> answer + sources
"""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.vectorstores import VectorStore

from app.config import get_settings
from app.prompts import NOT_FOUND_ANSWER, QA_PROMPT

CITATION_PATTERN = re.compile(r"\[(\d+)\]")


@dataclass
class Source:
    number: int  # the [n] used in the answer
    source: str  # file name
    section: str | None
    page: int | None
    relevance: float
    snippet: str


@dataclass
class RAGAnswer:
    question: str
    answer: str
    sources: list[Source] = field(default_factory=list)
    found: bool = True  # False when nothing relevant was retrieved
    latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def get_llm() -> BaseChatModel:
    from langchain_groq import ChatGroq

    s = get_settings()
    if not s.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
    return ChatGroq(model=s.llm_model, temperature=s.llm_temperature, api_key=s.groq_api_key)


def format_context(docs: list[Document]) -> str:
    """Number each chunk so the LLM can cite it as [1], [2], ..."""
    blocks = []
    for i, doc in enumerate(docs, start=1):
        location = doc.metadata.get("section") or (f"page {doc.metadata['page']}" if "page" in doc.metadata else "")
        header = f"[{i}] {doc.metadata.get('source', 'unknown')}" + (f" - {location}" if location else "")
        blocks.append(f"{header}\n{doc.page_content.strip()}")
    return "\n\n".join(blocks)


def extract_citations(answer: str, max_number: int) -> list[int]:
    """Return the excerpt numbers cited in the answer, in order of first use, ignoring invalid ones."""
    seen: list[int] = []
    for match in CITATION_PATTERN.findall(answer):
        n = int(match)
        if 1 <= n <= max_number and n not in seen:
            seen.append(n)
    return seen


class RAGPipeline:
    def __init__(
        self,
        vectorstore: VectorStore,
        llm: BaseChatModel,
        top_k: int | None = None,
        min_relevance: float | None = None,
    ):
        s = get_settings()
        self.vectorstore = vectorstore
        self.llm = llm
        self.top_k = top_k if top_k is not None else s.top_k
        self.min_relevance = min_relevance if min_relevance is not None else s.min_relevance
        # LangChain Expression Language (LCEL): prompt -> model -> plain string.
        # llm can be None for retrieval-only use (see eval/run_eval.py --retrieval-only).
        self.chain = QA_PROMPT | self.llm | StrOutputParser() if llm is not None else None

    def retrieve(self, question: str) -> list[tuple[Document, float]]:
        """Top-k chunks with relevance scores (0-1), keeping only those above the threshold."""
        results = self.vectorstore.similarity_search_with_relevance_scores(question, k=self.top_k)
        return [(doc, score) for doc, score in results if score >= self.min_relevance]

    def answer(self, question: str) -> RAGAnswer:
        start = time.perf_counter()
        hits = self.retrieve(question)

        # Guardrail: with nothing relevant retrieved, do not call the LLM at all.
        # This prevents made-up answers and saves an API call.
        if not hits:
            return RAGAnswer(
                question=question,
                answer=NOT_FOUND_ANSWER,
                found=False,
                latency_ms=round((time.perf_counter() - start) * 1000, 1),
            )

        docs = [doc for doc, _ in hits]
        text = self.chain.invoke({"context": format_context(docs), "question": question}).strip()

        cited = extract_citations(text, max_number=len(docs))
        sources = [
            Source(
                number=n,
                source=docs[n - 1].metadata.get("source", "unknown"),
                section=docs[n - 1].metadata.get("subsection") or docs[n - 1].metadata.get("section"),
                page=docs[n - 1].metadata.get("page"),
                relevance=round(hits[n - 1][1], 3),
                snippet=docs[n - 1].page_content.strip()[:300],
            )
            for n in cited
        ]
        return RAGAnswer(
            question=question,
            answer=text,
            sources=sources,
            found=NOT_FOUND_ANSWER not in text,
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
        )


def build_default_pipeline() -> RAGPipeline:
    """The pipeline used by the API and the evaluation script, wired to the real models."""
    from app.vectorstore import get_vectorstore

    return RAGPipeline(vectorstore=get_vectorstore(), llm=get_llm())
