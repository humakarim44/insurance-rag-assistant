"""Shared test fixtures.

Tests run offline and for free: a tiny keyword-hashing embedding replaces the real
sentence-transformer, and a fake chat model replaces the Groq LLM.
"""

import math
import re
import zlib
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import FakeListChatModel

from app.ingest import build_index
from app.rag import RAGPipeline
from app.vectorstore import get_vectorstore

DOCS_DIR = Path(__file__).resolve().parents[1] / "data" / "policies"
STOPWORDS = {"the", "a", "an", "is", "of", "to", "for", "on", "in", "my", "i", "do", "what", "how", "and", "or", "be", "are"}


class KeywordHashEmbeddings(Embeddings):
    """Bag-of-words vectors: texts that share words get similar vectors. Crude but deterministic."""

    dim = 512

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if word not in STOPWORDS:
                vec[zlib.crc32(word.encode()) % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


@pytest.fixture
def embeddings():
    return KeywordHashEmbeddings()


@pytest.fixture
def vectorstore(tmp_path, embeddings):
    build_index(docs_dir=DOCS_DIR, embeddings=embeddings, persist_dir=str(tmp_path), collection_name="test")
    return get_vectorstore(embeddings=embeddings, persist_dir=str(tmp_path), collection_name="test")


@pytest.fixture
def make_pipeline(vectorstore):
    def _make(responses: list[str], min_relevance: float = 0.05) -> RAGPipeline:
        return RAGPipeline(vectorstore=vectorstore, llm=FakeListChatModel(responses=responses),
                           top_k=4, min_relevance=min_relevance)

    return _make
