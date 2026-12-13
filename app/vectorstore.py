"""Factories for the embedding model and the Chroma vector store.

Both are created through functions so tests can pass in fake embeddings and a temporary folder.
"""

from __future__ import annotations

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from app.config import get_settings


def get_embeddings() -> Embeddings:
    # Imported here so the heavy torch dependency only loads when real embeddings are needed.
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=get_settings().embedding_model,
        encode_kwargs={"normalize_embeddings": True},  # unit vectors, so cosine similarity is meaningful
    )


def get_vectorstore(
    embeddings: Embeddings | None = None,
    persist_dir: str | None = None,
    collection_name: str | None = None,
) -> Chroma:
    s = get_settings()
    return Chroma(
        collection_name=collection_name or s.collection_name,
        embedding_function=embeddings or get_embeddings(),
        persist_directory=persist_dir or s.chroma_dir,
        # Cosine distance: relevance score = 1 - cosine distance, which is easy to threshold.
        collection_metadata={"hnsw:space": "cosine"},
    )
