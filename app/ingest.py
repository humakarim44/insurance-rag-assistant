"""Ingestion: load policy documents, split them into chunks, embed them and store them in ChromaDB.

Run it from the project root:

    python -m app.ingest

Pipeline:  files  ->  Documents  ->  chunks (with metadata)  ->  embeddings  ->  ChromaDB
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import get_settings
from app.vectorstore import get_embeddings, get_vectorstore

SUPPORTED_SUFFIXES = {".md", ".txt", ".pdf"}


# ---------------------------------------------------------------------------
# 1. Loading
# ---------------------------------------------------------------------------
def load_documents(docs_dir: str | Path) -> list[Document]:
    """Read every supported file in docs_dir.

    Markdown/text files become one Document each. PDFs become one Document per page,
    so the page number can be shown in citations.
    """
    docs: list[Document] = []
    for path in sorted(Path(docs_dir).glob("**/*")):
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        if path.suffix.lower() == ".pdf":
            reader = PdfReader(str(path))
            for page_number, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    docs.append(Document(page_content=text, metadata={"source": path.name, "page": page_number}))
        else:
            docs.append(Document(page_content=path.read_text(encoding="utf-8"), metadata={"source": path.name}))
    return docs


# ---------------------------------------------------------------------------
# 2. Chunking
# ---------------------------------------------------------------------------
def split_documents(docs: list[Document], chunk_size: int = 800, chunk_overlap: int = 120) -> list[Document]:
    """Split documents into retrieval-sized chunks.

    Markdown is first split on its headings, so a chunk never mixes two policy sections and
    each chunk knows which section it came from. Long sections (and PDFs) are then split by
    size with some overlap, so a sentence cut at a boundary still appears whole in one chunk.
    """
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "title"), ("##", "section"), ("###", "subsection")],
        strip_headers=False,
    )
    size_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    chunks: list[Document] = []
    for doc in docs:
        if doc.metadata["source"].endswith(".md"):
            sections = header_splitter.split_text(doc.page_content)
            for section in sections:
                section.metadata = {**doc.metadata, **section.metadata}
            pieces = size_splitter.split_documents(sections)
        else:
            pieces = size_splitter.split_documents([doc])
        chunks.extend(pieces)

    # Give every chunk a stable id, so re-running ingestion replaces chunks instead of
    # duplicating them.
    for i, chunk in enumerate(chunks):
        digest = hashlib.sha1(f"{chunk.metadata['source']}|{i}|{chunk.page_content}".encode()).hexdigest()[:16]
        chunk.metadata["chunk_id"] = digest
    return chunks


# ---------------------------------------------------------------------------
# 3. Embedding + storing
# ---------------------------------------------------------------------------
def build_index(
    docs_dir: str | Path | None = None,
    embeddings: Embeddings | None = None,
    persist_dir: str | None = None,
    collection_name: str | None = None,
) -> int:
    """Rebuild the vector index from scratch and return the number of chunks stored."""
    s = get_settings()
    docs = load_documents(docs_dir or s.docs_dir)
    if not docs:
        raise FileNotFoundError(f"No .md, .txt or .pdf files found in {docs_dir or s.docs_dir}")
    chunks = split_documents(docs, s.chunk_size, s.chunk_overlap)

    store = get_vectorstore(
        embeddings=embeddings or get_embeddings(),
        persist_dir=persist_dir or s.chroma_dir,
        collection_name=collection_name or s.collection_name,
    )
    store.reset_collection()  # drop the old index so deleted files disappear from it too
    store.add_documents(chunks, ids=[c.metadata["chunk_id"] for c in chunks])
    return len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Index policy documents into ChromaDB")
    parser.add_argument("--docs-dir", default=None, help="Folder of .md/.txt/.pdf files (default: data/policies)")
    args = parser.parse_args()
    count = build_index(docs_dir=args.docs_dir)
    print(f"Indexed {count} chunks into ChromaDB.")


if __name__ == "__main__":
    main()
