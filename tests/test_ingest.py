from app.ingest import load_documents, split_documents
from tests.conftest import DOCS_DIR


def test_loads_all_policy_files():
    docs = load_documents(DOCS_DIR)
    assert {d.metadata["source"] for d in docs} == {"health_policy.md", "motor_policy.md", "travel_policy.md"}


def test_chunks_keep_section_metadata_and_size():
    chunks = split_documents(load_documents(DOCS_DIR), chunk_size=800, chunk_overlap=120)
    assert len(chunks) > 10
    assert all(len(c.page_content) <= 800 for c in chunks)
    # Markdown heading splitting records which section each chunk came from
    assert any(c.metadata.get("section") == "3. Waiting Periods" for c in chunks)


def test_chunk_ids_are_unique_and_stable():
    first = [c.metadata["chunk_id"] for c in split_documents(load_documents(DOCS_DIR))]
    second = [c.metadata["chunk_id"] for c in split_documents(load_documents(DOCS_DIR))]
    assert len(set(first)) == len(first)
    assert first == second


def test_rebuilding_index_does_not_duplicate(vectorstore, embeddings, tmp_path):
    from app.ingest import build_index

    count = len(vectorstore.get()["ids"])
    build_index(docs_dir=DOCS_DIR, embeddings=embeddings, persist_dir=str(tmp_path), collection_name="test")
    # Rebuilding recreates the collection, so open a fresh handle to it
    from app.vectorstore import get_vectorstore

    fresh = get_vectorstore(embeddings=embeddings, persist_dir=str(tmp_path), collection_name="test")
    assert len(fresh.get()["ids"]) == count
