"""All settings in one place, read from environment variables or a .env file.

Keeping configuration out of the code means the same code runs on a laptop, in Docker
and in CI, with only the environment changing.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM (Groq hosts open-source models such as Llama behind an OpenAI-style API)
    groq_api_key: str = ""
    llm_model: str = "llama-3.3-70b-versatile"
    llm_temperature: float = 0.0  # 0 = deterministic answers, which suits factual Q&A

    # Embeddings: a small open-source sentence-transformer that runs on CPU
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Data and vector store
    docs_dir: str = "data/policies"
    chroma_dir: str = "chroma_db"
    collection_name: str = "insurance_policies"

    # Chunking
    chunk_size: int = 800
    chunk_overlap: int = 120

    # Retrieval
    top_k: int = 4
    # Chunks scoring below this cosine relevance are ignored. If none pass, the assistant
    # says it cannot find the answer instead of letting the LLM guess.
    min_relevance: float = 0.30


@lru_cache
def get_settings() -> Settings:
    return Settings()
