"""
rag_pipeline.py — Retrieval Pipeline

This module loads the persisted ChromaDB vector database and exposes a
clean retrieve_docs() function that returns the most relevant document
chunks for a given natural-language query.

How Retrieval Works:
    1. The user's query is converted into a vector (embedding) using the
       same HuggingFace model that was used during ingestion.
    2. ChromaDB performs a cosine similarity search against stored embeddings.
    3. The top-k most similar chunks are returned as plain text strings.
"""

import sys
from pathlib import Path
from typing import Optional

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


# ── Configuration ────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_DB_DIR = BASE_DIR / "chroma_db"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K_RESULTS = 3   # Number of relevant chunks to retrieve per query
# ─────────────────────────────────────────────────────────────────────────────

# Module-level cache — the vectorstore is loaded once and reused across calls
_vectorstore: Optional[Chroma] = None


def _get_embeddings() -> HuggingFaceEmbeddings:
    """Initialize the HuggingFace embedding model (same model used in ingest.py)."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def load_vectorstore() -> Chroma:
    """
    Load the persisted ChromaDB vector store from disk.
    Raises FileNotFoundError if ingest.py hasn't been run yet.
    """
    global _vectorstore

    # Return cached instance if already loaded (avoids re-loading on every query)
    if _vectorstore is not None:
        return _vectorstore

    if not CHROMA_DB_DIR.exists():
        raise FileNotFoundError(
            f"ChromaDB not found at '{CHROMA_DB_DIR}'.\n"
            "Please run the ingestion script first:\n"
            "    python src/ingest.py"
        )

    try:
        embeddings = _get_embeddings()
        _vectorstore = Chroma(
            persist_directory=str(CHROMA_DB_DIR),
            embedding_function=embeddings,
        )
        return _vectorstore
    except Exception as e:
        raise RuntimeError(f"Failed to load vector store: {e}") from e


def retrieve_docs(query: str, top_k: int = TOP_K_RESULTS) -> list[str]:
    """
    Retrieve the most relevant document chunks for a given query.

    Args:
        query:  The user's natural-language question.
        top_k:  Number of chunks to retrieve (default: TOP_K_RESULTS).

    Returns:
        A list of strings, each being a relevant document chunk.
        Returns an empty list if retrieval fails.
    """
    if not query or not query.strip():
        return ["Please enter a valid question."]

    try:
        vectorstore = load_vectorstore()
        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": top_k},
        )
        results = retriever.invoke(query)
        # Extract plain text content from Document objects
        return [doc.page_content for doc in results]

    except FileNotFoundError as e:
        return [f"⚠️ Setup required: {e}"]
    except Exception as e:
        return [f"⚠️ Retrieval error: {str(e)}"]


if __name__ == "__main__":
    # Quick smoke-test: run directly to verify the pipeline works
    test_query = "What is a balance sheet?"
    print(f"\n🔍 Test Query: '{test_query}'\n")
    docs = retrieve_docs(test_query)
    for i, doc in enumerate(docs, 1):
        print(f"--- Result {i} ---")
        print(doc)
        print()
