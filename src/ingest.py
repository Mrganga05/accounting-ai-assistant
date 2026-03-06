"""
ingest.py — Document Ingestion & Embedding Pipeline

This script loads accounting knowledge base documents from the data/ folder,
splits them into manageable chunks, generates vector embeddings using a
HuggingFace sentence-transformer model, and stores them in a persistent
ChromaDB vector database.

Run this script once before starting the app:
    python src/ingest.py
"""

import os
import sys
from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


# ── Configuration ────────────────────────────────────────────────────────────
# Resolve paths relative to this script's location so the project is portable
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DB_DIR = BASE_DIR / "chroma_db"

# HuggingFace model — lightweight and fast, no API key required
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Chunk settings: smaller chunks = more precise retrieval
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
# ─────────────────────────────────────────────────────────────────────────────


def load_documents(data_dir: Path) -> list:
    """
    Load all .txt files from the data directory.
    Returns a list of LangChain Document objects.
    """
    if not data_dir.exists():
        print(f"[ERROR] Data directory not found: {data_dir}")
        sys.exit(1)

    txt_files = list(data_dir.glob("*.txt"))
    if not txt_files:
        print(f"[ERROR] No .txt files found in {data_dir}")
        sys.exit(1)

    print(f"[INFO] Found {len(txt_files)} document(s) in '{data_dir}':")
    for f in txt_files:
        print(f"       - {f.name}")

    # DirectoryLoader loads all matching files at once
    loader = DirectoryLoader(
        str(data_dir),
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True,
    )
    documents = loader.load()
    print(f"[INFO] Loaded {len(documents)} document(s).")
    return documents


def split_documents(documents: list) -> list:
    """
    Split documents into smaller overlapping chunks for better retrieval.
    Overlap ensures context isn't lost at chunk boundaries.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )
    chunks = splitter.split_documents(documents)
    print(f"[INFO] Split into {len(chunks)} chunk(s) "
          f"(chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}).")
    return chunks


def build_vector_store(chunks: list, embedding_model: str, persist_dir: Path) -> None:
    """
    Generate embeddings for each chunk and store them in ChromaDB.
    The database is persisted locally so it can be reloaded without re-embedding.
    """
    print(f"[INFO] Loading embedding model: '{embedding_model}' ...")
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},      # Use CPU; change to 'cuda' if GPU is available
            encode_kwargs={"normalize_embeddings": True},  # Normalize for cosine similarity
        )
    except Exception as e:
        print(f"[ERROR] Failed to load embedding model: {e}")
        sys.exit(1)

    print(f"[INFO] Creating ChromaDB vector store at '{persist_dir}' ...")
    try:
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=str(persist_dir),
        )
        # Persist to disk so we don't need to re-embed on every app launch
        vectorstore.persist()
        print(f"[SUCCESS] Vector store saved to '{persist_dir}'.")
    except Exception as e:
        print(f"[ERROR] Failed to create vector store: {e}")
        sys.exit(1)


def main():
    print("=" * 55)
    print("  Accounting AI Assistant — Ingestion Pipeline")
    print("=" * 55)

    # Step 1: Load raw documents
    documents = load_documents(DATA_DIR)

    # Step 2: Split into chunks
    chunks = split_documents(documents)

    # Step 3: Embed and persist to ChromaDB
    build_vector_store(chunks, EMBEDDING_MODEL, CHROMA_DB_DIR)

    print("\n[DONE] Ingestion complete. You can now run the app:")
    print("       streamlit run src/app.py\n")


if __name__ == "__main__":
    main()
