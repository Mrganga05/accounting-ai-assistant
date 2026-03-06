# 💼 Accounting AI Assistant

> **A production-ready RAG (Retrieval-Augmented Generation) chatbot that answers accounting questions using LangChain, ChromaDB, HuggingFace Embeddings, and Streamlit.**

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red?logo=streamlit)
![LangChain](https://img.shields.io/badge/LangChain-0.2+-green)
![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5+-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📌 Project Overview

The **Accounting AI Assistant** is an intelligent chatbot that retrieves accurate, context-aware answers to accounting questions from a curated knowledge base. It leverages **Retrieval-Augmented Generation (RAG)** — a technique that combines semantic search with language understanding — to provide relevant, factual responses without hallucinating.

This project was built as a prototype demonstrating real-world AI application development, suitable for internship submissions and production environments.

---

## 🏗️ Architecture

```
User Question
      │
      ▼
┌─────────────────────┐
│   Streamlit App     │  ← User interface (app.py)
└────────┬────────────┘
         │ query
         ▼
┌─────────────────────┐
│   RAG Pipeline      │  ← Semantic search (rag_pipeline.py)
│  (retrieve_docs)    │
└────────┬────────────┘
         │ similarity search
         ▼
┌─────────────────────┐
│   ChromaDB          │  ← Vector store (chroma_db/)
│   (Vector Store)    │
└────────┬────────────┘
         │ stored embeddings
         ▼
┌─────────────────────┐
│  HuggingFace        │  ← all-MiniLM-L6-v2 embeddings
│  Embeddings         │
└────────┬────────────┘
         │ source documents
         ▼
┌─────────────────────┐
│  Knowledge Base     │  ← .txt files in data/ (ingest.py)
└─────────────────────┘
```

**How RAG works:**
1. **Ingestion** (`ingest.py`): Documents are loaded, split into chunks, converted to vector embeddings, and stored in ChromaDB.
2. **Retrieval** (`rag_pipeline.py`): The user's query is embedded and compared against stored vectors using cosine similarity. The top matching chunks are returned.
3. **Generation** (`app.py`): Retrieved chunks are displayed as the answer directly in the chat UI.

---

## 📁 Project Structure

```
accounting-ai-assistant/
│
├── data/                        # Knowledge base documents
│   ├── bookkeeping.txt          # Bookkeeping concepts
│   ├── invoices.txt             # Invoice management
│   ├── profit_loss.txt          # Profit & Loss statements
│   ├── balance_sheet.txt        # Balance sheet fundamentals
│   └── cash_flow.txt            # Cash flow statements
│
├── src/                         # Application source code
│   ├── ingest.py                # Loads docs, creates embeddings, saves to ChromaDB
│   ├── rag_pipeline.py          # Loads ChromaDB, exposes retrieve_docs()
│   └── app.py                   # Streamlit web application
│
├── chroma_db/                   # Auto-generated: persisted vector database
│
├── requirements.txt             # Python dependencies
├── Dockerfile                   # Container deployment config
└── README.md                    # This file
```

---

## ⚙️ Setup Instructions

### Prerequisites
- Python 3.10 or higher
- pip (Python package manager)

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/accounting-ai-assistant.git
cd accounting-ai-assistant
```

### 2. Create and Activate a Virtual Environment *(Recommended)*
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Build the Vector Database
```bash
python src/ingest.py
```
> This loads all `.txt` files from `data/`, generates embeddings, and saves them to `chroma_db/`. **Run this once before starting the app.**

---

## 🚀 How to Run the Project

### Option A — Run Locally (Streamlit)
```bash
streamlit run src/app.py
```
Open your browser at: **http://localhost:8501**

### Option B — Run with Docker
```bash
# Build the image
docker build -t accounting-ai-assistant .

# Run the container
docker run -p 8501:8501 accounting-ai-assistant
```
Open your browser at: **http://localhost:8501**

---

## 💬 Example Questions

Try asking these in the chat:

| Question | Topic |
|---|---|
| What is bookkeeping? | Bookkeeping |
| How does an invoice work? | Invoices |
| What is the difference between gross and net profit? | Profit & Loss |
| What does a balance sheet show? | Balance Sheet |
| Why is cash flow important for a business? | Cash Flow |
| What is the accounting equation? | Balance Sheet |
| What are operating activities in cash flow? | Cash Flow |

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.10 |
| RAG Framework | LangChain |
| Vector Database | ChromaDB |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` |
| Web UI | Streamlit |
| Containerization | Docker |

---

## 📜 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

*Built as a prototype AI application demonstrating RAG-based document retrieval for accounting use cases.*
