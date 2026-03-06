"""
app.py — Accounting AI Assistant (Streamlit Web App)

A clean Streamlit chatbot that answers accounting questions using RAG.

Flow:
    1. User types a question in the input box.
    2. retrieve_docs() fetches the most relevant document chunks from ChromaDB.
    3. The chunks are combined into a context string and displayed as the answer.
    4. Chat history is preserved in session state for the duration of the session.

Run:
    streamlit run src/app.py
"""

import sys
from pathlib import Path

import streamlit as st

# Make sure 'src/' is on the path when running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rag_pipeline import retrieve_docs

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Accounting AI Assistant",
    page_icon="💼",
    layout="centered",
)
# ─────────────────────────────────────────────────────────────────────────────


# ── Custom Styling ────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #f0f4f8; }

    /* Chat message containers */
    .user-msg {
        background: #4A90D9;
        color: white;
        padding: 12px 16px;
        border-radius: 18px 18px 4px 18px;
        margin: 8px 0;
        max-width: 80%;
        margin-left: auto;
        font-size: 15px;
    }
    .bot-msg {
        background: #ffffff;
        color: #1a1a2e;
        padding: 12px 16px;
        border-radius: 18px 18px 18px 4px;
        margin: 8px 0;
        max-width: 85%;
        border-left: 3px solid #4A90D9;
        font-size: 15px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.08);
    }
    .source-badge {
        background: #e8f0fe;
        color: #3367d6;
        border-radius: 12px;
        padding: 2px 10px;
        font-size: 12px;
        display: inline-block;
        margin: 2px 3px;
    }
    /* Hide Streamlit's default header/footer */
    header { visibility: hidden; }
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)
# ─────────────────────────────────────────────────────────────────────────────


def format_response(docs: list[str]) -> str:
    """
    Merge retrieved document chunks into a single coherent response string.
    De-duplicates identical chunks to avoid repetition.
    """
    seen = set()
    unique_docs = []
    for doc in docs:
        stripped = doc.strip()
        if stripped and stripped not in seen:
            seen.add(stripped)
            unique_docs.append(stripped)

    if not unique_docs:
        return "I couldn't find relevant information. Please try rephrasing your question."

    return "\n\n".join(unique_docs)


def display_chat_history(history: list[dict]) -> None:
    """Render all past messages in the chat bubble style."""
    for message in history:
        if message["role"] == "user":
            st.markdown(
                f'<div class="user-msg">🧑 {message["content"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="bot-msg">💼 {message["content"]}</div>',
                unsafe_allow_html=True,
            )


def main():
    # ── Header ────────────────────────────────────────────────────────────────
    st.title("💼 Accounting AI Assistant")
    st.caption(
        "Ask me anything about bookkeeping, invoices, profit & loss, "
        "balance sheets, or cash flow."
    )
    st.divider()

    # ── Session State Initialization ──────────────────────────────────────────
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("📚 Knowledge Base")
        st.markdown("""
        This assistant covers:
        - 📒 Bookkeeping
        - 🧾 Invoices
        - 📈 Profit & Loss
        - 📊 Balance Sheet
        - 💵 Cash Flow
        """)
        st.divider()
        st.caption("Powered by LangChain + ChromaDB + HuggingFace")

        # Clear chat button
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

    # ── Example Questions ─────────────────────────────────────────────────────
    if not st.session_state.chat_history:
        st.markdown("**💡 Try asking:**")
        example_cols = st.columns(2)
        examples = [
            "What is bookkeeping?",
            "How does an invoice work?",
            "What does a balance sheet show?",
            "Explain cash flow statement",
        ]
        for i, example in enumerate(examples):
            col = example_cols[i % 2]
            if col.button(example, key=f"ex_{i}", use_container_width=True):
                st.session_state.pending_query = example
                st.rerun()

    # ── Display Chat History ──────────────────────────────────────────────────
    display_chat_history(st.session_state.chat_history)

    # ── Handle pre-set query from example buttons ─────────────────────────────
    prefill = st.session_state.pop("pending_query", "")

    # ── User Input ────────────────────────────────────────────────────────────
    user_input = st.chat_input(
        placeholder="Ask an accounting question...",
    ) or prefill

    if user_input:
        # Add user message to history
        st.session_state.chat_history.append(
            {"role": "user", "content": user_input}
        )

        # Retrieve relevant chunks from vector store
        with st.spinner("🔍 Searching knowledge base..."):
            retrieved_docs = retrieve_docs(user_input)
            response = format_response(retrieved_docs)

        # Add assistant response to history
        st.session_state.chat_history.append(
            {"role": "assistant", "content": response}
        )

        # Re-render to show new messages
        st.rerun()


if __name__ == "__main__":
    main()
