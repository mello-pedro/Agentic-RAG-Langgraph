import tempfile
import os
import streamlit as st

from configs.config import vector_store
from ingestion.ingestion import PdfIngestion
from graph.graph import build_graph

# ── Page config ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DAE RAG",
    page_icon="🤖",
    layout="centered",
)

@st.cache_resource
def get_graph():
    return build_graph()

# ── Sidebar: PDF ingestion ────────────────────────────────────────────
with st.sidebar:
    st.header("📄 Ingest Document")
    uploaded_file = st.file_uploader(
        "Upload a PDF to ingest",
        type=["pdf"],
        help="The document will be chunked and stored in the vector database.",
    )

    if uploaded_file is not None:
        if st.button("🚀 Ingest", use_container_width=True):
            # Save to temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name

            with st.spinner("Ingesting document..."):
                try:
                    ingestion = PdfIngestion()
                    n_chunks = ingestion.ingest(tmp_path, vector_store)
                    st.success(f"✅ {n_chunks} chunks added!")
                except Exception as e:
                    st.error(f"Ingestion failed: {e}")
                finally:
                    os.unlink(tmp_path)

    st.markdown("---")

    # Clear chat button
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.caption("Powered by LangGraph + Groq + Chroma")


# ── Main area: chat ───────────────────────────────────────────────────
st.title("DAE RAG")
st.caption("escolha o relatório da DAE com o qual você gostaria de conversar.")

# Initialise message history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render existing messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
if prompt := st.chat_input("Type your question..."):
    # Display user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Run agent
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                graph = get_graph()
                result = graph.invoke({"messages": [("human", prompt)]})
                answer = result["messages"][-1].content
            except Exception as e:
                answer = f"⚠️ An error occurred: {e}"

        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
