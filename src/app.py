import streamlit as st
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.retrieval.vector_store import ensure_bm25
from src.analysis.rag_agent import ask
from src.app_state import clear_chat_on_source_switch
from src.ingestion.pdf_parser import extract_text_from_upload
from src.ingestion.chunker import chunk_uploaded_text
from src.retrieval.uploaded import build_uploaded_index

# Page config
st.set_page_config(
    page_title="Compliance RAG Assistant",
    page_icon="⚖️",
    layout="wide"
)

# Load resources once
@st.cache_resource
def load_resources():
    ensure_bm25()
    return True

# Initialize
with st.spinner("Loading compliance documents..."):
    load_resources()

# Header
st.title("⚖️ Compliance RAG Assistant")
st.caption("Ask questions about GDPR and HGB regulations, or upload your own legal document and ask about that instead. Answers are grounded in the document text with citations.")
st.caption("⚠️ Not legal advice — answers are extracts from the document you are asking about, nothing more.")
st.divider()

# --- Source selection -------------------------------------------------------
# Bug fix: switching the source document MUST clear the previous answer and
# question. The old demo kept showing the previous document's answer after
# a switch. We track the active source in session state and wipe the chat
# history whenever it changes (or a different file is uploaded).
BUILTIN_SOURCE = "GDPR & HGB (built-in)"
UPLOADED_SOURCE = "My uploaded document"

if "active_source" not in st.session_state:
    st.session_state.active_source = BUILTIN_SOURCE
if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploaded_index" not in st.session_state:
    st.session_state.uploaded_index = None
if "uploaded_file_key" not in st.session_state:
    st.session_state.uploaded_file_key = None
if "uploaded_stats" not in st.session_state:
    st.session_state.uploaded_stats = None

source = st.radio(
    "Answer from:",
    [BUILTIN_SOURCE, UPLOADED_SOURCE],
    index=0 if st.session_state.active_source == BUILTIN_SOURCE else 1,
    horizontal=True,
)

# Source switched: the helper above cleared the old answers, which
# belonged to the other document.
clear_chat_on_source_switch(st.session_state, source)

uploaded_index = None
source_label = "GDPR & HGB"

if source == UPLOADED_SOURCE:
    uploaded_file = st.file_uploader(
        "Upload a legal document (PDF, up to 25 MB)",
        type=["pdf"],
        help="The PDF is read in this session only. It is not saved, not added to the GDPR/HGB index, and not shared with other users.",
    )
    if uploaded_file is not None:
        file_key = (uploaded_file.name, uploaded_file.size)
        if file_key != st.session_state.uploaded_file_key:
            # A new (or different) file: index it, and clear answers about
            # the previous document.
            with st.spinner(f"Reading {uploaded_file.name}..."):
                text, num_pages = extract_text_from_upload(uploaded_file)
                chunks = chunk_uploaded_text(text, uploaded_file.name)
                st.session_state.uploaded_index = build_uploaded_index(
                    chunks, uploaded_file.name
                )
                st.session_state.uploaded_stats = {
                    "pages": num_pages,
                    "chunks": len(chunks),
                    "sections": len({c["metadata"]["section"] for c in chunks if c["metadata"]["section"]}),
                    "words": len(text.split()),
                }
                st.session_state.uploaded_file_key = file_key
                st.session_state.messages = []
        uploaded_index = st.session_state.uploaded_index
        source_label = uploaded_file.name
        stats = st.session_state.uploaded_stats
        if stats:
            st.success(
                f"Loaded **{uploaded_file.name}** — {stats['pages']} pages, "
                f"{stats['sections']} sections, {stats['chunks']} chunks, "
                f"{stats['words']:,} words. Ask about this document below."
            )
            with st.expander("Sections found"):
                sections = []
                for chunk in uploaded_index.chunks:
                    section = chunk["metadata"]["section"]
                    if section and section not in sections:
                        sections.append(section)
                for section in sections:
                    st.markdown(f"- {section}")
    else:
        st.info("Upload a PDF above to ask questions about your own document.")
        st.session_state.uploaded_index = None
        st.session_state.uploaded_file_key = None
        st.session_state.uploaded_stats = None

# Sample question buttons (built-in source only)
sample_question = None
if source == BUILTIN_SOURCE:
    st.markdown("**Try a sample question:**")
    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("📋 When is a DPO required?"):
            sample_question = "When is a DPO required?"

    with col2:
        if st.button("⏰ GDPR breach notification deadline?"):
            sample_question = "GDPR data breach notification deadline?"

    with col3:
        if st.button("📚 HGB bookkeeping obligations?"):
            sample_question = "What are the bookkeeping obligations under HGB?"

    st.divider()

# Chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("citations"):
            with st.expander("📎 Sources"):
                for citation in message["citations"]:
                    st.markdown(f"- {citation}")


def answer_question(question):
    """Ask the currently selected source and render the answer."""
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the document..."):
            answer, citations = ask(
                question,
                uploaded_index=uploaded_index,
                source_label=source_label,
            )
        st.markdown(answer)
        if citations:
            with st.expander("📎 Sources"):
                for citation in citations:
                    st.markdown(f"- {citation}")

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "citations": citations}
    )


# Handle sample question click
if sample_question:
    answer_question(sample_question)

# Chat input (disabled for the uploaded source until a file is loaded)
chat_disabled = source == UPLOADED_SOURCE and uploaded_index is None
if prompt := st.chat_input(
    "Ask a question about the selected document...",
    disabled=chat_disabled,
):
    answer_question(prompt)
