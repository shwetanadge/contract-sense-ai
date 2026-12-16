import os
import time
from typing import TypedDict
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from src.retrieval.retrieve import retrieve
from src.retrieval.uploaded import (
    UPLOADED_OUT_OF_SCOPE_MSG,
    UPLOADED_RELEVANCE_THRESHOLD,
    retrieve_uploaded,
)
from src.storage.db import log_query

load_dotenv()

RELEVANCE_THRESHOLD = -2.5   # re-measured: real questions >= -1.08, off-topic <= -3.95 (tax questions reach the prompt guardrail)
OUT_OF_SCOPE_MSG = "This question is outside the scope of the loaded regulations."

# Uploaded documents use a stricter threshold than the built-in index, plus
# the distinctive-term gate in src/retrieval/uploaded.py. See that module
# for why: the static demo answered off-topic questions from loosely
# related passages, and the built-in -2.5 threshold is too loose for a
# document the user just uploaded.
# NOTE: -1.5 is chosen from the repo's own measurement (real >= -1.08,
# off-topic <= -3.95), not re-measured on uploaded documents.

# Define agent state
class AgentState(TypedDict):
    question: str
    retrieved_chunks: list
    answer: str
    citations: list
    uploaded_index: object  # None for GDPR/HGB, an UploadedIndex otherwise
    source_label: str       # e.g. "GDPR & HGB" or the uploaded file name

# Initialize LLM
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model_name="openai/gpt-oss-20b"
)

# Node 1 - Retrieve
def retrieve_node(state: AgentState):
    question = state["question"]
    uploaded_index = state.get("uploaded_index")
    if uploaded_index is not None:
        # Uploaded document: in-session index only, never the GDPR/HGB one.
        docs, metas, scores = retrieve_uploaded(uploaded_index, question, top_k=5)
    else:
        docs, metas, scores = retrieve(question, top_k=5, add_siblings=True)
    chunks = [
        {"text": doc, "metadata": meta, "score": score}
        for doc, meta, score in zip(docs, metas, scores)
    ]
    return {"retrieved_chunks": chunks}

def _refusal_message(state: AgentState):
    if state.get("uploaded_index") is not None:
        return UPLOADED_OUT_OF_SCOPE_MSG
    return OUT_OF_SCOPE_MSG

# Node 2 - Generate
def generate_node(state: AgentState):
    question = state["question"]
    chunks = state["retrieved_chunks"]
    refusal = _refusal_message(state)
    source_label = state.get("source_label") or "the loaded regulations"

    # Build context with citations
    context = ""
    citations = []
    for i, chunk in enumerate(chunks):
        context += f"[{i+1}] {chunk['text']}\n\n"
        citations.append(f"[{i+1}] {chunk['metadata']['source']}, chunk {chunk['metadata']['chunk_id']}")

    # Build prompt
    prompt = f"""You are a compliance assistant. Answer using ONLY the provided excerpts from {source_label} below.
Cite sources as [1], [2], etc., using only the numbers of excerpts you actually used.
Answer in the same language as the question, even if the excerpts are in another language.

If the answer is not in the excerpts, say exactly: "{refusal}"
If the question asks about a specific thing (a person, animal, object, amount, or date) that is not mentioned in the excerpts, say exactly: "{refusal}"

Excerpts from {source_label}:
{context}

Question: {question}

Answer:"""

    response = llm.invoke(prompt)
    answer = response.content

    # A refusal should not show sources
    if refusal.lower().rstrip(".") in answer.lower():
        citations = []

    return {"answer": answer, "citations": citations}

def route_after_retrieval(state: AgentState):
    chunks = state["retrieved_chunks"]
    if not chunks:
        return "out_of_scope"
    threshold = (
        UPLOADED_RELEVANCE_THRESHOLD
        if state.get("uploaded_index") is not None
        else RELEVANCE_THRESHOLD
    )
    if chunks[0]["score"] < threshold:
        return "out_of_scope"
    return "generate"

def out_of_scope_node(state: AgentState):
    return {"answer": _refusal_message(state), "citations": []}

# Build the graph
def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("out_of_scope", out_of_scope_node)

    graph.set_entry_point("retrieve")
    graph.add_conditional_edges(
        "retrieve",
        route_after_retrieval,
        {"generate": "generate", "out_of_scope": "out_of_scope"},
    )
    graph.add_edge("generate", END)
    graph.add_edge("out_of_scope", END)

    return graph.compile()

# Compile app
app = build_graph()


# Full result, used by the evaluation script
def ask_with_context(question, uploaded_index=None, source_label=None):
    start = time.time()

    result = app.invoke({
        "question": question,
        "uploaded_index": uploaded_index,
        "source_label": source_label or "GDPR & HGB",
    })

    latency = time.time() - start
    answer = result["answer"]
    citations = result["citations"]
    chunks = result.get("retrieved_chunks", [])

    # Log to SQLite for the built-in index only. Questions about a document
    # the user uploaded are per-session and are not logged.
    if uploaded_index is None:
        log_query(question, answer, latency)

    return {
        "answer": answer,
        "citations": citations,
        "contexts": [c["text"] for c in chunks],
        "top_score": chunks[0]["score"] if chunks else None,
        "latency": latency,
    }


# Main ask function (used by the app)
def ask(question, uploaded_index=None, source_label=None):
    result = ask_with_context(question, uploaded_index, source_label)
    return result["answer"], result["citations"]