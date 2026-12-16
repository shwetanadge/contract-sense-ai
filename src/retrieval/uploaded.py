"""
Retrieval over a document the user uploaded in this session.

This is deliberately separate from src/retrieval/vector_store.py: the
built-in GDPR/HGB index lives in a persistent ChromaDB collection and a
global BM25 index, and an uploaded document must never be written into
either of those. Everything here is an ordinary in-memory object that dies
with the session, built only from the uploaded document's own chunks.

Pipeline (same shape as the built-in one, smaller scale):
  1. BM25 keyword search over the uploaded chunks
  2. Cross-encoder re-rank of the best candidates (same model as built-in;
     if it cannot load, BM25 scores are used instead)
  3. A strict relevance gate -- see below

The strict gate is the fix for a bug found in the static demo: loosely
related passages were shown as an answer to a question whose subject is
not in the document at all (e.g. "keeping elephants in the apartment"
answered from a pets clause). Two checks must both pass:

  a) Distinctive-term gate: the top chunk must contain at least one
     content word from the question (4+ letters, not a stopword) that
     appears in at most half of the document's chunks. A word that shows
     up everywhere in the document (like "apartment" in a rental
     agreement) does not count as evidence the question is about this
     passage; a word that appears in no chunk at all cannot count either.
  b) Score gate: the re-ranked top score must be at least
     UPLOADED_RELEVANCE_THRESHOLD (-1.5). The built-in index uses -2.5;
     the repo's own measurement put real questions at -1.08 or higher
     and most off-topic ones at -3.95 or lower, so -1.5 is stricter
     without refusing questions the built-in index answers. This value
     was chosen from that measurement, not re-measured on uploaded
     documents -- re-check it against a small uploaded-document test
     set if answers start being refused that should not be.

If either check fails, retrieval returns no chunks and the agent answers
exactly "Not found in this document." -- it never invents an answer.
"""

import re

from rank_bm25 import BM25Okapi

UPLOADED_RELEVANCE_THRESHOLD = -1.5
UPLOADED_OUT_OF_SCOPE_MSG = "Not found in this document."

STOPWORDS = {
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "does", "do", "did", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "will", "would", "can", "could", "should", "shall",
    "may", "might", "must", "the", "a", "an", "and", "or", "but", "if",
    "then", "than", "that", "this", "these", "those", "there", "here",
    "about", "under", "with", "without", "from", "into", "over", "after",
    "before", "between", "through", "during", "per", "for", "of", "on", "in",
    "to", "by", "at", "as", "it", "its", "they", "them", "their", "he", "she",
    "his", "her", "you", "your", "i", "we", "our", "us", "not", "no", "any",
    "all", "each", "every", "some", "such", "only", "also", "please", "tell",
    "give", "show", "list", "explain", "describe", "much", "many", "long",
    "rule", "rules", "requirement", "requirements",
}

_WORD = re.compile(r"[a-z][a-z\-]{2,}")


def _content_tokens(text):
    """Lowercase content words: 4+ letters, not stopwords."""
    return [w for w in _WORD.findall(text.lower()) if len(w) >= 4 and w not in STOPWORDS]


class UploadedIndex:
    """In-memory index for one uploaded document. Never persisted."""

    def __init__(self, chunks, source_name):
        self.chunks = chunks
        self.source_name = source_name
        self.bm25 = BM25Okapi([c["text"].lower().split() for c in chunks])
        # Document frequency per content word, for the distinctive-term gate.
        self._doc_freq = {}
        for chunk in chunks:
            for token in set(_content_tokens(chunk["text"])):
                self._doc_freq[token] = self._doc_freq.get(token, 0) + 1
        self.embeddings = None  # dense vectors, built lazily if available

    def __len__(self):
        return len(self.chunks)


def build_uploaded_index(chunks, source_name):
    """Build the in-session index for an uploaded document's chunks."""
    return UploadedIndex(chunks, source_name)


def _distinctive_term_in_top_chunk(question, index, top_chunk_text):
    """
    True if the top chunk contains a question content word that appears
    in at most half of the document's chunks.
    """
    top_tokens = set(_content_tokens(top_chunk_text))
    n_chunks = max(1, len(index))
    for token in set(_content_tokens(question)):
        if token in top_tokens and index._doc_freq.get(token, 0) <= n_chunks / 2:
            return True
    return False


def _rerank_or_bm25(query, docs, metas, top_k, rerank_fn):
    """Re-rank candidates with the cross-encoder; fall back to BM25 order."""
    if rerank_fn is None:
        return docs[:top_k], metas[:top_k], [0.0] * min(top_k, len(docs))
    return rerank_fn(query, docs, metas, top_k=top_k)


def retrieve_uploaded(index, question, top_k=5, rerank_fn=None):
    """
    Retrieve from an uploaded document.

    Returns (docs, metas, scores). An empty docs list means "not found":
    either nothing was retrieved or the strict gate refused the question.
    `rerank_fn` is the cross-encoder rerank (src.retrieval.reranker.rerank)
    by default; tests pass a stub so the gate can be checked without
    downloading models.
    """
    if index is None or len(index) == 0:
        return [], [], []

    if rerank_fn is None:
        try:
            from src.retrieval.reranker import rerank as rerank_fn
        except Exception:
            rerank_fn = None

    tokenized_query = question.lower().split()
    scores = index.bm25.get_scores(tokenized_query)
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    # BM25 can return zero for every chunk on a fully off-topic question.
    if not ranked or scores[ranked[0]] <= 0:
        return [], [], []

    pool = ranked[: min(15, len(ranked))]
    cand_docs = [index.chunks[i]["text"] for i in pool]
    cand_metas = [index.chunks[i]["metadata"] for i in pool]

    top_docs, top_metas, top_scores = _rerank_or_bm25(
        question, cand_docs, cand_metas, top_k, rerank_fn
    )
    if not top_docs:
        return [], [], []

    # Strict gate (a): the top chunk must share a distinctive term.
    if not _distinctive_term_in_top_chunk(question, index, top_docs[0]):
        return [], [], []
    # Strict gate (b): the re-ranked top score must clear the threshold.
    # BM25 fallback scores are 0.0 by construction, which clears -1.5 --
    # but in that case gate (a) is the only guard, which is why the
    # cross-encoder is preferred whenever it can load.
    if top_scores and top_scores[0] < UPLOADED_RELEVANCE_THRESHOLD:
        return [], [], []

    return top_docs, top_metas, top_scores
