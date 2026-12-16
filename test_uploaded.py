"""
Tests for the upload integration (run: python test_uploaded.py).

Covers, without any model download or API key:
  1. An uploaded PDF is parsed, split by headings, and indexed in-session.
  2. A question about the document retrieves the right chunk.
  3. The strict gate refuses questions whose subject is not in the
     document -- including the "elephants in the apartment" case from the
     static demo, where BM25 alone returns the pets clause.
  4. Switching source document clears the chat history.

What this does NOT test (needs models / a Groq key / the built-in index):
  - the cross-encoder's real scores (a stub reranker stands in for it),
  - the LLM answer step, the GDPR/HGB path, or the Streamlit UI itself.
  The -1.5 score threshold was chosen from the repo's own measurement
  (real questions >= -1.08, off-topic <= -3.95); re-check it on a small
  uploaded-document test set once the cross-encoder is available.
"""

import io
import sys

sys.path.insert(0, ".")

from src.app_state import clear_chat_on_source_switch
from src.ingestion.chunker import chunk_uploaded_text
from src.ingestion.pdf_parser import extract_text_from_upload
from src.retrieval.uploaded import build_uploaded_index, retrieve_uploaded

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate, Paragraph
    from reportlab.lib.styles import getSampleStyleSheet
    HAVE_REPORTLAB = True
except ImportError:
    HAVE_REPORTLAB = False

RENTAL_CLAUSES = [
    ("Clause 1 - Rent",
     "The monthly rent is EUR 1,125 net cold rent, payable in advance by the third working day of each month."),
    ("Clause 2 - Security deposit",
     "The tenant pays a security deposit of EUR 3,375, equal to three months' net cold rent. "
     "The deposit is returned within six months after the tenancy ends, minus any justified claims."),
    ("Clause 3 - Term and notice",
     "The tenancy starts on 1 March 2026 for an indefinite period. Either party may terminate "
     "with three months' notice to the end of a calendar month."),
    ("Clause 4 - Repairs",
     "The landlord is responsible for repairs to the heating and the roof. The tenant must report "
     "any damage in writing within seven days of noticing it."),
    ("Clause 5 - Pets and smoking",
     "Keeping pets is only allowed with the landlord's written consent. Smoking is not allowed inside the apartment."),
    ("Clause 6 - Subletting",
     "Subletting the apartment, in whole or in part, requires the landlord's written consent."),
    ("Clause 7 - Utilities",
     "Utilities are billed once a year based on actual consumption. The tenant pays monthly advance payments of EUR 180."),
    ("Clause 8 - Handover",
     "At handover the apartment must be returned swept clean, with all keys, and with the walls painted white."),
]


def make_rental_pdf():
    """Build a small synthetic rental agreement PDF in memory."""
    buf = io.BytesIO()
    styles = getSampleStyleSheet()
    story = [Paragraph("Residential Rental Agreement", styles["Title"])]
    for heading, body in RENTAL_CLAUSES:
        story.append(Paragraph(heading, styles["Heading2"]))
        story.append(Paragraph(body, styles["Normal"]))
    SimpleDocTemplate(buf, pagesize=A4).build(story)
    buf.seek(0)
    return buf


def stub_rerank(high_score):
    """A fake cross-encoder: scores every candidate with `high_score`."""
    def _rerank(query, docs, metas, top_k=5):
        return docs[:top_k], metas[:top_k], [high_score] * min(top_k, len(docs))
    return _rerank


def main():
    failures = []

    def check(name, condition, detail=""):
        print(("PASS " if condition else "FAIL ") + name + (f" -- {detail}" if detail and not condition else ""))
        if not condition:
            failures.append(name)

    # --- 1. Parse + chunk an uploaded PDF -------------------------------
    if not HAVE_REPORTLAB:
        print("SKIP pdf tests: reportlab not installed")
    else:
        pdf = make_rental_pdf()
        text, num_pages = extract_text_from_upload(pdf)
        check("upload parses to text", len(text) > 500, f"only {len(text)} chars")
        check("upload reports pages", num_pages >= 1, f"pages={num_pages}")

        chunks = chunk_uploaded_text(text, "rental.pdf")
        sections = {c["metadata"]["section"] for c in chunks}
        check("upload splits into sections", len(sections) >= 6, f"sections={len(sections)}")
        check("chunks keep their heading",
              any(c["text"].startswith("rental.pdf, Clause 2") for c in chunks))
        check("chunks are ~800 chars max",
              all(len(c["text"]) <= 1100 for c in chunks),
              f"max={max(len(c['text']) for c in chunks)}")
        words = len(text.split())
        print(f"  stats: {num_pages} pages, {len(sections)} sections, "
              f"{len(chunks)} chunks, {words} words")

        index = build_uploaded_index(chunks, "rental.pdf")

        # --- 2. A real question retrieves the right chunk ---------------
        docs, metas, scores = retrieve_uploaded(
            index,
            "How much is the security deposit and when is it returned?",
            rerank_fn=stub_rerank(2.0),
        )
        check("deposit question answered",
              docs and "3,375" in docs[0], f"top={docs[0][:80] if docs else docs}")
        check("deposit citation is Clause 2",
              metas and metas[0]["section"].startswith("Clause 2"),
              f"section={metas[0]['section'] if metas else metas}")

        # --- 3. Strict gate: off-topic questions are refused ------------
        # 3a. A question with no overlapping vocabulary at all.
        docs, _, _ = retrieve_uploaded(
            index, "What is the capital of France?", rerank_fn=stub_rerank(2.0))
        check("capital-of-France refused", docs == [], f"got {len(docs)} docs")

        # 3b. The elephants case: BM25 alone returns the pets clause
        # (this is the bug), but the gated path refuses it when the
        # re-ranker scores it low, as a cross-encoder does for an
        # off-topic pair.
        docs, _, _ = retrieve_uploaded(
            index,
            "What are the rules about keeping elephants in the apartment?",
            rerank_fn=stub_rerank(-3.0),
        )
        check("elephants refused with low re-rank score", docs == [])
        # ... and would NOT be refused by BM25 alone, which is why the
        # gate exists: show the ungated top hit for the record.
        from rank_bm25 import BM25Okapi
        bm25 = BM25Okapi([c["text"].lower().split() for c in chunks])
        top = bm25.get_scores(
            "what are the rules about keeping elephants in the apartment?".split()
        ).argmax()
        print(f"  (ungated BM25 top hit for elephants: "
              f"{chunks[top]['metadata']['section']!r} -- the old bug)")

    # --- 4. Switching source clears the chat -----------------------------
    state = {"active_source": "GDPR & HGB (built-in)",
             "messages": [{"role": "user", "content": "When is a DPO required?"}]}
    cleared = clear_chat_on_source_switch(state, "My uploaded document")
    check("source switch clears chat",
          cleared and state["messages"] == [] and state["active_source"] == "My uploaded document")
    cleared_again = clear_chat_on_source_switch(state, "My uploaded document")
    check("same source does not clear chat", cleared_again is False)

    print()
    if failures:
        print(f"{len(failures)} FAILURES: {failures}")
        sys.exit(1)
    print("All upload-integration tests passed.")


if __name__ == "__main__":
    main()
