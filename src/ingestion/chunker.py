import re
from langchain_text_splitters import RecursiveCharacterTextSplitter

GDPR_HEADING = re.compile(r"^Article (\d+)$")
HGB_HEADING = re.compile(r"^§ (\d+)([a-z]?)(?: (.+))?$")

# Lines like "§ 268 Abs. 3 auszuweisen..." are references wrapped onto a new
# line, not real headings.
REFERENCE_START = re.compile(
    r"^(?:A ?bs(?:atz)?\b|A ?bs\.|Satz\b|Nr\b|Nummer\b|und\b|oder\b|sowie\b|bis\b|gilt\b|ist\b|sind\b)",
    re.I,
)

def _split_sections(text, source_name):
    """Cut the text into (label, body) sections, one per Article or §."""
    lines = text.split("\n")
    sections = []
    label = ""
    body = []
    last_key = (0, "")   # last HGB section number seen, to ignore references

    for idx, line in enumerate(lines):
        new_label = None

        if source_name == "GDPR":
            m = GDPR_HEADING.match(line)
            if m:
                new_label = f"Article {m.group(1)}"
                if idx + 1 < len(lines):
                    new_label += f" - {lines[idx + 1]}"

        elif source_name == "HGB":
            m = HGB_HEADING.match(line)
            if m:
                key = (int(m.group(1)), m.group(2))
                rest = m.group(3) or ""
                is_reference = bool(REFERENCE_START.match(rest)) or rest.endswith(",")
                if not is_reference and last_key < key and key[0] - last_key[0] <= 100:
                    last_key = key
                    new_label = f"§ {m.group(1)}{m.group(2)}"
                    if m.group(3):
                        new_label += f" {m.group(3)}"

        if new_label:
            if body:
                sections.append((label, "\n".join(body)))
            label = new_label
            body = [line]
        else:
            body.append(line)

    if body:
        sections.append((label, "\n".join(body)))
    return sections


def _split_overlapping(text, chunk_size=800, chunk_overlap=100):
    """
    Plain sliding-window split, used for uploaded documents so they do not
    depend on the langchain text splitter the built-in chunker uses.
    Splits on sentence ends where possible so chunks do not cut mid-sentence.
    """
    if len(text) <= chunk_size:
        return [text]
    pieces = []
    start = 0
    step = chunk_size - chunk_overlap
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            # Prefer to end at the last sentence end inside the window.
            cut = max(text.rfind(". ", start, end), text.rfind(".\n", start, end))
            if cut > start + chunk_size // 2:
                end = cut + 1
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start += step
    return [p for p in pieces if p]


# Headings an uploaded legal document may use. The built-in chunker only
# knows "Article N" (GDPR) and "§ N" (HGB); an uploaded contract can use
# Clause / Section / numbered headings instead, so match those too.
# A numbered line is only a heading if the rest of it looks like a title
# (short), not a sentence that happens to start with a number.
def _is_generic_heading(line):
    line = line.strip()
    if re.match(r"^(Article \d+[a-z]?|§ ?\d+[a-z]?|Clause \d+[a-z]?|Section \d+[a-z]?|Part [IVX]+)\b", line):
        return True
    m = re.match(r"^(\d{1,2})[.)]\s+(.{3,80})$", line)
    if m and not line.endswith((".", ",", ";", ":")):
        return True
    return False


def chunk_uploaded_text(text, source_name):
    """
    Splits an uploaded document by its own headings first (Article / § /
    Clause / Section / numbered headings), then into overlapping ~800-char
    chunks. Every chunk starts with its section heading so it keeps the
    context of the part it belongs to, exactly like the built-in chunker.

    Returns a list of {"text": ..., "metadata": {...}} in the same shape as
    chunk_text(), so the same retrieval code can use either.
    """
    lines = text.split("\n")
    sections = []
    label = ""
    body = []
    for line in lines:
        if _is_generic_heading(line):
            if body:
                sections.append((label, "\n".join(body)))
            label = line.strip()
            body = [line]
        else:
            body.append(line)
    if body:
        sections.append((label, "\n".join(body)))

    result = []
    chunk_id = 0
    for label, body in sections:
        header = f"{source_name}, {label}" if label else source_name
        for piece in _split_overlapping(body, chunk_size=800, chunk_overlap=100):
            result.append({
                "text": f"{header}\n{piece}",
                "metadata": {
                    "source": source_name,
                    "chunk_id": chunk_id,
                    "section": label,
                },
            })
            chunk_id += 1
    return result

    """
    Splits text by Article / § first, then into overlapping chunks.
    Every chunk starts with a header such as
    'GDPR, Article 37 - Designation of the data protection officer'
    so it keeps the context of the article it belongs to.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=512,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " "]
    )

    result = []
    chunk_id = 0
    for label, body in _split_sections(text, source_name):
        header = f"{source_name}, {label}" if label else source_name
        for piece in splitter.split_text(body):
            result.append({
                "text": f"{header}\n{piece}",
                "metadata": {
                    "source": source_name,
                    "chunk_id": chunk_id,
                    "section": label,
                },
            })
            chunk_id += 1
    return result