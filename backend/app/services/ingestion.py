from dataclasses import dataclass
import re
import fitz  # PyMuPDF

SUPPORTED_EXTENSIONS = {".pdf", ".txt"}

# Regex that matches legal section headers like:
#   "1. SERVICES"  "8. TERMINATION"  "6. LIMITATION OF LIABILITY"
#   "1.1 Scope."   "8.2 Termination for Cause."
_SECTION_HEADER_RE = re.compile(
    r"(?m)^(\d+(?:\.\d+)*[\.\s]+[A-Z][A-Z\s\(\)\/\-]{2,})",
)


@dataclass
class PageText:
    page_number: int
    text: str


@dataclass
class Chunk:
    content: str
    page_number: int
    chunk_index: int


def extract_text_by_page(file_bytes, filename=""):
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if ext == ".txt":
        return _extract_text_from_txt(file_bytes)
    return _extract_text_from_pdf(file_bytes)


def _extract_text_from_pdf(pdf_bytes):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages = []
    for i, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if text:
            pages.append(PageText(page_number=i, text=text))
    return pages


def _extract_text_from_txt(txt_bytes, words_per_page=300):
    """Split plain text into virtual pages of ~300 words for citation purposes."""
    text = txt_bytes.decode("utf-8", errors="replace")
    words = text.split()
    pages = []
    for i, start in enumerate(range(0, len(words), words_per_page), start=1):
        chunk_text = " ".join(words[start: start + words_per_page]).strip()
        if chunk_text:
            pages.append(PageText(page_number=i, text=chunk_text))
    return pages


def chunk_pages(pages, chunk_size=500, overlap=50):
    """Sliding-window word-token chunker. Stays within page boundaries for accurate citations."""
    chunks = []
    chunk_index = 0

    for page in pages:
        tokens = page.text.split()
        start = 0
        while start < len(tokens):
            end = start + chunk_size
            window = tokens[start:end]
            chunks.append(
                Chunk(
                    content=" ".join(window),
                    page_number=page.page_number,
                    chunk_index=chunk_index,
                )
            )
            chunk_index += 1
            if end >= len(tokens):
                break
            start += chunk_size - overlap

    return chunks


def chunk_by_sections(pages, max_words=300, raw_text: str = None):
    """
    Section-aware chunker for structured documents like legal contracts.

    Strategy:
      1. Join all pages into one text (contracts are one logical document).
      2. Detect section headers using a regex (e.g. "6. LIMITATION OF LIABILITY").
      3. Split the document at each header — each section becomes one chunk.
      4. If a section is longer than max_words, fall back to sliding-window
         splitting within that section so no chunk is too large for the embedder.

    Why this is better than fixed-size chunking for contracts:
      - "6. LIMITATION OF LIABILITY" always stays in one chunk with its content.
      - "8. TERMINATION" is never mixed with indemnification or IP clauses.
      - Each chunk has a single focused topic → cleaner embeddings → better retrieval.

    raw_text: pass the original file text directly to preserve newlines for
              section detection (the pages pipeline strips newlines).
    """
    # Prefer raw_text for section detection since pages lose newline structure
    full_text = raw_text if raw_text is not None else "\n".join(p.text for p in pages)

    # Find all section header positions
    matches = list(_SECTION_HEADER_RE.finditer(full_text))

    chunks = []
    chunk_index = 0

    if not matches:
        # No headers detected — fall back to fixed-size chunking
        return chunk_pages(pages, chunk_size=max_words, overlap=30)

    # Build (start, end) spans for each section
    spans = []
    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
        spans.append((start, end))

    # Extract preamble (text before first section header) for augmentation only.
    # We do NOT store it as a standalone chunk — it's already embedded inside
    # every section chunk, so storing it separately would flood retrieval with
    # duplicate preamble text and crowd out the actual clause chunks.
    preamble = ""
    if matches[0].start() > 0:
        preamble = full_text[:matches[0].start()].strip()

    for start, end in spans:
        section_text = full_text[start:end].strip()
        if not section_text:
            continue

        # Prepend preamble to each section chunk so the embedding carries
        # entity names (company names, date) even for deep clause chunks
        augmented_text = f"{preamble}\n\n{section_text}" if preamble else section_text

        words = augmented_text.split()

        if len(words) <= max_words * 2:
            # Allow up to 2x max_words for augmented chunks since preamble adds context
            chunks.append(Chunk(content=augmented_text, page_number=1, chunk_index=chunk_index))
            chunk_index += 1
        else:
            # Section too long even with preamble — split the section part only,
            # prepend preamble to each sub-chunk
            section_words = section_text.split()
            s = 0
            while s < len(section_words):
                window = section_words[s: s + max_words]
                sub_chunk = f"{preamble}\n\n{' '.join(window)}" if preamble else ' '.join(window)
                chunks.append(Chunk(content=sub_chunk, page_number=1, chunk_index=chunk_index))
                chunk_index += 1
                if s + max_words >= len(section_words):
                    break
                s += max_words - 30

    return chunks
