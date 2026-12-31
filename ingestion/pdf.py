from pathlib import Path
from typing import List
import pymupdf as fitz
from knowledge.schema import Evidence


def _split_words_with_overlap(text: str, max_words: int, overlap_words: int) -> List[str]:
    """Split text into overlapping word windows so sentences at boundaries stay intact."""
    words = text.split()
    if len(words) <= max_words:
        return [text]

    step = max(1, max_words - overlap_words)
    chunks: List[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + max_words]
        if not window:
            break
        chunks.append(" ".join(window))
        if start + max_words >= len(words):
            break
    return chunks


def extract_pdf(
    pdf_path: str,
    max_words_per_chunk: int = 250,
    overlap_words: int = 40,
) -> List[Evidence]:
    """
    Extract text from each non-empty page of a PDF into Evidence objects.

    Short pages stay as a single `{stem}_page_{n}` node. Long pages are split
    into overlapping word windows (`{stem}_page_{n}_chunk_{k}`) while keeping
    the originating page number in `Evidence.page` for `[source p. X]` citations.
    """
    path_obj = Path(pdf_path)
    if not path_obj.exists():
        raise FileNotFoundError(f"PDF file not found at: {pdf_path}")

    evidence_list: List[Evidence] = []
    document = fitz.open(path_obj)
    try:
        for page_number, page in enumerate(document, start=1):
            text = page.get_text().strip()
            if not text:
                continue

            chunks = _split_words_with_overlap(text, max_words_per_chunk, overlap_words)
            for chunk_idx, chunk_text in enumerate(chunks):
                if len(chunks) == 1:
                    ev_id = f"{path_obj.stem}_page_{page_number}"
                    meta = {"pdf_path": str(path_obj.resolve())}
                else:
                    ev_id = f"{path_obj.stem}_page_{page_number}_chunk_{chunk_idx}"
                    meta = {
                        "pdf_path": str(path_obj.resolve()),
                        "page_chunk": chunk_idx,
                        "total_page_chunks": len(chunks),
                    }

                evidence_list.append(
                    Evidence(
                        id=ev_id,
                        content=chunk_text,
                        modality="pdf",
                        source=path_obj.name,
                        page=page_number,
                        confidence=0.95,
                        metadata=meta,
                    )
                )
    finally:
        document.close()

    return evidence_list
