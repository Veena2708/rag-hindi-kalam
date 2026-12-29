"""Extract, chunk and index a local text-based PDF."""
import hashlib
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.utils import clean_extracted_text

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "Agni_Ki_Udaan_Adhyayan_Sahayika_Hindi.pdf"
CHROMA_PATH = BASE_DIR / "chroma_db"
COLLECTION_NAME = "hindi_kalam_rag"
MODEL_NAME = "intfloat/multilingual-e5-small"
INDEX_VERSION = "2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def extract_pages_from_pdf(pdf_path: str | Path) -> list[dict]:
    import pymupdf

    pages = []
    section = "परिचय"
    with pymupdf.open(pdf_path) as document:
        for i, page in enumerate(document, start=1):
            text = clean_extracted_text(page.get_text())
            for line in text.splitlines():
                if re.match(r"^\d+\s*·", line) or any(
                    heading in line for heading in ("विषय-सूची", "त्वरित तथ्य-सारांश")
                ):
                    section = line
                    break
            pages.append({"page": i, "section": section, "text": text})
    return pages


def _windows(text: str, size: int, overlap: int):
    """Prefer sentence/word boundaries; always advance, even for one long token."""
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            lower = start + size // 2
            boundaries = [m.end() for m in re.finditer(r"[।.!?](?=\s|$)", text[start:end])]
            boundary = start + boundaries[-1] if boundaries else -1
            if boundary < lower:
                boundary = text.rfind(" ", lower, end + 1)
            if boundary >= lower and boundary > start:
                end = boundary
        yield text[start:end].strip()
        if end == len(text):
            break
        next_start = max(start + 1, end - overlap)
        # Move toward a word boundary if it doesn't erase all overlap.
        if next_start > start and text[next_start - 1] != " " and text[next_start] != " ":
            space = text.find(" ", next_start, end)
            if space >= 0:
                next_start = space + 1
        start = next_start


def chunk_document(pages_data: list[dict], chunk_size: int = CHUNK_SIZE,
                   chunk_overlap: int = CHUNK_OVERLAP) -> list[dict]:
    if chunk_size < 2 or not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Require chunk_size >= 2 and 0 <= chunk_overlap < chunk_size.")
    chunks = []
    for page in pages_data:
        for paragraph in re.split(r"\n\s*\n", page["text"]):
            text = " ".join(paragraph.split())
            for chunk in _windows(text, chunk_size, chunk_overlap):
                if chunk:
                    chunks.append({"chunk_id": f"chk_{len(chunks) + 1:03d}",
                                   "page": page["page"], "section": page["section"],
                                   "text": chunk})
    return chunks


def source_fingerprint(pdf_path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(pdf_path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    digest.update(f"|{MODEL_NAME}|{INDEX_VERSION}|{CHUNK_SIZE}|{CHUNK_OVERLAP}".encode())
    return digest.hexdigest()


@lru_cache(maxsize=1)
def get_embedder() -> Any:
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)


def ensure_index(pdf_path: str | Path = DATA_PATH, chroma_path: str | Path = CHROMA_PATH,
                 *, client=None, embedder=None) -> Any:
    """Reuse only a completed index of this exact PDF and pipeline version.

    Local single-process indexing; each fingerprint has its own collection.
    An incomplete index can be rebuilt without touching a different document's index.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    fingerprint = source_fingerprint(pdf_path)
    name = f"{COLLECTION_NAME}_{fingerprint[:24]}"
    if client is None:
        import chromadb
        client = chromadb.PersistentClient(path=str(chroma_path))
    names = {item if isinstance(item, str) else item.name for item in client.list_collections()}
    if name in names:
        collection = client.get_collection(name=name)
        meta = collection.metadata or {}
        if meta.get("fingerprint") != fingerprint:
            raise RuntimeError("Index fingerprint mismatch; use a different index directory.")
        if meta.get("chunk_count") == collection.count() > 0:
            return collection
        client.delete_collection(name=name)

    chunks = chunk_document(extract_pages_from_pdf(pdf_path))
    if not chunks:
        raise ValueError("No extractable text found. Scanned PDFs require OCR before ingestion.")
    if source_fingerprint(pdf_path) != fingerprint:
        raise RuntimeError("PDF changed during extraction; run ingestion again.")
    if embedder is None:
        embedder = get_embedder()
    metadata = {"hnsw:space": "cosine", "fingerprint": fingerprint,
                "chunk_count": len(chunks)}
    collection = client.create_collection(name=name, metadata=metadata)
    # Batch encoding and writes also avoid Chroma's maximum batch size.
    for offset in range(0, len(chunks), 64):
        batch = chunks[offset:offset + 64]
        embeddings = embedder.encode(
            [f"passage: {c['text']}" for c in batch],
            normalize_embeddings=True, show_progress_bar=False
        ).tolist()
        collection.add(ids=[c["chunk_id"] for c in batch],
                       embeddings=embeddings, documents=[c["text"] for c in batch],
                       metadatas=[{"page": c["page"], "section": c["section"],
                                   "chunk_id": c["chunk_id"]} for c in batch])
    if collection.count() != len(chunks):
        raise RuntimeError("Incomplete index; run ingestion again.")
    return collection


def ingest_document(pdf_path: str | Path = DATA_PATH,
                    chroma_path: str | Path = CHROMA_PATH) -> int:
    return ensure_index(pdf_path, chroma_path).count()


if __name__ == "__main__":
    print(f"Indexed {ingest_document()} chunks.")
