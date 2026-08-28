import os
import sys
import re
import pymupdf
import chromadb
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any

from src.utils import clean_extracted_text

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "Agni_Ki_Udaan_Adhyayan_Sahayika_Hindi.pdf")
CHROMA_PATH = os.path.join(BASE_DIR, "chroma_db")
COLLECTION_NAME = "hindi_kalam_rag"
MODEL_NAME = "intfloat/multilingual-e5-small"


def extract_pages_from_pdf(pdf_path: str) -> List[Dict[str, Any]]:
    """
    Extracts text page-by-page from PDF with page numbers.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found at: {pdf_path}")

    doc = pymupdf.open(pdf_path)
    pages_data = []

    current_section = "परिचय"

    for i in range(len(doc)):
        page = doc[i]
        page_num = i + 1
        raw_text = page.get_text()
        cleaned_text = clean_extracted_text(raw_text)

        lines = [line.strip() for line in cleaned_text.splitlines() if line.strip()]
        
        # Heading detection heuristic (e.g., '1 · ...', '15 · ...', 'विषय-सूची')
        for line in lines:
            if re.match(r'^\d+\s*·', line) or 'विषय-सूची' in line or 'त्वरित तथ्य-सारांश' in line:
                current_section = line
                break

        pages_data.append({
            "page": page_num,
            "section": current_section,
            "text": cleaned_text
        })

    doc.close()
    return pages_data


def chunk_document(pages_data: List[Dict[str, Any]], chunk_size: int = 500, chunk_overlap: int = 100) -> List[Dict[str, Any]]:
    """
    Section-aware and paragraph-aware chunking strategy.
    Preserves page number, section heading, and unique chunk_id.
    """
    chunks = []
    chunk_counter = 0

    for page_info in pages_data:
        page_num = page_info["page"]
        section = page_info["section"]
        text = page_info["text"]

        if not text.strip():
            continue

        # Split page text into paragraphs first
        paragraphs = text.split("\n\n")

        for para in paragraphs:
            para_clean = " ".join(para.split()).strip()
            if not para_clean:
                continue

            # If paragraph fits within target chunk size, store directly
            if len(para_clean) <= chunk_size:
                chunk_counter += 1
                chunks.append({
                    "chunk_id": f"chk_{chunk_counter:03d}",
                    "page": page_num,
                    "section": section,
                    "text": para_clean
                })
            else:
                # If paragraph is long, split by Hindi danda (।) or periods while maintaining overlap
                sentences = re.split(r'([।\.\?])', para_clean)
                reconstructed = []
                for idx in range(0, len(sentences)-1, 2):
                    reconstructed.append(sentences[idx] + sentences[idx+1])
                if len(sentences) % 2 == 1 and sentences[-1]:
                    reconstructed.append(sentences[-1])

                current_chunk = ""
                for sent in reconstructed:
                    if len(current_chunk) + len(sent) <= chunk_size:
                        current_chunk += " " + sent
                    else:
                        if current_chunk.strip():
                            chunk_counter += 1
                            chunks.append({
                                "chunk_id": f"chk_{chunk_counter:03d}",
                                "page": page_num,
                                "section": section,
                                "text": current_chunk.strip()
                            })
                        # Overlap: keep tail of current chunk
                        overlap_text = current_chunk[-chunk_overlap:] if len(current_chunk) > chunk_overlap else ""
                        current_chunk = overlap_text + " " + sent

                if current_chunk.strip():
                    chunk_counter += 1
                    chunks.append({
                        "chunk_id": f"chk_{chunk_counter:03d}",
                        "page": page_num,
                        "section": section,
                        "text": current_chunk.strip()
                    })

    return chunks


def ingest_document(pdf_path: str = DATA_PATH, chroma_path: str = CHROMA_PATH) -> int:
    """
    Ingests PDF, chunks it, generates embeddings using SentenceTransformer, and stores in ChromaDB.
    """
    print(f"--> Extracting pages from: {pdf_path}")
    pages_data = extract_pages_from_pdf(pdf_path)
    print(f"    Extracted {len(pages_data)} pages.")

    print("--> Chunking document with section & page awareness...")
    chunks = chunk_document(pages_data, chunk_size=500, chunk_overlap=100)
    print(f"    Generated {len(chunks)} total chunks.")

    print(f"--> Loading embedding model: {MODEL_NAME}...")
    embedder = SentenceTransformer(MODEL_NAME)

    # E5 models require 'passage: ' prefix for document passages
    passage_texts = [f"passage: {c['text']}" for c in chunks]
    print("--> Embedding chunks...")
    embeddings = embedder.encode(passage_texts, show_progress_bar=False).tolist()

    print(f"--> Initializing local ChromaDB client at: {chroma_path}")
    chroma_client = chromadb.PersistentClient(path=chroma_path)

    # Clear/recreate collection for idempotent repeatability
    try:
        chroma_client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    ids = [c["chunk_id"] for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [
        {
            "page": c["page"],
            "section": c["section"],
            "chunk_id": c["chunk_id"]
        }
        for c in chunks
    ]

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas
    )

    print(f"[SUCCESS] Ingestion complete. Stored {collection.count()} chunks in ChromaDB collection '{COLLECTION_NAME}'.")
    return collection.count()


if __name__ == "__main__":
    ingest_document()
