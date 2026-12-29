"""Multilingual E5 retrieval with exact metadata and cosine similarity."""
from typing import Any

from src.ingest import ensure_index, get_embedder
from src.utils import normalize_devanagari

MAX_TOP_K = 20
MAX_QUERY_LENGTH = 2000


def validate_top_k(top_k: int) -> None:
    if type(top_k) is not int or not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be an integer from 1 to {MAX_TOP_K}.")


def retrieve_chunks(query: str, top_k: int = 4, *, collection=None,
                    embedder=None) -> list[dict[str, Any]]:
    validate_top_k(top_k)
    query = normalize_devanagari(query)
    if not query:
        return []
    if len(query) > MAX_QUERY_LENGTH:
        raise ValueError(f"Query must be at most {MAX_QUERY_LENGTH} characters.")
    if collection is None:
        collection = ensure_index()
    count = collection.count()
    if count == 0:
        return []
    if embedder is None:
        embedder = get_embedder()
    embedding = embedder.encode([f"query: {query}"], normalize_embeddings=True).tolist()
    results = collection.query(query_embeddings=embedding, n_results=min(top_k, count),
                               include=["documents", "metadatas", "distances"])
    retrieved = []
    for doc, meta, distance, chunk_id in zip(
        results["documents"][0], results["metadatas"][0],
        results["distances"][0], results["ids"][0], strict=True
    ):
        if not isinstance(doc, str) or not meta:
            continue
        retrieved.append({"chunk_id": chunk_id, "page": meta["page"],
                          "section": meta["section"], "text": doc,
                          "score": round(1.0 - float(distance), 4),
                          "metadata": {**meta, "chunk_id": chunk_id}})
    return retrieved
