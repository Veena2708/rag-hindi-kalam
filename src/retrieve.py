import os
import chromadb
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_PATH = os.path.join(BASE_DIR, "chroma_db")
COLLECTION_NAME = "hindi_kalam_rag"
MODEL_NAME = "intfloat/multilingual-e5-small"

# Global lazy singletons to avoid re-loading model/client on every query
_embedder = None
_chroma_collection = None


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(MODEL_NAME)
    return _embedder


def get_collection() -> Any:
    global _chroma_collection
    if _chroma_collection is None:
        if not os.path.exists(CHROMA_PATH):
            raise FileNotFoundError(f"ChromaDB persistent directory not found at {CHROMA_PATH}. Run ingestion first!")
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        _chroma_collection = client.get_collection(name=COLLECTION_NAME)
    return _chroma_collection


def retrieve_chunks(query: str, top_k: int = 4) -> List[Dict[str, Any]]:
    """
    Retrieves the top_k relevant chunks from ChromaDB for a given query (Hindi or English).
    Returns list of dicts with chunk text, metadata, and similarity score.
    """
    if not query.strip():
        return []

    embedder = get_embedder()
    collection = get_collection()

    # Prepend query: prefix required by E5 model
    query_text = f"query: {query.strip()}"
    query_embedding = embedder.encode([query_text]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    retrieved = []
    if results and results.get("documents"):
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]

        for doc, meta, dist in zip(docs, metas, distances):
            # ChromaDB cosine distance range [0, 2], calculate similarity score
            score = max(0.0, 1.0 - float(dist))
            retrieved.append({
                "chunk_id": meta.get("chunk_id", "N/A"),
                "page": meta.get("page", 0),
                "section": meta.get("section", "N/A"),
                "text": doc,
                "score": round(score, 4),
                "metadata": meta
            })

    return retrieved


if __name__ == "__main__":
    test_q = "SLV-III ने किस उपग्रह को कक्षा में स्थापित किया और किस वर्ष?"
    results = retrieve_chunks(test_q, top_k=3)
    print(f"Query: {test_q}\nRetrieved {len(results)} chunks:")
    for r in results:
        print(f"- Page {r['page']} | Section: \"{r['section']}\" | Score: {r['score']}")
