"""Orchestrate retrieval, generation and traceable source metadata."""
from src.generate import generate_answer
from src.retrieve import retrieve_chunks, validate_top_k
from src.utils import format_citations


class HindiRAGPipeline:
    def __init__(self, top_k: int = 4, *, offline: bool = False, collection=None,
                 embedder=None, generation_client=None):
        validate_top_k(top_k)
        self.top_k = top_k
        self.offline = offline
        self.collection = collection
        self.embedder = embedder
        self.generation_client = generation_client

    def run_query(self, query_text: str) -> dict:
        chunks = retrieve_chunks(query_text, self.top_k, collection=self.collection,
                                 embedder=self.embedder)
        result = generate_answer(query_text, chunks, offline=self.offline,
                                 client=self.generation_client)
        return {
            "query": query_text, "answer": result.answer, "mode": result.mode,
            "note": result.note, "sources": chunks, "cited_indices": list(result.cited_indices),
            "formatted_citations": format_citations(chunks, result.cited_indices),
        }

    def format_output(self, result: dict) -> str:
        return "\n".join([
            f"Query: {result['query']}", f"Mode: {result['mode']}",
            f"Answer / evidence:\n{result['answer']}", result["note"],
            result["formatted_citations"],
        ])
