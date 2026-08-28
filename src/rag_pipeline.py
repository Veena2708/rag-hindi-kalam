from typing import Dict, Any
from src.retrieve import retrieve_chunks
from src.generate import generate_answer
from src.utils import format_citations


class HindiRAGPipeline:
    """
    End-to-End RAG Pipeline for Hindi/English queries over Agni Ki Udaan PDF document.
    Integrates Vector Retrieval (ChromaDB), Grounded LLM Generation, and Automatic Citation.
    """

    def __init__(self, top_k: int = 4):
        self.top_k = top_k

    def run_query(self, query_text: str) -> Dict[str, Any]:
        """
        Executes complete RAG pipeline for a given query:
        1. Vector Retrieval of top-k chunks
        2. Grounded Generation
        3. Automatic Source Citation Formatting
        """
        chunks = retrieve_chunks(query_text, top_k=self.top_k)
        answer = generate_answer(query_text, chunks)
        citations_str = format_citations(chunks)

        return {
            "query": query_text,
            "answer": answer,
            "sources": chunks,
            "formatted_citations": citations_str
        }

    def format_output(self, result: Dict[str, Any]) -> str:
        """
        Formats pipeline output for terminal display or markdown reports.
        """
        output = [
            f"Query:",
            f"{result['query']}\n",
            f"Answer:",
            f"{result['answer']}\n",
            f"{result['formatted_citations']}"
        ]
        return "\n".join(output)
