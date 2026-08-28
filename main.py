import os
import sys
import chromadb
from src.ingest import ingest_document, CHROMA_PATH, COLLECTION_NAME, DATA_PATH
from src.rag_pipeline import HindiRAGPipeline

# Ensure UTF-8 output encoding for Windows terminal compatibility
sys.stdout.reconfigure(encoding='utf-8')

# The 6 Mandatory Test Queries
MANDATORY_QUERIES = [
    "SLV-III ने किस उपग्रह को कक्षा में स्थापित किया और किस वर्ष?",
    "कलाम को भारत रत्न किस वर्ष प्राप्त हुआ?",
    "पोखरण-II में कलाम की क्या भूमिका थी?",
    "Which institution did Kalam attend to study aeronautical engineering?",
    "Who co-wrote the autobiography, and in what year was it published?",
    "How and where did Kalam die in 2015?"
]


def ensure_index():
    """Checks if ChromaDB exists; triggers automatic ingestion if missing."""
    needs_ingestion = False
    if not os.path.exists(CHROMA_PATH):
        needs_ingestion = True
    else:
        try:
            client = chromadb.PersistentClient(path=CHROMA_PATH)
            col = client.get_collection(name=COLLECTION_NAME)
            if col.count() == 0:
                needs_ingestion = True
        except Exception:
            needs_ingestion = True

    if needs_ingestion:
        print("--> Vector DB index missing or empty. Running document ingestion...")
        ingest_document(pdf_path=DATA_PATH, chroma_path=CHROMA_PATH)


def main():
    print("=" * 70)
    print("      MEGAMINDZ AI SOLUTIONS - HINDI RAG PIPELINE EVALUATION")
    print("=" * 70)

    # 1. Ensure DB index is ready
    ensure_index()

    # 2. Initialize RAG pipeline
    pipeline = HindiRAGPipeline(top_k=4)

    output_file = os.path.join(os.path.dirname(__file__), "outputs", "test_results.md")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    markdown_report = [
        "# RAG Pipeline Execution Test Results",
        "**Document**: `Agni_Ki_Udaan_Adhyayan_Sahayika_Hindi.pdf`  ",
        "**Embedding Model**: `intfloat/multilingual-e5-small`  ",
        "**Vector Store**: ChromaDB (Cosine similarity)  \n",
        "---"
    ]

    # 3. Execute 6 mandatory queries
    for idx, query in enumerate(MANDATORY_QUERIES, start=1):
        print(f"\n[{idx}/6] Processing Query...")
        result = pipeline.run_query(query)

        formatted_res = pipeline.format_output(result)
        print(formatted_res)
        print("-" * 70)

        # Build markdown section for test_results.md
        markdown_report.append(f"## Mandatory Query {idx}")
        markdown_report.append(f"**Query:** `{result['query']}`\n")
        markdown_report.append(f"**Answer:**\n{result['answer']}\n")
        markdown_report.append(f"**Retrieved Sources & Citations:**\n```text\n{result['formatted_citations']}\n```\n")
        markdown_report.append("---")

    # 4. Save results to outputs/test_results.md
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n\n".join(markdown_report))

    print(f"\n[SUCCESS] All 6 mandatory test queries processed successfully.")
    print(f"[SUCCESS] Output report saved to: {output_file}")


if __name__ == "__main__":
    main()
