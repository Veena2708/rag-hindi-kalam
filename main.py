"""CLI for one question or the original six-question assignment demonstration."""
import argparse
import sys
from pathlib import Path

from src.ingest import CHROMA_PATH, DATA_PATH, MODEL_NAME, ensure_index
from src.rag_pipeline import HindiRAGPipeline
from src.retrieve import MAX_QUERY_LENGTH, validate_top_k

MANDATORY_QUERIES = [
    "SLV-III ने किस उपग्रह को कक्षा में स्थापित किया और किस वर्ष?",
    "कलाम को भारत रत्न किस वर्ष प्राप्त हुआ?",
    "पोखरण-II में कलाम की क्या भूमिका थी?",
    "Which institution did Kalam attend to study aeronautical engineering?",
    "Who co-wrote the autobiography, and in what year was it published?",
    "How and where did Kalam die in 2015?",
]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", help="One Hindi or English question; omit to run the six examples.")
    parser.add_argument("--offline", action="store_true", help="Return retrieved excerpts; never call Gemini.")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--pdf", type=Path, default=DATA_PATH)
    parser.add_argument("--index-dir", type=Path, default=CHROMA_PATH)
    parser.add_argument("--output", type=Path, help="Optional report path (default for six examples: outputs/latest_results.md).")
    args = parser.parse_args(argv)
    try:
        validate_top_k(args.top_k)
        if args.query is not None and (not args.query.strip() or len(args.query) > MAX_QUERY_LENGTH):
            raise ValueError(f"Provide a nonempty query of at most {MAX_QUERY_LENGTH} characters.")
    except ValueError as exc:
        parser.error(str(exc))
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    collection = ensure_index(args.pdf, args.index_dir)
    pipeline = HindiRAGPipeline(top_k=args.top_k, offline=args.offline, collection=collection)
    queries = MANDATORY_QUERIES if args.query is None else [args.query]
    report = ["# RAG demonstration run", f"Document: {args.pdf.name}", f"Embedding model: {MODEL_NAME}",
              "This is a qualitative demonstration, not a measured accuracy or grounding benchmark."]
    for idx, query in enumerate(queries, 1):
        result = pipeline.run_query(query)
        formatted = pipeline.format_output(result)
        print(f"\n[{idx}/{len(queries)}]\n{formatted}\n")
        report.extend([f"## Query {idx}", formatted])
    output = args.output or (Path(__file__).resolve().parent / "outputs" / "latest_results.md"
                             if args.query is None else None)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("\n\n".join(report) + "\n", encoding="utf-8")
        print(f"Report written to {output}")


if __name__ == "__main__":
    main()
