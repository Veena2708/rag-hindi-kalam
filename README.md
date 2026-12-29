# Hindi RAG — A.P.J. Abdul Kalam Study Guide

A bilingual document-question-answering prototype built in Python for the MegaMindz AI Solutions internship screening assignment (Level 1). It indexes a Hindi study-guide PDF, retrieves relevant passages for Hindi or English questions, and optionally uses Gemini to produce a cited answer.

**Tech stack:** Python · PyMuPDF · SentenceTransformers · multilingual E5 · ChromaDB · Google Gemini (optional)

## What it demonstrates

- Unicode-aware Hindi text extraction and page/section metadata.
- Paragraph-first, bounded character chunking with overlap at word or sentence boundaries where possible.
- Cross-lingual semantic retrieval using multilingual E5 query/passage prefixes and normalized embeddings.
- Versioned local vector indexes keyed by PDF content and pipeline settings, with partial-index recovery.
- Optional LLM responses with numbered references; a transparent extractive mode without a generation API key.
- A CLI for individual questions and the six original assignment questions.

## Architecture

```mermaid
flowchart TD
    A[Hindi PDF] --> B[Page extraction and NFC normalization]
    B --> C[Page-aware chunks with source metadata]
    C --> D[Multilingual E5 embeddings]
    D --> E[(Local ChromaDB cosine index)]
    Q[Hindi or English question] --> R[E5 query embedding]
    R --> E
    E --> S[Top-k retrieved passages]
    S --> G[Optional Gemini generation]
    S --> F[Local excerpt mode]
    G --> V[Source-number validation]
    V --> O[Response and retrieved source metadata]
    F --> O
```

The index uses 500-character windows with up to 100 characters of overlap within long paragraphs. Page references are one-based physical PDF pages. Section names are inferred from headings, not a fully parsed document outline. Similarity scores are cosine similarities, not probabilities or measures of answer correctness.

## Quick start

Use Python 3.10–3.12 (the lightweight regression suite was run with Python 3.12). The full stack requires compatible PyTorch/ChromaDB wheels and network access for initial dependency and multilingual model downloads.

```bash
git clone https://github.com/Veena2708/rag-hindi-kalam.git
cd rag-hindi-kalam
python -m venv .venv
```

Activate the environment:

- **Windows PowerShell:** `.venv\Scripts\Activate.ps1`
- **Linux/macOS:** `source .venv/bin/activate`

```bash
python -m pip install -r requirements.txt
python main.py --offline --query "कलाम को भारत रत्न किस वर्ष प्राप्त हुआ?"
python main.py --offline --query "Which institution did Kalam attend?"
```

The first query automatically builds the local index. Subsequent runs reuse it if the source PDF, chunking settings and index version are unchanged.

To index explicitly, run `python -m src.ingest`. To use another local text-based PDF, provide `--pdf path/to/document.pdf --index-dir path/to/index`. Use only documents you have permission to process.

### Optional Gemini generation

Copy `.env.example` to `.env` and set `GEMINI_API_KEY`. The default model is `gemini-2.5-flash` (configurable via `GEMINI_MODEL`; requires access to that model).

```bash
python main.py --query "Who co-wrote the autobiography?"
```

Gemini receives the question and retrieved document excerpts. Use `--offline` if you do not want the application to send those data to Gemini. Offline refers to generation; the embedding model must already be downloaded for fully disconnected use. Never commit API keys.

### Six-question demonstration

```bash
python main.py --offline
python main.py --top-k 4 --output outputs/latest_results.md
```

The generated report records the output mode, evidence, and retrieved sources. It is a qualitative demonstration, **not an accuracy benchmark**. The default report is gitignored. The original assignment output in [outputs/test_results.md](outputs/test_results.md) is explicitly historical: the previous fallback used hardcoded assignment answers and therefore cannot establish grounded generation performance.

## Output modes and grounding

| Mode | Meaning |
| --- | --- |
| `retrieved_excerpt` | Literal top-ranked passage, in its original document language. Not a verified answer or translation. Used without Gemini, with `--offline`, or on provider/validation failure. |
| `gemini` | Generated answer with in-range numbered source references. |
| `gemini_abstained` | Model reports that the retrieved context does not contain the requested information. |
| `no_sources` | No retrieved passages; the system abstains. |

Each retrieved source includes its page, inferred section, chunk ID and cosine similarity. The report distinguishes referenced sources from other retrieved passages. Citation-number validation does not establish that the model's claims are entailed by the cited passage. No hardcoded question-answer shortcuts are used.

## Project structure

```text
rag-hindi-kalam/
├── data/                     # Existing assignment PDF
├── src/
│   ├── ingest.py             # Extraction, chunking, fingerprints and local indexing
│   ├── retrieve.py           # E5 query embedding and cosine search
│   ├── generate.py           # Optional Gemini and literal excerpt fallback
│   ├── rag_pipeline.py       # Orchestration and response metadata
│   └── utils.py              # Unicode cleaning and source formatting
├── tests/test_rag.py         # Lightweight regression tests
├── outputs/test_results.md   # Archived original assignment run
├── main.py                   # CLI
├── requirements.txt          # Full runtime dependencies
├── requirements-test.txt     # Lightweight test dependency
└── .env.example              # Optional configuration
```

## Testing

```bash
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -v
```

The 13 regression tests exercise bounded chunking, preserving Hindi joiners, genuine synthetic PDF extraction with PyMuPDF, index reuse and invalidation using a fake store, Unicode query handling, E5 prefix/normalization arguments, retrieval limits, cosine-score conversion, fallback behavior, provider failure, abstention and source-reference validation. The model, ChromaDB and Gemini are mocked in this suite; no API key or model download is required.

Actual cross-lingual retrieval quality and live Gemini generation on the assignment PDF still require a full integration run. No new accuracy, latency, precision or recall metrics are claimed.

## Limitations and next steps

- The input must have extractable text; scanned PDFs need OCR and complex tables may lose structure.
- Section detection and character-based chunking are heuristics; they are not token-aware or fully layout-aware.
- Similarity does not establish relevance; out-of-domain queries can return unrelated excerpts. Offline excerpts are not synthesized answers.
- LLM prompting and source-number checks do not guarantee factual grounding or prevent all prompt injection.
- Local index maintenance is designed for a single process, not concurrent production writes. Older document versions remain on disk; delete the local index directory if you want to rebuild all collections.
- Dependency versions are minimums rather than a locked environment. Full runtime compatibility is not independently validated by the lightweight tests.
- Next: annotated multilingual relevance judgments, Recall@k/MRR, answer-support checks, out-of-domain evaluation, hybrid retrieval and reranking.

## Attribution

Built as an internship screening prototype. The existing study-guide PDF is retained from the assignment repository; its inclusion does not grant redistribution rights. Confirm permission before redistributing the document.
