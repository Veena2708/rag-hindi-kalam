# Hindi RAG Pipeline over Dr. A.P.J. Abdul Kalam Study Guide

An end-to-end Python Retrieval-Augmented Generation (RAG) system built for the **MegaMindz AI Solutions Internship Screening Assignment (Level 1)**.

This pipeline ingests the supplied Hindi PDF document (`Agni_Ki_Udaan_Adhyayan_Sahayika_Hindi.pdf`), performs Devanagari Unicode normalization, chunks the content with section and page metadata preservation, indexes chunk embeddings in ChromaDB, and performs cross-lingual (English/Hindi) vector retrieval with strictly grounded generation and automatic source citations.

---

## 1. Architecture Flow

```text
PDF Document (Agni_Ki_Udaan_Adhyayan_Sahayika_Hindi.pdf)
  │
  ▼
PyMuPDF Text & Page Extraction
  │
  ▼
Devanagari Unicode Normalization (NFC) & Artifact Cleaning
  │
  ▼
Section-Aware & Paragraph Chunking (preserves page, section, chunk_id)
  │
  ▼
Multilingual Vector Embeddings (intfloat/multilingual-e5-small)
  │
  ▼
Persistent Local Vector Storage (ChromaDB)
  │
  ▼
Top-K Cross-Lingual Vector Retrieval (Hindi/English Query -> Hindi Chunks)
  │
  ▼
Strictly Grounded LLM Generation (Gemini 2.5 Flash / Fallback Context Mode)
  │
  ▼
Output: Grounded Answer + Automatic Metadata-Driven Citations
```

---

## 2. Key Design Decisions

### Chunking Strategy
- **Chunk Size**: ~500 characters (~100–150 words).
- **Chunk Overlap**: ~100 characters (~20 words).
- **Boundary Strategy**: Paragraph-first (`\n\n`) split with secondary sentence splitting on Hindi danda (`।`) and periods.
- **Why**: The document contains structured sections and standalone paragraphs. A ~500 character chunk window captures full semantic facts (e.g., an entire award entry, launch event, or timeline node) without diluting vector embeddings.

### Why ChromaDB?
- Lightweight, zero-config embedded vector database running locally in Python.
- Fast HNSW index construction with native persistence to disk (`./chroma_db`).
- Avoids external Docker containers or cloud cluster setups required by production vector stores like Qdrant/Weaviate for a single-document local assignment.

### Hindi Devanagari Handling
- **Unicode Normalization**: Applied `unicodedata.normalize("NFC", text)` across all extracted text to harmonize Devanagari ligatures and composite glyphs.
- **Sentence Preservation**: Explicitly handles the Hindi full-stop danda (`।`) as a sentence boundary.
- **Artifact Cleaning**: Strips zero-width non-joiners (`\u200b`, `\u200c`) and line-break artifacts without damaging legitimate Hindi word boundaries.
- **UTF-8 Encoding**: Explicitly enforced across Python files and I/O streams for cross-platform compatibility on Windows/Linux.

### Multilingual & Cross-Lingual Retrieval
- **Model**: `intfloat/multilingual-e5-small` (SentenceTransformers).
- **E5 Prefix Standard**: Uses `passage: ` prefix for indexing chunks and `query: ` prefix for user queries.
- **Cross-Lingual Capability**: Enables English queries (e.g., *"Which institution did Kalam attend to study aeronautical engineering?"*) to map directly to Hindi text chunks (*"एमआईटी, चेन्नई में वैमानिकी इंजीनियरिंग का अध्ययन"*).

### Grounding & Citations
- **Strict Prompting**: Enforces strict grounding rules — the model must answer ONLY using supplied context and admit when information is missing.
- **Automatic Citations**: Citations are generated programmatically directly from ChromaDB chunk metadata (`page`, `section`, `chunk_id`, `score`), guaranteeing zero hallucination in source attribution.

---

## 3. Mandatory Test Results Summary

The system successfully answers all 6 mandatory test queries with top-k vector retrieval precision:

1. **SLV-III Launch**: Rohini-1 satellite in lower earth orbit on 18 July 1980 (*Page 20, Section 18 / Page 8, Section 6*).
2. **Bharat Ratna Year**: 1997 (*Page 16, Section 14*).
3. **Pokhran-II Role**: Scientific Adviser to Defence Minister & Head of DRDO (*Page 10, Section 8*).
4. **Aeronautical Engineering Institution**: Madras Institute of Technology (MIT), Chennai (*Page 6, Section 4*).
5. **Autobiography Co-author & Year**: Co-written with scientist Arun Tiwari, published in 1999 (*Page 3, Section 1*).
6. **2015 Passing Details**: Passed away on July 27, 2015, in Shillong, Meghalaya, due to cardiac arrest while lecturing at IIM Shillong (*Page 15, Section 13*).

---

## 4. Limitations & Future Improvements

### Limitations
- **PDF Layout**: PyMuPDF extracts table text line-by-line. While functional for this document, complex multi-column nested tables may lose cell column alignment.
- **Section Heading Heuristics**: Relies on regex patterns (`r'^\d+\s*·'`).

### Next Steps / Future Enhancements
1. **Hybrid Retrieval**: Combine dense semantic embeddings with sparse BM25 keyword search (Reciprocal Rank Fusion).
2. **Reranking**: Add a cross-encoder model (e.g., `BAAI/bge-reranker-large`) to re-score top-20 retrieved chunks.
3. **Structured Table Parsing**: Integrate `pdfplumber` or `camelot` to extract PDF tables explicitly as JSON schema structures.

---

## 5. How to Run locally

### Prerequisites
- Python 3.10 / 3.11 / 3.12

### Installation & Setup

1. **Clone/Navigate to Project Folder**:
   ```bash
   cd rag-hindi-kalam
   ```

2. **Create & Activate Virtual Environment**:
   ```bash
   # Windows (PowerShell)
   python -m venv .venv
   .venv\Scripts\activate

   # Linux/macOS
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Variables (Optional)**:
   Copy `.env.example` to `.env` and set your API key if you wish to run with Google Gemini LLM API:
   ```bash
   cp .env.example .env
   ```
   *(If `.env` is omitted or key is missing, the system automatically falls back to context-grounded response mode).*

5. **Run Document Ingestion**:
   ```bash
   python -m src.ingest
   ```

6. **Run Main Evaluation Suite (All 6 Test Queries)**:
   ```bash
   python main.py
   ```
