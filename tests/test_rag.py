import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.generate import (NO_ANSWER_EN, construct_prompt, generate_answer,
                          fallback_context_answer)
from src.ingest import chunk_document, ensure_index, extract_pages_from_pdf
from src.rag_pipeline import HindiRAGPipeline
from src.retrieve import retrieve_chunks, validate_top_k
from src.utils import normalize_devanagari


class Array(list):
    def tolist(self):
        return list(self)


class FakeEmbedder:
    def __init__(self):
        self.calls = []
    def encode(self, texts, **kwargs):
        self.calls.append((texts, kwargs))
        return Array([[1.0, 0.0] for _ in texts])


class FakeCollection:
    def __init__(self, name="test", metadata=None):
        self.name = name
        self.metadata = metadata or {}
        self.records = []
        self.last_query = None
    def count(self):
        return len(self.records)
    def add(self, ids, embeddings, documents, metadatas):
        self.records.extend(zip(ids, documents, metadatas))
    def query(self, **kwargs):
        self.last_query = kwargs
        selected = self.records[:kwargs["n_results"]]
        return {"ids": [[r[0] for r in selected]], "documents": [[r[1] for r in selected]],
                "metadatas": [[r[2] for r in selected]], "distances": [[1.25 for _ in selected]]}


class FakeClient:
    def __init__(self):
        self.collections = {}
    def list_collections(self):
        return list(self.collections)
    def get_collection(self, name):
        return self.collections[name]
    def create_collection(self, name, metadata):
        collection = FakeCollection(name, metadata)
        self.collections[name] = collection
        return collection
    def delete_collection(self, name):
        del self.collections[name]


def fixture_collection():
    c = FakeCollection()
    c.add(["chk_001"], [[1., 0.]], ["यह एक परीक्षण अंश है।"],
          [{"page": 7, "section": "परीक्षण", "chunk_id": "chk_001"}])
    return c


def fake_gemini(text):
    return SimpleNamespace(models=SimpleNamespace(
        generate_content=lambda **kwargs: SimpleNamespace(text=text)))


class ChunkTests(unittest.TestCase):
    def test_unicode_preserves_joiners_and_removes_controls(self):
        self.assertEqual(normalize_devanagari("  क्\u200dष\u200c\u200b\ufeff  "), "क्\u200dष\u200c")

    def test_bounded_chunks_long_sentence_and_long_token(self):
        for text in ["एक लंबा वाक्य। " * 70, "क" * 1600, "abc " * 300]:
            chunks = chunk_document([{"page": 3, "section": "test", "text": text}], 100, 20)
            self.assertGreater(len(chunks), 1)
            self.assertTrue(all(0 < len(c["text"]) <= 100 for c in chunks))
            self.assertTrue(all(c["page"] == 3 and c["section"] == "test" for c in chunks))
            self.assertEqual(len({c["chunk_id"] for c in chunks}), len(chunks))

    def test_zero_overlap_and_invalid_settings(self):
        text = "abcdefghij" * 12
        chunks = chunk_document([{"page": 1, "section": "x", "text": text}], 20, 0)
        self.assertEqual("".join(c["text"] for c in chunks), text)
        for size, overlap in [(0, 0), (10, 10), (10, -1)]:
            with self.assertRaises(ValueError):
                chunk_document([], size, overlap)


class IndexTests(unittest.TestCase):
    def test_pdf_extraction_real_pymupdf(self):
        import pymupdf
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.pdf"
            with pymupdf.open() as doc:
                doc.new_page().insert_text((72, 72), "Synthetic page one")
                doc.new_page().insert_text((72, 72), "Synthetic page two")
                doc.save(path)
            pages = extract_pages_from_pdf(path)
            self.assertEqual([p["page"] for p in pages], [1, 2])
            self.assertIn("Synthetic page two", pages[1]["text"])

    def test_reuse_rebuild_partial_and_changed_pdf(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.pdf"
            path.write_bytes(b"version 1")
            client, model = FakeClient(), FakeEmbedder()
            with patch("src.ingest.extract_pages_from_pdf", return_value=[
                {"page": 1, "section": "fixture", "text": "A synthetic passage."}
            ]):
                first = ensure_index(path, client=client, embedder=model)
                self.assertEqual(model.calls[0][0], ["passage: A synthetic passage."])
                self.assertTrue(model.calls[0][1]["normalize_embeddings"])
                self.assertIs(first, ensure_index(path, client=client, embedder=model))
                self.assertEqual(len(model.calls), 1)
                first.records.clear()
                rebuilt = ensure_index(path, client=client, embedder=model)
                self.assertIsNot(first, rebuilt)
                path.write_bytes(b"version 2")
                second = ensure_index(path, client=client, embedder=model)
                self.assertNotEqual(rebuilt.name, second.name)
                self.assertEqual(len(client.collections), 2)

    def test_empty_pdf_does_not_create_collection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.pdf"
            path.write_bytes(b"empty")
            client = FakeClient()
            with patch("src.ingest.extract_pages_from_pdf", return_value=[]):
                with self.assertRaisesRegex(ValueError, "No extractable text"):
                    ensure_index(path, client=client, embedder=FakeEmbedder())
            self.assertFalse(client.collections)


class RetrievalGenerationTests(unittest.TestCase):
    def test_query_prefix_top_k_and_true_cosine(self):
        c, m = fixture_collection(), FakeEmbedder()
        results = retrieve_chunks("  प्रश्न  ", 4, collection=c, embedder=m)
        self.assertEqual(m.calls[0][0], ["query: प्रश्न"])
        self.assertTrue(m.calls[0][1]["normalize_embeddings"])
        self.assertEqual(c.last_query["n_results"], 1)
        self.assertEqual(results[0]["score"], -0.25)
        self.assertEqual(results[0]["page"], 7)

    def test_blank_empty_invalid_k(self):
        self.assertEqual(retrieve_chunks("  "), [])
        self.assertEqual(retrieve_chunks("question", collection=FakeCollection()), [])
        for k in [0, -1, 21, True, 1.5]:
            with self.assertRaises(ValueError):
                validate_top_k(k)

    def test_no_hardcoded_assignment_answers(self):
        chunks = retrieve_chunks("question", collection=fixture_collection(), embedder=FakeEmbedder())
        queries = ["SLV-III", "भारत रत्न", "पोखरण", "institution", "autobiography", "die in 2015"]
        for query in queries:
            result = fallback_context_answer(query, chunks)
            self.assertEqual(result.mode, "retrieved_excerpt")
            self.assertIn(chunks[0]["text"], result.answer)
            self.assertEqual(result.cited_indices, (1,))
            self.assertNotIn("1997", result.answer)
            self.assertNotIn("1980", result.answer)

    def test_provider_not_called_offline_or_without_sources(self):
        with patch("src.generate.construct_prompt", side_effect=AssertionError):
            chunks = retrieve_chunks("question", collection=fixture_collection(), embedder=FakeEmbedder())
            self.assertEqual(generate_answer("question", chunks, offline=True).mode, "retrieved_excerpt")
            self.assertEqual(generate_answer("question", []).answer, NO_ANSWER_EN)

    def test_model_citation_validation_and_abstention(self):
        chunks = retrieve_chunks("question", collection=fixture_collection(), embedder=FakeEmbedder())
        self.assertIn("[1] Page 7", construct_prompt("question", chunks))
        valid = generate_answer("question", chunks, client=fake_gemini("An example [1]."))
        self.assertEqual((valid.mode, valid.cited_indices), ("gemini", (1,)))
        for answer in ["No reference", "Unjustified [2]", "", "Wrong [0]"]:
            self.assertEqual(generate_answer("question", chunks, client=fake_gemini(answer)).mode,
                             "retrieved_excerpt")
        self.assertEqual(generate_answer("question", chunks, client=fake_gemini(NO_ANSWER_EN)).mode,
                         "gemini_abstained")

    def test_provider_failure_does_not_leak_exception(self):
        chunks = retrieve_chunks("question", collection=fixture_collection(), embedder=FakeEmbedder())
        def fail(**kwargs):
            raise RuntimeError("sensitive dummy value")
        client = SimpleNamespace(models=SimpleNamespace(generate_content=fail))
        result = generate_answer("question", chunks, client=client)
        self.assertEqual(result.mode, "retrieved_excerpt")
        self.assertNotIn("sensitive", result.note)

    def test_pipeline_citations_and_mode(self):
        pipeline = HindiRAGPipeline(offline=True, collection=fixture_collection(), embedder=FakeEmbedder())
        result = pipeline.run_query("question")
        self.assertEqual(result["mode"], "retrieved_excerpt")
        self.assertEqual(result["cited_indices"], [1])
        self.assertIn("page: 7", result["formatted_citations"])
        self.assertIn("referenced", result["formatted_citations"])


if __name__ == "__main__":
    unittest.main()
