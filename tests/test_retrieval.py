"""Tests for BM25 and the hybrid retriever's fallback behaviour."""

from __future__ import annotations

import unittest

from repopost.retrieval import BM25Index, HybridRetriever
from tests.helpers import CHUNKS, make_settings


class RetrievalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = make_settings()
        self.bm25 = BM25Index(CHUNKS)

    def test_bm25_finds_the_relevant_chunk(self) -> None:
        hits = self.bm25.search("how does BM25 retrieval work", k=3)
        self.assertTrue(hits)
        self.assertEqual(hits[0].chunk.id, "c1")

    def test_bm25_does_not_return_unrelated_text_first(self) -> None:
        hits = self.bm25.search("rubric grounding completeness", k=2)
        self.assertEqual(hits[0].chunk.id, "c2")

    def test_path_filter_is_applied(self) -> None:
        retriever = HybridRetriever(CHUNKS, self.settings, mode="bm25")
        hits = retriever.search("chatbot", k=3, path_prefix="corpus/context")
        self.assertTrue(hits)
        self.assertTrue(all(hit.chunk.path.startswith("corpus/context") for hit in hits))

    def test_bm25_mode_does_not_load_a_model(self) -> None:
        retriever = HybridRetriever(CHUNKS, self.settings, mode="bm25")
        self.assertEqual(retriever.mode, "bm25")
        self.assertIsNone(retriever.dense)

    def test_rrf_scores_are_positive(self) -> None:
        retriever = HybridRetriever(CHUNKS, self.settings, mode="bm25")
        hits = retriever.search("retrieval", k=2)
        self.assertTrue(all(hit.score > 0 for hit in hits))


if __name__ == "__main__":
    unittest.main()
