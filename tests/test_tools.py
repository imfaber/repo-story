"""Tests for the evidence ledger and the tool registry surface."""

from __future__ import annotations

import unittest

from repopost.models import RetrievalHit
from repopost.tools import EvidenceLedger
from tests.helpers import CHUNKS


class LedgerTests(unittest.TestCase):
    def test_ids_are_stable_and_deduplicated(self) -> None:
        ledger = EvidenceLedger()
        hit = RetrievalHit(chunk=CHUNKS[0], score=0.5)
        first = ledger.add(hit, query="retrieval", tool="search_repo")
        second = ledger.add(hit, query="another query", tool="search_repo")
        self.assertEqual(first.id, "E1")
        self.assertEqual(second.id, "E1")
        self.assertEqual(len(ledger.all()), 1)

    def test_new_chunks_get_sequential_ids(self) -> None:
        ledger = EvidenceLedger()
        for index, chunk in enumerate(CHUNKS[:3], start=1):
            item = ledger.add(RetrievalHit(chunk=chunk, score=0.5), query="q", tool="search_repo")
            self.assertEqual(item.id, f"E{index}")
        self.assertEqual([item.id for item in ledger.all()], ["E1", "E2", "E3"])

    def test_text_includes_citations(self) -> None:
        ledger = EvidenceLedger()
        ledger.add(RetrievalHit(chunk=CHUNKS[0], score=0.5), query="q", tool="search_repo")
        text = ledger.text()
        self.assertIn("[E1]", text)
        self.assertIn("repopost/retrieval.py:1-10", text)

    def test_markdown_table_lists_sources(self) -> None:
        ledger = EvidenceLedger()
        ledger.add(RetrievalHit(chunk=CHUNKS[0], score=0.5), query="q", tool="search_repo")
        markdown = ledger.to_markdown()
        self.assertIn("| E1 |", markdown)
        self.assertIn("repopost/retrieval.py", markdown)


if __name__ == "__main__":
    unittest.main()
