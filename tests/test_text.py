"""Tests for tokenisation, redaction and small text helpers."""

from __future__ import annotations

import unittest

from repopost.text import (
    is_probably_binary,
    redact_secrets,
    secret_findings,
    split_sentences,
    tokenize,
    truncate,
)


class TokenizeTests(unittest.TestCase):
    def test_retrieval_and_retriever_share_a_stem(self) -> None:
        self.assertEqual(tokenize("retrieval"), tokenize("retriever"))

    def test_plural_chunks_match_singular(self) -> None:
        self.assertIn("chunk", tokenize("chunks"))
        self.assertIn("chunk", tokenize("chunking"))

    def test_stopwords_are_removed(self) -> None:
        tokens = tokenize("how does the agent work")
        self.assertNotIn("the", tokens)
        self.assertNotIn("does", tokens)
        self.assertIn("agent", tokens)

    def test_expansion_adds_related_terms(self) -> None:
        tokens = tokenize("retrieval", expand=True)
        self.assertIn("bm25", tokens)
        self.assertIn("embedding", tokens)

    def test_camel_case_is_split(self) -> None:
        tokens = tokenize("RepoStory")
        self.assertIn("repo", tokens)
        self.assertIn("story", tokens)


class RedactionTests(unittest.TestCase):
    def test_openai_key_is_redacted(self) -> None:
        text = "OPENAI_API_KEY=sk-abcdefghijklmnopqrstuvwxyz123456"
        redacted = redact_secrets(text)
        self.assertNotIn("sk-abcdefghijklmnopqrstuvwxyz123456", redacted)
        self.assertIn("[REDACTED]", redacted)
        self.assertIn("openai_key", secret_findings(text))

    def test_github_token_is_redacted(self) -> None:
        text = "token=ghp_abcdefghijklmnopqrstuvwxyz0123456789"
        self.assertNotIn("ghp_abcdefghijklmnopqrstuvwxyz0123456789", redact_secrets(text))

    def test_plain_text_is_unchanged(self) -> None:
        text = "The agent indexes 88 chunks."
        self.assertEqual(redact_secrets(text), text)
        self.assertEqual(secret_findings(text), [])


class MiscTests(unittest.TestCase):
    def test_binary_detection(self) -> None:
        self.assertTrue(is_probably_binary(b"\x00\x01\x02"))
        self.assertFalse(is_probably_binary(b"hello world\n"))

    def test_truncate_respects_limit(self) -> None:
        self.assertLessEqual(len(truncate("x" * 500, 40)), 40)

    def test_split_sentences(self) -> None:
        sentences = split_sentences("First sentence. Second sentence! Third?")
        self.assertEqual(len(sentences), 3)


if __name__ == "__main__":
    unittest.main()
