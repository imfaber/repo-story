"""Tests for the scanner and the structure-aware chunker."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from repopost.corpus import Chunker, RepoScanner
from tests.helpers import make_settings


class CorpusTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "docs").mkdir()
        (self.root / "docs" / "guide.md").write_text(
            "# Guide\n\n"
            "An introduction to the project.\n\n"
            "## Retrieval\n\n"
            "BM25 and dense retrieval are fused with reciprocal rank fusion.\n\n"
            "## Evaluation\n\n"
            "Hit@3 and MRR are measured on labelled queries.\n",
            encoding="utf-8",
        )
        (self.root / "sample.py").write_text(
            '"""Sample module."""\n\n'
            "VALUE = 1\n\n\n"
            "def greet(name: str) -> str:\n"
            '    """Return a greeting."""\n'
            '    return f"Hello, {name}"\n\n\n'
            "class Greeter:\n"
            "    def hello(self) -> str:\n"
            '        return "hello"\n',
            encoding="utf-8",
        )
        (self.root / ".env").write_text("API_KEY=sk-abcdefghijklmnopqrstuvwxyz123456\n")
        self.settings = make_settings(self.root)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_scanner_finds_text_files_and_skips_secrets(self) -> None:
        scanner = RepoScanner(self.root)
        files = scanner.scan()
        paths = {info.path for info in files}
        self.assertIn("docs/guide.md", paths)
        self.assertIn("sample.py", paths)
        self.assertNotIn(".env", paths)

    def test_markdown_is_split_by_heading(self) -> None:
        scanner = RepoScanner(self.root)
        chunker = Chunker(self.settings)
        guide = next(info for info in scanner.scan() if info.path == "docs/guide.md")
        chunks = chunker.chunk_file(guide)
        headings = " ".join(chunk.heading for chunk in chunks)
        self.assertIn("Retrieval", headings)
        self.assertIn("Evaluation", headings)
        self.assertTrue(all(chunk.path == "docs/guide.md" for chunk in chunks))

    def test_python_is_split_by_ast_node(self) -> None:
        scanner = RepoScanner(self.root)
        chunker = Chunker(self.settings)
        sample = next(info for info in scanner.scan() if info.path == "sample.py")
        chunks = chunker.chunk_file(sample)
        headings = {chunk.heading for chunk in chunks}
        self.assertIn("def greet", headings)
        self.assertIn("class Greeter", headings)
        self.assertTrue(all(chunk.start_line >= 1 for chunk in chunks))

    def test_secrets_are_redacted_before_chunking(self) -> None:
        target = self.root / "notes.md"
        target.write_text(
            "# Notes\n\n"
            "The index must never contain a credential. This paragraph exists to "
            "push the section past the minimum chunk size so the chunker keeps it.\n\n"
            "API_KEY=sk-abcdefghijklmnopqrstuvwxyz123456\n\n"
            "A second paragraph keeps the markdown section long enough to be indexed.\n",
            encoding="utf-8",
        )
        scanner = RepoScanner(self.root)
        chunker = Chunker(self.settings)
        info = next(item for item in scanner.scan() if item.path == "notes.md")
        chunks = chunker.chunk_file(info)
        joined = "\n".join(chunk.text for chunk in chunks)
        self.assertNotIn("sk-abcdefghijklmnopqrstuvwxyz123456", joined)
        self.assertIn("[REDACTED]", joined)


if __name__ == "__main__":
    unittest.main()
