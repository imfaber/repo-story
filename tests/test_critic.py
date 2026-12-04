"""Tests for the deterministic rubric."""

from __future__ import annotations

import unittest

from repopost.critic import Critic
from tests.helpers import context_evidence, make_overview, make_settings


class CriticTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = make_settings()
        self.critic = Critic(self.settings)
        self.evidence = context_evidence()
        self.overview = make_overview()

    def codes(self, text: str) -> set[str]:
        critique = self.critic.evaluate(
            text, self.evidence, self.overview, brief="AI Academy capstone"
        )
        return {issue.code for issue in critique.issues}

    def test_unsupported_number_is_flagged(self) -> None:
        text = (
            "RepoStory scans a codebase and drafts a post. "
            "It indexed 999 files and 4,321 chunks in one afternoon."
        )
        codes = self.codes(text)
        self.assertIn("unsupported_claim", codes)

    def test_missing_programme_context_is_flagged(self) -> None:
        text = (
            "RepoStory scans a codebase, retrieves evidence with BM25, drafts a post, "
            "scores it against a 100-point rubric and revises it. "
            "The tool registry exposes 11 tools. The evaluation measures retrieval."
        )
        codes = self.codes(text)
        self.assertIn("missing_ai_academy", codes)
        self.assertIn("missing_ciklum", codes)

    def test_missing_hashtags_and_cta_are_flagged(self) -> None:
        text = (
            "This is the final capstone of the AI Academy Engineering Track at Ciklum. "
            "RepoStory retrieves evidence with BM25 and drafts a post. "
            "It scores the draft against a 100-point rubric and revises it."
        )
        codes = self.codes(text)
        self.assertIn("missing_hashtags", codes)
        self.assertIn("missing_cta", codes)

    def test_grounded_post_scores_higher_than_a_bare_draft(self) -> None:
        bare = (
            "RepoStory scans a codebase, retrieves evidence with BM25 and drafts a post. "
            "It scores the draft against a 100-point rubric."
        )
        complete = (
            "Most projects describe what they built. This one can explain itself.\n\n"
            "RepoStory is the final capstone of the AI Academy Engineering Track at Ciklum. "
            "It scans a codebase, retrieves evidence with BM25, drafts a LinkedIn post, "
            "scores it against a 100-point rubric and revises it until the claims are grounded. "
            "The tool registry exposes 11 tools.\n\n"
            "It builds on the Module 4 RAG chatbot, which turned 78 lecture pages into "
            "88 chunks with BGE embeddings, ChromaDB and hybrid retrieval.\n\n"
            "The evaluation separates retrieval quality from post quality. "
            "Human review comes before publishing.\n\n"
            "If you are building agentic systems, start with the evaluation. "
            "I would be glad to compare notes.\n\n"
            "#AIAcademy #Ciklum #AgenticAI #RAG"
        )
        bare_score = self.critic.evaluate(bare, self.evidence, self.overview).total
        complete_score = self.critic.evaluate(complete, self.evidence, self.overview).total
        self.assertGreater(complete_score, bare_score)
        self.assertGreaterEqual(complete_score, 82)

    def test_hype_language_is_penalised(self) -> None:
        text = (
            "This revolutionary, world-class agent is a guaranteed game-changer. "
            "It is the best-in-class system ever built."
        )
        self.assertIn("hype_language", self.codes(text))

    def test_invented_url_is_flagged(self) -> None:
        text = (
            "RepoStory is the final capstone of the AI Academy Engineering Track at Ciklum. "
            "The source is at https://github.com/RepoStory/RepoStory and the agent exposes 11 tools."
        )
        critique = self.critic.evaluate(text, self.evidence, self.overview)
        self.assertIn("unsupported_claim", {issue.code for issue in critique.issues})
        self.assertIn("https://github.com/RepoStory/RepoStory", critique.unsupported_claims)


if __name__ == "__main__":
    unittest.main()
