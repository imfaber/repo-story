"""Tests for the grounded draft and the targeted revision engine."""

from __future__ import annotations

import unittest

from repopost.composer import Composer
from repopost.critic import Critic
from tests.helpers import context_evidence, make_overview, make_settings


class ComposerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = make_settings()
        self.composer = Composer(self.settings)
        self.critic = Critic(self.settings)
        self.evidence = context_evidence()
        self.overview = make_overview()

    def test_first_draft_is_grounded_but_incomplete(self) -> None:
        text, used = self.composer.compose(
            self.overview, self.evidence, angle="technical", include_context=False
        )
        self.assertIn("RepoStory", text)
        self.assertIn("BM25", text)
        self.assertTrue(used)
        critique = self.critic.evaluate(text, self.evidence, self.overview)
        codes = {issue.code for issue in critique.issues}
        self.assertIn("missing_ai_academy", codes)
        self.assertNotIn("AI Academy", text)

    def test_revision_adds_context_and_improves_the_score(self) -> None:
        draft, _ = self.composer.compose(
            self.overview, self.evidence, angle="technical", include_context=False
        )
        before = self.critic.evaluate(draft, self.evidence, self.overview)
        revised, _ = self.composer.revise(
            draft, before, self.overview, self.evidence, angle="technical"
        )
        after = self.critic.evaluate(revised, self.evidence, self.overview)

        self.assertGreater(after.total, before.total)
        self.assertIn("AI Academy", revised)
        self.assertIn("Ciklum", revised)
        self.assertIn("#AIAcademy", revised)
        self.assertNotIn("missing_cta", {issue.code for issue in after.issues})

    def test_hashtags_follow_the_call_to_action(self) -> None:
        draft, _ = self.composer.compose(
            self.overview, self.evidence, angle="technical", include_context=False
        )
        before = self.critic.evaluate(draft, self.evidence, self.overview)
        revised, _ = self.composer.revise(
            draft, before, self.overview, self.evidence, angle="technical"
        )
        paragraphs = [p for p in revised.split("\n\n") if p.strip()]
        self.assertTrue(paragraphs[-1].lstrip().startswith("#"))
        self.assertNotIn("compare notes", paragraphs[-1].lower())

    def test_length_stays_within_the_configured_range(self) -> None:
        draft, _ = self.composer.compose(
            self.overview, self.evidence, angle="learning", include_context=True
        )
        self.assertLessEqual(len(draft), self.settings.target_max_chars + 120)

    def test_finalize_restores_hook_cta_and_hashtags(self) -> None:
        raw = (
            "RepoStory scans a codebase and drafts a LinkedIn post. "
            "It scores the draft against a 100-point rubric. "
            "This is the final capstone of the AI Academy Engineering Track at Ciklum."
        )
        final = self.composer.finalize(raw, angle="technical")
        paragraphs = [p for p in final.split("\n\n") if p.strip()]
        self.assertIn("Most portfolio projects", paragraphs[0])
        self.assertTrue(paragraphs[-1].lstrip().startswith("#"))
        self.assertIn("compare notes", paragraphs[-2].lower())
        self.assertLessEqual(len(final), self.settings.target_max_chars)


if __name__ == "__main__":
    unittest.main()
