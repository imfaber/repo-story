"""End-to-end test: the agent analyses this repository and ships a grounded post."""

from __future__ import annotations

import unittest

from repopost.agent import RepoStoryAgent
from repopost.report import render_report
from repopost.social_card import render_social_card
from tests.helpers import REPO_ROOT, make_settings


class AgentIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        settings = make_settings(REPO_ROOT)
        cls.agent = RepoStoryAgent(
            settings,
            provider="none",
            retrieval_mode="bm25",
            mode="scripted",
        )
        cls.result = cls.agent.run(angle="technical", reflect=True, persist=False)

    def test_reflection_improves_the_score(self) -> None:
        first = self.result.drafts[0].critique.total
        final = self.result.drafts[-1].critique.total
        self.assertGreaterEqual(final, first)
        self.assertGreaterEqual(final, self.agent.settings.pass_score)

    def test_post_contains_the_required_context(self) -> None:
        post = self.result.post
        self.assertIn("AI Academy", post)
        self.assertIn("Ciklum", post)
        self.assertIn("RepoStory", post)
        self.assertIn("#AIAcademy", post)

    def test_every_evidence_id_is_unique(self) -> None:
        ids = [item.id for item in self.result.evidence]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(ids)
        self.assertTrue(all(item.startswith("E") for item in ids))

    def test_tool_trace_is_recorded(self) -> None:
        self.assertGreaterEqual(len(self.result.tool_calls), 5)
        steps = [call.step for call in self.result.tool_calls]
        self.assertEqual(steps, sorted(steps))
        self.assertTrue(all(call.latency_ms >= 0 for call in self.result.tool_calls))

    def test_report_contains_the_audit_sections(self) -> None:
        report = render_report(self.result)
        self.assertIn("## Tool trace", report)
        self.assertIn("## Evidence ledger", report)
        self.assertIn("## Scorecard", report)
        self.assertIn("## Reflection trail", report)

    def test_social_card_is_valid_svg(self) -> None:
        card = render_social_card(self.result)
        self.assertTrue(card.lstrip().startswith("<svg"))
        self.assertIn("</svg>", card)


if __name__ == "__main__":
    unittest.main()
