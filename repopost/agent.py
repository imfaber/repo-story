"""The RepoStory agent: plan, act, observe, reflect, revise, save.

Three execution modes are supported:

* ``scripted``  - deterministic tools + template draft + rubric reflection.
* ``assisted``  - the same plan, with one optional LLM polish and optional LLM
                  revision.  The critic still owns the facts.
* ``react``     - an open-ended JSON tool-calling loop for capable models.

``auto`` chooses ``assisted`` when an LLM is reachable, otherwise ``scripted``.
"""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .composer import Composer
from .config import Settings
from .corpus import build_corpus, save_index
from .critic import Critic
from .evaluation import RETRIEVAL_CASES, evaluate_retrieval
from .llm import (
    BaseLLM,
    LLMError,
    build_llm,
    clean_llm_post,
    extract_json_object,
    react_system_prompt,
)
from .models import Critique, Draft, RepoOverview, RunResult
from .report import write_json, write_report, write_social_card
from .retrieval import HybridRetriever
from .text import truncate
from .tools import EvidenceLedger, ToolContext, ToolRegistry

logger = logging.getLogger(__name__)

DEFAULT_BRIEF = (
    "Build an AI-agentic system for the AI Academy Engineering Track at Ciklum. "
    "It must cover data preparation, a RAG pipeline, reasoning and self-reflection, "
    "tool calling, evaluation, and a LinkedIn post explaining what it does, how it was built, "
    "and its context as part of AI Academy @ Ciklum."
)

SEARCH_PLAN = (
    "what does RepoStory do and what problem does it solve",
    "repository indexing chunking structure aware context headers",
    "hybrid retrieval BM25 embeddings reciprocal rank fusion",
    "tool registry actions plan act observe reflect",
    "critic rubric self reflection revision",
    "evaluation retrieval hit rate rubric delta",
)


class RepoStoryAgent:
    def __init__(
        self,
        settings: Settings,
        provider: str | None = None,
        retrieval_mode: str | None = None,
        allow_download: bool | None = None,
        mode: str = "auto",
    ):
        self.settings = settings
        self.settings.ensure_dirs()
        self.self_analysis = self._detect_self_analysis(settings.repo_root)
        self.brief = self._load_brief()
        self.chunks, self.scanner, self.overview, self.stats = build_corpus(settings)
        self.retriever = HybridRetriever(
            self.chunks,
            settings,
            mode=retrieval_mode,
            allow_download=allow_download,
        )
        self.overview.chunks_indexed = len(self.chunks)
        self.overview.retrieval_mode = self.retriever.mode
        if self.self_analysis:
            self.retrieval_metrics = evaluate_retrieval(self.retriever, RETRIEVAL_CASES, k=5)
            self.overview.retrieval_hit1 = self.retrieval_metrics["hit@1"]
            self.overview.retrieval_hit3 = self.retrieval_metrics["hit@3"]
            self.overview.retrieval_hit5 = self.retrieval_metrics["hit@5"]
            self.overview.retrieval_mrr = self.retrieval_metrics["mrr"]
            self.overview.retrieval_cases = self.retrieval_metrics["cases"]
        else:
            # The labelled queries describe RepoStory's own files.  Running
            # them against another repository would produce a meaningless
            # number, so the generic path reports post quality only.
            self.retrieval_metrics = {
                "cases": 0,
                "rows": [],
                "hit@1": None,
                "hit@3": None,
                "hit@5": None,
                "mrr": None,
            }
        self.llm, self.llm_notes = build_llm(settings, provider)
        self.composer = Composer(settings, self_analysis=self.self_analysis)
        self.critic = Critic(settings, self_analysis=self.self_analysis)
        self.ledger = EvidenceLedger()
        self.context = ToolContext(
            settings=settings,
            scanner=self.scanner,
            retriever=self.retriever,
            ledger=self.ledger,
            overview=self.overview,
            composer=self.composer,
            critic=self.critic,
            chunks=self.chunks,
            llm=self.llm,
            brief=self.brief,
        )
        self.tools = ToolRegistry(self.context)
        self.overview.tools_available = len(self.tools.names())
        requested_mode = (mode or "auto").lower()
        if requested_mode == "auto":
            requested_mode = "assisted" if self.llm is not None else "scripted"
        self.mode = requested_mode
        save_index(settings, self.chunks, self.stats, self.retriever.info)

    # ------------------------------------------------------------------ run
    def run(
        self,
        angle: str = "technical",
        reflect: bool = True,
        mode: str | None = None,
        out_path: str | Path | None = None,
        report_path: str | Path | None = None,
        persist: bool = True,
        deep: bool = False,
    ) -> RunResult:
        started = time.time()
        started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self._reset_trace()
        mode = (mode or self.mode or "auto").lower()
        if mode == "auto":
            mode = "assisted" if self.llm is not None else "scripted"

        if mode == "react" and self.llm is not None:
            post, drafts, notes = self._run_react(angle, reflect)
            mode_label = "react"
        elif mode == "assisted" and self.llm is not None:
            post, drafts, notes = self._run_scripted(angle, reflect, use_llm=True, deep=deep)
            mode_label = "assisted"
        else:
            post, drafts, notes = self._run_scripted(angle, reflect, use_llm=False, deep=False)
            mode_label = "scripted"

        final_critique = self.critic.evaluate(
            post, self.ledger.all(), self.overview, brief=self.brief
        )
        # If the selected draft was scored before the final ledger update, refresh it.
        if not drafts or drafts[-1].text != post:
            drafts.append(
                Draft(
                    version=len(drafts) + 1,
                    text=post,
                    critique=final_critique,
                    evidence_ids=self._used_evidence_ids(post),
                    strategy="final selection",
                )
            )
        else:
            drafts[-1].critique = final_critique

        output_path = self._resolve_output(out_path or "reports/linkedin_post.md")
        report_file = self._resolve_output(report_path or "reports/run_latest.md")
        card_file = self._resolve_output("reports/social_card.svg")
        json_file = self._resolve_output("reports/run_latest.json")

        result = RunResult(
            repo=str(self.settings.repo_root),
            project_name=self.settings.project_name,
            provider=self._provider_label(),
            retrieval=self.retriever.info,
            post=post,
            drafts=drafts,
            tool_calls=self.tools.calls,
            evidence=self.ledger.all(),
            overview=self.overview,
            output_path=str(output_path),
            report_path=str(report_file),
            started_at=started_at,
            duration_s=time.time() - started,
            mode=mode_label,
            self_analysis=self.self_analysis,
            notes=self.llm_notes + notes + self.retriever.notes,
        )

        if persist:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(post.rstrip() + "\n", encoding="utf-8")
            write_report(result, report_file)
            write_json(result, json_file)
            try:
                write_social_card(result, card_file)
            except Exception as exc:  # a card failure must not fail the run
                logger.warning("Could not write social card: %s", exc)
        return result

    # ------------------------------------------------------------- scripted
    def _run_scripted(
        self, angle: str, reflect: bool, use_llm: bool, deep: bool
    ) -> tuple[str, list[Draft], list[str]]:
        notes: list[str] = []
        self.tools.call("repo_overview")
        for query in self._search_plan():
            self.tools.call("search_repo", {"query": query, "k": 5})
        if self.self_analysis:
            self.tools.call(
                "knowledge_lookup",
                {"query": "AI Academy Ciklum capstone final project context", "k": 5},
            )
            self.tools.call(
                "knowledge_lookup",
                {
                    "query": "Module 4 RAG chatbot predecessor lecture slides chunks BGE ChromaDB",
                    "k": 5,
                },
            )
        self.tools.call("git_history")

        draft_result = self.tools.call(
            "draft_post", {"angle": angle, "include_context": False}
        )
        if not draft_result.ok:
            raise RuntimeError(f"Drafting failed: {draft_result.summary}")
        draft_text = str(draft_result.data["text"])
        critique = self.critic.evaluate(draft_text, self.ledger.all(), self.overview, brief=self.brief)
        drafts: list[Draft] = [
            Draft(
                version=1,
                text=draft_text,
                critique=critique,
                evidence_ids=draft_result.evidence_ids,
                strategy="grounded template v1",
            )
        ]
        current_text = draft_text
        current_critique = critique

        if use_llm and self.llm is not None:
            polished = self.tools.call("polish_post", {"text": current_text, "angle": angle})
            if polished.ok:
                candidate = self.composer.finalize(str(polished.data["text"]), angle)
                candidate_critique = self.critic.evaluate(
                    candidate, self.ledger.all(), self.overview, brief=self.brief
                )
                drafts.append(
                    Draft(
                        version=len(drafts) + 1,
                        text=candidate,
                        critique=candidate_critique,
                        evidence_ids=self._used_evidence_ids(candidate),
                        strategy=f"LLM polish ({self._provider_label()})",
                    )
                )
                if candidate_critique.total >= current_critique.total:
                    current_text, current_critique = candidate, candidate_critique
                else:
                    notes.append(
                        "The LLM polish scored lower than the grounded draft; the grounded draft was kept."
                    )
            else:
                notes.append(f"LLM polish skipped: {polished.summary}")

        if reflect:
            rounds = max(1, self.settings.reflection_rounds)
            for round_number in range(rounds):
                # A score above the threshold is not enough: any remaining
                # issue is still worth a deterministic pass, because the
                # revision engine can fix it without risking the grounded facts.
                if current_critique.passed(self.settings.pass_score) and not current_critique.issues:
                    break
                revised = self.tools.call(
                    "revise_post", {"text": current_text, "angle": angle}
                )
                if not revised.ok:
                    notes.append(f"Revision round {round_number + 1} failed: {revised.summary}")
                    break
                candidate = str(revised.data["text"])
                candidate_critique = self.critic.evaluate(
                    candidate, self.ledger.all(), self.overview, brief=self.brief
                )
                drafts.append(
                    Draft(
                        version=len(drafts) + 1,
                        text=candidate,
                        critique=candidate_critique,
                        evidence_ids=self._used_evidence_ids(candidate),
                        strategy=f"deterministic revision round {round_number + 1}",
                    )
                )
                if candidate_critique.total >= current_critique.total:
                    current_text, current_critique = candidate, candidate_critique
                if current_critique.passed(self.settings.pass_score) and not current_critique.issues:
                    break

            if deep and use_llm and self.llm is not None and not current_critique.passed(self.settings.pass_score):
                revised = self.tools.call(
                    "llm_revise_post",
                    {
                        "text": current_text,
                        "critique": current_critique.to_dict(),
                        "angle": angle,
                    },
                )
                if revised.ok:
                    candidate = self.composer.finalize(str(revised.data["text"]), angle)
                    candidate_critique = self.critic.evaluate(
                        candidate, self.ledger.all(), self.overview, brief=self.brief
                    )
                    drafts.append(
                        Draft(
                            version=len(drafts) + 1,
                            text=candidate,
                            critique=candidate_critique,
                            evidence_ids=self._used_evidence_ids(candidate),
                            strategy="LLM revision (deep)",
                        )
                    )
                    if candidate_critique.total >= current_critique.total:
                        current_text, current_critique = candidate, candidate_critique

        # Choose the best-scoring draft, preferring the later one on ties.
        best = max(drafts, key=lambda item: (item.critique.total, item.version))
        return best.text, drafts, notes

    # ---------------------------------------------------------------- react
    def _run_react(self, angle: str, reflect: bool) -> tuple[str, list[Draft], list[str]]:
        assert self.llm is not None
        notes: list[str] = ["ReAct mode: the LLM chose the tool sequence."]
        system = react_system_prompt(
            self.tools.schemas_text(),
            self.brief,
            max_steps=10,
            self_analysis=self.self_analysis,
        )
        conversation = (
            "Begin. Inspect the repository, gather evidence, draft the post, score it, "
            "revise if needed, and finish with the final text."
        )
        post = ""
        invalid = 0
        for step in range(10):
            try:
                response = self.llm.complete(system, conversation, temperature=0.2, max_tokens=700)
            except LLMError as exc:
                notes.append(f"ReAct stopped: {exc}")
                break
            parsed = extract_json_object(response.text)
            if parsed is None:
                invalid += 1
                conversation += (
                    f"\n\nASSISTANT:\n{response.text}\n\n"
                    "SYSTEM: That was not valid JSON. Return exactly one JSON object."
                )
                if invalid >= 3:
                    notes.append("ReAct stopped after three invalid JSON responses.")
                    break
                continue
            thought = str(parsed.get("thought") or "")
            action = str(parsed.get("action") or "")
            args = parsed.get("args") or {}
            if not isinstance(args, dict):
                args = {}
            if action == "finish":
                post = clean_llm_post(str(args.get("post") or ""))
                if post:
                    notes.append(f"Finished at step {step + 1}: {truncate(thought, 160)}")
                    break
                conversation += "\n\nSYSTEM: finish requires a non-empty 'post' argument."
                continue
            if action not in self.tools.names():
                conversation += (
                    f"\n\nASSISTANT:\n{response.text}\n\n"
                    f"SYSTEM: Unknown action '{action}'. Available: {', '.join(self.tools.names())}."
                )
                continue
            result = self.tools.call(action, args)
            observation = json.dumps(result.data, ensure_ascii=False)
            conversation += (
                f"\n\nASSISTANT:\n{response.text}\n\n"
                f"TOOL {action} RESULT:\n{truncate(observation, 1800)}"
            )

        if not post:
            notes.append("ReAct produced no post; falling back to the scripted plan.")
            return self._run_scripted(angle, reflect, use_llm=True, deep=False)

        critique = self.critic.evaluate(post, self.ledger.all(), self.overview, brief=self.brief)
        drafts = [
            Draft(
                version=1,
                text=post,
                critique=critique,
                evidence_ids=self._used_evidence_ids(post),
                strategy="ReAct finish",
            )
        ]
        current_text, current_critique = post, critique
        if reflect:
            for round_number in range(max(1, self.settings.reflection_rounds)):
                if current_critique.passed(self.settings.pass_score) and not current_critique.issues:
                    break
                revised = self.tools.call(
                    "revise_post", {"text": current_text, "angle": angle}
                )
                if not revised.ok:
                    break
                candidate = str(revised.data["text"])
                candidate_critique = self.critic.evaluate(
                    candidate, self.ledger.all(), self.overview, brief=self.brief
                )
                drafts.append(
                    Draft(
                        version=len(drafts) + 1,
                        text=candidate,
                        critique=candidate_critique,
                        evidence_ids=self._used_evidence_ids(candidate),
                        strategy=f"deterministic revision round {round_number + 1}",
                    )
                )
                if candidate_critique.total >= current_critique.total:
                    current_text, current_critique = candidate, candidate_critique
        best = max(drafts, key=lambda item: (item.critique.total, item.version))
        return best.text, drafts, notes

    # --------------------------------------------------------------- helpers
    def _reset_trace(self) -> None:
        self.ledger = EvidenceLedger()
        self.context.ledger = self.ledger
        self.tools = ToolRegistry(self.context)
        self.overview.tools_available = len(self.tools.names())
        self.overview.chunks_indexed = len(self.chunks)
        self.overview.retrieval_mode = self.retriever.mode

    def _critique(self, text: str) -> Critique:
        return self.critic.evaluate(text, self.ledger.all(), self.overview, brief=self.brief)

    def _used_evidence_ids(self, text: str) -> list[str]:
        lower = text.lower()
        ids: list[str] = []
        for item in self.ledger.all():
            excerpt = item.excerpt.lower()
            if any(token in lower and token in excerpt for token in self._keywords()):
                ids.append(item.id)
        return ids or [item.id for item in self.ledger.all()[:4]]

    def _keywords(self) -> tuple[str, ...]:
        if self.self_analysis:
            return (
                "ai academy", "ciklum", "capstone", "module 4", "rag chatbot",
                "retrieval", "bm25", "embedding", "bge", "tool", "rubric",
                "critic", "chunk", "reflection", "evaluation", "chromadb",
            )
        name = self.settings.project_name.lower()
        terms = [name] if name else []
        terms.extend(language.lower() for language in self.overview.by_language)
        terms.extend(dependency.lower() for dependency in self.overview.dependencies)
        terms.extend(("project", "code", "test", "file", "entry", "readme"))
        return tuple(dict.fromkeys(term for term in terms if term))

    def _provider_label(self) -> str:
        if self.llm is None:
            return "deterministic (no LLM)"
        return f"{self.llm.name}/{self.llm.model}"

    def _resolve_output(self, path: str | Path) -> Path:
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = self.settings.repo_root / candidate
        return candidate.resolve()

    @staticmethod
    def _detect_self_analysis(root: Path) -> bool:
        """True only for the RepoStory checkout itself."""

        return (root / "repopost" / "agent.py").exists() and (
            root / "repopost" / "composer.py"
        ).exists()

    def _search_plan(self) -> tuple[str, ...]:
        if self.self_analysis:
            return SEARCH_PLAN
        name = self.settings.project_name
        return (
            f"what does {name} do and what problem does it solve",
            "project overview readme architecture",
            "main entry point core logic",
            "dependencies libraries technologies",
            "tests and how to run the project",
            f"{name} features usage",
        )

    def _load_brief(self) -> str:
        if self.self_analysis:
            path = self.settings.repo_root / "AI-Agentic-System-Final-Assignment.md"
            if path.exists():
                try:
                    text = path.read_text(encoding="utf-8", errors="ignore").strip()
                    if text:
                        return text
                except OSError:
                    pass
            return DEFAULT_BRIEF

        for filename in ("README.md", "README.rst", "README.txt"):
            path = self.settings.repo_root / filename
            if not path.exists():
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore").strip()
            except OSError:
                continue
            if text:
                return truncate(text, 6000)
        return (
            f"Write a professional LinkedIn post about {self.settings.project_name}: "
            "what it does, how it is built, and why it matters."
        )

    def summary(self) -> str:
        return (
            f"{self.settings.project_name}: {len(self.chunks)} chunks, "
            f"retrieval={self.retriever.mode}, llm={self._provider_label()}, "
            f"tools={len(self.tools.names())}"
        )
