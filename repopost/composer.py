"""Grounded post composition and targeted revision.

The composer is deterministic on purpose.  It gives the agent a reliable,
factual first draft that can be inspected line by line; an optional LLM can then
polish the voice without being trusted with the facts.  The revision engine
turns the critic's issue codes into concrete edits.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .config import Settings
from .models import Critique, Evidence, RepoOverview
from .text import normalize_ws, split_sentences

HASHTAGS = ["#AIAcademy", "#Ciklum", "#AgenticAI", "#RAG", "#GenerativeAI"]

GENERIC_HOOKS = {
    "technical": (
        "Most repositories describe their files. Fewer explain the problem they solve. "
        "This post looks at what {name} does and how it is built."
    ),
    "learning": "I read {name} as a system rather than a list of files. Here is what stood out.",
    "launch": (
        "I want to introduce {name}: what it does, how it is built, and what I learned along the way."
    ),
}

GENERIC_CTAS = {
    "technical": "If you are working on something similar, I would be glad to compare notes.",
    "learning": "If you have read this codebase differently, I would be glad to compare notes.",
    "launch": "The repository is public; feedback and questions are welcome.",
}

GENERIC_HASHTAGS = ["#OpenSource", "#SoftwareEngineering", "#BuildInPublic"]

HYPE_REPLACEMENTS = {
    "production-ready": "designed for real use",
    "revolutionary": "useful",
    "world-class": "careful",
    "best-in-class": "strong",
    "game-changer": "meaningful step",
    "game changing": "meaningful",
    "guaranteed": "designed to",
    "state-of-the-art": "current",
    "cutting-edge": "modern",
    "unprecedented": "unusual",
    "flawless": "careful",
    "perfect": "solid",
    "magic": "automation",
    "supercharge": "improve",
    "powerful": "capable",
}

HOOKS = {
    "technical": "Most portfolio projects describe what they built. This one can explain itself.",
    "learning": "I wanted my final project to do more than demo a happy path. I wanted it to show its work.",
    "launch": "I gave my capstone one job: read its own repository and write the post you are reading.",
}

CTAS = {
    "technical": "If you are building agentic systems, start with the evaluation, then earn the prose. I would be glad to compare notes.",
    "learning": "If you are working through a similar build, I would be glad to compare notes on what made the difference.",
    "launch": "If you want to see the trace behind this post, the repository is public. Feedback is welcome.",
}


class Composer:
    def __init__(self, settings: Settings, self_analysis: bool = True):
        self.settings = settings
        self.self_analysis = self_analysis
        self._active_hashtags = HASHTAGS if self_analysis else list(GENERIC_HASHTAGS)

    # ---------------------------------------------------------------- compose
    def compose(
        self,
        overview: RepoOverview,
        evidence: list[Evidence],
        angle: str = "technical",
        include_context: bool = False,
    ) -> tuple[str, list[str]]:
        angle = angle if angle in HOOKS else "technical"
        if not self.self_analysis:
            return self._compose_generic(overview, evidence, angle, include_context)

        facts = self._facts(overview)
        context = self._context_facts(evidence)
        used: list[str] = []

        paragraphs: list[str] = [HOOKS[angle]]
        paragraphs.append(self._what_paragraph(facts))
        paragraphs.append(self._how_paragraph(facts, context))
        paragraphs.append(self._proof_paragraph(facts))

        if include_context:
            context_paragraph, context_ids = self._context_paragraph(context)
            if context_paragraph:
                paragraphs.append(context_paragraph)
                used.extend(context_ids)

        paragraphs.append(self._lesson_paragraph())

        if include_context:
            paragraphs = self._finalize_format(paragraphs, angle)

        used.extend(self._supporting_evidence(evidence, context))
        text = self._join(paragraphs)
        return text, sorted(set(used), key=lambda value: int(value[1:]) if value[1:].isdigit() else 0)

    # ---------------------------------------------------------------- revise
    def revise(
        self,
        text: str,
        critique: Critique,
        overview: RepoOverview,
        evidence: list[Evidence],
        angle: str = "technical",
    ) -> tuple[str, list[str]]:
        angle = angle if angle in HOOKS else "technical"
        if not self.self_analysis:
            return self._revise_generic(text, critique, overview, evidence, angle)

        facts = self._facts(overview)
        context = self._context_facts(evidence)
        used: list[str] = []
        issues = {issue.code for issue in critique.issues}
        paragraphs = self._paragraphs(text)

        # 1. Remove unsupported claims before adding anything new.
        if "unsupported_claim" in issues and critique.unsupported_claims:
            paragraphs = self._remove_claims(paragraphs, critique.unsupported_claims)

        # 2. Replace hype with measured language.
        if "hype_language" in issues or "professionalism" in issues:
            paragraphs = [self._dehype(paragraph) for paragraph in paragraphs]

        # 3. Fix the hook if needed.
        if "weak_hook" in issues or not paragraphs:
            hook = HOOKS[angle]
            if paragraphs:
                paragraphs[0] = hook
            else:
                paragraphs = [hook]

        # 4. Add the missing context paragraph from the evidence ledger.
        if any(code in issues for code in ("missing_ai_academy", "missing_ciklum", "missing_capstone", "missing_why")):
            context_paragraph, context_ids = self._context_paragraph(context)
            if context_paragraph and not self._has_context(paragraphs):
                insert_at = min(2, len(paragraphs))
                paragraphs.insert(insert_at, context_paragraph)
                used.extend(context_ids)
        joined = " ".join(paragraphs).lower()
        if "missing_capstone" in issues and "capstone" not in joined:
            paragraphs.insert(
                min(2, len(paragraphs)),
                "This is the final capstone of the AI Academy Engineering Track at Ciklum.",
            )
            joined = " ".join(paragraphs).lower()
        if "missing_ciklum" in issues and "ciklum" not in joined:
            paragraphs.insert(
                min(2, len(paragraphs)),
                "It was built as part of the AI Academy Engineering Track at Ciklum.",
            )

        # 5. Add the what/how/proof sections if the draft is incomplete.
        if "missing_what" in issues and not any("repo" in p.lower() and "post" in p.lower() for p in paragraphs):
            paragraphs.insert(1, self._what_paragraph(facts))
        if "missing_how" in issues and not any("retriev" in p.lower() or "tool" in p.lower() for p in paragraphs):
            paragraphs.insert(2, self._how_paragraph(facts, context))
        if ("missing_proof" in issues or "no_verifiable_claims" in issues) and not re.search(r"\b\d+\b", text):
            paragraphs.append(self._proof_paragraph(facts))

        # 6. Structure and readability fixes.
        if "markdown_heading" in issues:
            paragraphs = [re.sub(r"(?m)^#{1,6}\s*", "", paragraph) for paragraph in paragraphs]
        if "all_caps" in issues:
            paragraphs = [self._soften_caps(paragraph) for paragraph in paragraphs]
        if "sentence_length" in issues:
            paragraphs = [self._shorten_sentences(paragraph) for paragraph in paragraphs]
        if "paragraph_structure" in issues and len(paragraphs) < 3:
            paragraphs = self._split_into_paragraphs(paragraphs)

        # 7. Format: CTA before hashtags, then length.
        paragraphs = self._finalize_format(paragraphs, angle)
        text = self._join(paragraphs)
        if len(text) < self.settings.target_min_chars:
            if "The main lesson" not in text:
                insert_at = max(1, len(paragraphs) - 2)
                paragraphs.insert(insert_at, self._lesson_paragraph())
            paragraphs = self._finalize_format(paragraphs, angle)
            text = self._join(paragraphs)
        if len(text) > self.settings.target_max_chars:
            paragraphs = self._trim(paragraphs)
            paragraphs = self._finalize_format(paragraphs, angle)
            text = self._join(paragraphs)

        used.extend(self._supporting_evidence(evidence, context))
        return text, sorted(set(used), key=lambda value: int(value[1:]) if value[1:].isdigit() else 0)

    def finalize(self, text: str, angle: str = "technical") -> str:
        """Apply deterministic format rules to an LLM-written draft.

        The model is allowed to change the voice, not the structure of the
        deliverable: the hook, the call to action, the hashtags and the length
        target are enforced here, after generation.
        """

        angle = angle if angle in HOOKS else "technical"
        hooks = self._hooks()
        paragraphs = self._paragraphs(text)
        if not paragraphs:
            paragraphs = [hooks[angle]]
        paragraphs = [re.sub(r"(?m)^#{1,6}\s*", "", paragraph) for paragraph in paragraphs]

        first = paragraphs[0].lower()
        known_hooks = [hook.lower() for hook in hooks.values()]
        if not any(hook in first for hook in known_hooks) and "?" not in first:
            paragraphs.insert(0, hooks[angle])

        paragraphs = self._finalize_format(paragraphs, angle)
        if len(self._join(paragraphs)) > self.settings.target_max_chars:
            paragraphs = self._trim(paragraphs)
            paragraphs = self._finalize_format(paragraphs, angle)
        return self._join(paragraphs)

    # ------------------------------------------------------------- paragraphs
    def _facts(self, overview: RepoOverview) -> dict[str, Any]:
        python_files = overview.by_language.get("Python", 0)
        loc = overview.code_loc or overview.loc
        languages = sorted(
            overview.by_language.items(), key=lambda item: item[1], reverse=True
        )
        primary_language = languages[0][0] if languages else ""
        return {
            "files": overview.files,
            "chunks": overview.chunks_indexed,
            "python_files": python_files,
            "loc": loc,
            "tools": overview.tools_available,
            "tests": overview.by_kind.get("test", 0),
            "commits": overview.git.get("commit_count", 0),
            "retrieval": overview.retrieval_mode or "hybrid",
            "dependencies": overview.dependencies,
            "hit1": overview.retrieval_hit1,
            "hit3": overview.retrieval_hit3,
            "cases": overview.retrieval_cases,
            "languages": [name for name, _ in languages],
            "primary_language": primary_language,
            "language_label": primary_language or "software",
            "top_dirs": [
                item.get("name", "")
                for item in overview.top_dirs
                if item.get("name") and item.get("name") != "(root)"
            ],
            "entrypoints": list(overview.entrypoints),
        }

    def _context_facts(self, evidence: list[Evidence]) -> dict[str, Any]:
        text = "\n".join(item.excerpt for item in evidence)
        lower = text.lower()
        slides = _first_number_near(text, ("slide", "page", "deck"))
        chunks = _first_number_near(text, ("chunk",))
        return {
            "has_academy": "ai academy" in lower,
            "has_ciklum": "ciklum" in lower,
            "has_module4": "module 4" in lower,
            "has_predecessor": "rag chatbot" in lower or "predecessor" in lower,
            "has_bge": "bge" in lower,
            "has_chroma": "chromadb" in lower or "chroma" in lower,
            "has_hybrid": "hybrid" in lower,
            "slides": slides,
            "chunks": chunks,
            "evidence_ids": [
                item.id
                for item in evidence
                if any(
                    term in item.excerpt.lower()
                    for term in ("ai academy", "ciklum", "module 4", "rag chatbot", "predecessor")
                )
            ],
        }

    def _what_paragraph(self, facts: dict[str, Any]) -> str:
        return (
            f"{self.settings.project_name} is a self-reflective repository analyst. "
            "It scans a codebase, retrieves the evidence that matters, drafts a LinkedIn post, "
            "scores that draft against a rubric, and rewrites it until the claims are grounded. "
            "The post you are reading was produced by the same loop it describes."
        )

    def _how_paragraph(self, facts: dict[str, Any], context: dict[str, Any]) -> str:
        retrieval = "hybrid BM25 + embedding retrieval" if context.get("has_bge") else "hybrid retrieval"
        return (
            "Under the hood, the pipeline has four stages. "
            "A structure-aware index splits Markdown by heading and Python by AST node, "
            "then stores the path, line range and heading with every chunk. "
            f"A {retrieval} layer fuses keyword and vector candidates with reciprocal rank fusion. "
            "A tool registry gives the agent repository stats, file inspection, code search, "
            "context lookup, drafting, scoring and saving. "
            "The loop is plan, act, observe, reflect."
        )

    def _proof_paragraph(self, facts: dict[str, Any]) -> str:
        parts = [
            f"On this repository, the index covers {facts['files']} files",
        ]
        if facts["chunks"]:
            parts.append(f"and {facts['chunks']} chunks")
        if facts["python_files"]:
            parts.append(f"across {facts['python_files']} Python files")
        if facts["loc"]:
            parts.append(f"({facts['loc']:,} lines of code and tests)")
        text = " ".join(parts) + ". "
        if facts["tools"]:
            text += f"The agent exposes {facts['tools']} tools and a 100-point rubric. "
        else:
            text += "The agent uses a 100-point rubric. "
        text += (
            "The evaluation measures retrieval hit@3 and the rubric delta between the first draft "
            "and the final post"
        )
        if facts.get("hit3") is not None and facts.get("cases"):
            if facts.get("hit1") is not None:
                text += (
                    f"; on {facts['cases']} labelled queries, hit@1 is "
                    f"{facts['hit1']:.0%} and hit@3 is {facts['hit3']:.0%}"
                )
            else:
                text += f"; on {facts['cases']} labelled queries, hit@3 is {facts['hit3']:.0%}"
        text += ", so \"it looks good\" is not the success criterion."
        return text

    def _lesson_paragraph(self) -> str:
        return (
            "The main lesson: fluent prose is cheap; traceable prose is the hard part. "
            "A rubric makes self-review concrete, and retrieval evaluation separates a bad answer "
            "from bad evidence. The agent still needs a human before anything is published, "
            "but the reasoning is inspectable."
        )

    def _context_paragraph(self, context: dict[str, Any]) -> tuple[str, list[str]]:
        if not context.get("has_academy") and not context.get("has_ciklum"):
            return "", []
        sentences = [
            "This is the final capstone of the AI Academy Engineering Track at Ciklum."
        ]
        if context.get("has_predecessor"):
            predecessor = "It builds on my Module 4 RAG chatbot"
            if context.get("slides") and context.get("chunks"):
                predecessor += (
                    f", which turned {context['slides']} lecture pages into "
                    f"{context['chunks']} chunks"
                )
            elif context.get("slides"):
                predecessor += f", which indexed {context['slides']} lecture pages"
            elif context.get("chunks"):
                predecessor += f", which built {context['chunks']} chunks"
            tech: list[str] = []
            if context.get("has_bge"):
                tech.append("BGE embeddings")
            if context.get("has_chroma"):
                tech.append("ChromaDB")
            if context.get("has_hybrid"):
                tech.append("hybrid retrieval")
            if tech:
                predecessor += " with " + _join_list(tech)
            predecessor += "."
            sentences.append(predecessor)
        sentences.append(
            "The capstone adds the missing layer: tool calling, self-critique and a measurable revision loop."
        )
        return " ".join(sentences), context.get("evidence_ids", [])

    # ------------------------------------------------------------ generic mode
    def _compose_generic(
        self,
        overview: RepoOverview,
        evidence: list[Evidence],
        angle: str,
        include_context: bool,
    ) -> tuple[str, list[str]]:
        facts = self._facts(overview)
        summary = self._readme_summary(evidence)
        self._active_hashtags = self._generic_hashtags(facts)
        paragraphs = [
            self._hooks()[angle],
            self._generic_what_paragraph(facts, summary),
            self._generic_how_paragraph(facts),
            self._generic_proof_paragraph(facts),
            self._generic_lesson_paragraph(),
        ]
        paragraphs = self._finalize_format(paragraphs, angle)
        used = self._supporting_evidence_generic(evidence)
        return self._join(paragraphs), used

    def _revise_generic(
        self,
        text: str,
        critique: Critique,
        overview: RepoOverview,
        evidence: list[Evidence],
        angle: str,
    ) -> tuple[str, list[str]]:
        facts = self._facts(overview)
        summary = self._readme_summary(evidence)
        self._active_hashtags = self._generic_hashtags(facts)
        issues = {issue.code for issue in critique.issues}
        paragraphs = self._paragraphs(text)

        if "unsupported_claim" in issues and critique.unsupported_claims:
            paragraphs = self._remove_claims(paragraphs, critique.unsupported_claims)
        if "hype_language" in issues or "professionalism" in issues:
            paragraphs = [self._dehype(paragraph) for paragraph in paragraphs]
        if "weak_hook" in issues or not paragraphs:
            hook = self._hooks()[angle]
            if paragraphs:
                paragraphs[0] = hook
            else:
                paragraphs = [hook]

        joined = " ".join(paragraphs).lower()
        if any(code in issues for code in ("missing_project_name", "missing_purpose", "missing_what")):
            if self.settings.project_name.lower() not in joined:
                paragraphs.insert(1, self._generic_what_paragraph(facts, summary))
        if "missing_how" in issues and not any(
            term in joined for term in ("structure", "code", "entry", "test", "depend", "language")
        ):
            paragraphs.insert(min(2, len(paragraphs)), self._generic_how_paragraph(facts))
        if ("missing_proof" in issues or "no_verifiable_claims" in issues) and not re.search(r"\b\d+\b", text):
            paragraphs.append(self._generic_proof_paragraph(facts))

        if "markdown_heading" in issues:
            paragraphs = [re.sub(r"(?m)^#{1,6}\s*", "", paragraph) for paragraph in paragraphs]
        if "all_caps" in issues:
            paragraphs = [self._soften_caps(paragraph) for paragraph in paragraphs]
        if "sentence_length" in issues:
            paragraphs = [self._shorten_sentences(paragraph) for paragraph in paragraphs]
        if "paragraph_structure" in issues and len(paragraphs) < 3:
            paragraphs = self._split_into_paragraphs(paragraphs)

        paragraphs = self._finalize_format(paragraphs, angle)
        text = self._join(paragraphs)
        if len(text) < self.settings.target_min_chars:
            if "main lesson" not in text.lower():
                paragraphs.insert(max(1, len(paragraphs) - 2), self._generic_lesson_paragraph())
            paragraphs = self._finalize_format(paragraphs, angle)
            text = self._join(paragraphs)
        if len(text) > self.settings.target_max_chars:
            paragraphs = self._trim(paragraphs)
            paragraphs = self._finalize_format(paragraphs, angle)
            text = self._join(paragraphs)
        return text, self._supporting_evidence_generic(evidence)

    def _generic_what_paragraph(self, facts: dict[str, Any], summary: str) -> str:
        name = self.settings.project_name
        language = facts.get("language_label") or "software"
        if summary:
            if summary.lower().startswith(name.lower()):
                return summary
            return f"{name} is a {language} project. {summary}"
        return (
            f"{name} is a {language} project with {facts['files']} files and "
            f"{facts['loc']:,} lines of code and documentation."
        )

    def _generic_how_paragraph(self, facts: dict[str, Any]) -> str:
        parts: list[str] = []
        top_dirs = facts.get("top_dirs") or []
        if top_dirs:
            parts.append(
                "The code is organised into "
                + _join_list([f"`{item}`" for item in top_dirs[:4]])
                + "."
            )
        languages = facts.get("languages") or []
        if languages:
            parts.append("The main languages are " + _join_list(languages[:3]) + ".")
        entrypoints = facts.get("entrypoints") or []
        if entrypoints:
            parts.append(
                "The entry points are "
                + _join_list([f"`{item}`" for item in entrypoints[:3]])
                + "."
            )
        dependencies = facts.get("dependencies") or []
        if dependencies:
            parts.append("It depends on " + _join_list(dependencies[:6]) + ".")
        else:
            parts.append("No third-party dependencies are declared.")
        if facts.get("tests"):
            noun = "test file" if facts["tests"] == 1 else "test files"
            verb = "covers" if facts["tests"] == 1 else "cover"
            parts.append(f"{facts['tests']} {noun} {verb} the core behaviour.")
        return " ".join(parts)

    def _generic_proof_paragraph(self, facts: dict[str, Any]) -> str:
        text = (
            f"The repository contains {facts['files']} files and {facts['loc']:,} lines; "
            f"the analysis indexed {facts['chunks']} chunks."
        )
        if facts.get("tests"):
            if facts["tests"] == 1:
                text += " One of the files is a test."
            else:
                text += f" {facts['tests']} of the files are tests."
        if facts.get("commits"):
            noun = "commit" if facts["commits"] == 1 else "commits"
            text += f" The git history has {facts['commits']} {noun}."
        text += " Every number in this post comes from the repository itself, not from a prompt."
        return text

    def _generic_lesson_paragraph(self) -> str:
        return (
            "The main lesson: a repository is easier to trust when its claims can be traced to code. "
            "The README explains the intent; the entry points, tests and dependencies show whether it holds."
        )

    def _readme_summary(self, evidence: list[Evidence]) -> str:
        for item in evidence:
            if Path(item.path).name.lower().startswith("readme"):
                lines = []
                for line in item.excerpt.splitlines():
                    stripped = line.strip()
                    if not stripped or stripped.startswith(("#", "[![", "```", "<")):
                        continue
                    lines.append(stripped)
                summary = " ".join(lines)
                summary = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", summary)
                summary = re.sub(r"[*_`]", "", summary)
                summary = re.sub(r"\s+", " ", summary).strip()
                if summary:
                    return " ".join(split_sentences(summary)[:2])[:320]
        return ""

    def _generic_hashtags(self, facts: dict[str, Any]) -> list[str]:
        tags = ["#OpenSource", "#SoftwareEngineering"]
        language = str(facts.get("primary_language") or "").replace(" ", "").replace("+", "p")
        if language:
            tags.append("#" + language)
        dependencies = " ".join(facts.get("dependencies") or []).lower()
        if any(
            term in dependencies
            for term in ("torch", "tensorflow", "openai", "langchain", "transformers", "anthropic", "ollama")
        ) or "ai" in self.settings.project_name.lower():
            tags.append("#AI")
        tags.append("#BuildInPublic")
        return list(dict.fromkeys(tags))[: self.settings.max_hashtags]

    def _supporting_evidence_generic(self, evidence: list[Evidence]) -> list[str]:
        readme = [
            item.id for item in evidence if Path(item.path).name.lower().startswith("readme")
        ]
        if readme:
            return readme[:2]
        return [item.id for item in evidence[:4]]

    def _hooks(self) -> dict[str, str]:
        if self.self_analysis:
            return HOOKS
        name = self.settings.project_name
        return {key: value.format(name=name) for key, value in GENERIC_HOOKS.items()}

    def _ctas(self) -> dict[str, str]:
        return CTAS if self.self_analysis else GENERIC_CTAS

    def _supporting_evidence(
        self, evidence: list[Evidence], context: dict[str, Any]
    ) -> list[str]:
        ids: list[str] = []
        for item in evidence:
            lower = item.excerpt.lower()
            if any(
                term in lower
                for term in (
                    "retrieval", "bm25", "embedding", "tool registry", "rubric",
                    "chunk", "self-reflect", "reflection", "evaluation",
                )
            ):
                ids.append(item.id)
        ids.extend(context.get("evidence_ids", []))
        return ids

    # --------------------------------------------------------------- helpers
    def _paragraphs(self, text: str) -> list[str]:
        paragraphs = [normalize_ws(block) for block in re.split(r"\n\s*\n", text) if block.strip()]
        if not paragraphs:
            paragraphs = [line.strip() for line in text.splitlines() if line.strip()]
        return paragraphs

    def _join(self, paragraphs: list[str]) -> str:
        cleaned = [re.sub(r"\n{3,}", "\n\n", paragraph).strip() for paragraph in paragraphs if paragraph.strip()]
        return "\n\n".join(cleaned).strip()

    def _has_context(self, paragraphs: list[str]) -> bool:
        joined = " ".join(paragraphs).lower()
        return "ai academy" in joined and "ciklum" in joined

    def _looks_like_cta(self, paragraph: str) -> bool:
        lower = paragraph.lower()
        return "?" in paragraph or any(
            term in lower
            for term in (
                "feedback", "compare notes", "comment", "connect", "thoughts",
                "reach out", "get in touch", "let me know", "happy to", "would love",
            )
        )

    def _remove_claims(self, paragraphs: list[str], claims: list[str]) -> list[str]:
        result: list[str] = []
        lowered_claims = [claim.lower() for claim in claims]
        for paragraph in paragraphs:
            sentences = split_sentences(paragraph)
            kept = [
                sentence
                for sentence in sentences
                if not any(claim in sentence.lower() for claim in lowered_claims)
            ]
            if kept:
                result.append(" ".join(kept))
        return result or paragraphs

    def _dehype(self, paragraph: str) -> str:
        for term, replacement in HYPE_REPLACEMENTS.items():
            paragraph = re.sub(re.escape(term), replacement, paragraph, flags=re.I)
        return paragraph

    def _soften_caps(self, paragraph: str) -> str:
        return re.sub(
            r"\b([A-Z]{4,})\b",
            lambda match: match.group(1).title()
            if match.group(1) not in {"RAG", "LLM", "BM25", "BGE", "JSON", "RRF", "AST", "AI", "API", "CPU", "GPU"}
            else match.group(1),
            paragraph,
        )

    def _shorten_sentences(self, paragraph: str) -> str:
        sentences = split_sentences(paragraph)
        result: list[str] = []
        for sentence in sentences:
            words = sentence.split()
            if len(words) <= 30:
                result.append(sentence)
                continue
            pieces = re.split(r";\s+|,\s+and\s+|\s+but\s+", sentence)
            for index, piece in enumerate(pieces):
                piece = piece.strip()
                if not piece:
                    continue
                if index > 0:
                    piece = piece[0].upper() + piece[1:] if piece else piece
                if not piece.endswith((".", "!", "?")):
                    piece += "."
                result.append(piece)
        return " ".join(result)

    def _split_into_paragraphs(self, paragraphs: list[str]) -> list[str]:
        if len(paragraphs) >= 3:
            return paragraphs
        sentences = split_sentences(" ".join(paragraphs))
        if len(sentences) < 3:
            return paragraphs
        size = max(1, len(sentences) // 3)
        return [" ".join(sentences[i : i + size]) for i in range(0, len(sentences), size)]

    def _finalize_format(self, paragraphs: list[str], angle: str) -> list[str]:
        """Keep one CTA and one hashtag line, whatever the edits produced."""

        hashtag_re = re.compile(r"(?<!\w)#[A-Za-z][A-Za-z0-9_]*")
        hashtag_only = re.compile(r"^(?:#[A-Za-z][A-Za-z0-9_]*\s*)+$")
        hashtag_pool = self._active_hashtags or list(GENERIC_HASHTAGS)
        known_names = {tag.lstrip("#").lower() for tag in hashtag_pool}
        existing = hashtag_re.findall(" ".join(paragraphs))

        body: list[str] = []
        for paragraph in paragraphs:
            # Drop a line that is nothing but hashtags.  Without this, stripping
            # the "#" would leave a stray word such as "AIAcademy" in the post.
            if hashtag_only.match(paragraph.strip()):
                continue
            cleaned = hashtag_re.sub("", paragraph)
            cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;:-")
            if not cleaned:
                continue
            # Some models emit the hashtag name without the "#" on its own line.
            if " " not in cleaned and cleaned.lower() in known_names:
                continue
            body.append(cleaned)
        if not body:
            body = [self._hooks()[angle]]

        # The model may add its own CTA.  Keep exactly one, and use the
        # on-brand version so the closing line is stable across runs.
        body = [paragraph for paragraph in body if not self._looks_like_cta(paragraph)]
        body.append(self._ctas()[angle])

        existing_lower = {tag.lower() for tag in existing}
        known = [tag for tag in hashtag_pool if tag.lower() in existing_lower]
        others = [tag for tag in existing if tag.lower() not in {item.lower() for item in known}]
        merged: list[str] = []
        for tag in known + others + hashtag_pool:
            if tag.lower() not in {item.lower() for item in merged}:
                merged.append(tag)
        body.append(" ".join(merged[: self.settings.max_hashtags]))
        return body

    def _fix_hashtags(self, paragraphs: list[str]) -> list[str]:
        existing = re.findall(r"(?<!\w)#[A-Za-z][A-Za-z0-9_]*", " ".join(paragraphs))
        merged = existing + [tag for tag in HASHTAGS if tag.lower() not in {item.lower() for item in existing}]
        unique: list[str] = []
        for tag in merged:
            if tag.lower() not in {item.lower() for item in unique}:
                unique.append(tag)
        line = " ".join(unique[: self.settings.max_hashtags])
        # Replace an existing hashtag-only paragraph, otherwise append.
        for index in range(len(paragraphs) - 1, -1, -1):
            if re.fullmatch(r"(?:#\w+\s*)+", paragraphs[index].strip()):
                paragraphs[index] = line
                return paragraphs
        paragraphs.append(line)
        return paragraphs

    def _trim(self, paragraphs: list[str]) -> list[str]:
        protected = {0, len(paragraphs) - 1}
        # Protect the context paragraph and the proof paragraph.
        for index, paragraph in enumerate(paragraphs):
            lower = paragraph.lower()
            if "ai academy" in lower or "ciklum" in lower or "on this repository" in lower:
                protected.add(index)
        while len(self._join(paragraphs)) > self.settings.target_max_chars and len(paragraphs) > 4:
            candidates = [
                (len(paragraph), index)
                for index, paragraph in enumerate(paragraphs)
                if index not in protected
            ]
            if not candidates:
                break
            _, index = max(candidates)
            paragraphs.pop(index)
            protected = {value - 1 if value > index else value for value in protected}
        text = self._join(paragraphs)
        if len(text) > self.settings.target_max_chars:
            # Last resort: trim the longest unprotected paragraph sentence by sentence.
            for index in range(len(paragraphs) - 2, 0, -1):
                sentences = split_sentences(paragraphs[index])
                while sentences and len(self._join(paragraphs)) > self.settings.target_max_chars:
                    sentences.pop()
                    paragraphs[index] = " ".join(sentences)
        return paragraphs


def _first_number_near(text: str, anchors: tuple[str, ...]) -> int | None:
    for anchor in anchors:
        match = re.search(rf"\b(\d{{1,5}})\b[^.\n]{{0,40}}{anchor}", text, flags=re.I)
        if match:
            return int(match.group(1))
    return None


def _join_list(items: list[str]) -> str:
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + " and " + items[-1]
