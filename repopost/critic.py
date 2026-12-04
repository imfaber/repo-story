"""A deterministic, inspectable rubric for LinkedIn posts.

The critic is intentionally not an LLM: it is the part of the system that must
be stable, cheap and explainable.  It checks grounding, brief relevance,
completeness, clarity, formatting and professionalism, and returns actionable
issues that the revision engine can fix.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .config import Settings
from .models import Critique, CritiqueIssue, Evidence, RepoOverview
from .text import secret_findings, split_sentences, word_count

HYPE_TERMS = (
    "revolutionary", "world-class", "best-in-class", "game-changer", "game changing",
    "guaranteed", "state-of-the-art", "cutting-edge", "unprecedented",
    "production-ready", "flawless", "perfect", "magic", "supercharge", "powerful",
)

TECH_TERMS = (
    "Python", "BM25", "BGE", "ChromaDB", "OpenAI", "Ollama", "RAG", "LLM",
    "LinkedIn", "Mermaid", "JSON", "RRF", "AST", "Sentence Transformers",
    "Qwen", "GitHub", "Ciklum", "AI Academy", "Chroma", "FAISS", "NumPy",
    "PyMuPDF", "RapidOCR", "Whisper", "sentence-transformers", "reciprocal rank fusion",
)

GENERIC_TERMS = {"LinkedIn", "GitHub", "AI", "JSON", "Python"}

DIMENSION_MAX = {
    "grounding": 25,
    "relevance": 20,
    "completeness": 20,
    "clarity": 15,
    "format": 10,
    "professionalism": 10,
}


@dataclass
class Claim:
    text: str
    kind: str
    supported: bool


class Critic:
    def __init__(self, settings: Settings, self_analysis: bool = True):
        self.settings = settings
        self.self_analysis = self_analysis

    # -------------------------------------------------------------- evaluate
    def evaluate(
        self,
        text: str,
        evidence: list[Evidence],
        overview: RepoOverview,
        brief: str = "",
    ) -> Critique:
        text = (text or "").strip()
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        sentences = split_sentences(text)
        lower = text.lower()

        evidence_text = "\n\n".join(
            [
                self.settings.project_name,
                brief,
                json.dumps(overview.to_dict(), ensure_ascii=False),
                "\n".join(f"[{item.id}] {item.citation}\n{item.excerpt}" for item in evidence),
            ]
        )
        evidence_lower = evidence_text.lower()
        claims = self._extract_claims(text, evidence_text)
        unsupported = [claim.text for claim in claims if not claim.supported]
        supported = [claim.text for claim in claims if claim.supported]
        coverage = len(supported) / max(1, len(claims)) if claims else 0.55

        issues: list[CritiqueIssue] = []
        strengths: list[str] = []
        scores: dict[str, int] = {}
        notes: dict[str, str] = {}

        # ---------------------------------------------------------- grounding
        grounding = 25
        if unsupported:
            grounding -= min(15, 3 * len(unsupported))
            issues.append(
                CritiqueIssue(
                    code="unsupported_claim",
                    dimension="grounding",
                    severity="high",
                    message=f"{len(unsupported)} claim(s) are not traceable to the evidence: "
                    + ", ".join(unsupported[:5]),
                    fix="Remove the unsupported detail or replace it with a fact from the evidence ledger.",
                )
            )
        hype = [term for term in HYPE_TERMS if term in lower]
        if hype:
            grounding -= min(8, 2 * len(hype))
            issues.append(
                CritiqueIssue(
                    code="hype_language",
                    dimension="grounding",
                    severity="medium",
                    message="Hype language weakens credibility: " + ", ".join(hype[:5]),
                    fix="Replace hype with a measured, evidence-based description.",
                )
            )
        if coverage < 0.55:
            grounding -= 5
            issues.append(
                CritiqueIssue(
                    code="weak_grounding",
                    dimension="grounding",
                    severity="high",
                    message=f"Only {coverage:.0%} of factual claims are supported by retrieved evidence.",
                    fix="Add concrete, retrieved facts and remove speculative claims.",
                )
            )
        if not claims:
            grounding -= 4
            issues.append(
                CritiqueIssue(
                    code="no_verifiable_claims",
                    dimension="grounding",
                    severity="medium",
                    message="The post makes no concrete, checkable claims.",
                    fix="Add one or two specific facts (components, metrics, evaluation results).",
                )
            )
        scores["grounding"] = max(0, grounding)
        if scores["grounding"] >= 20:
            strengths.append("Claims are grounded in the retrieved evidence ledger.")

        # ---------------------------------------------------------- relevance
        if self.self_analysis:
            relevance = 0
            context_hits = {
                "ai academy": 6,
                "ciklum": 6,
                "capstone": 4,
                "final project": 4,
                "module 4": 4,
                "rag chatbot": 3,
                "predecessor": 3,
            }
            matched_context = [term for term in context_hits if term in lower]
            relevance += sum(context_hits[term] for term in matched_context)
            if "ai academy" not in lower:
                issues.append(
                    CritiqueIssue(
                        code="missing_ai_academy",
                        dimension="relevance",
                        severity="high",
                        message="The post does not mention the AI Academy context.",
                        fix="Add a sentence explaining that this is the AI Academy Engineering Track capstone.",
                    )
                )
            if "ciklum" not in lower:
                issues.append(
                    CritiqueIssue(
                        code="missing_ciklum",
                        dimension="relevance",
                        severity="high",
                        message="The post does not mention Ciklum.",
                        fix="Name Ciklum explicitly in the context paragraph.",
                    )
                )
            if not any(term in lower for term in ("capstone", "final project", "module 4")):
                issues.append(
                    CritiqueIssue(
                        code="missing_capstone",
                        dimension="relevance",
                        severity="medium",
                        message="The post does not say which assignment or module this is.",
                        fix="Mention the capstone / final project / Module 4.",
                    )
                )
            scores["relevance"] = min(20, relevance)
            if scores["relevance"] >= 16:
                strengths.append("Clearly placed in the AI Academy @ Ciklum context.")
        else:
            relevance = 0
            name = self.settings.project_name.lower()
            name_words = [word for word in re.split(r"\W+", name) if len(word) > 2]
            if name and (name in lower or any(word in lower for word in name_words)):
                relevance += 8
            else:
                issues.append(
                    CritiqueIssue(
                        code="missing_project_name",
                        dimension="relevance",
                        severity="high",
                        message="The post does not name the project it is about.",
                        fix=f"Name {self.settings.project_name} in the opening paragraph.",
                    )
                )
            purpose_terms = (
                "does", "helps", "lets", "built", "project", "tool", "app", "library",
                "service", "command", "manager", "system", "application",
            )
            if any(term in lower for term in purpose_terms):
                relevance += 6
            else:
                issues.append(
                    CritiqueIssue(
                        code="missing_purpose",
                        dimension="relevance",
                        severity="medium",
                        message="The post does not explain what the project does.",
                        fix="Add a sentence describing the problem the project solves.",
                    )
                )
            why_terms = (
                "why", "because", "so that", "problem", "use", "learn", "goal",
                "purpose", "benefit", "intent", "matters",
            )
            if any(term in lower for term in why_terms):
                relevance += 6
            else:
                issues.append(
                    CritiqueIssue(
                        code="missing_why",
                        dimension="relevance",
                        severity="medium",
                        message="The post does not explain why the project matters.",
                        fix="Add the motivation or the problem the project addresses.",
                    )
                )
            scores["relevance"] = min(20, relevance)
            if scores["relevance"] >= 14:
                strengths.append("Explains the project and why it matters.")

        # ------------------------------------------------------- completeness
        completeness = 0
        if self.self_analysis:
            what = any(term in lower for term in ("agent", "repo", "linkedin", "post", "draft", "reflect"))
            how = any(
                term in lower
                for term in ("retrieval", "rag", "bm25", "embedding", "tool", "python", "pipeline", "critic", "rubric")
            )
            why = any(term in lower for term in ("academy", "ciklum", "capstone", "learn", "module"))
        else:
            name = self.settings.project_name.lower()
            what = name in lower or any(
                term in lower for term in ("project", "tool", "app", "library", "service", "system")
            )
            how = any(
                term in lower
                for term in ("structure", "code", "built", "entry", "test", "depend", "language", "module", "file")
            )
            why = any(
                term in lower
                for term in ("why", "because", "so that", "problem", "use", "learn", "goal", "purpose", "intent")
            )
        proof = bool(re.search(r"\b\d+\b", text)) and any(
            term in lower for term in ("score", "rubric", "chunk", "file", "line", "test", "tool", "commit")
        )
        completeness += 5 if what else 0
        completeness += 5 if how else 0
        completeness += 5 if why else 0
        completeness += 5 if proof else 0
        messages = (
            (what, "missing_what", "The post does not explain what the project does.", "Describe the project's purpose."),
            (how, "missing_how", "The post does not explain how the project is built.", "Name the structure, entry points or dependencies."),
            (why, "missing_why", "The post does not explain why the project matters.", "Add the motivation or the problem it addresses."),
            (proof, "missing_proof", "The post has no concrete evidence or metric.", "Add a repository statistic or evaluation score."),
        )
        for present, code, message, fix in messages:
            if not present:
                issues.append(
                    CritiqueIssue(
                        code=code,
                        dimension="completeness",
                        severity="medium",
                        message=message,
                        fix=fix,
                    )
                )
        scores["completeness"] = completeness
        if completeness >= 16:
            strengths.append("Covers what it does, how it was built and why it matters.")

        # ------------------------------------------------------------ clarity
        clarity = 0
        first_line = lines[0] if lines else ""
        if 20 <= len(first_line) <= 220 and (first_line.endswith((".", "?", "!")) or "?" in first_line):
            clarity += 3
        else:
            issues.append(
                CritiqueIssue(
                    code="weak_hook",
                    dimension="clarity",
                    severity="low",
                    message="The opening line is not a strong hook.",
                    fix="Open with a short, specific sentence or question.",
                )
            )
        avg_sentence = (
            sum(word_count(sentence) for sentence in sentences) / max(1, len(sentences))
        )
        if 8 <= avg_sentence <= 28:
            clarity += 4
        elif 6 <= avg_sentence <= 32:
            clarity += 2
            issues.append(
                CritiqueIssue(
                    code="sentence_length",
                    dimension="clarity",
                    severity="low",
                    message=f"Average sentence length is {avg_sentence:.1f} words; aim for 8-28.",
                    fix="Split or merge sentences for rhythm.",
                )
            )
        else:
            issues.append(
                CritiqueIssue(
                    code="sentence_length",
                    dimension="clarity",
                    severity="medium",
                    message=f"Average sentence length is {avg_sentence:.1f} words, outside the readable range.",
                    fix="Rewrite long sentences as two shorter ones.",
                )
            )
        if 3 <= len(lines) <= 18:
            clarity += 4
        else:
            issues.append(
                CritiqueIssue(
                    code="paragraph_structure",
                    dimension="clarity",
                    severity="medium",
                    message=f"The post has {len(lines)} non-empty lines; 3-18 reads best on LinkedIn.",
                    fix="Break the text into short paragraphs.",
                )
            )
        if not re.search(r"(?m)^#{1,6}\s", text):
            clarity += 2
        else:
            issues.append(
                CritiqueIssue(
                    code="markdown_heading",
                    dimension="clarity",
                    severity="low",
                    message="Markdown headings do not render on LinkedIn.",
                    fix="Remove '#' headings and use plain lines.",
                )
            )
        caps = [word for word in re.findall(r"\b[A-Z]{4,}\b", text) if word not in {"RAG", "LLM", "BM25", "BGE", "JSON", "RRF", "AST", "AI", "API", "CPU", "GPU"}]
        if len(caps) <= 2:
            clarity += 2
        else:
            issues.append(
                CritiqueIssue(
                    code="all_caps",
                    dimension="clarity",
                    severity="low",
                    message="Too many all-caps words.",
                    fix="Use normal casing for emphasis.",
                )
            )
        scores["clarity"] = min(15, clarity)
        if scores["clarity"] >= 12:
            strengths.append("Reads well: short hook, varied sentences, scannable paragraphs.")

        # ------------------------------------------------------------- format
        length = len(text)
        format_score = 0
        if self.settings.target_min_chars <= length <= self.settings.target_max_chars:
            format_score += 4
        elif 700 <= length <= 2600:
            format_score += 2
            issues.append(
                CritiqueIssue(
                    code="length_soft",
                    dimension="format",
                    severity="low",
                    message=f"The post is {length} chars; the target is {self.settings.target_min_chars}-{self.settings.target_max_chars}.",
                    fix="Trim or add one short paragraph.",
                )
            )
        else:
            issues.append(
                CritiqueIssue(
                    code="length",
                    dimension="format",
                    severity="high",
                    message=f"The post is {length} chars, outside the LinkedIn-friendly target.",
                    fix="Keep the post between 900 and 2200 characters.",
                )
            )
        hashtags = re.findall(r"(?<!\w)#[A-Za-z][A-Za-z0-9_]*", text)
        if self.settings.min_hashtags <= len(hashtags) <= self.settings.max_hashtags:
            format_score += 3
        elif 1 <= len(hashtags) <= 8:
            format_score += 1
            issues.append(
                CritiqueIssue(
                    code="hashtag_count",
                    dimension="format",
                    severity="medium",
                    message=f"{len(hashtags)} hashtag(s); use {self.settings.min_hashtags}-{self.settings.max_hashtags}.",
                    fix="Add or remove hashtags.",
                )
            )
        else:
            issues.append(
                CritiqueIssue(
                    code="missing_hashtags",
                    dimension="format",
                    severity="medium",
                    message="No hashtags found.",
                    fix="Add 3-5 relevant hashtags at the end.",
                )
            )
        if hashtags and any(tag.lower() in {"#aiacademy", "#ciklum", "#agenticai", "#rag", "#generativeai"} for tag in hashtags):
            format_score += 1
        body_paragraphs = [
            paragraph
            for paragraph in paragraphs
            if not re.fullmatch(r"(?:#[A-Za-z][A-Za-z0-9_]*\s*)+", paragraph.strip())
        ]
        last_paragraph = body_paragraphs[-1].lower() if body_paragraphs else lower
        if any(
            term in last_paragraph
            for term in (
                "?", "feedback", "thoughts", "comment", "connect", "compare notes",
                "reach out", "get in touch", "let me know", "happy to", "would love",
            )
        ):
            format_score += 2
        else:
            issues.append(
                CritiqueIssue(
                    code="missing_cta",
                    dimension="format",
                    severity="low",
                    message="The post does not end with a call to action.",
                    fix="Invite feedback or questions in the final line.",
                )
            )
        scores["format"] = min(10, format_score)
        if scores["format"] >= 8:
            strengths.append("LinkedIn-ready length, hashtags and closing prompt.")

        # ---------------------------------------------------- professionalism
        professionalism = 10
        emoji_count = len(re.findall(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", text))
        if emoji_count > 2:
            professionalism -= 2
            issues.append(
                CritiqueIssue(
                    code="emoji_spam",
                    dimension="professionalism",
                    severity="low",
                    message=f"{emoji_count} emoji(s); keep it to two or fewer.",
                    fix="Remove most emoji.",
                )
            )
        if re.search(r"(?i)\b(todo|lorem ipsum|insert |xxx|placeholder)\b", text):
            professionalism -= 3
            issues.append(
                CritiqueIssue(
                    code="placeholder_text",
                    dimension="professionalism",
                    severity="high",
                    message="Placeholder text is present.",
                    fix="Replace placeholders with final copy.",
                )
            )
        if secret_findings(text):
            professionalism -= 4
            issues.append(
                CritiqueIssue(
                    code="secret_leak",
                    dimension="professionalism",
                    severity="high",
                    message="The post contains something that looks like a credential.",
                    fix="Remove it immediately.",
                )
            )
        if not any(term in lower for term in ("guaranteed", "perfect", "flawless")):
            professionalism -= 0
        else:
            professionalism -= 2
        if not re.search(r"(?i)\b(obviously|just simple|anyone can)\b", text):
            professionalism -= 0
        else:
            professionalism -= 1
        scores["professionalism"] = max(0, professionalism)
        if scores["professionalism"] >= 8:
            strengths.append("Professional tone with no placeholders or credential leaks.")

        total = sum(scores.values())
        notes["evidence_coverage"] = f"{coverage:.0%} of extracted claims matched the evidence ledger."
        notes["length"] = f"{length} characters, {word_count(text)} words, {len(sentences)} sentences."
        notes["hashtags"] = ", ".join(hashtags) if hashtags else "none"
        return Critique(
            total=total,
            scores=scores,
            issues=issues,
            strengths=strengths,
            evidence_coverage=coverage,
            supported_claims=supported,
            unsupported_claims=unsupported,
            notes=notes,
        )

    # --------------------------------------------------------------- claims
    def _extract_claims(self, text: str, evidence_text: str) -> list[Claim]:
        evidence_lower = evidence_text.lower()
        claims: list[Claim] = []
        seen: set[str] = set()

        def add(value: str, kind: str, support_key: str | None = None) -> None:
            key = (support_key or value).lower().strip()
            if not key or key in seen:
                return
            seen.add(key)
            supported = key in evidence_lower
            claims.append(Claim(value, kind, supported))

        for match in re.finditer(
            r"\b(\d+(?:\.\d+)?)\s?(?:%|percent|x|files?|chunks?|tools?|tests?|lines?|commits?|rounds?|pages?|slides?|seconds?|s)\b",
            text,
            flags=re.I,
        ):
            # A number is the verifiable part; the unit may legitimately differ
            # between the source ("78 PDF pages") and the post ("78 pages").
            add(match.group(0), "number", support_key=match.group(1))

        for term in TECH_TERMS:
            if term.lower() in text.lower() and term not in GENERIC_TERMS:
                add(term, "technology")

        for match in re.finditer(r"\b[\w./-]+\.(?:py|md|json|mmd|toml|ya?ml|txt)\b", text):
            add(match.group(0), "path")

        # A link is a factual claim too.  The model must not invent a URL.
        for match in re.finditer(r"https?://[^\s)\]>]+", text):
            add(match.group(0).rstrip(".,;:"), "url")

        return claims

    # ------------------------------------------------------------- reporting
    def score_table(self, critique: Critique) -> str:
        lines = ["| Dimension | Score | Max |", "|---|---|---|"]
        for dimension, maximum in DIMENSION_MAX.items():
            lines.append(f"| {dimension.title()} | {critique.scores.get(dimension, 0)} | {maximum} |")
        lines.append(f"| **Total** | **{critique.total}** | **100** |")
        return "\n".join(lines)

    def issues_markdown(self, critique: Critique) -> str:
        if not critique.issues:
            return "_No issues found._"
        lines = ["| Severity | Dimension | Issue | Suggested fix |", "|---|---|---|---|"]
        order = {"high": 0, "medium": 1, "low": 2}
        for issue in sorted(critique.issues, key=lambda item: order.get(item.severity, 3)):
            lines.append(
                f"| {issue.severity} | {issue.dimension} | {issue.message.replace('|', '/')} | {issue.fix.replace('|', '/')} |"
            )
        return "\n".join(lines)
