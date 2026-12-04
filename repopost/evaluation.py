"""Evaluation harness: retrieval quality and the effect of reflection.

The retrieval cases are labelled with the file or concept that should appear in
the top-k.  The post evaluation runs three angles with reflection off and on, so
the rubric delta is attributable to the reflection loop rather than to a lucky
prompt.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .models import RunResult
from .retrieval import HybridRetriever


@dataclass(frozen=True)
class RetrievalCase:
    query: str
    expected_paths: tuple[str, ...]
    expected_terms: tuple[str, ...] = ()


RETRIEVAL_CASES: tuple[RetrievalCase, ...] = (
    RetrievalCase(
        "how does RepoStory implement BM25 and dense retrieval",
        ("repopost/retrieval.py",),
        ("bm25index", "denseindex", "hybridretriever"),
    ),
    RetrievalCase(
        "how is the repository split into chunks",
        ("repopost/corpus.py",),
        ("structure-aware", "ast.parse", "chunk_file"),
    ),
    RetrievalCase(
        "how is the post scored against a rubric",
        ("repopost/critic.py",),
        ("100-point rubric", "evidence coverage", "unsupported_claim"),
    ),
    RetrievalCase(
        "what tools can the agent call",
        ("repopost/tools.py",),
        ("tool registry", "repo_overview", "search_repo"),
    ),
    RetrievalCase(
        "how does the agent loop plan act observe reflect",
        ("repopost/agent.py",),
        ("plan, act, observe, reflect", "scripted", "react"),
    ),
    RetrievalCase(
        "what is the AI Academy Ciklum context",
        ("corpus/context/ai_academy_ciklum.md",),
        ("ai academy", "ciklum", "capstone"),
    ),
    RetrievalCase(
        "what did the predecessor RAG chatbot do",
        ("corpus/context/predecessor_rag_chatbot.md",),
        ("rag chatbot", "88 chunks", "hybrid retrieval"),
    ),
    RetrievalCase(
        "how are secrets redacted before indexing",
        ("repopost/text.py", "repopost/corpus.py"),
        ("redact_secrets", "secret_findings", "credential"),
    ),
    RetrievalCase(
        "what does the evaluation measure",
        ("evaluate.py", "repopost/evaluation.py"),
        ("hit@", "mrr", "evaluate_retrieval"),
    ),
    RetrievalCase(
        "how do I run the agent",
        ("README.md",),
        ("quick start", "python agent.py"),
    ),
    RetrievalCase(
        "how is the LinkedIn post revised",
        ("repopost/composer.py", "repopost/critic.py"),
        ("revise_post", "revision engine", "critique"),
    ),
    RetrievalCase(
        "what is the architecture of the system",
        ("architecture.mmd", "README.md"),
        ("mermaid", "flowchart", "architecture.mmd"),
    ),
    RetrievalCase(
        "how are embeddings used",
        ("repopost/retrieval.py",),
        ("denseindex", "sentence-transformers", "bge-small"),
    ),
    RetrievalCase(
        "what are the limitations",
        ("README.md",),
        ("limitations", "human review", "cpu-bound"),
    ),
)


def evaluate_retrieval(
    retriever: HybridRetriever,
    cases: tuple[RetrievalCase, ...] = RETRIEVAL_CASES,
    k: int = 5,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for case in cases:
        hits = retriever.search(case.query, k=k)
        matched_rank: int | None = None
        matched_path = ""
        for rank, hit in enumerate(hits, start=1):
            text = f"{hit.chunk.heading} {hit.chunk.text}".lower()
            path = hit.chunk.path.lower()
            if any(expected.lower() in path for expected in case.expected_paths) or any(
                term.lower() in text for term in case.expected_terms
            ):
                matched_rank = rank
                matched_path = hit.chunk.path
                break
        rows.append(
            {
                "query": case.query,
                "expected_paths": list(case.expected_paths),
                "expected_terms": list(case.expected_terms),
                "matched_rank": matched_rank,
                "matched_path": matched_path,
                "top_paths": [hit.chunk.path for hit in hits],
            }
        )
    total = max(1, len(rows))
    hit1 = sum(1 for row in rows if row["matched_rank"] == 1) / total
    hit3 = sum(1 for row in rows if row["matched_rank"] and row["matched_rank"] <= 3) / total
    hit5 = sum(1 for row in rows if row["matched_rank"] and row["matched_rank"] <= 5) / total
    mrr = sum(1.0 / row["matched_rank"] for row in rows if row["matched_rank"]) / total
    return {
        "k": k,
        "cases": len(rows),
        "hit@1": round(hit1, 3),
        "hit@3": round(hit3, 3),
        "hit@5": round(hit5, 3),
        "mrr": round(mrr, 3),
        "rows": rows,
    }


def evaluate_posts(
    agent: Any,
    angles: tuple[str, ...] = ("technical", "learning", "launch"),
    reflect: bool = False,
    mode: str = "scripted",
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for angle in angles:
        result: RunResult = agent.run(
            angle=angle,
            reflect=reflect,
            mode=mode,
            persist=False,
        )
        first = result.drafts[0].critique
        final = result.drafts[-1].critique
        rows.append(
            {
                "angle": angle,
                "first_score": first.total,
                "final_score": final.total,
                "delta": final.total - first.total,
                "first_issues": len(first.issues),
                "final_issues": len(final.issues),
                "evidence_coverage": round(final.evidence_coverage, 3),
                "length": len(result.post),
                "hashtags": final.notes.get("hashtags", ""),
                "post": result.post,
            }
        )
    return {
        "reflect": reflect,
        "mode": mode,
        "rows": rows,
        "avg_first": round(statistics.mean(row["first_score"] for row in rows), 1),
        "avg_final": round(statistics.mean(row["final_score"] for row in rows), 1),
        "avg_delta": round(statistics.mean(row["delta"] for row in rows), 1),
    }


def render_evaluation_markdown(
    retrieval: dict[str, Any],
    baseline: dict[str, Any],
    reflected: dict[str, Any],
    llm_run: dict[str, Any] | None = None,
    retrieval_mode: str = "bm25",
    self_analysis: bool = True,
) -> str:
    def metric(value: Any, pattern: str) -> str:
        return "n/a" if value is None else format(value, pattern)

    lines: list[str] = []
    lines.append("# Evaluation")
    lines.append("")
    lines.append(
        "This harness measures two different things: whether the retriever finds the right "
        "evidence, and whether the reflection loop improves the post against the rubric. "
        "Keeping those measurements separate is deliberate: a fluent answer cannot hide bad retrieval."
    )
    lines.append("")
    lines.append("## Setup")
    lines.append("")
    lines.append(f"- Retrieval mode: `{retrieval_mode}`")
    if self_analysis:
        lines.append(f"- Retrieval queries: {retrieval['cases']} (labelled with the expected file or concept)")
    else:
        lines.append(
            "- Retrieval queries: not applicable (the labelled queries describe RepoStory's own files; "
            "only post quality is measured for another repository)"
        )
    lines.append(f"- Post angles: {', '.join(row['angle'] for row in baseline['rows'])}")
    lines.append("- Post evaluation mode: `scripted` (deterministic, so the reflection delta is isolated)")
    lines.append("")
    lines.append("## Retrieval quality")
    lines.append("")
    if not self_analysis:
        lines.append("Skipped: the retrieval labels are specific to the RepoStory repository.")
        lines.append("")
    else:
        lines.append("| Query | Hit@1 | Hit@3 | MRR | First match |")
        lines.append("|---|---|---|---|---|")
        for row in retrieval["rows"]:
            rank = row["matched_rank"]
            lines.append(
                f"| {row['query']} | {'yes' if rank == 1 else 'no'} | "
                f"{'yes' if rank and rank <= 3 else 'no'} | "
                f"{('%.2f' % (1.0 / rank)) if rank else '0.00'} | "
                f"{row['matched_path'] or '—'} |"
            )
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("|---|---|")
        lines.append(f"| Hit@1 | {metric(retrieval['hit@1'], '.0%')} |")
        lines.append(f"| Hit@3 | {metric(retrieval['hit@3'], '.0%')} |")
        lines.append(f"| Hit@5 | {metric(retrieval['hit@5'], '.0%')} |")
        lines.append(f"| MRR | {metric(retrieval['mrr'], '.3f')} |")
        lines.append("")

    lines.append("## Post quality and reflection gain")
    lines.append("")
    lines.append("| Angle | First draft | Final post | Delta | Issues before → after | Evidence coverage |")
    lines.append("|---|---|---|---|---|---|")
    for row in reflected["rows"]:
        lines.append(
            f"| {row['angle']} | {row['first_score']}/100 | {row['final_score']}/100 | "
            f"{row['delta']:+d} | {row['first_issues']} → {row['final_issues']} | "
            f"{row['evidence_coverage']:.0%} |"
        )
    lines.append(
        f"| **Average** | **{reflected['avg_first']}/100** | **{reflected['avg_final']}/100** | "
        f"**{reflected['avg_delta']:+}** | — | — |"
    )
    lines.append("")
    lines.append(
        f"With reflection **off**, the average score is **{baseline['avg_final']}/100**; "
        f"with reflection **on**, it is **{reflected['avg_final']}/100**. "
        f"The measured gain is **{reflected['avg_final'] - baseline['avg_final']:+.1f} points**."
    )
    lines.append("")
    lines.append("### What reflection actually fixed")
    lines.append("")
    if self_analysis:
        lines.append(
            "The first draft is technically grounded but omits the AI Academy @ Ciklum context, "
            "the predecessor RAG chatbot, hashtags and a closing prompt. The critic flags those as "
            "`missing_ai_academy`, `missing_ciklum`, `missing_hashtags` and `missing_cta`; the revision "
            "engine adds them from the evidence ledger and re-scores."
        )
    else:
        lines.append(
            "The first draft is grounded but incomplete: the critic flags missing context, proof, "
            "formatting or a call to action, and the revision engine adds the missing sections from "
            "the evidence ledger before re-scoring."
        )
    lines.append("")
    if llm_run:
        lines.append("### LLM-assisted run")
        lines.append("")
        lines.append(
            f"The `{llm_run['mode']}` run with `{llm_run['provider']}` scored "
            f"**{llm_run['score']}/100** after {llm_run['drafts']} draft(s) "
            f"({llm_run['duration_s']:.1f}s). The deterministic critic still owns the facts."
        )
        lines.append("")

    lines.append("## Grounding audit")
    lines.append("")
    lines.append("| Angle | Final score | Remaining issues | Evidence coverage |")
    lines.append("|---|---|---|---|")
    for row in reflected["rows"]:
        lines.append(
            f"| {row['angle']} | {row['final_score']}/100 | "
            f"{row['final_issues']} issue(s) | {row['evidence_coverage']:.0%} |"
        )
    lines.append("")

    lines.append("## Limitations")
    lines.append("")
    lines.append(
        "- The rubric is a heuristic, not a human editor. It rewards traceable claims and brief "
        "compliance; it cannot judge whether the post is genuinely interesting."
    )
    lines.append(
        "- The retrieval labels are small and hand-written. Hit@5 on 14 queries is a smoke test, "
        "not a benchmark."
    )
    lines.append(
        "- The evaluation runs in `scripted` mode to isolate reflection. The LLM-assisted run is "
        "reported separately because generation is non-deterministic and CPU-bound."
    )
    lines.append(
        "- The agent does not publish to LinkedIn. A human reviews the post before it leaves the repository."
    )
    lines.append("")
    lines.append("## Reproduce")
    lines.append("")
    lines.append("```powershell")
    lines.append("python evaluate.py --repo . --retrieval hybrid")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def write_evaluation(
    path: Path,
    retrieval: dict[str, Any],
    baseline: dict[str, Any],
    reflected: dict[str, Any],
    llm_run: dict[str, Any] | None = None,
    retrieval_mode: str = "bm25",
    self_analysis: bool = True,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        render_evaluation_markdown(
            retrieval, baseline, reflected, llm_run, retrieval_mode, self_analysis
        ),
        encoding="utf-8",
    )
    json_path = path.with_suffix(".json")
    json_path.write_text(
        json.dumps(
            {
                "retrieval": retrieval,
                "baseline": baseline,
                "reflected": reflected,
                "llm_run": llm_run,
                "retrieval_mode": retrieval_mode,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
