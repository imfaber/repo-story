"""Shared fixtures for the RepoStory tests."""

from __future__ import annotations

from pathlib import Path

from repopost.config import Settings
from repopost.models import Chunk, Evidence, RepoOverview

REPO_ROOT = Path(__file__).resolve().parents[1]


def make_chunk(chunk_id: str, path: str, heading: str, text: str) -> Chunk:
    return Chunk(
        id=chunk_id,
        path=path,
        kind="code",
        heading=heading,
        start_line=1,
        end_line=10,
        text=text,
        contextual_text=f"{path} :: {heading}\n{text}",
        language="Python",
    )


CHUNKS = [
    make_chunk(
        "c1",
        "repopost/retrieval.py",
        "class HybridRetriever",
        "Hybrid retrieval fuses BM25 and dense embeddings with reciprocal rank fusion.",
    ),
    make_chunk(
        "c2",
        "repopost/critic.py",
        "class Critic",
        "The critic scores grounding, relevance and completeness against a rubric.",
    ),
    make_chunk(
        "c3",
        "corpus/context/predecessor_rag_chatbot.md",
        "Results",
        "The predecessor RAG chatbot answered five questions over 88 chunks.",
    ),
    make_chunk(
        "c4",
        "docs/cooking.md",
        "Bread",
        "Mix flour and water, then bake the dough until the crust is golden.",
    ),
]


def make_settings(root: Path | None = None) -> Settings:
    root = (root or REPO_ROOT).resolve()
    return Settings(
        repo_root=root,
        index_dir=root / "data" / "index",
        reports_dir=root / "reports",
        context_dir=root / "corpus" / "context",
        retrieval_mode="bm25",
        llm_provider="none",
    )


def make_evidence(
    evidence_id: str = "E1",
    excerpt: str = "",
    path: str = "repopost/agent.py",
    heading: str = "class RepoStoryAgent",
) -> Evidence:
    return Evidence(
        id=evidence_id,
        chunk_id=f"chunk-{evidence_id}",
        path=path,
        heading=heading,
        start_line=1,
        end_line=20,
        excerpt=excerpt,
        score=0.5,
        query="test query",
        tool="search_repo",
    )


def context_evidence() -> list[Evidence]:
    return [
        make_evidence(
            "E1",
            "This is the final capstone of the AI Academy Engineering Track at Ciklum. "
            "It builds on the Module 4 RAG chatbot, which turned 78 lecture pages into "
            "88 chunks with BGE embeddings, ChromaDB and hybrid retrieval.",
            path="corpus/context/ai_academy_ciklum.md",
            heading="The programme",
        ),
        make_evidence(
            "E2",
            "RepoStory scans a codebase, retrieves evidence with BM25 and dense "
            "embeddings fused by reciprocal rank fusion, drafts a post, scores it "
            "against a 100-point rubric, and revises it. The tool registry exposes "
            "11 tools.",
            path="repopost/agent.py",
            heading="class RepoStoryAgent",
        ),
        make_evidence(
            "E3",
            "The structure-aware index splits Markdown by heading and Python by AST "
            "node. The critic checks grounding, relevance, completeness, clarity, "
            "format and professionalism.",
            path="repopost/corpus.py",
            heading="class Chunker",
        ),
    ]


def make_overview() -> RepoOverview:
    return RepoOverview(
        root=str(REPO_ROOT),
        files=19,
        by_kind={"code": 15, "context": 3, "docs": 1},
        by_language={"Python": 15},
        loc=5000,
        code_loc=4800,
        dependencies=[],
        entrypoints=["agent.py", "evaluate.py"],
        chunks_indexed=314,
        tools_available=11,
        retrieval_mode="bm25",
        retrieval_hit1=0.71,
        retrieval_hit3=0.86,
        retrieval_hit5=0.93,
        retrieval_mrr=0.79,
        retrieval_cases=14,
    )
