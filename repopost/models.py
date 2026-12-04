"""Typed records shared by the agent, tools, critic and report writer."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Chunk:
    id: str
    path: str
    kind: str
    heading: str
    start_line: int
    end_line: int
    text: str
    contextual_text: str
    language: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        return cls(**data)

    @property
    def citation(self) -> str:
        heading = f" :: {self.heading}" if self.heading else ""
        return f"{self.path}:{self.start_line}-{self.end_line}{heading}"


@dataclass
class RetrievalHit:
    chunk: Chunk
    score: float = 0.0
    sparse_rank: int | None = None
    dense_rank: int | None = None
    sparse_score: float = 0.0
    dense_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.id,
            "citation": self.chunk.citation,
            "path": self.chunk.path,
            "heading": self.chunk.heading,
            "start_line": self.chunk.start_line,
            "end_line": self.chunk.end_line,
            "score": round(self.score, 6),
            "sparse_rank": self.sparse_rank,
            "dense_rank": self.dense_rank,
            "sparse_score": round(self.sparse_score, 4),
            "dense_score": round(self.dense_score, 4),
            "preview": self.chunk.text[:320].replace("\n", " "),
        }


@dataclass
class Evidence:
    id: str
    chunk_id: str
    path: str
    heading: str
    start_line: int
    end_line: int
    excerpt: str
    score: float
    query: str
    tool: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def citation(self) -> str:
        heading = f" :: {self.heading}" if self.heading else ""
        return f"{self.path}:{self.start_line}-{self.end_line}{heading}"


@dataclass
class ToolCall:
    step: int
    tool: str
    args: dict[str, Any]
    ok: bool
    summary: str
    latency_ms: int
    evidence_ids: list[str] = field(default_factory=list)
    observation: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CritiqueIssue:
    code: str
    dimension: str
    severity: str  # high | medium | low
    message: str
    fix: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Critique:
    total: int
    scores: dict[str, int]
    issues: list[CritiqueIssue]
    strengths: list[str]
    evidence_coverage: float
    supported_claims: list[str] = field(default_factory=list)
    unsupported_claims: list[str] = field(default_factory=list)
    notes: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "scores": self.scores,
            "issues": [issue.to_dict() for issue in self.issues],
            "strengths": self.strengths,
            "evidence_coverage": round(self.evidence_coverage, 3),
            "supported_claims": self.supported_claims,
            "unsupported_claims": self.unsupported_claims,
            "notes": self.notes,
        }

    @property
    def high_issues(self) -> list[CritiqueIssue]:
        return [issue for issue in self.issues if issue.severity == "high"]

    def passed(self, threshold: int = 82) -> bool:
        return self.total >= threshold and not self.high_issues


@dataclass
class Draft:
    version: int
    text: str
    critique: Critique
    evidence_ids: list[str] = field(default_factory=list)
    strategy: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "text": self.text,
            "critique": self.critique.to_dict(),
            "evidence_ids": self.evidence_ids,
            "strategy": self.strategy,
        }


@dataclass
class RepoOverview:
    root: str
    files: int = 0
    by_kind: dict[str, int] = field(default_factory=dict)
    by_language: dict[str, int] = field(default_factory=dict)
    loc: int = 0
    code_loc: int = 0
    top_dirs: list[dict[str, Any]] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)
    entrypoints: list[str] = field(default_factory=list)
    git: dict[str, Any] = field(default_factory=dict)
    secret_findings: int = 0
    skipped: dict[str, int] = field(default_factory=dict)
    chunks_indexed: int = 0
    tools_available: int = 0
    retrieval_mode: str = ""
    retrieval_hit1: float | None = None
    retrieval_hit3: float | None = None
    retrieval_hit5: float | None = None
    retrieval_mrr: float | None = None
    retrieval_cases: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RunResult:
    repo: str
    project_name: str
    provider: str
    retrieval: dict[str, Any]
    post: str
    drafts: list[Draft]
    tool_calls: list[ToolCall]
    evidence: list[Evidence]
    overview: RepoOverview
    output_path: str
    report_path: str
    started_at: str
    duration_s: float
    mode: str = "offline"
    self_analysis: bool = True
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo": self.repo,
            "project_name": self.project_name,
            "self_analysis": self.self_analysis,
            "provider": self.provider,
            "retrieval": self.retrieval,
            "post": self.post,
            "drafts": [draft.to_dict() for draft in self.drafts],
            "tool_calls": [call.to_dict() for call in self.tool_calls],
            "evidence": [item.to_dict() for item in self.evidence],
            "overview": self.overview.to_dict(),
            "output_path": self.output_path,
            "report_path": self.report_path,
            "started_at": self.started_at,
            "duration_s": round(self.duration_s, 2),
            "mode": self.mode,
            "notes": self.notes,
        }
