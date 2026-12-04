"""Tool registry used by both the scripted plan and the optional ReAct loop.

Every action is recorded with its arguments, latency, observation summary and
the evidence it produced.  That trace is what makes the agent inspectable rather
than a black box.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .composer import Composer
from .config import Settings
from .corpus import RepoScanner
from .critic import Critic
from .llm import BaseLLM, LLMError, clean_llm_post, polish_prompt, revision_prompt
from .models import Chunk, Critique, Evidence, RepoOverview, RetrievalHit, ToolCall
from .retrieval import HybridRetriever
from .text import numbered_lines, redact_secrets, truncate


class EvidenceLedger:
    """Stable E1..En identifiers for everything the agent retrieved."""

    def __init__(self) -> None:
        self.items: list[Evidence] = []
        self._by_chunk: dict[str, Evidence] = {}

    def add(self, hit: RetrievalHit, query: str, tool: str) -> Evidence:
        existing = self._by_chunk.get(hit.chunk.id)
        if existing is not None:
            return existing
        item = Evidence(
            id=f"E{len(self.items) + 1}",
            chunk_id=hit.chunk.id,
            path=hit.chunk.path,
            heading=hit.chunk.heading,
            start_line=hit.chunk.start_line,
            end_line=hit.chunk.end_line,
            excerpt=truncate(hit.chunk.text, 700),
            score=round(hit.score, 6),
            query=query,
            tool=tool,
        )
        self.items.append(item)
        self._by_chunk[hit.chunk.id] = item
        return item

    def add_many(self, hits: list[RetrievalHit], query: str, tool: str) -> list[Evidence]:
        return [self.add(hit, query, tool) for hit in hits]

    def get(self, evidence_id: str) -> Evidence | None:
        return next((item for item in self.items if item.id == evidence_id), None)

    def all(self) -> list[Evidence]:
        return list(self.items)

    def text(self, ids: list[str] | None = None, max_chars: int = 12_000) -> str:
        selected = self.items if ids is None else [item for item in self.items if item.id in set(ids)]
        parts: list[str] = []
        used = 0
        for item in selected:
            block = f"[{item.id}] {item.citation}\n{item.excerpt}"
            if used + len(block) > max_chars:
                break
            parts.append(block)
            used += len(block)
        return "\n\n".join(parts)

    def to_markdown(self) -> str:
        lines = ["| ID | Source | Heading | Why it was retrieved |", "|---|---|---|---|"]
        for item in self.items:
            heading = item.heading.replace("|", "/") if item.heading else "—"
            lines.append(
                f"| {item.id} | `{item.path}:{item.start_line}-{item.end_line}` | {heading} | {item.query} |"
            )
        return "\n".join(lines)


@dataclass
class ToolResult:
    ok: bool
    data: dict[str, Any]
    summary: str
    evidence_ids: list[str] = field(default_factory=list)


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], ToolResult]


@dataclass
class ToolContext:
    settings: Settings
    scanner: RepoScanner
    retriever: HybridRetriever
    ledger: EvidenceLedger
    overview: RepoOverview
    composer: Composer
    critic: Critic
    chunks: list[Chunk]
    llm: BaseLLM | None = None
    brief: str = ""

    def critique(self, text: str) -> Critique:
        return self.critic.evaluate(
            text,
            evidence=self.ledger.all(),
            overview=self.overview,
            brief=self.brief,
        )


class ToolRegistry:
    def __init__(self, context: ToolContext):
        self.context = context
        self.calls: list[ToolCall] = []
        self._tools: dict[str, Tool] = {}
        self._register_defaults()

    # ------------------------------------------------------------- registry
    def _register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            }
            for tool in self._tools.values()
        ]

    def schemas_text(self) -> str:
        return json.dumps(self.schemas(), indent=2)

    def call(self, name: str, args: dict[str, Any] | None = None) -> ToolResult:
        args = args or {}
        tool = self._tools.get(name)
        if tool is None:
            result = ToolResult(False, {"error": f"Unknown tool '{name}'"}, f"Unknown tool '{name}'")
            self.calls.append(
                ToolCall(
                    step=len(self.calls) + 1,
                    tool=name,
                    args=args,
                    ok=False,
                    summary=result.summary,
                    latency_ms=0,
                )
            )
            return result
        started = time.perf_counter()
        try:
            result = tool.handler(args)
        except Exception as exc:  # a tool failure should be observable, not fatal
            result = ToolResult(False, {"error": str(exc)}, f"{name} failed: {exc}")
        latency = int((time.perf_counter() - started) * 1000)
        self.calls.append(
            ToolCall(
                step=len(self.calls) + 1,
                tool=name,
                args=args,
                ok=result.ok,
                summary=result.summary,
                latency_ms=latency,
                evidence_ids=result.evidence_ids,
                observation=_observation_for(result),
            )
        )
        return result

    # -------------------------------------------------------------- handlers
    def _register_defaults(self) -> None:
        ctx = self.context
        self._register(
            Tool(
                name="repo_overview",
                description="Summarise the repository: file counts, lines of code, languages, dependencies, entrypoints and git history.",
                parameters={"type": "object", "properties": {}},
                handler=self._repo_overview,
            )
        )
        self._register(
            Tool(
                name="list_files",
                description="List repository files, optionally filtered by glob pattern or kind (code, docs, config, test, context).",
                parameters={
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string", "description": "Glob such as 'repopost/*.py'."},
                        "kind": {"type": "string", "description": "code|docs|config|test|context"},
                        "limit": {"type": "integer", "default": 60},
                    },
                },
                handler=self._list_files,
            )
        )
        self._register(
            Tool(
                name="read_file",
                description="Read a text file from the repository with line numbers. Secrets are redacted.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer", "default": 1},
                        "end_line": {"type": "integer", "description": "Optional inclusive end line."},
                        "max_chars": {"type": "integer", "default": 12000},
                    },
                    "required": ["path"],
                },
                handler=self._read_file,
            )
        )
        self._register(
            Tool(
                name="search_repo",
                description="Hybrid retrieval over the indexed repository. Returns evidence with stable IDs, file paths and line ranges.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "k": {"type": "integer", "default": 6},
                        "kind": {"type": "string", "description": "Optional kind filter."},
                    },
                    "required": ["query"],
                },
                handler=self._search_repo,
            )
        )
        knowledge_description = (
            "Retrieve curated build context: AI Academy @ Ciklum, the capstone brief, "
            "Module 4 lecture notes and the predecessor RAG chatbot."
            if getattr(self.context.composer, "self_analysis", True)
            else "Retrieve curated context files from the repository's corpus/context directory."
        )
        self._register(
            Tool(
                name="knowledge_lookup",
                description=knowledge_description,
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "k": {"type": "integer", "default": 5},
                    },
                    "required": ["query"],
                },
                handler=self._knowledge_lookup,
            )
        )
        self._register(
            Tool(
                name="git_history",
                description="Return the repository's recent commits, branch, remote and dirty-file count.",
                parameters={"type": "object", "properties": {}},
                handler=self._git_history,
            )
        )
        self._register(
            Tool(
                name="find_pattern",
                description="Regex search across indexed text files; useful for locating a symbol or configuration value.",
                parameters={
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "max_results": {"type": "integer", "default": 30},
                    },
                    "required": ["pattern"],
                },
                handler=self._find_pattern,
            )
        )
        self._register(
            Tool(
                name="draft_post",
                description="Compose a grounded LinkedIn draft from the evidence collected so far.",
                parameters={
                    "type": "object",
                    "properties": {
                        "angle": {"type": "string", "description": "technical|learning|launch"},
                        "include_context": {"type": "boolean", "default": False},
                    },
                },
                handler=self._draft_post,
            )
        )
        self._register(
            Tool(
                name="score_post",
                description="Score a post against the 100-point rubric and return issues, strengths and evidence coverage.",
                parameters={
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                },
                handler=self._score_post,
            )
        )
        self._register(
            Tool(
                name="revise_post",
                description="Apply targeted fixes for the issues found by score_post, then re-score.",
                parameters={
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "angle": {"type": "string", "default": "technical"},
                    },
                    "required": ["text"],
                },
                handler=self._revise_post,
            )
        )
        self._register(
            Tool(
                name="save_post",
                description="Save the final post under reports/ (markdown or plain text).",
                parameters={
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "filename": {"type": "string", "default": "linkedin_post.md"},
                    },
                    "required": ["text"],
                },
                handler=self._save_post,
            )
        )
        if ctx.llm is not None:
            self._register(
                Tool(
                    name="polish_post",
                    description="Use the configured LLM to improve the voice of a grounded draft without changing its facts.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "text": {"type": "string"},
                            "angle": {"type": "string", "default": "technical"},
                        },
                        "required": ["text"],
                    },
                    handler=self._polish_post,
                )
            )
            self._register(
                Tool(
                    name="llm_revise_post",
                    description="Use the configured LLM to fix the issues in a critique, then re-score the result.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "text": {"type": "string"},
                            "critique": {"type": "object"},
                            "angle": {"type": "string", "default": "technical"},
                        },
                        "required": ["text", "critique"],
                    },
                    handler=self._llm_revise_post,
                )
            )

    # ------------------------------------------------------------------ impl
    def _repo_overview(self, args: dict[str, Any]) -> ToolResult:
        data = self.context.overview.to_dict()
        data["chunks_indexed"] = len(self.context.chunks)
        data["tools_available"] = len(self._tools)
        summary = (
            f"{data['files']} files, {data['loc']} lines "
            f"({data['code_loc']} code/test), {data['chunks_indexed']} chunks, "
            f"{len(data['dependencies'])} dependencies"
        )
        return ToolResult(True, data, summary)

    def _list_files(self, args: dict[str, Any]) -> ToolResult:
        from fnmatch import fnmatch

        pattern = args.get("pattern") or "*"
        kind = args.get("kind")
        limit = int(args.get("limit") or 60)
        rows = []
        for info in self.context.scanner.files:
            if kind and info.kind != kind:
                continue
            if not fnmatch(info.path, pattern):
                continue
            rows.append({"path": info.path, "kind": info.kind, "lines": info.lines})
            if len(rows) >= limit:
                break
        summary = f"{len(rows)} file(s) matched pattern '{pattern}'"
        return ToolResult(True, {"files": rows}, summary)

    def _read_file(self, args: dict[str, Any]) -> ToolResult:
        path = str(args.get("path") or "")
        start = max(1, int(args.get("start_line") or 1))
        end = args.get("end_line")
        max_chars = int(args.get("max_chars") or 12_000)
        text = self.context.scanner.read(path, max_chars=max_chars)
        lines = text.splitlines()
        selected = lines[start - 1 : int(end) if end else None]
        content = numbered_lines("\n".join(selected), start=start)
        summary = f"Read {path} lines {start}-{start + len(selected) - 1} ({len(selected)} lines)"
        return ToolResult(True, {"path": path, "start_line": start, "content": content}, summary)

    def _search_repo(self, args: dict[str, Any]) -> ToolResult:
        query = str(args.get("query") or "").strip()
        k = int(args.get("k") or self.context.settings.top_k)
        kind = args.get("kind")
        hits = self.context.retriever.search(query, k=k, kind=kind)
        evidence = self.context.ledger.add_many(hits, query, "search_repo")
        data = {
            "query": query,
            "hits": [hit.to_dict() for hit in hits],
            "evidence": [item.to_dict() for item in evidence],
        }
        summary = f"{len(hits)} hit(s) for '{truncate(query, 70)}'"
        return ToolResult(True, data, summary, [item.id for item in evidence])

    def _knowledge_lookup(self, args: dict[str, Any]) -> ToolResult:
        query = str(args.get("query") or "").strip()
        k = int(args.get("k") or 5)
        hits = self.context.retriever.search(query, k=k, kind="context")
        fallback = False
        if not hits:
            hits = self.context.retriever.search(query, k=k)
            fallback = True
        evidence = self.context.ledger.add_many(hits, query, "knowledge_lookup")
        data = {
            "query": query,
            "fallback_to_all": fallback,
            "hits": [hit.to_dict() for hit in hits],
            "evidence": [item.to_dict() for item in evidence],
        }
        summary = f"{len(hits)} context hit(s) for '{truncate(query, 70)}'"
        return ToolResult(True, data, summary, [item.id for item in evidence])

    def _git_history(self, args: dict[str, Any]) -> ToolResult:
        data = self.context.overview.git
        if not data.get("available"):
            return ToolResult(True, {"available": False}, "No git history available")
        summary = (
            f"{data.get('commit_count', 0)} commits on '{data.get('branch') or 'detached'}'"
            f" ({data.get('dirty_files', 0)} dirty files)"
        )
        return ToolResult(True, data, summary)

    def _find_pattern(self, args: dict[str, Any]) -> ToolResult:
        pattern = str(args.get("pattern") or "")
        max_results = int(args.get("max_results") or 30)
        results = self.context.scanner.find(pattern, max_results=max_results)
        summary = f"{len(results)} match(es) for /{pattern}/"
        return ToolResult(True, {"pattern": pattern, "matches": results}, summary)

    def _draft_post(self, args: dict[str, Any]) -> ToolResult:
        angle = str(args.get("angle") or "technical")
        include_context = bool(args.get("include_context", False))
        text, used_ids = self.context.composer.compose(
            overview=self.context.overview,
            evidence=self.context.ledger.all(),
            angle=angle,
            include_context=include_context,
        )
        summary = f"Drafted {len(text)} chars using {len(used_ids)} evidence item(s)"
        return ToolResult(
            True,
            {"text": text, "angle": angle, "evidence_ids": used_ids},
            summary,
            used_ids,
        )

    def _score_post(self, args: dict[str, Any]) -> ToolResult:
        text = str(args.get("text") or "")
        critique = self.context.critique(text)
        summary = (
            f"Rubric {critique.total}/100, {len(critique.issues)} issue(s), "
            f"evidence coverage {critique.evidence_coverage:.0%}"
        )
        return ToolResult(True, critique.to_dict(), summary)

    def _revise_post(self, args: dict[str, Any]) -> ToolResult:
        text = str(args.get("text") or "")
        angle = str(args.get("angle") or "technical")
        critique = self.context.critique(text)
        revised, used_ids = self.context.composer.revise(
            text=text,
            critique=critique,
            overview=self.context.overview,
            evidence=self.context.ledger.all(),
            angle=angle,
        )
        new_critique = self.context.critique(revised)
        data = {
            "text": revised,
            "before": critique.to_dict(),
            "after": new_critique.to_dict(),
            "evidence_ids": used_ids,
        }
        summary = (
            f"Revised {critique.total} -> {new_critique.total}/100 "
            f"({len(critique.issues)} -> {len(new_critique.issues)} issues)"
        )
        return ToolResult(True, data, summary, used_ids)

    def _polish_post(self, args: dict[str, Any]) -> ToolResult:
        if self.context.llm is None:
            raise LLMError("No LLM is configured")
        text = str(args.get("text") or "")
        angle = str(args.get("angle") or "technical")
        system, user = polish_prompt(
            draft=text,
            evidence_text=self.context.ledger.text(max_chars=12_000),
            overview_summary=json.dumps(self.context.overview.to_dict(), ensure_ascii=False)[:4_000],
            angle=angle,
            min_chars=self.context.settings.target_min_chars,
            max_chars=self.context.settings.target_max_chars,
            self_analysis=getattr(self.context.composer, "self_analysis", True),
        )
        response = self.context.llm.complete(system, user)
        polished = clean_llm_post(response.text)
        if not polished:
            return ToolResult(False, {"error": "LLM returned an empty post"}, "LLM polish returned no text")
        summary = f"Polished with {response.provider}/{response.model} in {response.latency_s:.1f}s"
        return ToolResult(True, {"text": polished, "provider": response.provider, "model": response.model}, summary)

    def _llm_revise_post(self, args: dict[str, Any]) -> ToolResult:
        if self.context.llm is None:
            raise LLMError("No LLM is configured")
        text = str(args.get("text") or "")
        angle = str(args.get("angle") or "technical")
        critique = args.get("critique") or self.context.critique(text).to_dict()
        system, user = revision_prompt(
            post=text,
            critique=critique,
            evidence_text=self.context.ledger.text(max_chars=12_000),
            angle=angle,
            min_chars=self.context.settings.target_min_chars,
            max_chars=self.context.settings.target_max_chars,
        )
        response = self.context.llm.complete(system, user)
        revised = clean_llm_post(response.text)
        if not revised:
            return ToolResult(False, {"error": "LLM returned an empty post"}, "LLM revision returned no text")
        new_critique = self.context.critique(revised)
        data = {
            "text": revised,
            "before": critique,
            "after": new_critique.to_dict(),
            "provider": response.provider,
            "model": response.model,
        }
        summary = (
            f"LLM revision with {response.provider}/{response.model}: "
            f"{critique.get('total', '?')} -> {new_critique.total}/100 in {response.latency_s:.1f}s"
        )
        return ToolResult(True, data, summary)

    def _save_post(self, args: dict[str, Any]) -> ToolResult:
        text = str(args.get("text") or "")
        filename = str(args.get("filename") or "linkedin_post.md")
        path = self._safe_output_path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text.rstrip() + "\n", encoding="utf-8")
        summary = f"Saved {len(text)} chars to {path}"
        return ToolResult(True, {"path": str(path), "chars": len(text)}, summary)

    def _safe_output_path(self, filename: str) -> Path:
        candidate = Path(filename)
        if candidate.is_absolute():
            raise ValueError("Output filename must be relative to reports/")
        target = (self.context.settings.reports_dir / candidate).resolve()
        try:
            target.relative_to(self.context.settings.reports_dir.resolve())
        except ValueError as exc:
            raise ValueError("Output must stay inside reports/") from exc
        if target.suffix.lower() not in {".md", ".txt"}:
            raise ValueError("Output must be .md or .txt")
        return target


def _observation_for(result: ToolResult) -> dict[str, Any]:
    """Keep the trace readable: no giant file bodies in the JSON report."""

    data = result.data
    if "content" in data:
        return {"path": data.get("path"), "start_line": data.get("start_line"), "preview": truncate(str(data["content"]), 800)}
    if "hits" in data:
        return {
            "query": data.get("query"),
            "hits": [
                {
                    "path": hit.get("path"),
                    "heading": hit.get("heading"),
                    "score": hit.get("score"),
                }
                for hit in data["hits"][:6]
            ],
        }
    return {"preview": truncate(json.dumps(data, ensure_ascii=False), 1200)}
