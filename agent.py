"""RepoStory CLI — analyse a repository and generate a grounded LinkedIn post."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from repopost.agent import RepoStoryAgent
from repopost.config import VERSION, Settings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RepoStory: a self-reflective repository-to-LinkedIn agent."
    )
    parser.add_argument("--repo", default=".", help="Repository to analyse (default: current directory).")
    parser.add_argument("--out", default="reports/linkedin_post.md", help="Where to save the final post.")
    parser.add_argument("--report", default="reports/run_latest.md", help="Where to save the run report.")
    parser.add_argument(
        "--provider",
        default="auto",
        choices=["auto", "openai", "ollama", "template", "none"],
        help="LLM provider (default: auto; template/none forces deterministic mode).",
    )
    parser.add_argument("--model", help="Override the LLM model (e.g. qwen2.5:7b or gpt-4o-mini).")
    parser.add_argument(
        "--retrieval",
        default="auto",
        choices=["auto", "bm25", "dense", "hybrid"],
        help="Retrieval mode (default: auto; falls back to BM25 if dense is unavailable).",
    )
    parser.add_argument(
        "--angle",
        default="technical",
        choices=["technical", "learning", "launch"],
        help="Narrative angle for the post.",
    )
    parser.add_argument(
        "--mode",
        default="auto",
        choices=["auto", "scripted", "assisted", "react"],
        help="Agent mode (auto = assisted when an LLM is reachable).",
    )
    parser.add_argument("--no-reflect", action="store_true", help="Disable the critique/revision loop.")
    parser.add_argument("--deep", action="store_true", help="Add one LLM revision call after deterministic reflection.")
    parser.add_argument("--top-k", type=int, help="Evidence chunks per search.")
    parser.add_argument("--allow-download", action="store_true", help="Allow downloading the embedding model.")
    parser.add_argument("--quiet", action="store_true", help="Only print the final paths and score.")
    parser.add_argument("--json", action="store_true", help="Print a compact JSON summary.")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser.parse_args()


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    settings = Settings.load(args.repo)
    if args.top_k:
        settings.top_k = args.top_k
    if args.model:
        settings.llm_model = args.model
        settings.ollama_model = args.model

    if not args.quiet:
        print(f"RepoStory v{VERSION}")
        print(f"Repository: {settings.repo_root}")
        print("Indexing repository and loading retrieval...")

    try:
        agent = RepoStoryAgent(
            settings,
            provider=args.provider,
            retrieval_mode=args.retrieval,
            allow_download=args.allow_download,
            mode=args.mode,
        )
    except Exception as exc:
        print(f"Error while preparing the agent: {exc}", file=sys.stderr)
        return 1

    if not args.quiet:
        print(agent.summary())
        if agent.llm_notes:
            for note in agent.llm_notes:
                print(f"  note: {note}")
        print("Running the agent loop...")

    try:
        result = agent.run(
            angle=args.angle,
            reflect=not args.no_reflect,
            mode=args.mode,
            out_path=args.out,
            report_path=args.report,
            persist=True,
            deep=args.deep,
        )
    except Exception as exc:
        print(f"Error while running the agent: {exc}", file=sys.stderr)
        return 1

    if not args.quiet:
        print()
        print("Tool trace:")
        for call in result.tool_calls:
            mark = "ok" if call.ok else "ERR"
            print(f"  [{call.step:02d}] {mark:3} {call.tool:18} {call.summary}")
        print()
        print("Drafts:")
        for draft in result.drafts:
            print(
                f"  v{draft.version}  {draft.critique.total:3}/100  "
                f"{len(draft.critique.issues):2} issue(s)  {draft.strategy}"
            )
        print()
        print(f"Final score: {result.drafts[-1].critique.total}/100")
        print(f"Post:   {result.output_path}")
        print(f"Report: {result.report_path}")
        print(f"Time:   {result.duration_s:.1f}s")

    if args.json:
        summary = {
            "post_path": result.output_path,
            "report_path": result.report_path,
            "score": result.drafts[-1].critique.total,
            "mode": result.mode,
            "provider": result.provider,
            "retrieval": result.retrieval.get("mode"),
            "tool_calls": len(result.tool_calls),
            "evidence": len(result.evidence),
            "duration_s": round(result.duration_s, 2),
        }
        print(json.dumps(summary, ensure_ascii=False))
    elif args.quiet:
        print(result.output_path)
        print(result.report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
