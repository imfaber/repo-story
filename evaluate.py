"""Evaluation CLI for RepoStory.

Runs labelled retrieval queries and three post angles with reflection off/on,
then writes ``reports/evaluation.md`` and ``reports/evaluation.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from repopost.agent import RepoStoryAgent
from repopost.config import Settings
from repopost.evaluation import (
    RETRIEVAL_CASES,
    evaluate_posts,
    evaluate_retrieval,
    write_evaluation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RepoStory retrieval and reflection.")
    parser.add_argument("--repo", default=".", help="Repository to evaluate.")
    parser.add_argument("--retrieval", default="auto", choices=["auto", "bm25", "dense", "hybrid"])
    parser.add_argument("--k", type=int, default=5, help="Top-k for retrieval metrics.")
    parser.add_argument("--angles", default="technical,learning,launch")
    parser.add_argument("--out", default="reports/evaluation.md")
    parser.add_argument("--with-llm", action="store_true", help="Also run one LLM-assisted post.")
    parser.add_argument("--provider", default="auto", choices=["auto", "openai", "ollama", "template", "none"])
    parser.add_argument("--model", help="Override the LLM model.")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--verbose", action="store_true")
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
    if args.model:
        settings.llm_model = args.model
        settings.ollama_model = args.model
    angles = tuple(item.strip() for item in args.angles.split(",") if item.strip())

    # The evaluation is deterministic by design.  Only build an LLM when the
    # caller explicitly asks for the assisted comparison, so the default run
    # does not depend on Ollama or an API key being present.
    provider = args.provider
    if not args.with_llm:
        provider = "none"

    if not args.quiet:
        print("Building the agent and index...")
    try:
        agent = RepoStoryAgent(
            settings,
            provider=provider,
            retrieval_mode=args.retrieval,
            allow_download=args.allow_download,
            mode="scripted",
        )
    except Exception as exc:
        print(f"Error while preparing the agent: {exc}", file=sys.stderr)
        return 1

    if not args.quiet:
        print(agent.summary())
        if agent.self_analysis:
            print(f"Retrieval evaluation: {len(RETRIEVAL_CASES)} queries...")
        else:
            print("Retrieval evaluation skipped: the labelled queries describe RepoStory's own files.")
    if agent.self_analysis:
        retrieval = evaluate_retrieval(agent.retriever, RETRIEVAL_CASES, k=args.k)
        if not args.quiet:
            print(
                f"  hit@1={retrieval['hit@1']:.0%}  hit@3={retrieval['hit@3']:.0%}  "
                f"hit@5={retrieval['hit@5']:.0%}  mrr={retrieval['mrr']:.3f}"
            )
    else:
        retrieval = {
            "cases": 0,
            "rows": [],
            "hit@1": None,
            "hit@3": None,
            "hit@5": None,
            "mrr": None,
        }
    if not args.quiet:
        print("Post evaluation: reflection off...")
    baseline = evaluate_posts(agent, angles=angles, reflect=False, mode="scripted")
    if not args.quiet:
        print(f"  average {baseline['avg_final']}/100")
        print("Post evaluation: reflection on...")
    reflected = evaluate_posts(agent, angles=angles, reflect=True, mode="scripted")
    if not args.quiet:
        print(f"  average {reflected['avg_final']}/100 ({reflected['avg_delta']:+.1f} vs first draft)")

    llm_run = None
    if args.with_llm:
        if not args.quiet:
            print("LLM-assisted run (technical angle)...")
        result = agent.run(angle="technical", reflect=True, mode="assisted", persist=False)
        llm_run = {
            "mode": result.mode,
            "provider": result.provider,
            "score": result.drafts[-1].critique.total,
            "drafts": len(result.drafts),
            "duration_s": round(result.duration_s, 1),
        }
        if not args.quiet:
            print(f"  {llm_run['score']}/100 in {llm_run['duration_s']}s")

    from pathlib import Path

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = settings.repo_root / out_path
    write_evaluation(
        out_path,
        retrieval,
        baseline,
        reflected,
        llm_run=llm_run,
        retrieval_mode=agent.retriever.mode,
        self_analysis=agent.self_analysis,
    )
    if not args.quiet:
        print()
        print(f"Retrieval mode: {agent.retriever.mode}")
        print(f"Report: {out_path}")
        print(f"JSON:   {out_path.with_suffix('.json')}")
    else:
        print(json.dumps({"report": str(out_path), "retrieval": retrieval["mrr"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
