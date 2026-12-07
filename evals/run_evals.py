"""Evaluation harness: run the full pipeline on benchmark questions and score it.

Metrics per question
  candidate_recall   share of known key papers found by the search step
  selection_recall   share of known key papers the Researcher agent selected
  grounding_rate     share of extracted numbers whose evidence quote appears in the paper
  citation_valid     every [n] in the review refers to a real source
  citation_coverage  share of selected papers the review actually cites
  repo_accuracy      official repo found correctly, for papers with a known official repo
  tokens / seconds   cost and latency

Usage:  python evals/run_evals.py [--in-process] [--only peft] [--max-papers 6]
Makes real LLM and API calls (roughly $0.30-1 per question with Claude Sonnet + Haiku).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import datetime
from pathlib import Path

from langchain_core.callbacks import UsageMetadataCallbackHandler

from research_assistant.agents.runner import initial_state, research_session, stream_until_pause

HERE = Path(__file__).parent


def score(case: dict, state: dict, seconds: float, usage: dict) -> dict:
    key = set(case["key_papers"])
    candidates = {c["paper_id"] for c in state.get("candidates", [])}
    selected = {p["paper_id"] for p in state.get("selected", [])}
    reports = {r["paper_id"]: r for r in state.get("code_reports", [])}
    repo_checks = [
        (reports[pid].get("official_repo") or "").lower() == repo.lower()
        for pid, repo in case.get("official_repos", {}).items() if pid in reports
    ]
    metrics = state.get("metrics", {})
    return {
        "id": case["id"],
        "candidate_recall": round(len(key & candidates) / len(key), 2),
        "selection_recall": round(len(key & selected) / len(key), 2),
        "grounding_rate": metrics.get("evidence_grounding_rate"),
        "citation_valid": metrics.get("citation_validity"),
        "citation_coverage": metrics.get("citation_coverage"),
        "repo_accuracy": round(sum(repo_checks) / len(repo_checks), 2) if repo_checks else None,
        "n_selected": len(selected),
        "n_full_text": metrics.get("n_full_text"),
        "tokens": sum(u.get("total_tokens", 0) for u in usage.values()),
        "seconds": round(seconds),
        "errors": len(state.get("errors", [])),
    }


async def main(args: argparse.Namespace) -> None:
    cases = [json.loads(line) for line in (HERE / "benchmark.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.only:
        cases = [c for c in cases if c["id"] in args.only]
    rows = []
    async with research_session(in_process=args.in_process) as graph:
        for case in cases:
            print(f"\n=== {case['id']}: {case['question']}")
            usage = UsageMetadataCallbackHandler()
            start = time.time()
            result = await stream_until_pause(
                graph, initial_state(case["question"], args.max_papers), f"eval-{case['id']}-{int(start)}",
                lambda ev: print(f"  [{ev['node']}] {ev['message'][:110]}"), callbacks=[usage],
            )
            rows.append(score(case, result["state"], time.time() - start, usage.usage_metadata))
            print(json.dumps(rows[-1]))

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    path = out / f"eval_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(rows, indent=2))

    cols = ["id", "candidate_recall", "selection_recall", "grounding_rate", "citation_valid",
            "citation_coverage", "repo_accuracy", "tokens", "seconds"]
    print("\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-process", action="store_true")
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--max-papers", type=int, default=6)
    asyncio.run(main(parser.parse_args()))
