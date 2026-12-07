"""Command line: ra-research "your research question" [--in-process] [--approve]"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging

from research_assistant.agents.runner import (
    initial_state,
    new_job_id,
    research_session,
    resume,
    save_outputs,
    stream_until_pause,
)


def _print_event(ev: dict) -> None:
    print(f"[{ev['node']:>12}] {ev['message']}")


async def _main(args: argparse.Namespace) -> None:
    job_id = new_job_id()
    async with research_session(in_process=args.in_process) as graph:
        state = initial_state(args.question, args.max_papers, args.year_from, require_approval=args.approve)
        result = await stream_until_pause(graph, state, job_id, _print_event)
        while result["status"] == "awaiting_approval":
            selected = result["interrupt"]["selected"]
            print("\nProposed papers:")
            for i, p in enumerate(selected, 1):
                print(f"  {i}. {p['title']} ({p['year']}) — {p['paper_id']}")
            answer = input("\nPress Enter to approve, or type paper numbers to keep (e.g. 1,3,4): ").strip()
            ids = [selected[int(x) - 1]["paper_id"] for x in answer.split(",") if x.strip().isdigit()] if answer else []
            result = await resume(graph, {"paper_ids": ids}, job_id, _print_event)
        out = save_outputs(result["state"], job_id)
    print(f"\nDone. Review: {out / 'review.md'}")
    print("Metrics:", json.dumps(result["state"].get("metrics", {}), indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomous research assistant")
    parser.add_argument("question")
    parser.add_argument("--max-papers", type=int, default=None)
    parser.add_argument("--year-from", type=int, default=None)
    parser.add_argument("--approve", action="store_true", help="Review the paper selection before analysis")
    parser.add_argument("--in-process", action="store_true",
                        help="Run the MCP servers inside this process (no need to start them separately)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    try:
        asyncio.run(_main(args))
    except KeyboardInterrupt:
        raise
    except BaseException as exc:  # show the real cause, not "unhandled errors in a TaskGroup"
        from research_assistant.errors import describe_error

        raise SystemExit(f"\nError: {describe_error(exc)}") from exc


if __name__ == "__main__":
    main()
