"""CLI runner for AI Terminal Bench, Compact Benching, Relay Bench, and SSE Rubrics."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from .relay_bench import RelayTurn, evaluate_relay_chain
from .rubrics import build_sse_rubric, grade_sse_rubric
from .terminal_bench import BenchmarkTask, evaluate_compact_suite


def run_benchmark(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Execute terminal/compact suite, SSE rubric grading, and relay bench checks."""
    tasks = [BenchmarkTask(**t) for t in payload["compact_tasks"]]
    compact_report = evaluate_compact_suite(tasks)

    rubric_checks = build_sse_rubric(payload["sse_rubric_checks"])
    rubric_report = grade_sse_rubric(rubric_checks)

    relay_turns = [RelayTurn(**r) for r in payload["relay_turns"]]
    relay_report = evaluate_relay_chain(relay_turns)

    return {
        "compact_bench": compact_report,
        "sse_rubric": rubric_report,
        "relay_bench": relay_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AI Terminal & Compact Bench Suite.")
    parser.add_argument("--input", required=True, help="Path to compact benchmark JSON.")
    args = parser.parse_args()
    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    print(json.dumps(run_benchmark(data), indent=2))


if __name__ == "__main__":
    main()
