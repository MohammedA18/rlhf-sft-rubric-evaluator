"""AI Terminal Bench & Compact Benching across SWE, Agentic AI, STEM, and CUDA."""

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class BenchmarkTask:
    """Compact benchmark task across terminal, SWE, scientific, engineering, or CUDA domains."""

    task_id: str
    domain: str  # mechanical, aerospace, scientific_computing, physics_math, cuda, swe, agentic_ai
    expected_value: float
    observed_value: float
    tolerance: float
    terminal_exit_code: int
    max_steps: int
    steps_taken: int


def evaluate_task(task: BenchmarkTask) -> Dict[str, object]:
    """Verify numerical/engineering tolerance, terminal exit status, and step budget."""
    numerical_ok = abs(task.expected_value - task.observed_value) <= task.tolerance
    exit_ok = task.terminal_exit_code == 0
    budget_ok = task.steps_taken <= task.max_steps
    passed = numerical_ok and exit_ok and budget_ok
    return {
        "task_id": task.task_id,
        "domain": task.domain,
        "passed": passed,
        "numerical_ok": numerical_ok,
        "exit_ok": exit_ok,
        "budget_ok": budget_ok,
    }


def evaluate_compact_suite(tasks: List[BenchmarkTask]) -> Dict[str, object]:
    """Run compact benching across domains and report pass@1 and per-domain accuracy."""
    if not tasks:
        return {"total_tasks": 0, "pass_rate": 0.0, "domains": {}}

    results = [evaluate_task(t) for t in tasks]
    domain_stats: Dict[str, Dict[str, int]] = {}
    for res in results:
        d = str(res["domain"])
        bucket = domain_stats.setdefault(d, {"passed": 0, "total": 0})
        bucket["total"] += 1
        if res["passed"]:
            bucket["passed"] += 1

    passed_total = sum(1 for r in results if r["passed"])
    return {
        "total_tasks": len(results),
        "passed_tasks": passed_total,
        "pass_rate": round(passed_total / len(results), 4),
        "domains": domain_stats,
        "results": results,
    }
