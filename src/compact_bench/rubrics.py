"""SSE Rubrics Builder & multi-tier verification for SWE, STEM, and Agentic AI tasks."""

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class SSERubricCheck:
    """Deterministic Senior Software / STEM Evaluation rubric check."""

    check_id: str
    dimension: str  # correctness, edge_cases, complexity, domain_physics, security
    weight: float
    passed: bool
    critical: bool = False


def build_sse_rubric(checks: List[Dict[str, object]]) -> List[SSERubricCheck]:
    """Construct validated SSE rubric checks from structured configuration."""
    rubric: List[SSERubricCheck] = []
    for item in checks:
        weight = float(item["weight"])
        if weight <= 0:
            raise ValueError(f"Rubric check '{item['check_id']}' must have positive weight.")
        rubric.append(
            SSERubricCheck(
                check_id=str(item["check_id"]),
                dimension=str(item["dimension"]),
                weight=weight,
                passed=bool(item["passed"]),
                critical=bool(item.get("critical", False)),
            )
        )
    if not rubric:
        raise ValueError("SSE rubric must include at least one check.")
    return rubric


def grade_sse_rubric(checks: List[SSERubricCheck], pass_threshold: float = 0.85) -> Dict[str, object]:
    """Score an SSE rubric while enforcing critical technical/scientific gates."""
    total_weight = sum(c.weight for c in checks)
    earned_weight = sum(c.weight for c in checks if c.passed)
    critical_failures = [c.check_id for c in checks if c.critical and not c.passed]
    score = earned_weight / total_weight if total_weight > 0 else 0.0
    passed = (score >= pass_threshold) and (len(critical_failures) == 0)
    return {
        "score": round(score, 4),
        "passed": passed,
        "critical_failures": critical_failures,
        "checks_passed": sum(1 for c in checks if c.passed),
        "total_checks": len(checks),
    }
