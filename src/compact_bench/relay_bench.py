"""Relay Bench evaluator for multi-step agent handoffs and long-context fidelity."""

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class RelayTurn:
    """Single relay step checking context preservation, accuracy, and latency."""

    step_index: int
    required_facts: List[str]
    response_text: str
    latency_ms: float
    sla_ms: float


def evaluate_relay_chain(turns: List[RelayTurn]) -> Dict[str, object]:
    """Evaluate end-to-end relay integrity without middle-context drop or SLA breach."""
    if not turns:
        raise ValueError("Relay chain must contain at least one turn.")

    missing_facts_by_step: Dict[int, List[str]] = {}
    sla_breaches: List[int] = []
    for turn in turns:
        lowered = turn.response_text.lower()
        missing = [f for f in turn.required_facts if f.lower() not in lowered]
        if missing:
            missing_facts_by_step[turn.step_index] = missing
        if turn.latency_ms > turn.sla_ms:
            sla_breaches.append(turn.step_index)

    avg_latency = sum(t.latency_ms for t in turns) / len(turns)
    passed = (len(missing_facts_by_step) == 0) and (len(sla_breaches) == 0)
    return {
        "total_steps": len(turns),
        "passed": passed,
        "average_latency_ms": round(avg_latency, 2),
        "missing_facts_by_step": missing_facts_by_step,
        "sla_breaches": sla_breaches,
    }
