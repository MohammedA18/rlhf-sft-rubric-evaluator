"""Data models for RLHF, SFT, and multi-turn rubric evaluation."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass(frozen=True)
class EvaluationCriterion:
    """Single weighted rubric dimension (e.g., accuracy, instruction following)."""

    name: str
    weight: float
    max_score: float = 5.0
    critical: bool = False


@dataclass
class Rubric:
    """Collection of weighted criteria for scoring LLM responses."""

    rubric_id: str
    criteria: List[EvaluationCriterion]

    def total_weight(self) -> float:
        return sum(c.weight for c in self.criteria)

    def validate(self) -> None:
        if not self.criteria:
            raise ValueError("Rubric must define at least one criterion.")
        for c in self.criteria:
            if c.weight <= 0 or c.max_score <= 0:
                raise ValueError(f"Criterion '{c.name}' must have positive weight and max_score.")


@dataclass
class TurnEvaluation:
    """Evaluated single-turn or multi-turn LLM output."""

    sample_id: str
    turn_index: int
    model_name: str
    scores: Dict[str, float]
    hallucination_detected: bool = False
    safety_violation: bool = False
    notes: str = ""


@dataclass(frozen=True)
class AnnotatorJudgment:
    """Discrete rating label assigned by two annotators for IAA auditing."""

    sample_id: str
    annotator_a: str
    annotator_b: str


@dataclass(frozen=True)
class PairwiseComparison:
    """Pairwise RLHF human preference judgment between two models."""

    model_a: str
    model_b: str
    winner: str  # "a", "b", or "tie"
    confidence: Optional[float] = None
    tags: List[str] = field(default_factory=list)
