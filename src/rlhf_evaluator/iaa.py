"""Inter-Annotator Agreement (IAA) metrics for RLHF & SFT quality auditing."""

from typing import Dict, List

from .models import AnnotatorJudgment


def compute_percent_agreement(judgments: List[AnnotatorJudgment]) -> float:
    """Compute exact percentage agreement between two annotators."""
    if not judgments:
        raise ValueError("At least one judgment is required to compute agreement.")
    matches = sum(1 for j in judgments if j.annotator_a == j.annotator_b)
    return round(matches / len(judgments), 4)


def compute_cohens_kappa(judgments: List[AnnotatorJudgment]) -> float:
    """Compute Cohen's Kappa accounting for chance agreement across discrete labels."""
    if not judgments:
        raise ValueError("At least one judgment is required to compute Cohen's Kappa.")

    n = len(judgments)
    p_o = sum(1 for j in judgments if j.annotator_a == j.annotator_b) / n

    counts_a: Dict[str, int] = {}
    counts_b: Dict[str, int] = {}
    labels = set()
    for j in judgments:
        counts_a[j.annotator_a] = counts_a.get(j.annotator_a, 0) + 1
        counts_b[j.annotator_b] = counts_b.get(j.annotator_b, 0) + 1
        labels.add(j.annotator_a)
        labels.add(j.annotator_b)

    p_e = sum((counts_a.get(lbl, 0) / n) * (counts_b.get(lbl, 0) / n) for lbl in labels)
    if p_e == 1.0:
        return 1.0
    return round((p_o - p_e) / (1.0 - p_e), 4)
