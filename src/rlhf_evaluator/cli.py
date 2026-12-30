"""CLI entrypoint to evaluate an RLHF/SFT dataset and emit a Markdown audit report."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from .elo import compute_elo_ratings
from .iaa import compute_cohens_kappa, compute_percent_agreement
from .models import AnnotatorJudgment, EvaluationCriterion, PairwiseComparison, Rubric, TurnEvaluation
from .scoring import score_turn_evaluation, summarize_batch


def run_audit(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Run full rubric scoring, IAA, and pairwise Elo ranking on a parsed JSON payload."""
    criteria = [EvaluationCriterion(**c) for c in payload["rubric"]["criteria"]]
    rubric = Rubric(rubric_id=payload["rubric"]["rubric_id"], criteria=criteria)

    turns = [TurnEvaluation(**t) for t in payload["turns"]]
    scored = [score_turn_evaluation(t, rubric) for t in turns]
    batch_summary = summarize_batch(scored)

    judgments = [AnnotatorJudgment(**j) for j in payload.get("iaa_judgments", [])]
    iaa_metrics = {}
    if judgments:
        iaa_metrics = {
            "percent_agreement": compute_percent_agreement(judgments),
            "cohens_kappa": compute_cohens_kappa(judgments),
            "sample_count": len(judgments),
        }

    comparisons = [PairwiseComparison(**p) for p in payload.get("pairwise_comparisons", [])]
    elo_rankings = compute_elo_ratings(comparisons) if comparisons else {}

    return {
        "rubric_id": rubric.rubric_id,
        "batch_summary": batch_summary,
        "iaa_metrics": iaa_metrics,
        "elo_rankings": elo_rankings,
        "turns": [
            {
                "sample_id": s.sample_id,
                "turn_index": s.turn_index,
                "model_name": s.model_name,
                "weighted_score": s.weighted_score,
                "passed": s.passed,
                "failure_flags": s.failure_flags,
            }
            for s in scored
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RLHF/SFT Rubric & IAA Audit.")
    parser.add_argument("--input", required=True, help="Path to JSON evaluation batch file.")
    args = parser.parse_args()
    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    report = run_audit(data)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
