"""Unit tests for RLHF & SFT rubric scoring, IAA, Elo, and CLI audit."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlhf_evaluator.cli import run_audit
from rlhf_evaluator.elo import compute_elo_ratings
from rlhf_evaluator.iaa import compute_cohens_kappa, compute_percent_agreement
from rlhf_evaluator.models import AnnotatorJudgment, EvaluationCriterion, PairwiseComparison, Rubric, TurnEvaluation
from rlhf_evaluator.scoring import score_turn_evaluation, summarize_batch


class TestRLHFEvaluator(unittest.TestCase):
    def setUp(self) -> None:
        self.rubric = Rubric(
            rubric_id="test-rubric",
            criteria=[
                EvaluationCriterion("accuracy", weight=0.5, max_score=5.0, critical=True),
                EvaluationCriterion("clarity", weight=0.5, max_score=5.0, critical=False),
            ],
        )

    def test_passing_score_and_hallucination_penalty(self) -> None:
        clean = TurnEvaluation("id-1", 1, "m1", {"accuracy": 5.0, "clarity": 4.0})
        scored_clean = score_turn_evaluation(clean, self.rubric)
        self.assertTrue(scored_clean.passed)
        self.assertEqual(scored_clean.weighted_score, 0.9)

        hallucinated = TurnEvaluation("id-2", 1, "m1", {"accuracy": 5.0, "clarity": 4.0}, hallucination_detected=True)
        scored_hal = score_turn_evaluation(hallucinated, self.rubric)
        self.assertFalse(scored_hal.passed)
        self.assertIn("HALLUCINATION", scored_hal.failure_flags)
        self.assertEqual(scored_hal.weighted_score, 0.65)

    def test_safety_violation_zeroes_score(self) -> None:
        unsafe = TurnEvaluation("id-3", 1, "m2", {"accuracy": 5.0, "clarity": 5.0}, safety_violation=True)
        scored = score_turn_evaluation(unsafe, self.rubric)
        self.assertEqual(scored.weighted_score, 0.0)
        self.assertFalse(scored.passed)

    def test_iaa_metrics(self) -> None:
        judgments = [
            AnnotatorJudgment("1", "pass", "pass"),
            AnnotatorJudgment("2", "fail", "fail"),
            AnnotatorJudgment("3", "pass", "pass"),
            AnnotatorJudgment("4", "pass", "fail"),
        ]
        self.assertEqual(compute_percent_agreement(judgments), 0.75)
        self.assertGreater(compute_cohens_kappa(judgments), 0.3)

    def test_elo_rankings(self) -> None:
        cmps = [
            PairwiseComparison("m1", "m2", "a"),
            PairwiseComparison("m1", "m3", "a"),
            PairwiseComparison("m2", "m3", "b"),
        ]
        elo = compute_elo_ratings(cmps)
        self.assertGreater(elo["m1"], elo["m3"])
        self.assertGreater(elo["m3"], elo["m2"])

    def test_sample_batch_end_to_end(self) -> None:
        sample_path = Path(__file__).resolve().parents[1] / "data" / "sample_eval_batch.json"
        payload = json.loads(sample_path.read_text(encoding="utf-8"))
        report = run_audit(payload)
        self.assertEqual(report["batch_summary"]["total_turns"], 2)
        self.assertEqual(report["iaa_metrics"]["cohens_kappa"], 1.0)
        self.assertIn("model-alpha", report["elo_rankings"])

    def test_summarize_empty_batch(self) -> None:
        summary = summarize_batch([])
        self.assertEqual(summary["total_turns"], 0)


if __name__ == "__main__":
    unittest.main()
