"""Unit tests for AI Terminal Bench, Compact Benching, Relay Bench, and SSE Rubrics."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from compact_bench.cli import run_benchmark
from compact_bench.relay_bench import RelayTurn, evaluate_relay_chain
from compact_bench.rubrics import build_sse_rubric, grade_sse_rubric
from compact_bench.terminal_bench import BenchmarkTask, evaluate_compact_suite


class TestCompactBench(unittest.TestCase):
    def test_sse_rubric_critical_gate(self) -> None:
        checks = build_sse_rubric(
            [
                {"check_id": "c1", "dimension": "correctness", "weight": 0.9, "passed": True, "critical": True},
                {"check_id": "c2", "dimension": "security", "weight": 0.1, "passed": False, "critical": True},
            ]
        )
        grade = grade_sse_rubric(checks)
        self.assertFalse(grade["passed"])
        self.assertEqual(grade["critical_failures"], ["c2"])

    def test_compact_suite_domains(self) -> None:
        tasks = [
            BenchmarkTask("t1", "aerospace", 0.84, 0.84, 0.01, 0, 5, 4),
            BenchmarkTask("t2", "cuda", 256.0, 256.0, 0.0, 0, 5, 3),
        ]
        report = evaluate_compact_suite(tasks)
        self.assertEqual(report["pass_rate"], 1.0)
        self.assertIn("aerospace", report["domains"])
        self.assertIn("cuda", report["domains"])

    def test_relay_chain_detects_dropped_context(self) -> None:
        turns = [RelayTurn(1, ["Mach=0.84", "CUDA=256"], "Only Mach=0.84 present", 120.0, 300.0)]
        out = evaluate_relay_chain(turns)
        self.assertFalse(out["passed"])
        self.assertEqual(out["missing_facts_by_step"][1], ["CUDA=256"])

    def test_end_to_end_cli(self) -> None:
        sample = Path(__file__).resolve().parents[1] / "data" / "terminal_compact_tasks.json"
        report = run_benchmark(json.loads(sample.read_text(encoding="utf-8")))
        self.assertEqual(report["compact_bench"]["total_tasks"], 7)
        self.assertEqual(report["compact_bench"]["pass_rate"], 1.0)
        self.assertTrue(report["sse_rubric"]["passed"])
        self.assertTrue(report["relay_bench"]["passed"])


if __name__ == "__main__":
    unittest.main()
