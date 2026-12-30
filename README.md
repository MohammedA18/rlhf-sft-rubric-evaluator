<div align="center">
  <img src="./assets/banner.svg" alt="RLHF & SFT Rubric Evaluator Banner" width="100%" />
</div>

<br/>

<div align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/RLHF_%26_SFT-Rubric_Scoring-0EA5E9?style=for-the-badge" />
  <img src="https://img.shields.io/badge/IAA-Cohen's_Kappa-10B981?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Dependencies-Zero_External_Deps-8B5CF6?style=for-the-badge" />
</div>

---

## Overview

**`rlhf-sft-rubric-evaluator`** is a deterministic, zero-dependency Python evaluation harness built for **AI Trainers, RLHF/SFT Evaluators, and Model Alignment Teams**. It standardizes multi-turn response scoring, enforces critical safety & hallucination gates, audits **Inter-Annotator Agreement (IAA)** via Cohen's Kappa, and computes **Elo preference rankings** from pairwise human feedback.

### Key Capabilities
- **Weighted Multi-Turn Rubric Scoring:** Normalize scores across heterogeneous criteria (`factual_accuracy`, `instruction_following`, `reasoning_depth`, `tone_clarity`) with critical threshold gates and automatic hallucination/safety penalties.
- **SSE Rubrics Builder &amp; Terminal/Compact Bench (`compact_bench`):** Deterministic Senior Software / STEM rubric grading, **AI Terminal Bench**, **Compact Benching**, and **Relay Bench** verification across **Mechanical Engineering**, **Aerospace Engineering**, **Scientific Computing**, **Physics &amp; Mathematics**, **CUDA**, **SWE**, and **Agentic AI**.
- **IAA Quality Auditing:** Compute exact agreement percentage and **Cohen's Kappa ($\kappa$)** to sustain `95%+` audit accuracy across evaluation cohorts.
- **Pairwise RLHF Elo Engine:** Convert head-to-head human preference rankings (`win` / `loss` / `tie`) into calibrated model Elo ratings.
- **Reproducible CLI &amp; CI:** Pure Python standard library (`unittest` + GitHub Actions CI).

---

## Quick Start

```bash
PYTHONPATH=src python -m rlhf_evaluator.cli --input data/sample_eval_batch.json
PYTHONPATH=src python -m compact_bench.cli --input data/terminal_compact_tasks.json
```

### Run Unit Tests

```bash
python -m unittest discover -s tests -v
```

---

## Architecture

```text
rlhf-sft-rubric-evaluator/
├── assets/banner.svg              # Animated SVG pipeline banner
├── data/sample_eval_batch.json    # Sample multi-turn RLHF/SFT evaluation dataset
├── src/rlhf_evaluator/
│   ├── models.py                  # Rubric, TurnEvaluation, AnnotatorJudgment, PairwiseComparison
│   ├── scoring.py                 # Weighted scoring, critical gates & batch summarization
│   ├── iaa.py                     # Percent agreement & Cohen's Kappa calculator
│   ├── elo.py                     # Pairwise RLHF Elo ranking engine
│   └── cli.py                     # JSON audit report CLI
└── tests/test_evaluator.py        # Unit & end-to-end test suite
```

---

Built by **[Mohammed Arbaz Ulla](https://github.com/MohammedA18)** • AI Trainer & Evaluator (RLHF, SFT & RSI Data Specialist)
