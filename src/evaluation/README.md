# `src/evaluation` — Evaluation Metrics & Baselines

## Purpose

This module provides the **evaluation harness** for the Memory Gates project,
including standard QA metrics and all baseline memory-selection methods
described in the paper.

---

## Metrics

| Metric | Function | Description |
|--------|----------|-------------|
| Exact Match | `exact_match` | 1 if predicted answer equals gold answer (normalised) |
| Token F1 | `token_f1` | Token-level precision/recall/F1 between prediction and gold |
| Budget Curve | `budget_curve` | Accuracy at each level of `budget_levels` from config |

---

## Baselines

| Baseline | Class | Paper Reference |
|----------|-------|----------------|
| Similarity-based (RAG) | `SimilarityBaseline` | Lewis et al. (2020) |
| Recency-based | `RecencyBaseline` | — |
| Attention-based pruning | `AttentionBaseline` | Zhang et al. (2024) |

---

## Files

| File | Description |
|---|---|
| `metrics.py` | Exact match, token F1, and budget-curve evaluation. |
| `baselines.py` | All three baseline memory-selection methods. |

---

## Usage

```python
from src.evaluation import exact_match, token_f1, budget_curve, SimilarityBaseline

# Metrics
score = exact_match(predictions, gold_answers)
f1    = token_f1(predictions, gold_answers)

# Baselines
baseline = SimilarityBaseline(embed_dim=768)
selected = baseline.select(query, memory_units, token_budget=2048)
```
