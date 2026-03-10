"""
src/evaluation/metrics.py
=========================
Standard QA evaluation metrics for Memory Gates.

Functions
---------
exact_match
    Exact-match accuracy over a list of predictions and gold answers.
token_f1
    Token-level F1 score.
budget_curve
    Evaluate a model across multiple token-budget levels and return
    a dictionary mapping budget → accuracy.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Callable, Dict, List


# ── Text normalisation helpers ────────────────────────────────────────────────

def _normalise(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _tokenise(text: str) -> List[str]:
    return _normalise(text).split()


# ── Metrics ───────────────────────────────────────────────────────────────────

def exact_match(predictions: List[str], gold_answers: List[str]) -> float:
    """Compute exact-match accuracy (after normalisation).

    Parameters
    ----------
    predictions : list of str
    gold_answers : list of str

    Returns
    -------
    float
        Fraction of predictions that exactly match the gold answer.
    """
    assert len(predictions) == len(gold_answers), (
        f"Length mismatch: {len(predictions)} predictions, {len(gold_answers)} gold answers"
    )
    matches = sum(
        _normalise(p) == _normalise(g)
        for p, g in zip(predictions, gold_answers)
    )
    return matches / len(predictions) if predictions else 0.0


def _single_f1(prediction: str, gold: str) -> float:
    """Compute token-level F1 for a single (prediction, gold) pair."""
    pred_tokens = Counter(_tokenise(prediction))
    gold_tokens = Counter(_tokenise(gold))

    common = sum((pred_tokens & gold_tokens).values())
    if common == 0:
        return 0.0

    precision = common / sum(pred_tokens.values())
    recall    = common / sum(gold_tokens.values())
    return 2 * precision * recall / (precision + recall)


def token_f1(predictions: List[str], gold_answers: List[str]) -> float:
    """Compute mean token-level F1 over all examples.

    Parameters
    ----------
    predictions : list of str
    gold_answers : list of str

    Returns
    -------
    float
        Mean F1 score.
    """
    assert len(predictions) == len(gold_answers)
    if not predictions:
        return 0.0
    scores = [_single_f1(p, g) for p, g in zip(predictions, gold_answers)]
    return sum(scores) / len(scores)


def budget_curve(
    predict_fn: Callable[[str, List[str], int], str],
    examples: List[dict],
    budget_levels: List[int],
) -> Dict[int, Dict[str, float]]:
    """Evaluate a prediction function across multiple token-budget levels.

    Parameters
    ----------
    predict_fn : callable
        Signature: ``predict_fn(query, memory_units, token_budget) → answer``.
    examples : list of dict
        Each dict must have keys ``"query"``, ``"memory_units"``, ``"answer"``.
    budget_levels : list of int
        Token budget values to evaluate at.

    Returns
    -------
    dict
        ``{budget: {"exact_match": float, "f1": float}}``
    """
    results: Dict[int, Dict[str, float]] = {}

    for budget in budget_levels:
        preds: List[str] = []
        golds: List[str] = []

        for ex in examples:
            pred = predict_fn(ex["query"], ex["memory_units"], budget)
            preds.append(pred)
            golds.append(ex["answer"])

        results[budget] = {
            "exact_match": exact_match(preds, golds),
            "f1": token_f1(preds, golds),
        }

    return results
