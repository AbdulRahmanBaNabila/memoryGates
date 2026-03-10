"""
evaluation
==========
Evaluation metrics and baseline comparisons for Memory Gates.

Public surface
--------------
- ``exact_match``        : compute exact-match accuracy.
- ``token_f1``           : token-level F1 score.
- ``budget_curve``       : accuracy vs token-budget curve.
- ``SimilarityBaseline`` : RAG-style cosine similarity selection.
- ``RecencyBaseline``    : most-recent-N selection.
- ``AttentionBaseline``  : attention-magnitude-based pruning.
"""

from .metrics import exact_match, token_f1, budget_curve
from .baselines import SimilarityBaseline, RecencyBaseline, AttentionBaseline

__all__ = [
    "exact_match",
    "token_f1",
    "budget_curve",
    "SimilarityBaseline",
    "RecencyBaseline",
    "AttentionBaseline",
]
