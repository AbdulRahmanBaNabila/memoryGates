"""
selector
========
Memory gating and budget-constrained selection module.

Public surface
--------------
- ``EmbeddingEncoder``   : encodes queries and memory units into vector space.
- ``QuerySetAttention``  : cross-attention over the memory set.
- ``GatingNetwork``      : assigns importance scores g_i ∈ (0, 1) to each unit.
- ``budget_select``      : greedy token-budget-aware subset selection.
"""

from .embeddings import EmbeddingEncoder
from .attention import QuerySetAttention
from .gating import GatingNetwork, budget_select

__all__ = [
    "EmbeddingEncoder",
    "QuerySetAttention",
    "GatingNetwork",
    "budget_select",
]
