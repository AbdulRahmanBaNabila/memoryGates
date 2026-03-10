"""
src/utility/counterfactual.py
==============================
Counterfactual utility estimation using the teacher model.

Each memory unit m_i receives a utility score:

    u_i = log P_T(y* | q, M) - log P_T(y* | q, M \\ m_i)

Only a candidate subset C ⊆ M (|C| ≪ N) is ablated to keep cost tractable.
Units outside C receive a utility score of 0 (neutral).
"""

from __future__ import annotations

import logging
from typing import List

import torch
import torch.nn.functional as F

from .teacher import TeacherModel

log = logging.getLogger(__name__)


def normalise_utilities(utilities: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    """Convert raw utility scores to a softmax probability distribution.

    Parameters
    ----------
    utilities : torch.Tensor, shape (N,)
    tau : float
        Temperature for the softmax — lower values make the distribution
        more peaked.

    Returns
    -------
    torch.Tensor, shape (N,)
    """
    return F.softmax(utilities / tau, dim=0)


class CounterfactualEstimator:
    """Estimate causal utility labels for a set of memory units.

    Parameters
    ----------
    teacher : TeacherModel
    candidate_set_size : int
        Maximum number of units to ablate (|C|).  Units outside C receive
        utility = 0.
    candidate_strategy : str
        Strategy for selecting the candidate subset: ``"all"`` (ablate
        every unit), ``"similarity"`` (top-k by cosine sim), or
        ``"recency"`` (most recent k).
    tau_util : float
        Temperature for utility normalisation.
    """

    def __init__(
        self,
        teacher: TeacherModel,
        candidate_set_size: int = 10,
        candidate_strategy: str = "similarity",
        tau_util: float = 1.0,
    ) -> None:
        self.teacher = teacher
        self.candidate_set_size = candidate_set_size
        self.candidate_strategy = candidate_strategy
        self.tau_util = tau_util

    # ------------------------------------------------------------------
    def _select_candidates(
        self,
        query: str,
        memory_units: List[str],
    ) -> List[int]:
        """Return indices of candidate units to ablate."""
        n = len(memory_units)
        k = min(self.candidate_set_size, n)

        if self.candidate_strategy == "all" or n <= k:
            return list(range(n))

        if self.candidate_strategy == "recency":
            # Most recent k units (assume ordering = chronological)
            return list(range(n - k, n))

        if self.candidate_strategy == "similarity":
            # Cosine similarity using simple TF-IDF-style bag-of-words
            query_tokens = set(query.lower().split())
            scores = []
            for unit in memory_units:
                unit_tokens = set(unit.lower().split())
                overlap = len(query_tokens & unit_tokens)
                denom = max(1, math.sqrt(len(query_tokens)) * math.sqrt(len(unit_tokens)))
                scores.append(overlap / denom)
            import math
            ranked = sorted(range(n), key=lambda i: scores[i], reverse=True)
            return ranked[:k]

        raise ValueError(f"Unknown candidate_strategy: {self.candidate_strategy!r}")

    # ------------------------------------------------------------------
    def estimate(
        self,
        query: str,
        memory_units: List[str],
        answer: str,
    ) -> torch.Tensor:
        """Compute utility scores for all memory units.

        Parameters
        ----------
        query : str
        memory_units : list of str
        answer : str
            Reference answer y*.

        Returns
        -------
        utilities : torch.Tensor, shape (N,)
            Raw utility scores u_i.  Non-candidates have u_i = 0.
        """
        n = len(memory_units)
        utilities = torch.zeros(n, dtype=torch.float32)

        log.info("Computing full-context log P_T(y*|q, M)…")
        lp_full = self.teacher.log_prob(query, memory_units, answer)
        log.info("  log P_full = %.4f", lp_full)

        candidates = self._select_candidates(query, memory_units)
        log.info("Ablating %d / %d candidate units…", len(candidates), n)

        for idx in candidates:
            ablated = [u for j, u in enumerate(memory_units) if j != idx]
            lp_ablated = self.teacher.log_prob(query, ablated, answer)
            u_i = lp_full - lp_ablated
            utilities[idx] = u_i
            log.debug("  u_%d = %.4f  (lp_ablated=%.4f)", idx, u_i, lp_ablated)

        return utilities

    # ------------------------------------------------------------------
    def estimate_normalised(
        self,
        query: str,
        memory_units: List[str],
        answer: str,
    ) -> torch.Tensor:
        """Convenience wrapper — returns normalised utilities ũ_i."""
        raw = self.estimate(query, memory_units, answer)
        return normalise_utilities(raw, tau=self.tau_util)
