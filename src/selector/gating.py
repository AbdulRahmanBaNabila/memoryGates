"""
src/selector/gating.py
======================
Gating network and budget-constrained memory selection.

Classes / Functions
-------------------
GatingNetwork
    Maps selector inputs → gate scores g_i = σ(z_i) and normalised utility
    estimates ĝ_i = softmax(z_i / τ).

budget_select
    Greedy token-budget-aware subset selection: ranks units by g_i / |m_i|
    and adds them until the token budget B is exhausted.
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatingNetwork(nn.Module):
    """Compute per-memory-unit gate values from concatenated selector inputs.

    Input concatenation follows the paper:

    .. math::

        z_i = w^T [e_q \\| e_i \\| s \\| f_i]

    where

    * :math:`e_q \\in \\mathbb{R}^d`  — query embedding
    * :math:`e_i \\in \\mathbb{R}^d`  — memory unit embedding
    * :math:`s   \\in \\mathbb{R}^d`  — global summary from QuerySetAttention
    * :math:`f_i \\in \\mathbb{R}^p`  — extra feature vector

    Parameters
    ----------
    embed_dim : int
        Dimension *d*.
    feature_dim : int
        Dimension *p*.
    hidden_dim : int
        Width of the optional hidden MLP layer (set to 0 for a pure linear gate).
    tau_gate : float
        Temperature :math:`\\tau_g` for softmax normalisation of gate logits
        (utility-matching head).
    dropout : float
        Dropout on hidden representations.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        feature_dim: int = 32,
        hidden_dim: int = 256,
        tau_gate: float = 1.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.tau_gate = tau_gate
        input_dim = embed_dim * 3 + feature_dim  # [e_q || e_i || s || f_i]

        if hidden_dim > 0:
            self.mlp = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )
        else:
            self.mlp = nn.Linear(input_dim, 1)

    # ------------------------------------------------------------------
    def forward(
        self,
        e_q: torch.Tensor,   # (d,) or (B, d)
        e_m: torch.Tensor,   # (N, d) or (B, N, d)
        s: torch.Tensor,     # (d,) or (B, d)   — summary from attention
        f: torch.Tensor,     # (N, p) or (B, N, p)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute gate values g_i and normalised scores ĝ_i.

        Returns
        -------
        gates : torch.Tensor
            Sigmoid gate values, shape ``(N,)`` or ``(B, N)``.
        gates_norm : torch.Tensor
            Softmax-normalised scores for utility matching (ĝ), same shape.
        """
        batched = e_q.dim() == 2
        if not batched:
            e_q = e_q.unsqueeze(0)  # (1, d)
            e_m = e_m.unsqueeze(0)  # (1, N, d)
            s = s.unsqueeze(0)      # (1, d)
            f = f.unsqueeze(0)      # (1, N, p)

        B, N, _ = e_m.shape

        # Expand query and summary to match N memory units
        e_q_exp = e_q.unsqueeze(1).expand(-1, N, -1)   # (B, N, d)
        s_exp   = s.unsqueeze(1).expand(-1, N, -1)      # (B, N, d)

        x = torch.cat([e_q_exp, e_m, s_exp, f], dim=-1)  # (B, N, 3d+p)
        logits = self.mlp(x).squeeze(-1)                  # (B, N)

        gates      = torch.sigmoid(logits)                # g_i
        gates_norm = F.softmax(logits / self.tau_gate, dim=-1)  # ĝ_i

        if not batched:
            gates      = gates.squeeze(0)
            gates_norm = gates_norm.squeeze(0)

        return gates, gates_norm


# ── Budget-constrained selection ─────────────────────────────────────────────

def budget_select(
    memory_units: List[str],
    gates: torch.Tensor,
    token_budget: int,
    token_lengths: torch.Tensor | None = None,
) -> Tuple[List[str], List[int]]:
    """Greedy budget-aware memory selection.

    Ranks memory units by :math:`g_i / |m_i|` (importance-per-token) and
    adds them to the selected subset until ``token_budget`` is reached.

    Parameters
    ----------
    memory_units : list of str
        Raw text of each memory unit.
    gates : torch.Tensor, shape (N,)
        Gate scores produced by ``GatingNetwork``.
    token_budget : int
        Maximum total tokens allowed in the output subset.
    token_lengths : torch.Tensor, shape (N,) or None
        Pre-computed token lengths.  When ``None``, length is estimated as
        ``len(unit.split())`` (word count proxy).

    Returns
    -------
    selected : list of str
        Ordered list of selected memory unit texts.
    selected_indices : list of int
        Original indices of the selected units.
    """
    n = len(memory_units)
    assert gates.shape[0] == n, "gates length must match memory_units length"

    if token_lengths is None:
        lengths = torch.tensor(
            [len(u.split()) for u in memory_units], dtype=torch.float32
        )
    else:
        lengths = token_lengths.float()

    # Avoid division-by-zero for empty units
    lengths = lengths.clamp(min=1.0)

    score_per_token = gates.detach().cpu() / lengths  # (N,)
    ranked_indices = score_per_token.argsort(descending=True).tolist()

    selected: List[str] = []
    selected_indices: List[int] = []
    used_tokens = 0

    for idx in ranked_indices:
        unit_len = int(lengths[idx].item())
        if used_tokens + unit_len <= token_budget:
            selected.append(memory_units[idx])
            selected_indices.append(idx)
            used_tokens += unit_len

    return selected, selected_indices
