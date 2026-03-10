"""
src/selector/attention.py
=========================
Query-to-set cross-attention module.

Allows the selector to reason *jointly* over all competing memory units
before assigning individual gate values, preventing the gating network
from scoring each unit in isolation.

Classes
-------
QuerySetAttention
    Single-layer cross-attention: query projects to q', each memory unit
    projects to k_i, and attention weights α_i produce a global summary s.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class QuerySetAttention(nn.Module):
    """Cross-attention between a query vector and a set of memory embeddings.

    Computes:

    .. math::

        q' = W_q e_q \\\\
        k_i = W_k e_i \\\\
        \\alpha_i = \\text{softmax}\\!\\left(\\frac{q'^T k_i}{\\sqrt{d}}\\right) \\\\
        s = \\sum_i \\alpha_i W_v e_i

    Parameters
    ----------
    embed_dim : int
        Dimension *d* of query and key/value embeddings.
    num_heads : int
        Number of parallel attention heads.
    dropout : float
        Dropout probability applied to attention weights.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        num_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        assert embed_dim % num_heads == 0, (
            f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
        )
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.W_q = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_k = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, embed_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

        self._scale = math.sqrt(self.head_dim)

    # ------------------------------------------------------------------
    def forward(
        self,
        e_q: torch.Tensor,      # (d,) or (B, d)
        e_m: torch.Tensor,      # (N, d) or (B, N, d)
        key_padding_mask: torch.Tensor | None = None,  # (N,) or (B, N) bool
    ) -> torch.Tensor:
        """Compute the global summary vector *s*.

        Parameters
        ----------
        e_q : torch.Tensor
            Query embedding.  Shape ``(d,)`` (single sample) or ``(B, d)``.
        e_m : torch.Tensor
            Memory embeddings.  Shape ``(N, d)`` or ``(B, N, d)``.
        key_padding_mask : torch.Tensor or None
            Boolean mask for padded memory positions (``True`` = ignore).

        Returns
        -------
        s : torch.Tensor
            Summary vector of shape ``(d,)`` or ``(B, d)``.
        attn_weights : torch.Tensor
            Attention distribution of shape ``(N,)`` or ``(B, N)``.
        """
        batched = e_q.dim() == 2
        if not batched:
            e_q = e_q.unsqueeze(0)   # (1, d)
            e_m = e_m.unsqueeze(0)   # (1, N, d)
            if key_padding_mask is not None:
                key_padding_mask = key_padding_mask.unsqueeze(0)

        B, N, _ = e_m.shape

        # ── Project query, keys, values ──────────────────────────────────
        q = self.W_q(e_q)              # (B, d)
        k = self.W_k(e_m)              # (B, N, d)
        v = self.W_v(e_m)              # (B, N, d)

        # ── Multi-head reshape ────────────────────────────────────────────
        # q → (B, H, 1, head_dim)
        q = q.view(B, self.num_heads, 1, self.head_dim)
        # k,v → (B, H, N, head_dim)
        k = k.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        # ── Scaled dot-product attention ──────────────────────────────────
        scores = torch.matmul(q, k.transpose(-2, -1)) / self._scale  # (B, H, 1, N)
        scores = scores.squeeze(2)  # (B, H, N)

        if key_padding_mask is not None:
            scores = scores.masked_fill(
                key_padding_mask.unsqueeze(1).bool(), float("-inf")
            )

        attn = F.softmax(scores, dim=-1)                # (B, H, N)
        attn = self.dropout(attn)

        # Collapse heads: average attention weights for interpretability
        attn_weights = attn.mean(dim=1)                 # (B, N)

        # ── Compute summary vector ────────────────────────────────────────
        # attn → (B, H, 1, N), v → (B, H, N, head_dim)
        context = torch.matmul(attn.unsqueeze(2), v)    # (B, H, 1, head_dim)
        context = context.squeeze(2)                    # (B, H, head_dim)
        s = context.view(B, self.embed_dim)             # (B, d)

        if not batched:
            s = s.squeeze(0)
            attn_weights = attn_weights.squeeze(0)

        return s, attn_weights
