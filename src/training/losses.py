"""
src/training/losses.py
======================
Combined training loss for the Memory Gates selector.

L = L_task + λ1 * L_gate + λ2 * L_budget
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LossComponents:
    """Container for individual loss components and the total loss."""
    task:   torch.Tensor
    gate:   torch.Tensor
    budget: torch.Tensor
    total:  torch.Tensor


class MemoryGatesLoss(nn.Module):
    """Compute the full Memory Gates training objective.

    Parameters
    ----------
    lambda1 : float
        Weight for the utility-matching (KL) loss.
    lambda2 : float
        Weight for the budget regularisation loss.
    token_budget : int
        Target token budget *B*.
    """

    def __init__(
        self,
        lambda1: float = 1.0,
        lambda2: float = 0.01,
        token_budget: int = 2048,
    ) -> None:
        super().__init__()
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.token_budget = token_budget

    # ------------------------------------------------------------------
    def task_loss(
        self,
        student_logits: torch.Tensor,   # (B, vocab) or (B, seq, vocab)
        labels: torch.Tensor,            # (B,) or (B, seq)
    ) -> torch.Tensor:
        """Cross-entropy loss on student answer predictions.

        Parameters
        ----------
        student_logits : torch.Tensor
            Raw logits from the student model.  Shape ``(B, vocab)`` for
            single-token answers or ``(B, seq, vocab)`` for sequence outputs.
        labels : torch.Tensor
            Target token ids.

        Returns
        -------
        torch.Tensor  — scalar.
        """
        if student_logits.dim() == 3:
            # Sequence output: (B, seq, vocab) → (B*seq, vocab)
            B, S, V = student_logits.shape
            return F.cross_entropy(
                student_logits.view(B * S, V),
                labels.view(B * S),
                ignore_index=-100,
            )
        return F.cross_entropy(student_logits, labels)

    # ------------------------------------------------------------------
    def gate_loss(
        self,
        gates_norm: torch.Tensor,        # (N,) or (B, N)  ĝ_i
        utility_norm: torch.Tensor,      # (N,) or (B, N)  ũ_i
    ) -> torch.Tensor:
        """KL-divergence loss to align gate distribution with teacher utilities.

        KL(ũ || ĝ) = Σ ũ_i * log(ũ_i / ĝ_i)

        Parameters
        ----------
        gates_norm : torch.Tensor
            Softmax-normalised gate scores from GatingNetwork.
        utility_norm : torch.Tensor
            Softmax-normalised teacher utility distribution.

        Returns
        -------
        torch.Tensor — scalar.
        """
        # F.kl_div expects (input=log-predictions, target=distribution)
        return F.kl_div(
            torch.log(gates_norm.clamp(min=1e-8)),
            utility_norm.clamp(min=1e-8),
            reduction="batchmean",
        )

    # ------------------------------------------------------------------
    def budget_loss(
        self,
        gates: torch.Tensor,             # (N,) or (B, N)
        token_lengths: torch.Tensor,     # (N,) or (B, N)
    ) -> torch.Tensor:
        """Soft budget regularisation.

        L_budget = (Σ_i g_i * |m_i|  -  B)^2

        Parameters
        ----------
        gates : torch.Tensor
            Sigmoid gate values.
        token_lengths : torch.Tensor
            Token count for each memory unit.

        Returns
        -------
        torch.Tensor — scalar.
        """
        used = (gates * token_lengths.float()).sum(dim=-1)  # (B,) or scalar
        return ((used - self.token_budget) ** 2).mean()

    # ------------------------------------------------------------------
    def forward(
        self,
        student_logits: torch.Tensor,
        labels: torch.Tensor,
        gates_norm: torch.Tensor,
        utility_norm: torch.Tensor,
        gates: torch.Tensor,
        token_lengths: torch.Tensor,
    ) -> LossComponents:
        """Compute all loss components.

        Returns
        -------
        LossComponents
            Dataclass with ``.task``, ``.gate``, ``.budget``, ``.total``.
        """
        l_task   = self.task_loss(student_logits, labels)
        l_gate   = self.gate_loss(gates_norm, utility_norm)
        l_budget = self.budget_loss(gates, token_lengths)

        total = l_task + self.lambda1 * l_gate + self.lambda2 * l_budget

        return LossComponents(
            task=l_task,
            gate=l_gate,
            budget=l_budget,
            total=total,
        )
