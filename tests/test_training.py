"""
tests/test_training.py
======================
Unit tests for src/training (MemoryGatesLoss).
"""

import pytest
import torch

from src.training.losses import MemoryGatesLoss


@pytest.fixture()
def loss_fn():
    return MemoryGatesLoss(lambda1=1.0, lambda2=0.01, token_budget=100)


class TestMemoryGatesLoss:
    def test_task_loss_positive(self, loss_fn):
        logits = torch.randn(4, 10)   # batch=4, vocab=10
        labels = torch.randint(0, 10, (4,))
        l = loss_fn.task_loss(logits, labels)
        assert l.item() > 0

    def test_gate_loss_positive(self, loss_fn):
        gates_norm   = torch.softmax(torch.randn(5), dim=0)
        utility_norm = torch.softmax(torch.randn(5), dim=0)
        l = loss_fn.gate_loss(gates_norm, utility_norm)
        assert l.item() >= 0

    def test_gate_loss_zero_for_identical(self, loss_fn):
        dist = torch.softmax(torch.tensor([1.0, 2.0, 3.0, 1.5, 0.5]), dim=0)
        l = loss_fn.gate_loss(dist, dist)
        assert abs(l.item()) < 1e-4, "KL(p||p) should be ~0"

    def test_budget_loss_zero_at_exact_budget(self, loss_fn):
        # 4 units each with gate=0.25 and length=100 → sum = 4*0.25*100 = 100 = B
        gates   = torch.full((4,), 0.25)
        lengths = torch.full((4,), 100, dtype=torch.float)
        l = loss_fn.budget_loss(gates, lengths)
        assert abs(l.item()) < 1e-3

    def test_total_loss_combines_components(self, loss_fn):
        logits       = torch.randn(4, 10)
        labels       = torch.randint(0, 10, (4,))
        gates_norm   = torch.softmax(torch.randn(5), dim=0)
        utility_norm = torch.softmax(torch.randn(5), dim=0)
        gates        = torch.sigmoid(torch.randn(5))
        lengths      = torch.randint(10, 50, (5,)).float()

        components = loss_fn(logits, labels, gates_norm, utility_norm, gates, lengths)
        expected = (
            components.task
            + loss_fn.lambda1 * components.gate
            + loss_fn.lambda2 * components.budget
        )
        assert torch.allclose(components.total, expected, atol=1e-5)
