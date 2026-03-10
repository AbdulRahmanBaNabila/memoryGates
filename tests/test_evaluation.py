"""
tests/test_evaluation.py
========================
Unit tests for src/evaluation (metrics and baselines).
"""

import torch

from src.evaluation import SimilarityBaseline, RecencyBaseline, exact_match, token_f1


class TestExactMatch:
    def test_perfect_match(self):
        assert exact_match(["Paris"], ["Paris"]) == 1.0

    def test_normalised_match(self):
        assert exact_match(["the Eiffel Tower!"], ["the eiffel tower"]) == 1.0

    def test_mismatch(self):
        assert exact_match(["London"], ["Paris"]) == 0.0

    def test_partial_match(self):
        score = exact_match(["Paris", "Berlin"], ["Paris", "London"])
        assert score == 0.5


class TestTokenF1:
    def test_perfect_f1(self):
        assert token_f1(["the quick fox"], ["the quick fox"]) == 1.0

    def test_zero_f1(self):
        assert token_f1(["cat"], ["dog"]) == 0.0

    def test_partial_f1(self):
        # "quick fox" vs "quick brown fox" → overlap=2, prec=1.0, rec=2/3
        score = token_f1(["quick fox"], ["quick brown fox"])
        assert 0.0 < score < 1.0


class TestSimilarityBaseline:
    def test_respects_budget(self):
        d   = 16
        bl  = SimilarityBaseline(embed_dim=d)
        e_q = torch.randn(d)
        e_m = torch.randn(5, d)
        units   = [f"unit {i}" for i in range(5)]
        lengths = torch.full((5,), 30)
        budget  = 60

        selected, indices = bl.select(e_q, e_m, units, lengths, budget)
        total = sum(lengths[i].item() for i in indices)
        assert total <= budget

    def test_returns_non_empty(self):
        d  = 16
        bl = SimilarityBaseline(embed_dim=d)
        e_q = torch.ones(d)
        e_m = torch.ones(3, d)   # identical embeddings — all similarity = 1
        units   = ["a", "b", "c"]
        lengths = torch.tensor([10, 10, 10])
        selected, _ = bl.select(e_q, e_m, units, lengths, token_budget=100)
        assert len(selected) > 0


class TestRecencyBaseline:
    def test_selects_most_recent(self):
        bl      = RecencyBaseline()
        units   = [f"unit {i}" for i in range(5)]
        lengths = torch.full((5,), 30)
        budget  = 60

        selected, indices = bl.select(units, lengths, budget)
        # Most recent two units (indices 3 and 4) should be selected
        assert 4 in indices
        assert 3 in indices
