"""
tests/test_selector.py
======================
Unit tests for src/selector (EmbeddingEncoder, QuerySetAttention,
GatingNetwork, budget_select).
"""

import pytest
import torch

from src.selector import EmbeddingEncoder, GatingNetwork, QuerySetAttention, budget_select


@pytest.fixture()
def dims():
    return {"embed_dim": 64, "feature_dim": 16, "num_heads": 4}


@pytest.fixture()
def sample_tensors(dims):
    N = 5
    e_q = torch.randn(dims["embed_dim"])
    e_m = torch.randn(N, dims["embed_dim"])
    token_lengths = torch.randint(10, 200, (N,))
    tool_type_ids = torch.zeros(N, dtype=torch.long)
    recency_idx   = torch.linspace(0, 1, N)
    return e_q, e_m, token_lengths, tool_type_ids, recency_idx


class TestEmbeddingEncoder:
    def test_feature_shape(self, dims, sample_tensors):
        e_q, e_m, tl, tt, ri = sample_tensors
        enc = EmbeddingEncoder(**dims, encoder_model_name=None)
        _, _, f = enc(e_q, e_m, tl, tt, ri)
        assert f.shape == (5, dims["feature_dim"])

    def test_returns_same_embeddings(self, dims, sample_tensors):
        e_q, e_m, tl, tt, ri = sample_tensors
        enc = EmbeddingEncoder(**dims, encoder_model_name=None)
        out_q, out_m, _ = enc(e_q, e_m, tl, tt, ri)
        assert torch.equal(out_q, e_q)
        assert torch.equal(out_m, e_m)


class TestQuerySetAttention:
    def test_output_shape_unbatched(self, dims, sample_tensors):
        e_q, e_m, *_ = sample_tensors
        attn = QuerySetAttention(embed_dim=dims["embed_dim"], num_heads=dims["num_heads"])
        s, weights = attn(e_q, e_m)
        assert s.shape == (dims["embed_dim"],)
        assert weights.shape == (5,)

    def test_output_shape_batched(self, dims):
        B, N, d = 2, 5, dims["embed_dim"]
        attn  = QuerySetAttention(embed_dim=d, num_heads=dims["num_heads"])
        e_q   = torch.randn(B, d)
        e_m   = torch.randn(B, N, d)
        s, w  = attn(e_q, e_m)
        assert s.shape == (B, d)
        assert w.shape == (B, N)

    def test_attention_weights_sum_to_one(self, dims, sample_tensors):
        e_q, e_m, *_ = sample_tensors
        attn = QuerySetAttention(embed_dim=dims["embed_dim"], num_heads=dims["num_heads"])
        _, weights = attn(e_q, e_m)
        assert torch.allclose(weights.sum(), torch.tensor(1.0), atol=1e-5)


class TestGatingNetwork:
    def test_gates_in_range(self, dims, sample_tensors):
        e_q, e_m, tl, tt, ri = sample_tensors
        enc   = EmbeddingEncoder(**dims, encoder_model_name=None)
        attn  = QuerySetAttention(embed_dim=dims["embed_dim"], num_heads=dims["num_heads"])
        gnet  = GatingNetwork(embed_dim=dims["embed_dim"], feature_dim=dims["feature_dim"])

        _, _, f = enc(e_q, e_m, tl, tt, ri)
        s, _    = attn(e_q, e_m)
        gates, gates_norm = gnet(e_q, e_m, s, f)

        assert gates.shape == (5,)
        assert (gates >= 0).all() and (gates <= 1).all(), "Gates must be in [0, 1]"

    def test_gates_norm_sums_to_one(self, dims, sample_tensors):
        e_q, e_m, tl, tt, ri = sample_tensors
        enc  = EmbeddingEncoder(**dims, encoder_model_name=None)
        attn = QuerySetAttention(embed_dim=dims["embed_dim"], num_heads=dims["num_heads"])
        gnet = GatingNetwork(embed_dim=dims["embed_dim"], feature_dim=dims["feature_dim"])

        _, _, f = enc(e_q, e_m, tl, tt, ri)
        s, _    = attn(e_q, e_m)
        _, gates_norm = gnet(e_q, e_m, s, f)

        assert torch.allclose(gates_norm.sum(), torch.tensor(1.0), atol=1e-5)


class TestBudgetSelect:
    def test_respects_budget(self):
        units   = [f"unit {i} " * 10 for i in range(5)]
        gates   = torch.tensor([0.9, 0.8, 0.7, 0.6, 0.5])
        lengths = torch.tensor([30, 30, 30, 30, 30])
        budget  = 60

        selected, indices = budget_select(units, gates, budget, lengths)
        total = sum(lengths[i].item() for i in indices)
        assert total <= budget

    def test_selects_highest_importance(self):
        units   = ["low value", "high value", "medium value"]
        gates   = torch.tensor([0.1, 0.9, 0.5])
        lengths = torch.tensor([5, 5, 5])
        budget  = 6

        selected, indices = budget_select(units, gates, budget, lengths)
        assert 1 in indices, "Highest-gate unit should be selected first"
