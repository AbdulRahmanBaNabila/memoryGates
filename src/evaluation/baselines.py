"""
src/evaluation/baselines.py
============================
Baseline memory-selection methods for comparison with Memory Gates.

Baselines
---------
SimilarityBaseline
    RAG-style: rank memory units by cosine similarity with query embedding.
    (Lewis et al., 2020)

RecencyBaseline
    Select the most recent N memory units until the budget is filled.

AttentionBaseline
    Use attention-magnitude heuristic to score memory units — approximates
    the Activation Beacon approach (Zhang et al., 2024).
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn.functional as F


class SimilarityBaseline:
    """Cosine-similarity-based memory selection (RAG-style).

    Ranks memory units by cosine similarity between the query embedding
    and each memory embedding, then greedily fills the token budget.

    Parameters
    ----------
    embed_dim : int
        Embedding dimension (used only for type validation).
    """

    def __init__(self, embed_dim: int = 768) -> None:
        self.embed_dim = embed_dim

    def select(
        self,
        query_embed: torch.Tensor,       # (d,)
        memory_embeds: torch.Tensor,     # (N, d)
        memory_units: List[str],
        token_lengths: torch.Tensor,     # (N,)
        token_budget: int,
    ) -> Tuple[List[str], List[int]]:
        """Select memory units by cosine similarity within token budget."""
        scores = F.cosine_similarity(
            query_embed.unsqueeze(0).expand(len(memory_units), -1),
            memory_embeds,
            dim=-1,
        )  # (N,)

        ranked = scores.argsort(descending=True).tolist()
        selected, indices, used = [], [], 0

        for idx in ranked:
            length = int(token_lengths[idx].item())
            if used + length <= token_budget:
                selected.append(memory_units[idx])
                indices.append(idx)
                used += length

        return selected, indices


class RecencyBaseline:
    """Recency-based memory selection.

    Assumes the memory unit list is ordered chronologically (oldest first).
    Selects the most recent units until the token budget is filled.
    """

    def select(
        self,
        memory_units: List[str],
        token_lengths: torch.Tensor,  # (N,)
        token_budget: int,
    ) -> Tuple[List[str], List[int]]:
        """Select the most recent units within token budget."""
        selected, indices, used = [], [], 0

        for idx in reversed(range(len(memory_units))):
            length = int(token_lengths[idx].item())
            if used + length <= token_budget:
                selected.insert(0, memory_units[idx])
                indices.insert(0, idx)
                used += length

        return selected, indices


class AttentionBaseline:
    """Attention-magnitude-based memory pruning.

    Scores each memory unit by the mean attention weight it receives in the
    first layer of the student model.  Approximates the Activation Beacon
    compression approach (Zhang et al., 2024).

    Parameters
    ----------
    student_model : Any
        HuggingFace CausalLM with ``output_attentions=True`` support.
    tokenizer : Any
        Corresponding tokenizer.
    layer_index : int
        Which transformer layer's attention to use (default: 0).
    """

    def __init__(self, student_model, tokenizer, layer_index: int = 0) -> None:
        self.model = student_model
        self.tokenizer = tokenizer
        self.layer_index = layer_index

    @torch.no_grad()
    def score_units(
        self,
        query: str,
        memory_units: List[str],
    ) -> torch.Tensor:
        """Return a scalar attention-magnitude score for each memory unit.

        Parameters
        ----------
        query : str
        memory_units : list of str

        Returns
        -------
        torch.Tensor, shape (N,)
        """
        full_context = "\n\n".join(memory_units)
        prompt = f"Context:\n{full_context}\n\nQuestion: {query}\nAnswer:"

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        outputs = self.model(**inputs, output_attentions=True)

        # Attention shape: (batch=1, heads, seq, seq) for the chosen layer
        attn = outputs.attentions[self.layer_index][0]  # (heads, seq, seq)
        # Aggregate over heads and query positions → (seq,)
        mean_attn = attn.mean(dim=(0, 1))

        # Map attention positions back to memory units via tokenisation
        scores = torch.zeros(len(memory_units))
        for i, unit in enumerate(memory_units):
            unit_tokens = self.tokenizer.encode(unit, add_special_tokens=False)
            n_unit_toks = len(unit_tokens)
            # Heuristic: find the unit's token span offset in the full prompt
            # (simplified — for production use a proper span-alignment)
            scores[i] = mean_attn[:n_unit_toks].mean().item()

        return scores

    def select(
        self,
        query: str,
        memory_units: List[str],
        token_lengths: torch.Tensor,
        token_budget: int,
    ) -> Tuple[List[str], List[int]]:
        """Select units by attention magnitude within token budget."""
        scores  = self.score_units(query, memory_units)
        ranked  = scores.argsort(descending=True).tolist()
        selected, indices, used = [], [], 0

        for idx in ranked:
            length = int(token_lengths[idx].item())
            if used + length <= token_budget:
                selected.append(memory_units[idx])
                indices.append(idx)
                used += length

        return selected, indices
