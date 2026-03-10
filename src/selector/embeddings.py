"""
src/selector/embeddings.py
==========================
Encodes queries and memory units into dense vector embeddings and
computes the auxiliary feature vector f_i for each memory unit.

Classes
-------
EmbeddingEncoder
    Lightweight wrapper around a sentence-transformer or the first layers
    of the student model.  Also derives extra features (cosine similarity,
    recency index, tool-type embedding, token length).
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class EmbeddingEncoder(nn.Module):
    """Encode a query and a list of memory units into embedding vectors.

    Parameters
    ----------
    embed_dim : int
        Dimension *d* of the output embeddings.
    feature_dim : int
        Dimension *p* of the extra feature vector f_i.
    num_tool_types : int
        Vocabulary size for the tool-type embedding.
    encoder_model_name : str or None
        HuggingFace model name used as the base encoder.  When ``None``,
        a simple linear projection over pre-computed embeddings is used
        (useful for unit-testing without loading a full model).
    """

    def __init__(
        self,
        embed_dim: int = 768,
        feature_dim: int = 32,
        num_tool_types: int = 64,
        encoder_model_name: str | None = None,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.feature_dim = feature_dim

        # Base text encoder (placeholder — replace with real encoder)
        self.encoder_model_name = encoder_model_name
        self._encoder = None  # lazy-loaded on first forward call

        # Tool-type embedding table  (maps integer type-id → R^tool_embed_dim)
        _tool_embed_dim = feature_dim // 2
        self.tool_type_embed = nn.Embedding(num_tool_types, _tool_embed_dim)

        # Project raw features to feature_dim
        # raw = [cosine_sim(1), recency(1), token_len(1), tool_type(_tool_embed_dim)]
        raw_feat_dim = 3 + _tool_embed_dim
        self.feature_proj = nn.Linear(raw_feat_dim, feature_dim)

    # ------------------------------------------------------------------
    def _load_encoder(self) -> None:
        """Lazy-load the sentence-transformer encoder."""
        if self._encoder is not None:
            return
        if self.encoder_model_name is None:
            # Identity encoder for testing — embed_dim must match input
            self._encoder = nn.Identity()
            return
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._encoder = SentenceTransformer(self.encoder_model_name)
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for text encoding. "
                "Install it with: pip install sentence-transformers"
            ) from exc

    # ------------------------------------------------------------------
    def encode_text(self, texts: List[str]) -> torch.Tensor:
        """Encode a list of strings → tensor of shape (N, embed_dim)."""
        self._load_encoder()
        if isinstance(self._encoder, nn.Identity):
            raise RuntimeError(
                "No encoder_model_name was provided. "
                "Pass pre-computed embeddings directly via forward()."
            )
        import numpy as np

        embeddings = self._encoder.encode(texts, convert_to_numpy=True)
        return torch.tensor(np.array(embeddings), dtype=torch.float32)

    # ------------------------------------------------------------------
    def compute_features(
        self,
        e_q: torch.Tensor,            # (d,)
        e_memories: torch.Tensor,     # (N, d)
        token_lengths: torch.Tensor,  # (N,)   number of tokens per unit
        tool_type_ids: torch.Tensor,  # (N,)   integer type ids
        recency_indices: torch.Tensor,  # (N,) normalised recency in [0,1]
    ) -> torch.Tensor:
        """Compute the auxiliary feature vector f_i for each memory unit.

        Returns
        -------
        torch.Tensor
            Shape ``(N, feature_dim)``.
        """
        n = e_memories.size(0)

        # Cosine similarity between query and each memory unit
        cos_sim = F.cosine_similarity(
            e_q.unsqueeze(0).expand(n, -1), e_memories, dim=-1
        ).unsqueeze(-1)  # (N, 1)

        # Normalised token length  (log scale for stability)
        norm_len = torch.log1p(token_lengths.float()).unsqueeze(-1)  # (N, 1)

        # Recency
        recency = recency_indices.float().unsqueeze(-1)  # (N, 1)

        # Tool-type embedding
        tool_emb = self.tool_type_embed(tool_type_ids)  # (N, tool_embed_dim)

        raw = torch.cat([cos_sim, recency, norm_len, tool_emb], dim=-1)
        return self.feature_proj(raw)  # (N, feature_dim)

    # ------------------------------------------------------------------
    def forward(
        self,
        query_embed: torch.Tensor,        # (d,) pre-computed query embedding
        memory_embeds: torch.Tensor,      # (N, d) pre-computed memory embeds
        token_lengths: torch.Tensor,      # (N,)
        tool_type_ids: torch.Tensor,      # (N,)
        recency_indices: torch.Tensor,    # (N,)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (e_q, e_memories, features).

        Parameters
        ----------
        query_embed : torch.Tensor, shape (d,)
        memory_embeds : torch.Tensor, shape (N, d)
        token_lengths : torch.Tensor, shape (N,)
        tool_type_ids : torch.Tensor, shape (N,)
        recency_indices : torch.Tensor, shape (N,)  — values in [0, 1]

        Returns
        -------
        e_q : torch.Tensor, shape (d,)
        e_m : torch.Tensor, shape (N, d)
        f   : torch.Tensor, shape (N, feature_dim)
        """
        f = self.compute_features(
            query_embed, memory_embeds, token_lengths, tool_type_ids, recency_indices
        )
        return query_embed, memory_embeds, f
