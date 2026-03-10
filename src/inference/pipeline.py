"""
src/inference/pipeline.py
=========================
End-to-end Memory Gates inference pipeline.

The teacher model is NOT required at inference time.  The pipeline is:

    1. Encode query and memory units.
    2. Compute query-to-set attention summary.
    3. Compute gate scores via GatingNetwork.
    4. Select memory subset under token budget (budget_select).
    5. Run student LLM on [query || selected_context].
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, List

import torch

log = logging.getLogger(__name__)


class InferencePipeline:
    """Full Memory Gates inference pipeline.

    Parameters
    ----------
    encoder : EmbeddingEncoder
    attention : QuerySetAttention
    gating : GatingNetwork
    student_model : Any
        HuggingFace CausalLM model.
    tokenizer : Any
        HuggingFace tokenizer.
    token_budget : int
        Maximum context tokens passed to the student.
    device : str or torch.device
    """

    def __init__(
        self,
        encoder: Any,
        attention: Any,
        gating: Any,
        student_model: Any,
        tokenizer: Any,
        token_budget: int = 2048,
        device: str | torch.device = "cpu",
    ) -> None:
        self.encoder = encoder
        self.attention = attention
        self.gating = gating
        self.student = student_model
        self.tokenizer = tokenizer
        self.token_budget = token_budget
        self.device = torch.device(device)

    # ------------------------------------------------------------------
    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        student_model_path: str | Path,
        config: Any,
    ) -> "InferencePipeline":
        """Build a pipeline from a saved selector checkpoint.

        Parameters
        ----------
        checkpoint_path : str or Path
            Path to ``.pt`` checkpoint produced by ``Trainer``.
        student_model_path : str or Path
            Path to the (possibly quantised) student model directory.
        config : dict-like
            Configuration matching ``configs/default.yaml``.

        Returns
        -------
        InferencePipeline
        """
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        from src.selector import EmbeddingEncoder, GatingNetwork, QuerySetAttention

        embed_dim   = int(getattr(config.selector, "embed_dim", 768))
        feature_dim = int(getattr(config.selector, "feature_dim", 32))
        num_heads   = int(getattr(config.selector, "num_attention_heads", 8))

        encoder   = EmbeddingEncoder(embed_dim=embed_dim, feature_dim=feature_dim)
        attention = QuerySetAttention(embed_dim=embed_dim, num_heads=num_heads)
        gating    = GatingNetwork(embed_dim=embed_dim, feature_dim=feature_dim)

        # ── Load selector weights ────────────────────────────────────────
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state = ckpt.get("selector_state_dict", ckpt)
        # Split state dict by submodule prefix
        def _load_prefix(module: torch.nn.Module, prefix: str) -> None:
            sub = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
            if sub:
                module.load_state_dict(sub, strict=False)

        _load_prefix(encoder,   "encoder.")
        _load_prefix(attention, "attention.")
        _load_prefix(gating,    "gating.")
        log.info("Selector weights loaded from %s", checkpoint_path)

        # ── Load student model ───────────────────────────────────────────
        log.info("Loading student model from %s…", student_model_path)
        tokenizer = AutoTokenizer.from_pretrained(str(student_model_path))
        student = AutoModelForCausalLM.from_pretrained(
            str(student_model_path),
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        student.eval()

        return cls(
            encoder=encoder,
            attention=attention,
            gating=gating,
            student_model=student,
            tokenizer=tokenizer,
            token_budget=int(getattr(config.budget, "token_budget", 2048)),
        )

    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict(
        self,
        query: str,
        memory_units: List[str],
        query_embed: torch.Tensor | None = None,
        memory_embeds: torch.Tensor | None = None,
    ) -> str:
        """Run the full pipeline and return the generated answer.

        Parameters
        ----------
        query : str
        memory_units : list of str
            All tool outputs available for this query.
        query_embed : torch.Tensor or None
            Pre-computed query embedding.  If None, text encoding is used.
        memory_embeds : torch.Tensor or None
            Pre-computed memory embeddings.  If None, text encoding is used.

        Returns
        -------
        str
            Generated answer from the student LLM.
        """
        from src.selector import budget_select

        n = len(memory_units)

        # ── Step 1: Encode ───────────────────────────────────────────────
        if query_embed is None or memory_embeds is None:
            all_texts = [query] + memory_units
            embeds = self.encoder.encode_text(all_texts)
            query_embed   = embeds[0]
            memory_embeds = embeds[1:]

        token_lengths = torch.tensor(
            [len(self.tokenizer.encode(u)) for u in memory_units],
            dtype=torch.long,
        )
        tool_type_ids    = torch.zeros(n, dtype=torch.long)   # default: all same type
        recency_indices  = torch.linspace(0, 1, n)            # simple recency proxy

        e_q, e_m, f = self.encoder(
            query_embed, memory_embeds, token_lengths, tool_type_ids, recency_indices
        )

        # ── Step 2: Attention ────────────────────────────────────────────
        s, _ = self.attention(e_q, e_m)

        # ── Step 3: Gate ─────────────────────────────────────────────────
        gates, _ = self.gating(e_q, e_m, s, f)

        # ── Step 4: Select ───────────────────────────────────────────────
        selected, _ = budget_select(memory_units, gates, self.token_budget, token_lengths)
        log.info("Selected %d / %d memory units.", len(selected), n)

        # ── Step 5: Student LLM ──────────────────────────────────────────
        context_text = "\n\n".join(
            f"[Tool Output {i+1}]\n{u}" for i, u in enumerate(selected)
        )
        prompt = f"Context:\n{context_text}\n\nQuestion: {query}\nAnswer:"

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        output_ids = self.student.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
        )
        answer_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(answer_ids, skip_special_tokens=True)
