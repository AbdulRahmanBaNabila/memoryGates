"""
src/utility/teacher.py
======================
Unified interface to the teacher language model used for utility estimation.

The teacher can be either:
  * A **local** HuggingFace model (e.g. Llama-3-70B).
  * An **API** model accessed via the OpenAI client (e.g. GPT-4o).

Both backends expose the same ``log_prob`` method which returns
log P_T(y* | q, context).
"""

from __future__ import annotations

import logging
import math
import os
from typing import List

log = logging.getLogger(__name__)


class TeacherModel:
    """Thin wrapper around a teacher LLM with a unified ``log_prob`` interface.

    Parameters
    ----------
    backend : str
        ``"api"`` (OpenAI) or ``"local"`` (HuggingFace).
    model : str
        Model identifier (e.g. ``"gpt-4o"`` or ``"meta-llama/Meta-Llama-3-70B"``).
    temperature : float
        Sampling temperature — keep at 0.0 for deterministic utility scores.
    device_map : str
        ``"auto"`` for automatic device placement (local backend only).
    """

    def __init__(
        self,
        backend: str = "api",
        model: str = "gpt-4o",
        temperature: float = 0.0,
        device_map: str = "auto",
    ) -> None:
        self.backend = backend
        self.model = model
        self.temperature = temperature
        self.device_map = device_map

        self._client = None    # OpenAI client (API backend)
        self._hf_model = None  # HuggingFace model (local backend)
        self._tokenizer = None

    # ------------------------------------------------------------------
    def _ensure_api_client(self) -> None:
        if self._client is not None:
            return
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:
            raise ImportError("openai package required for API backend.") from exc

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY environment variable is not set. "
                "Export it before using the API teacher backend."
            )
        self._client = OpenAI(api_key=api_key)

    def _ensure_local_model(self) -> None:
        if self._hf_model is not None:
            return
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
            import torch
        except ImportError as exc:
            raise ImportError("transformers and torch required for local backend.") from exc

        log.info("Loading teacher model %s (local)…", self.model)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model)
        self._hf_model = AutoModelForCausalLM.from_pretrained(
            self.model,
            device_map=self.device_map,
            torch_dtype="auto",
        )
        self._hf_model.eval()
        log.info("Teacher model loaded.")

    # ------------------------------------------------------------------
    def log_prob(
        self,
        query: str,
        context: List[str],
        answer: str,
    ) -> float:
        """Return log P_T(answer | query, context).

        Parameters
        ----------
        query : str
        context : list of str
            Memory units included in the prompt.
        answer : str
            The reference / gold answer.

        Returns
        -------
        float
            Log-probability (negative; closer to 0 is better).
        """
        if self.backend == "api":
            return self._log_prob_api(query, context, answer)
        return self._log_prob_local(query, context, answer)

    # ------------------------------------------------------------------
    def _build_prompt(self, query: str, context: List[str]) -> str:
        ctx_text = "\n\n".join(f"[Tool Output {i+1}]\n{c}" for i, c in enumerate(context))
        return f"Context:\n{ctx_text}\n\nQuestion: {query}\nAnswer:"

    def _log_prob_api(self, query: str, context: List[str], answer: str) -> float:
        """Estimate log P via the OpenAI logprobs endpoint."""
        self._ensure_api_client()
        prompt = self._build_prompt(query, context)

        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer},
            ],
            max_tokens=0,       # We only want logprobs, not new tokens
            logprobs=True,
            temperature=0,
        )
        # Sum token log-probs for the answer tokens
        try:
            lp = sum(
                tok.logprob
                for tok in response.choices[0].logprobs.content
            )
        except (AttributeError, TypeError):
            log.warning("Could not extract logprobs from API response; returning -inf.")
            lp = -math.inf
        return float(lp)

    def _log_prob_local(self, query: str, context: List[str], answer: str) -> float:
        """Compute log P exactly via teacher model forward pass."""
        import torch

        self._ensure_local_model()
        prompt = self._build_prompt(query, context)
        full_text = prompt + " " + answer

        inputs = self._tokenizer(full_text, return_tensors="pt").to(
            self._hf_model.device
        )
        prompt_len = len(
            self._tokenizer(prompt, return_tensors="pt")["input_ids"][0]
        )

        with torch.no_grad():
            out = self._hf_model(**inputs, labels=inputs["input_ids"])

        # out.loss is the mean NLL over the *entire* sequence.
        # We re-compute it over answer tokens only.
        logits = out.logits[0, prompt_len - 1 : -1]   # (answer_len, vocab)
        labels = inputs["input_ids"][0, prompt_len:]   # (answer_len,)
        lp = -torch.nn.functional.cross_entropy(
            logits, labels, reduction="sum"
        ).item()
        return float(lp)
