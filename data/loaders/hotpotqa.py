"""
data/loaders/hotpotqa.py
=========================
Loader for HotpotQA and 2WikiMultihopQA datasets.

Each context paragraph is treated as one memory unit, directly matching
the "multi-hop bridge" structure described in the paper.
"""

from __future__ import annotations

import logging
from typing import Dict, Generator, List

log = logging.getLogger(__name__)

_HF_CONFIGS = {
    "hotpotqa":       ("hotpot_qa", "distractor"),
    "2wikimultihopqa": ("voidful/2WikiMultihopQA", None),
}


class HotpotQALoader:
    """Load HotpotQA or 2WikiMultihopQA from HuggingFace datasets.

    Parameters
    ----------
    dataset_name : str
        ``"hotpotqa"`` or ``"2wikimultihopqa"``.
    split : str
        ``"train"``, ``"validation"``, or ``"test"``.
    cache_dir : str or None
        HuggingFace cache directory (defaults to ``data/raw/<name>``).
    max_context_paragraphs : int
        Maximum paragraphs to include as memory units.
    """

    def __init__(
        self,
        dataset_name: str = "hotpotqa",
        split: str = "validation",
        cache_dir: str | None = None,
        max_context_paragraphs: int = 10,
    ) -> None:
        if dataset_name not in _HF_CONFIGS:
            raise ValueError(
                f"Unknown dataset: {dataset_name!r}. "
                f"Choose from {list(_HF_CONFIGS)}."
            )
        self.dataset_name = dataset_name
        self.split = split
        self.cache_dir = cache_dir or f"data/raw/{dataset_name}"
        self.max_paragraphs = max_context_paragraphs
        self._dataset = None

    # ------------------------------------------------------------------
    def _load(self):
        if self._dataset is not None:
            return
        try:
            from datasets import load_dataset  # type: ignore
        except ImportError as exc:
            raise ImportError("Install 'datasets': pip install datasets") from exc

        repo_id, config = _HF_CONFIGS[self.dataset_name]
        kwargs = {"path": repo_id, "split": self.split, "cache_dir": self.cache_dir}
        if config:
            kwargs["name"] = config
        log.info("Loading %s/%s from HuggingFace…", self.dataset_name, self.split)
        self._dataset = load_dataset(**kwargs)

    # ------------------------------------------------------------------
    def __iter__(self) -> Generator[Dict, None, None]:
        self._load()
        for record in self._dataset:
            yield self._parse(record)

    def __len__(self) -> int:
        self._load()
        return len(self._dataset)

    # ------------------------------------------------------------------
    def _parse(self, record: dict) -> Dict:
        """Convert a HotpotQA record to the unified Memory Gates format."""
        # HotpotQA context: {"title": [...], "sentences": [[...]]}
        raw_context = record.get("context", {})
        paragraphs: List[str] = []

        if isinstance(raw_context, dict):
            sentences_lists = raw_context.get("sentences", [])
            for sent_list in sentences_lists[: self.max_paragraphs]:
                paragraphs.append(" ".join(sent_list))
        elif isinstance(raw_context, list):
            # 2WikiMultihopQA may have list format
            for item in raw_context[: self.max_paragraphs]:
                paragraphs.append(str(item))

        return {
            "query":        record.get("question", ""),
            "memory_units": paragraphs,
            "answer":       record.get("answer", ""),
            "metadata": {
                "id":           record.get("_id", record.get("id", "")),
                "dataset":      self.dataset_name,
                "split":        self.split,
                "answer_type":  record.get("type", ""),
            },
        }
