"""
data/loaders/longbench.py
==========================
Loader for LongBench and ZeroSCROLLS datasets.

These datasets are used for evaluating performance under strict token
budgets — measuring how accuracy degrades as context is compressed.
"""

from __future__ import annotations

import logging
from typing import Dict, Generator, List

log = logging.getLogger(__name__)

_SUPPORTED = {
    "longbench":   "THUDM/LongBench",
    "zeroscrolls": "tau/zero_scrolls",
}


class LongBenchLoader:
    """Load LongBench or ZeroSCROLLS from HuggingFace datasets.

    Parameters
    ----------
    dataset_name : str
        ``"longbench"`` or ``"zeroscrolls"``.
    subset : str
        Dataset-specific subset (e.g. ``"hotpotqa"`` for LongBench).
    split : str
        ``"test"`` (LongBench only has test; ZeroSCROLLS has validation).
    cache_dir : str or None
    chunk_size : int
        Split long documents into chunks of this size (in words) to create
        individual memory units.
    """

    def __init__(
        self,
        dataset_name: str = "longbench",
        subset: str = "hotpotqa",
        split: str = "test",
        cache_dir: str | None = None,
        chunk_size: int = 200,
    ) -> None:
        if dataset_name not in _SUPPORTED:
            raise ValueError(
                f"Unknown dataset: {dataset_name!r}. Choose from {list(_SUPPORTED)}."
            )
        self.dataset_name = dataset_name
        self.subset = subset
        self.split = split
        self.cache_dir = cache_dir or f"data/raw/{dataset_name}"
        self.chunk_size = chunk_size
        self._dataset = None

    # ------------------------------------------------------------------
    def _load(self):
        if self._dataset is not None:
            return
        try:
            from datasets import load_dataset  # type: ignore
        except ImportError as exc:
            raise ImportError("Install 'datasets': pip install datasets") from exc

        repo_id = _SUPPORTED[self.dataset_name]
        log.info("Loading %s/%s (%s) from HuggingFace…",
                 self.dataset_name, self.subset, self.split)
        self._dataset = load_dataset(
            repo_id,
            name=self.subset,
            split=self.split,
            cache_dir=self.cache_dir,
        )

    # ------------------------------------------------------------------
    def __iter__(self) -> Generator[Dict, None, None]:
        self._load()
        for record in self._dataset:
            yield self._parse(record)

    def __len__(self) -> int:
        self._load()
        return len(self._dataset)

    # ------------------------------------------------------------------
    def _chunk_text(self, text: str) -> List[str]:
        """Split a long document into word-based chunks."""
        words = text.split()
        return [
            " ".join(words[i: i + self.chunk_size])
            for i in range(0, len(words), self.chunk_size)
        ]

    def _parse(self, record: dict) -> Dict:
        """Convert a LongBench/ZeroSCROLLS record to unified format."""
        context_text = record.get("context", record.get("input", ""))
        memory_units = self._chunk_text(context_text)

        answers = record.get("answers", record.get("answer", ""))
        if isinstance(answers, list):
            answer = answers[0] if answers else ""
        else:
            answer = str(answers)

        return {
            "query":        record.get("input", record.get("question", "")),
            "memory_units": memory_units,
            "answer":       answer,
            "metadata": {
                "id":      record.get("_id", ""),
                "dataset": self.dataset_name,
                "subset":  self.subset,
                "split":   self.split,
            },
        }
