"""
data/loaders/toolbench.py
=========================
Loader for ToolBench interaction traces.

ToolBench must be downloaded manually.  See scripts/download_datasets.py
for instructions and data/raw/toolbench/ for the expected file layout.

Each interaction trace is converted into the unified Memory Gates example
format:  {query, memory_units, answer, metadata}.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Generator, List

log = logging.getLogger(__name__)


class ToolBenchLoader:
    """Load and iterate over ToolBench interaction traces.

    Parameters
    ----------
    data_dir : str or Path
        Path to ``data/raw/toolbench/``.
    split : str
        One of ``"train"``, ``"val"``, ``"test"``.
    max_tools_per_trace : int
        Maximum number of tool outputs to include per example.
    """

    def __init__(
        self,
        data_dir: str | Path = "data/raw/toolbench",
        split: str = "train",
        max_tools_per_trace: int = 20,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.max_tools_per_trace = max_tools_per_trace

        self._split_file = self.data_dir / f"{split}.json"
        if not self._split_file.exists():
            log.warning(
                "ToolBench split file not found: %s — "
                "run scripts/download_datasets.py first.",
                self._split_file,
            )

    # ------------------------------------------------------------------
    def __iter__(self) -> Generator[Dict, None, None]:
        """Yield examples one at a time."""
        if not self._split_file.exists():
            raise FileNotFoundError(
                f"ToolBench data not found at {self._split_file}. "
                "Run: python scripts/download_datasets.py --datasets toolbench"
            )

        with self._split_file.open(encoding="utf-8") as fh:
            data = json.load(fh)

        for record in data:
            yield self._parse(record)

    def __len__(self) -> int:
        if not self._split_file.exists():
            return 0
        with self._split_file.open() as fh:
            return len(json.load(fh))

    # ------------------------------------------------------------------
    def _parse(self, record: dict) -> Dict:
        """Convert a raw ToolBench record to the unified format."""
        tool_outputs: List[str] = [
            str(step.get("tool_response", ""))
            for step in record.get("tool_calls", [])
        ][: self.max_tools_per_trace]

        return {
            "query":        record.get("query", ""),
            "memory_units": tool_outputs,
            "answer":       record.get("answer", ""),
            "metadata": {
                "id":      record.get("id", ""),
                "dataset": "toolbench",
                "split":   self.split,
            },
        }
