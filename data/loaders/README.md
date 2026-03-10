# `data/loaders` — Dataset Loader Modules

## Purpose

Each loader wraps a raw or HuggingFace dataset into a unified format
consumed by the Memory Gates training and evaluation pipeline.

## Unified Example Format

Every loader yields Python dicts with the following keys:

```python
{
    "query":        str,          # the question / instruction
    "memory_units": List[str],    # tool outputs / context paragraphs
    "answer":       str,          # gold answer
    "metadata":     dict,         # dataset-specific extras (id, split, …)
}
```

## Files

| File | Loader | Dataset |
|---|---|---|
| `toolbench.py` | `ToolBenchLoader` | ToolBench (16k+ real-world APIs) |
| `hotpotqa.py`  | `HotpotQALoader`  | HotpotQA + 2WikiMultihopQA |
| `longbench.py` | `LongBenchLoader` | LongBench + ZeroSCROLLS |
