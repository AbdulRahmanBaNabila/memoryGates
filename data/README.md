# `data/` — Dataset Storage & Loaders

## Directory Layout

```
data/
├── raw/           # Raw downloaded files  (git-ignored — NOT committed)
├── processed/     # Tokenised / cached datasets  (git-ignored)
└── loaders/       # Python loader modules (committed)
```

## Populating `raw/`

Run the download script (requires the conda env to be active):

```bash
python scripts/download_datasets.py --datasets all
```

See [scripts/download_datasets.py](../scripts/download_datasets.py) and each
dataset config under [configs/datasets/](../configs/datasets/) for details.

## Dataset Summary

| Dataset | Task | Download |
|---------|------|----------|
| ToolBench | Tool-use traces | Manual (see script) |
| HotpotQA | Multi-hop QA | HuggingFace |
| 2WikiMultihopQA | Multi-hop QA | HuggingFace |
| ALFWorld | Text-based RL | `alfworld` pip package |
| LongBench | Long-context eval | HuggingFace |
| ZeroSCROLLS | Long-context eval | HuggingFace |
