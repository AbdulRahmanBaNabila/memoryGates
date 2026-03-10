# Memory Gates (P2 Memory)

> **Causal utility-guided memory selection for tool-augmented LLM reasoning.**
>
> *Abdulrahman Muammar Ali Banabila — March 2026*

---

## Overview

Memory Gates introduces a learned **gating selector** that decides which tool
outputs (memory units) a student LLM should see — before it has to reason over
them.  Importance scores are derived from **counterfactual utility estimates**
produced by a high-capacity teacher model, providing direct causal supervision
instead of relying on heuristics like recency or similarity.

```
query + tool outputs  →  Selector (gating network)  →  subset S ⊆ M
                                                            ↓
                                               Student LLM  →  answer
```

The result is a system that operates under a strict **token budget** $B$ while
retaining only the causally necessary information — outperforming RAG-style and
attention-pruning baselines on ToolBench, HotpotQA, and LongBench.

---

## Repository Structure

```
memoryGates/
├── README.md                   ← you are here
├── CHANGELOG.md
├── environment.yml             ← reproducible conda environment (pinned)
├── pyproject.toml              ← package metadata & tool configuration
├── .gitignore
│
├── scripts/
│   ├── setup_env.sh            ← create / update conda environment
│   ├── download_datasets.py    ← fetch all benchmark datasets
│   └── download_models.py      ← download student / teacher model weights
│
├── configs/
│   ├── default.yaml            ← base configuration (all hyperparameters)
│   ├── datasets/               ← per-dataset config overrides
│   │   ├── toolbench.yaml
│   │   ├── hotpotqa.yaml
│   │   └── longbench.yaml
│   └── models/
│       ├── student.yaml        ← Llama-3-8B (4-bit, RTX 4080)
│       └── teacher.yaml        ← GPT-4o (API) or Llama-3-70B (local)
│
├── data/
│   ├── README.md
│   ├── raw/                    ← downloaded files  (git-ignored)
│   ├── processed/              ← tokenised cache   (git-ignored)
│   └── loaders/                ← Python data loaders (committed)
│       ├── toolbench.py
│       ├── hotpotqa.py
│       └── longbench.py
│
├── src/
│   ├── selector/               ← embedding encoder, attention, gating
│   ├── utility/                ← teacher model + counterfactual estimation
│   ├── training/               ← combined loss + training loop
│   ├── inference/              ← end-to-end inference pipeline
│   └── evaluation/             ← metrics + baselines (RAG, recency, attn)
│
├── experiments/
│   ├── configs/                ← per-experiment YAML overrides (committed)
│   └── results/                ← outputs: metrics, plots, logs (git-ignored)
│
├── notebooks/                  ← Jupyter analysis notebooks
└── tests/                      ← pytest unit tests
```

---

## Quickstart

### 1 — Set up the environment

```bash
bash scripts/setup_env.sh
conda activate memory-gates
```

### 2 — Download datasets

```bash
python scripts/download_datasets.py --datasets hotpotqa longbench
```

### 3 — Download model weights

```bash
export HF_TOKEN="your_huggingface_token"
python scripts/download_models.py --models student
```

### 4 — Run tests

```bash
pytest
```

---

## Key Concepts

| Concept | Symbol | Description |
|---------|--------|-------------|
| Memory unit | $m_i$ | A single tool output |
| Gate score | $g_i$ | Learned importance ∈ (0, 1) |
| Token budget | $B$ | Max tokens passed to student LLM |
| Utility | $u_i$ | Causal contribution: $\log P_T(y^*\|q,M) - \log P_T(y^*\|q,M\setminus m_i)$ |

---

## Module Documentation

Each `src/` subdirectory contains its own `README.md` with architecture
diagrams and usage examples:

- [src/selector/](src/selector/README.md) — gating network
- [src/utility/](src/utility/README.md) — counterfactual estimation
- [src/training/](src/training/README.md) — training objective
- [src/inference/](src/inference/README.md) — inference pipeline
- [src/evaluation/](src/evaluation/README.md) — metrics & baselines

---

## Citation

```bibtex
@techreport{banabila2026memorygates,
  title  = {Memory Gates: Causal Utility-Guided Memory Selection for
            Tool-Augmented LLM Reasoning},
  author = {Banabila, Abdulrahman Muammar Ali},
  year   = {2026},
  month  = {March},
}
```

---

## License

MIT
