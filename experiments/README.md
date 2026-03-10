# `experiments/` — Experiment Configs & Results

## Structure

```
experiments/
├── configs/          # Per-experiment YAML overrides (committed)
│   └── exp_001_baseline.yaml
└── results/          # Output files — metrics, plots, logs  (git-ignored)
```

## Running an Experiment

Each experiment config inherits from `configs/default.yaml` and overrides
only the relevant hyperparameters:

```bash
conda activate memory-gates
python -m src.training.trainer --config configs/default.yaml \
       --overrides experiments/configs/exp_001_baseline.yaml
```

## Naming Convention

`exp_<NNN>_<short_description>.yaml`

| ID | Description |
|----|-------------|
| 001 | MLP gating baseline (no attention, no utility supervision) |
| 002 | Attention gating + utility matching (full P2 model) |
| 003 | Budget sensitivity sweep |
| 004 | Distractor robustness evaluation |
