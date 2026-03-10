# `notebooks/` — Jupyter Notebooks

Exploratory analysis and visualisation notebooks live here.

## Naming Convention

`NNN_<short_description>.ipynb`

| Notebook | Purpose |
|----------|---------|
| `001_data_exploration.ipynb` | Dataset statistics, memory unit length distributions |
| `002_utility_analysis.ipynb` | Visualise teacher utility scores vs baselines |
| `003_budget_curves.ipynb`    | Plot accuracy vs token-budget curves |
| `004_distractor_analysis.ipynb` | Distractor sensitivity experiments |

## Starting Jupyter

```bash
conda activate memory-gates
jupyter lab
```

> **Note:** Notebooks are not committed with outputs.  Clear outputs before
> committing: `jupyter nbconvert --ClearOutputPreprocessor.enabled=True --inplace *.ipynb`
