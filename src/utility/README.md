# `src/utility` — Counterfactual Utility Estimation

## Purpose

This module computes **causal utility labels** $u_i$ for each memory unit
$m_i$ using a high-capacity **teacher model** (GPT-4o or Llama-3-70B).
These labels supervise the gating network during training and are computed
**offline** — they are not required at inference time.

---

## Core Idea

A memory unit is *useful* if **removing it** changes the probability of
the correct answer:

$$u_i = \log P_T(y^* \mid q, M) - \log P_T(y^* \mid q, M \setminus m_i)$$

A high $u_i$ means the unit is causally important; a negative $u_i$ means
the unit may be a distractor.

Utilities are normalised into a probability distribution for KL training:

$$\tilde{u}_i = \text{softmax}(u_i / \tau_u)$$

---

## Computational Cost

Full ablation (one pass per unit) costs $O(N)$ teacher forward passes.
To keep this tractable, we restrict ablations to a **candidate subset**
$C \subseteq M$ where $|C| \ll N$, selected by similarity or recency.
This reduces cost to $O(|C|)$ per training example.

---

## Files

| File | Description |
|---|---|
| `teacher.py` | `TeacherModel` — unified interface for local (HuggingFace) and API (OpenAI) teacher models.  Exposes `log_prob(query, context, answer)`. |
| `counterfactual.py` | `CounterfactualEstimator` — orchestrates the full-context and leave-one-out passes, returns raw utilities and normalised distribution. |

---

## Usage

```python
from src.utility import TeacherModel, CounterfactualEstimator, normalise_utilities

teacher   = TeacherModel(backend="api", model="gpt-4o")
estimator = CounterfactualEstimator(teacher, candidate_set_size=10)

utilities = estimator.estimate(query, memory_units, answer)
u_tilde   = normalise_utilities(utilities, tau=1.0)
```
