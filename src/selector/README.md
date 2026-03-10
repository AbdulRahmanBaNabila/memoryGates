# `src/selector` — Memory Gating & Budget-Constrained Selection

## Purpose

This module implements the **selector** component of the Memory Gates framework.
Given a query and a set of memory units (tool outputs), the selector assigns an
importance score $g_i \in (0, 1)$ to each unit and then greedily selects a
**budget-constrained subset** $S \subseteq M$ to pass to the student LLM.

---

## Architecture Overview

```
query  ──► EmbeddingEncoder ──► e_q ─────────────────────────────┐
                                                                   │
memory ──► EmbeddingEncoder ──► {e_i} ──► QuerySetAttention ──► s │
units                            │                                 │
                                 │  extra features f_i             │
                                 └─────────────────────────────────┘
                                                  │
                                            GatingNetwork
                                                  │
                                             g_i = σ(z_i)
                                                  │
                                           budget_select(g, B)
                                                  │
                                              subset S
```

---

## Files

| File | Description |
|---|---|
| `embeddings.py` | `EmbeddingEncoder` — encodes queries and memory units into $\mathbb{R}^d$ using a lightweight encoder. Also computes extra feature vector $f_i$ (cosine sim, recency, tool-type, length). |
| `attention.py` | `QuerySetAttention` — cross-attention between query projection $q'$ and key projections $\{k_i\}$, producing a global summary vector $s$. |
| `gating.py` | `GatingNetwork` — computes selector logit $z_i = w^T [e_q \| e_i \| s \| f_i]$ and gate $g_i = \sigma(z_i)$. Also exports `budget_select` which ranks units by $g_i / |m_i|$ and greedily fills the token budget $B$. |

---

## Key Equations

$$x_i = [e_q \| e_i \| (e_q \odot e_i) \| (e_q - e_i) \| f_i]$$

$$\alpha_i = \text{softmax}\!\left(\frac{q'^T k_i}{\sqrt{d}}\right), \quad s = \sum_i \alpha_i W_v e_i$$

$$g_i = \sigma(w^T [e_q \| e_i \| s \| f_i])$$

$$S = \text{TopBudget}(M,\, g,\, B)$$

---

## Usage

```python
from src.selector import EmbeddingEncoder, QuerySetAttention, GatingNetwork, budget_select

encoder  = EmbeddingEncoder(embed_dim=768, feature_dim=32)
attn     = QuerySetAttention(embed_dim=768, num_heads=8)
gating   = GatingNetwork(embed_dim=768, feature_dim=32)

e_q, e_m, f = encoder(query, memory_units)
s            = attn(e_q, e_m)
gates        = gating(e_q, e_m, s, f)
subset       = budget_select(memory_units, gates, token_budget=2048)
```
