# `src/inference` — Memory Gates Inference Pipeline

## Purpose

This module runs the **end-to-end inference pipeline** at deployment time.
The teacher model is **not required** — only the trained gating selector and
the student LLM are used.

---

## Pipeline Steps

```
1. Encode query + memory units → embeddings
2. Run QuerySetAttention      → summary vector s
3. Run GatingNetwork          → gate scores g_i
4. budget_select(g, B)        → subset S
5. student_llm([q || concat(S)]) → answer ŷ
```

---

## Files

| File | Description |
|---|---|
| `pipeline.py` | `InferencePipeline` — wires together encoder, attention, gating, selection, and student LLM into a single `predict()` call. |

---

## Usage

```python
from src.inference import InferencePipeline

pipeline = InferencePipeline.from_checkpoint(
    checkpoint_path="models/checkpoints/selector_best.pt",
    student_model_path="models/pretrained/student",
    config=cfg,
)

answer = pipeline.predict(
    query="What is the capital of France?",
    memory_units=["Paris is the capital of France.", "The Eiffel Tower is in Paris."],
)
```
