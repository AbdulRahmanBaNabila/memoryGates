# `src/training` — Memory Gates Training Pipeline

## Purpose

This module implements the **training objective** and the **training loop**
for the Memory Gates gating network.

---

## Loss Function

The total loss is a weighted sum of three terms:

$$\mathcal{L} = \mathcal{L}_{\text{task}} + \lambda_1 \mathcal{L}_{\text{gate}} + \lambda_2 \mathcal{L}_{\text{budget}}$$

| Term | Formula | Purpose |
|------|---------|---------|
| $\mathcal{L}_{\text{task}}$ | $\text{CE}(P_S(y \mid q, S),\, y^*)$ | Student answer accuracy on selected subset |
| $\mathcal{L}_{\text{gate}}$ | $\text{KL}(\tilde{u} \,\|\, \hat{g})$ | Align gate distribution with teacher utility labels |
| $\mathcal{L}_{\text{budget}}$ | $\left(\sum_i g_i |m_i| - B\right)^2$ | Soft budget adherence |

---

## Files

| File | Description |
|---|---|
| `losses.py` | `MemoryGatesLoss` — computes all three loss components and their weighted sum. |
| `trainer.py` | `Trainer` — orchestrates epochs, gradient updates, validation, checkpointing, and W&B logging. |

---

## Usage

```python
from src.training import MemoryGatesLoss, Trainer

loss_fn = MemoryGatesLoss(lambda1=1.0, lambda2=0.01)
trainer = Trainer(
    selector=selector,
    student=student_model,
    loss_fn=loss_fn,
    train_dataloader=train_dl,
    val_dataloader=val_dl,
    config=cfg,
)
trainer.fit(epochs=10)
```
