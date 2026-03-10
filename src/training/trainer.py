"""
src/training/trainer.py
========================
High-level training loop for Memory Gates.

Handles:
  - epoch iteration and gradient updates
  - validation after each epoch
  - checkpoint saving (best model by validation loss)
  - optional W&B logging
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR, SequentialLR
from torch.utils.data import DataLoader

from .losses import LossComponents, MemoryGatesLoss

log = logging.getLogger(__name__)


class Trainer:
    """Training orchestrator for the Memory Gates selector.

    Parameters
    ----------
    selector : nn.Module
        The full selector model (encoder + attention + gating network).
    student : nn.Module
        Student language model (frozen or partially trainable).
    loss_fn : MemoryGatesLoss
    train_dataloader : DataLoader
    val_dataloader : DataLoader
    config : dict or OmegaConf DictConfig
        Training hyperparameters from ``configs/default.yaml``.
    checkpoint_dir : Path or str
        Where to save model checkpoints.
    """

    def __init__(
        self,
        selector: nn.Module,
        student: nn.Module,
        loss_fn: MemoryGatesLoss,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader,
        config: Any,
        checkpoint_dir: str | Path = "models/checkpoints",
    ) -> None:
        self.selector = selector
        self.student = student
        self.loss_fn = loss_fn
        self.train_dl = train_dataloader
        self.val_dl = val_dataloader
        self.config = config
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # ── Optimiser ────────────────────────────────────────────────────
        lr = float(getattr(config, "learning_rate", 1e-4))
        self.optimizer = AdamW(
            list(selector.parameters()),
            lr=lr,
            weight_decay=1e-2,
        )

        # ── LR scheduler: linear warm-up → constant ─────────────────────
        warmup_steps = int(getattr(config, "warmup_steps", 100))
        warmup_sched = LinearLR(
            self.optimizer, start_factor=1e-3, end_factor=1.0, total_iters=warmup_steps
        )
        self.scheduler = warmup_sched  # can extend to cosine decay later

        self._best_val_loss: float = float("inf")
        self._global_step: int = 0

        # ── W&B ──────────────────────────────────────────────────────────
        self._wandb = None
        if getattr(config, "use_wandb", False):
            try:
                import wandb  # type: ignore

                self._wandb = wandb
                wandb.init(
                    project=getattr(config, "wandb_project", "memory-gates"),
                    entity=getattr(config, "wandb_entity", None),
                    config=dict(config),
                )
            except ImportError:
                log.warning("wandb not installed — skipping W&B logging.")

    # ------------------------------------------------------------------
    def fit(self, epochs: int | None = None) -> None:
        """Run the full training loop.

        Parameters
        ----------
        epochs : int or None
            Number of epochs.  Defaults to ``config.epochs``.
        """
        n_epochs = epochs or int(getattr(self.config, "epochs", 10))
        log.info("Starting training for %d epochs.", n_epochs)

        for epoch in range(1, n_epochs + 1):
            train_loss = self._train_epoch(epoch)
            val_loss   = self._val_epoch(epoch)

            log.info(
                "Epoch %d/%d  |  train_loss=%.4f  val_loss=%.4f",
                epoch, n_epochs, train_loss, val_loss,
            )

            if val_loss < self._best_val_loss:
                self._best_val_loss = val_loss
                self._save_checkpoint(epoch, val_loss, tag="best")
                log.info("  ↳ new best checkpoint saved (val_loss=%.4f)", val_loss)

            if self._wandb:
                self._wandb.log(
                    {"train/loss": train_loss, "val/loss": val_loss, "epoch": epoch}
                )

        self._save_checkpoint(n_epochs, val_loss, tag="final")
        log.info("Training complete. Best val_loss=%.4f", self._best_val_loss)

    # ------------------------------------------------------------------
    def _train_epoch(self, epoch: int) -> float:
        self.selector.train()
        total_loss = 0.0

        for batch in self.train_dl:
            self.optimizer.zero_grad()
            loss_components: LossComponents = self._forward_batch(batch)
            loss_components.total.backward()

            clip = float(getattr(self.config, "gradient_clip", 1.0))
            nn.utils.clip_grad_norm_(self.selector.parameters(), clip)

            self.optimizer.step()
            self.scheduler.step()

            total_loss += loss_components.total.item()
            self._global_step += 1

            if self._wandb and self._global_step % 50 == 0:
                self._wandb.log({
                    "train/step_loss": loss_components.total.item(),
                    "train/task_loss":   loss_components.task.item(),
                    "train/gate_loss":   loss_components.gate.item(),
                    "train/budget_loss": loss_components.budget.item(),
                    "global_step": self._global_step,
                })

        return total_loss / max(1, len(self.train_dl))

    def _val_epoch(self, epoch: int) -> float:
        self.selector.eval()
        total_loss = 0.0

        with torch.no_grad():
            for batch in self.val_dl:
                loss_components = self._forward_batch(batch)
                total_loss += loss_components.total.item()

        return total_loss / max(1, len(self.val_dl))

    # ------------------------------------------------------------------
    def _forward_batch(self, batch: dict) -> LossComponents:
        """Single forward pass — to be implemented with actual batch format.

        This is a placeholder that subclasses or external callers should
        override to match the specific DataLoader output format.
        """
        raise NotImplementedError(
            "_forward_batch must be implemented by a Trainer subclass or "
            "monkey-patched to match your DataLoader's batch schema."
        )

    # ------------------------------------------------------------------
    def _save_checkpoint(self, epoch: int, val_loss: float, tag: str = "") -> None:
        suffix = f"_{tag}" if tag else ""
        path = self.checkpoint_dir / f"selector_epoch{epoch:03d}{suffix}.pt"
        torch.save(
            {
                "epoch": epoch,
                "global_step": self._global_step,
                "val_loss": val_loss,
                "selector_state_dict": self.selector.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            },
            path,
        )
        log.debug("Checkpoint saved: %s", path)
