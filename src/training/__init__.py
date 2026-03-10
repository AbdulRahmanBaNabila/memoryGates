"""
training
========
Training pipeline for the Memory Gates selector.

Public surface
--------------
- ``MemoryGatesLoss``  : combined task + utility-matching + budget loss.
- ``Trainer``          : high-level training loop with logging and checkpointing.
"""

from .losses import MemoryGatesLoss
from .trainer import Trainer

__all__ = ["MemoryGatesLoss", "Trainer"]
