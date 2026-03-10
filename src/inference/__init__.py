"""
inference
=========
End-to-end Memory Gates inference pipeline.

Public surface
--------------
- ``InferencePipeline`` : gate → select → student LLM forward pass.
"""

from .pipeline import InferencePipeline

__all__ = ["InferencePipeline"]
