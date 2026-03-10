"""
utility
=======
Teacher-based counterfactual utility estimation for memory units.

Public surface
--------------
- ``TeacherModel``          : thin wrapper around local or API teacher LLM.
- ``CounterfactualEstimator``: computes u_i = log P_T(y*|q,M) - log P_T(y*|q,M\\m_i)
- ``normalise_utilities``   : converts raw utilities to softmax distribution ũ_i.
"""

from .teacher import TeacherModel
from .counterfactual import CounterfactualEstimator, normalise_utilities

__all__ = [
    "TeacherModel",
    "CounterfactualEstimator",
    "normalise_utilities",
]
