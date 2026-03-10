"""
tests/test_utility.py
=====================
Unit tests for src/utility (normalise_utilities, CounterfactualEstimator).
"""

import math

import pytest
import torch

from src.utility import normalise_utilities


class TestNormaliseUtilities:
    def test_sums_to_one(self):
        u = torch.tensor([1.0, 2.0, 0.5, -1.0])
        u_tilde = normalise_utilities(u, tau=1.0)
        assert torch.allclose(u_tilde.sum(), torch.tensor(1.0), atol=1e-5)

    def test_temperature_sharpening(self):
        u = torch.tensor([2.0, 1.0, 0.5])
        sharp  = normalise_utilities(u, tau=0.1)
        smooth = normalise_utilities(u, tau=10.0)
        # Sharper distribution: highest value should have more mass
        assert sharp[0] > smooth[0]

    def test_all_zeros(self):
        u = torch.zeros(4)
        u_tilde = normalise_utilities(u, tau=1.0)
        # Uniform distribution for equal scores
        expected = torch.full((4,), 0.25)
        assert torch.allclose(u_tilde, expected, atol=1e-5)
