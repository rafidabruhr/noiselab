"""Unit tests for physical constants in noiselab.constants."""

import pytest

from noiselab.constants import Q, K_B, H, C, q, k_B, h, c


def test_constants_are_positive():
    """All fundamental constants must be positive SI values."""
    assert Q > 0
    assert K_B > 0
    assert H > 0
    assert C > 0


def test_constants_match_exact_SI():
    """CODATA 2019 exact SI definitions."""
    assert Q == pytest.approx(1.602176634e-19)
    assert K_B == pytest.approx(1.380649e-23)
    assert H == pytest.approx(6.62607015e-34)
    assert C == pytest.approx(299792458.0)


def test_aliases_point_to_same_values():
    """Lowercase aliases must reference the same constants."""
    assert q is Q
    assert k_B is K_B
    assert h is H
    assert c is C
