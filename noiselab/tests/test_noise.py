"""Unit tests for noise PSD and total noise calculations."""

import pytest

from noiselab.noise import (
    shot_noise_psd,
    johnson_noise_psd,
    total_noise_psd,
    total_noise_asd,
)


def test_shot_noise_zero_photocurrent():
    """Shot noise with zero photocurrent is dark-current-only."""
    assert shot_noise_psd(0.0, 1e-9) == pytest.approx(2 * 1.602176634e-19 * 1e-9)


def test_shot_noise_increases_with_photocurrent():
    s1 = shot_noise_psd(1e-6, 1e-9)
    s2 = shot_noise_psd(2e-6, 1e-9)
    assert s2 > s1


def test_shot_noise_negative_photocurrent_rejected():
    with pytest.raises(ValueError, match=">= 0"):
        shot_noise_psd(-1e-6, 1e-9)


def test_johnson_noise_zero_at_infinite_resistance():
    assert johnson_noise_psd(float("inf"), 300.0) == 0.0


def test_johnson_noise_increases_with_temperature():
    j1 = johnson_noise_psd(1e6, 300.0)
    j2 = johnson_noise_psd(1e6, 400.0)
    assert j2 > j1


def test_johnson_noise_decreases_with_resistance():
    j1 = johnson_noise_psd(1e6, 300.0)
    j2 = johnson_noise_psd(2e6, 300.0)
    assert j2 < j1


def test_johnson_noise_nonpositive_resistance_rejected():
    with pytest.raises(ValueError, match="> 0"):
        johnson_noise_psd(0, 300.0)
    with pytest.raises(ValueError, match="> 0"):
        johnson_noise_psd(-1, 300.0)


def test_johnson_noise_nonpositive_temperature_rejected():
    with pytest.raises(ValueError, match="> 0"):
        johnson_noise_psd(1e6, 0)


def test_total_noise_psd_sum():
    s = 1e-24
    j = 2e-24
    assert total_noise_psd(s, j) == pytest.approx(3e-24)


def test_total_noise_psd_rejects_negative():
    with pytest.raises(ValueError, match=">= 0"):
        total_noise_psd(-1, 1)


def test_total_noise_asd():
    assert total_noise_asd(4.0) == pytest.approx(2.0)
    assert total_noise_asd(0.0) == pytest.approx(0.0)


def test_total_noise_asd_rejects_negative():
    with pytest.raises(ValueError, match=">= 0"):
        total_noise_asd(-1)
