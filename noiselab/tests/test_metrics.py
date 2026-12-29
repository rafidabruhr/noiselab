"""Unit tests for metrics: photocurrent, RMS noise, SNR, NEP, detectivity."""

import math

import pytest

from noiselab.metrics import (
    photocurrent,
    ideal_responsivity,
    rms_noise,
    snr,
    snr_db,
    nep,
    detectivity,
)


def test_photocurrent():
    assert photocurrent(1.1, 1e-6) == pytest.approx(1.1e-6)


def test_photocurrent_zero_optical_power():
    assert photocurrent(1.1, 0.0) == 0.0


def test_photocurrent_negative_power_rejected():
    with pytest.raises(ValueError, match=">= 0"):
        photocurrent(1.1, -1)


def test_ideal_responsivity():
    # eta=0.85 at 1310 nm
    R = ideal_responsivity(0.85, 1310e-9)
    expected = 0.85 * 1.602176634e-19 * 1310e-9 / (6.62607015e-34 * 299792458.0)
    assert R == pytest.approx(expected)


def test_rms_noise():
    assert rms_noise(2.0, 4.0) == pytest.approx(4.0)


def test_rms_noise_rejects_nonpositive_bandwidth():
    with pytest.raises(ValueError, match="> 0"):
        rms_noise(2.0, 0)


def test_snr_zero_photocurrent():
    assert snr(0.0, 1e-9) == 0.0


def test_snr_normal():
    assert snr(1e-6, 1e-9) == pytest.approx(1e3)


def test_snr_rejects_nonpositive_noise():
    with pytest.raises(ValueError, match="> 0"):
        snr(1e-6, 0)


def test_snr_db_zero_is_neg_inf():
    assert snr_db(0.0) == float("-inf")


def test_snr_db_normal():
    assert snr_db(1e3) == pytest.approx(60.0)


def test_snr_db_rejects_negative():
    with pytest.raises(ValueError, match=">= 0"):
        snr_db(-1)


def test_nep():
    assert nep(2.0, 1.1) == pytest.approx(2.0 / 1.1)


def test_nep_rejects_nonpositive_responsivity():
    with pytest.raises(ValueError, match="> 0"):
        nep(2.0, 0)


def test_detectivity_area_conversion():
    # 1 cm^2 = 1e-4 m^2
    D = detectivity(1e-4, 1e-12)
    assert D == pytest.approx(1.0 / 1e-12)


def test_detectivity_rejects_nonpositive_inputs():
    with pytest.raises(ValueError, match="> 0"):
        detectivity(0, 1e-12)
    with pytest.raises(ValueError, match="> 0"):
        detectivity(1e-4, 0)
