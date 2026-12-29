"""Unit tests for PhotodiodeParameters and validation."""

import pytest

from noiselab.photodiode import PhotodiodeParameters


def test_responsivity_only():
    p = PhotodiodeParameters(responsivity=1.1)
    assert p.responsivity_A_per_W == pytest.approx(1.1)


def test_quantum_efficiency_computes_responsivity():
    # eta=0.85, lambda=1310 nm at room temp
    lam = 1310e-9
    eta = 0.85
    p = PhotodiodeParameters(
        quantum_efficiency=eta,
        wavelength_m=lam,
    )
    expected = eta * 1.602176634e-19 * lam / (6.62607015e-34 * 299792458.0)
    assert p.responsivity_A_per_W == pytest.approx(expected)


def test_rejects_both_responsivity_and_qe():
    with pytest.raises(ValueError, match="not both"):
        PhotodiodeParameters(
            responsivity=1.0, quantum_efficiency=0.9, wavelength_m=1300e-9
        )


def test_rejects_neither():
    with pytest.raises(ValueError, match="either responsivity"):
        PhotodiodeParameters()


def test_qe_requires_wavelength():
    with pytest.raises(ValueError, match="wavelength_m is required"):
        PhotodiodeParameters(quantum_efficiency=0.9)


def test_negative_dark_current_rejected():
    with pytest.raises(ValueError, match=">= 0"):
        PhotodiodeParameters(responsivity=1.0, dark_current_A=-1e-9)


def test_nonpositive_shunt_resistance_rejected():
    with pytest.raises(ValueError, match="> 0"):
        PhotodiodeParameters(responsivity=1.0, shunt_resistance_Ohm=0)
    with pytest.raises(ValueError, match="> 0"):
        PhotodiodeParameters(responsivity=1.0, shunt_resistance_Ohm=-1)


def test_nonpositive_temperature_rejected():
    with pytest.raises(ValueError, match="> 0"):
        PhotodiodeParameters(responsivity=1.0, temperature_K=0)
    with pytest.raises(ValueError, match="> 0"):
        PhotodiodeParameters(responsivity=1.0, temperature_K=-10)


def test_nonpositive_area_rejected():
    with pytest.raises(ValueError, match="> 0"):
        PhotodiodeParameters(responsivity=1.0, detector_area_m2=0)


def test_nonpositive_bandwidth_rejected():
    with pytest.raises(ValueError, match="> 0"):
        PhotodiodeParameters(responsivity=1.0, equivalent_noise_bandwidth_Hz=0)


def test_invalid_qe_range_rejected():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        PhotodiodeParameters(
            quantum_efficiency=1.1, wavelength_m=1300e-9
        )


def test_area_cm2_conversion():
    p = PhotodiodeParameters(
        responsivity=1.0, detector_area_m2=1e-4
    )
    assert p.area_cm2() == pytest.approx(1.0)


def test_hamamatsu_reference_set_is_valid():
    p = PhotodiodeParameters.hamamatsu_g12180_010a_reference()
    assert p.responsivity_A_per_W == pytest.approx(1.1)
    assert p.dark_current_A == pytest.approx(4e-9)
    assert p.shunt_resistance_Ohm == pytest.approx(125e6)
    assert p.temperature_K == pytest.approx(300.0)
