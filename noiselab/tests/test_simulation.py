"""Unit tests for parameter sweep simulations."""

import pytest

from noiselab.simulation import (
    optical_power_sweep,
    temperature_sweep,
    dark_current_sweep,
    shunt_resistance_sweep,
    responsivity_sweep,
)
from noiselab.photodiode import PhotodiodeParameters


def make_params() -> PhotodiodeParameters:
    return PhotodiodeParameters(
        responsivity=1.1,
        dark_current_A=1e-9,
        shunt_resistance_Ohm=1e8,
        temperature_K=300.0,
        detector_area_m2=1e-6,
        equivalent_noise_bandwidth_Hz=1.0,
    )


def test_optical_power_sweep_outputs():
    params = make_params()
    result = optical_power_sweep(params, 1e-12, 1e-6, 50)
    assert result.parameter_name == "optical_power_W"
    assert result.parameter_values.shape == (50,)
    assert result.optical_power_W.shape == (50,)
    assert result.photocurrent_A.shape == (50,)
    # photocurrent tracks R * P_opt
    assert result.photocurrent_A[0] == pytest.approx(1.1 * result.optical_power_W[0])
    # total PSD equals sum of independent contributions
    total_expected = (
        result.shot_noise_psd_A2_per_Hz + result.johnson_noise_psd_A2_per_Hz
    )
    assert result.total_noise_psd_A2_per_Hz == pytest.approx(total_expected)
    # ASD is sqrt(PSD)
    assert result.total_noise_asd_A_per_sqrt_Hz == pytest.approx(
        result.total_noise_psd_A2_per_Hz ** 0.5
    )
    # metadata present
    assert result.metadata.device_parameters is params


def test_optical_power_sweep_log_scale_requires_positive_min():
    params = make_params()
    with pytest.raises(ValueError, match="> 0"):
        optical_power_sweep(params, 0, 1e-6, 10, log_scale=True)


def test_optical_power_sweep_invalid_range():
    params = make_params()
    with pytest.raises(ValueError):
        optical_power_sweep(params, 1e-6, 1e-6, 10)
    with pytest.raises(ValueError):
        optical_power_sweep(params, -1e-9, 1e-6, 10)
    with pytest.raises(ValueError):
        optical_power_sweep(params, 1e-12, 1e-6, 1)


def test_temperature_sweep_trend():
    params = make_params()
    result = temperature_sweep(params, 200.0, 400.0, 5, optical_power_W=1e-9)
    # Johnson PSD increases with temperature
    assert result.johnson_noise_psd_A2_per_Hz[-1] > result.johnson_noise_psd_A2_per_Hz[0]
    # total noise increases too
    assert result.total_noise_psd_A2_per_Hz[-1] > result.total_noise_psd_A2_per_Hz[0]


def test_dark_current_sweep_trend():
    params = make_params()
    result = dark_current_sweep(params, 1e-12, 1e-6, 5, optical_power_W=1e-9)
    assert result.shot_noise_psd_A2_per_Hz[-1] > result.shot_noise_psd_A2_per_Hz[0]
    assert result.total_noise_psd_A2_per_Hz[-1] > result.total_noise_psd_A2_per_Hz[0]


def test_shunt_resistance_sweep_trend():
    params = make_params()
    result = shunt_resistance_sweep(params, 1e6, 1e9, 5, optical_power_W=1e-9)
    # Johnson PSD decreases with increasing shunt resistance
    assert result.johnson_noise_psd_A2_per_Hz[-1] < result.johnson_noise_psd_A2_per_Hz[0]


def test_responsivity_sweep_trend():
    params = make_params()
    result = responsivity_sweep(params, 0.5, 2.0, 5, optical_power_W=1e-9)
    assert result.photocurrent_A[-1] > result.photocurrent_A[0]
    assert result.shot_noise_psd_A2_per_Hz[-1] > result.shot_noise_psd_A2_per_Hz[0]


def test_sweep_rejects_invalid_params():
    params = make_params()
    with pytest.raises(ValueError):
        temperature_sweep(params, 0, 300, 5, optical_power_W=1e-9)
    with pytest.raises(ValueError):
        dark_current_sweep(params, -1e-9, 1e-6, 5, optical_power_W=1e-9)
    with pytest.raises(ValueError):
        shunt_resistance_sweep(params, 0, 1e9, 5, optical_power_W=1e-9)
    with pytest.raises(ValueError):
        responsivity_sweep(params, 0, 2.0, 5, optical_power_W=1e-9)
    with pytest.raises(ValueError):
        optical_power_sweep(params, 1e-12, 1e-6, 1)
