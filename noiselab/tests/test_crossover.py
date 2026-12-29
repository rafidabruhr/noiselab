"""Unit tests for analytical and numerical noise crossover."""

import pytest

from noiselab.analysis import analytical_crossover, numerical_crossover_power


def test_analytical_crossover_positive():
    """Positive crossover when Johnson noise dominates dark-current shot noise."""
    res = analytical_crossover(
        shunt_resistance_Ohm=1e8,
        temperature_K=300.0,
        dark_current_A=1e-12,  # 1 pA: Johnson term dominates at zero illumination
        responsivity_A_per_W=1.1,
    )
    assert res.has_positive_crossover is True
    assert res.optical_power_crossover_W is not None
    assert res.photocurrent_crossover_A > 0


def test_analytical_crossover_formula():
    """Verify closed-form expression I_ph_c = 2*k_B*T/(q*R_sh) - I_d."""
    R_sh = 1e8
    T = 300.0
    I_d = 1e-12
    R = 1.1
    res = analytical_crossover(R_sh, T, I_d, R)
    expected_i_ph_c = (2 * 1.380649e-23 * T) / (1.602176634e-19 * R_sh) - I_d
    assert res.photocurrent_crossover_A == pytest.approx(expected_i_ph_c)
    assert res.optical_power_crossover_W == pytest.approx(expected_i_ph_c / R)


def test_analytical_crossover_no_positive():
    """Dark current alone exceeds Johnson noise: no positive crossover."""
    res = analytical_crossover(
        shunt_resistance_Ohm=1e3,  # very low shunt resistance
        temperature_K=300.0,
        dark_current_A=1e-3,  # large dark current
        responsivity_A_per_W=1.1,
    )
    assert res.has_positive_crossover is False
    assert res.optical_power_crossover_W is None
    assert res.photocurrent_crossover_A <= 0


def test_analytical_crossover_rejects_invalid():
    with pytest.raises(ValueError):
        analytical_crossover(0, 300, 1e-9, 1.1)
    with pytest.raises(ValueError):
        analytical_crossover(1e8, 0, 1e-9, 1.1)
    with pytest.raises(ValueError):
        analytical_crossover(1e8, 300, -1, 1.1)
    with pytest.raises(ValueError):
        analytical_crossover(1e8, 300, 1e-9, 0)


def test_numerical_crossover_finds_crossing():
    shot = [1e-28, 2e-24, 4e-24]
    johnson = [3e-24, 3e-24, 3e-24]
    power = [1e-9, 2e-9, 3e-9]
    result = numerical_crossover_power(shot, johnson, power)
    assert result is not None
    assert 1e-9 <= result <= 3e-9


def test_numerical_crossover_no_crossing():
    shot = [5e-24, 6e-24, 7e-24]  # shot always above
    johnson = [3e-24, 3e-24, 3e-24]
    power = [1e-9, 2e-9, 3e-9]
    assert numerical_crossover_power(shot, johnson, power) is None


def test_numerical_crossover_length_mismatch():
    with pytest.raises(ValueError, match="same length"):
        numerical_crossover_power([1, 2], [1, 2, 3], [1, 2, 3])


def test_numerical_crossover_min_length():
    with pytest.raises(ValueError, match="At least two"):
        numerical_crossover_power([1.0], [2.0], [3.0])
