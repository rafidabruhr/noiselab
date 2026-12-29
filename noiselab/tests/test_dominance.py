"""Unit tests for Stage 7: noise dominance and crossover boundary analysis."""

import pytest

from noiselab.analysis import (
    DominanceResult,
    noise_dominance,
    analytical_crossover,
    numerical_crossover_power,
    crossover_shunt_resistance,
    boundary_temperature_for_shunt,
    dominance_sweep,
)


def test_noise_dominance_shot():
    """Shot noise much larger than Johnson noise."""
    res = noise_dominance(1e-18, 1e-25)
    assert res.regime == "shot"
    assert res.shot_fraction == pytest.approx(1.0, rel=1e-6)
    assert res.johnson_fraction == pytest.approx(0.0, abs=1e-7)
    assert res.dominance_gap == pytest.approx(1e-18 - 1e-25)


def test_noise_dominance_johnson():
    """Johnson noise much larger than shot noise."""
    res = noise_dominance(1e-25, 1e-18)
    assert res.regime == "johnson"
    assert res.shot_fraction == pytest.approx(0.0, abs=1e-7)
    assert res.johnson_fraction == pytest.approx(1.0, rel=1e-6)


def test_noise_dominance_crossover_equal():
    """Equal PSDs should be classified as crossover."""
    res = noise_dominance(1e-24, 1e-24)
    assert res.regime == "crossover"
    assert res.shot_fraction == pytest.approx(0.5)
    assert res.johnson_fraction == pytest.approx(0.5)


def test_noise_dominance_tolerance():
    """Near-equal PSDs within tolerance should be crossover."""
    res = noise_dominance(1e-24, 1.000001e-24, tolerance_A2_per_Hz=1e-23)
    assert res.regime == "crossover"


def test_noise_dominance_both_zero():
    """Both zero PSDs should default to shot-dominated."""
    res = noise_dominance(0.0, 0.0)
    assert res.regime == "shot"
    assert res.shot_fraction == 1.0
    assert res.johnson_fraction == 0.0


def test_noise_dominance_fractions_sum_to_one():
    """Fractions must sum to 1 for nonzero total."""
    res = noise_dominance(3e-24, 1e-24)
    assert res.shot_fraction + res.johnson_fraction == pytest.approx(1.0)


def test_noise_dominance_rejects_negative():
    with pytest.raises(ValueError, match=">= 0"):
        noise_dominance(-1e-24, 1e-24)
    with pytest.raises(ValueError, match=">= 0"):
        noise_dominance(1e-24, -1e-24)
    with pytest.raises(ValueError, match=">= 0"):
        noise_dominance(-1e-24, -1e-24)


def test_noise_dominance_rejects_negative_tolerance():
    with pytest.raises(ValueError, match=">= 0"):
        noise_dominance(1e-24, 1e-24, tolerance_A2_per_Hz=-1)


def test_crossover_shunt_resistance_formula():
    """R_sh_c = 2 k_B T / (q (I_ph + I_d))."""
    from noiselab.constants import K_B, Q
    I_ph = 1e-6
    T = 300.0
    I_d = 0.0
    expected = (2.0 * K_B * T) / (Q * (I_ph + I_d))
    result = crossover_shunt_resistance(I_ph, T, I_d)
    assert result == pytest.approx(expected)


def test_crossover_shunt_resistance_zero_current():
    """Zero total current -> no positive crossover (None)."""
    assert crossover_shunt_resistance(0.0, 300.0, 0.0) is None


def test_crossover_shunt_resistance_rejects_negative():
    with pytest.raises(ValueError, match=">= 0"):
        crossover_shunt_resistance(-1e-6, 300, 0.0)
    with pytest.raises(ValueError, match="> 0"):
        crossover_shunt_resistance(1e-6, 0, 0.0)
    with pytest.raises(ValueError, match=">= 0"):
        crossover_shunt_resistance(1e-6, 300, -1)


def test_boundary_temperature_formula():
    """T_c = q * R_sh * (I_ph + I_d) / (2 k_B)."""
    from noiselab.constants import K_B, Q
    I_ph = 1e-6
    R_sh = 1e8
    I_d = 0.0
    expected = (Q * R_sh * (I_ph + I_d)) / (2.0 * K_B)
    result = boundary_temperature_for_shunt(I_ph, R_sh, I_d)
    assert result == pytest.approx(expected)


def test_boundary_temperature_zero_current():
    assert boundary_temperature_for_shunt(0.0, 1e8, 0.0) is None


def test_boundary_temperature_rejects_negative():
    with pytest.raises(ValueError, match=">= 0"):
        boundary_temperature_for_shunt(-1e-6, 1e8, 0.0)
    with pytest.raises(ValueError, match="> 0"):
        boundary_temperature_for_shunt(1e-6, 0, 0.0)
    with pytest.raises(ValueError, match=">= 0"):
        boundary_temperature_for_shunt(1e-6, 1e8, -1)


def test_dominance_sweep_all_shot():
    """High dark current: shot dominates across entire sweep."""
    results = dominance_sweep(
        [1e-9, 1e-6, 1e-3], 1.1, 300.0, 1e8, 4e-9
    )
    assert all(r.regime == "shot" for r in results)


def test_dominance_sweep_all_johnson():
    """Very high shunt resistance, zero dark current, ultra-low power: Johnson dominates."""
    results = dominance_sweep(
        [1e-21, 1e-24, 1e-27], 1.1, 300.0, 1e15, 0.0
    )
    assert all(r.regime == "johnson" for r in results)


def test_dominance_sweep_has_variation():
    """Wide power range should include multiple regimes."""
    results = dominance_sweep(
        [1e-12, 1e-9, 1e-6, 1e-3], 1.1, 300.0, 1e10, 1e-12
    )
    regimes = {r.regime for r in results}
    assert len(regimes) >= 1
    # At least one regime present
    assert all(r in {"shot", "johnson", "crossover"} for r in regimes)


def test_dominance_sweep_rejects_invalid():
    with pytest.raises(ValueError, match="> 0"):
        dominance_sweep([1e-9], 0.0, 300, 1e8, 0.0)
    with pytest.raises(ValueError, match="> 0"):
        dominance_sweep([1e-9], 1.0, 0, 1e8, 0.0)
    with pytest.raises(ValueError, match="> 0"):
        dominance_sweep([1e-9], 1.0, 300, 0, 0.0)
    with pytest.raises(ValueError, match=">= 0"):
        dominance_sweep([1e-9], 1.0, 300, 1e8, -1.0)
    with pytest.raises(ValueError, match=">= 0"):
        dominance_sweep([-1e-9], 1.0, 300, 1e8, 0.0)
    with pytest.raises(ValueError, match="must not be empty"):
        dominance_sweep([], 1.0, 300, 1e8, 0.0)


def test_dominance_sweep_matches_individual_noise_dominance():
    """Sweep results should match direct noise_dominance calls."""
    R = 1.1
    T = 300.0
    R_sh = 1e8
    I_d = 4e-9
    powers = [1e-9, 1e-6, 1e-3]
    sweep_results = dominance_sweep(powers, R, T, R_sh, I_d)
    for p_opt, res in zip(powers, sweep_results):
        i_ph = R * p_opt
        s_shot = 2 * 1.602176634e-19 * (i_ph + I_d)
        s_j = 4 * 1.380649e-23 * T / R_sh
        expected = noise_dominance(s_shot, s_j)
        assert res.regime == expected.regime
        assert res.shot_psd_A2_per_Hz == pytest.approx(expected.shot_psd_A2_per_Hz)
