"""Noise-crossover and regime analysis.

Implements both the analytical crossover expressions and a numerical
estimate from simulated shot- and Johnson-noise curves. A positive
crossover exists only when the analytical crossover photocurrent is
strictly positive; otherwise shot noise already dominates at zero
optical input and no positive crossover power exists.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .constants import Q, K_B
from .noise import shot_noise_psd, johnson_noise_psd


@dataclass(frozen=True)
class CrossoverResult:
    """Analytical crossover calculation result.

    Attributes
    ----------
    photocurrent_crossover_A : float
        Crossover photocurrent in amperes. May be zero or negative.
    optical_power_crossover_W : float | None
        Crossover optical power in watts. None if no positive crossover.
    has_positive_crossover : bool
        True if a positive optical-power crossover exists.
    """

    photocurrent_crossover_A: float
    optical_power_crossover_W: Optional[float]
    has_positive_crossover: bool


def analytical_crossover(
    shunt_resistance_Ohm: float,
    temperature_K: float,
    dark_current_A: float,
    responsivity_A_per_W: float,
) -> CrossoverResult:
    """Analytical shot-noise / Johnson-noise crossover.

    I_ph_c = 2 * k_B * T / (q * R_sh) - I_d

    If I_ph_c > 0, then P_opt_c = I_ph_c / R. Otherwise no positive
    crossover exists (shot noise already >= Johnson noise at zero
    optical input).

    Parameters
    ----------
    shunt_resistance_Ohm : float
        Effective shunt resistance in ohms (> 0).
    temperature_K : float
        Absolute temperature in kelvin (> 0).
    dark_current_A : float
        Dark current in amperes (>= 0).
    responsivity_A_per_W : float
        Spectral responsivity in A/W (> 0).

    Returns
    -------
    CrossoverResult
        Structured result with photocurrent, optical power (or None), and
        a flag indicating whether a positive crossover exists.
    """
    if shunt_resistance_Ohm <= 0:
        raise ValueError("shunt_resistance_Ohm must be > 0.")
    if temperature_K <= 0:
        raise ValueError("temperature_K must be > 0.")
    if dark_current_A < 0:
        raise ValueError("dark_current_A must be >= 0.")
    if responsivity_A_per_W <= 0:
        raise ValueError("responsivity_A_per_W must be > 0.")

    i_ph_c = (2.0 * K_B * temperature_K) / (Q * shunt_resistance_Ohm) - dark_current_A
    if i_ph_c > 0:
        p_opt_c = i_ph_c / responsivity_A_per_W
        return CrossoverResult(
            photocurrent_crossover_A=i_ph_c,
            optical_power_crossover_W=p_opt_c,
            has_positive_crossover=True,
        )
    return CrossoverResult(
        photocurrent_crossover_A=i_ph_c,
        optical_power_crossover_W=None,
        has_positive_crossover=False,
    )


def numerical_crossover_power(
    shot_noise_psd_array: list[float],
    johnson_noise_psd_array: list[float],
    optical_power_array: list[float],
) -> Optional[float]:
    """Numerical estimate of crossover optical power from simulated curves.

    Finds the first optical-power index at which shot-noise PSD crosses
    from below to above Johnson-noise PSD. Returns None if no crossing
    is found (e.g. shot noise already dominates at the lowest power).

    Parameters
    ----------
    shot_noise_psd_array : list[float]
        Shot-noise PSD values in A^2/Hz, same length as optical_power_array.
    johnson_noise_psd_array : list[float]
        Johnson-noise PSD values in A^2/Hz, same length.
    optical_power_array : list[float]
        Optical power values in watts, monotonic increasing.

    Returns
    -------
    float | None
        Interpolated crossover optical power in watts, or None.
    """
    if not (
        len(shot_noise_psd_array)
        == len(johnson_noise_psd_array)
        == len(optical_power_array)
    ):
        raise ValueError("All input arrays must have the same length.")
    if len(optical_power_array) < 2:
        raise ValueError("At least two data points are required.")

    # difference: shot - Johnson
    diff = [
        s - j for s, j in zip(shot_noise_psd_array, johnson_noise_psd_array)
    ]

    for i in range(1, len(diff)):
        if diff[i - 1] <= 0 < diff[i] or diff[i - 1] >= 0 > diff[i]:
            # Linear interpolation between (i-1, i)
            d0, d1 = diff[i - 1], diff[i]
            p0, p1 = optical_power_array[i - 1], optical_power_array[i]
            if d1 - d0 == 0:
                return (p0 + p1) / 2.0
            frac = -d0 / (d1 - d0)
            return p0 + frac * (p1 - p0)

    return None


@dataclass(frozen=True)
class DominanceResult:
    """Classification of noise dominance at a given operating point.

    Attributes
    ----------
    regime : str
        One of "shot", "johnson", or "crossover".
    shot_psd_A2_per_Hz : float
        Shot-noise PSD at the operating point.
    johnson_psd_A2_per_Hz : float
        Johnson-noise PSD at the operating point.
    shot_fraction : float
        Fraction of total noise PSD from shot noise, in [0, 1].
    johnson_fraction : float
        Fraction of total noise PSD from Johnson noise, in [0, 1].
    dominance_gap : float
        Absolute difference between shot and Johnson PSD, in A^2/Hz.
    """

    regime: str
    shot_psd_A2_per_Hz: float
    johnson_psd_A2_per_Hz: float
    shot_fraction: float
    johnson_fraction: float
    dominance_gap: float


def noise_dominance(
    shot_noise_psd_A2_per_Hz: float,
    johnson_noise_psd_A2_per_Hz: float,
    tolerance_A2_per_Hz: float = 0.0,
) -> DominanceResult:
    """Classify which noise mechanism dominates at an operating point.

    The regimes are determined by comparing the two independent PSDs:
    - If S_shot > S_J + tolerance: "shot"
    - If S_J > S_shot + tolerance: "johnson"
    - Otherwise: "crossover" (within tolerance, i.e. approximately equal)

    Parameters
    ----------
    shot_noise_psd_A2_per_Hz : float
        Shot-noise PSD in A^2/Hz (>= 0).
    johnson_noise_psd_A2_per_Hz : float
        Johnson-noise PSD in A^2/Hz (>= 0).
    tolerance_A2_per_Hz : float
        Absolute tolerance for declaring a crossover (default 0).

    Returns
    -------
    DominanceResult
        Structured classification with PSDs, fractions, and gap.
    """
    if shot_noise_psd_A2_per_Hz < 0:
        raise ValueError("shot_noise_psd_A2_per_Hz must be >= 0.")
    if johnson_noise_psd_A2_per_Hz < 0:
        raise ValueError("johnson_noise_psd_A2_per_Hz must be >= 0.")
    if tolerance_A2_per_Hz < 0:
        raise ValueError("tolerance_A2_per_Hz must be >= 0.")

    total = shot_noise_psd_A2_per_Hz + johnson_noise_psd_A2_per_Hz
    if total == 0:
        # Both zero: effectively shot-dominated by convention
        return DominanceResult(
            regime="shot",
            shot_psd_A2_per_Hz=0.0,
            johnson_psd_A2_per_Hz=0.0,
            shot_fraction=1.0,
            johnson_fraction=0.0,
            dominance_gap=0.0,
        )

    shot_fraction = shot_noise_psd_A2_per_Hz / total
    johnson_fraction = johnson_noise_psd_A2_per_Hz / total
    gap = abs(shot_noise_psd_A2_per_Hz - johnson_noise_psd_A2_per_Hz)

    if shot_noise_psd_A2_per_Hz > johnson_noise_psd_A2_per_Hz + tolerance_A2_per_Hz:
        regime = "shot"
    elif johnson_noise_psd_A2_per_Hz > shot_noise_psd_A2_per_Hz + tolerance_A2_per_Hz:
        regime = "johnson"
    else:
        regime = "crossover"

    return DominanceResult(
        regime=regime,
        shot_psd_A2_per_Hz=shot_noise_psd_A2_per_Hz,
        johnson_psd_A2_per_Hz=johnson_noise_psd_A2_per_Hz,
        shot_fraction=shot_fraction,
        johnson_fraction=johnson_fraction,
        dominance_gap=gap,
    )


def crossover_shunt_resistance(
    photocurrent_A: float,
    temperature_K: float,
    dark_current_A: float,
) -> Optional[float]:
    """Shunt resistance at which shot and Johnson noise are equal.

    Derived from I_ph = 2 k_B T / (q R_sh) - I_d:
        R_sh_c = 2 k_B T / (q * (I_ph + I_d))

    If I_ph + I_d <= 0, no positive crossover exists (returns None).

    Parameters
    ----------
    photocurrent_A : float
        Photocurrent in amperes (>= 0).
    temperature_K : float
        Absolute temperature in kelvin (> 0).
    dark_current_A : float
        Dark current in amperes (>= 0).

    Returns
    -------
    float | None
        Crossover shunt resistance in ohms, or None if no positive value.
    """
    if photocurrent_A < 0:
        raise ValueError("photocurrent_A must be >= 0.")
    if temperature_K <= 0:
        raise ValueError("temperature_K must be > 0.")
    if dark_current_A < 0:
        raise ValueError("dark_current_A must be >= 0.")

    total_current = photocurrent_A + dark_current_A
    if total_current <= 0:
        return None

    return (2.0 * K_B * temperature_K) / (Q * total_current)


def boundary_temperature_for_shunt(
    photocurrent_A: float,
    shunt_resistance_Ohm: float,
    dark_current_A: float,
) -> Optional[float]:
    """Temperature at which shot and Johnson noise are equal.

    Derived from I_ph = 2 k_B T / (q R_sh) - I_d:
        T_c = q * R_sh * (I_ph + I_d) / (2 k_B)

    If I_ph + I_d <= 0, no positive temperature exists (returns None).

    Parameters
    ----------
    photocurrent_A : float
        Photocurrent in amperes (>= 0).
    shunt_resistance_Ohm : float
        Shunt resistance in ohms (> 0).
    dark_current_A : float
        Dark current in amperes (>= 0).

    Returns
    -------
    float | None
        Crossover temperature in kelvin, or None if no positive value.
    """
    if photocurrent_A < 0:
        raise ValueError("photocurrent_A must be >= 0.")
    if shunt_resistance_Ohm <= 0:
        raise ValueError("shunt_resistance_Ohm must be > 0.")
    if dark_current_A < 0:
        raise ValueError("dark_current_A must be >= 0.")

    total_current = photocurrent_A + dark_current_A
    if total_current <= 0:
        return None

    return (Q * shunt_resistance_Ohm * total_current) / (2.0 * K_B)


def dominance_sweep(
    p_opt_W_array: list[float],
    responsivity_A_per_W: float,
    temperature_K: float,
    shunt_resistance_Ohm: float,
    dark_current_A: float,
) -> list[DominanceResult]:
    """Classify noise dominance across a range of optical powers.

    Computes shot and Johnson PSDs at each optical power and classifies
    the regime using tolerance = 0 (exact comparison).

    Parameters
    ----------
    p_opt_W_array : list[float]
        Optical power values in watts, monotonic increasing.
    responsivity_A_per_W : float
        Spectral responsivity in A/W (> 0).
    temperature_K : float
        Absolute temperature in kelvin (> 0).
    shunt_resistance_Ohm : float
        Shunt resistance in ohms (> 0).
    dark_current_A : float
        Dark current in amperes (>= 0).

    Returns
    -------
    list[DominanceResult]
        Dominance classification at each optical power.
    """
    if not p_opt_W_array:
        raise ValueError("p_opt_W_array must not be empty.")
    if responsivity_A_per_W <= 0:
        raise ValueError("responsivity_A_per_W must be > 0.")
    if temperature_K <= 0:
        raise ValueError("temperature_K must be > 0.")
    if shunt_resistance_Ohm <= 0:
        raise ValueError("shunt_resistance_Ohm must be > 0.")
    if dark_current_A < 0:
        raise ValueError("dark_current_A must be >= 0.")

    results = []
    for p_opt in p_opt_W_array:
        if p_opt < 0:
            raise ValueError("All optical powers must be >= 0.")
        i_ph = responsivity_A_per_W * p_opt
        s_shot = shot_noise_psd(i_ph, dark_current_A)
        s_j = johnson_noise_psd(shunt_resistance_Ohm, temperature_K)
        results.append(noise_dominance(s_shot, s_j))

    return results
