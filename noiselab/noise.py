"""Individual noise mechanisms and total power spectral density.

All power spectral densities are one-sided, expressed in A^2/Hz.
Independent shot-noise and Johnson-noise contributions are combined at the
PSD level (quadrature), never by adding amplitude spectral densities directly.
"""

from __future__ import annotations

from .constants import Q, K_B


def shot_noise_psd(photocurrent_A: float, dark_current_A: float) -> float:
    """One-sided shot-noise power spectral density.

    S_shot = 2 * q * (I_ph + I_d)        [A^2 / Hz]

    Parameters
    ----------
    photocurrent_A : float
        Photocurrent in amperes (>= 0).
    dark_current_A : float
        Dark current in amperes (>= 0).

    Returns
    -------
    float
        Shot-noise PSD in A^2/Hz.
    """
    if photocurrent_A < 0:
        raise ValueError("photocurrent_A must be >= 0.")
    if dark_current_A < 0:
        raise ValueError("dark_current_A must be >= 0.")
    return 2.0 * Q * (photocurrent_A + dark_current_A)


def johnson_noise_psd(shunt_resistance_Ohm: float, temperature_K: float) -> float:
    """Simplified detector-equivalent Johnson-noise power spectral density.

    S_J = 4 * k_B * T / R_sh          [A^2 / Hz]

    An infinite shunt resistance yields zero Johnson noise.

    Parameters
    ----------
    shunt_resistance_Ohm : float
        Effective shunt resistance in ohms (> 0, or infinity).
    temperature_K : float
        Absolute temperature in kelvin (> 0).

    Returns
    -------
    float
        Johnson-noise PSD in A^2/Hz.
    """
    if temperature_K <= 0:
        raise ValueError("temperature_K must be > 0.")
    if shunt_resistance_Ohm <= 0:
        raise ValueError("shunt_resistance_Ohm must be > 0.")
    if shunt_resistance_Ohm == float("inf"):
        return 0.0
    return 4.0 * K_B * temperature_K / shunt_resistance_Ohm


def total_noise_psd(
    shot_noise_psd_A2_per_Hz: float,
    johnson_noise_psd_A2_per_Hz: float,
) -> float:
    """Total noise power spectral density from independent contributions.

    S_total = S_shot + S_J              [A^2 / Hz]

    Parameters
    ----------
    shot_noise_psd_A2_per_Hz : float
        Shot-noise PSD in A^2/Hz (>= 0).
    johnson_noise_psd_A2_per_Hz : float
        Johnson-noise PSD in A^2/Hz (>= 0).

    Returns
    -------
    float
        Total noise PSD in A^2/Hz.
    """
    if shot_noise_psd_A2_per_Hz < 0:
        raise ValueError("shot_noise_psd_A2_per_Hz must be >= 0.")
    if johnson_noise_psd_A2_per_Hz < 0:
        raise ValueError("johnson_noise_psd_A2_per_Hz must be >= 0.")
    return shot_noise_psd_A2_per_Hz + johnson_noise_psd_A2_per_Hz


def total_noise_asd(total_noise_psd_A2_per_Hz: float) -> float:
    """Total noise amplitude spectral density.

    i_n = sqrt(S_total)                 [A / sqrt(Hz)]

    Parameters
    ----------
    total_noise_psd_A2_per_Hz : float
        Total noise PSD in A^2/Hz (>= 0).

    Returns
    -------
    float
        Total noise ASD in A/sqrt(Hz).
    """
    if total_noise_psd_A2_per_Hz < 0:
        raise ValueError("total_noise_psd_A2_per_Hz must be >= 0.")
    return total_noise_psd_A2_per_Hz ** 0.5
