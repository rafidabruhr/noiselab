"""Derived performance metrics: photocurrent, RMS noise, SNR, NEP, detectivity.

All quantities use SI units internally. Specific detectivity D* converts
detector area from m^2 to cm^2 internally to report Jones
(cm*sqrt(Hz)/W). SNR uses the simple DC current-amplitude ratio.
"""

from __future__ import annotations

import math

from .constants import Q, K_B, H, C


def photocurrent(responsivity_A_per_W: float, optical_power_W: float) -> float:
    """Photocurrent from incident optical power.

    I_ph = R * P_opt                    [A]

    Parameters
    ----------
    responsivity_A_per_W : float
        Spectral responsivity in A/W (> 0).
    optical_power_W : float
        Incident optical power in watts (>= 0).

    Returns
    -------
    float
        Photocurrent in amperes.
    """
    if responsivity_A_per_W <= 0:
        raise ValueError("responsivity_A_per_W must be > 0.")
    if optical_power_W < 0:
        raise ValueError("optical_power_W must be >= 0.")
    return responsivity_A_per_W * optical_power_W


def ideal_responsivity(quantum_efficiency: float, wavelength_m: float) -> float:
    """Ideal spectral responsivity from quantum efficiency.

    R = eta * q * lambda / (h * c)     [A/W]

    Parameters
    ----------
    quantum_efficiency : float
        Dimensionless quantum efficiency in [0, 1].
    wavelength_m : float
        Operating wavelength in metres (> 0).

    Returns
    -------
    float
        Responsivity in A/W.
    """
    if not 0 <= quantum_efficiency <= 1:
        raise ValueError("quantum_efficiency must be in [0, 1].")
    if wavelength_m <= 0:
        raise ValueError("wavelength_m must be > 0.")
    return quantum_efficiency * Q * wavelength_m / (H * C)


def rms_noise(noise_asd_A_per_sqrt_Hz: float, bandwidth_Hz: float) -> float:
    """RMS noise over an equivalent noise bandwidth (white-noise assumption).

    I_n_rms = i_n * sqrt(B_n)          [A]

    Parameters
    ----------
    noise_asd_A_per_sqrt_Hz : float
        Total noise amplitude spectral density in A/sqrt(Hz) (>= 0).
    bandwidth_Hz : float
        Equivalent noise bandwidth in hertz (> 0).

    Returns
    -------
    float
        RMS noise in amperes.
    """
    if noise_asd_A_per_sqrt_Hz < 0:
        raise ValueError("noise_asd_A_per_sqrt_Hz must be >= 0.")
    if bandwidth_Hz <= 0:
        raise ValueError("bandwidth_Hz must be > 0.")
    return noise_asd_A_per_sqrt_Hz * math.sqrt(bandwidth_Hz)


def snr(photocurrent_A: float, rms_noise_A: float) -> float:
    """Current-domain signal-to-noise ratio (linear).

    SNR = I_ph / I_n_rms               [dimensionless]

    Parameters
    ----------
    photocurrent_A : float
        Photocurrent in amperes (>= 0).
    rms_noise_A : float
        RMS noise in amperes (> 0).

    Returns
    -------
    float
        Linear SNR. Zero photocurrent yields 0.
    """
    if photocurrent_A < 0:
        raise ValueError("photocurrent_A must be >= 0.")
    if rms_noise_A <= 0:
        raise ValueError("rms_noise_A must be > 0.")
    if photocurrent_A == 0:
        return 0.0
    return photocurrent_A / rms_noise_A


def snr_db(snr_linear: float) -> float:
    """SNR expressed in decibels.

    SNR_dB = 20 * log10(SNR)           [dB]

    Returns -inf when SNR is zero (zero optical input). This is an
    explicit representation of the physically unbounded low-signal limit.

    Parameters
    ----------
    snr_linear : float
        Linear SNR (>= 0).

    Returns
    -------
    float
        SNR in dB, or -inf for zero signal.
    """
    if snr_linear < 0:
        raise ValueError("snr_linear must be >= 0.")
    if snr_linear == 0:
        return float("-inf")
    return 20.0 * math.log10(snr_linear)


def nep(noise_asd_A_per_sqrt_Hz: float, responsivity_A_per_W: float) -> float:
    """Spectral noise-equivalent power.

    NEP = i_n / R                       [W / sqrt(Hz)]

    Parameters
    ----------
    noise_asd_A_per_sqrt_Hz : float
        Total noise ASD in A/sqrt(Hz) (>= 0).
    responsivity_A_per_W : float
        Spectral responsivity in A/W (> 0).

    Returns
    -------
    float
        Spectral NEP in W/sqrt(Hz).
    """
    if noise_asd_A_per_sqrt_Hz < 0:
        raise ValueError("noise_asd_A_per_sqrt_Hz must be >= 0.")
    if responsivity_A_per_W <= 0:
        raise ValueError("responsivity_A_per_W must be > 0.")
    return noise_asd_A_per_sqrt_Hz / responsivity_A_per_W


def detectivity(
    detector_area_m2: float, nep_W_per_sqrt_Hz: float
) -> float:
    """Specific detectivity (Jones).

    D* = sqrt(A_cm2) / NEP             [Jones = cm*sqrt(Hz)/W]

    Detector area is converted from m^2 to cm^2 internally.

    Parameters
    ----------
    detector_area_m2 : float
        Active detector area in square metres (> 0).
    nep_W_per_sqrt_Hz : float
        Spectral NEP in W/sqrt(Hz) (> 0).

    Returns
    -------
    float
        Specific detectivity in Jones.
    """
    if detector_area_m2 <= 0:
        raise ValueError("detector_area_m2 must be > 0.")
    if nep_W_per_sqrt_Hz <= 0:
        raise ValueError("nep_W_per_sqrt_Hz must be > 0.")
    area_cm2 = detector_area_m2 * 1e4
    return (area_cm2 ** 0.5) / nep_W_per_sqrt_Hz
