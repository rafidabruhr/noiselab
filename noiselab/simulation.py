"""Parameter sweeps and vectorised baseline calculations.

Each sweep varies one parameter while holding all others fixed at the values
given in ``PhotodiodeParameters``. Outputs include enough metadata to
reproduce the simulation (device parameters, operating conditions, model
assumptions).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .constants import Q, K_B, H, C
from .metrics import (
    photocurrent,
    ideal_responsivity,
    rms_noise,
    snr,
    snr_db,
    nep,
    detectivity,
)
from .noise import shot_noise_psd, johnson_noise_psd, total_noise_psd, total_noise_asd
from .photodiode import PhotodiodeParameters


@dataclass(frozen=True)
class SimulationMetadata:
    """Reproducibility metadata for a simulation run.

    Attributes
    ----------
    device_parameters : PhotodiodeParameters
        The device and operating parameters used.
    model_assumptions : str
        Plain-language description of the model and assumptions.
    software_versions : dict[str, str]
        Package versions used (populated at run time).
    """

    device_parameters: PhotodiodeParameters
    model_assumptions: str = (
        "One-sided PSD convention; independent shot noise and "
        "detector-equivalent Johnson noise combined at PSD level; white-noise "
        "assumption for RMS noise over equivalent noise bandwidth."
    )
    software_versions: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class SweepResult:
    """Container for a single-parameter sweep.

    Attributes
    ----------
    parameter_name : str
        Name of the swept parameter.
    parameter_values : np.ndarray
        Sweep parameter values (SI units).
    optical_power_W : np.ndarray
        Incident optical power values in watts (from the base parameters).
    photocurrent_A : np.ndarray
        Photocurrent at each sweep/optical-power point.
    shot_noise_psd_A2_per_Hz : np.ndarray
        Shot-noise PSD.
    johnson_noise_psd_A2_per_Hz : np.ndarray
        Johnson-noise PSD.
    total_noise_psd_A2_per_Hz : np.ndarray
        Total noise PSD.
    total_noise_asd_A_per_sqrt_Hz : np.ndarray
        Total noise ASD.
    rms_noise_A : np.ndarray
        RMS noise over the specified equivalent noise bandwidth.
    snr_linear : np.ndarray
        Linear signal-to-noise ratio.
    snr_dB : np.ndarray
        SNR in decibels.
    nep_W_per_sqrt_Hz : np.ndarray
        Spectral noise-equivalent power.
    detectivity_Jones : np.ndarray
        Specific detectivity in Jones.
    metadata : SimulationMetadata
        Reproducibility metadata.
    """

    parameter_name: str
    parameter_values: np.ndarray
    optical_power_W: np.ndarray
    photocurrent_A: np.ndarray
    shot_noise_psd_A2_per_Hz: np.ndarray
    johnson_noise_psd_A2_per_Hz: np.ndarray
    total_noise_psd_A2_per_Hz: np.ndarray
    total_noise_asd_A_per_sqrt_Hz: np.ndarray
    rms_noise_A: np.ndarray
    snr_linear: np.ndarray
    snr_dB: np.ndarray
    nep_W_per_sqrt_Hz: np.ndarray
    detectivity_Jones: np.ndarray
    metadata: SimulationMetadata


def _import_versions() -> dict[str, str]:
    """Return package versions used, if available."""
    versions: dict[str, str] = {}
    for modname in ("numpy", "scipy"):
        try:
            mod = __import__(modname)
            versions[modname] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[modname] = "not installed"
    return versions


def _base_metadata(params: PhotodiodeParameters) -> SimulationMetadata:
    return SimulationMetadata(
        device_parameters=params,
        software_versions=_import_versions(),
    )


def optical_power_sweep(
    params: PhotodiodeParameters,
    p_min_W: float,
    p_max_W: float,
    num_points: int,
    log_scale: bool = True,
) -> SweepResult:
    """Sweep incident optical power across [p_min, p_max].

    All other device parameters are held fixed at the values in ``params``.

    Parameters
    ----------
    params : PhotodiodeParameters
        Device and operating parameters.
    p_min_W : float
        Minimum optical power in watts (>= 0).
    p_max_W : float
        Maximum optical power in watts (> p_min).
    num_points : int
        Number of sweep points (>= 2).
    log_scale : bool
        If True, use logarithmically spaced optical powers. Requires
        p_min_W > 0.

    Returns
    -------
    SweepResult
        Noise and sensitivity metrics at each optical-power point.
    """
    if p_min_W < 0:
        raise ValueError("p_min_W must be >= 0.")
    if p_max_W <= p_min_W:
        raise ValueError("p_max_W must be > p_min_W.")
    if num_points < 2:
        raise ValueError("num_points must be >= 2.")
    if log_scale and p_min_W <= 0:
        raise ValueError("p_min_W must be > 0 for log_scale=True.")

    if log_scale:
        optical_powers = np.logspace(
            np.log10(p_min_W), np.log10(p_max_W), num_points
        )
    else:
        optical_powers = np.linspace(p_min_W, p_max_W, num_points)

    r = params.responsivity_A_per_W
    shot_psd = np.empty(num_points, dtype=float)
    johnson_psd = np.empty(num_points, dtype=float)
    total_psd = np.empty(num_points, dtype=float)
    total_asd = np.empty(num_points, dtype=float)
    rms = np.empty(num_points, dtype=float)
    snr_lin = np.empty(num_points, dtype=float)
    snr_db_arr = np.empty(num_points, dtype=float)
    nep_arr = np.empty(num_points, dtype=float)
    dstar_arr = np.empty(num_points, dtype=float)

    for i, p_opt in enumerate(optical_powers):
        i_ph = photocurrent(r, p_opt)
        s_shot = shot_noise_psd(i_ph, params.dark_current_A)
        s_j = johnson_noise_psd(
            params.shunt_resistance_Ohm, params.temperature_K
        )
        s_total = total_noise_psd(s_shot, s_j)
        i_n = total_noise_asd(s_total)
        i_rms = rms_noise(i_n, params.equivalent_noise_bandwidth_Hz)
        snr_lin_val = snr(i_ph, i_rms)
        snr_db_val = snr_db(snr_lin_val)
        nep_val = nep(i_n, r)
        dstar_val = detectivity(params.detector_area_m2, nep_val)

        shot_psd[i] = s_shot
        johnson_psd[i] = s_j
        total_psd[i] = s_total
        total_asd[i] = i_n
        rms[i] = i_rms
        snr_lin[i] = snr_lin_val
        snr_db_arr[i] = snr_db_val
        nep_arr[i] = nep_val
        dstar_arr[i] = dstar_val

    return SweepResult(
        parameter_name="optical_power_W",
        parameter_values=optical_powers,
        optical_power_W=optical_powers,
        photocurrent_A=r * optical_powers,
        shot_noise_psd_A2_per_Hz=shot_psd,
        johnson_noise_psd_A2_per_Hz=johnson_psd,
        total_noise_psd_A2_per_Hz=total_psd,
        total_noise_asd_A_per_sqrt_Hz=total_asd,
        rms_noise_A=rms,
        snr_linear=snr_lin,
        snr_dB=snr_db_arr,
        nep_W_per_sqrt_Hz=nep_arr,
        detectivity_Jones=dstar_arr,
        metadata=_base_metadata(params),
    )


def temperature_sweep(
    params: PhotodiodeParameters,
    t_min_K: float,
    t_max_K: float,
    num_points: int,
    optical_power_W: float,
) -> SweepResult:
    """Sweep absolute temperature across [t_min, t_max]."""
    if t_min_K <= 0:
        raise ValueError("t_min_K must be > 0.")
    if t_max_K <= t_min_K:
        raise ValueError("t_max_K must be > t_min_K.")
    if num_points < 2:
        raise ValueError("num_points must be >= 2.")
    if optical_power_W < 0:
        raise ValueError("optical_power_W must be >= 0.")

    temperatures = np.linspace(t_min_K, t_max_K, num_points)
    r = params.responsivity_A_per_W
    i_ph = photocurrent(r, optical_power_W)

    shot_psd = shot_noise_psd(i_ph, params.dark_current_A)
    johnson_psd = np.empty(num_points, dtype=float)
    total_psd = np.empty(num_points, dtype=float)
    total_asd = np.empty(num_points, dtype=float)
    rms = np.empty(num_points, dtype=float)
    snr_lin = np.empty(num_points, dtype=float)
    snr_db_arr = np.empty(num_points, dtype=float)
    nep_arr = np.empty(num_points, dtype=float)
    dstar_arr = np.empty(num_points, dtype=float)

    for i, t in enumerate(temperatures):
        s_j = johnson_noise_psd(params.shunt_resistance_Ohm, t)
        s_total = total_noise_psd(shot_psd, s_j)
        i_n = total_noise_asd(s_total)
        i_rms = rms_noise(i_n, params.equivalent_noise_bandwidth_Hz)
        snr_lin_val = snr(i_ph, i_rms)
        snr_db_val = snr_db(snr_lin_val)
        nep_val = nep(i_n, r)
        dstar_val = detectivity(params.detector_area_m2, nep_val)

        johnson_psd[i] = s_j
        total_psd[i] = s_total
        total_asd[i] = i_n
        rms[i] = i_rms
        snr_lin[i] = snr_lin_val
        snr_db_arr[i] = snr_db_val
        nep_arr[i] = nep_val
        dstar_arr[i] = dstar_val

    return SweepResult(
        parameter_name="temperature_K",
        parameter_values=temperatures,
        optical_power_W=np.full(num_points, optical_power_W),
        photocurrent_A=np.full(num_points, i_ph),
        shot_noise_psd_A2_per_Hz=np.full(num_points, shot_psd),
        johnson_noise_psd_A2_per_Hz=johnson_psd,
        total_noise_psd_A2_per_Hz=total_psd,
        total_noise_asd_A_per_sqrt_Hz=total_asd,
        rms_noise_A=rms,
        snr_linear=snr_lin,
        snr_dB=snr_db_arr,
        nep_W_per_sqrt_Hz=nep_arr,
        detectivity_Jones=dstar_arr,
        metadata=_base_metadata(params),
    )


def dark_current_sweep(
    params: PhotodiodeParameters,
    i_min_A: float,
    i_max_A: float,
    num_points: int,
    optical_power_W: float,
) -> SweepResult:
    """Sweep dark current across [i_min, i_max]."""
    if i_min_A < 0:
        raise ValueError("i_min_A must be >= 0.")
    if i_max_A <= i_min_A:
        raise ValueError("i_max_A must be > i_min_A.")
    if num_points < 2:
        raise ValueError("num_points must be >= 2.")
    if optical_power_W < 0:
        raise ValueError("optical_power_W must be >= 0.")

    dark_currents = np.linspace(i_min_A, i_max_A, num_points)
    r = params.responsivity_A_per_W
    i_ph = photocurrent(r, optical_power_W)

    s_j = johnson_noise_psd(params.shunt_resistance_Ohm, params.temperature_K)
    shot_psd = np.empty(num_points, dtype=float)
    total_psd = np.empty(num_points, dtype=float)
    total_asd = np.empty(num_points, dtype=float)
    rms = np.empty(num_points, dtype=float)
    snr_lin = np.empty(num_points, dtype=float)
    snr_db_arr = np.empty(num_points, dtype=float)
    nep_arr = np.empty(num_points, dtype=float)
    dstar_arr = np.empty(num_points, dtype=float)

    for i, i_d in enumerate(dark_currents):
        s_shot = shot_noise_psd(i_ph, i_d)
        s_total = total_noise_psd(s_shot, s_j)
        i_n = total_noise_asd(s_total)
        i_rms = rms_noise(i_n, params.equivalent_noise_bandwidth_Hz)
        snr_lin_val = snr(i_ph, i_rms)
        snr_db_val = snr_db(snr_lin_val)
        nep_val = nep(i_n, r)
        dstar_val = detectivity(params.detector_area_m2, nep_val)

        shot_psd[i] = s_shot
        total_psd[i] = s_total
        total_asd[i] = i_n
        rms[i] = i_rms
        snr_lin[i] = snr_lin_val
        snr_db_arr[i] = snr_db_val
        nep_arr[i] = nep_val
        dstar_arr[i] = dstar_val

    return SweepResult(
        parameter_name="dark_current_A",
        parameter_values=dark_currents,
        optical_power_W=np.full(num_points, optical_power_W),
        photocurrent_A=np.full(num_points, i_ph),
        shot_noise_psd_A2_per_Hz=shot_psd,
        johnson_noise_psd_A2_per_Hz=np.full(num_points, s_j),
        total_noise_psd_A2_per_Hz=total_psd,
        total_noise_asd_A_per_sqrt_Hz=total_asd,
        rms_noise_A=rms,
        snr_linear=snr_lin,
        snr_dB=snr_db_arr,
        nep_W_per_sqrt_Hz=nep_arr,
        detectivity_Jones=dstar_arr,
        metadata=_base_metadata(params),
    )


def shunt_resistance_sweep(
    params: PhotodiodeParameters,
    r_min_Ohm: float,
    r_max_Ohm: float,
    num_points: int,
    optical_power_W: float,
) -> SweepResult:
    """Sweep shunt resistance across [r_min, r_max]."""
    if r_min_Ohm <= 0:
        raise ValueError("r_min_Ohm must be > 0.")
    if r_max_Ohm <= r_min_Ohm:
        raise ValueError("r_max_Ohm must be > r_min_Ohm.")
    if num_points < 2:
        raise ValueError("num_points must be >= 2.")
    if optical_power_W < 0:
        raise ValueError("optical_power_W must be >= 0.")

    resistances = np.linspace(r_min_Ohm, r_max_Ohm, num_points)
    r = params.responsivity_A_per_W
    i_ph = photocurrent(r, optical_power_W)
    s_shot = shot_noise_psd(i_ph, params.dark_current_A)

    johnson_psd = np.empty(num_points, dtype=float)
    total_psd = np.empty(num_points, dtype=float)
    total_asd = np.empty(num_points, dtype=float)
    rms = np.empty(num_points, dtype=float)
    snr_lin = np.empty(num_points, dtype=float)
    snr_db_arr = np.empty(num_points, dtype=float)
    nep_arr = np.empty(num_points, dtype=float)
    dstar_arr = np.empty(num_points, dtype=float)

    for i, r_sh in enumerate(resistances):
        s_j = johnson_noise_psd(r_sh, params.temperature_K)
        s_total = total_noise_psd(s_shot, s_j)
        i_n = total_noise_asd(s_total)
        i_rms = rms_noise(i_n, params.equivalent_noise_bandwidth_Hz)
        snr_lin_val = snr(i_ph, i_rms)
        snr_db_val = snr_db(snr_lin_val)
        nep_val = nep(i_n, r)
        dstar_val = detectivity(params.detector_area_m2, nep_val)

        johnson_psd[i] = s_j
        total_psd[i] = s_total
        total_asd[i] = i_n
        rms[i] = i_rms
        snr_lin[i] = snr_lin_val
        snr_db_arr[i] = snr_db_val
        nep_arr[i] = nep_val
        dstar_arr[i] = dstar_val

    return SweepResult(
        parameter_name="shunt_resistance_Ohm",
        parameter_values=resistances,
        optical_power_W=np.full(num_points, optical_power_W),
        photocurrent_A=np.full(num_points, i_ph),
        shot_noise_psd_A2_per_Hz=np.full(num_points, s_shot),
        johnson_noise_psd_A2_per_Hz=johnson_psd,
        total_noise_psd_A2_per_Hz=total_psd,
        total_noise_asd_A_per_sqrt_Hz=total_asd,
        rms_noise_A=rms,
        snr_linear=snr_lin,
        snr_dB=snr_db_arr,
        nep_W_per_sqrt_Hz=nep_arr,
        detectivity_Jones=dstar_arr,
        metadata=_base_metadata(params),
    )


def responsivity_sweep(
    params: PhotodiodeParameters,
    r_min_A_per_W: float,
    r_max_A_per_W: float,
    num_points: int,
    optical_power_W: float,
) -> SweepResult:
    """Sweep spectral responsivity across [r_min, r_max]."""
    if r_min_A_per_W <= 0:
        raise ValueError("r_min_A_per_W must be > 0.")
    if r_max_A_per_W <= r_min_A_per_W:
        raise ValueError("r_max_A_per_W must be > r_min_A_per_W.")
    if num_points < 2:
        raise ValueError("num_points must be >= 2.")
    if optical_power_W < 0:
        raise ValueError("optical_power_W must be >= 0.")

    responsivities = np.linspace(r_min_A_per_W, r_max_A_per_W, num_points)
    i_d = params.dark_current_A
    s_j = johnson_noise_psd(params.shunt_resistance_Ohm, params.temperature_K)

    photocurrents = np.empty(num_points, dtype=float)
    shot_psd = np.empty(num_points, dtype=float)
    total_psd = np.empty(num_points, dtype=float)
    total_asd = np.empty(num_points, dtype=float)
    rms = np.empty(num_points, dtype=float)
    snr_lin = np.empty(num_points, dtype=float)
    snr_db_arr = np.empty(num_points, dtype=float)
    nep_arr = np.empty(num_points, dtype=float)
    dstar_arr = np.empty(num_points, dtype=float)

    for i, r in enumerate(responsivities):
        i_ph = photocurrent(r, optical_power_W)
        s_shot = shot_noise_psd(i_ph, i_d)
        s_total = total_noise_psd(s_shot, s_j)
        i_n = total_noise_asd(s_total)
        i_rms = rms_noise(i_n, params.equivalent_noise_bandwidth_Hz)
        snr_lin_val = snr(i_ph, i_rms)
        snr_db_val = snr_db(snr_lin_val)
        nep_val = nep(i_n, r)
        dstar_val = detectivity(params.detector_area_m2, nep_val)

        photocurrents[i] = i_ph
        shot_psd[i] = s_shot
        total_psd[i] = s_total
        total_asd[i] = i_n
        rms[i] = i_rms
        snr_lin[i] = snr_lin_val
        snr_db_arr[i] = snr_db_val
        nep_arr[i] = nep_val
        dstar_arr[i] = dstar_val

    return SweepResult(
        parameter_name="responsivity_A_per_W",
        parameter_values=responsivities,
        optical_power_W=np.full(num_points, optical_power_W),
        photocurrent_A=photocurrents,
        shot_noise_psd_A2_per_Hz=shot_psd,
        johnson_noise_psd_A2_per_Hz=np.full(num_points, s_j),
        total_noise_psd_A2_per_Hz=total_psd,
        total_noise_asd_A_per_sqrt_Hz=total_asd,
        rms_noise_A=rms,
        snr_linear=snr_lin,
        snr_dB=snr_db_arr,
        nep_W_per_sqrt_Hz=nep_arr,
        detectivity_Jones=dstar_arr,
        metadata=_base_metadata(params),
    )
