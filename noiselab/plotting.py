"""Research plotting routines for NoiseLab.

All plots use one-sided PSD conventions and explicit unit labels. Fonts are
set to Computer Modern (via mathtext) or Century Schoolbook depending on the
``font_family`` choice. Plotting code is strictly separated from physical
calculations: it consumes ``SweepResult`` and ``CrossoverResult`` objects
produced by ``simulation.py`` and ``analysis.py``.
"""

from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from .analysis import CrossoverResult
from .simulation import SweepResult


# ---------------------------------------------------------------------------
# Global styling
# ---------------------------------------------------------------------------

_FONT_FAMILIES = {
    "computer_modern": {
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "Latin Modern Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
    },
    "century_schoolbook": {
        "font.family": "serif",
        "font.serif": [
            "Century Schoolbook",
            "TeX Gyre Schola",
            "DejaVu Serif",
        ],
        "mathtext.fontset": "cm",
    },
}


def set_research_style(font_family: str = "computer_modern") -> None:
    """Apply a publication-ready matplotlib style.

    Parameters
    ----------
    font_family : str
        Either ``"computer_modern"`` or ``"century_schoolbook"``.
    """
    if font_family not in _FONT_FAMILIES:
        raise ValueError(
            f"Unknown font_family '{font_family}'. "
            f"Choose from {list(_FONT_FAMILIES)}."
        )
    rc = _FONT_FAMILIES[font_family]
    plt.rcParams.update(
        {
            **rc,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "figure.dpi": 100,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
        }
    )


# ---------------------------------------------------------------------------
# Noise vs. optical power
# ---------------------------------------------------------------------------


def plot_noise_vs_optical_power(
    result: SweepResult,
    ax: Optional[plt.Axes] = None,
    loglog: bool = True,
) -> plt.Axes:
    """Plot shot, Johnson, and total noise PSD vs. optical power.

    Parameters
    ----------
    result : SweepResult
        Output from :func:`optical_power_sweep`.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.
    loglog : bool
        If True, use log-log axes.

    Returns
    -------
    plt.Axes
        The axes the plot was drawn on.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 4.2))

    p = result.optical_power_W
    ax.plot(
        p,
        result.shot_noise_psd_A2_per_Hz,
        label="Shot noise",
        color="#1f77b4",
        linewidth=1.5,
    )
    ax.plot(
        p,
        result.johnson_noise_psd_A2_per_Hz,
        label="Johnson–Nyquist noise",
        color="#d62728",
        linewidth=1.5,
    )
    ax.plot(
        p,
        result.total_noise_psd_A2_per_Hz,
        label="Total noise",
        color="#2ca02c",
        linewidth=1.5,
    )

    ax.set_xlabel("Incident optical power $P_\\mathrm{opt}$ (W)")
    ax.set_ylabel("One-sided noise PSD (A$^2$/Hz)")
    ax.set_title("Noise power spectral density vs. optical input power")
    ax.legend()

    if loglog:
        ax.set_xscale("log")
        ax.set_yscale("log")

    return ax


# ---------------------------------------------------------------------------
# SNR vs. optical power
# ---------------------------------------------------------------------------


def plot_snr_vs_optical_power(
    result: SweepResult,
    ax: Optional[plt.Axes] = None,
    loglog: bool = True,
) -> plt.Axes:
    """Plot SNR (linear and dB) vs. optical power."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 4.2))

    p = result.optical_power_W
    ax.plot(
        p,
        result.snr_linear,
        label="SNR (linear)",
        color="#1f77b4",
        linewidth=1.5,
    )
    ax2 = ax.twinx()
    ax2.plot(
        p,
        result.snr_dB,
        label="SNR (dB)",
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
    )

    ax.set_xlabel("Incident optical power $P_\\mathrm{opt}$ (W)")
    ax.set_ylabel("SNR (linear)", color="#1f77b4")
    ax2.set_ylabel("SNR (dB)", color="#d62728")
    ax.set_title("Signal-to-noise ratio vs. optical input power")

    if loglog:
        ax.set_xscale("log")

    # Combine legends from both axes
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    return ax


# ---------------------------------------------------------------------------
# NEP vs. optical power
# ---------------------------------------------------------------------------


def plot_nep_vs_optical_power(
    result: SweepResult,
    ax: Optional[plt.Axes] = None,
    loglog: bool = True,
) -> plt.Axes:
    """Plot spectral NEP vs. optical power."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 4.2))

    p = result.optical_power_W
    ax.plot(
        p,
        result.nep_W_per_sqrt_Hz,
        color="#9467bd",
        linewidth=1.5,
    )

    ax.set_xlabel("Incident optical power $P_\\mathrm{opt}$ (W)")
    ax.set_ylabel("Spectral NEP (W/√Hz)")
    ax.set_title("Spectral noise-equivalent power vs. optical input power")

    if loglog:
        ax.set_xscale("log")
        ax.set_yscale("log")

    return ax


# ---------------------------------------------------------------------------
# Detectivity vs. optical power
# ---------------------------------------------------------------------------


def plot_detectivity_vs_optical_power(
    result: SweepResult,
    ax: Optional[plt.Axes] = None,
    loglog: bool = True,
) -> plt.Axes:
    """Plot specific detectivity D* vs. optical power."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 4.2))

    p = result.optical_power_W
    ax.plot(
        p,
        result.detectivity_Jones,
        color="#8c564b",
        linewidth=1.5,
    )

    ax.set_xlabel("Incident optical power $P_\\mathrm{opt}$ (W)")
    ax.set_ylabel("Specific detectivity $D^*$ (Jones)")
    ax.set_title("Specific detectivity vs. optical input power")

    if loglog:
        ax.set_xscale("log")
        ax.set_yscale("log")

    return ax


# ---------------------------------------------------------------------------
# Composite: all metrics vs. optical power
# ---------------------------------------------------------------------------


def plot_all_metrics_vs_optical_power(
    result: SweepResult,
    figsize: tuple[float, float] = (10, 8),
    loglog: bool = True,
) -> plt.Figure:
    """Create a 2x2 composite figure: noise, SNR, NEP, D* vs. optical power.

    Returns the figure so the caller can save or show it.
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize, constrained_layout=True)

    plot_noise_vs_optical_power(result, ax=axes[0, 0], loglog=loglog)
    plot_snr_vs_optical_power(result, ax=axes[0, 1], loglog=loglog)
    plot_nep_vs_optical_power(result, ax=axes[1, 0], loglog=loglog)
    plot_detectivity_vs_optical_power(result, ax=axes[1, 1], loglog=loglog)

    return fig


# ---------------------------------------------------------------------------
# Crossover annotation
# ---------------------------------------------------------------------------


def annotate_crossover(
    ax: plt.Axes,
    crossover: CrossoverResult,
    optical_power_array: np.ndarray,
    shot_psd_array: np.ndarray,
    johnson_psd_array: np.ndarray,
) -> None:
    """Annotate a positive crossover on an existing noise-vs-power axis.

    Only annotates when ``crossover.has_positive_crossover`` is True.
    Otherwise, silently returns (no misleading crossing point is drawn).

    Parameters
    ----------
    ax : plt.Axes
        Axes on which the noise-vs-power curves are drawn.
    crossover : CrossoverResult
        Analytical or numerical crossover result.
    optical_power_array : np.ndarray
        Optical power values (W) matching the plotted curves.
    shot_psd_array : np.ndarray
        Shot-noise PSD values.
    johnson_psd_array : np.ndarray
        Johnson-noise PSD values.
    """
    if not crossover.has_positive_crossover:
        return

    p_c = crossover.optical_power_crossover_W
    if p_c is None:
        return

    # Interpolate PSD value at crossover power for marker placement
    shot_at_c = float(np.interp(p_c, optical_power_array, shot_psd_array))
    ax.axvline(p_c, color="black", linestyle=":", linewidth=1, alpha=0.7)
    ax.plot(
        p_c,
        shot_at_c,
        marker="o",
        markersize=6,
        color="black",
        label=f"Crossover at $P_\\mathrm{{opt,c}}={p_c:.2e}$ W",
    )
    ax.legend()
