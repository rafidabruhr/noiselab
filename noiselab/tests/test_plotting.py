"""Unit tests for plotting routines.

Uses the Agg (non-interactive) matplotlib backend so no display is required.
"""

import matplotlib

matplotlib.use("Agg")

import pytest
from matplotlib.figure import Figure

from noiselab.analysis import CrossoverResult
from noiselab.plotting import (
    set_research_style,
    plot_noise_vs_optical_power,
    plot_snr_vs_optical_power,
    plot_nep_vs_optical_power,
    plot_detectivity_vs_optical_power,
    plot_all_metrics_vs_optical_power,
    annotate_crossover,
)
from noiselab.simulation import SweepResult, SimulationMetadata
from noiselab.photodiode import PhotodiodeParameters

import numpy as np


def make_sweep_result() -> SweepResult:
    n = 10
    p = np.logspace(-12, -6, n)
    r = 1.1
    shot = np.full(n, 1e-24)
    johnson = np.full(n, 1e-24)
    total = shot + johnson
    asd = np.sqrt(total)
    rms = np.full(n, 1e-9)
    snr_lin = np.full(n, 1e3)
    snr_db = np.full(n, 60.0)
    nep = np.full(n, 1e-12)
    dstar = np.full(n, 1e10)

    params = PhotodiodeParameters(
        responsivity=r,
        dark_current_A=1e-9,
        shunt_resistance_Ohm=1e8,
        temperature_K=300.0,
        detector_area_m2=1e-6,
        equivalent_noise_bandwidth_Hz=1.0,
    )
    return SweepResult(
        parameter_name="optical_power_W",
        parameter_values=p,
        optical_power_W=p,
        photocurrent_A=r * p,
        shot_noise_psd_A2_per_Hz=shot,
        johnson_noise_psd_A2_per_Hz=johnson,
        total_noise_psd_A2_per_Hz=total,
        total_noise_asd_A_per_sqrt_Hz=asd,
        rms_noise_A=rms,
        snr_linear=snr_lin,
        snr_dB=snr_db,
        nep_W_per_sqrt_Hz=nep,
        detectivity_Jones=dstar,
        metadata=SimulationMetadata(device_parameters=params),
    )


def test_set_research_style_computer_modern():
    set_research_style("computer_modern")
    import matplotlib.pyplot as plt

    assert plt.rcParams["font.family"] == ["serif"]
    assert "Computer Modern Roman" in plt.rcParams["font.serif"]
    assert plt.rcParams["mathtext.fontset"] == "cm"


def test_set_research_style_century_schoolbook():
    set_research_style("century_schoolbook")
    import matplotlib.pyplot as plt

    assert "Century Schoolbook" in plt.rcParams["font.serif"]
    assert plt.rcParams["mathtext.fontset"] == "cm"


def test_set_research_style_invalid():
    with pytest.raises(ValueError, match="Unknown font_family"):
        set_research_style("comic_sans")


def test_plot_noise_returns_axes_with_labels():
    result = make_sweep_result()
    ax = plot_noise_vs_optical_power(result)
    assert ax.get_xlabel().startswith("Incident optical power")
    assert "A" in ax.get_ylabel() and "Hz" in ax.get_ylabel()


def test_plot_noise_loglog_sets_scales():
    result = make_sweep_result()
    ax = plot_noise_vs_optical_power(result, loglog=True)
    assert ax.get_xscale() == "log"
    assert ax.get_yscale() == "log"


def test_plot_noise_linear_scales():
    result = make_sweep_result()
    ax = plot_noise_vs_optical_power(result, loglog=False)
    assert ax.get_xscale() == "linear"
    assert ax.get_yscale() == "linear"


def test_plot_snr_has_dual_y_axes():
    result = make_sweep_result()
    ax = plot_snr_vs_optical_power(result)
    assert ax.get_ylabel() != ""


def test_plot_nep_ylabel():
    result = make_sweep_result()
    ax = plot_nep_vs_optical_power(result)
    assert "NEP" in ax.get_ylabel() or "W" in ax.get_ylabel()


def test_plot_detectivity_ylabel():
    result = make_sweep_result()
    ax = plot_detectivity_vs_optical_power(result)
    assert "D" in ax.get_ylabel() or "Jones" in ax.get_ylabel()


def test_plot_all_metrics_returns_figure():
    result = make_sweep_result()
    fig = plot_all_metrics_vs_optical_power(result)
    assert isinstance(fig, Figure)
    # 4 subplots; SNR adds a twin axis → 5 axes total
    assert len(fig.axes) == 5


def test_annotate_crossover_no_positive_does_nothing():
    result = make_sweep_result()
    ax = plot_noise_vs_optical_power(result)
    crossover = CrossoverResult(
        photocurrent_crossover_A=-1e-9,
        optical_power_crossover_W=None,
        has_positive_crossover=False,
    )
    # Should not raise and should not add a marker
    annotate_crossover(
        ax,
        crossover,
        result.optical_power_W,
        result.shot_noise_psd_A2_per_Hz,
        result.johnson_noise_psd_A2_per_Hz,
    )
    lines = ax.get_lines()
    # Only the 3 original curves remain; no crossover marker
    assert len(lines) == 3


def test_annotate_crossover_positive_adds_marker():
    result = make_sweep_result()
    ax = plot_noise_vs_optical_power(result)
    crossover = CrossoverResult(
        photocurrent_crossover_A=1e-6,
        optical_power_crossover_W=1e-9,
        has_positive_crossover=True,
    )
    annotate_crossover(
        ax,
        crossover,
        result.optical_power_W,
        result.shot_noise_psd_A2_per_Hz,
        result.johnson_noise_psd_A2_per_Hz,
    )
    lines = ax.get_lines()
    # 3 curves + 1 axvline + 1 crossover marker
    assert len(lines) == 5
