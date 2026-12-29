import shutil

import matplotlib.pyplot as plt

from noiselab.photodiode import PhotodiodeParameters
from noiselab.simulation import optical_power_sweep
from noiselab.analysis import analytical_crossover
from noiselab.plotting import (
    set_research_style,
    plot_noise_vs_optical_power,
    annotate_crossover,
)


def tex_available():
    if not (shutil.which("latex") and shutil.which("dvipng")):
        return False
    try:
        fig = plt.figure()
        fig.text(0.5, 0.5, r"$x$")
        fig.canvas.draw()
        plt.close(fig)
        return True
    except Exception:
        return False


set_research_style("computer_modern")

if tex_available():
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "mathtext.fontset": "cm",
    })
    print("Using LaTeX rendering.")
else:
    plt.rcParams["text.usetex"] = False
    print("No LaTeX/dvipng found, falling back to mathtext.")

plt.rcParams.update({
    "axes.linewidth": 0.8,
    "axes.edgecolor": "black",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
})

params = PhotodiodeParameters(
    responsivity=1.1,
    dark_current_A=1e-12,
    shunt_resistance_Ohm=1e8,
    temperature_K=300.0,
    detector_area_m2=7.854e-7,
    equivalent_noise_bandwidth_Hz=1.0,
)

result = optical_power_sweep(params, 1e-12, 1e-6, 200)

crossover = analytical_crossover(
    params.shunt_resistance_Ohm,
    params.temperature_K,
    params.dark_current_A,
    params.responsivity_A_per_W,
)

print("Positive crossover:", crossover.has_positive_crossover)
if crossover.optical_power_crossover_W is not None:
    print(f"Crossover power: {crossover.optical_power_crossover_W:.3e} W")

fig, ax = plt.subplots(figsize=(7, 5))
plot_noise_vs_optical_power(result, ax=ax)
annotate_crossover(
    ax,
    crossover,
    result.optical_power_W,
    result.shot_noise_psd_A2_per_Hz,
    result.johnson_noise_psd_A2_per_Hz,
)

fig.savefig("crossover_validation.png", dpi=300, bbox_inches="tight", facecolor="white")
print("Saved crossover_validation.png")
