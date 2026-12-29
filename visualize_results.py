import os
import tkinter as tk
from tkinter import ttk, messagebox

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.ticker import LogLocator

from noiselab.photodiode import PhotodiodeParameters
from noiselab.plotting import set_research_style
from noiselab.simulation import optical_power_sweep

try:
    set_research_style("computer_modern")
except Exception:
    plt.rcParams["mathtext.fontset"] = "cm"
    plt.rcParams["font.family"] = "serif"


def _tex_available() -> bool:
    import shutil
    if not (shutil.which("latex") and shutil.which("dvipng")):
        return False
    try:
        from matplotlib import pyplot as _plt
        _fig = _plt.figure()
        _fig.text(0.5, 0.5, r"$x$")
        _fig.canvas.draw()
        _plt.close(_fig)
        return True
    except Exception:
        return False


if _tex_available():
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "mathtext.fontset": "cm",
    })
else:
    plt.rcParams["text.usetex"] = False

plt.rcParams.update({
    "axes.linewidth": 0.8,
    "axes.edgecolor": "black",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 4.5,
    "ytick.major.size": 4.5,
    "xtick.minor.size": 2.5,
    "ytick.minor.size": 2.5,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.width": 0.6,
    "ytick.minor.width": 0.6,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.35,
})

EXPORT_DIR = "exports"


def build_figure(result, grid_spacing: int) -> plt.Figure:
    """Create a 2x2 grid of publication-quality plots with dynamic spacing."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    wspace = max(0.15, grid_spacing / 400.0)
    hspace = max(0.20, grid_spacing / 300.0)
    fig.subplots_adjust(
        wspace=wspace,
        hspace=hspace,
        left=0.09,
        right=0.97,
        top=0.94,
        bottom=0.09,
    )

    p = result.optical_power_W
    xlabel = r"Optical Power $P_{\mathrm{opt}}$ (W)"

    # Plot 1: Noise PSD
    ax = axes[0, 0]
    ax.loglog(p, result.shot_noise_psd_A2_per_Hz, label=r"Shot noise $S_{\mathrm{shot}}$", linewidth=1.5)
    ax.loglog(p, result.johnson_noise_psd_A2_per_Hz, label=r"Johnson noise $S_{\mathrm{J}}$", linewidth=1.5)
    ax.loglog(p, result.total_noise_psd_A2_per_Hz, label=r"Total $S_{\mathrm{tot}}$", color="black", linestyle="--", linewidth=1.2)
    ax.set_title("Noise Power Spectral Density")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"PSD (A$^2$/Hz)")
    ax.legend(loc="best")

    # Plot 2: SNR
    ax = axes[0, 1]
    ax.loglog(p, result.snr_linear, color="#1f77b4", linewidth=1.5)
    ax.set_title("Signal-to-Noise Ratio (Linear)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"SNR")

    # Plot 3: NEP
    ax = axes[1, 0]
    ax.loglog(p, result.nep_W_per_sqrt_Hz, color="#d62728", linewidth=1.5)
    ax.set_title("Noise Equivalent Power")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"NEP (W/$\sqrt{\mathrm{Hz}}$)")

    # Plot 4: Detectivity
    ax = axes[1, 1]
    ax.loglog(p, result.detectivity_Jones, color="#2ca02c", linewidth=1.5)
    ax.set_title(r"Specific Detectivity $D^{*}$")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"$D^{*}$ (Jones)")

    for ax in axes.flat:
        ax.grid(True, which="major", linestyle=":", linewidth=0.5, alpha=0.5)
        ax.grid(False, which="minor")
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=6))
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
        ax.tick_params(which="minor", bottom=True, left=True)

    return fig


class UnifiedApp:
    def __init__(self, root):
        self.root = root
        self.root.title("NoiseLab")
        self.root.geometry("1400x800")

        style = ttk.Style()
        style.theme_use('clam')

        # Configure global ttk font (change 'IBM Plex Sans' and size as desired)
        style.configure(".", font=("IBM Plex Sans", 10))
        style.configure("Heading.TLabel", font=("IBM", 12, "bold"))
        style.configure("Subheading.TLabel", font=("IBM Plex Sans", 10, "bold"))

        # Set custom window icon (place your 'noiselab_logo.ico' in the project folder)
        icon_path = "noiselab_logo.ico"
        if os.path.exists(icon_path):
            try:
                self.root.iconbitmap(icon_path)
            except Exception as e:
                print(f"Could not load icon: {e}")

        # Create paned window
        self.pane = ttk.PanedWindow(root, orient=tk.HORIZONTAL)
        self.pane.pack(fill=tk.BOTH, expand=True)

        # Left pane: Parameters
        self.params_frame = ttk.Frame(self.pane, width=420)
        self.create_params_ui(self.params_frame)
        self.pane.add(self.params_frame, weight=0)

        # Right pane: Plot
        self.plot_frame = ttk.Frame(self.pane)
        self.plot_title = ttk.Label(self.plot_frame, text="Simulation Results", font=("IBM Plex Sans", 10, "bold"))
        self.plot_title.pack(pady=10)
        self.canvas = None
        self.saved_label = None
        self.pane.add(self.plot_frame, weight=1)

    def create_params_ui(self, parent):
        main_frame = ttk.Frame(parent, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)

        ttk.Label(main_frame, text="Photodiode Parameters", font=("IBM Plex Sans", 12, "bold")).grid(
            row=0, column=0, columnspan=2, pady=(0, 15), sticky="w"
        )

        self.entries = {}
        self.add_row(main_frame, "Responsivity (A/W)", "1.1", 1)
        self.add_row(main_frame, "Dark Current (A)", "4e-9", 2)
        self.add_row(main_frame, "Shunt Resistance (Ohm)", "125e6", 3)
        self.add_row(main_frame, "Temperature (K)", "300.0", 4)
        self.add_row(main_frame, "Detector Area (m^2)", "7.854e-7", 5)
        self.add_row(main_frame, "Bandwidth (Hz)", "1.0", 6)

        ttk.Label(main_frame, text="Simulation Settings", font=("IBM Plex Sans", 10, "bold")).grid(
            row=7, column=0, columnspan=2, pady=(15, 5), sticky="w"
        )
        self.add_row(main_frame, "Optical Power Min (W)", "1e-12", 8)
        self.add_row(main_frame, "Optical Power Max (W)", "1e-6", 9)
        self.add_row(main_frame, "Number of Points", "100", 10)
        self.add_row(main_frame, "Grid Spacing (px)", "150", 11)

        self.run_button = ttk.Button(main_frame, text="Run Simulation & Plot", command=self.run_simulation)
        self.run_button.grid(row=12, column=0, columnspan=2, pady=(20, 0))

    def add_row(self, parent, label, default, row):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=5)
        entry = ttk.Entry(parent, width=20)
        entry.insert(0, default)
        entry.grid(row=row, column=1, sticky="e", pady=5, padx=(10, 0))
        key = label.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
        self.entries[key] = entry

    def get_value(self, label, cast=float):
        key = label.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
        return cast(self.entries[key].get())

    def run_simulation(self):
        try:
            params = PhotodiodeParameters(
                responsivity=self.get_value("Responsivity (A/W)"),
                dark_current_A=self.get_value("Dark Current (A)"),
                shunt_resistance_Ohm=self.get_value("Shunt Resistance (Ohm)"),
                temperature_K=self.get_value("Temperature (K)"),
                detector_area_m2=self.get_value("Detector Area (m^2)"),
                equivalent_noise_bandwidth_Hz=self.get_value("Bandwidth (Hz)"),
            )
            p_min_W = self.get_value("Optical Power Min (W)")
            p_max_W = self.get_value("Optical Power Max (W)")
            num_points = int(self.get_value("Number of Points"))
            grid_spacing = int(self.get_value("Grid Spacing (px)"))

            result = optical_power_sweep(params, p_min_W, p_max_W, num_points)
            fig = build_figure(result, grid_spacing)
            saved_path = self.save_figure(fig)
            self.show_plot(fig, saved_path)
        except Exception as e:
            messagebox.showerror("Error", f"Invalid input: {str(e)}")

    @staticmethod
    def save_figure(fig) -> str:
        os.makedirs(EXPORT_DIR, exist_ok=True)
        existing_files = [f for f in os.listdir(EXPORT_DIR) if f.endswith(".png")]
        numbers = [int(f.split('.')[0]) for f in existing_files if f.split('.')[0].isdigit()]
        next_num = max(numbers, default=0) + 1
        path = os.path.join(EXPORT_DIR, f"{next_num}.png")
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"Saved plot to: {path}")
        return path

    def show_plot(self, fig, saved_path):
        if self.canvas:
            self.canvas.get_tk_widget().destroy()
        if self.saved_label:
            self.saved_label.destroy()

        self.canvas = FigureCanvasTkAgg(fig, master=self.plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.saved_label = ttk.Label(self.plot_frame, text=f"Saved: {saved_path}")
        self.saved_label.pack(pady=4)


if __name__ == "__main__":
    root = tk.Tk()
    app = UnifiedApp(root)
    root.mainloop()
