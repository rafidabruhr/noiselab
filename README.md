# NoiseLab

<p align="center">
  <img src="logo/nl_inversion.png" alt="NoiseLab Dark Logo" width="220">&nbsp;&nbsp;&nbsp;
  <img src="logo/nl_white.png" alt="NoiseLab Light Logo" width="220">
</p>

An open source python framework for characterizing noise and sensitivity in PIN photodiodes.

NoiseLab models the two main noise sources in a PIN photodiode: shot noise (from the signal and dark current) and Johnson-Nyquist noise (from the shunt resistance) and works out SNR, spectral NEP, and specific detectivity (D*) from them. It also checks where shot noise and Johnson noise cross over, both analytically and from the simulated curves, and comes with a sweep engine, plotting, and a desktop GUI.

## Functions

- Shot noise and Johnson noise, combined correctly as power spectral densities (not just added as amplitudes)
- Photocurrent, RMS noise, SNR (linear and dB), spectral NEP, detectivity in Jones
- Shot/Johnson crossover: an analytical formula and a numerical check against the simulated curves, plus which noise source dominates at a given point
- Sweeps over optical power, temperature, dark current, shunt resistance, responsivity
- Publication-style plots (uses LaTeX if you have it installed, falls back to matplotlib's own Computer Modern fonts if not)
- A tkinter GUI for entering parameters and seeing the plots, with auto-numbered PNG exports
- 91 unit tests

## Installation

```powershell
pip install -e .
```

## Running NoiseLab

```powershell
# the GUI
python visualize_results.py

# the tests
pytest noiselab/tests
```

## Layout

```
NoiseLab/
├── visualize_results.py     # the GUI
├── noiselab/
│   ├── constants.py          # q, k_B, h, c; exact CODATA 2019 values
│   ├── photodiode.py         # device parameters + validation
│   ├── noise.py               # shot and Johnson noise
│   ├── metrics.py             # SNR, NEP, detectivity, photocurrent
│   ├── analysis.py            # crossover and dominance analysis
│   ├── simulation.py          # the sweeps
│   ├── plotting.py            # plots
│   └── tests/
├── notebooks/
└── exports/                   # where the GUI saves plots
```

## Core Physics

- All constants are exact CODATA 2019 values.
- Noise PSDs are one-sided (A²/Hz). Shot and Johnson noise get added at the power level, not the amplitude level, adding amplitude spectral densities directly is a common mistake and gives the wrong answer.
- Shot noise: $S_{\mathrm{shot}} = 2q(I_{\mathrm{ph}} + I_d)$
- Johnson noise: $S_J = 4k_BT/R_{\mathrm{sh}}$ (zero if $R_{\mathrm{sh}}$ is infinite)
- Detectivity converts the detector area from m² to cm² before computing D*, since Jones is defined with cm², not m².
- Everything assumes white noise, which is fine for the regime this models; see below.

## Deriving noise crossover

The two noise mechanisms are independent, so they combine at the power-spectral-density level:

$$
S_{\mathrm{shot}} = 2q\left(I_{\mathrm{ph}} + I_d\right), \qquad
S_J = \frac{4k_BT}{R_{\mathrm{sh}}}, \qquad
S_{\mathrm{total}} = S_{\mathrm{shot}} + S_J
$$

The crossover is the operating point where the two are equal: below it, Johnson noise dominates; above it, shot noise does:

$$
S_{\mathrm{shot}} = S_J \quad\Longrightarrow\quad 2q\left(I_{\mathrm{ph,c}} + I_d\right) = \frac{4k_BT}{R_{\mathrm{sh}}}
$$

Solving for the crossover photocurrent:

$$
I_{\mathrm{ph,c}} = \frac{2k_BT}{qR_{\mathrm{sh}}} - I_d
$$

Converting to optical power via the photocurrent relation $I_{\mathrm{ph}} = R_\lambda P_{\mathrm{opt}}$, where $R_\lambda$ is the responsivity:

$$
P_{\mathrm{opt,c}} = \frac{I_{\mathrm{ph,c}}}{R_\lambda} = \frac{1}{R_\lambda}\left(\frac{2k_BT}{qR_{\mathrm{sh}}} - I_d\right)
$$

A **positive** crossover power only exists when $I_{\mathrm{ph,c}} > 0$, i.e. when $\dfrac{2k_BT}{qR_{\mathrm{sh}}} > I_d$. If the dark current already exceeds this thermal term, shot noise dominates at every optical power, there's no regime to find, and `analytical_crossover()` reports that explicitly (`has_positive_crossover = False`) rather than returning a misleading negative or zero value.

`numerical_crossover_power()` checks this independently: it sweeps optical power, computes both noise PSDs directly from the simulation, and finds where the simulated curves actually cross by linear interpolation around the sign change in $S_{\mathrm{shot}} - S_J$. The two methods: closed-form and simulated, agree to within rounding whenever a positive crossover exists.

## Limitations

NoiseLab models a PIN photodiode at DC/low frequency, with the shunt resistance as the only Johnson noise source. That's a deliberate choice to keep things correct within a clear boundary, not an oversight. It means a few things are missing:

- **No junction capacitance or bandwidth rolloff.** If you need to know how a photodiode behaves at GHz speeds, capacitance dominates and this tool doesn't touch it.
- **No amplifier or transimpedance noise.** This models the photodiode only, not the amplifier after it. Amplifier noise-matching (minimum noise figure, noise resistance, optimum source impedance, that kind of thing) is its own separate problem.
- **No avalanche gain.** This is for PIN photodiodes, not APDs — no gain, no excess noise factor.
- **No background light.** The model assumes dark or near-dark conditions. It doesn't add noise from ambient or blackbody photons hitting the detector.
- **No charge-integration or reset noise.** Receivers that integrate charge on a capacitor (kT/C noise, double sampling, that style of circuit) work differently from what's modeled here.

If this needs to grow later, adding junction capacitance and a bandwidth rolloff term is a reasonable next step and would fit into the existing code without much trouble. Amplifier noise-matching or full receiver modeling would really be a different project, not an extension of this one.

## Validation Runs

- All 91 tests pass, including edge cases like zero optical power, infinite shunt resistance, and very low temperatures.
- The analytical crossover formula and the numerical crossover (found by sweeping and checking where the curves actually cross) agree with each other.
- The physical constants match CODATA 2019 exactly.

## License

See `LICENSE`.
