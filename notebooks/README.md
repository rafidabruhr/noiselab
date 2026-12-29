# NoiseLab Notebooks

This directory contains the four research notebooks. All notebooks use the
installed `noiselab` package and the `noiselab` kernel.

## Prerequisites

Jupyter is installed (verified: `jupyter 1.1.1`, `jupyterlab 4.7.0`,
`ipykernel 7.4.0`). If you need to reinstall:

```powershell
pip install jupyter ipykernel
python -m ipykernel install --user --name noiselab --display-name "NoiseLab (Python 3)"
```

## Install NoiseLab as an importable package

The notebooks import `noiselab.*`, so the package must be installed in
editable mode from the project root:

```powershell
cd "C:\Users\RAFID\Documents\NOISELABBBB\main"
pip install -e .
```

## Running

From a terminal, from the project root:

```powershell
cd "C:\Users\RAFID\Documents\NOISELABBBB\main"
jupyter lab
```

Then open any notebook and select the **"NoiseLab (Python 3)"** kernel.

## What each notebook shows

| Notebook | Focus | Default reference device |
|----------|-------|--------------------------|
| `01_baseline_model.ipynb` | Single-point metrics: photocurrent, shot/Johnson/total PSD, SNR, NEP, D*, analytical crossover | Hamamatsu G12180-010A |
| `02_optical_power_sweep.ipynb` | Optical-power sweep 1 pW–100 µW; numerical vs. analytical crossover | Hamamatsu G12180-010A |
| `03_parameter_sensitivity.ipynb` | One-at-a-time sweeps: temperature, dark current, shunt resistance, responsivity | Hamamatsu G12180-010A |
| `04_noise_regimes.ipynb` | Noise-regime maps across temperature and shunt resistance | Hamamatsu G12180-010A |

## Important note on the default reference device

The Hamamatsu G12180-010A parameter set used in all four notebooks is the
**illustrative datasheet combination** from the project documents. It is
explicitly **not a matched-condition operating point**: dark current is
specified at \(V_R = 5\) V while shunt resistance is specified at
\(V_R = 10\) mV.

A direct consequence: with \(I_d = 4\) nA and \(R_{sh} = 125\) MΩ,
dark-current shot noise vastly exceeds Johnson noise at zero optical
input, so the model reports **no positive crossover** in the default
notebook outputs. This is physically correct, not a bug.

To see a positive crossover, modify a notebook's device parameters to a
lower dark current and/or higher shunt resistance, for example:

```python
params = PhotodiodeParameters(
    responsivity=1.1,
    dark_current_A=1e-12,       # 1 pA
    shunt_resistance_Ohm=1e10,  # 10 Gohm
    temperature_K=300.0,
    detector_area_m2=7.85e-7,
    equivalent_noise_bandwidth_Hz=1.0,
)
```

With those parameters the analytical crossover photocurrent is
≈ 4.17 × 10⁻¹² A and the crossover optical power is ≈ 3.79 × 10⁻¹² W.

## Outputs

Each notebook saves its plots as PNG files into the current working
directory when executed. Executed notebooks (with outputs embedded) can
be produced from the project root with:

```powershell
python -m jupyter nbconvert --to notebook --execute notebooks/01_baseline_model.ipynb --output executed_01_baseline_model.ipynb --ExecutePreprocessor.kernel_name=noiselab
```

## Verification

- `python -m pytest tests/ -q` — 72 tests passing
- All four notebooks execute with zero errors using the `noiselab` kernel
