# Neural Synchronization Model

Code for:

> "Modeling Neural Synchronization and Its Effect on Information Processing Efficiency"

A Kuramoto coupled-oscillator model with excitatory-inhibitory balance and a three-layer laminar structure, used to study how synchronization affects information processing.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python run_experiment.py --fast     # ~3 minutes
python run_experiment.py            # ~15 minutes, full version
python figures.py                   # generate figures
```

Results are written to `results/results.npz`. Figures go to `figures/`.

## Files

- `simulation.py` — Kuramoto model and batch integrator
- `analysis.py` — IPEI, dynamic range, peak detection
- `run_experiment.py` — runs all conditions, saves results
- `figures.py` — generates all 5 figures

## Notes

The model runs in the rotating reference frame with dimensionless frequencies. Lorentzian half-widths `Γ` are calibrated so the synchronization transition falls within `κ ∈ [0, 2]`, preserving the bandwidth ordering of cortical rhythms (gamma > beta > theta).

IPEI = H × r̄ (no penalty term). Because H decreases monotonically and r̄ increases monotonically with κ, their product has an emergent interior maximum.
