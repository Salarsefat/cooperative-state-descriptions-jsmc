# Cooperative State Descriptions for Multiple-Access JSMC

Source code accompanying **Seyed Salar Sefati, Seyedeh Tina Sefati, and Bahman Arasteh**, “Cooperative State Descriptions for Joint State and Message Communication over Multiple-Access Channels.” The manuscript is not distributed in this repository.

The code evaluates the paper's quadratic-Gaussian two-user multiple-access example: cooperative state descriptions (CSD), a private-only variant, a reimplementation of the reference baseline, time sharing, and a full-cooperation outer bound. It uses synthetic Gaussian models; no external dataset or precomputed results are needed.

## Reproduce

Use Python 3.10 or newer from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
bash scripts/run_all.sh
```

`run_all.sh` runs the tests and full numerical sweeps, then regenerates JSON results, consistency checks, and paper figures locally in `results/` and `figures/`. These generated files are ignored by Git. The full sweep takes about 25 minutes on two CPU cores. For a faster, coarser check, run `python scripts/run_experiments.py --quick --jobs 2`; the subsequent figure and consistency script expects the full result grid.

The runners can also be used individually, in this order:

```bash
python scripts/run_experiments.py --jobs 2
python scripts/spot_values.py
python scripts/run_sensitivity.py
python scripts/make_figures.py
```

The optimizer uses fixed seeds and multiple starts. Small numerical differences can occur with different library versions or platforms. `results/consistency_report.txt` checks key inclusions and bounds after the full run.

## Source layout

- `csd/`: Gaussian information quantities, coding scenarios, optimization, and experiment helpers.
- `scripts/`: numerical sweeps, independent spot checks, sensitivity analysis, and figure generation.
- `tests/`: closed-form, projection, and bound checks.

The code is licensed under MIT; see `LICENSE`. The manuscript and its publication rights are separate from this software license.
