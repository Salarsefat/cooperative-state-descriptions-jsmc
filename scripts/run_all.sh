#!/usr/bin/env bash
# Reproduce the numerical results and figures.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD"
python -m pytest -q
python scripts/run_experiments.py --jobs "${JOBS:-2}"
python scripts/spot_values.py
python scripts/run_sensitivity.py
python scripts/make_figures.py
echo "Done: results/ and figures/"
