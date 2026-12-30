#!/usr/bin/env bash
# Rebuild every reported number and figure from the raw PPG-DaLiA download (1.5 to 2 hours).
# Usage: bash scripts/reproduce.sh
# Finished folds are reused from data/. Delete data/ first for a run from scratch.
set -euo pipefail
cd "$(dirname "$0")/.."

python scripts/make_dataset.py
pytest -q                               # after make_dataset.py, so the real-data tests run too
python scripts/train_gradient_boosting.py
python scripts/train_cnn.py
python scripts/train_cnn_ensemble.py
jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.record_timing=False notebooks/*.ipynb
python scripts/make_figures.py
