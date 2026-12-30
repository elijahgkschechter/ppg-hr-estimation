"""Seed sensitivity of the CNN, and the final model: the average of three training runs.

Trains the CNN twice more with other seeds on the same leave-one-subject-out folds. Reports the
mean and SD of the three runs, and the error of their averaged predictions.

Run after train_cnn.py:   python scripts/train_cnn_ensemble.py   (about 5 minutes)

Outputs
  results/cnn_ensemble.json            summary (tracked by git)
  data/cnn_ensemble_predictions.npy    prediction for every window
"""

import json

import numpy as np

from ppghr.data import PROCESSED_DIR, PROJECT_DIR
from ppghr.deep import best_device, history_index, loso_cnn, network_spectra
from ppghr.evaluate import per_subject_mae
from ppghr.metrics import within
from ppghr.windows import load_all_windows

DATA_DIR = PROCESSED_DIR.parent

device = best_device()
data = load_all_windows()
y = data["hr"].astype(np.float32)
subjects = data["subject"]
spectra, bpm_grid = network_spectra(data)
hist = history_index(subjects)

runs = [np.load(DATA_DIR / "cnn_predictions.npz")["cnn"]]   # run 1, from train_cnn.py
for run in (2, 3):
    runs.append(loso_cnn(spectra, hist, y, bpm_grid, subjects, seed_offset=1000 * run,
                         cache_dir=DATA_DIR / "cache" / f"cnn_run{run}", device=device))

scores = [per_subject_mae(p, y, subjects)[1] for p in runs]
ensemble = np.mean(runs, axis=0)
ensemble_per_subject, ensemble_score = per_subject_mae(ensemble, y, subjects)
print(f"Single CNN, 3 runs: {np.mean(scores):.2f} +/- {np.std(scores, ddof=1):.2f} bpm "
      f"(runs: {', '.join(f'{s:.2f}' for s in scores)})")
print(f"Average of the 3 networks: {ensemble_score:.2f} bpm "
      f"({within(ensemble, y):.1f}% within 5 bpm)")

summary = {
    "single_run_mae": [round(s, 2) for s in scores],
    "mean": round(float(np.mean(scores)), 2),
    "std": round(float(np.std(scores, ddof=1)), 2),
    "ensemble_of_3_mae": round(ensemble_score, 2),
    "ensemble_per_subject": {f"S{s}": round(v, 2) for s, v in ensemble_per_subject.items()},
}
(PROJECT_DIR / "results" / "cnn_ensemble.json").write_text(json.dumps(summary, indent=2) + "\n")
np.save(DATA_DIR / "cnn_ensemble_predictions.npy", ensemble)
print("Saved results/cnn_ensemble.json and data/cnn_ensemble_predictions.npy")
