"""CNN with leave-one-subject-out evaluation, alone and combined with gradient boosting.

Run after train_gradient_boosting.py:   python scripts/train_cnn.py

About 9 s per fold on an Apple-silicon GPU. Finished folds are reused from data/cache/cnn_run1/,
so delete that folder after changing the network or its input.

Outputs
  results/cnn.json            summary (tracked by git)
  data/cnn_predictions.npz    prediction for every window
"""

import json

import numpy as np

from ppghr.data import ACTIVITY_NAMES, PROCESSED_DIR, PROJECT_DIR
from ppghr.deep import best_device, history_index, loso_cnn, network_spectra
from ppghr.evaluate import per_subject_mae
from ppghr.features import peak_features
from ppghr.metrics import within
from ppghr.models import snap_to_peaks
from ppghr.windows import load_all_windows

DATA_DIR = PROCESSED_DIR.parent
COMBINED = "CNN + gradient boosting average, snapped"

device = best_device()
print("Training on:", device, flush=True)

data = load_all_windows()
y = data["hr"].astype(np.float32)
subjects, activity = data["subject"], data["activity"]
spectra, bpm_grid = network_spectra(data)
hist = history_index(subjects)
peak_bpm = peak_features(data)[:, :5]
print(f"Network input per window: {hist.shape[1]} windows x {spectra.shape[1]} signals x "
      f"{spectra.shape[2]} bins", flush=True)

cnn = loso_cnn(spectra, hist, y, bpm_grid, subjects, seed_offset=0,
               cache_dir=DATA_DIR / "cache" / "cnn_run1", device=device)

booster = np.load(DATA_DIR / "gradient_boosting_predictions.npz")["predictions"]
results = {
    "CNN": cnn,
    "CNN, snapped": snap_to_peaks(cnn, peak_bpm),
    "Gradient boosting": booster,
    COMBINED: snap_to_peaks((cnn + booster) / 2, peak_bpm),
}
summary = {}
print()
for name, p in results.items():
    per_subject, average = per_subject_mae(p, y, subjects)
    errors = np.abs(p - y)
    summary[name] = {
        "mae": round(average, 2),
        "within_5_bpm_percent": round(within(p, y), 1),
        "per_subject": {f"S{s}": round(v, 2) for s, v in per_subject.items()},
        "per_activity": {ACTIVITY_NAMES[a]: round(float(errors[activity == a].mean()), 2)
                         for a in np.unique(activity)},
    }
    print(f"{name:<42} {average:5.2f} bpm   ({summary[name]['within_5_bpm_percent']}% within 5 bpm)")

(PROJECT_DIR / "results").mkdir(exist_ok=True)
(PROJECT_DIR / "results" / "cnn.json").write_text(json.dumps(summary, indent=2) + "\n")
np.savez(DATA_DIR / "cnn_predictions.npz", cnn=cnn, combined=results[COMBINED],
         hr=y, subject=subjects, activity=activity)
print("\nSaved results/cnn.json and data/cnn_predictions.npz")
