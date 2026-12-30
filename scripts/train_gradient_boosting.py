"""Gradient boosting with nested leave-one-subject-out evaluation.

Run from the project folder:   python scripts/train_gradient_boosting.py

Takes about an hour: 45 exploration fits and 150 nested fits. Finished folds are reused from
data/cache/gradient_boosting/, so delete that folder after changing the features, model or options.

Outputs
  results/gradient_boosting.json            summary (tracked by git)
  data/gradient_boosting_predictions.npz    prediction for every window
"""

import json

import numpy as np

from ppghr.data import ACTIVITY_NAMES, PROCESSED_DIR, PROJECT_DIR
from ppghr.evaluate import nested_loso, per_subject_mae
from ppghr.features import build_features
from ppghr.metrics import within
from ppghr.models import make_booster, snap_to_peaks
from ppghr.windows import load_all_windows

DATA_DIR = PROCESSED_DIR.parent
CACHE_DIR = DATA_DIR / "cache" / "gradient_boosting"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

print("Building features...", flush=True)
data = load_all_windows()
y, subjects, activity = data["hr"], data["subject"], data["activity"]
X, columns, peak_bpm = build_features(data)
print(f"X: {X.shape}", flush=True)

feature_sets = {
    "spectra + peaks": np.concatenate([columns["spectra"], columns["peaks"]]),
    "+ peak history": np.concatenate([columns["spectra"], columns["peaks"], columns["peak_history"]]),
    "+ averages": np.arange(X.shape[1]),
}

# 1. Exploration: plain leave-one-subject-out with 300 trees for each feature set
exploration = {}
for set_number, (name, cols) in enumerate(feature_sets.items()):
    p = np.zeros(len(y))
    for subject in np.unique(subjects):
        cache_file = CACHE_DIR / f"explore_set{set_number}_S{subject}.npy"
        test = subjects == subject
        if cache_file.exists():
            p[test] = np.load(cache_file)
            continue
        model = make_booster(n_trees=300)
        model.fit(X[~test][:, cols], y[~test])
        p[test] = model.predict(X[test][:, cols])
        np.save(cache_file, p[test])
    exploration[name] = {
        "plain": round(per_subject_mae(p, y, subjects)[1], 2),
        "snapped": round(per_subject_mae(snap_to_peaks(p, peak_bpm), y, subjects)[1], 2),
    }
    print(f"Exploration  {name:<16} plain {exploration[name]['plain']:5.2f}  "
          f"snapped {exploration[name]['snapped']:5.2f} bpm", flush=True)

# 2. Reported result: nested leave-one-subject-out.
# Three inner folds over the 14 training subjects, rather than five, limit the run time.
predictions, choices = nested_loso(make_booster, X, y, subjects, feature_sets, peak_bpm,
                                   tree_options=(300, 1000), inner_folds=3,
                                   cache_dir=CACHE_DIR)
per_subject, average = per_subject_mae(predictions, y, subjects)
errors = np.abs(predictions - y)
per_activity = {ACTIVITY_NAMES[a]: round(float(errors[activity == a].mean()), 2)
                for a in np.unique(activity)}

summary = {
    "exploration_loso_300_trees": exploration,
    "nested_loso_mae": round(average, 2),
    "nested_per_subject_mae": {f"S{s}": round(v, 2) for s, v in per_subject.items()},
    "nested_choices": {f"S{s}": {"features": c[0], "trees": int(c[1]),
                                 "snap": None if c[2] is None else int(c[2])}
                       for s, c in choices.items()},
    "nested_per_activity_mae": per_activity,
    "within_5_bpm_percent": round(within(predictions, y), 1),
}
(PROJECT_DIR / "results").mkdir(exist_ok=True)
(PROJECT_DIR / "results" / "gradient_boosting.json").write_text(json.dumps(summary, indent=2) + "\n")
np.savez(DATA_DIR / "gradient_boosting_predictions.npz",
         predictions=predictions, hr=y, subject=subjects, activity=activity)

print(f"\nNested leave-one-subject-out MAE: {average:.2f} bpm")
print("Saved results/gradient_boosting.json and data/gradient_boosting_predictions.npz")
