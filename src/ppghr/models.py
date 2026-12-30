"""Gradient-boosting regressor and peak snapping."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor


def make_booster(n_trees=300):
    """Unfitted gradient-boosting regressor with absolute-error loss.

    Early stopping stays off: scikit-learn validates it on a random 10% of windows, which
    overlap training windows by up to 6 of 8 seconds. nested_loso() chooses n_trees instead.
    """
    return HistGradientBoostingRegressor(loss="absolute_error", max_iter=n_trees,
                                         learning_rate=0.1, early_stopping=False,
                                         random_state=0)


def snap_to_peaks(predictions, peak_bpm, max_distance=10):
    """Replace each prediction with the nearest PPG spectral peak within max_distance bpm."""
    distance = np.abs(peak_bpm - np.asarray(predictions)[:, None])
    nearest = distance.argmin(axis=1)
    rows = np.arange(len(predictions))
    close_enough = distance[rows, nearest] <= max_distance
    return np.where(close_enough, peak_bpm[rows, nearest], predictions)
