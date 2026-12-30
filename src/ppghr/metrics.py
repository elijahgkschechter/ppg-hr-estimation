"""Error metrics for heart-rate estimates."""

import numpy as np


def mae(estimate, truth):
    """Mean absolute error in bpm."""
    return float(np.mean(np.abs(np.asarray(estimate) - np.asarray(truth))))


def within(estimate, truth, bpm=5):
    """Percentage of windows whose absolute error is at most `bpm`."""
    return float(100 * np.mean(np.abs(np.asarray(estimate) - np.asarray(truth)) <= bpm))
