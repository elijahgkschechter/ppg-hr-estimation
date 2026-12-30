"""Agreement statistics and error classification against the ECG reference."""

import numpy as np
from scipy import stats


def agreement(estimate, truth):
    """Error, bias, 95% limits of agreement and correlation of the estimate against ECG."""
    estimate = np.asarray(estimate, dtype=float)
    truth = np.asarray(truth, dtype=float)
    diff = estimate - truth
    abs_err = np.abs(diff)
    bias, sd = diff.mean(), diff.std(ddof=1)
    return {
        "MAE (bpm)": abs_err.mean(),
        "RMSE (bpm)": np.sqrt(np.mean(diff ** 2)),
        "MAPE (%)": 100 * np.mean(abs_err / truth),
        "bias (bpm)": bias,
        "lower limit of agreement (bpm)": bias - 1.96 * sd,
        "upper limit of agreement (bpm)": bias + 1.96 * sd,
        "95th percentile error (bpm)": np.percentile(abs_err, 95),
        "Pearson r": stats.pearsonr(estimate, truth)[0],
        "within 5 bpm (%)": 100 * np.mean(abs_err <= 5),
        "within 5 bpm or 10% (%)": 100 * np.mean(abs_err <= np.maximum(5, 0.1 * truth)),
    }


def bland_altman(ax, estimate, truth, title="", cmap="Blues"):
    """Bland-Altman plot: estimate minus ECG against the average of the two.

    Lines mark the bias and the 95% limits of agreement. Returns the hexbin (log color scale)
    so that the caller can add a color bar.
    """
    estimate = np.asarray(estimate, dtype=float)
    truth = np.asarray(truth, dtype=float)
    table = agreement(estimate, truth)
    hexbin = ax.hexbin((estimate + truth) / 2, estimate - truth, gridsize=80, bins="log",
                       cmap=cmap, mincnt=1, linewidths=0)
    for key, style, name in [("upper limit of agreement (bpm)", "--", "+1.96 SD"),
                             ("bias (bpm)", "-", "bias"),
                             ("lower limit of agreement (bpm)", "--", "\N{MINUS SIGN}1.96 SD")]:
        value = table[key]
        ax.axhline(value, color="black", linestyle=style, linewidth=1)
        ax.annotate(f"{name}: {value:+.1f}".replace("-", "\N{MINUS SIGN}"), (1, value),
                    xycoords=("axes fraction", "data"), xytext=(-4, 3),
                    textcoords="offset points", ha="right", va="bottom", fontsize=8)
    ax.set_xlabel("Average of estimate and ECG (bpm)")
    ax.set_ylabel("Estimate minus ECG (bpm)")
    ax.set_title(title, loc="left")
    return hexbin


def classify_large_errors(estimate, truth, motion_bpm, large=20, tolerance=5):
    """Label each window's error. Errors above `large` bpm are split, in this order, into:

    - "near half or double the ECG rate": within `tolerance` bpm of it
    - "near a motion peak": within `tolerance` bpm of one of the accelerometer peaks
    - "other large error"
    """
    estimate = np.asarray(estimate, dtype=float)
    truth = np.asarray(truth, dtype=float)
    label = np.full(len(estimate), f"error of {large} bpm or less", dtype=object)
    is_large = np.abs(estimate - truth) > large
    harmonic = is_large & ((np.abs(estimate - 2 * truth) <= tolerance)
                           | (np.abs(estimate - truth / 2) <= tolerance))
    near_motion = np.abs(estimate[:, None] - motion_bpm).min(axis=1) <= tolerance
    label[is_large] = "other large error"
    label[harmonic] = "near half or double the ECG rate"
    label[is_large & ~harmonic & near_motion] = "near a motion peak"
    return label
