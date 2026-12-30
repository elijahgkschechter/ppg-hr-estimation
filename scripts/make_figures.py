"""Draw the README figures into figures/.

Run after the training scripts:   python scripts/make_figures.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from ppghr.baseline import band_spectrum, estimate_hr_fft
from ppghr.data import ACTIVITY_NAMES, FS_ACC, FS_PPG, PROCESSED_DIR, PROJECT_DIR
from ppghr.validation import bland_altman
from ppghr.windows import load_all_windows

DATA_DIR = PROCESSED_DIR.parent
FIG_DIR = PROJECT_DIR / "figures"

# Each method keeps its color in every figure
INK, INK_2, GRID = "#191919", "#555555", "#e4e4e4"
FFT_COLOR, BOOSTING_COLOR, CNN_COLOR = "#257de0", "#f47230", "#00b894"
MOTION_COLOR = BOOSTING_COLOR     # accelerometer spectrum; gradient boosting is not in that figure
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#d3e5fb", "#7fb3ef", "#257de0", "#164f94", "#0b2f5c"])

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 10, "axes.titlesize": 11,
    "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.edgecolor": "#bdbdbd", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(FIG_DIR / name, dpi=200)
    plt.close(fig)


def plot_error_by_activity(methods, truth, activity):
    """Dot plot with one row per activity, and the same numbers as a table on the right."""
    mae = {name: {a: np.abs(p - truth)[activity == a].mean() for a in np.unique(activity)}
           for name, (p, _) in methods.items()}
    final_name = list(methods)[-1]
    order = sorted(np.unique(activity), key=lambda a: mae[final_name][a])
    markers = {"FFT": "s", "Gradient boosting": "D", final_name: "o"}
    fig, ax = plt.subplots(figsize=(8.5, 4.4), layout="constrained")
    for row, a in enumerate(order):
        values = [mae[name][a] for name in methods]
        ax.plot([min(values), max(values)], [row, row], color=GRID, linewidth=2, zorder=1)
        for column, (name, (_, color)) in enumerate(methods.items()):
            hollow = name == "FFT"      # hollow, so it stays visible under the other markers
            ax.scatter(mae[name][a], row, s=95 if hollow else 48, marker=markers[name],
                       facecolor="white" if hollow else color, edgecolor=color, linewidth=1.8,
                       zorder=2 + column)
            ax.text(43.5 + 5.6 * column, row, f"{mae[name][a]:.1f}", ha="right", va="center",
                    color=INK if name == final_name else INK_2,
                    fontweight="bold" if name == final_name else "normal")
    for column, label in enumerate(["FFT", "Boosting", "CNN"]):
        ax.text(43.5 + 5.6 * column, -0.75, label, ha="right", va="center", fontsize=9, color=INK_2)
    ax.set_yticks(range(len(order)), order, color=INK)
    ax.set_ylim(len(order) - 0.4, -1.1)
    ax.set_xlim(0, 55)
    ax.spines["bottom"].set_bounds(0, 40)
    ax.set_xticks(range(0, 41, 10))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean absolute error (bpm)", x=0.36)
    ax.set_title("Heart-rate error by activity", loc="left", pad=26)
    handles = [Line2D([], [], linestyle="none", marker=markers[name], color=color, markersize=7,
                      markerfacecolor="white" if name == "FFT" else color, markeredgewidth=1.8,
                      label=name) for name, (_, color) in methods.items()]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.01, 0.985), ncols=3, fontsize=9,
              handletextpad=0.2, columnspacing=1.5)
    save(fig, "error_by_activity.png")


def plot_bland_altman(methods, truth):
    """Agreement with ECG for the FFT and the final model on shared axes and color scale."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True, sharey=True, layout="constrained")
    names = [list(methods)[0], list(methods)[-1]]
    panels = [bland_altman(ax, methods[name][0], truth, name, cmap=BLUES)
              for ax, name in zip(axes, names)]
    top = max(panel.get_array().max() for panel in panels)
    for panel in panels:
        panel.set_clim(1, top)
    axes[0].set_xlim(35, 205)
    axes[0].set_ylim(-150, 150)
    axes[1].set_ylabel("")
    bar = fig.colorbar(panels[0], ax=axes, pad=0.015, aspect=30)
    bar.set_ticks([1, 10, 100], labels=["1", "10", "100"])
    bar.set_label("Windows per cell (log scale)")
    bar.outline.set_visible(False)
    fig.suptitle(f"Agreement with chest ECG, {len(truth):,} windows (Bland-Altman)",
                 x=0.008, ha="left", fontsize=11)
    save(fig, "bland_altman.png")


def plot_motion_artifact(data, truth, fft, window):
    """Spectra of one window in which the tallest PPG peak is the arm motion, not the pulse."""
    bpm_ppg, ppg_power = band_spectrum(data["ppg"][window], FS_PPG)
    bpm_acc, acc_power = band_spectrum(data["acc"][window].T, FS_ACC)
    acc_power = acc_power.sum(axis=0)
    fig, ax = plt.subplots(figsize=(8.5, 3.4), layout="constrained")
    ax.plot(bpm_acc, acc_power / acc_power.max(), color=MOTION_COLOR, linewidth=1.8,
            label="Accelerometer")
    ax.plot(bpm_ppg, ppg_power / ppg_power.max(), color=FFT_COLOR, linewidth=1.8, label="PPG")
    for value, style, text, side in [
            (fft[window], ":", f"FFT estimate: {fft[window]:.0f} bpm", "right"),
            (truth[window], "-", f"ECG heart rate: {truth[window]:.0f} bpm", "left")]:
        ax.axvline(value, color=INK, linestyle=style, linewidth=1.2)
        ax.annotate(text, (value, 1.09), xytext=(5 if side == "left" else -5, 0),
                    textcoords="offset points", ha=side, va="center")
    ax.set_xlim(30, 240)
    ax.set_ylim(0, 1.17)
    ax.set_xlabel("Frequency (bpm)")
    ax.set_ylabel("Normalized power")
    place = f"subject S{data['subject'][window]}, {ACTIVITY_NAMES[data['activity'][window]]}"
    ax.set_title(f"One 8-second window ({place})", loc="left")
    ax.legend(loc="center right")
    save(fig, "motion_artifact.png")


def plot_tracking(methods, truth, subjects, activity, subject):
    """Estimates of the FFT and the final model against ECG over one whole recording."""
    rows = subjects == subject
    minutes = (np.arange(rows.sum()) * 2 + 4) / 60
    fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True, sharey=True, layout="constrained")
    for ax, name in zip(axes, [list(methods)[0], list(methods)[-1]]):
        estimate, color = methods[name]
        for a, level in [("stairs", 194), ("table soccer", 180), ("cycling", 194), ("walking", 194)]:
            on = activity[rows] == a
            ax.fill_between(minutes, 30, 200, where=on, color="#ededed", linewidth=0)
            if ax is axes[0]:
                ax.text(minutes[on].mean(), level, a, ha="center", va="top", fontsize=9, color=INK_2)
        ax.plot(minutes, estimate[rows], color=color, linewidth=0.9, label=name)
        ax.plot(minutes, truth[rows], color=INK, linewidth=1.3, label="Chest ECG")
        ax.set_title(f"{name}: MAE {np.abs(estimate - truth)[rows].mean():.1f} bpm", loc="left")
        ax.set_ylabel("Heart rate (bpm)")
        ax.legend(loc="lower right", fontsize=9, ncols=2, bbox_to_anchor=(1, 0.98))
        ax.margins(x=0.01)
    axes[1].set_xlabel(f"Minutes into the recording (subject S{subject})")
    axes[0].set_ylim(30, 200)
    save(fig, "tracking_S1.png")


def main():
    FIG_DIR.mkdir(exist_ok=True)
    data = load_all_windows()
    truth, subjects = data["hr"].astype(float), data["subject"]
    activity = np.array([ACTIVITY_NAMES[a] for a in data["activity"]])
    fft = estimate_hr_fft(data["ppg"])
    methods = {
        "FFT": (fft, FFT_COLOR),
        "Gradient boosting": (np.load(DATA_DIR / "gradient_boosting_predictions.npz")["predictions"],
                              BOOSTING_COLOR),
        "CNN, average of 3 networks": (np.load(DATA_DIR / "cnn_ensemble_predictions.npy"), CNN_COLOR),
    }
    plot_error_by_activity(methods, truth, activity)
    plot_bland_altman(methods, truth)
    plot_motion_artifact(data, truth, fft, window=25492)
    plot_tracking(methods, truth, subjects, activity, subject=1)
    print("Saved:", ", ".join(sorted(p.name for p in FIG_DIR.glob("*.png"))))


if __name__ == "__main__":
    main()
