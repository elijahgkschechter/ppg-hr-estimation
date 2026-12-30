"""Spectral, peak and history features for the gradient-boosting model."""

import numpy as np
from scipy.signal import find_peaks

from ppghr.baseline import band_spectrum
from ppghr.data import FS_ACC, FS_PPG

FEATURE_N_FFT = {FS_PPG: 1024, FS_ACC: 512}   # 3.75-bpm bins for both sensors
FINE_N_FFT = {FS_PPG: 4096, FS_ACC: 2048}     # 0.94-bpm bins, to locate peaks precisely


def scaled_spectrum(signals, fs, n_fft):
    """In-band power spectrum with each window scaled to a maximum of 1."""
    bpm, power = band_spectrum(signals, fs, n_fft)
    return bpm, power / (power.max(axis=-1, keepdims=True) + 1e-12)


def spectral_features(windows, batch_size=2000):
    """One row per window: the PPG spectrum, then the x, y and z motion spectra."""
    rows = []
    for start in range(0, len(windows["ppg"]), batch_size):
        ppg = windows["ppg"][start : start + batch_size]
        acc = windows["acc"][start : start + batch_size].transpose(0, 2, 1)
        _, ppg_power = scaled_spectrum(ppg, FS_PPG, FEATURE_N_FFT[FS_PPG])
        _, acc_power = scaled_spectrum(acc, FS_ACC, FEATURE_N_FFT[FS_ACC])
        rows.append(np.concatenate([ppg_power, acc_power.reshape(len(acc), -1)], axis=1))
    return np.concatenate(rows).astype(np.float32)


def _top_peaks(power, bpm, k):
    """For each spectrum row: the bpm and relative height (0 to 1) of its k tallest peaks."""
    where = np.zeros((len(power), k), dtype=np.float32)
    height = np.zeros((len(power), k), dtype=np.float32)
    for i, row in enumerate(power):
        peaks, _ = find_peaks(row)
        if len(peaks) == 0:
            peaks = np.array([row.argmax()])
        tallest = peaks[np.argsort(row[peaks])[::-1][:k]]
        n = len(tallest)
        where[i, :n] = bpm[tallest]
        where[i, n:] = bpm[tallest[-1]]
        height[i, :n] = row[tallest] / row.max()
    return where, height


def peak_features(windows, batch_size=2000):
    """19 columns per window: bpm of the 5 tallest PPG peaks (0-4) and their heights (5-9),
    bpm of the 3 tallest motion peaks (10-12) and their heights (13-15), standard deviation
    and mean of the acceleration magnitude (16-17), standard deviation of the PPG (18)."""
    rows = []
    for start in range(0, len(windows["ppg"]), batch_size):
        ppg = windows["ppg"][start : start + batch_size]
        acc = windows["acc"][start : start + batch_size]

        bpm, ppg_power = band_spectrum(ppg, FS_PPG, FINE_N_FFT[FS_PPG])
        ppg_where, ppg_height = _top_peaks(ppg_power, bpm, 5)

        bpm, acc_power = band_spectrum(acc.transpose(0, 2, 1), FS_ACC, FINE_N_FFT[FS_ACC])
        acc_where, acc_height = _top_peaks(acc_power.sum(axis=1), bpm, 3)

        motion = np.linalg.norm(acc, axis=2)
        rows.append(np.column_stack([ppg_where, ppg_height, acc_where, acc_height,
                                     motion.std(axis=1), motion.mean(axis=1), ppg.std(axis=1)]))
    return np.concatenate(rows).astype(np.float32)


def past_values(features, subjects, n_lags):
    """Features of the previous n_lags windows of the same subject. Causal: no future windows."""
    blocks = []
    for lag in range(1, n_lags + 1):
        shifted = np.empty_like(features)
        for s in np.unique(subjects):
            idx = np.where(subjects == s)[0]
            f = features[idx]
            shifted[idx] = np.concatenate([np.repeat(f[:1], lag, axis=0), f[:-lag]])
        blocks.append(shifted)
    return np.concatenate(blocks, axis=1)


def running_mean(features, subjects, n):
    """Causal moving average over n windows of the same subject."""
    out = np.empty_like(features)
    for s in np.unique(subjects):
        idx = np.where(subjects == s)[0]
        total = np.cumsum(np.vstack([np.zeros((1, features.shape[1])), features[idx]]), axis=0)
        i = np.arange(len(idx))
        low = np.maximum(0, i - n + 1)
        out[idx] = (total[i + 1] - total[low]) / (i + 1 - low)[:, None]
    return out


def build_features(windows):
    """Return (feature matrix, column indices of each feature group, bpm of the 5 PPG peaks)."""
    subjects = windows["subject"]
    spectra = spectral_features(windows)
    peaks = peak_features(windows)
    n_bins = spectra.shape[1] // 4
    ppg_spectrum = spectra[:, :n_bins]
    blocks = {
        "spectra": spectra,
        "peaks": peaks,
        "peak_history": past_values(peaks, subjects, 15),
        "ppg_average": np.concatenate([running_mean(ppg_spectrum, subjects, 4),
                                       running_mean(ppg_spectrum, subjects, 15)], axis=1),
    }
    columns, start = {}, 0
    for name, block in blocks.items():
        columns[name] = np.arange(start, start + block.shape[1])
        start += block.shape[1]
    X = np.concatenate(list(blocks.values()), axis=1).astype(np.float32)
    return X, columns, peaks[:, :5]
