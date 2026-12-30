"""FFT baseline: heart rate is the strongest in-band peak of the PPG power spectrum."""

import numpy as np
from scipy.signal import butter, filtfilt

from ppghr.data import FS_PPG

LOW_HZ = 0.5      # 30 bpm, lower edge of the heart-rate band
HIGH_HZ = 4.0     # 240 bpm, upper edge of the heart-rate band
N_FFT = 4096      # zero-padded FFT length (0.94-bpm bins at 64 Hz)


def bandpass(signals, fs, low_hz=LOW_HZ, high_hz=HIGH_HZ, order=4):
    """Zero-phase Butterworth band-pass along the last axis."""
    b, a = butter(order, [low_hz, high_hz], btype="bandpass", fs=fs)
    return filtfilt(b, a, signals, axis=-1)


def spectrum_bpm(signals, fs, n_fft=N_FFT):
    """Zero-padded FFT power spectrum. Returns (frequencies in bpm, power)."""
    bpm = np.fft.rfftfreq(n_fft, d=1 / fs) * 60
    power = np.abs(np.fft.rfft(signals, n=n_fft, axis=-1)) ** 2
    return bpm, power


def band_spectrum(signals, fs, n_fft=N_FFT):
    """Power spectrum of the band-passed signals, restricted to 30-240 bpm."""
    bpm, power = spectrum_bpm(bandpass(signals, fs), fs, n_fft)
    in_band = (bpm >= LOW_HZ * 60) & (bpm <= HIGH_HZ * 60)
    return bpm[in_band], power[..., in_band]


def estimate_hr_fft(ppg_windows, batch_size=2000):
    """Heart rate of each PPG window, read off the tallest spectral peak."""
    estimates = []
    for start in range(0, len(ppg_windows), batch_size):
        bpm, power = band_spectrum(ppg_windows[start : start + batch_size], FS_PPG)
        estimates.append(bpm[power.argmax(axis=1)])
    return np.concatenate(estimates)
