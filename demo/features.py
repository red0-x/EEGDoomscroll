"""
Feature extraction: Hann-windowed FFT band power + frontal alpha asymmetry.

Why a Hann window: raw FFT of a finite chunk assumes the signal repeats
seamlessly at the edges. EEG doesn't, so a rectangular window causes
spectral leakage (energy smearing across frequencies). Hann tapers the
edges to near-zero, giving a cleaner, more accurate power spectrum — the
standard choice for EEG band-power estimation.

Why these four bands: delta/theta/alpha/beta are the classic clinical EEG
bands, each linked to different cognitive states — theta to sustained
attention/emotional engagement, alpha to relaxed/idle cortex, beta to
active alert processing. That's exactly the axis this project needs to
separate rest/reading/scroll/doomscroll.

Why frontal alpha asymmetry (F3 vs F4): a well-established EEG marker of
approach/withdrawal motivational state and emotional valence — relatively
greater LEFT frontal alpha power is associated with withdrawal/negative
affect, which is a plausible correlate of compulsive, low-agency
doomscrolling versus engaged reading.
"""
from __future__ import annotations

import numpy as np

from eeg_source import SAMPLING_RATE, CHANNEL_NAMES, EEG_CHANNEL_NAMES
from preprocessing import preprocess

_IDX = {name: i for i, name in enumerate(CHANNEL_NAMES)}
F3, F4 = _IDX["F3"], _IDX["F4"]
# Brain channels only; the dedicated EOG channel is excluded from features.
# EOG is the last channel, so these indices match the full-window indices
# (F3=2, F4=3 above still valid against band_powers output).
EEG_IDX = [_IDX[name] for name in EEG_CHANNEL_NAMES]

BANDS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 12),
    "beta": (12, 30),
}

# Window-length constraint: a 2.0 s window gives an FFT bin spacing of 0.5 Hz,
# so delta (1-4 Hz) gets only a handful of bins, the lowest sitting right on the
# 1 Hz high-pass corner. Linear detrend also removes very slow components delta
# partly comprises. Treat delta on 2 s windows as coarse and filter-edge
# sensitive, not a clean estimate of cortical delta. Use 4-8 s windows (or drop
# delta and raise BANDPASS_LOW) before making claims about it.


def band_power_spectrum(window: np.ndarray, fs: int = SAMPLING_RATE):
    """Hann-windowed FFT power spectrum. Returns (freqs, power) per channel.

    power has shape (n_channels, n_freqs).
    """
    n_channels, n_samples = window.shape
    hann = np.hanning(n_samples)
    windowed = window * hann[None, :]

    fft_vals = np.fft.rfft(windowed, axis=-1)
    freqs = np.fft.rfftfreq(n_samples, d=1 / fs)

    # normalize by window power so amplitude doesn't depend on Hann taper
    power = (np.abs(fft_vals) ** 2) / (hann ** 2).sum()
    return freqs, power


def band_powers(window: np.ndarray, fs: int = SAMPLING_RATE) -> dict[str, np.ndarray]:
    """Per-EEG-channel power in each classic band. Returns {band: (n_eeg,) array}.

    The dedicated EOG channel is dropped here so it never leaks into band-power
    features or channel-averaged plots (it carries ocular/EMG signal, not cortex).
    """
    freqs, power = band_power_spectrum(window, fs=fs)
    power = power[EEG_IDX]  # brain channels only
    out = {}
    for name, (lo, hi) in BANDS.items():
        mask = (freqs >= lo) & (freqs < hi)
        out[name] = power[:, mask].mean(axis=1)
    return out


def frontal_alpha_asymmetry(window: np.ndarray, fs: int = SAMPLING_RATE) -> float:
    """log(F4 alpha) - log(F3 alpha). Positive = relatively more right-frontal alpha."""
    powers = band_powers(window, fs=fs)
    alpha = powers["alpha"]
    eps = 1e-8
    return float(np.log(alpha[F4] + eps) - np.log(alpha[F3] + eps))


def extract_feature_vector(window: np.ndarray, fs: int = SAMPLING_RATE) -> np.ndarray:
    """Flatten band powers (per EEG channel, per band) + FAA into one feature vector."""
    powers = band_powers(window, fs=fs)
    flat = np.concatenate([powers[b] for b in BANDS])  # n_eeg * n_bands
    faa = np.array([frontal_alpha_asymmetry(window, fs=fs)])
    return np.concatenate([flat, faa])


def window_to_features(window: np.ndarray, fs: int = SAMPLING_RATE):
    """Preprocess and featurise one window the same way on every path.

    Returns (features, cleaned_window), or (None, cleaned_window) when the
    window is rejected as artifact-dominated. Training and the live demo both
    go through this function so they cannot drift apart.
    """
    cleaned, bad = preprocess(window, fs=fs)
    return (None, cleaned) if bad else (extract_feature_vector(cleaned, fs=fs), cleaned)


def feature_names() -> list[str]:
    names = [f"{band}_{ch}" for band in BANDS for ch in EEG_CHANNEL_NAMES]
    names.append("frontal_alpha_asymmetry")
    return names
