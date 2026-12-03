"""
Preprocessing pipeline: detrend -> bandpass 1-45 Hz -> 60 Hz notch ->
bad-window amplitude rejection -> optional lightweight EOG regression.

Why these steps:
  - Detrend removes slow DC drift so filters don't ring on a big offset.
  - 1-45 Hz bandpass keeps the classic EEG bands (delta through low-gamma)
    and drops sub-1Hz drift plus high-frequency EMG/noise above 45 Hz.
  - 60 Hz notch removes AC mains interference (US mains hum; use 50 Hz
    outside the US).
  - Amplitude-threshold rejection flags windows dominated by large
    artifacts (blinks, jaw clenches, electrode pops) that would otherwise
    swamp band-power features.
  - EOG regression removes the blink component by regressing every EEG
    channel against the dedicated EOG channel (placed near the eyelids, the
    montage's 8th Cyton channel) via least squares. This is real
    reference-EOG regression, not a proxy — the EOG channel exists precisely
    so blinks can be subtracted without touching genuine cortical activity.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from eeg_source import SAMPLING_RATE, CHANNEL_NAMES, EEG_CHANNEL_NAMES

_IDX = {name: i for i, name in enumerate(CHANNEL_NAMES)}
FRONTAL = [_IDX["Fp1"], _IDX["Fp2"], _IDX["F3"], _IDX["F4"], _IDX["F7"], _IDX["F8"]]
EOG_IDX = _IDX["EOG"]
EEG_IDX = [_IDX[name] for name in EEG_CHANNEL_NAMES]

BANDPASS_LOW = 1.0
BANDPASS_HIGH = 45.0
NOTCH_FREQ = 60.0
# Windows with any EEG sample beyond this get flagged. 150 is a conventional
# threshold for real Cyton data in microvolts; the synthetic data is in
# arbitrary units (noise sigma=4, alpha up to 18, blinks 40-70), so on
# synthetic input this value is provisional rather than calibrated.
AMPLITUDE_REJECT_UV = 150.0


def detrend(window: np.ndarray) -> np.ndarray:
    return signal.detrend(window, axis=-1, type="linear")


def bandpass(window: np.ndarray, fs: int = SAMPLING_RATE) -> np.ndarray:
    sos = signal.butter(4, [BANDPASS_LOW, BANDPASS_HIGH], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, window, axis=-1)


def notch(window: np.ndarray, fs: int = SAMPLING_RATE, freq: float = NOTCH_FREQ) -> np.ndarray:
    b, a = signal.iirnotch(freq, Q=30, fs=fs)
    return signal.filtfilt(b, a, window, axis=-1)


def is_bad_window(
    window: np.ndarray,
    threshold_uv: float = AMPLITUDE_REJECT_UV,
    eeg_only: bool = True,
) -> bool:
    """Flag windows dominated by large artifacts.

    EOG is excluded by default. That channel carries the blink deflection on
    purpose, and eog_regress() removes it from the EEG channels, so letting
    EOG amplitude trip the rejector would discard windows the pipeline can
    already clean.
    """
    data = window[EEG_IDX] if eeg_only else window
    return bool(np.max(np.abs(data)) > threshold_uv)


def eog_regress(window: np.ndarray) -> np.ndarray:
    """Reference-EOG blink-artifact removal.

    Regresses every EEG channel against the dedicated EOG channel and
    subtracts the fitted blink component (cleaned = eeg - beta * eog). The
    EOG channel itself is passed through untouched.
    """
    eog = window[EOG_IDX]
    eog = eog - eog.mean()
    denom = eog @ eog
    if denom < 1e-8:
        return window
    cleaned = window.copy()
    for ch in range(window.shape[0]):
        if ch == EOG_IDX:
            continue
        beta = (window[ch] @ eog) / denom
        cleaned[ch] = window[ch] - beta * eog
    return cleaned


def preprocess(window: np.ndarray, fs: int = SAMPLING_RATE, remove_eog: bool = True):
    """Run the full pipeline. Returns (cleaned_window, is_bad)."""
    bad = is_bad_window(window)
    w = detrend(window)
    w = bandpass(w, fs=fs)
    w = notch(w, fs=fs)
    if remove_eog:
        w = eog_regress(w)
    return w, bad
