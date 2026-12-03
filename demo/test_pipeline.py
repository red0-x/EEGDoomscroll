"""Sanity tests. Run: pytest test_pipeline.py -q"""
import numpy as np

from synth_data import generate_window, STATES
from preprocessing import preprocess, notch, bandpass
from features import extract_feature_vector, band_powers
from eeg_source import N_CHANNELS, SAMPLING_RATE, EEG_CHANNEL_NAMES


def test_generate_window_shape():
    rng = np.random.default_rng(0)
    for state in STATES:
        w = generate_window(state, rng)
        assert w.shape == (N_CHANNELS, int(2.0 * SAMPLING_RATE))
        assert np.isfinite(w).all()


def test_preprocess_removes_60hz_line_noise():
    rng = np.random.default_rng(1)
    raw = generate_window("rest", rng)
    cleaned, _ = preprocess(raw)

    freqs = np.fft.rfftfreq(raw.shape[1], d=1 / SAMPLING_RATE)
    idx_60 = np.argmin(np.abs(freqs - 60))

    raw_power = np.abs(np.fft.rfft(raw, axis=-1))[:, idx_60].mean()
    clean_power = np.abs(np.fft.rfft(cleaned, axis=-1))[:, idx_60].mean()
    assert clean_power < raw_power * 0.5


def test_rest_has_more_posterior_alpha_than_doomscroll():
    rng = np.random.default_rng(2)
    # band_powers() indexes over EEG channels only (EOG dropped), so index via
    # EEG_CHANNEL_NAMES. Pz is the montage's only posterior site.
    posterior = [EEG_CHANNEL_NAMES.index("Pz")]

    rest_alpha, doom_alpha = [], []
    for _ in range(20):
        rest_w, _ = preprocess(generate_window("rest", rng))
        doom_w, _ = preprocess(generate_window("doomscroll", rng))
        rest_alpha.append(band_powers(rest_w)["alpha"][posterior].mean())
        doom_alpha.append(band_powers(doom_w)["alpha"][posterior].mean())

    assert np.mean(rest_alpha) > np.mean(doom_alpha)


def test_feature_vector_length_matches_bands_and_channels():
    rng = np.random.default_rng(3)
    w = generate_window("scroll", rng)
    cleaned, _ = preprocess(w)
    feat = extract_feature_vector(cleaned)
    # 4 bands * n_EEG_channels + 1 (frontal alpha asymmetry); EOG is excluded
    assert feat.shape == (4 * len(EEG_CHANNEL_NAMES) + 1,)
